"""Opt-in selection of historical replay using completed forecast periods."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import fast_selection, regularized, support_blend
from .lead_mixture import _predictions


GROUPS = ("prior_label", "links_only", "neither")
MIN_ENTITIES = 10


def coverage(ledger_entities, entities, features):
    """Use the complete released ledger and the query's as-of GraphReduce flags."""
    keys = pd.Index(entities)
    if len(keys) != len(features) or keys.hasnans:
        raise ValueError("Unaligned replay support")
    seen = keys.isin(ledger_entities)
    available = [
        c for c in features if c.startswith("support_") and c.endswith("_available")
    ]
    linked = np.zeros(len(keys), dtype=bool)
    if available:
        block = support_blend.replay_support(features)[available]
        if not block.isin([0, 1]).all().all():
            raise ValueError("Invalid relationship availability")
        linked = block.gt(0).any(axis=1).to_numpy()
    return np.select([seen, linked], GROUPS[:2], default=GROUPS[-1])


def _groups(groups, rows):
    g = np.asarray(groups)
    if g.shape != (rows,) or not np.isin(g, GROUPS).all():
        raise ValueError("Expected one coverage group per request")
    return g


@dataclass(frozen=True)
class Period:
    """One out-of-time batch, with matched row-by-seed prediction matrices.

    The caller derives released from the last actual label availability date.
    Both forecast matrices must use the same seed order in every period.
    """

    start: pd.Timestamp
    released: pd.Timestamp
    entities: np.ndarray
    groups: np.ndarray
    target: np.ndarray
    baseline: np.ndarray
    replay: np.ndarray

    def check(self, kind, before):
        start, end, limit = map(pd.Timestamp, (self.start, self.released, before))
        if not start < end <= limit:
            raise ValueError("Overlapping or unreleased forecast periods")
        n = len(self.entities)
        _groups(self.groups, n)
        if not n or self.entities.shape != (n,) or pd.isna(self.entities).any():
            raise ValueError("Missing forecast entities")
        if (
            self.target.shape != (n,)
            or not np.isfinite(self.target).all()
            or (kind == "classification" and not np.isin(self.target, [0, 1]).all())
        ):
            raise ValueError("Invalid released outcomes")
        if self.baseline.shape != (n, 3) or self.replay.shape != (n, 3):
            raise ValueError("Three matched seeds required")
        _predictions(kind, self.baseline.ravel(), self.replay.ravel(), 3 * n)


@dataclass(frozen=True)
class Rule:
    """A fixed forecast choice. Only as-of group membership varies by row."""

    kind: str
    weight: float
    eligible: tuple[str, ...]

    def __post_init__(self):
        # JSON receipts encode the frozen group tuple as a list.
        object.__setattr__(self, "eligible", tuple(self.eligible))
        if self.kind not in ("classification", "regression") or self.weight not in (
            0.0,
            0.5,
            1.0,
        ):
            raise ValueError("Invalid replay rule")
        if not set(self.eligible).issubset(GROUPS):
            raise ValueError("Invalid coverage groups")

    def predict(self, baseline, replay, groups):
        a, b = _predictions(self.kind, baseline, replay, len(groups))
        use = np.isin(_groups(groups, len(a)), self.eligible)
        if self.weight == 0:
            return a.copy()
        return np.where(use, b if self.weight == 1 else (a + b) * 0.5, a)


def _history(rule, period, protect):
    groups = period.groups
    y = period.target
    checks = []
    for a, b in zip(period.baseline.T, period.replay.T, strict=True):
        p = rule.predict(a, b, groups)
        if rule.kind == "classification":
            if np.unique(y).size < 2:
                return dict(gains=[], harm=[], passed=False)
            gain = roc_auc_score(y, p) - roc_auc_score(y, a)
        else:
            gain = np.mean(np.abs(y - a) - np.abs(y - p))
        checks.append(float(gain))
    harm = []
    # Within-group checks never replace scoring the complete forecast.
    # In particular, AUC includes positive-negative pairs across groups.
    if protect and min(checks) > 0:
        for group in rule.eligible:
            mask = groups == group
            for seed, (a, b) in enumerate(
                zip(period.baseline.T, period.replay.T, strict=True)
            ):
                p = rule.predict(a, b, groups)
                result = fast_selection.paired_evidence(
                    rule.kind, y[mask], p[mask], a[mask], period.entities[mask]
                )
                if result["passed"]:
                    harm.append(dict(group=group, seed=seed, loss=result["gain"]))
    return dict(gains=checks, harm=harm, passed=min(checks) > 0 and not harm)


def screen(kind, earlier, *, before, protect=True, blend=True):
    """Select once, before seeing validation outcomes. Options support ablations."""
    earlier = tuple(earlier)
    if len(earlier) != 2:
        return Rule(kind, 0.0, ()), dict(reason="two_completed_periods_required")
    for period, limit in zip(earlier, (earlier[1].start, before), strict=True):
        period.check(kind, limit)
    counts = {
        g: [len(pd.unique(b.entities[b.groups == g])) for b in earlier] for g in GROUPS
    }
    eligible = tuple(g for g in GROUPS if not protect or min(counts[g]) >= MIN_ENTITIES)
    attempts = []
    for weight in (1.0, 0.5) if blend else (1.0,):
        rule = Rule(kind, weight, eligible)
        records = [_history(rule, b, protect) for b in earlier]
        attempts.append(dict(weight=weight, periods=records))
        if all(r["passed"] for r in records):
            return rule, dict(
                reason="consistent",
                counts=counts,
                attempts=attempts,
                eligible=list(rule.eligible),
                kind=kind,
                before=str(pd.Timestamp(before)),
            )
    return Rule(kind, 0.0, ()), dict(
        reason="inconsistent_or_unsupported", counts=counts, attempts=attempts
    )


def validate(rule, evidence, current, *, before, confirmation_baseline):
    """Test the locked proposal once on all rows and on reserved entities.

    The confirmation baseline is either an independent forecast or a control
    whose blend weights were estimated on the calibration entities only.
    """
    if not rule.weight:
        return dict(accepted=False, reason="retained_at_screen", matched=[])
    if (
        evidence.get("reason") != "consistent"
        or evidence["attempts"][-1]["weight"] != rule.weight
        or evidence["kind"] != rule.kind
        or tuple(evidence["eligible"]) != rule.eligible
        or pd.Timestamp(evidence["before"]) != current.start
    ):
        raise ValueError("Mismatched historical decision")
    current.check(rule.kind, before)
    if confirmation_baseline.shape != current.baseline.shape:
        raise ValueError("Unaligned confirmation forecasts")
    entities = current.entities
    reserved = ~fast_selection.calibration_mask(entities)
    if reserved.all() or not reserved.any():
        return dict(accepted=False, reason="missing_partition", matched=[])
    matched = []
    for seed, b in enumerate(current.replay.T):
        record = {}
        for name, ref, mask in [
            ("all", current.baseline, np.ones(len(b), bool)),
            ("confirmation", confirmation_baseline, reserved),
        ]:
            a = ref[:, seed]
            p = rule.predict(a, b, current.groups)
            record[name] = fast_selection.paired_evidence(
                rule.kind, current.target[mask], a[mask], p[mask], entities[mask]
            )
        matched.append(record)
    prior = evidence["attempts"][-1]["periods"]
    previous = [{"all": {"gain": min(p["gains"])}} for p in prior if p["passed"]]
    passed = regularized.qualified(matched, previous)
    harm = _history(rule, current, True)["harm"] if passed else []
    if harm:
        return dict(accepted=False, reason="subgroup_harm", matched=matched, harm=harm)
    return dict(
        accepted=passed, reason="admitted" if passed else "paired_veto", matched=matched
    )
