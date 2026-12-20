"""Shared temporal support and admission rules for the opt-in recovery search."""

from dataclasses import dataclass

import numpy as np

from . import fast, fast_search, fast_selection


@dataclass(frozen=True)
class Budget:
    rows: int = 250_000
    screen_rows: int = 10_000
    screen_queries: int = 12_000
    finalists: int = 3
    seed: int = 0

    def __post_init__(self):
        if (
            min(self.rows, self.screen_rows, self.screen_queries) < 2
            or self.finalists < 1
        ):
            raise ValueError("Positive search budgets and at least two rows required")
        if not 0 <= self.seed < 2**32 - 3:
            raise ValueError("Invalid seed")


def window(task, train, periods):
    """Keep distinct mature origins intact. Extend one-class windows to allow a fit."""
    times = train[task.time_col]
    if times.isna().any() or not len(times) or periods < 0:
        raise ValueError(
            "Expected mature training timestamps and a nonnegative horizon"
        )
    if not periods:
        return np.arange(len(train))
    dates = np.sort(times.unique())
    start = dates[-min(len(dates), periods)]
    if task.definition.kind == "classification":
        labels = train[task.target_col].to_numpy(float)
        if not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Both classes required")
        start = min(start, *(times[labels == c].max() for c in (0, 1)))
    return np.flatnonzero(times >= start)


def draw(task, train, ids, cap, seed):
    """Select a deterministic sample inside a frozen temporal window."""
    if len(ids) <= cap:
        return ids
    view = train.iloc[ids][[task.target_col, task.time_col]]
    sample = fast_search.contexts(
        task, view, fast_search.Budget(cap, history="pooled", seed=seed)
    )
    return ids[sample["pooled"]]


def supports(task, train, budget, *, foundation, inner):
    """Return original positions. Never truncate the source-event or label history."""
    limit = 4000 if foundation else budget.rows
    incumbent = fast_search.contexts(
        task, train, fast_search.Budget(4000, seed=budget.seed)
    )
    chosen = {
        "control_pool": incumbent["pooled"],
        "control_recent": incumbent["recent"],
    }
    for periods, key in [
        (0, "pool"),
        (1, "recent"),
        (2, "two"),
        (3, "three"),
        (5, "five"),
    ]:
        ids = window(task, train, periods)
        chosen[key] = draw(task, train, ids, limit, budget.seed)
        if inner:
            chosen["screen_" + key] = draw(
                task, train, ids, min(limit, budget.screen_rows), budget.seed
            )
    # The ordered median and additional context members obey their own cell budgets.
    chosen["ordered"] = draw(
        task, train, window(task, train, 2), min(limit, 100000), budget.seed + 1
    )
    if inner:
        chosen["screen_ordered"] = draw(
            task,
            train,
            window(task, train, 2),
            min(limit, budget.screen_rows),
            budget.seed + 1,
        )
    if foundation:
        chosen["alternate"] = draw(
            task, train, window(task, train, 0), limit, budget.seed + 1
        )
        if inner:
            chosen["screen_alternate"] = chosen["alternate"]
    return chosen


def project(positions, n):
    """Use dense indices only for feature materialization, never to define labels."""
    if not positions:
        raise ValueError("No training support")
    for ids in positions.values():
        if (
            not len(ids)
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= n
            or np.any(ids[1:] <= ids[:-1])
        ):
            raise ValueError("Expected nonempty sorted distinct training positions")
    keep = np.unique(np.concatenate(list(positions.values())))
    return keep, {key: np.searchsorted(keep, v) for key, v in positions.items()}


def subset(predictions, mask):
    return {k: v[mask] for k, v in predictions.items()}


def admit(source, ev, reference, proposal, calibration, *, reference_cal=None):
    """Evaluate one preselected proposal. No ranking on confirmation outcomes."""
    task = source.task
    y = ev[task.target_col].to_numpy(dtype=float)
    ids = ev[task.entity_col].to_numpy()
    calibration = np.asarray(calibration, dtype=bool)
    if calibration.shape != (len(y),) or set(ids[calibration]) & set(ids[~calibration]):
        raise ValueError("Entity overlap or invalid partition")
    decision = {"accepted": False, "confirmation": None, "full": None}
    if not calibration.any() or not (~calibration).any():
        return dict(decision, reason="no_confirmation_partition")
    for name, mask, left in [
        (
            "confirmation",
            ~calibration,
            reference if reference_cal is None else reference_cal,
        ),
        ("full", np.ones(len(y), bool), reference),
    ]:
        weight_rows = calibration if name == "confirmation" else mask
        estimates = []
        for label, pred in [("control", left), ("proposal", proposal)]:
            fitted = fast.select(source, ev.loc[weight_rows], subset(pred, weight_rows))
            if fitted["blend_score"] is None:
                return dict(decision, reason="insufficient_class_support")
            decision[name + "_" + label] = fitted
            estimates.append(fast.blend(pred, fitted["weights"])[mask])
        evidence = fast_selection.paired_evidence(
            task.definition.kind, y[mask], *estimates, ids[mask]
        )
        decision[name] = evidence
        if not evidence["passed"]:
            return dict(decision, reason=name + "_" + evidence["reason"])
    return dict(decision, accepted=True, reason="positive_confirmation_and_full")
