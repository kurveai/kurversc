"""Opt-in, learner-independent finalists using only training and calibration data."""

from pathlib import Path
from functools import partial

import pandas as pd

from graphreduce import request_payloads as recovery_payloads, source_annotation
from . import (
    compact_history,
    history_portfolio,
    learners,
    median_challenger,
    portable_text_policy as text,
    recovery_search,
    submission_policy,
)

C = recovery_search.Candidate


def _annotation(sample):
    from graphreduce.feature_schema import profile_feature_schema

    fields = profile_feature_schema(sample).feature_columns
    plan = source_annotation.payload_plan(
        sample[list(fields)], structural=set(), original=set()
    )
    return source_annotation.SourceAnnotation().fit(sample, plan=plan)


def _ranked(phase):
    t = phase.source.task
    g = phase.graph
    joint = getattr(g, "relational_search", None)
    fields = phase.groups["base"]
    if joint:
        # Use the same screen as the compact view. Keep physical order stable
        # and leave protected columns, categorical codes and rate targets out.
        allowed = set(phase.groups["joint"]).union(g.varying_extras, g.change_columns)
        fields = [k for k in phase.x if k in allowed]
    cols = [
        k
        for k in fields
        if k not in phase.graph.categorical
        and pd.api.types.is_numeric_dtype(phase.x[k])
    ]
    if not cols:
        return []
    ids = g.positions["screen_pool" if joint else "pool"]
    width = (
        min(128, getattr(phase.learner, "adaptive_feature_budget", None) or 128)
        if joint
        else 128
    )
    try:
        return compact_history.select_numeric(
            t,
            phase.x.iloc[ids, phase.x.columns.get_indexer(cols)],
            phase.train.iloc[ids],
            width=width,
            threads=phase.threads,
            seed=phase.graph.budget.seed,
            learner=phase.learner,
        )
    except ValueError as exc:
        if str(exc) != "No usable feature ranking":
            raise
        return []


def _eligible(phase):
    t = phase.source.task
    if phase.evaluation[t.time_col].max() > pd.Timestamp(
        phase.source.manifest["inner_cutoff"]
    ):
        return False
    if phase.graph.foundation:
        return False
    return phase.train[t.time_col].nunique() >= 3


def finalists(phase, reference):
    """The leading recipe is determined on calibration entities only."""
    g, t = phase.graph, phase.source.task
    key = max(reference["weights"], key=reference["weights"].get)
    parts = key.split("-")
    view = parts[0] if parts[0] in phase.groups else "base"
    support = parts[1] if len(parts) > 1 and parts[1] in g.positions else "pool"
    if t.definition.kind == "classification":
        # Use compact supervised ranking on the mature pool and compare
        # history lengths within the same fixed representation.
        if not g.projected and not getattr(g, "relational_search", None):
            return
        cols = _ranked(phase)
        if cols:
            phase.groups["ranked"] = cols
            # Small ledgers already fit in one matrix. A single pooled fit
            # tests the representation without adding another window search.
            supports = history_portfolio.SUPPORTS if g.projected else ("pool",)
            specs = [C("ranked", w) for w in supports]
            yield (
                "ranked_history",
                list(recovery_search.unique(specs, phase.groups, g.support)),
            )
        return
    labels = phase.train[t.target_col]
    family = median_challenger.proposal(
        labels.iloc[g.positions["pool"]], learner=phase.learner
    )
    if family == "bounded" and getattr(g, "pooled_payload", None) is not None:
        extra = g.pooled_payload
        if set(phase.x).intersection(extra) or not phase.x.index.equals(extra.index):
            raise ValueError("Invalid relational payload alignment")
        phase.x = pd.concat([phase.x, extra], axis=1)
        phase.groups["relational"] = phase.groups[view] + list(extra)
        yield "pooled_payload", [C("relational", "pool", True, "bounded")]
    if family == "zero_aware" and g.projected:
        if (
            median_challenger.proposal(
                labels.iloc[g.positions[support]], learner=phase.learner
            )
            == family
        ):
            cols = _ranked(phase)
            if cols:
                phase.groups["ranked"] = cols
                yield "ranked_distribution", [C("ranked", support, True, family)]
    if (
        not g.projected
        and len(labels) <= 4 * g.budget.screen_rows
        and learners.can_order(phase.learner)
        and "rates" not in phase.groups
    ):
        # For sparse outcomes the conditional median first depends on whether
        # the response is positive. Use mature rows to rank that boundary,
        # retaining the original target distribution for all three fits.
        width = len(phase.groups.get("compact", ()))
        if (
            family == "zero_aware"
            and labels.iloc[g.positions["pool"]].median() == 0
            and 0 < width < len(phase.groups["joint"])
        ):
            from .adaptive_search import rank_columns

            phase.groups["occurrence"] = rank_columns(
                phase.x,
                labels.gt(0).astype(float),
                g.positions["pool"],
                phase.groups["joint"],
                g.budget.seed,
            )[:width]
            view = "occurrence"
        yield "window_median", [C(view, "pool", True, "context_median")]


class Policy:
    """One instance per search. Never learn annotations during the outer refit."""

    PROFILE = "kurversc-0.3.0-portable-recovery"
    challenge = staticmethod(text.challenge)
    forecast = staticmethod(text.forecast)
    combine = staticmethod(text.combine)

    def __init__(self, *, relational_search=None):
        if relational_search not in (None, "joint", "profiled", "change"):
            raise ValueError("Unknown relational search mode")
        self.relational_search = relational_search
        self.route = None
        self.encoder = None
        self.fields = None

    @staticmethod
    def sources():
        from graphreduce import feature_schema, learned_messages

        return [
            *text.sources(),
            Path(__file__),
            *(
                Path(m.__file__)
                for m in (
                    compact_history,
                    recovery_payloads,
                    source_annotation,
                    feature_schema,
                    learned_messages,
                )
            ),
        ]

    def prepare(self, g, x, tr, ev, propagation, selection, *, learner):
        """Pool at most one planned relation, using the existing as-of membership."""
        inner = g.phase == "inner"
        if inner:
            t = g.task
            if (
                g.foundation
                or g.projected
                or t.definition.kind != "regression"
                or tr[t.time_col].nunique() < 3
                or ev[t.time_col].max()
                > pd.Timestamp(g.source.manifest["inner_cutoff"])
                or not propagation
                or len(tr) + len(ev) > g.budget.rows
            ):
                return x
            if (
                median_challenger.proposal(tr[t.target_col], learner=learner)
                != "bounded"
            ):
                return x
            routes = propagation.describe()["routes"]
            if not routes:
                return x
            self.route = routes[0]
        elif "relational" not in selection["columns"]:
            return x
        plan = g.feature_plan
        try:
            g.feature_plan = None
            try:
                links, info, self.encoder = recovery_payloads.prepare(
                    g,
                    self.route,
                    encoder=self.encoder,
                    fit_encoder=_annotation if inner else None,
                )
            except ValueError as exc:
                if inner and str(exc) == "No supported bounded path":
                    return x
                raise
        finally:
            g.feature_plan = plan
        pooled = recovery_payloads.pool(links, info, len(x)).add_prefix("neighbor_")
        if inner:
            self.fields = list(
                pooled.columns[pooled.iloc[: len(tr)].nunique(dropna=False) > 1]
            )
            if self.fields:
                g.pooled_payload = pooled[self.fields]
            return x
        if not pooled.index.equals(x.index) or set(x).intersection(self.fields):
            raise ValueError("Invalid refit alignment")
        return pd.concat([x, pooled[self.fields]], axis=1)

    def select(self, phase):
        opts = partial(submission_policy._alternatives, portable=True)
        result = recovery_search.choose(
            phase, alternatives=opts, finalists=finalists if _eligible(phase) else None
        )
        if "relational" in result["columns"]:
            result["neighbor_payload"] = dict(
                route=self.route,
                fields=self.fields,
                annotation=self.encoder.audit if self.encoder else None,
            )
        return text.with_text(phase, result)
