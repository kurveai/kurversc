"""Replay mature examples under historical source ceilings.

The graph still has exactly one unsampled label ledger. Only model requests
are expanded, never the source tables, historical outcomes or evaluation set.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import numpy as np

from . import learners
import pandas as pd
import pyarrow as pa

from graphreduce import base_reliability, relationship_state
from graphreduce import request_relationships as replay_relationships
from . import (
    completed_history,
    fast,
    fast_selection,
    recovery_context,
    recovery_search,
)
from .fast_graph import SharedGraph, col, DAY


class ReplayUnavailable(ValueError):
    """The ordinary recovery search stays in force when replay is inapplicable."""


def knowledge_ceiling(clock, *, boundary, horizon, lag):
    query, phase, period = (
        pd.Timestamp(clock),
        pd.Timestamp(boundary),
        pd.Timedelta(horizon),
    )
    if (
        not np.isfinite(lag)
        or lag < 0
        or pd.isna(query)
        or pd.isna(phase)
        or pd.isna(period)
        or period <= pd.Timedelta(0)
        or query.tz is not None
        or phase.tz is not None
    ):
        raise ValueError("Nonnegative finite source lag and positive horizon required")
    return min(phase, query - lag * period)


@dataclass(frozen=True)
class ReplayPlan:
    lags: tuple[float, ...]
    columns: tuple[str, ...]
    edges: tuple[str, ...]
    cohort: bool
    relationship: dict | None
    # Positive delays strictly inside the anchors and their request counts.
    # Empty for fixed schedules and plans saved before spread replay existed.
    interior: tuple[tuple[float, int], ...] = ()


def schedule(times, *, boundary, horizon):
    gap = base_reliability.availability_gap(times, boundary=boundary, horizon=horizon)
    if not len(gap) or gap.max() <= 0:
        raise ReplayUnavailable("No delay beyond the observation boundary")
    return tuple(map(float, np.unique(np.r_[0.0, np.quantile(gap, [0.5, 1.0])])))


def interior_delays(times, *, boundary, horizon, lags):
    """Freeze the distribution of intermediate leads from query clocks only."""
    if len(lags) != 3:
        return ()
    gap = base_reliability.availability_gap(times, boundary=boundary, horizon=horizon)
    levels, counts = np.unique(gap[(gap > 0) & (gap < lags[-1])], return_counts=True)
    if len(levels) < 2:
        return ()
    return tuple((float(a), int(n)) for a, n in zip(levels, counts, strict=True))


def spread_clocks(times, *, boundary, horizon, lags, interior):
    """Assign one stratified intermediate delay per historical forecast date.

    A deterministic permutation avoids systematically giving later dates
    longer delays. Ties share a clock and row order and entity IDs play no role.
    """
    levels, counts = np.asarray(interior, dtype=float).T
    if (
        len(lags) != 3
        or not 0 == lags[0] < lags[1] < lags[2]
        or len(levels) < 2
        or not np.isfinite(levels).all()
        or not np.isfinite(counts).all()
        or not 0 < levels[0] <= levels[-1] < lags[-1]
        or (np.diff(levels) <= 0).any()
        or (counts <= 0).any()
        or (counts != np.floor(counts)).any()
        or times.empty
        or times.isna().any()
    ):
        raise ValueError("Invalid replay dates or intermediate delay distribution")
    dates = pd.Index(times.unique()).sort_values()
    quantiles = (np.random.default_rng(0).permutation(len(dates)) + 0.5) / len(dates)
    cumulative = counts.cumsum()
    selected = levels[np.searchsorted(cumulative, quantiles * cumulative[-1])]
    lookup = {
        date: knowledge_ceiling(date, boundary=boundary, horizon=horizon, lag=lag)
        for date, lag in zip(dates, selected, strict=True)
    }
    return times.map(lookup)


def _cohorts(graph):
    """Do not replicate outcomes or treat a delayed request as a fresh label."""
    task = graph.task
    history = completed_history.CohortNormalizedHistory().fit(
        graph.ledger,
        entity=task.entity_col,
        timestamp=task.time_col,
        target=task.target_col,
        horizon=task.timedelta,
    )
    keys = graph.clocks[["entity", "observed"]].rename(
        columns={"entity": "__event_entity", "observed": "__event_cutoff"}
    )
    ids, _ = pd.factorize(pd.MultiIndex.from_frame(keys), sort=False)
    distinct = keys.drop_duplicates().reset_index(drop=True)
    return (
        history.transform(distinct, phase_boundary=graph.boundary)
        .iloc[ids]
        .reset_index(drop=True)
    )


class ReplayGraph(SharedGraph):
    """Reuse the base reductions with a separate observation and forecast clock."""

    # Direct clock helpers can run before requests have populated the plan.
    interior: tuple[tuple[float, int], ...] = ()

    def __init__(
        self, *args, budget, foundation=False, plan=None, spread=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.budget = budget
        self.foundation = foundation
        self.plan = plan
        self.spread = spread
        self.boundary = pd.Timestamp(self.source.manifest[self.phase + "_cutoff"])

    def training_clocks(self, times):
        """One observed time per historical request and replay lag."""
        observed = []
        for i, lag in enumerate(self.lags):
            if i == 1 and self.interior:
                observed.append(
                    spread_clocks(
                        times,
                        boundary=self.boundary,
                        horizon=self.task.timedelta,
                        lags=self.lags,
                        interior=self.interior,
                    )
                )
                continue
            if lag == 0:
                observed.append(times)
                continue
            lookup = {
                x: knowledge_ceiling(
                    x, boundary=self.boundary, horizon=self.task.timedelta, lag=lag
                )
                for x in times.unique()
            }
            observed.append(times.map(lookup))
        return observed

    def requests(self):
        if (self.phase == "outer") != (self.plan is not None):
            raise ValueError(
                "Discover on inner data and freeze the plan for outer data"
            )
        tr, ev = super().requests()
        self.ledger = tr
        task = self.task
        self.lags = (
            self.plan.lags
            if self.plan
            else schedule(
                ev[task.time_col], boundary=self.boundary, horizon=task.timedelta
            )
        )
        # Bound the entire augmented fit, including repeated labels. Leave
        # every mature outcome in historical_labels for the as-of joins.
        cap = min(self.budget.rows, 4000 if self.foundation else 100_000)
        per_lag = cap // len(self.lags)
        if per_lag < 2 or len(ev) > 180_000:
            raise ReplayUnavailable("Replay exceeds the request budget")
        self.interior = self.plan.interior if self.plan else ()
        if self.spread and self.plan is None:
            self.interior = interior_delays(
                ev[task.time_col],
                boundary=self.boundary,
                horizon=task.timedelta,
                lags=self.lags,
            )
        ids = recovery_context.draw(
            task, tr, np.arange(len(tr)), per_lag, self.budget.seed
        )
        sample = tr.iloc[ids].reset_index(drop=True)
        times = sample[task.time_col]
        observed = self.training_clocks(times)
        observed.append(ev[task.time_col].clip(upper=self.boundary))
        train = pd.concat([sample] * len(self.lags), ignore_index=True)
        keys = pd.concat(
            [
                train[[task.entity_col, task.time_col]],
                ev[[task.entity_col, task.time_col]],
            ],
            ignore_index=True,
        )
        self.clocks = pd.DataFrame(
            dict(
                entity=keys[task.entity_col].astype("int64"),
                forecast=keys[task.time_col],
                observed=pd.concat(observed, ignore_index=True),
            )
        )
        if (
            self.clocks.isna().any().any()
            or self.clocks.observed.gt(self.boundary).any()
            or self.clocks.observed.gt(self.clocks.forecast).any()
        ):
            raise ValueError("Invalid replay clocks")
        self.delay = (
            (self.clocks.forecast - self.clocks.observed) / task.timedelta
        ).to_numpy()
        self.n = len(keys)
        self.sql("DROP TABLE IF EXISTS ordered_q")
        self.sql("DROP TABLE q")
        q = pd.DataFrame(
            dict(
                rid=np.arange(self.n),
                entity=self.clocks.entity,
                cut=self.clocks.observed.astype("datetime64[ns]").astype("int64"),
            )
        )
        self.con.register("replay_requests", q)
        self.sql("CREATE TEMP TABLE q AS SELECT * FROM replay_requests")
        if self.n > 180_000:
            self.sql("""CREATE TEMP TABLE ordered_q AS SELECT *,
                row_number() OVER (ORDER BY entity,rid)-1 AS seq FROM q ORDER BY entity,rid""")
        self.positions = {"replay": np.arange(len(train))}
        self.support = {"replay": np.tile(ids, len(self.lags))}
        return train, ev

    def roots(self):
        """Compute age at forecast only for timestamp values visible at the snapshot."""
        root = self.root
        fields = [
            f.name
            for f in root.schema
            if pa.types.is_timestamp(f.type)
            and f.name not in {root.pk, root.clock, *root.parents}
        ][:4]
        names = (["tenure"] if root.clock else []) + [
            f"observed_age_{i}" for i in range(len(fields))
        ]
        if root.clock:
            fields.insert(0, root.clock)
        if not fields:
            return pd.DataFrame(index=range(self.n))
        terms = []
        for key, name in zip(fields, names, strict=True):
            clock = f"epoch_ns(a.{col(key)})"
            terms.append(
                f"CASE WHEN {clock}<q.cut THEN (q.cut-{clock})/{DAY} END AS {name}"
            )
        ages = self.frame(f"""SELECT q.rid, {", ".join(terms)} FROM q LEFT JOIN {root.node} a
            ON a.{col(root.pk)}=q.entity AND a.__kr_ready < q.cut""")
        return ages.add(self.delay * self.days, axis=0)

    def features(self, *, base=None):
        x, tr, ev = self.materialize()
        if self.plan and tuple(self.edges) != tuple(self.plan.edges):
            raise ValueError("Changed relationship paths across snapshots")
        if self.plan:
            base = self.plan.columns
        if base is None:
            base = [c for c in x if x[c].iloc[: len(tr)].nunique(dropna=False) > 1]
        selected = [c for c in base if not c.startswith(("root_", "observed_age_"))]
        selected.extend(c for c in x if c.startswith("observed_age_"))
        parts = [
            x[selected],
            pd.DataFrame({"source_delay": self.delay.astype("float32")}),
        ]
        for i in range(len(self.edges)):
            prefix = f"p{i}_"
            if prefix + "last" not in x:
                continue
            support = base_reliability.observation_support(
                count=x[prefix + "n"],
                recent=x[prefix + "recent"],
                last=x[prefix + "last"],
                delay=self.delay,
                horizon=self.days,
            )
            if prefix + "recent_rate" in selected:
                support = support.drop(columns="recent_fraction")
            parts.append(support.add_prefix(f"support_{i}_"))
        # The normalized trajectory assumes a fixed maturity horizon. When a
        # task declares its own availability clock use the native ledger only.
        cohort = (
            self.plan.cohort
            if self.plan
            else (not self.task.label_available_at and len(self.ledger) <= 100_000)
        )
        if cohort:
            if self.task.label_available_at or len(self.ledger) > 150_000:
                raise ReplayUnavailable("Cannot preserve the complete cohort ledger")
            parts.append(_cohorts(self))
        relation = (
            self.plan.relationship if self.plan else replay_relationships.discover(self)
        )
        if relation:
            try:
                parts.append(replay_relationships.transform(self, relation))
            except replay_relationships.UnsupportedRelationship as exc:
                if self.plan:
                    raise ReplayUnavailable(str(exc)) from exc
                relation = None
        self.plan = ReplayPlan(
            tuple(self.lags),
            tuple(selected),
            tuple(self.edges),
            cohort,
            relation,
            self.interior,
        )
        if any(not p.index.equals(pd.RangeIndex(self.n)) for p in parts):
            raise ValueError("Unaligned replay features")
        out = pd.concat(parts, axis=1).astype("float32")
        if out.columns.has_duplicates or self.task.target_col in out:
            raise ValueError("Invalid replay schema")
        return out, tr, ev


def dependencies():
    return (
        completed_history,
        replay_relationships,
        base_reliability,
        relationship_state,
    )


@contextmanager
def _phase(
    source,
    name,
    spill,
    *,
    budget,
    learner,
    threads,
    memory,
    audit,
    base=None,
    plan=None,
    spread=False,
):
    graph = ReplayGraph(
        source,
        name,
        spill,
        threads=min(threads, 4),
        memory=memory,
        budget=budget,
        foundation=learners.bounded(learner),
        plan=plan,
        spread=spread,
    )
    try:
        try:
            x, train, ev = graph.features(base=base)
        finally:
            graph.con.close()
        if (source.task.target_col in ev) != (name == "inner"):
            raise ValueError("Expected masked evaluation")
        yield recovery_search.Phase(
            source, graph, x, train, ev, {"replay": list(x)}, learner, threads, audit
        )
    finally:
        graph.backing.cleanup()


_SPEC = recovery_search.Candidate("replay", "replay")


def _compare(ordinary, replay, selection, seed):
    src, ev = ordinary.source, ordinary.evaluation
    cal = fast_selection.calibration_mask(ev[src.task.entity_col].to_numpy())
    specs = {k: recovery_search.Candidate(**v) for k, v in selection["specs"].items()}
    reference = {k: ordinary.predict(spec, seed=seed) for k, spec in specs.items()}
    # Confirmation must use the branch chosen without confirmation labels.
    reference_cal = reference
    if selection["chosen"] == "control":
        view = (
            "base" if selection["calibration_control"] == "baseline" else "propagated"
        )
        if any(spec.view != view for spec in specs.values()):
            reference_cal = {
                k: ordinary.predict(replace(spec, view=view), seed=seed)
                for k, spec in specs.items()
            }
    forecast = replay.predict(_SPEC, seed=seed)
    # Hold the incumbent's full-split weights fixed across seeds. Only the
    # independent confirmation comparison re-estimates weights on calibration.
    locked = fast.blend(reference, selection["weights"])
    evidence = recovery_context.admit(
        src,
        ev,
        {"incumbent": locked},
        {"replay": forecast},
        cal,
        reference_cal=reference_cal,
    )
    return dict(
        seed=seed,
        reference=float(src.metric(ev[src.task.target_col].to_numpy(), locked)),
        replay=float(src.metric(ev[src.task.target_col].to_numpy(), forecast)),
        gate=evidence,
    )


def challenge(ordinary, selection, *, memory, spill, spread=False):
    """One fixed challenger must clear the existing paired tests on all seeds."""
    audit = {}
    try:
        # Skip synchronized forecasts before opening another graph or label ledger.
        task = ordinary.source.task
        schedule(
            ordinary.evaluation[task.time_col],
            boundary=ordinary.source.manifest["inner_cutoff"],
            horizon=task.timedelta,
        )
        with _phase(
            ordinary.source,
            "inner",
            spill,
            budget=ordinary.graph.budget,
            learner=ordinary.learner,
            threads=ordinary.threads,
            memory=memory,
            audit=audit,
            base=ordinary.groups["base"],
            spread=spread,
        ) as replay:
            pd.testing.assert_frame_equal(replay.evaluation, ordinary.evaluation)
            seeds = [
                _compare(ordinary, replay, selection, ordinary.graph.budget.seed + i)
                for i in range(3)
            ]
            accepted = all(row["gate"]["accepted"] for row in seeds)
            return dict(
                accepted=accepted,
                reason="all_seeds_passed" if accepted else "insufficient_evidence",
                plan=asdict(replay.graph.plan),
                columns=replay.groups["replay"],
                rows=len(replay.train),
                seeds=seeds,
                audit=audit,
            )
    except ReplayUnavailable as error:
        return dict(accepted=False, reason=str(error))


def forecast(source, decision, spill, **kwargs):
    """Refit a frozen, admitted replay configuration on the masked outer bundle."""
    if not decision["accepted"]:
        raise ValueError("Replay was not admitted")
    with _phase(
        source, "outer", spill, plan=ReplayPlan(**decision["plan"]), **kwargs
    ) as phase:
        if decision["columns"] != phase.groups["replay"]:
            raise ValueError("Replay columns changed across phases")
        task = source.task
        frame = phase.evaluation[[task.entity_col, task.time_col]].copy()
        frame["prediction"] = phase.predict(_SPEC)
        return frame, dict(
            eligible=len(phase.graph.ledger),
            materialized=len(phase.train),
            queries=len(frame),
        )
