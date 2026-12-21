"""Prospective, name-independent selection for the versioned submission candidate.

Only the inner phase can choose a policy. Forecasts from the two earlier blocks
are reconstructed at their own cutoffs, without a registry or stored recipes.
This candidate is separate from promotion of a new package default.
"""

from copy import copy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import (
    cohort_calibration,
    context_median,
    fast,
    fast_selection,
    forecast_support,
    history_portfolio,
    learners,
    recovery_graph,
    recovery_search,
    replay_execution,
    replay_safeguards as guard,
    snapshot_replay as replay,
)

PROFILE = "kurversc-0.3.0-rc1"


def sources():
    return [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                cohort_calibration,
                forecast_support,
                replay_execution,
                guard,
                context_median,
                history_portfolio,
            )
        ),
    ]


def select(phase):
    return recovery_search.choose(phase, alternatives=_alternatives)


def _alternatives(phase, reference, *, portable=False):
    """One extra bounded portfolio, screened on calibration entities only."""
    t = phase.source.task
    cut = pd.Timestamp(phase.source.manifest["inner_cutoff"])
    if (phase.graph.foundation and not portable) or phase.evaluation[
        t.time_col
    ].max() > cut:
        return
    C = recovery_search.Candidate
    if t.definition.kind == "classification":
        if "compact" in phase.groups:
            specs = [C("compact", support) for support in history_portfolio.SUPPORTS]
            yield (
                "compact_history",
                list(recovery_search.unique(specs, phase.groups, phase.graph.support)),
            )
        return
    if portable:
        from . import median_challenger

        # Freeze one distribution family using only the two training supports.
        labels = phase.train[t.target_col]
        families = [
            median_challenger.proposal(
                labels.iloc[phase.graph.positions[key]], learner=phase.learner
            )
            for key in ("screen_pool", "pool")
        ]
        if families[0] and families[0] == families[1]:
            view = "compact" if "compact" in phase.groups else "joint"
            yield families[0], [C(view, "pool", True, families[0])]
            return
        if not learners.can_order(phase.learner):
            return
        if phase.graph.foundation or not learners.supports(phase.learner, "ordered"):
            view = "compact" if "compact" in phase.groups else "joint"
            yield "ordered_distribution", [C(view, "pool", True, "ordered")]
            return
    if "rates" in phase.groups or not learners.supports(phase.learner, "ordered"):
        return
    times = phase.train[t.time_col]
    if times.iloc[phase.graph.positions["screen_pool"]].nunique() < 3:
        return
    if not phase.graph.projected and len(times) <= 4 * phase.graph.budget.screen_rows:
        # Use only the view selected by the calibration fold.
        key = max(reference["weights"], key=reference["weights"].get)
        view = key.split("-")[0]
        if view not in phase.groups:
            view = "base"
        yield "context_median", [C(view, "pool", True, "context_median")]
    elif "compact" in phase.groups:
        yield "compact_distribution", [C("compact", "ordered", True, "ordered")]


def windows(source, ledger, dates):
    """Construct two nonoverlapping sets of released, complete outcomes."""
    t = source.task
    cut = pd.Timestamp(source.manifest["inner_cutoff"])
    span = dates.max() - cut + t.timedelta
    if t.label_available_at or span <= t.timedelta or ledger.empty:
        raise replay.ReplayUnavailable("Unsupported release schedule")
    last = min(cut, ledger[t.time_col].max() + t.timedelta)
    for step in (2, 1):
        start = last - step * span
        stop = start + span
        train = source.mature_labels(ledger, start).reset_index(drop=True)
        mask = (ledger[t.time_col] >= start) & (
            ledger[t.time_col] + t.timedelta <= stop
        )
        query = ledger.loc[mask].reset_index(drop=True)
        if (
            len(train) < 2
            or len(query) < 2
            or (
                t.definition.kind == "classification"
                and min(train[t.target_col].nunique(), query[t.target_col].nunique())
                < 2
            )
        ):
            raise replay.ReplayUnavailable("Two usable historical periods required")
        yield start, train, query


def _censor(graph, cut):
    # Build dependencies once, then apply the inherited ancestor clocks.
    for relation in graph.db.values():
        graph.build(relation)
    for relation in graph.db.values():
        name = relation.node + "_historical"
        graph.sql(
            f"CREATE TEMP VIEW {name} AS SELECT * FROM {relation.node} WHERE __kr_ready < {cut.value}"
        )
        relation.node = name


def _past(ordinary, selection, cut, train, query, memory, spill):
    source = copy(ordinary.source)
    source.manifest = dict(source.manifest, inner_cutoff=str(cut))
    t = source.task
    keys = [t.entity_col, t.time_col]
    budget = ordinary.graph.budget
    seeds = range(budget.seed, budget.seed + 3)
    specs = {k: recovery_search.Candidate(**v) for k, v in selection["specs"].items()}
    kwargs = dict(
        threads=min(4, ordinary.threads),
        memory=memory,
        budget=budget,
        foundation=learners.bounded(ordinary.learner),
    )
    with TemporaryDirectory(dir=spill.parent) as folder:
        path = Path(folder)
        train.to_parquet(path / "train_table.parquet", index=False)
        hidden = query[keys].copy()
        hidden[t.target_col] = 0.0
        hidden.to_parquet(path / "eval_table.parquet", index=False)
        for cls in (recovery_graph.RecoveryGraph, replay.ReplayGraph):
            graph = cls(source, "inner", path / "spill", **kwargs)
            try:
                graph.path = path
                _censor(graph, cut)
                if cls is recovery_graph.RecoveryGraph:
                    x, tr, ev, _ = graph.features(
                        recovery_graph.propagation_plan(
                            getattr(ordinary.graph, "relational_search", None)
                        ),
                        None,
                        True,
                    )
                    fields = selection["columns"]
                    if any(not set(c) <= set(x) for c in fields.values()):
                        raise replay.ReplayUnavailable(
                            "Previous ordinary schema unavailable"
                        )
                else:
                    x, tr, ev = graph.features(base=ordinary.groups["base"])
                    fields = {"replay": list(x)}
                if t.target_col in x or not ev[keys].equals(query[keys]):
                    raise ValueError("Invalid historical query alignment")
                phase = recovery_search.Phase(
                    source,
                    graph,
                    x,
                    tr,
                    ev,
                    fields,
                    ordinary.learner,
                    ordinary.threads,
                    {},
                )
                if cls is recovery_graph.RecoveryGraph:
                    baseline = np.column_stack(
                        [
                            fast.blend(
                                {k: phase.predict(c, seed=s) for k, c in specs.items()},
                                selection["weights"],
                            )
                            for s in seeds
                        ]
                    )
                else:
                    groups = guard.coverage(
                        train[t.entity_col], query[t.entity_col], x.iloc[len(tr) :]
                    )
                    matched = np.column_stack(
                        [phase.predict(replay._SPEC, seed=s) for s in seeds]
                    )
                del phase, x
            finally:
                graph.con.close()
                graph.backing.cleanup()
    return guard.Period(
        cut,
        query[t.time_col].max() + t.timedelta,
        query[t.entity_col].to_numpy(),
        groups,
        query[t.target_col].to_numpy(float),
        baseline,
        matched,
    )


def _cohort_evidence(block, train, query, t, rule):
    cal = cohort_calibration.CohortCalibration.fit(
        train[t.time_col],
        train[t.target_col],
        boundary=block.start,
        horizon=t.timedelta,
    )
    effects = []
    for a, b in zip(block.baseline.T, block.replay.T, strict=True):
        p = rule.predict(a, b, block.groups)
        q = cal.predict(query[t.time_col], p, complete=True)
        effects.append(
            fast_selection.paired_evidence(
                "regression", block.target, p, q, block.entities
            )
        )
    return effects


def challenge(ordinary, selection, *, memory, spill, spread=False):
    src = ordinary.source
    t = src.task
    dates = ordinary.evaluation[t.time_col]
    before = pd.Timestamp(src.manifest["inner_cutoff"])
    try:
        replay.schedule(dates, boundary=before, horizon=t.timedelta)
        if (
            spread
            or ordinary.graph.projected
            or any(
                v["view"] not in {"base", "propagated", "events", "joint", "shared"}
                for v in selection["specs"].values()
            )
        ):
            raise replay.ReplayUnavailable(
                "Historical controls unavailable on this view"
            )
        ledger = src.mature_labels(
            pd.read_parquet(src.root / "inner/train_table.parquet"), before
        )
        periods = list(windows(src, ledger, dates))
        past = [_past(ordinary, selection, *args, memory, spill) for args in periods]
        rule, evidence = guard.screen(t.definition.kind, past, before=before)
        log = dict(
            rule=asdict(rule),
            history=evidence,
            periods=[
                dict(start=str(b.start), released=str(b.released), rows=len(b.target))
                for b in past
            ],
        )
        if not rule.weight:
            return dict(accepted=False, reason=evidence["reason"], **log)
        # The policy uses a prospective temporal screen. Record uncertainty
        # independently. A research run never promotes the package default.
        adjust = False
        if t.definition.kind == "regression":
            effects = [
                _cohort_evidence(b, tr, q, t, rule)
                for b, (_, tr, q) in zip(past, periods, strict=True)
            ]
            log["cohort_checks"] = effects
            adjust = all(c["passed"] for period in effects for c in period)
        with replay._phase(
            src,
            "inner",
            spill,
            budget=ordinary.graph.budget,
            learner=ordinary.learner,
            threads=ordinary.threads,
            memory=memory,
            audit={},
            base=ordinary.groups["base"],
        ) as phase:
            plan = asdict(phase.graph.plan)
            columns = phase.groups["replay"]
        return dict(
            accepted=True,
            reason="consistent_history",
            method="historical_replay",
            plan=plan,
            columns=columns,
            cohort=adjust,
            **log,
        )
    except replay.ReplayUnavailable as error:
        return dict(accepted=False, reason=str(error))


def forecast(source, decision, spill, **kwargs):
    rule = guard.Rule(**decision["rule"])
    t = source.task
    with replay._phase(
        source, "outer", spill, plan=replay.ReplayPlan(**decision["plan"]), **kwargs
    ) as phase:
        if phase.groups["replay"] != decision["columns"]:
            raise ValueError("Replay schema changed")
        history = phase.graph.ledger
        ev = phase.evaluation
        frame = ev[[t.entity_col, t.time_col]].copy()
        groups = guard.coverage(
            history[t.entity_col], ev[t.entity_col], phase.x.iloc[len(phase.train) :]
        )
        plan = replay_execution.required_forecasts(
            rule, lead_mixture=False, groups=groups
        )
        values = phase.predict(replay._SPEC) if plan.replay else np.zeros(len(ev))
        frame["group"] = groups
        frame["replayed"] = values
        if decision["cohort"]:
            cal = cohort_calibration.CohortCalibration.fit(
                history[t.time_col],
                history[t.target_col],
                boundary=phase.graph.boundary,
                horizon=t.timedelta,
            )
            frame.attrs["calibration"] = cal
        if not plan.ordinary:
            frame["prediction"] = _apply(frame, rule, values, t)
            frame.attrs.clear()
            frame = frame[[t.entity_col, t.time_col, "prediction"]]
        return frame, dict(
            eligible=len(history),
            materialized=len(phase.train),
            queries=len(ev),
            coverage=pd.Series(groups).value_counts().to_dict(),
            required=asdict(plan),
        )


def _apply(frame, rule, base, t):
    values = rule.predict(base, frame["replayed"].to_numpy(), frame["group"].to_numpy())
    if "calibration" in frame.attrs:
        return frame.attrs["calibration"].predict(
            frame[t.time_col], values, complete=True
        )
    return values


def combine(phase, selection, specs, predictions, partial, timings):
    t = phase.source.task
    weights = selection["weights"]
    relative = {k: c for k, c in specs.items() if c.estimator == "relative"}
    if relative and len(relative) < len(specs):
        graph = phase.graph
        mix, info = forecast_support.supported_blend(
            predictions,
            weights,
            training_exposures={
                k: graph.exposure[graph.positions[c.support]]
                for k, c in relative.items()
            },
            query_exposure=graph.exposure[len(phase.train) :],
        )
        timings["exposure_support"] = info
    else:
        mix = fast.blend(predictions, weights)
    if partial is None:
        return mix
    keys = [t.entity_col, t.time_col]
    if not partial[keys].equals(phase.evaluation[keys]):
        raise ValueError("Ordinary and replay keys differ")
    return _apply(partial, guard.Rule(**selection["snapshot_replay"]["rule"]), mix, t)
