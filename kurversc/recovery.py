"""Opt-in staged search using one masked relational matrix per phase."""

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import learners

from graphreduce import (
    request_propagation as fast_propagation,
    request_graph,
    request_rates as recovery_rates,
    request_events as recovery_events,
)
from . import (
    fast,
    fast_graph,
    fast_learners,
    fast_search,
    fast_selection,
    modeling,
    ordered_regression,
    ordinal_regression,
    recovery_context,
    recovery_graph,
    recovery_search,
    task_source,
)


def run(
    context,
    output,
    *,
    learner,
    budget=recovery_context.Budget(),
    threads=4,
    memory="5GiB",
    events=True,
    base_rate_features=False,
    snapshot_replay=False,
    spread_replay=False,
    adaptive_features=False,
    candidate_policy=None,
    export_challengers=False,
):
    learner = learners.resolve(learner, threads=threads)
    start = perf_counter()
    snapshot_replay = snapshot_replay or spread_replay or candidate_policy is not None
    if threads < 1:
        raise ValueError("Positive thread count required")
    source = task_source.ContextTaskSource(Path(context))
    task = source.task
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    foundation = learners.bounded(learner)
    relational_search = getattr(candidate_policy, "relational_search", None)
    propagation = recovery_graph.propagation_plan(relational_search, ranking=True)
    profile = None
    timings = {}
    sources = [Path(__file__)] + [
        Path(m.__file__)
        for m in (
            fast,
            fast_graph,
            request_graph,
            fast_learners,
            fast_propagation,
            fast_search,
            fast_selection,
            modeling,
            ordered_regression,
            ordinal_regression,
            recovery_context,
            recovery_events,
            recovery_graph,
            recovery_search,
            task_source,
        )
    ]
    if snapshot_replay:
        try:
            from . import snapshot_replay as replay
        except ImportError as error:
            raise ImportError(
                "--snapshot-replay needs GraphReduce with base_reliability and relationship_state"
            ) from error
        sources.extend(Path(m.__file__) for m in (replay, *replay.dependencies()))
    sources.extend(learners.source_files(learner))
    if candidate_policy is not None:
        sources.extend(candidate_policy.sources())
    hashes = {p.name: fast.digest(p) for p in sources}
    feature_plan = None
    if adaptive_features:
        from graphreduce import request_features as recovery_features
        from . import adaptive_search

        for module in (adaptive_search, recovery_features, recovery_features.library()):
            path = Path(module.__file__)
            hashes[path.name] = fast.digest(path)
    scale = None
    if base_rate_features:
        for module in (recovery_rates, recovery_rates.library()):
            path = Path(module.__file__)
            hashes[path.name] = fast.digest(path)
    settings = learners.settings(learner)
    if settings.get("model_path"):
        settings["checkpoint_sha256"] = fast.digest(Path(settings["model_path"]))
    common = dict(
        learner=learner.name,
        budget=asdict(budget),
        settings=settings,
        threads=threads,
        memory=memory,
    )
    needed = None
    decision = None
    selected = None
    partial = None
    for name in ("inner", "outer"):
        phase_start = perf_counter()
        if name == "outer" and decision and decision["accepted"]:
            audit = {}
            try:
                predict = (
                    replay.forecast
                    if candidate_policy is None
                    else candidate_policy.forecast
                )
                frame, rows = predict(
                    source,
                    decision,
                    output / "spill",
                    budget=budget,
                    learner=learner,
                    threads=threads,
                    memory=memory,
                    audit=audit,
                )
            except replay.ReplayUnavailable as error:
                # The outer stream may have outgrown a complete-history budget.
                # Reuse the frozen fallback without a second round of selection.
                decision.update(
                    accepted=False, reason="outer_unavailable", detail=str(error)
                )
                selected["forecast"] = selected["chosen"]
                (output / "selection.json").write_text(
                    json.dumps(selected, indent=2, allow_nan=False) + "\n"
                )
            else:
                timings.update(
                    outer_rows=rows,
                    outer_learners=audit,
                    outer_replay=perf_counter() - phase_start,
                )
                if "prediction" in frame:
                    frame.to_parquet(output / "predictions.parquet", index=False)
                    continue
                partial = frame
        graph = recovery_graph.RecoveryGraph(
            source,
            name,
            output / "spill",
            threads=min(4, threads),
            memory=memory,
            budget=budget,
            foundation=foundation,
            needed=needed,
        )
        try:
            try:
                x, tr, ev, profile = graph.features(
                    propagation,
                    profile,
                    events,
                    adaptive=adaptive_features and name == "inner",
                    feature_plan=feature_plan,
                )
                if base_rate_features:
                    if name == "inner":
                        scale = recovery_rates.discover(graph)
                    if scale is not None:
                        x = recovery_rates.augment(graph, x, propagation, scale)
                prepare = getattr(candidate_policy, "prepare", None)
                if prepare is not None:
                    x = prepare(
                        graph,
                        x,
                        tr,
                        ev,
                        propagation,
                        selected if name == "outer" else None,
                        learner=learner,
                    )
            finally:
                graph.con.close()
            if len(x) != len(tr) + len(ev) or (task.target_col in ev) != (
                name == "inner"
            ):
                raise ValueError("Invalid masked feature matrix")
            timings[name + "_features"] = perf_counter() - phase_start
            timings[name + "_rows"] = dict(
                eligible=graph.available, materialized=len(tr), queries=len(ev)
            )
            audit = timings[name + "_learners"] = {}
            if name == "inner":
                columns = [
                    k for k in x if x[k].iloc[: len(tr)].nunique(dropna=False) > 1
                ]
                feature_plan = graph.feature_plan
                extra = feature_plan.specs if feature_plan else {}
                graph.relational_search = relational_search
                graph.change_columns = (
                    propagation.change_columns(columns)
                    if relational_search == "change"
                    else []
                )
                groups = recovery_search.views(
                    [
                        k
                        for k in columns
                        if k not in extra and k not in graph.change_columns
                    ],
                    propagation.describe()["columns"],
                )
                if feature_plan:
                    varying = set(columns)
                    graph.varying_extras = [k for k in extra if k in varying]
                phase = recovery_search.Phase(
                    source, graph, x, tr, ev, groups, learner, threads, audit
                )
                if (
                    export_challengers
                    and not foundation
                    and task.definition.kind == "classification"
                ):
                    phase.validation_forecasts = {}
                selected = (
                    recovery_search.choose(phase)
                    if candidate_policy is None
                    else candidate_policy.select(phase)
                )
                if snapshot_replay:
                    start_replay = perf_counter()
                    challenge = (
                        replay.challenge
                        if candidate_policy is None
                        else candidate_policy.challenge
                    )
                    decision = challenge(
                        phase,
                        selected,
                        memory=memory,
                        spill=output / "spill",
                        spread=spread_replay,
                    )
                    timings["inner_replay"] = perf_counter() - start_replay
                    selected["snapshot_replay"] = decision
                    selected["forecast"] = (
                        decision.get("method", "snapshot_replay")
                        if decision["accepted"]
                        else selected["chosen"]
                    )
                    print("snapshot replay", decision["reason"], flush=True)
                if base_rate_features:
                    selected["rate_scale"] = scale
                selected.update(
                    common,
                    edges=graph.edges,
                    categorical=graph.categorical,
                    profile=profile,
                    propagation=propagation.describe(),
                )
                specs = {
                    k: recovery_search.Candidate(**s)
                    for k, s in selected["specs"].items()
                }
                used = {
                    k for c in specs.values() for k in recovery_search.fields(c, groups)
                }
                selected["n_columns"] = len(used)
                if export_challengers and phase.validation_forecasts is not None:
                    from .portable_candidate import export_inner

                    export_inner(phase, selected, specs, output)
                if feature_plan:
                    selected["feature_plan"] = feature_plan.describe()
                    feature_plan = feature_plan.restrict(used)
                    selected["replayed_extras"] = (
                        list(feature_plan.specs) if feature_plan else []
                    )
                needed = {c.support for c in specs.values()}
                events = any(k.startswith("event") for k in used)
                if selected.get("companion_columns"):
                    needed.add("pool")
                    events = True
                if not any(c.view == "rates" for c in specs.values()):
                    scale = None
                if (
                    scale is None
                    and not selected.get("companion_columns")
                    and used.isdisjoint(propagation.describe()["columns"])
                    and not (feature_plan and feature_plan.routes)
                ):
                    propagation = None
                elif (
                    relational_search
                    and scale is None
                    and not selected.get("companion_columns")
                ):
                    propagation = propagation.restrict(used, feature_plan)
                if relational_search:
                    selected["relational_search"] = relational_search
                    if events and not selected.get("companion_columns"):
                        events = frozenset(k for k in used if k.startswith("event"))
                (output / "selection.json").write_text(
                    json.dumps(selected, indent=2, allow_nan=False) + "\n"
                )
                if decision and decision["accepted"]:
                    print("decision snapshot_replay", decision["reason"], flush=True)
                else:
                    print(
                        "decision",
                        selected["chosen"],
                        (
                            selected["adaptive"]["gate"]
                            if selected["chosen"] == "adaptive"
                            else selected["gate"]
                        )["reason"],
                        selected["weights"],
                        flush=True,
                    )
            else:
                if (
                    graph.edges != selected["edges"]
                    or graph.categorical != selected["categorical"]
                ):
                    raise ValueError("Schema shift between inner and outer")
                phase = recovery_search.Phase(
                    source,
                    graph,
                    x,
                    tr,
                    ev,
                    selected["columns"],
                    learner,
                    threads,
                    audit,
                )
                if selected.get("companion_columns"):
                    from .portable_candidate import export_matrix

                    export_matrix(phase, selected["companion_columns"], output, "outer")
                predictions = {k: phase.predict(c) for k, c in specs.items()}
                frame = ev[[task.entity_col, task.time_col]].copy()
                if frame.duplicated().any():
                    raise ValueError("Duplicate forecast keys")
                if candidate_policy is None:
                    frame["prediction"] = fast.blend(predictions, selected["weights"])
                else:
                    frame["prediction"] = candidate_policy.combine(
                        phase, selected, specs, predictions, partial, timings
                    )
                if not np.isfinite(frame["prediction"]).all():
                    raise ValueError("Nonfinite forecast")
                frame.to_parquet(output / "predictions.parquet", index=False)
            del phase, x, tr, ev
        finally:
            graph.backing.cleanup()
        del graph
        gc.collect()
    receipt = dict(
        profile="recovery-v2" if candidate_policy is None else candidate_policy.PROFILE,
        status="completed",
        heldout_targets_used=False,
        context_sha256=source.identity_digest,
        source_hashes=hashes,
        stages=selected,
        predictions_sha256=fast.digest(output / "predictions.parquet"),
        timings=timings,
        elapsed_seconds=perf_counter() - start,
    )
    (output / "portable-results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    return receipt


def cli_learner(p, a):
    if a.model_path and a.model_backend != "tabpfn_v3_5":
        p.error("--model-path is specific to TabPFN")
    if a.estimators is not None and a.estimators < 1:
        p.error("Positive ensemble size required")
    if a.model_backend in (learners.DEFAULT_BACKEND, "sklearn"):
        if a.device or a.estimators is not None:
            p.error("Device and estimators are specific to foundation models")
        learner = learners.resolve(a.model_backend, threads=a.threads)
    elif a.model_backend == "tabpfn_v3_5":
        learner = fast_learners.TabPFN35(
            a.device or "auto", a.estimators or 2, a.model_path
        )
    else:
        learner = fast_learners.KumoTabular(a.device or "auto", a.estimators or 2)
    return learner


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    learners.add_learner_arguments(p)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--memory", default="5GiB")
    p.add_argument("--rows", type=int, default=250000, help="Maximum fit rows")
    p.add_argument("--finalists", type=int, default=3)
    p.add_argument("--no-events", action="store_true")
    p.add_argument(
        "--adaptive-features",
        action="store_true",
        help="Test bounded relational ages, payloads and reductions with learner-specific view selection",
    )
    replay_mode = p.add_mutually_exclusive_group()
    replay_mode.add_argument(
        "--snapshot-replay",
        action="store_true",
        help="Validate a delayed-history challenger with GraphReduce observation and group features",
    )
    replay_mode.add_argument(
        "--spread-replay",
        action="store_true",
        help="Validate replay with intermediate delays spread across training dates",
    )
    p.add_argument(
        "--base-rate-features",
        action="store_true",
        help="Consider GraphReduce peer rates and a relative log target on nonnegative regression",
    )
    a = p.parse_args(argv)
    learner = cli_learner(p, a)
    run(
        a.context,
        a.output,
        learner=learner,
        threads=a.threads,
        memory=a.memory,
        budget=recovery_context.Budget(rows=a.rows, finalists=a.finalists),
        events=not a.no_events,
        base_rate_features=a.base_rate_features,
        snapshot_replay=a.snapshot_replay,
        spread_replay=a.spread_replay,
        adaptive_features=a.adaptive_features,
    )


if __name__ == "__main__":
    main()
