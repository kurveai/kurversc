"""Masked, two-phase graph search using one shared matrix per phase and a selected learner."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import learners
from kurversc.task_source import ContextTaskSource
from .fast_graph import SharedGraph
from . import fast_selection


# Each candidate sees the same point-in-time rows. The pool includes a one-frame
# policy and a policy that ignores historical target features.
POLICIES = {
    "shallow": (0, True),
    "pooled": (0, True),
    "signals": (0, False),
    "recent": (1, False),
}
SEEDS = (0, 1)


def digest(path):
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def fit_models(
    source,
    graph,
    x,
    train,
    test,
    columns=None,
    *,
    threads=8,
    learner=learners.DEFAULT_BACKEND,
):
    adapter = learners.resolve(learner, threads=threads)
    task = source.task
    kind = task.definition.kind
    classification = kind == "classification"
    origin = train[task.time_col]
    y = train[task.target_col].astype(float)
    if columns is None:
        columns = list(
            x.iloc[: len(train)].nunique(dropna=False).loc[lambda s: s > 1].index
        )
    if set(columns) - set(x):
        raise ValueError("Feature schema changed after validation")
    predictions, elapsed = {}, {}
    for name, (frames, history) in POLICIES.items():
        if name == "shallow" and not hasattr(adapter, "fit_policy"):
            continue
        start = perf_counter()
        features = [k for k in columns if history or not k.startswith("labels_")]
        cat = [i for i, c in enumerate(features) if c in graph.categorical]
        chosen = origin.isin(sorted(origin.unique())[-frames:])
        labels = y[chosen]
        if classification and labels.nunique() < 2:
            raise ValueError("Insufficient class support")
        if len(x) > 180000:
            if chosen.all():
                X = pd.DataFrame(
                    {k: x[k].iloc[: len(train)] for k in features}, copy=False
                )
            else:
                X = pd.DataFrame(
                    {k: x[k].loc[labels.index] for k in features}, copy=False
                )
            query = pd.DataFrame(
                {k: x[k].iloc[len(train) :] for k in features}, copy=False
            )
        else:
            X = x.loc[labels.index, features]
            query = x.iloc[len(train) :][features]
        outputs = []
        for seed in SEEDS:
            fit = getattr(adapter, "fit_policy", None)
            kwargs = dict(kind=kind, categorical=cat, seed=seed)
            if fit is None:
                predictor = adapter.fit(X, labels, **kwargs)
            else:
                predictor = fit(X, labels, policy=name, **kwargs)
            outputs.append(predictor(query))
        predictions[name] = np.mean(outputs, axis=0)
        elapsed[name] = perf_counter() - start
        print(
            graph.phase,
            name,
            len(labels),
            len(features),
            round(elapsed[name], 2),
            flush=True,
        )
    return columns, predictions, elapsed


def select(source, test, predictions):
    # Shrink the weights toward equal weighting for smaller validation cohorts.
    task = source.task
    y = test[task.target_col].astype(float).to_numpy()
    metric = source.metric
    classification = task.definition.kind == "classification"
    if not np.isfinite(y).all() or any(
        not np.isfinite(p).all() for p in predictions.values()
    ):
        raise ValueError("Validation targets and predictions must be finite")
    if not len(y) or (classification and len(np.unique(y)) < 2):
        return dict(
            validation={k: None for k in predictions},
            blend_score=None,
            weights={k: 1.0 / len(predictions) for k in predictions},
        )
    scores = {k: float(metric(y, p)) for k, p in predictions.items()}
    quality = np.array(list(scores.values())) * (1 if classification else -1)
    noise = (
        0.25 / np.sqrt(max(1, min(y.sum(), len(y) - y.sum())))
        if classification
        else max(1e-8, np.std(np.abs(y - np.median(y))) / np.sqrt(len(y)))
    )
    logits = (quality - quality.max()) / max(noise * 0.5, 1e-8)
    raw = np.exp(logits)
    weights = dict(zip(scores, 0.85 * raw / raw.sum() + 0.15 / len(raw)))
    combined = blend(predictions, weights)
    return dict(
        validation=scores, blend_score=float(metric(y, combined)), weights=weights
    )


def blend(predictions, weights):
    return sum(weights[k] * v for k, v in predictions.items())


def compare_graphs(source, test, plain_preds, extra_preds):
    """Require evidence for the full blend and on entities excluded from weighting."""
    plain = select(source, test, plain_preds)
    extra = (
        select(source, test, extra_preds) if plain_preds is not extra_preds else plain
    )
    task = source.task
    y = test[task.target_col].to_numpy(dtype=float)
    entities = test[task.entity_col].to_numpy()
    evidence = dict(
        method="paired_entity_bootstrap",
        confidence=fast_selection.CONFIDENCE,
        draws=fast_selection.REPEATS,
        bootstrap_seed=fast_selection.BOOTSTRAP_SEED,
        split_seed=fast_selection.SPLIT_SEED,
        confirmation=None,
    )
    comparison = dict(
        baseline=plain, propagation=extra, chosen="baseline", evidence=evidence
    )
    if plain_preds is extra_preds:
        evidence["reason"] = "no_extra_features"
        return comparison
    full = fast_selection.paired_evidence(
        task.definition.kind,
        y,
        blend(plain_preds, plain["weights"]),
        blend(extra_preds, extra["weights"]),
        entities,
    )
    evidence["full"] = full
    if not full["passed"]:
        evidence["reason"] = "full_" + full["reason"]
        return comparison

    # The inner predictions are already out of sample for the learner, but the
    # blend weights were tuned on these very rows. Check the gain again using
    # weights learned from a disjoint set of validation entities.
    calibration = fast_selection.calibration_mask(entities)
    evidence["calibration_entities"] = int(pd.Series(entities[calibration]).nunique())
    weights = {}
    for name, preds in (("baseline", plain_preds), ("propagation", extra_preds)):
        fit = select(
            source, test.loc[calibration], {k: v[calibration] for k, v in preds.items()}
        )
        if fit["blend_score"] is None:
            evidence["reason"] = "insufficient_calibration_support"
            return comparison
        weights[name] = fit["weights"]
    evidence["calibration_weights"] = weights
    confirmation = fast_selection.paired_evidence(
        task.definition.kind,
        y[~calibration],
        blend(plain_preds, weights["baseline"])[~calibration],
        blend(extra_preds, weights["propagation"])[~calibration],
        entities[~calibration],
    )
    evidence["confirmation"] = confirmation
    evidence["reason"] = "confirmation_" + confirmation["reason"]
    if confirmation["passed"]:
        comparison["chosen"] = "propagation"
    return comparison


def run(
    context,
    output,
    *,
    propagation=None,
    auto=False,
    threads=8,
    memory="5GiB",
    learner=learners.DEFAULT_BACKEND,
):
    """Fit a two-phase forecast, writing sealed predictions and a plan receipt."""
    if threads < 1:
        raise ValueError("Positive thread count required")
    if auto and propagation is None:
        raise ValueError("Automatic comparison requires a propagation plan")
    learner = learners.resolve(learner, threads=threads)
    if learners.bounded(learner):
        from . import fast_search

        return fast_search.run(
            context,
            output,
            propagation=propagation,
            auto=auto,
            threads=threads,
            memory=memory,
            learner=learner,
        )
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    source = ContextTaskSource(context)
    timings = {"verify": perf_counter() - start}
    task = source.task
    columns = None
    profile = "shared-graph-v1"
    sources = [Path(__file__), Path(__file__).with_name("fast_graph.py")]
    if propagation is not None:
        profile = "shared-auto-v2" if auto else "shared-propagation-v1"
        if auto:
            sources.append(Path(fast_selection.__file__))
        from graphreduce import request_graph, request_propagation

        sources.extend(Path(m.__file__) for m in (request_graph, request_propagation))
    sources.extend(learners.source_files(learner))
    stages = {
        "learner": learner.name,
        "settings": learners.settings(learner),
        "policies": POLICIES,
        "seeds": SEEDS,
        "contract": profile,
        "threads": threads,
        "memory": memory,
    }
    for phase in ("inner", "outer"):
        then = perf_counter()
        graph = SharedGraph(
            source, phase, output / "spill", threads=min(4, threads), memory=memory
        )
        try:
            x, train, test = graph.materialize(propagation)
            if propagation is not None and phase == "inner":
                stages["propagation"] = propagation.describe()
        finally:
            graph.con.close()
        timings[phase + "_features"] = perf_counter() - then
        timings[phase + "_relations"] = graph.timings
        columns, predictions, elapsed = fit_models(
            source, graph, x, train, test, columns, threads=threads, learner=learner
        )
        timings[phase + "_" + learner.name] = elapsed
        if phase == "inner":
            if auto:
                propagated = stages["propagation"]["columns"]
                plain_features = [k for k in columns if k not in propagated]
                if len(plain_features) < len(columns):
                    _, plain_preds, plain_time = fit_models(
                        source,
                        graph,
                        x,
                        train,
                        test,
                        plain_features,
                        threads=threads,
                        learner=learner,
                    )
                    timings["inner_baseline_" + learner.name] = plain_time
                else:
                    plain_preds = predictions
                before = perf_counter()
                comparison = compare_graphs(source, test, plain_preds, predictions)
                timings["inner_graph_selection"] = perf_counter() - before
                del plain_preds
                stages["comparison"] = comparison
                selected = comparison[comparison["chosen"]]
                if comparison["chosen"] == "baseline":
                    propagation = None
                    columns = plain_features
            else:
                selected = select(source, test, predictions)
            stages.update(selected)
            stages.update(edges=graph.edges, n_columns=len(columns))
            (output / "selection.json").write_text(
                json.dumps(stages, indent=2, allow_nan=False) + "\n"
            )
        else:
            if graph.edges != stages["edges"] or task.target_col in test:
                raise ValueError("Invalid outer inputs")
            frame = test[[task.entity_col, task.time_col]].copy()
            frame["prediction"] = blend(predictions, stages["weights"])
            if (
                frame.duplicated([task.entity_col, task.time_col]).any()
                or not np.isfinite(frame.prediction).all()
            ):
                raise ValueError("Invalid predictions")
            frame.to_parquet(output / "predictions.parquet", index=False)
        del x, train, test, predictions
        graph.backing.cleanup()
        del graph
        gc.collect()
    record = dict(
        status="completed",
        profile=profile,
        context_sha256=source.identity_digest,
        heldout_targets_used=False,
        predictions_sha256=digest(output / "predictions.parquet"),
        elapsed_seconds=perf_counter() - start,
        stages=stages,
        timings=timings,
        source_hashes={p.name: digest(p) for p in sources},
    )
    (output / "portable-results.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--baseline",
        action="store_true",
        help="Run the original bounded graph without propagation",
    )
    mode.add_argument(
        "--auto",
        action="store_true",
        help="Require a positive 95%% lower confidence bound for propagation on inner validation",
    )
    parser.add_argument(
        "--all-reductions",
        action="store_true",
        help="Also propagate sums and extrema on numeric payloads",
    )
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-paths", type=int, default=8)
    parser.add_argument("--max-occurrences", type=int, default=2)
    parser.add_argument("--no-peer-labels", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory", default="5GiB", help="DuckDB memory budget")
    parser.add_argument(
        "--model-backend",
        choices=learners.FAST_BACKENDS,
        default=learners.DEFAULT_BACKEND,
    )
    args = parser.parse_args()
    plan = None
    if not args.baseline:
        from graphreduce.request_propagation import Propagation

        plan = Propagation(
            max_depth=args.max_depth,
            max_paths=args.max_paths,
            max_occurrences=args.max_occurrences,
            peer_labels=not args.no_peer_labels,
            all_reductions=args.all_reductions,
        )
    run(
        args.context,
        args.output,
        propagation=plan,
        learner=args.model_backend,
        auto=args.auto,
        threads=args.threads,
        memory=args.memory,
    )


if __name__ == "__main__":
    main()
