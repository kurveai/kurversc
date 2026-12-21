"""Bounded-context learner comparison on KurveRSC's masked fast graphs."""

import argparse
import gc
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import learners

from graphreduce import request_propagation as fast_propagation
from . import fast, fast_graph, fast_learners, fast_selection, modeling
from .fast_learners import Learner
from .task_source import ContextTaskSource


@dataclass(frozen=True)
class Budget:
    context_rows: int = 4000
    query_batch: int = 128
    history: str = "both"
    seed: int = 0

    def __post_init__(self):
        if self.context_rows < 2 or self.query_batch < 1 or not 0 <= self.seed < 2**32:
            raise ValueError(
                "Need at least two context rows, a positive batch size and a valid seed"
            )
        if self.history not in ("both", "recent", "pooled"):
            raise ValueError("Expected both, pooled or recent history")


def contexts(task, train, budget):
    """Choose positions once per phase. Never sample queries or use their labels."""
    y = train[task.target_col].to_numpy(dtype=float)
    times = train[task.time_col]
    if not len(y) or not np.isfinite(y).all() or times.isna().any():
        raise ValueError("Expected finite training targets and valid forecast dates")
    binary = task.definition.kind == "classification"
    if binary and not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Both binary classes 0 and 1 are required")
    chosen = {}
    for name in ("pooled", "recent"):
        if budget.history not in ("both", name):
            continue
        if name == "pooled":
            ids = np.arange(len(y))
        else:
            # Extend a one-class recent window only as far as needed for a fit.
            cutoff = min(times[y == c].max() for c in [0, 1]) if binary else times.max()
            ids = np.flatnonzero(times >= cutoff)
        if len(ids) > budget.context_rows:
            rng = np.random.default_rng(budget.seed)
            if binary:
                a, b = (ids[y[ids] == c] for c in [0, 1])
                count = int(round(budget.context_rows * len(a) / len(ids)))
                count = max(
                    1,
                    budget.context_rows - len(b),
                    min(len(a), budget.context_rows - 1, count),
                )
                ids = np.concatenate(
                    [
                        rng.choice(a, count, replace=False),
                        rng.choice(b, budget.context_rows - count, replace=False),
                    ]
                )
            else:
                ids = rng.choice(ids, budget.context_rows, replace=False)
            ids.sort()
        chosen[name] = ids
    return chosen


def predict(learner: Learner, task, x, train, columns, categorical, rows, budget):
    """Bound both gathers. Fit once per context, reuse across all query batches."""
    n = len(train)
    kind = task.definition.kind
    if kind not in ("classification", "regression") or len(x) <= n:
        raise ValueError("Expected binary classification or regression with query rows")
    indices = x.columns.get_indexer(columns)
    if not columns or (indices < 0).any():
        raise ValueError("Invalid feature schema")
    # The original DataFrame index may itself identify an entity.
    # Slice the rows first so column selection cannot copy the whole graph
    # for every query batch on pandas versions without copy-on-write.
    X = x.iloc[rows].iloc[:, indices].reset_index(drop=True)
    y = train[task.target_col].iloc[rows].astype(float).reset_index(drop=True)
    cat = [i for i, k in enumerate(columns) if k in categorical]
    start = perf_counter()
    fitted = learner.fit(X, y, kind=kind, categorical=cat, seed=budget.seed)
    fit_time = perf_counter() - start
    output = np.empty(len(x) - n, dtype=float)
    for begin in range(0, len(output), budget.query_batch):
        end = min(begin + budget.query_batch, len(output))
        query = x.iloc[n + begin : n + end].iloc[:, indices].reset_index(drop=True)
        p = np.asarray(fitted(query), dtype=float)
        if p.shape != (end - begin,) or not np.isfinite(p).all():
            raise ValueError(f"{learner.name} must return one finite value per row")
        if kind == "classification" and ((p < 0) | (p > 1)).any():
            raise ValueError("Expected positive-class probabilities in [0, 1]")
        output[begin:end] = p
    audit = dict(
        rows=len(rows),
        columns=len(columns),
        queries=len(output),
        fit_seconds=fit_time,
        predict_seconds=perf_counter() - start - fit_time,
        positions_sha256=hashlib.sha256(
            np.asarray(rows, dtype="<i8").tobytes()
        ).hexdigest(),
    )
    if hasattr(fitted, "audit"):
        audit["backend"] = fitted.audit
    return output, audit


def _phase(learner, source, graph, x, train, columns, views, positions, budget):
    """Reuse identical contexts, including label-free views shared across graphs."""
    cache = {}
    predictions = {}
    audit = {}
    for branch in views:
        predictions[branch] = {}
        audit[branch] = {}
        for name, rows in positions.items():
            fields = tuple(
                k
                for k in columns[branch]
                if name != "recent" or not k.startswith("labels_")
            )
            key = (name, fields)
            if key not in cache:
                p, record = predict(
                    learner,
                    source.task,
                    x,
                    train,
                    list(fields),
                    graph.categorical,
                    rows,
                    budget,
                )
                cache[key] = (p, record, branch)
                print(
                    graph.phase,
                    branch,
                    name,
                    len(rows),
                    len(fields),
                    round(record["fit_seconds"] + record["predict_seconds"], 2),
                    flush=True,
                )
            p, record, owner = cache[key]
            predictions[branch][name] = p
            audit[branch][name] = record if owner == branch else dict(reused=owner)
    return predictions, audit


def run(
    context,
    output,
    *,
    learner: Learner,
    budget=Budget(),
    propagation=None,
    auto=False,
    threads=4,
    memory="4GiB",
):
    """Run one learner end to end. An optional graph comparison uses paired validation."""
    if threads < 1 or (auto and propagation is None):
        raise ValueError(
            "Positive threads and a propagation plan for auto mode required"
        )
    learner = learners.resolve(learner, threads=threads)
    start = perf_counter()
    src = ContextTaskSource(Path(context))
    task = src.task
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    contract = "shared-context-search-v1"
    settings = learners.settings(learner)
    config = dict(
        contract=contract,
        learner=learner.name,
        settings=settings,
        budget=asdict(budget),
        threads=threads,
        memory=memory,
    )
    if settings.get("model_path") is not None:
        path = Path(settings["model_path"])
        settings["model_path"] = str(path)
        settings["checkpoint_sha256"] = fast.digest(path)
    sources = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                fast,
                fast_graph,
                fast_propagation,
                fast_selection,
                fast_learners,
                modeling,
            )
        ],
    ]
    sources.extend(learners.source_files(learner))
    hashes = {p.name: fast.digest(p) for p in sources}
    timings = {}
    chosen = "propagation" if propagation is not None else "baseline"
    for phase in ("inner", "outer"):
        before = perf_counter()
        graph = fast_graph.SharedGraph(
            src, phase, output / "spill", threads=min(4, threads), memory=memory
        )
        try:
            try:
                x, tr, ev = graph.materialize(propagation)
            finally:
                graph.con.close()
            if len(x) != len(tr) + len(ev) or (task.target_col in ev) != (
                phase == "inner"
            ):
                raise ValueError("Invalid masked phase")
            timings[phase + "_features"] = perf_counter() - before
            if phase == "inner":
                cols = [k for k in x if x[k].iloc[: len(tr)].nunique(dropna=False) > 1]
                config["edges"] = graph.edges
                config["categorical"] = graph.categorical
                columns = {chosen: cols}
                if propagation is not None:
                    config["propagation"] = propagation.describe()
                if auto:
                    added = config["propagation"]["columns"]
                    columns["baseline"] = [k for k in cols if k not in added]
            elif (
                graph.edges != config["edges"]
                or graph.categorical != config["categorical"]
            ):
                raise ValueError("Feature schema changed after validation")
            positions = contexts(task, tr, budget)
            views = list(columns) if phase == "inner" else [chosen]
            preds, audit = _phase(
                learner, src, graph, x, tr, columns, views, positions, budget
            )
            timings[phase + "_learners"] = audit
            if phase == "inner":
                if auto:
                    plain, extra = preds["baseline"], preds["propagation"]
                    if all(plain[k] is extra[k] for k in plain):
                        extra = plain
                    comparison = fast.compare_graphs(src, ev, plain, extra)
                    config["comparison"] = comparison
                    chosen = comparison["chosen"]
                    selection = comparison[chosen]
                    if chosen == "baseline":
                        propagation = None
                else:
                    selection = fast.select(src, ev, preds[chosen])
                config.update(
                    selection,
                    chosen=chosen,
                    n_columns=len(columns[chosen]),
                    columns=columns[chosen],
                )
                (output / "selection.json").write_text(
                    json.dumps(config, indent=2, allow_nan=False) + "\n"
                )
            else:
                keys = [task.entity_col, task.time_col]
                frame = ev[keys].copy()
                frame["prediction"] = fast.blend(preds[chosen], config["weights"])
                if (
                    frame.duplicated(keys).any()
                    or not np.isfinite(frame.prediction).all()
                ):
                    raise ValueError("Invalid predictions")
                frame.to_parquet(output / "predictions.parquet", index=False)
            del x, tr, ev, preds, positions
        finally:
            graph.backing.cleanup()
        gc.collect()
    receipt = dict(
        status="completed",
        profile=contract,
        context_sha256=src.identity_digest,
        heldout_targets_used=False,
        predictions_sha256=fast.digest(output / "predictions.parquet"),
        stages=config,
        timings=timings,
        elapsed_seconds=perf_counter() - start,
        source_hashes=hashes,
    )
    (output / "portable-results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--model-backend",
        choices=learners.FAST_BACKENDS,
        required=True,
    )
    p.add_argument("--context-rows", type=int, default=4000)
    p.add_argument("--query-batch", type=int, default=128)
    p.add_argument("--history", choices=["both", "pooled", "recent"], default="both")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--memory", default="4GiB")
    p.add_argument(
        "--device", default=None, help="Foundation model device (auto, cpu, cuda, mps)"
    )
    p.add_argument(
        "--estimators", type=int, help="Foundation model ensemble size (default 2)"
    )
    p.add_argument("--model-path", help="Local TabPFN 3.5 checkpoint")
    p.add_argument("--kumo-size", choices=["small", "medium", "large"])
    graph = p.add_mutually_exclusive_group()
    graph.add_argument(
        "--auto",
        action="store_true",
        help="Require two positive validation intervals for propagation",
    )
    graph.add_argument("--baseline", action="store_true", help="Disable propagation")
    p.add_argument("--no-peer-labels", action="store_true")
    args = p.parse_args(argv)
    if args.model_path and args.model_backend != "tabpfn_v3_5":
        p.error("--model-path requires TabPFN 3.5")
    if args.kumo_size and args.model_backend != "kumotabular":
        p.error("--kumo-size requires KumoTabular")
    device = args.device or "auto"
    estimators = 2 if args.estimators is None else args.estimators
    if estimators < 1:
        p.error("--estimators must be positive")
    if args.model_backend in (learners.DEFAULT_BACKEND, "sklearn"):
        if args.device or args.estimators is not None:
            p.error("--device and --estimators apply only to foundation models")
        learner = learners.resolve(args.model_backend, threads=args.threads)
    elif args.model_backend == "tabpfn_v3_5":
        learner = fast_learners.TabPFN35(device, estimators, args.model_path)
    else:
        learner = fast_learners.KumoTabular(
            device, estimators, args.kumo_size or "large"
        )
    plan = (
        None
        if args.baseline
        else fast_propagation.Propagation(peer_labels=not args.no_peer_labels)
    )
    run(
        args.context,
        args.output,
        learner=learner,
        propagation=plan,
        auto=args.auto,
        budget=Budget(args.context_rows, args.query_batch, args.history, args.seed),
        threads=args.threads,
        memory=args.memory,
    )


if __name__ == "__main__":
    main()
