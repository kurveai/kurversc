"""Optional delay calibration for a completed masked KurveRSC recovery run."""

import argparse
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from . import learners
import pandas as pd

from . import (
    fast,
    fast_graph,
    fast_learners,
    fast_propagation,
    fast_search,
    fast_selection,
    lead_mixture,
    recovery_context,
    recovery_events,
    recovery_graph,
    recovery_search,
    regularized,
    snapshot_replay as replay,
    task_source,
)


def _read(path):
    return json.loads(path.read_text())


def _blocks(source, budget):
    """Two calibration and two stability blocks, each as long as validation."""
    t = source.task
    folder = source.root / "inner"
    cutoff = pd.Timestamp(source.manifest["inner_cutoff"])
    dates = pd.read_parquet(folder / "eval_table.parquet", columns=[t.time_col])[
        t.time_col
    ]
    replay.schedule(dates, boundary=cutoff, horizon=t.timedelta)
    if t.label_available_at:
        raise replay.ReplayUnavailable("A fixed label horizon is required")
    train = source.mature_labels(
        pd.read_parquet(folder / "train_table.parquet"), cutoff
    )
    span = dates.max() - cutoff + t.timedelta
    if train.empty or len(train) > budget.rows or span <= pd.Timedelta(0):
        raise replay.ReplayUnavailable("Historical ledger outside the replay budget")
    end = train[t.time_col].max() + t.timedelta
    if end > cutoff:
        raise ValueError("Unreleased outcomes in ledger")
    windows = []
    for step in (4, 3, 2, 1):
        start = end - step * span
        # A nonuniform time grid can put a request just before the next
        # boundary but its outcome in the next period. Exclude that outcome.
        requests = source.mature_labels(
            train[train[t.time_col].between(start, start + span, inclusive="left")],
            start + span,
        )
        available = source.mature_labels(train, start)
        if (
            requests.empty
            or len(available) < 2
            or (
                t.definition.kind == "classification"
                and min(
                    available[t.target_col].nunique(), requests[t.target_col].nunique()
                )
                < 2
            )
        ):
            raise replay.ReplayUnavailable("Insufficient complete historical blocks")
        windows.append((start, requests.reset_index(drop=True)))
    return windows


def _fit(source, recipe, work, learner, budget, threads, memory, *, block=None):
    """Build the paired masked views at one origin, closing each before the next."""
    t = source.task
    local = copy(source)
    if block is not None:
        local.manifest = dict(source.manifest, inner_cutoff=str(block[0]))
    cutoff = pd.Timestamp(local.manifest["inner_cutoff"])
    sides = []
    evaluation = None
    decision = None
    for simulate in (False, True):
        graph_type = replay.ReplayGraph if simulate else recovery_graph.RecoveryGraph
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp)
            g = graph_type(
                local,
                "inner",
                folder / "spill",
                threads=min(threads, 4),
                memory=memory,
                budget=budget,
                foundation=learners.bounded(learner),
            )
            try:
                if block is not None:
                    (folder / "train_table.parquet").symlink_to(
                        (g.path / "train_table.parquet").resolve()
                    )
                    block[1].to_parquet(folder / "eval_table.parquet", index=False)
                    g.path = folder
                    # Freeze the already ancestor-adjusted relation clocks before
                    # fitting profiles, even for reductions that inspect a full table.
                    for relation in g.db.values():
                        g.build(relation)
                    for relation in g.db.values():
                        name = relation.node + "_asof"
                        g.sql(
                            f"CREATE TEMP VIEW {name} AS SELECT * FROM {relation.node} WHERE __kr_ready < {cutoff.value}"
                        )
                        relation.node = name
                if simulate:
                    x, tr, ev = g.features(base=recipe["columns"]["base"])
                    decision = dict(plan=asdict(g.plan), columns=list(x))
                    groups = {"replay": list(x)}
                else:
                    x, tr, ev, _ = g.features(
                        fast_propagation.Propagation(), None, True
                    )
                    groups = recipe["columns"]
                if evaluation is None:
                    evaluation = ev
                elif not ev.equals(evaluation):
                    raise ValueError("Forecast rows differ across paired views")
                if ev[t.time_col].min() < cutoff or len(
                    local.mature_labels(tr, cutoff)
                ) != len(tr):
                    raise ValueError("Invalid historical training or query clocks")
                phase = recovery_search.Phase(
                    local, g, x, tr, ev, groups, learner, threads, {}
                )
                forecasts = []
                for i in range(3 if block is None else 1):
                    seed = budget.seed + i
                    if simulate:
                        p = phase.predict(replay._SPEC, seed=seed)
                    else:
                        members = {
                            k: phase.predict(
                                recovery_search.Candidate(**item), seed=seed
                            )
                            for k, item in recipe["specs"].items()
                        }
                        p = fast.blend(members, recipe["weights"])
                    forecasts.append(np.asarray(p, dtype=float).copy())
                sides.append(forecasts)
                del phase, x, tr
            finally:
                g.con.close()
                g.backing.cleanup()
    return cutoff, evaluation, *sides, decision


def _check(source, curve, pair):
    cutoff, ev, ordinary, simulated, _ = pair
    t = source.task
    y = ev[t.target_col].to_numpy()
    ids = ev[t.entity_col].to_numpy()
    subsets = {
        "all": np.ones(len(y), bool),
        "confirmation": ~fast_selection.calibration_mask(ids),
    }
    if not subsets["confirmation"].any():
        raise replay.ReplayUnavailable("No separate confirmation entities")
    records = []
    for old, delayed in zip(ordinary, simulated, strict=True):
        p = curve.predict(
            ev[t.time_col], old, delayed, boundary=cutoff, horizon=t.timedelta
        )
        record = {
            key: fast_selection.paired_evidence(
                t.definition.kind, y[mask], old[mask], p[mask], ids[mask]
            )
            for key, mask in subsets.items()
        }
        if any(entry["gain"] is None for entry in record.values()):
            raise replay.ReplayUnavailable("Insufficient paired entity support")
        record.update(
            control=float(source.metric(y, old)), score=float(source.metric(y, p))
        )
        records.append(record)
    return records


def _challenge(source, recipe, work, learner, budget, threads, memory):
    blocks = _blocks(source, budget)
    if not recipe["columns"].get("base"):
        raise replay.ReplayUnavailable("No compatible frozen base view")
    if any(spec["view"] == "rates" for spec in recipe["specs"].values()):
        raise replay.ReplayUnavailable(
            "Exposure scaling requires a separate historical refit"
        )

    def origin(block=None):
        return _fit(source, recipe, work, learner, budget, threads, memory, block=block)

    fitting = []
    for block in blocks[:2]:
        when, ev, ordinary, delayed, _ = origin(block)
        informative = ev[source.task.time_col].gt(when).to_numpy() & (
            np.abs(ordinary[0] - delayed[0]) > np.finfo(float).eps
        )
        if not informative.any():
            raise replay.ReplayUnavailable("No informative delayed examples")
        fitting.append((when, ev, ordinary[0], delayed[0]))
    curve = lead_mixture.LeadMixture.fit(source, fitting, before=blocks[2][0])
    current = origin()
    matched = _check(source, curve, current)
    past = []
    if all(m["all"]["passed"] and m["confirmation"]["passed"] for m in matched):
        for block in reversed(blocks[2:]):
            past.extend(_check(source, curve, origin(block)))
    accepted = regularized.qualified(matched, past)
    return dict(
        **current[-1],
        curve=asdict(curve),
        matched=matched,
        past_ablation=past,
        accepted=accepted,
        reason="admitted" if accepted else "paired veto",
    )


def run(context, control, output, *, learner, threads=2, memory="3GiB"):
    """Use the ordinary forecast unless a chronologically fitted rule qualifies."""
    if isinstance(learner, str):
        learner = learners.resolve(learner, threads=threads)
    start = time.monotonic()
    source = task_source.ContextTaskSource(Path(context))
    t = source.task
    control, output = Path(control), Path(output)
    recipe = _read(control / "selection.json")
    receipt = _read(control / "portable-results.json")
    path = control / "predictions.parquet"
    if (
        receipt["status"] != "completed"
        or receipt["heldout_targets_used"] is not False
        or receipt["context_sha256"] != source.identity_digest
        or receipt["stages"] != recipe
        or receipt["predictions_sha256"] != fast.digest(path)
        or recipe["learner"] != learner.name
        or (
            "settings" in recipe
            and any(
                recipe["settings"].get(k) != v
                for k, v in learners.settings(learner).items()
            )
        )
        or recipe.get("snapshot_replay", {}).get("accepted")
        or threads < 1
    ):
        raise ValueError("Expected a matching, verified ordinary recovery run")
    budget = recovery_context.Budget(**recipe["budget"])
    output.mkdir(parents=True, exist_ok=False)
    modules = (
        fast,
        fast_graph,
        fast_learners,
        fast_propagation,
        fast_search,
        fast_selection,
        lead_mixture,
        replay,
        recovery_context,
        recovery_events,
        recovery_graph,
        recovery_search,
        regularized,
        task_source,
        *replay.dependencies(),
    )
    files = [
        Path(__file__),
        *(Path(m.__file__) for m in modules),
        control / "selection.json",
        control / "portable-results.json",
    ]
    hashes = {str(f.resolve()): fast.digest(f) for f in files}
    try:
        decision = _challenge(source, recipe, output, learner, budget, threads, memory)
    except replay.ReplayUnavailable as error:
        decision = dict(accepted=False, reason=str(error))
    decision.update(
        reference=receipt["predictions_sha256"],
        context_sha256=source.identity_digest,
        n_columns=len(decision.get("columns", []))
        if decision["accepted"]
        else recipe["n_columns"],
        blend_score=decision["matched"][0]["score"]
        if decision["accepted"]
        else recipe["blend_score"],
    )
    lock = output / "selection.json"
    lock.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    decision = _read(lock)
    keys = [t.entity_col, t.time_col]
    frame = pd.read_parquet(path)
    expected = pd.read_parquet(source.root / "outer/eval_table.parquet", columns=keys)
    pd.testing.assert_frame_equal(
        frame[keys], expected, check_exact=True, check_dtype=False
    )
    if frame.duplicated(keys).any() or set(frame.columns) != set(keys + ["prediction"]):
        raise ValueError("Invalid reference keys or prediction schema")
    applied = False
    reason = decision["reason"]
    if decision["accepted"]:
        try:
            extra, _ = replay.forecast(
                source,
                decision,
                output / "spill",
                budget=budget,
                learner=learner,
                threads=threads,
                memory=memory,
                audit={},
            )
        except replay.ReplayUnavailable as error:
            reason = str(error)
        else:
            pd.testing.assert_frame_equal(
                frame[keys], extra[keys], check_exact=True, check_dtype=False
            )
            curve = lead_mixture.LeadMixture(**decision["curve"])
            frame["prediction"] = curve.predict(
                frame[t.time_col],
                frame.prediction,
                extra.prediction,
                boundary=source.manifest["outer_cutoff"],
                horizon=t.timedelta,
            )
            applied = True
    if (
        not np.isfinite(frame.prediction).all()
        or decision != _read(lock)
        or receipt["predictions_sha256"] != fast.digest(path)
        or any(fast.digest(Path(p)) != digest for p, digest in hashes.items())
    ):
        raise ValueError("Invalid forecast or changed input")
    target = output / "predictions.parquet"
    frame.to_parquet(target, index=False)
    result = dict(
        profile="calibrated-replay",
        status="completed",
        heldout_targets_used=False,
        stages=decision,
        applied=applied,
        reason=reason,
        source_hashes=hashes,
        context_sha256=source.identity_digest,
        predictions_sha256=fast.digest(target),
        elapsed_seconds=time.monotonic() - start,
    )
    (output / "portable-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "control", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--memory", default="3GiB")
    cli.add_argument(
        "--model-backend",
        choices=learners.FAST_BACKENDS,
        default=learners.DEFAULT_BACKEND,
    )
    args = cli.parse_args()
    learner = learners.resolve(vars(args).pop("model_backend"), threads=args.threads)
    result = run(**vars(args), learner=learner)
    print(result["applied"], result["reason"], result["elapsed_seconds"])
