"""Construct historical comparisons from one masked context and its inner split.

No task registry, archived decisions, held-out scores or external forecasts.
A period shares one graph across all of its competing support plans.
"""

from copy import copy
from dataclasses import asdict
import gc
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from graphreduce import request_propagation

from . import (
    adaptive_support,
    fast,
    fast_search,
    learners,
    recovery_context,
    recovery_graph,
    recovery_search,
    submission_policy,
    timed_history,
    support_policy,
)


def periods(src, ledger, query, count=3):
    """Yield complete, nonoverlapping forecast windows, latest first."""
    t = src.task
    clock = t.time_col
    cut = pd.Timestamp(src.manifest["inner_cutoff"])
    end = pd.Timestamp(src.manifest["outer_cutoff"])
    if t.label_available_at or query.empty or query[clock].min() < cut:
        return
    span = query[clock].max() + t.timedelta - cut
    if span <= pd.Timedelta(0) or cut + span > end:
        return
    # The actual forecast schedule may have many origins per period.
    for j in range(count):
        train = src.mature_labels(ledger, cut).reset_index(drop=True)
        if train.empty or train[t.target_col].nunique() != 2:
            break
        if len(query) < 2 or query[t.target_col].nunique() != 2:
            break
        if query.duplicated([t.entity_col, clock]).any():
            raise ValueError("Historical forecast requests must be unique")
        ready = query[clock].max() + t.timedelta
        if pd.isna(ready) or not cut < ready <= end:
            raise ValueError("Historical outcomes unavailable at evaluation boundary")
        yield cut, ready, train, query.reset_index(drop=True)
        end = min(cut, train[clock].max() + t.timedelta)
        cut = end - span
        query = train[(train[clock] >= cut) & (train[clock] + t.timedelta <= end)]


def _forecast(trial, cut, train, query, *, latest, pooled, work, threads, memory):
    src = copy(trial.src)
    src.manifest = dict(src.manifest, inner_cutoff=str(cut))
    task = src.task
    keys = trial.keys
    budget = trial.budget
    support = recovery_context.supports(
        task, train, budget, foundation=False, inner=False
    )
    chosen = adaptive_support.nominate(
        task,
        train,
        support,
        cutoff=cut,
        query_times=query[task.time_col],
        budget=budget,
    )
    need = {chosen.name}
    if not latest:
        need.update(("recent", "pool"))
    if pooled:
        need.add("pool")
    with tempfile.TemporaryDirectory(dir=work) as td:
        path = Path(td)
        train.to_parquet(path / "train_table.parquet", index=False)
        # The feature engine and the learner never see the period outcomes.
        query[keys].assign(**{task.target_col: 0.0}).to_parquet(
            path / "eval_table.parquet", index=False
        )
        graph = recovery_graph.RecoveryGraph(
            src,
            "inner",
            path / "spill",
            budget=budget,
            threads=threads,
            memory=memory,
            needed=need,
        )
        try:
            graph.path = path
            if not latest:
                submission_policy._censor(graph, cut)
            prop = request_propagation.Propagation()
            x, tr, q, _ = graph.features(prop, None, True)
            pd.testing.assert_frame_equal(q[keys], query[keys], check_dtype=False)
            meta, frames = timed_history.blocks(graph, linked=True)
            if not {"tempo", "wait"} <= set(frames):
                return None
            graph.con.close()
            phase = recovery_search.Phase(
                src, graph, x, tr, q, {}, trial.model, threads, {}
            )
            column_cache = {}

            def fields(name):
                if name not in column_cache:
                    ids = graph.positions[name]
                    varying = [c for c in x if x[c].iloc[ids].nunique(dropna=False) > 1]
                    column_cache[name] = recovery_search.views(
                        varying, prop.describe()["columns"]
                    )["joint"]
                return column_cache[name]

            def ordinary(name, adapter):
                ids = graph.positions[name]
                return fast_search.predict(
                    adapter,
                    task,
                    x,
                    tr,
                    fields(name),
                    graph.categorical,
                    ids,
                    fast_search.Budget(len(ids), seed=budget.seed, query_batch=8192),
                )[0]

            def timing(name):
                plan = timed_history.TimingPlan(
                    name, tuple(fields(name)), meta, budget.seed
                )
                return timed_history.predict_companion(phase, frames, plan=plan)[0]

            if latest:
                # Use the actual issued validation forecast as the final comparison.
                ref = trial.v.prediction.to_numpy()
                pd.testing.assert_frame_equal(
                    trial.v[keys].reset_index(drop=True), query[keys], check_dtype=False
                )
                np.testing.assert_array_equal(
                    trial.v[task.target_col], query[task.target_col]
                )
            else:
                # No future-selected columns, models or weights in past controls.
                ref = ordinary("recent", trial.model)
                if not np.array_equal(
                    graph.positions["recent"], graph.positions["pool"]
                ):
                    ref = (ref + ordinary("pool", trial.model)) / 2
            timed = timing(chosen.name)
            regularized = getattr(
                trial.model, "regularized_adapter", lambda: trial.model
            )()
            plain = ordinary(chosen.name, regularized)
            pool = None
            if pooled:
                pool = (
                    timed
                    if np.array_equal(
                        graph.positions["pool"], graph.positions[chosen.name]
                    )
                    else timing("pool")
                )
            z = pd.DataFrame(
                dict(
                    entity=query[task.entity_col],
                    origin=query[task.time_col],
                    y=query[task.target_col].astype(float),
                    ref=ref,
                    timed=timed,
                    plain=plain,
                )
            )
            # Keep numeric evidence only on forecast rows, never a training matrix.
            from . import history_adjustments as adjustments

            values = adjustments.summarize(x.iloc[len(tr) :], graph.categorical, z)
            plan = dict(
                support=chosen.name,
                columns=fields(chosen.name),
                families=meta,
                seed=budget.seed,
            )
            return z, pool, chosen, plan, values
        finally:
            graph.con.close()
            graph.backing.cleanup()


def _store(root, tag, z, cut, ready, support):
    p = root / (tag + ".parquet")
    z.to_parquet(p, index=False)
    return dict(
        file=p.name,
        digest=fast.digest(p),
        support=asdict(support),
        origin=str(cut),
        available=str(ready),
    )


def _prepare(trial, root, doc, threads, memory, alpha):
    src, t = trial.src, trial.t
    if src.manifest["heldout_targets_present"]:
        raise ValueError("Only masked contexts may generate historical evidence")
    if t.definition.kind != "classification":
        return "outside_binary_scope"
    if t.label_available_at or learners.bounded(trial.model):
        return "unsupported_availability_or_context"
    if trial.s.get("snapshot_replay", {}).get("accepted"):
        return "replay_already_validated"
    if trial.plan["accepted"]:
        if trial.plan["method"] == "long_history" and getattr(
            trial, "sampling_inputs", None
        ):
            from . import history_adjustments

            history_adjustments.sampling(trial, doc, alpha)
            return "sampled" if doc.get("sampling") else "no_sampling_evidence"
        return "validated_companion_already_present"
    path = trial.folder / "validation.parquet"
    if not trial.s.get("validation_digest") or not path.exists():
        return "no_issued_validation_forecast"
    if fast.digest(path) != trial.s["validation_digest"]:
        raise ValueError("Changed primary validation forecast")
    trial.v = pd.read_parquet(path)
    ledger = pd.read_parquet(src.root / "inner/train_table.parquet")
    query = pd.read_parquet(src.root / "inner/eval_table.parquet")
    rolling = list(periods(src, ledger, query))
    if len(rolling) < 2:
        return "insufficient_complete_windows"
    pooled = len(rolling) >= 3 and all(
        q[t.time_col].nunique() == 1 for _, _, _, q in rolling
    )
    history = []
    comparisons = []
    for j, (cut, ready, train, ev) in enumerate(rolling):
        print("generating historical evidence", j, cut, len(train), len(ev), flush=True)
        item = _forecast(
            trial,
            cut,
            train,
            ev,
            latest=j == 0,
            pooled=pooled,
            work=root,
            threads=threads,
            memory=memory,
        )
        if item is None:
            return "no_compatible_timing_family"
        z, pool, support, plan, values = item
        if j == 0:
            doc["schema"] = plan
        if j < 2:
            block = _store(root, src.identity_digest + f"-{j}", z, cut, ready, support)
            doc["periods"].insert(0, block)
            comparisons.insert(
                0,
                support_policy.observe(
                    support,
                    learner=trial.model,
                    origin=cut,
                    available=ready,
                    entities=z.entity,
                    y=z.y,
                    reference=z.ref,
                    timing=z.timed,
                    plain=z.plain,
                ),
            )
        if pool is not None:
            block = _store(
                root,
                src.identity_digest + f"-pooled-{j}",
                z.assign(timed=pool),
                cut,
                ready,
                support,
            )
            doc.setdefault("pooled", []).insert(0, block)
        history.insert(0, (cut, ready, z, values))
        gc.collect()
        if j == 1:
            # A third period can inform only the pooled fallback or an offset.
            decision = support_policy.select(
                comparisons,
                comparisons[-1].support,
                learner=trial.model,
                as_of=pd.Timestamp(src.manifest["outer_cutoff"]),
                alpha=alpha,
            )
            if decision.arm == "plain" or (decision.arm == "reference" and not pooled):
                break
    if len(history) == 3 and decision.arm == "timing":
        from . import history_adjustments

        history_adjustments.offset(history, doc, alpha)
    return "evaluated"


def generate(trial, path, *, threads, memory, alpha):
    """Write an auditable receipt for every eligibility outcome, including abstentions."""
    start = perf_counter()
    path.mkdir(parents=True, exist_ok=False)
    doc = dict(
        context=trial.src.identity_digest,
        backend=trial.model.name,
        budget=asdict(trial.budget),
        periods=[],
        alpha=alpha,
    )
    doc["reason"] = _prepare(trial, path, doc, threads, memory, alpha)
    if doc["reason"] != "evaluated":
        doc["periods"] = []
        doc.pop("pooled", None)
    doc["seconds"] = perf_counter() - start
    (path / (trial.src.identity_digest + ".json")).write_text(
        json.dumps(doc, indent=2, allow_nan=False)
    )
    trial.plan["history_generation"] = {
        key: doc[key] for key in ("seconds", "reason", "alpha")
    }
    print("history generation", doc["reason"], round(doc["seconds"], 1), flush=True)
