"""Refit the portable worker and a historically supported companion on masked queries."""

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile
import time
import gc
from . import history_evidence
import pandas as pd
from graphreduce import request_propagation as fast_propagation
from kurversc import (
    fast,
    learners,
    fast_search,
    recovery_context as rc,
    recovery_search as rs,
    recovery_graph as rg,
    timed_history as th,
    adaptive_support as ad,
)
from kurversc.task_source import ContextTaskSource
from kurversc import support_policy as policy


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False))


def choose(src, backend, budget, history_dir):
    t = src.task
    if t.definition.kind != "classification":
        return None, dict(arm="reference", reason="outside_binary_scope")
    file = history_dir / (src.identity_digest + ".json")
    meta = history_evidence.metadata(src, backend, history_dir)
    if meta["budget"] != asdict(budget):
        raise ValueError("Historical search budget changed")
    receipt = dict(
        history=fast.digest(file), arm="reference", reason="insufficient_history"
    )
    cut = pd.Timestamp(src.manifest["outer_cutoff"])
    if len(meta["periods"]) < 2:
        return None, receipt
    history = []
    for block in meta["periods"]:
        path = history_evidence.history_file(history_dir, block)
        history_evidence.require_mature(src, block)
        z = pd.read_parquet(path)
        date = pd.Timestamp(block["origin"])
        ready = pd.Timestamp(block["available"])
        if not (
            date <= z.origin.min() and z.origin.max() + t.timedelta == ready <= cut
        ):
            raise ValueError("Forecast origins do not match the release window")
        if z.duplicated(["entity", "origin"]).any():
            raise ValueError("Duplicate entity and forecast origin")
        history.append(
            policy.observe(
                ad.Support(**block["support"]),
                learner=backend,
                origin=date,
                available=ready,
                entities=z.entity,
                y=z.y,
                reference=z.ref,
                timing=z.timed,
                plain=z.plain,
                timing_repeat=z.get("timed_repeat"),
                plain_repeat=z.get("plain_repeat"),
            )
        )
    root = src.root / "outer"
    query = pd.read_parquet(root / "eval_table.parquet", columns=[t.time_col])
    train = src.mature_labels(
        pd.concat(
            [
                pd.read_parquet(root / (name + "_table.parquet"))
                for name in ("train", "val")
            ],
            ignore_index=True,
        ),
        cut,
    )
    ids = rc.supports(t, train, budget, foundation=False, inner=False)
    support = ad.nominate(
        t, train, ids, cutoff=cut, query_times=query[t.time_col], budget=budget
    )
    choice = policy.select(
        history,
        support,
        learner=backend,
        as_of=cut,
        alpha=meta.get("alpha", history_evidence.comparison_alpha()),
    )
    receipt.update(
        arm=choice.arm,
        reason=choice.evidence.status,
        support=asdict(support),
        evidence=asdict(choice.evidence),
    )
    return choice, receipt


def fit(
    src,
    settings,
    choice,
    ref,
    out,
    threads,
    memory,
    budget,
    history_dir,
    pooled=False,
    *,
    learner=None,
):
    t = src.task
    adapter = learners.resolve(
        choice.backend if learner is None else learner, threads=threads
    )
    if learners.bounded(adapter) or adapter.name != choice.backend:
        raise ValueError("History must use the primary unbounded learner")
    support = "pool" if pooled else choice.support.name
    frozen = history_evidence.metadata(src, choice.backend, history_dir)["schema"]
    if budget.seed != frozen["seed"]:
        raise ValueError("Changed historical forecast seed")
    plan = th.TimingPlan(
        support, tuple(frozen["columns"]), frozen["families"], budget.seed
    )
    prop = fast_propagation.Propagation()
    keys = [t.entity_col, t.time_col]
    with tempfile.TemporaryDirectory(dir=out) as td:
        for stage in ("inner", "outer"):
            g = rg.RecoveryGraph(
                src,
                stage,
                Path(td) / "spill",
                needed={support},
                budget=budget,
                threads=min(2, threads),
                memory=memory,
            )
            try:
                if stage == "inner":
                    prop._plan(g)
                    assert (
                        json.loads(json.dumps(prop.describe()["routes"]))
                        == settings["propagation"]["routes"]
                    )
                    continue
                x, tr, q, _ = g.features(prop, settings["profile"], True)
                assert (pooled or len(tr) == choice.support.rows) and len(
                    src.mature_labels(tr, pd.Timestamp(src.manifest["outer_cutoff"]))
                ) == len(tr)
                assert (
                    t.target_col not in q
                    and g.categorical == settings["categorical"]
                    and g.edges == settings["edges"]
                )
                pd.testing.assert_frame_equal(q[keys], ref[keys], check_dtype=False)
                if pooled or support != frozen["support"]:
                    varying = [
                        c for c in x if x[c].iloc[: len(tr)].nunique(dropna=False) > 1
                    ]
                    cols = rs.views(varying, prop.describe()["columns"])["joint"]
                    plan = th.TimingPlan(
                        support, tuple(cols), frozen["families"], budget.seed
                    )
                if pooled or choice.arm == "timing":
                    meta, frames = th.blocks(g, linked=True, frozen=plan.families)
                    assert json.loads(json.dumps(meta)) == plan.families
                    g.con.close()
                    phase = rs.Phase(
                        src,
                        g,
                        x,
                        tr,
                        q,
                        settings["columns"],
                        adapter,
                        threads,
                        {},
                    )
                    pred, audit = th.predict_companion(phase, frames, plan=plan)
                    shift = (
                        None
                        if pooled
                        else history_evidence.offset_context(
                            src, choice.backend, x.iloc[len(tr) :], history_dir
                        )
                    )
                    return pred, audit, shift
                assert choice.arm == "plain"
                pred, audit = fast_search.predict(
                    getattr(adapter, "regularized_adapter", lambda: adapter)(),
                    t,
                    x,
                    tr,
                    list(plan.columns),
                    g.categorical,
                    g.positions[support],
                    fast_search.Budget(len(tr), seed=budget.seed, query_batch=8192),
                )
                return pred, audit, None
            finally:
                g.con.close()
                g.backing.cleanup()


def finish(context, out, threads, memory, history_dir, *, learner=None):
    start = time.perf_counter()
    src = ContextTaskSource(context)
    if src.manifest["heldout_targets_present"]:
        raise ValueError("Historical selection requires masked targets")
    r = read(out / "portable-results.json")
    original = read(out / "decision.json")
    if r["heldout_targets_used"] or r["context_sha256"] != src.identity_digest:
        raise ValueError("Incompatible primary prediction receipt")
    if fast.digest(out / "predictions.parquet") != r["predictions_sha256"]:
        raise ValueError("Primary prediction digest changed")
    settings = read(out / "primary/selection.json")
    budget = rc.Budget(**settings["budget"])
    choice, info = choose(src, r["learner"], budget, history_dir)
    fallback = history_evidence.fallback(src, r["learner"], info["arm"], history_dir)
    pooled = fallback is not None and fallback.arm != "reference"
    if fallback is not None:
        info["pool_evidence"] = asdict(fallback.evidence)
    if pooled:
        choice = fallback
        info.update(
            arm="pooled_" + choice.arm, reason="supported_by_three_periods", pool=True
        )
    if "sampled" in r.get("records", {}).get("outer", {}):
        assert (
            original["accepted"]
            and original["method"] == "long_history"
            and info["arm"] == "reference"
        )
        info["sampled"] = True
    if r.get("records", {}).get("outer", {}).get("issued_offset"):
        if (
            original["method"] != "timing"
            or not original["accepted"]
            or info["arm"] != "reference"
        ):
            raise ValueError(
                "Historical offset already applied to the issued timing forecast"
            )
        info.update(issued_offset=True, reason="validated_issued_offset")
    info["selection_seconds"] = time.perf_counter() - start
    print("historical choice", info["arm"], info["reason"], flush=True)
    info["base_prediction_sha256"] = r["predictions_sha256"]
    if info["arm"] != "reference":
        gc.collect()
        base = out / "incumbent"
        base.mkdir()
        for name in ("decision.json", "predictions.parquet", "portable-results.json"):
            shutil.copyfile(out / name, base / name)
        ref = pd.read_parquet(base / "predictions.parquet")
        pred, info["audit"], shift = fit(
            src,
            settings,
            choice,
            ref,
            out,
            threads,
            memory,
            budget,
            history_dir,
            pooled,
            learner=learner,
        )
        if pooled:
            ref["prediction"] = choice.apply(
                ref.prediction, learner=r["learner"], pooled=pred
            )
        else:
            ref["prediction"] = choice.apply(
                ref.prediction,
                learner=r["learner"],
                companion=pred,
                support=choice.support,
            )
        if shift is not None:
            ref["prediction"] = history_evidence.update(
                ref.prediction.to_numpy(), shift
            )
            info["arm"] += "_offset"
        assert ref.prediction.between(0, 1).all()
        ref.to_parquet(out / "predictions.parquet", index=False)
        r["predictions_sha256"] = fast.digest(out / "predictions.parquet")
        update = dict(
            method="adaptive_" + info["arm"],
            reason="supported_by_mature_history",
            accepted=True,
        )
        save(out / "decision.json", dict(original, **update))
        r["stages"].update(update)
    history_evidence.cohort_diagnostic(src, out, settings, r)
    info["cohort_diagnostic"] = (out / "cohort/portable-results.json").exists()
    info["seconds"] = time.perf_counter() - start
    save(out / "support.json", info)
    r["elapsed_seconds"] += info["seconds"]
    r["source_hashes"].update(
        {
            p.name: fast.digest(p)
            for p in (
                out / "decision.json",
                out / "support.json",
                Path(__file__),
                Path(history_evidence.__file__),
            )
        }
    )
    save(out / "portable-results.json", r)
    return r
