"""Evaluate receipt-locked timing summaries on a shared mature history."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from graphreduce import request_families
from . import fast, fast_search, learners, recovery_search


@dataclass(frozen=True)
class TimingPlan:
    support: str
    columns: tuple[str, ...]
    families: dict
    seed: int = 0


def nominate(task, specs, groups, learner):
    """Require a common context. Do not silently substitute a different estimator."""
    if (
        not specs
        or task.definition.kind != "classification"
        or learners.bounded(learner)
    ):
        return None
    if any(s.estimator != "native" for s in specs.values()):
        return None
    contexts = {s.support for s in specs.values()}
    if len(contexts) != 1:
        return None
    return next(iter(contexts)), tuple(
        dict.fromkeys(k for s in specs.values() for k in groups[s.view])
    )


def blocks(graph, *, linked=False, frozen=None):
    """Reuse the feature families and inherited clock checks on the same graph."""
    modes = ("linked", "wait", "tempo") if linked else ("wait", "tempo")
    if frozen is not None and set(frozen) != set(modes):
        raise ValueError("Changed timing families")
    items = {}
    for mode in modes:
        saved = None if frozen is None else frozen[mode]
        items[mode] = list(
            request_families.request_frames(
                graph, mode, frozen=saved, max_paths=8 if mode == "tempo" else 4
            )
        )
    meta = {mode: [info for info, _ in seq] for mode, seq in items.items()}
    frames = {
        mode: pd.concat([x for _, x in seq], axis=1, verify_integrity=True)
        for mode, seq in items.items()
        if seq
    }
    return meta, frames


def predict(phase, specs, weights, frames, *, plan):
    base_score, timed, record = predict_components(
        phase, specs, weights, frames, plan=plan
    )
    return (base_score + timed) / 2, record


def predict_components(phase, specs, weights, frames, *, plan):
    """Share a single matrix across a relational blend and optional regularization."""
    chosen = nominate(phase.source.task, specs, phase.groups, phase.learner)
    if (
        chosen is None
        or chosen != (plan.support, plan.columns)
        or set(specs) != set(weights)
    ):
        raise ValueError("Mismatched model or shared context")
    matrix, extra, adapter, indexes, budget = _inputs(phase, frames, plan)
    task = phase.source.task
    scores, record = {}, {}
    for key, spec in specs.items():
        columns = [*recovery_search.fields(spec, phase.groups), *extra]
        scores[key], record[key] = fast_search.predict(
            adapter,
            task,
            matrix,
            phase.train,
            columns,
            phase.graph.categorical,
            indexes,
            budget,
        )
    base_score = fast.blend(scores, weights)
    timed, record["timing_companion"] = _fit_companion(
        phase, matrix, adapter, indexes, budget
    )
    return base_score, timed, record


def predict_companion(phase, frames, *, plan):
    """Fit one timing forecast using a support already in the primary graph."""
    if (
        phase.source.task.definition.kind != "classification"
        or learners.bounded(phase.learner)
        or plan.support not in phase.graph.positions
        or not plan.columns
    ):
        raise ValueError("Expected an available classification support")
    matrix, _, adapter, indexes, budget = _inputs(phase, frames, plan)
    return _fit_companion(phase, matrix, adapter, indexes, budget)


def _inputs(phase, frames, plan):
    # The frozen schema records an empty linked plan for graphs without a
    # usable second hop. It has no matrix block, unlike the required clocks.
    expected = set(plan.families)
    if plan.families.get("linked") == []:
        expected.discard("linked")
    if (
        not {"wait", "tempo"} <= frames.keys() <= {"linked", "wait", "tempo"}
        or set(frames) != expected
    ):
        raise ValueError("Missing timing inputs")
    if not phase.x.index.equals(pd.RangeIndex(len(phase.x))) or any(
        not x.index.equals(phase.x.index) for x in frames.values()
    ):
        raise ValueError("Timing inputs must align with the graph")
    indexes = np.asarray(phase.graph.positions[plan.support])
    if (
        indexes.ndim != 1
        or indexes.dtype.kind not in "iu"
        or len(indexes) < 2
        or indexes[0] < 0
        or indexes[-1] >= len(phase.train)
        or np.any(indexes[1:] <= indexes[:-1])
    ):
        raise ValueError("Invalid timing training support")
    for columns in (plan.columns, *(x.columns for x in frames.values())):
        if set(columns) & {
            phase.source.task.entity_col,
            phase.source.task.time_col,
            phase.source.task.target_col,
            getattr(phase.source.task, "label_available_at", None),
        }:
            raise ValueError("Key or target in timing features")
    extra = [frames[m] for m in ("linked", "wait") if m in frames]
    base = phase.x.loc[:, list(plan.columns)]
    matrix = pd.concat([base, *extra, frames["tempo"]], axis=1, verify_integrity=True)
    adapter = learners.resolve(phase.learner, threads=phase.threads)
    budget = fast_search.Budget(len(indexes), query_batch=8192, seed=plan.seed)
    return matrix, [c for frame in extra for c in frame], adapter, indexes, budget


def _fit_companion(phase, matrix, adapter, indexes, budget):
    companion = getattr(adapter, "regularized_adapter", lambda: adapter)()
    return fast_search.predict(
        companion,
        phase.source.task,
        matrix,
        phase.train,
        list(matrix),
        phase.graph.categorical,
        indexes,
        budget,
    )
