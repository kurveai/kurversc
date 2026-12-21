"""Bounded training contexts on one graph. Use the existing calibration split and blend."""

import numpy as np
import pandas as pd

from . import fast, fast_search, fast_selection, recovery_context, recovery_search
from graphreduce.request_families import request_frames, observations


SUPPORTS = ("recent", "five", "pool")


def history_view(graph, tempo_blocks, *, frozen=None):
    """Direct graph plus existing GraphReduce timing, waiting and linked payloads."""
    if graph.phase != "inner" and frozen is None:
        raise ValueError("Outer requests require a frozen plan")
    matrix, tr, ev = graph.materialize()
    blocks = [matrix]
    info = {}
    for family in ("linked", "wait"):
        archived = None if frozen is None else frozen[family]
        info[family] = []
        for meta, x in request_frames(graph, family, frozen=archived):
            info[family].append(meta)
            if x.shape[1]:
                blocks.append(graph.compact(x))
    info["tempo"] = []
    if next(observations(graph, "direct"), None) is not None:
        expected = None if frozen is None else frozen["tempo"]
        for signature, block in tempo_blocks(graph, expected):
            info["tempo"].append(signature)
            blocks.append(graph.compact(block))
    if frozen is not None and info != frozen:
        raise ValueError("Graph schema differs from the fitted history view")
    pieces = {k: part[k] for part in blocks for k in part}
    if sum(p.shape[1] for p in blocks) != len(pieces) or any(
        not p.index.equals(matrix.index) for p in blocks
    ):
        raise ValueError("History blocks must preserve columns and row alignment")
    return pd.DataFrame(pieces, copy=False), tr, ev, info


def predict(learner, task, x, train, fields, positions, budget):
    """Compute each distinct support once. Always cap gathers, including refits."""
    if not fields or not set(fields).isdisjoint(
        [task.target_col, task.entity_col, task.time_col]
    ):
        raise ValueError("Predictors must exclude the request keys and target")
    out, log, cache = {}, {}, {}
    for name in SUPPORTS:
        ids = np.asarray(positions[name])
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or len(ids) > budget.context_rows
            or ids.min() < 0
            or ids.max() >= len(train)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Invalid or oversized historical support")
        token = recovery_search.digest_rows(ids)
        if token not in cache:
            out[name], log[name] = fast_search.predict(
                learner, task, x, train, fields, (), ids, budget
            )
            cache[token] = name
        else:
            out[name] = out[cache[token]]
            log[name] = {"reused": cache[token]}
    return out, log


def calibrate(source, ev, reference, members):
    """Collapse identical fits and learn one set of weights using calibration entities."""
    mask = fast_selection.calibration_mask(ev[source.task.entity_col].to_numpy())
    if not mask.any():
        return {"reference": 1.0}
    unique = {"reference": np.asarray(reference)}
    for name in SUPPORTS:
        if not any(
            np.array_equal(members[name][mask], a[mask]) for a in unique.values()
        ):
            unique[name] = members[name]
    votes = fast.select(source, ev.loc[mask], recovery_context.subset(unique, mask))
    if votes["blend_score"] is None:
        return {"reference": 1.0}
    return {key: float(weight) for key, weight in votes["weights"].items()}


def mix(weights, reference, members):
    if (
        not weights
        or min(weights.values()) < 0
        or not np.isclose(sum(weights.values()), 1)
    ):
        raise ValueError("Expected a convex blend")
    values = {"reference": reference, **members}
    return fast.blend({k: values[k] for k in weights}, weights)
