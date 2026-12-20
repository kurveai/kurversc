"""Bind existing two-hop child paths to the same GraphReduce request plans."""

from itertools import islice

import pandas as pd
from .fast_graph import col
from .request_families import _fit, _aligned, _block, _payload


def _through(g):
    # The fast graph owns the path enumeration and effective source clocks.
    for child, parent_key, via in g.paths():
        if via is None or not child.clock:
            continue
        parent, owner = via
        if not parent.pk:
            continue
        g.build(child)
        g.build(parent)
        yield dict(
            edge=f"{child.name}.{parent_key} via {parent.name}.{owner}",
            source=(
                f"{child.node} a JOIN {parent.node} m "
                f"ON a.{col(parent_key)}=m.{col(parent.pk)}"
            ),
            entity=f"m.{col(owner)}",
            clock=f"a.{col(child.clock)}",
            available="greatest(m.__kr_ready,a.__kr_ready)",
            measures=_payload(child, "a", g.task, 4),
            inclusive=False,
        )


def through_frames(g, *, frozen=None, max_paths=4):
    """Retain terminal row grain and never make a late ancestor visible early."""
    from graphreduce.request_reduction import RequestReduction

    if frozen is None and g.phase != "inner":
        raise ValueError("A frozen plan is required outside training")
    if not 1 <= max_paths <= 8:
        raise ValueError("Invalid path limit")
    paths = list(islice(_through(g), max_paths))
    if frozen is not None and len(paths) != len(frozen):
        raise ValueError("Path count changed")
    for i, obs in enumerate(paths):
        schema = dict(
            edge=obs["edge"], payload=[[k, kind] for k, kind, _ in obs["measures"]]
        )
        if frozen is not None and frozen[i]["schema"] != schema:
            raise ValueError("Path schema changed")
        profile = _fit(g, obs) if frozen is None else frozen[i]["profile"]
        meta = dict(schema=schema, profile=profile)
        if profile is None:
            yield meta, pd.DataFrame(index=range(g.n))
            continue
        plan = RequestReduction(**profile["plan"])
        frame = g.frame(plan.sql(_aligned(obs)))
        if list(frame) != list(plan.columns):
            raise ValueError("Projection changed")
        yield meta, _block(frame, "through", i)
