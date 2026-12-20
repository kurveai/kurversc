"""Bind released relational links to GraphReduce's ordinary request summaries."""

import pandas as pd
from .fast_graph import col
from .recovery_events import direct_paths
from .request_families import _aligned, _block, _fit


def _edges(g):
    for table, key in direct_paths(g):
        if not table.clock:
            continue
        for other, parent in sorted(table.parents.items()):
            if other not in (key, table.pk) and g.db[parent].pk:
                yield table, key, other, parent


def request_state(g, *, frozen=None, max_paths=2):
    """Reduce participant history at first and subsequent contacts, one path at a time."""
    from graphreduce.interaction_history import interaction_history_sql
    from graphreduce.request_reduction import RequestReduction

    if frozen is None and g.phase != "inner":
        raise ValueError("A refit must use the locked relationship plan")
    if not 1 <= max_paths <= 4:
        raise ValueError("Expected one to four paths")
    specs = list(_edges(g))[:max_paths]
    if frozen is not None and len(frozen) != len(specs):
        raise ValueError("Relationship paths changed")
    h = int(pd.Timedelta(g.task.timedelta).value)
    metadata = []
    parts = []
    for j, (table, key, other, parent) in enumerate(specs):
        schema = dict(
            source=table.name,
            entity=key,
            counterpart=other,
            parent=parent,
            horizon_ns=h,
        )
        if frozen is not None and schema != frozen[j]["schema"]:
            raise ValueError("Relationship schema changed")
        g.build(table)
        # The existing graph has already propagated every required ancestor clock.
        # Use all released actors, including those outside the supervised sample.
        valid = f"AND {col(key)}<>{col(other)}" if parent == g.root.name else ""
        edges = f"""SELECT {col(key)} AS entity,{col(other)} AS obj,__kr_ready AS ready
            FROM {table.node} WHERE __kr_ready < (SELECT max(cut) FROM q) {valid}"""
        sql = interaction_history_sql(edges, horizon_ns=h)
        name = f"kr_contact_{j}"
        g.sql(f"CREATE TEMP TABLE {name} AS SELECT * EXCLUDE(obj) FROM ({sql})")
        try:
            obs = dict(
                source=f"{name} a",
                clock="make_timestamp_ns(a.ready)",
                entity="a.entity",
                available="a.ready",
                inclusive=False,
                measures=[
                    (field, "value", f"a.{field}")
                    for field in ("new_pair", "prior_others", "observed_age")
                ],
            )
            profile = _fit(g, obs) if frozen is None else frozen[j]["profile"]
            metadata.append(dict(schema=schema, profile=profile))
            if profile is None:
                continue
            plan = RequestReduction(**profile["plan"])
            frame = g.frame(plan.sql(_aligned(obs)))
            if list(frame) != list(plan.columns):
                raise ValueError("Frozen feature schema changed")
            parts.append(_block(frame, "contact", j))
        finally:
            g.sql(f"DROP TABLE {name}")
    return metadata, pd.concat(parts, axis=1) if parts else pd.DataFrame(
        index=range(g.n)
    )
