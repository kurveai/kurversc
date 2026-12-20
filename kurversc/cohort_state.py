"""Feed completed-cohort payloads to the existing GraphReduce request planner."""

import numpy as np
import pandas as pd
from .completed_history import CohortNormalizedHistory
from .request_families import _aligned, _block, _fit, _observations


def released_payload(ledger):
    """Group by both origin and release so a late observation cannot rewrite an early one."""
    if (
        ledger.empty
        or ledger[["entity", "cut", "ready", "y"]].isna().any().any()
        or (ledger.ready <= ledger.cut).any()
        or not np.isfinite(ledger.y).all()
        or ledger.duplicated(["entity", "cut"]).any()
    ):
        raise ValueError(
            "Complete released observations with unique entity and time required"
        )
    groups = ledger.groupby(["cut", "ready"], sort=False)["y"]
    return ledger[["entity", "cut", "ready"]].assign(
        **CohortNormalizedHistory.normalize(ledger.y, groups)
    )


def request_state(g, *, frozen=None):
    """Compute normalized history on the complete ledger, projecting only the requests.

    Sampling the ledger first would change the definition of the reference
    cohort. The forecast query is not joined until after normalization.
    """
    from graphreduce.request_reduction import RequestReduction

    if frozen is None and g.phase != "inner":
        raise ValueError("A frozen validation plan is required for refit")
    (obs,) = _observations(g, "history")
    ledger = g.sql(
        f"SELECT a.entity,b.cut,a.ready,a.y FROM {obs['source']} ORDER BY a.rid"
    ).fetchdf()
    if ledger.empty:
        return None, pd.DataFrame(index=range(g.n))
    payload = released_payload(ledger)
    del ledger
    fields = list(payload.columns[3:])
    obs.update(
        source="normalized_ledger a",
        clock="make_timestamp_ns(a.cut)",
        measures=[(name, "value", f'a."{name}"') for name in fields],
    )
    schema = dict(fields=fields, grouped_by=["origin", "release"])
    if frozen is not None and frozen["schema"] != schema:
        raise ValueError("Frozen normalization schema changed")
    g.con.register("normalized_ledger", payload)
    try:
        profile = _fit(g, obs) if frozen is None else frozen["profile"]
        metadata = dict(schema=schema, profile=profile)
        if profile is None:
            return metadata, pd.DataFrame(index=range(g.n))
        plan = RequestReduction(**profile["plan"])
        frame = g.frame(plan.sql(_aligned(obs)))
        if list(frame) != list(plan.columns):
            raise ValueError("Expected the frozen GraphReduce schema")
        return metadata, _block(frame, "cohort", 0)
    finally:
        g.con.unregister("normalized_ledger")
