"""Opt-in binding of released relationship paths to GraphReduce sequence features."""

from contextlib import contextmanager
from itertools import islice, chain
from uuid import uuid4

import pandas as pd
from .request_families import _observations, _block
from .through_requests import _through


def transition_frame(g, *, frozen=None, max_paths=12, include_through=True):
    """Use structural roles as channels. Keep the fit schema across snapshots.

    Requires the graph's request table. Effective ancestor release and raw
    event clocks are both strict. No payload, target, or raw key enters the
    feature matrix. Missing histories remain missing on the request grid.
    """
    from graphreduce.recurrence import channel_wait_sql

    with _channel_table(g, frozen, max_paths, include_through) as (plan, name):
        aligned = f"""SELECT q.rid AS e_rid, make_timestamp_ns(q.cut) AS q_cut,
                    a.stamp AS e_clock, a.channel AS e_channel
                FROM {name} a JOIN q ON q.entity=a.entity AND a.ready<q.cut"""
        view = g.frame(
            channel_wait_sql(
                aligned, horizon_ns=plan["horizon_ns"], channels=len(plan["edges"])
            )
        )
    return plan, _block(view, "transition", 0)


@contextmanager
def _channel_table(g, frozen, max_paths, include_through):
    """Bind both local and peer views to exactly the same released channels."""
    if g.phase != "inner" and frozen is None:
        raise ValueError("Outer forecasts need a frozen transition plan")
    if type(max_paths) is not int or not 2 <= max_paths <= 16:
        raise ValueError("Expected 2 to 16 paths")
    direct = _observations(g, "direct")
    candidates = chain(direct, _through(g)) if include_through else direct
    paths = list(islice(candidates, max_paths))
    if len(paths) < 2:
        raise ValueError("At least two timed paths are needed")
    plan = dict(
        edges=[o["edge"] for o in paths],
        horizon_ns=pd.Timedelta(g.task.timedelta).value,
    )
    if frozen is not None and frozen != plan:
        raise ValueError("Changed transition paths or horizon")
    pieces = [
        f"""SELECT {obs["entity"]} AS entity, {obs["clock"]} AS stamp,
                   {obs["available"]} AS ready, {i} AS channel
            FROM {obs["source"]} WHERE {obs["entity"]} IS NOT NULL"""
        for i, obs in enumerate(paths)
    ]
    # Materialize the narrow projection once, outside SharedGraph's batched
    # request joins. Do not filter by a later request's observation clock.
    name = "kr_channels_" + uuid4().hex
    g.sql(f"CREATE TEMP TABLE {name} AS " + " UNION ALL ".join(pieces))
    try:
        yield plan, name
    finally:
        g.sql(f"DROP TABLE {name}")


@contextmanager
def transition_ledger(g, *, frozen=None, max_paths=12, include_through=True):
    """Materialize the complete source for peer reductions, including nonreturns.

    Rids here refer to requests_input, before any supervised row selection.
    This temporary table includes completed outcomes for later forecasts only.
    Never project its rows directly as features.
    """
    from graphreduce.recurrence import transition_ledger_sql

    boundary = pd.Timestamp(g.source.manifest[g.phase + "_cutoff"]).value
    ledger = "kr_ledger_" + uuid4().hex
    try:
        with _channel_table(g, frozen, max_paths, include_through) as (plan, events):
            count = g.sql("SELECT count(*) FROM requests_input").fetchone()[0]
            if count == 0:
                raise ValueError("Empty peer history")
            for start in range(0, count, g.request_batch_size):
                sql = transition_ledger_sql(
                    f"SELECT rid,entity,cut FROM requests_input WHERE rid >= {start} AND rid < {start + g.request_batch_size}",
                    f"SELECT entity,stamp,ready,channel FROM {events}",
                    horizon_ns=plan["horizon_ns"],
                    channels=len(plan["edges"]),
                    boundary_ns=boundary,
                )
                command = (
                    f"INSERT INTO {ledger}"
                    if start
                    else f"CREATE TEMP TABLE {ledger} AS"
                )
                g.sql(f"{command} {sql}")
        yield plan, ledger
    finally:
        g.sql(f"DROP TABLE IF EXISTS {ledger}")


def transition_neighbors(g, *, frozen=None, max_paths=12):
    """Bind released one- and two-edge propagation routes to all request ids.

    A terminal object has the same identity across roles, but different
    terminal tables are separate namespaces. Keys are private join metadata.
    Each statement can be materialized separately to limit transient memory.
    """
    from .fast_propagation import Budget, membership, routes

    if g.phase != "inner" and frozen is None:
        raise ValueError("Outer neighborhoods require a frozen route plan")
    if type(max_paths) is not int or max_paths < 1:
        raise ValueError("Expected a positive path limit")
    paths, _ = routes(g, Budget(max_paths=max_paths, max_depth=2))
    if not paths:
        raise ValueError("No shared-object paths")
    plan = [[list(step[:5]) for step in route["path"]] for route in paths]
    if frozen is not None and frozen != plan:
        raise ValueError("Changed neighborhood paths")
    terminals = sorted({route["terminal"] for route in paths})
    g.build(g.root)
    statements = []
    for route in paths:
        namespace = terminals.index(route["terminal"])
        query, _ = membership(g, route, all_requests=True)
        statements.append(f"""SELECT DISTINCT rid, cut AS cutoff,
            struct_pack(kind := {namespace}, node := obj::VARCHAR) AS obj
            FROM ({query}) links""")
    return plan, statements


def peer_transition_batches(connection, plan, ledger, *, slot_limit=2, neighbors=None):
    """Reduce a complete GR ledger using the frozen path plan."""
    from graphreduce.recurrence import transition_peer_batches

    yield from transition_peer_batches(
        connection,
        ledger,
        horizon_ns=plan["horizon_ns"],
        channels=len(plan["edges"]),
        slot_limit=slot_limit,
        neighbors=neighbors,
    )


@contextmanager
def _neighbor_table(g, enabled, frozen, max_paths):
    if not enabled:
        yield None, None
        return
    paths, statements = transition_neighbors(g, frozen=frozen, max_paths=max_paths)
    name = "kr_neighbors_" + uuid4().hex
    try:
        for i, sql in enumerate(statements):
            command = f"INSERT INTO {name}" if i else f"CREATE TEMP TABLE {name} AS"
            g.sql(f"{command} {sql}")
        yield name, paths
    finally:
        g.sql(f"DROP TABLE IF EXISTS {name}")


def peer_transition_frame(
    g,
    *,
    frozen=None,
    max_paths=12,
    include_through=True,
    slot_limit=2,
    shared_neighbors=False,
    max_neighbor_paths=12,
):
    """Project activity peers, optionally requiring a shared object as well.

    With shared_neighbors, peer_support counts contributing peer-object
    memberships. Each supported object has equal weight in the final rate.
    """
    route_plan = None
    if shared_neighbors and frozen is not None:
        if set(frozen) != {"activity", "neighbors"}:
            raise ValueError("Expected frozen activity and neighborhood paths")
        route_plan = frozen["neighbors"]
        frozen = frozen["activity"]
    with (
        transition_ledger(
            g, frozen=frozen, max_paths=max_paths, include_through=include_through
        ) as (plan, rel),
        _neighbor_table(g, shared_neighbors, route_plan, max_neighbor_paths) as (
            neighbors,
            paths,
        ),
    ):
        values = pd.concat(
            peer_transition_batches(
                g.con, plan, rel, slot_limit=slot_limit, neighbors=neighbors
            )
        )
        ids = g.sql("""SELECT a.rid FROM q JOIN requests_input a USING(entity,cut)
             ORDER BY q.rid""").fetchdf()["rid"]
        if len(ids) != g.n or not ids.is_unique:
            raise ValueError("Expected unique request rows")
        mode = "peer_transition"
        if shared_neighbors:
            plan = dict(activity=plan, neighbors=paths)
            mode = "neighbor_transition"
        return plan, _block(values.loc[ids].reset_index(drop=True), mode, 0)
