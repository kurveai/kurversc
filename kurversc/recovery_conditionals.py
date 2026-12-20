"""Experimental feature blocks on the optimized graph. No changes to the default search.

Reuse the frozen event vocabulary and the bounded paired peer provider. The
optimized graph supplies point-in-time links and its existing maturity policy.
Use a full request matrix. Only frozen scale cohorts support outer replay.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from . import fast_propagation, recovery_events, recovery_rates
from .fast_graph import col
from .paired_peer_context import (
    _bounded_memberships,
    _paired_memberships,
    _reduce_peers,
)


def gated_events(g, profile):
    """Gate numeric payloads by categorical values before direct reduction."""
    blocks = []
    audit = {}
    for i, (table, key) in enumerate(recovery_events.direct_paths(g)):
        if not table.clock:
            continue
        p = profile["tables"][table.name]
        fields = []
        params = []
        for j, (category, values, numeric) in enumerate(p["categories"]):
            typ = "double" if numeric else "varchar"
            predicate = f"cast(a.{col(category)} as {typ})=?"
            for k, value in enumerate(values[:3]):
                for m, (measure, _) in enumerate(p["numeric"][:4]):
                    if category == measure:
                        continue
                    name = f"gated{i}_c{j}_v{k}_x{m}"
                    gated = f"case when {predicate} then a.{col(measure)} end"
                    fields.append(f"avg({gated}) as {name}_mean")
                    fields.append(f"sum({gated}) as {name}_sum")
                    params.extend([value, value])
        if not fields:
            continue
        g.build(table)
        frame = (
            g.con.execute(
                f"""select q.rid,{",".join(fields)}
            from q join {table.node} a on q.entity=a.{col(key)} and a.__kr_ready<q.cut
            group by q.rid""",
                params,
            )
            .fetchdf()
            .set_index("rid")
        )
        audit[f"{table.name}.{key}"] = dict(
            columns=len(fields),
            linked=len(frame),
            populated=int(frame.notna().any(axis=1).sum()),
        )
        blocks.append(frame.reindex(range(g.n)).astype("float32"))
    return pd.concat(blocks, axis=1) if blocks else pd.DataFrame(
        index=range(g.n)
    ), audit


def peer_links(g, routes, *, max_contexts=4, max_neighbors=8):
    """Rank on historical link coverage only. Bound each side before pairing."""
    if g.phase != "inner" or g.projected:
        raise ValueError("Requires full inner graph")
    ranked = []
    for route in routes:
        statement, _ = fast_propagation.membership(g, route, all_requests=True)
        shared = g.sql(f"""with past as (
            select distinct l.entity,m.obj from ({statement}) m
            join historical_labels l using(rid)
        ), grouped as (select entity,count(*) over(partition by obj) as n from past)
        select count(distinct entity) from grouped where n>1""").fetchone()[0]
        if shared:
            ranked.append((-shared, len(route["path"]), route["id"], statement))
    result = {}
    for _, _, index, statement in sorted(ranked)[:max_contexts]:
        rows = g.sql(f"""select distinct rid as __example_id,obj as __neighbor_key_0
            from ({statement}) m""").fetchdf()
        result[index] = _bounded_memberships(rows, max_neighbors)
    return result


def paired_blocks(
    g, links, *, max_pair_memberships=32, prior_strength=5.0, minimum_support=2
):
    """Cache each link set once and reduce snapshots using the original estimator."""
    if g.phase != "inner" or g.projected:
        raise ValueError("Requires full inner graph")
    requests = (
        g.sql("select rid,entity,cut from requests_input order by rid")
        .fetchdf()
        .set_index("rid")
    )
    assert requests.index.equals(pd.RangeIndex(g.n))
    history = (
        g.sql("""select rid,entity,y,ready,cut from historical_labels join requests_input
        using(rid,entity) order by ready,cut,rid""")
        .fetchdf()
        .set_index("rid")
    )
    origins = requests.groupby("cut").groups

    def reduce(link, prior=None):
        parts = []
        # Keep only one maturity snapshot in memory even with many origins.
        for cutoff, idx in origins.items():
            query = requests.loc[idx]
            latest = history[history.ready <= cutoff].drop_duplicates(
                "entity", keep="last"
            )
            current = link[link["__example_id"].isin(query.index)]
            parts.append(
                _reduce_peers(
                    link,
                    current,
                    latest,
                    query,
                    entity="entity",
                    target="y",
                    prior_strength=prior_strength,
                    minimum_support=minimum_support,
                    prior=prior,
                )
            )
        return pd.concat(parts).sort_index()

    single = {i: reduce(link) for i, link in links.items()}
    pair = {}
    for i, j in combinations(links, 2):
        link = _paired_memberships(links[i], links[j], max_pair_memberships)
        broad = pd.concat([single[i].shrunk_mean, single[j].shrunk_mean], axis=1).mean(
            axis=1
        )
        pair[f"{i}_{j}"] = reduce(link, broad)

    def block(d, prefix):
        if not d:
            return pd.DataFrame(index=range(g.n))
        return pd.concat(
            [frame.add_prefix(f"{prefix}{k}_") for k, frame in d.items()], axis=1
        ).astype("float32")

    return block(single, "single"), block(pair, "pair")


def fit_scale_cohorts(g, scale):
    """Fit GraphReduce distribution cuts on the same strictly historical scale."""
    from graphreduce.distribution_sketch import DistributionSketch

    if g.phase != "inner":
        raise ValueError("Fit scale cohorts on the inner graph only")
    g.build(g.root)
    sketch = DistributionSketch()
    amount = col(scale["column"])
    sample = g.sql(f"""SELECT {amount} as magnitude FROM {g.root.node}
        WHERE __kr_ready < (SELECT min(cut) FROM requests_input)
          AND isfinite({amount}) AND {amount}>0
        ORDER BY hash({col(g.root.pk)}),{col(g.root.pk)} LIMIT {sketch.max_fit_rows}""").fetchdf()
    return sketch.fit(sample) if len(sample) else None


def matched_rates(
    g, routes, scale, *, limits=recovery_events.Limits(), by_scale=False, frozen=None
):
    """Condition historical rates on shared object AND an observed root category.

    Preserve the bounded vocabulary, source-clock restrictions, own-entity
    removal and rate operators. The category key is never a learner feature.
    With by_scale, use GraphReduce's training-only distribution sketch to
    assign the root scale to a cohort instead of matching a named category.
    """
    if g.projected or g.phase not in {"inner", "outer"}:
        raise ValueError("Requires a full request matrix")
    if g.phase == "outer" and not (by_scale and frozen is not None):
        raise ValueError("Outer matching requires a frozen scale sketch")
    if frozen is not None and g.phase != "outer":
        raise ValueError("Fit the sketch on the inner graph")
    root = g.root
    g.build(root)
    if by_scale:
        sketch = frozen if frozen is not None else fit_scale_cohorts(g, scale)
        cuts = sketch.cutpoints_["magnitude"].tolist() if sketch is not None else []
        profile = dict(
            cutpoints=cuts,
            profile_rows=sketch.audit_["fit_rows"] if sketch is not None else 0,
        )
        if not cuts:
            return pd.DataFrame(index=range(g.n)), profile
        cats = [(scale["column"], list(range(len(cuts) + 1)), True)]
        payload = ""
    else:
        profile = recovery_events.profile(g, root, limits)
        cats = [spec for spec in profile["categories"] if spec[0] != scale["column"]]
        profile = dict(profile, categories=cats)
        payload = ", " + ", ".join(
            f"a.{col(name)} as attr{i}" for i, (name, _, _) in enumerate(cats)
        )
    blocks = []
    if not cats or not routes:
        return pd.DataFrame(index=range(g.n)), profile
    lib = recovery_rates.library()
    g.sql(f"""create temp table cond_obs as
        select q.rid, q.entity, q.cut as cutoff, l.y as outcome,l.ready,
            a.{col(scale["column"])} as exposure{payload}
        from requests_input q left join historical_labels l using(rid)
        left join {root.node} a on a.{col(root.pk)}=q.entity and a.__kr_ready<q.cut""")
    registered = False
    try:
        metadata = "cond_obs"
        if by_scale:
            # A single value per request yields a vector of CDF indicators.
            # Use the vector only as a join key. GraphReduce owns all cuts,
            # tie handling, coverage and peer aggregation.
            obs = g.sql(
                "SELECT rid, exposure as magnitude FROM cond_obs ORDER BY rid"
            ).fetchdf()
            keys = pd.DataFrame({"__example_id": obs.rid})
            cdf = sketch.transform(keys, obs[["magnitude"]], pd.RangeIndex(g.n))
            buckets = cdf.filter(like="__cdf").sum(axis=1, min_count=1)
            g.con.register(
                "cond_bins", pd.DataFrame({"rid": cdf.index, "attr0": buckets})
            )
            registered = True
            metadata = "cond_bins"
        for route in routes:
            statement, _ = fast_propagation.membership(g, route, all_requests=True)
            g.sql(
                f"create temp table cond_objects as select distinct rid,obj from ({statement}) m"
            )
            try:
                for i, (_, vocab, num) in enumerate(cats):
                    typ = "double" if num else "varchar"
                    placeholders = ", ".join("?" for _ in vocab)
                    g.con.execute(
                        f"""create temp table cond_links as
                        select rid, struct_pack(neighbor:=obj, category:=attr{i}) as obj
                        from cond_objects join {metadata} using(rid)
                        where cast(attr{i} as {typ}) in ({placeholders})""",
                        vocab,
                    )
                    try:
                        query = lib.peer_rate_sql(
                            "cond_obs", "cond_links", as_of_links=True
                        )
                        rates = g.frame(query).astype("float32")
                        prefix = (
                            f"scale{route['id']}_"
                            if by_scale
                            else f"matched{route['id']}_c{i}_"
                        )
                        blocks.append(rates.add_prefix(prefix))
                    finally:
                        g.sql("drop table cond_links")
            finally:
                g.sql("drop table cond_objects")
    finally:
        if registered:
            g.con.unregister("cond_bins")
        g.sql("drop table cond_obs")
    return pd.concat(blocks, axis=1).replace([np.inf, -np.inf], np.nan), profile
