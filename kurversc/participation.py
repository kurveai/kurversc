"""Opt-in participation features for time-stamped relational observations."""

import pandas as pd

from .forecast_propagation import Neighborhood, peer_messages


def participation_features(
    connection, entities, events, memberships, *, cutoff, horizon, max_neighbors=8
):
    """Compare the same peers over two completed horizons, excluding self.

    Each event has entity and ready. Each membership also has endpoint, a
    key namespaced by the caller. Use effective release clocks including all
    ancestors. A four-horizon lookback for links ends before either measured
    window. No outcomes, feature names or learner parameters are required.
    """
    cut = pd.Timestamp(cutoff)
    h = pd.Timedelta(horizon)
    ids = pd.Index(entities)
    if (
        pd.isna(cut)
        or pd.isna(h)
        or h <= pd.Timedelta(0)
        or not len(ids)
        or not ids.is_unique
        or ids.hasnans
        or type(max_neighbors) is not int
        or max_neighbors < 1
    ):
        raise ValueError("Expected dated, distinct entities and positive budgets")
    start = cut - 2 * h

    def released(frame, lo, hi, columns):
        mask = (frame.ready >= lo) & (frame.ready < hi)
        return frame.loc[mask, columns].dropna()

    edges = released(memberships, start - 4 * h, start, ["entity", "endpoint", "ready"])
    # A stable tie break depends only on endpoint identity within the visible set.
    edges = (
        edges.groupby(["entity", "endpoint"], as_index=False, sort=False)
        .ready.max()
        .sort_values(["ready", "endpoint"], ascending=[False, True])
        .groupby("entity", sort=False)
        .head(max_neighbors)
    )
    active = released(events, start, cut, ["entity", "ready"])
    previous = active.loc[active.ready < cut - h].groupby("entity").size()
    recent = active.loc[active.ready >= cut - h].groupby("entity").size()

    def counts(raw, index):
        return raw.reindex(index, fill_value=0).to_numpy(dtype=float)

    result = pd.DataFrame(
        dict(own_previous=counts(previous, ids), own_recent=counts(recent, ids))
    )
    result["own_change"] = result.own_recent - result.own_previous
    result["level_links"] = counts(edges.groupby("entity").size(), ids)
    query = edges.loc[edges.entity.isin(ids), ["entity", "endpoint"]]
    members = edges.loc[edges.endpoint.isin(query.endpoint), ["entity", "endpoint"]]
    names = (
        "level_active",
        "level_volume",
        "change_started",
        "change_stopped",
        "change_volume",
    )
    if members.empty:
        result[names[0]] = 0.0
        result["level_support"] = 0.0
        result[list(names[1:])] = 0.0
        return result
    actors = pd.Index(members.entity.unique())
    past = Neighborhood(start, actors, members)
    now = Neighborhood(cut, ids, query)
    a = counts(previous, actors)
    b = counts(recent, actors)
    # Saturate counts to keep the message bounded without a fitted scale.
    signals = (
        b > 0,
        b / (1 + b),
        (a == 0) & (b > 0),
        (a > 0) & (b == 0),
        b / (1 + b) - a / (1 + a),
    )
    for name, signal in zip(names, signals):
        ((mean, n),) = peer_messages(
            connection, past, [now], available=cut, values=signal.astype(float)
        )
        result[name] = mean
        result["level_support"] = n
    return result
