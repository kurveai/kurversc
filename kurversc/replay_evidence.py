"""As-of evidence for SupportBlend's choice between ordinary and replay forecasts."""

import numpy as np
import pandas as pd
from graphreduce.base_reliability import availability_gap, observation_support
from .replay_safeguards import GROUPS


def replay_evidence(ledger, entities, dates, groups, *, boundary, horizon):
    """Use one released target per entity and origin. No target from the query.

    The recent window is the latter half of the available observation dates.
    Compare the entity's mean against its own previous history and movements
    in the population. Forecast delay and age are measured in task horizons.
    """
    cut = pd.Timestamp(boundary)
    step = pd.Timedelta(horizon)
    ids = pd.Index(entities)
    dates = pd.Series(dates).reset_index(drop=True)
    groups = np.asarray(groups)
    if (
        not len(ids)
        or len(ids) != len(dates)
        or ids.hasnans
        or groups.shape != (len(ids),)
        or not np.isin(groups, GROUPS).all()
        or (dates < cut).any()
    ):
        raise ValueError("Invalid request alignment, coverage or date")
    gap = availability_gap(dates, boundary=cut, horizon=step)
    h = ledger[["entity", "available", "y"]].copy()
    if (
        h.empty
        or h.isna().any().any()
        or not np.isfinite(h.y).all()
        or h.duplicated(["entity", "available"]).any()
        or (h.available > cut).any()
    ):
        raise ValueError("Use distinct mature ledger observations only")
    times = np.sort(h.available.unique())
    recent = h.available >= times[len(times) // 2]
    full = h.groupby("entity", sort=False).agg(
        n=("y", "size"), last=("available", "max"), avg=("y", "mean")
    )
    recent_stats = h.loc[recent].groupby("entity").y.agg(["size", "mean"])
    old = h.loc[~recent].groupby("entity").y.mean()
    seen = ids.isin(full.index)
    if not np.array_equal(seen, groups == "prior_label"):
        raise ValueError("Coverage conflicts with label ledger")
    base = full.reindex(ids)
    now = recent_stats.reindex(ids)
    age = ((cut - base["last"]) / step).to_numpy()
    support = observation_support(
        count=base.n.to_numpy(),
        recent=now["size"].to_numpy(),
        last=age,
        delay=gap,
        horizon=1.0,
    )
    x = pd.DataFrame(
        {
            "prior_label": seen.astype(float),
            "links_only": (groups == "links_only").astype(float),
        }
    )
    x["delay"] = np.log1p(gap)
    x["freshness"] = support.fresh_support
    x["recent_fraction"] = support.recent_fraction
    x["evidence"] = np.log1p(base.n.fillna(0).to_numpy())
    scale = max(float(h.y.std(ddof=0)), 1e-9)
    delta = (now["mean"].to_numpy() - old.reindex(ids).to_numpy()) / scale
    shift = (
        (h.loc[recent, "y"].mean() - h.loc[~recent, "y"].mean()) / scale
        if (~recent).any()
        else 0.0
    )
    both = np.isfinite(delta)
    x["both_windows"] = both.astype(float)
    x["population_drift"] = shift
    x["relative_drift"] = np.where(both, delta - shift, 0.0)
    x["drift_size"] = np.abs(x.relative_drift)
    return x
