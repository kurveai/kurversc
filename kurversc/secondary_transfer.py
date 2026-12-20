"""Rebuild a historically admitted binary blend on a single masked graph.

The caller supplies the primary and companion adapters. The input feature
matrix is ordered training first, then queries. Only column names are frozen.
"""

import numpy as np
import pandas as pd
from kurversc import learners, recovery_context
from . import activity_secondary as secondary


def supported(groups, method):
    """Require the same choice on independent seed groups and at least three dates."""
    if len(groups) < 2 or not method:
        return False
    for decision in groups.values():
        if decision.get("status") != "supported" or decision.get("selected") != method:
            return False
        est = decision.get("estimates", {}).get(method, {})
        gains = np.asarray(est.get("gains", ()), float)
        lower = est.get("lower")
        if (
            gains.ndim != 1
            or len(gains) < 3
            or not np.isfinite(gains).all()
            or gains.min() <= 0
            or lower is None
            or not np.isfinite(lower)
            or lower <= 0
        ):
            return False
    return True


def forecast(
    source,
    x,
    train,
    query,
    incumbent,
    *,
    categorical,
    primary,
    companion=None,
    seeds,
    active=None,
):
    """Fit the selected learner on a smaller context, optionally with an explicit companion, using at most 32,768 rows per fit."""
    t = source.task
    keys = [t.entity_col, t.time_col]
    protected = {*keys, t.target_col, getattr(t, "label_available_at", None)}
    if (
        t.definition.kind != "classification"
        or learners.bounded(primary)
        or (companion is not None and learners.bounded(companion))
    ):
        raise learners.UnsupportedObjective(
            "Unbounded binary adapters required for this plan"
        )
    if (
        len(x) != len(train) + len(query)
        or not x.columns.is_unique
        or not len(query)
        or protected.intersection(x)
        or t.target_col in query
        or query.duplicated(keys).any()
        or len(incumbent) != len(query)
        or not query[keys]
        .reset_index(drop=True)
        .equals(incumbent[keys].reset_index(drop=True))
    ):
        raise ValueError("Expected aligned masked features and forecast keys")
    cut = query[t.time_col].min()
    if (
        pd.isna(cut)
        or not query[t.time_col].eq(cut).all()
        or len(source.mature_labels(train, cut)) != len(train)
    ):
        raise ValueError(
            "All training labels must be released at a common query cutoff"
        )
    seeds = tuple(seeds)
    if not 1 <= len(seeds) <= 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply one to three distinct seeds")
    base = incumbent.prediction.to_numpy(float)
    if active is None:
        active = np.ones(len(query), bool)
    secondary.update(base, base, active)
    if not np.any(active):
        return base.copy()
    ids = recovery_context.draw(t, train, np.arange(len(train)), 65536, 0)
    if len(ids) > 32768:
        ids = ids[
            np.sort(np.random.default_rng(718).choice(len(ids), 32768, replace=False))
        ]
    X = x.iloc[ids].reset_index(drop=True)
    q = x.iloc[len(train) :].reset_index(drop=True)
    y = train[t.target_col].iloc[ids].reset_index(drop=True)
    a, b = secondary.prepare(X, q, categorical)
    other = None if companion is None else learners.resolve(companion)
    members = []
    for seed in seeds:
        p = secondary.fit_secondary(
            a, y, b, categorical=categorical, seed=seed, learner=primary
        )
        forecasts = [p]
        if other is not None:
            forecasts.append(
                other.fit(
                    X, y, kind="classification", categorical=categorical, seed=seed
                )(q)
            )
        for forecast in forecasts:
            if (
                np.shape(forecast) != base.shape
                or not np.isfinite(forecast).all()
                or np.min(forecast) < 0
                or np.max(forecast) > 1
            ):
                raise ValueError("Invalid binary companion")
        members.append(np.mean(forecasts, axis=0))
    return secondary.update(base, np.mean(members, axis=0), active)
