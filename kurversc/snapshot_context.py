"""Opt-in training supports aligned by calendar or by past feature distributions.

Operate on mature snapshot rows independently of graph construction and of
the downstream estimator. No evaluation labels or features enter a support.
"""

from numbers import Integral
import numpy as np
import pandas as pd
from . import recovery_context


def annual_origins(times, origin, horizon):
    """Closest available origin to each anniversary, within half a forecast window."""
    dates = pd.DatetimeIndex(times).unique().sort_values()
    now = pd.Timestamp(origin)
    step = pd.Timedelta(horizon)
    if dates.hasnans or pd.isna(now) or pd.isna(step) or step <= pd.Timedelta(0):
        raise ValueError("Expected complete dates and a positive horizon")
    if dates.empty:
        return dates
    if dates[-1] >= now:
        raise ValueError("Only historical origins may be compared")
    prior = []
    for years in range(1, now.year - dates[0].year + 1):
        anchor = now - pd.DateOffset(years=years)
        distance = abs(dates - anchor)
        index = distance.argmin()
        if distance[index] <= step / 2:
            prior.append(index)
    return dates.take(sorted(set(prior)))


def matched_supports(source, train, origin, *, rows, seed=0):
    """Return positions for fixed-size matched comparisons on released rows.

    The other contexts are controls for fitting a second model on the same
    number of recent or pooled examples. All arms use the existing sampler.
    Empty or one-class annual histories are ineligible.
    """
    if not isinstance(rows, Integral) or isinstance(rows, bool) or rows < 2:
        raise ValueError("Expected at least two training rows")
    t = source.task
    now = pd.Timestamp(origin)
    past = source.mature_labels(train.reset_index(drop=True), now)
    past = past.loc[past[t.time_col] < now]
    periods = annual_origins(past[t.time_col], now, t.timedelta)
    if len(periods) < 2:
        raise ValueError("Insufficient annual history")
    annual = np.flatnonzero(past[t.time_col].isin(periods))
    if t.definition.kind == "classification" and not np.array_equal(
        np.unique(past[t.target_col].iloc[annual]), [0, 1]
    ):
        raise ValueError("Annual history lacks both classes")
    recent = recovery_context.window(t, past, 1)
    pool = recovery_context.window(t, past, 0)
    cap = min(rows, len(annual), len(recent))
    if cap < 2:
        raise ValueError("Insufficient matched support")
    positions = past.index.to_numpy()
    return {
        name: positions[recovery_context.draw(t, past, idx, cap, seed)]
        for name, idx in (("annual", annual), ("recent", recent), ("pool", pool))
    }


def cohort_distances(times, features):
    """Distance from each mature cohort to the latest one, using training data only.

    Average squared Hellinger distance over numeric marginals. Quantile cuts
    make feature units irrelevant. A separate bin preserves missingness.
    Computation needs one numeric vector at a time, never a row-by-row join.
    """
    if not times.index.equals(features.index) or not len(features.columns):
        raise ValueError("Provide aligned training cohorts and features")
    codes, dates = pd.factorize(times, sort=True)
    if len(dates) < 2 or (codes < 0).any():
        raise ValueError("At least two complete historical cohorts required")
    totals = np.bincount(codes)[:, None]
    distance = np.zeros(len(dates))
    for name in features:
        x = features[name].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(x)
        if not valid.any():
            continue
        cuts = np.unique(np.quantile(x[valid], np.arange(1, 8) / 8))
        bins = np.searchsorted(cuts, x)
        width = len(cuts) + 2
        bins[~valid] = width - 1
        counts = np.bincount(codes * width + bins, minlength=len(dates) * width)
        roots = np.sqrt(counts.reshape(-1, width) / totals)
        distance += np.square(roots - roots[-1]).sum(axis=1) * 0.5
    return pd.Series(distance / len(features.columns), index=dates)


def cohort_supports(source, train, features, pool, cutoff, *, seed=0):
    """Compare matched-size controls and an age split inside a bounded pool.

    Input positions refer to the *original* pooled draw, with no extra weight
    for rows retained by other challengers. The features must be training-only.
    Cohorts enter as units until the row cap, with random sampling only at
    the boundary. Drop invalid one-class fits without altering any other arm.
    """
    t = source.task
    ids = np.asarray(pool)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 4
        or ids.min() < 0
        or ids.max() >= len(train)
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct bounded pool positions")
    if not train.index.equals(features.index) or {
        t.entity_col,
        t.time_col,
        t.target_col,
    }.intersection(features):
        raise ValueError(
            "Training features must be aligned and exclude keys and targets"
        )
    rows = train.iloc[ids]
    times = rows[t.time_col]
    if (times >= pd.Timestamp(cutoff)).any() or len(
        source.mature_labels(rows, pd.Timestamp(cutoff))
    ) != len(ids):
        raise ValueError("Unreleased or future observations in pool")
    result = {"full": np.sort(ids)}
    if times.nunique() < 2:
        return result
    d = cohort_distances(times, features.iloc[ids])
    # Prefer newer dates on a tie. Use the same shuffle in every ordering.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    codes = d.index.get_indexer(times)
    if (codes < 0).any():
        raise ValueError("Missing cohort assignments")
    near = np.argsort(d.to_numpy()[::-1], kind="stable")
    priority = np.empty_like(near)
    priority[len(d) - 1 - near] = np.arange(len(d))
    cap = len(ids) // 2

    def ordered(order):
        return ids[perm[np.argsort(order[perm], kind="stable")]]

    by_age = ordered(-codes)
    candidates = {
        "random": ids[perm[:cap]],
        "newer": by_age[:cap],
        "older": by_age[cap:],
        "similar": ordered(priority[codes])[:cap],
    }
    for name, selection in candidates.items():
        if (
            t.definition.kind == "classification"
            and train[t.target_col].iloc[selection].nunique() != 2
        ):
            continue
        result[name] = np.sort(selection)
    return result
