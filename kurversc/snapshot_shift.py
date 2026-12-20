"""Match a bounded historical sample to the most recent released training cohort."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .fast_selection import calibration_mask


def matched_draw(weights, *, seed=0):
    """Use common random numbers for the uniform and tilted half samples."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 1
        or len(weights) < 4
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Expected finite positive weights for a bounded pool")
    n = len(weights)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # Randomly assign ordered exponential clocks. With uniform weights the
    # order is exactly the existing cohort sampler's random permutation.
    clocks = np.empty(n)
    clocks[perm] = np.sort(rng.exponential(size=n))
    return np.argsort(clocks / weights, kind="stable")[: n // 2]


def cohort_odds(features, entities, recent, *, seed=0, fit_cap=32768):
    """Out-of-entity probability of recent membership divided by its prior.

    A pooled row is sampled in proportion to its density under the recent
    cohort divided by the pooled density, clipped to limit concentration.
    Group IDs determine only membership of the two disjoint prediction folds.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(recent)
    if (
        x.ndim != 2
        or not x.shape[1]
        or np.isinf(x).any()
        or y.shape != (len(x),)
        or y.dtype.kind != "b"
        or np.shape(entities) != y.shape
        or fit_cap < 2
    ):
        raise ValueError("Invalid cohort matching data")
    mask = calibration_mask(entities)
    ratios = np.ones(len(y))
    rng = np.random.default_rng(seed)
    for test in (mask, ~mask):
        ids = np.flatnonzero(~test)
        if len(ids) > fit_cap:
            ids = rng.choice(ids, fit_cap, replace=False)
        if not test.any() or len(np.unique(y[ids])) != 2:
            return None
        model = HistGradientBoostingClassifier(
            max_iter=48,
            max_leaf_nodes=7,
            min_samples_leaf=32,
            learning_rate=0.08,
            l2_regularization=2,
            early_stopping=False,
            random_state=seed,
        )
        model.fit(x[ids], y[ids])
        ratios[test] = model.predict_proba(x[test])[:, 1] / y[ids].mean()
    return np.clip(ratios, 0.25, 4.0)


def shifted_support(source, train, features, pool, cutoff, *, seed=0):
    """Return positions in the original matrix. Never inspect a query row."""
    t = source.task
    ids = np.asarray(pool)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 4
        or ids.min() < 0
        or ids.max() >= len(train)
        or len(np.unique(ids)) != len(ids)
        or not train.index.equals(features.index)
        or not features.columns.is_unique
        or {t.target_col, t.time_col, t.entity_col}.intersection(features)
    ):
        raise ValueError(
            "Expected aligned training-only features and distinct pool positions"
        )
    rows = train.iloc[ids]
    dates = rows[t.time_col]
    if (
        dates.isna().any()
        or dates.ge(pd.Timestamp(cutoff)).any()
        or len(source.mature_labels(rows, pd.Timestamp(cutoff))) != len(rows)
    ):
        raise ValueError("Only released training observations can enter matching")
    recent = dates.eq(dates.max()).to_numpy()
    if recent.all():
        return None
    w = cohort_odds(
        features.iloc[ids], rows[t.entity_col].to_numpy(), recent, seed=seed
    )
    if w is None or np.ptp(w) == 0:
        return None
    choice = matched_draw(w, seed=seed)
    picked = np.sort(ids[choice])
    if (
        t.definition.kind == "classification"
        and train[t.target_col].iloc[picked].nunique() != 2
    ):
        return None
    return picked, dict(
        latest=str(dates.max()),
        recent_share=float(recent.mean()),
        sampled_share=float(recent[choice].mean()),
        separation=float(roc_auc_score(recent, w)),
        effective_rows=float(w.sum() ** 2 / (w @ w)),
        pool_rows=len(ids),
    )
