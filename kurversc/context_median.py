"""Opt-in MAE readout on top of existing point-in-time regression features."""

from math import isqrt

import numpy as np
from . import learners

from .ordered_regression import OrderedTargetRegressor
from .recovery_context import window


def mixture_median(parts):
    """Lower median of equal-weight distributions on possibly different supports.

    Supply (values, probabilities) pairs. Each row of the probability matrix
    corresponds to a query, and each column to a value in that member's support.
    There is no requirement that members use the same bins or the same learner.
    """
    atoms, masses = [], []
    for values, probabilities in parts:
        v = np.asarray(values, dtype=float)
        p = np.asarray(probabilities, dtype=float)
        if (
            v.ndim != 1
            or not len(v)
            or not np.isfinite(v).all()
            or p.ndim != 2
            or p.shape[1] != len(v)
            or (masses and len(p) != len(masses[0]))
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-7)
        ):
            raise ValueError("Expected aligned finite probability distributions")
        atoms.append(v)
        masses.append(p)
    if not masses:
        raise ValueError("At least one predictive distribution is required")
    values = np.concatenate(atoms)
    order = np.argsort(values)
    cdf = np.cumsum(np.hstack(masses)[:, order] / len(masses), axis=1)
    return values[order][np.argmax(cdf >= 0.5, axis=1)]


def context_widths(periods):
    """Short, geometric middle and pooled histories in distinct mature origins."""
    if periods < 3:
        raise ValueError("Three distinct historical origins required")
    middle = isqrt(periods - 1) + 1
    return (2, middle, 0) if middle > 2 else (1, 2, 0)


def distributions(
    task,
    train,
    features,
    queries,
    *,
    categorical,
    seed,
    threads,
    max_rows,
    learner=learners.DEFAULT_BACKEND,
):
    """Fit three ordered regressions. The caller supplies already mature training rows.

    Queries contain only model features. A partial pooled support would make the
    window widths ambiguous, so the caller must check the full support fits.
    """
    if task.definition.kind != "regression" or not 0 < len(train) <= max_rows:
        raise ValueError("Requires bounded regression training support")
    if (
        not features.index.equals(train.index)
        or not train.index.is_unique
        or task.target_col in features
        or not features.columns.is_unique
        or not features.columns.equals(queries.columns)
    ):
        raise ValueError("Expected aligned, target-free feature matrices")
    if train[task.time_col].isna().any():
        raise ValueError("Missing training timestamps")
    widths = context_widths(train[task.time_col].nunique())
    cats = [i for i, column in enumerate(features) if column in categorical]
    for width in widths:
        ids = window(task, train, width)
        model = OrderedTargetRegressor(
            learner=learner,
            random_state=seed,
            bins=16,
            iterations=300,
            depth=6,
            thread_count=threads,
            l2_leaf_reg=10,
        )
        model.fit(
            features.iloc[ids], train[task.target_col].iloc[ids], cat_features=cats
        )
        yield width, model.medians_, model.predict_distribution(queries)
