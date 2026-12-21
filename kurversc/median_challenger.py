"""Propose one optional MAE model from the mature training distribution.

The caller supplies a bounded training view and validates against the incumbent.
This module neither reads query labels nor changes an incumbent on its own.
"""

import numpy as np
from . import learners
from .bounded_atom_median import BoundedAtomMedian
from .zero_aware_regression import ZeroAwareQuantileRegressor


def proposal(labels, *, learner):
    """Return an eligible objective, or abstain for unsupported distributions."""
    y = np.asarray(labels, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected finite mature regression labels")
    if (y < 0).any() or np.count_nonzero(y == 0) < 20 or np.count_nonzero(y > 0) < 20:
        return None
    if (
        y.max() <= 1
        and np.count_nonzero(y == 1) >= 20
        and np.count_nonzero((y > 0) & (y < 1)) >= 20
    ):
        if learners.supports(learner, "multiclass_classification") or learners.supports(
            learner, "classification"
        ):
            return "bounded"
    if learners.supports(learner, "classification"):
        return "zero_aware"
    return None


def fit(
    features,
    labels,
    *,
    categorical,
    learner,
    seed=0,
    threads=4,
    expected=None,
    screen=False,
):
    """Require a selected objective to remain eligible when refitting."""
    adapter = learners.resolve(learner, threads=threads)
    selected = proposal(labels, learner=adapter)
    if selected is None or (expected is not None and selected != expected):
        raise learners.UnsupportedObjective("No matching median challenger")
    if selected == "bounded":
        params = (
            {"iterations": 60}
            if screen and getattr(adapter, "accepts_tree_options", False)
            else None
        )
        return BoundedAtomMedian(seed=seed, learner=adapter, model_params=params).fit(
            features, labels, categorical=categorical
        )
    return ZeroAwareQuantileRegressor(
        iterations=60 if screen else 300,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=10.0,
        quantiles=(0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 0.95),
        learner=adapter,
        random_state=seed,
        thread_count=threads,
    ).fit(features, labels, cat_features=categorical)
