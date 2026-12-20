"""Share one entity bootstrap across a panel of frozen AUROC forecasts."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from . import fast_selection


class _PairOrder:
    """Cache where minority-class rows fall among sorted opposing scores."""

    def __init__(self, scores, groups, positive):
        # Swapping the classes and reversing the score preserves the AUROC.
        if positive.sum() > len(positive) // 2:
            positive = ~positive
            scores = -scores
        neg = np.flatnonzero(~positive)
        pos = np.flatnonzero(positive)
        neg = neg[np.argsort(scores[neg])]
        pos = pos[np.argsort(scores[pos])]
        self.majority = groups[neg]
        self.minority = groups[pos]
        a, b = scores[neg], scores[pos]
        self.lower = np.searchsorted(a, b, side="left")
        upper = np.searchsorted(a, b, side="right")
        self.ties = np.flatnonzero(upper != self.lower)
        self.upper = upper[self.ties]

    def auc(self, weights, cumulative):
        # Multiplicities are integers. Count all lower scores and half the
        # equally ranked scores. The prefix starts with an empty set.
        n = len(self.majority)
        cumulative[0] = 0
        np.cumsum(weights[self.majority], dtype=np.float64, out=cumulative[1 : n + 1])
        wins = cumulative[self.lower]
        if self.ties.size:
            wins[self.ties] = 0.5 * (wins[self.ties] + cumulative[self.upper])
        votes = weights[self.minority]
        pairs = cumulative[n] * votes.sum()
        if not pairs:
            return np.nan
        return np.sum(wins * votes) / pairs


def auc_draws(
    y,
    predictions: Mapping[str, np.ndarray],
    entities,
    *,
    repeats=fast_selection.REPEATS,
    seed=fast_selection.BOOTSTRAP_SEED,
):
    """Bootstrap each score using matching whole-entity draws.

    Supply one vector per forecast, aligned by row. Keys keep their order.
    A single-class draw is NaN for every forecast and retains its draw index.
    Callers can discard it jointly before calculating paired intervals.
    Preparation uses linear memory per forecast. Weights and a single
    cumulative buffer are reused across forecasts and released after the run.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or np.shape(entities) != y.shape or not predictions or repeats < 1:
        raise ValueError("Aligned rows, predictions and positive draw count required")
    if not np.isin(y, [0, 1]).all() or not y.any() or y.all():
        raise ValueError("Both binary classes required")
    groups, labels = pd.factorize(entities, sort=True)
    n = len(labels)
    if n < 2 or (groups < 0).any():
        raise ValueError("Need at least two distinct, nonmissing entities")
    prepared = {}
    positive = y.astype(bool)
    for name, pred in predictions.items():
        arr = np.asarray(pred, dtype=float)
        if arr.shape != y.shape or not np.isfinite(arr).all():
            raise ValueError("Finite aligned score vectors required")
        prepared[name] = _PairOrder(arr, groups, positive)
    rng = np.random.default_rng(seed)
    result = {k: np.empty(repeats, dtype=float) for k in prepared}
    cumulative = np.empty(len(y) + 1, dtype=float)
    for i in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        for k, order in prepared.items():
            result[k][i] = order.auc(weights, cumulative)
    return result
