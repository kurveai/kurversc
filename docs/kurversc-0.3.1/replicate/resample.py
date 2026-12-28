"""Conditional entity bootstrap for the six additional forecasts. Inputs are frozen predictions."""

import numpy as np


def bootstrap(y, p, metric, seed=42, n=1000):
    """Return paired resamples for each local metric. Each entity occurs once."""
    rng = np.random.default_rng(seed)
    length = len(y)
    if metric == "AUROC":
        assert np.isin(y, [0, 1]).all()
        _, group = np.unique(p, return_inverse=True)
        levels = int(group.max()) + 1

        def draw(w):
            pos = np.bincount(group, weights=w * y, minlength=levels)
            neg = np.bincount(group, weights=w * (1 - y), minlength=levels)
            assert pos.sum() * neg.sum() > 0
            return [100 * (pos @ (neg.cumsum() - 0.5 * neg)) / (pos.sum() * neg.sum())]

        keys = ["AUROC"]
    else:
        assert metric == "MAE"
        err = np.abs(y - p)
        sq = err**2
        y2 = y**2

        def draw(w):
            return [
                (w @ err) / length,
                1 - (w @ sq) / ((w @ y2) - (w @ y) ** 2 / length),
            ]

        keys = ["MAE", "R²"]
    result = np.array(
        [
            draw(np.bincount(rng.integers(length, size=length), minlength=length))
            for _ in range(n)
        ]
    )
    assert np.isfinite(result).all()
    return {
        k: np.quantile(result[:, i], [0.025, 0.975]).tolist()
        for i, k in enumerate(keys)
    }
