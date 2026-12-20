"""Learn how much history to trust from time-ordered out-of-fold forecasts.

The learner sees three model outputs per row. It never sees request keys,
task names, graph internals, current outcomes or other rows at inference.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import history_portfolio as hp


def _matrix(members, kind):
    if kind not in {"classification", "regression"}:
        raise ValueError("Expected a classification or regression forecast")
    if set(members) != set(hp.SUPPORTS):
        raise ValueError("Expected all historical supports")
    columns = [np.asarray(members[key], dtype=float) for key in hp.SUPPORTS]
    if any(c.ndim != 1 or not len(c) for c in columns):
        raise ValueError("Expected one forecast vector per support")
    x = np.column_stack(columns)
    if not np.isfinite(x).all() or (
        kind == "classification" and ((x < 0) | (x > 1)).any()
    ):
        raise ValueError("Invalid forecast")
    return x


def _groups(x, cuts):
    # Quantiles are learned once on older forecasts, never on inference batches.
    pool = x[:, hp.SUPPORTS.index("pool")]
    recent = x[:, hp.SUPPORTS.index("recent")]
    return 2 * np.searchsorted(cuts, pool, side="right") + (recent > pool)


@dataclass(frozen=True)
class ContextMixture:
    """A small table of convex weights conditional on level and disagreement."""

    kind: str
    cuts: tuple[float, ...]
    global_weights: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        cuts = np.asarray(self.cuts)
        if cuts.ndim != 1 or not np.isfinite(cuts).all() or (np.diff(cuts) <= 0).any():
            raise ValueError("Expected ordered finite cut points")
        weights = np.array([self.global_weights, *self.weights])
        if (
            weights.shape != (1 + 2 * (len(cuts) + 1), len(hp.SUPPORTS))
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Invalid mixture weights")

    @classmethod
    def fit(cls, kind, folds, *, before):
        """Each fold is (origin, release, outcomes, historical predictions).

        Optimize a coarse simplex on Brier loss or MAE. Give dates equal mass.
        Shrink each cell toward the global risk curve with a prior mass of one
        average cell on one date. Empty cells reproduce the global optimum.
        """
        data = []
        cutoff = pd.Timestamp(before)
        last = None
        for origin, release, truth, members in folds:
            stamp, end = map(pd.Timestamp, (origin, release))
            if (
                pd.isna(cutoff)
                or pd.isna(stamp)
                or pd.isna(end)
                or not stamp < end <= cutoff
                or (last is not None and stamp <= last)
            ):
                raise ValueError(
                    "Expected distinct chronological forecasts released by the training cutoff"
                )
            x = _matrix(members, kind)
            y = np.asarray(truth, dtype=float)
            if (
                y.shape != (len(x),)
                or not np.isfinite(y).all()
                or (kind == "classification" and not np.isin(y, [0, 1]).all())
            ):
                raise ValueError("Invalid historical targets")
            data.append((x, y))
            last = stamp
        if len(data) < 2:
            raise ValueError("At least two completed forecast dates required")
        # Median of per-date quartiles gives each date an equal say in the partition.
        cuts = np.unique(
            np.median(
                [
                    np.quantile(x[:, hp.SUPPORTS.index("pool")], [0.25, 0.5, 0.75])
                    for x, _ in data
                ],
                axis=0,
            )
        )
        n = 2 * (len(cuts) + 1)
        grid = (
            np.array(
                [(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)], dtype=float
            )
            / 4
        )
        loss = np.zeros((n, len(grid)))
        for x, y in data:
            bins = _groups(x, cuts)
            for j, w in enumerate(grid):
                err = x @ w - y
                cost = err**2 if kind == "classification" else np.abs(err)
                loss[:, j] += np.bincount(bins, weights=cost, minlength=n) / len(y)
        global_risk = loss.sum(axis=0) / len(data)
        choice = np.argmin(loss + global_risk[None, :] / n, axis=1)
        return cls(
            kind,
            tuple(cuts.tolist()),
            tuple(grid[global_risk.argmin()].tolist()),
            tuple(tuple(w.tolist()) for w in grid[choice]),
        )

    def predict(self, members, *, conditional=True):
        x = _matrix(members, self.kind)
        if not conditional:
            return x @ self.global_weights
        w = np.asarray(self.weights)[_groups(x, self.cuts)]
        return np.einsum("ij,ij->i", x, w)
