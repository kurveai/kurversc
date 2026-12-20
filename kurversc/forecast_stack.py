"""Second-level learning from completed temporal forecasts only."""

from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd

from .context_mixture import ContextMixture, _matrix
from .history_portfolio import SUPPORTS


def _inputs(members, kind):
    matrix = _matrix(members, kind)
    x = pd.DataFrame(matrix, columns=SUPPORTS)
    for i, a in enumerate(SUPPORTS):
        for b in SUPPORTS[:i]:
            x[a + "_minus_" + b] = x[a] - x[b]
    return x


@dataclass(frozen=True)
class ForecastStack:
    """Train a shared readout on dated forecasts, giving each date a bounded sample."""

    comparison: ContextMixture
    predictor: Callable
    counts: tuple[int, ...]

    @classmethod
    def fit(cls, kind, folds, *, before, learner, rows=60000, seed=0):
        folds = tuple(folds)
        # Reuse the existing clock, target and forecast checks and the global comparator.
        baseline = ContextMixture.fit(kind, folds, before=before)
        if not isinstance(rows, int) or rows < 2 * len(folds):
            raise ValueError("Not enough training rows for all completed origins")
        budget = rows // len(folds)
        rng = np.random.default_rng(seed)
        features, targets = [], []
        for _, _, truth, members in folds:
            n = len(truth)
            ids = (
                np.sort(rng.choice(n, budget, replace=False))
                if n > budget
                else np.arange(n)
            )
            part = {key: np.asarray(v)[ids] for key, v in members.items()}
            features.append(_inputs(part, kind))
            targets.append(np.asarray(truth)[ids])
        y = pd.Series(np.concatenate(targets))
        if y.nunique() < 2:
            raise ValueError("No target variation in the bounded training sample")
        predictor = learner.fit(
            pd.concat(features, ignore_index=True),
            y,
            kind=kind,
            categorical=[],
            seed=seed,
        )
        return cls(baseline, predictor, tuple(map(len, targets)))

    def predict(self, members, *, conditional=True):
        if not conditional:
            return self.comparison.predict(members, conditional=False)
        kind = self.comparison.kind
        x = _inputs(members, kind)
        p = np.asarray(self.predictor(x), dtype=float)
        if (
            p.shape != (len(x),)
            or not np.isfinite(p).all()
            or (kind == "classification" and ((p < 0) | (p > 1)).any())
        ):
            raise ValueError("Invalid stacked predictions")
        return p
