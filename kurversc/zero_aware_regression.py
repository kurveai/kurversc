"""Optional two-stage MAE learner on an existing point-in-time feature matrix."""

import numpy as np

from . import learners
from .ordered_regression import OrderedTargetRegressor

from .quantile_regression import JointQuantileRegressor


_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


def _amount_median(p, log_quantiles, *, levels=_LEVELS):
    """Interpolate only for rows with a strictly positive mixture median."""
    q = np.asarray(log_quantiles, dtype=float)
    if q.shape != (len(p), len(levels)) or not np.isfinite(q).all():
        raise ValueError("Expected finite, row-aligned positive log quantiles")
    # P(Y <= y) = 1 - p + p * F_positive(y). At the unconditional median
    # the conditional probability is at most 0.5. The upper levels still
    # influence training because the quantiles share the same tree splits.
    target = 1.0 - 0.5 / p
    # JointQuantileRegressor validates the ordered grid and requires the median.
    grid = np.r_[0.0, levels[: np.searchsorted(levels, 0.5) + 1]]
    hi = np.searchsorted(grid, target)
    lo = hi - 1
    values = np.zeros((len(p), len(grid)))
    values[:, 1:] = q[:, : len(grid) - 1]
    np.maximum.accumulate(values, axis=1, out=values)
    rows = np.arange(len(p))
    left, right = values[rows, lo], values[rows, hi]
    slope = (right - left) / (grid[hi] - grid[lo])
    point = np.where(target == grid[hi], right, left + slope * (target - grid[lo]))
    return np.expm1(point)


def _take(x, rows):
    return x.iloc[rows] if hasattr(x, "iloc") else x[rows]


class ZeroAwareQuantileRegressor:
    """Predict the median of a point mass at zero and a positive distribution.

    Fit on mature, nonnegative training outcomes. Use validation to decide
    whether to select this model. The tree budget applies to each stage.
    The caller owns all feature selection and sampling.
    """

    def __init__(
        self,
        *,
        iterations=90,
        depth=6,
        learning_rate=0.055,
        l2_leaf_reg=6.0,
        random_state=0,
        thread_count=2,
        quantiles=_LEVELS,
        learner=learners.DEFAULT_BACKEND,
    ):
        self.learner = learner
        self._quantiles = tuple(quantiles)
        self._params = dict(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
            random_state=random_state,
            thread_count=thread_count,
        )

    def fit(self, x, y, *, cat_features=None):
        target = np.asarray(y, dtype=float)
        if (
            target.ndim != 1
            or len(target) != len(x)
            or not np.isfinite(target).all()
            or (target < 0).any()
        ):
            raise ValueError("Expected finite, nonnegative, aligned training outcomes")
        positive = target > 0
        if min(positive.sum(), (~positive).sum()) < 20:
            raise ValueError("Need at least 20 zero and 20 positive training outcomes")
        native = learners.supports(self.learner, "quantiles")
        if native:
            amount = JointQuantileRegressor(
                quantiles=self._quantiles, learner=self.learner, **self._params
            )
        else:
            # An empirical conditional distribution on the original amount scale.
            amount = OrderedTargetRegressor(
                learner=self.learner, bins=4, **self._params
            )
        occurrence = learners.fit_objective(
            self.learner,
            x,
            positive.astype(int),
            objective="classification",
            categorical=cat_features,
            seed=self._params["random_state"],
            options={k: v for k, v in self._params.items() if k != "random_state"},
        )
        amounts = target[positive]
        amount.fit(
            _take(x, positive),
            np.log1p(amounts) if native else amounts,
            cat_features=cat_features,
        )
        self.native_quantiles_ = native
        self.occurrence_ = occurrence
        self.amount_ = amount
        self.constant_positive_ = (
            float(amounts[0]) if np.all(amounts == amounts[0]) else None
        )
        self.fit_audit_ = dict(
            training_rows=len(x),
            positive_rows=int(positive.sum()),
            trees_per_stage=self._params["iterations"] if native else None,
            quantiles=list(amount.quantiles) if native else None,
            amount_method="joint quantiles" if native else "ordered positive amounts",
            point_statistic="mixture median",
            enabled_by_default=False,
        )
        return self

    def predict(self, x):
        if not hasattr(self, "occurrence_"):
            raise ValueError("Fit the model before predicting")
        result = np.zeros(len(x))
        if not len(x):
            return result
        p = self.occurrence_.predict_proba(x)[:, 1]
        if (
            p.shape != result.shape
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
        ):
            raise ValueError("Expected a valid occurrence probability for every query")
        active = np.flatnonzero(p > 0.5)
        if self.constant_positive_ is not None:
            result[active] = self.constant_positive_
            return result
        # Bound temporary frames even if most requests have a positive median.
        for start in range(0, len(active), 32768):
            rows = active[start : start + 32768]
            if not getattr(self, "native_quantiles_", True):
                masses = self.amount_.predict_distribution(_take(x, rows))
                level = 1.0 - 0.5 / p[rows]
                crossing = (masses.cumsum(axis=1) >= level[:, None]).argmax(axis=1)
                result[rows] = self.amount_.medians_[crossing]
                continue
            values = self.amount_.model_.predict(_take(x, rows))
            result[rows] = _amount_median(
                p[rows], values, levels=self.amount_.quantiles
            )
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite conditional amount prediction")
        return result
