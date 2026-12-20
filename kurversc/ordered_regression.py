"""Experimental conditional-CDF regression with shared ordered thresholds."""

import numpy as np

from . import learners

from .ordinal_regression import OrdinalDistributionRegressor


def _masses(cdf):
    """Project each row independently so threshold crossings cannot produce negative mass."""
    from scipy.optimize import isotonic_regression

    cdf = np.asarray(cdf, dtype=float)
    if cdf.ndim != 2 or not np.isfinite(cdf).all() or ((cdf < 0) | (cdf > 1)).any():
        raise ValueError("Expected finite threshold probabilities in [0, 1]")
    if cdf.shape[1] > 1:
        crossed = np.flatnonzero((np.diff(cdf, axis=1) < 0).any(axis=1))
        if len(crossed):
            cdf = cdf.copy()
            for i in crossed:
                cdf[i] = isotonic_regression(cdf[i], increasing=True).x
    return np.diff(cdf, axis=1, prepend=0.0, append=1.0)


class BinaryThresholds:
    """Represent ordered classes using at most three ordinary binary fits."""

    def __init__(self, learner, x, labels, *, categorical, seed):
        events = np.asarray(labels)
        if (
            events.ndim != 2
            or events.shape[0] != len(x)
            or not 1 <= events.shape[1] <= 3
        ):
            raise ValueError("Expected one to three aligned binary thresholds")
        self.classes_ = np.arange(events.shape[1] + 1)
        self.models = [
            learners.fit_objective(
                learner,
                x,
                event,
                objective="classification",
                categorical=categorical,
                seed=seed,
            )
            for event in events.T
        ]
        self.bounded = learners.bounded(learner)

    def predict_proba(self, x):
        if not len(x):
            return np.empty((0, len(self.classes_)))
        step = 128 if self.bounded else 8192
        result = np.empty((len(x), len(self.classes_)))
        for i in range(0, len(x), step):
            batch = x.iloc[i : i + step] if hasattr(x, "iloc") else x[i : i + step]
            columns = []
            for model in self.models:
                p = np.asarray(model.predict_proba(batch), float)
                if (
                    p.shape != (len(batch), 2)
                    or not np.isfinite(p).all()
                    or (p < 0).any()
                    or (p > 1).any()
                    or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
                ):
                    raise ValueError("Invalid binary probabilities")
                columns.append(p[:, 1])
            result[i : i + step] = _masses(np.column_stack(columns))
        return result


class OrderedTargetRegressor(OrdinalDistributionRegressor):
    """Estimate the event Y <= each bin with shared or separate binary heads.

    Every ordered threshold carries supervision. Isotonic projection at inference restores a valid CDF without
    query labels or query-distribution calibration. Bins/representative values
    follow the same training-only recipe as the nominal comparison model.
    """

    def fit(self, x, y, *, cat_features=None):
        target = np.asarray(y, dtype=float)
        if (
            target.ndim != 1
            or len(target) != len(x)
            or not len(target)
            or not np.isfinite(target).all()
        ):
            raise ValueError("Finite aligned one-dimensional training targets required")
        native = learners.supports(self.learner, "ordered")
        bins = self.bins if native else min(4, self.bins)
        self.cutpoints_ = np.unique(
            np.quantile(target, np.linspace(0, 1, bins + 1)[1:-1])
        )
        codes = np.searchsorted(self.cutpoints_, target, side="left")
        self.classes_ = np.unique(codes)
        self.medians_ = np.array([np.median(target[codes == c]) for c in self.classes_])
        self.means_ = np.array([np.mean(target[codes == c]) for c in self.classes_])
        self.threshold_classes_ = self.classes_[:-1]
        self.model_ = None
        if len(self.threshold_classes_):
            labels = (codes[:, None] <= self.threshold_classes_[None, :]).astype(int)
            if not native:
                self.model_ = BinaryThresholds(
                    self.learner,
                    x,
                    labels,
                    categorical=cat_features,
                    seed=self.random_state,
                )
            else:
                if len(self.threshold_classes_) == 1:
                    labels = labels[:, 0]
                self.model_ = learners.fit_objective(
                    self.learner,
                    x,
                    labels,
                    objective="ordered",
                    categorical=cat_features,
                    seed=self.random_state,
                    options=dict(
                        iterations=self.iterations,
                        depth=self.depth,
                        learning_rate=self.learning_rate,
                        l2_leaf_reg=self.l2_leaf_reg,
                        thread_count=self.thread_count,
                    ),
                )
        self.fit_audit_ = dict(
            training_rows=len(target),
            requested_bins=self.bins,
            actual_bins=len(self.classes_),
            threshold_count=len(self.threshold_classes_),
            training_cutpoints=self.cutpoints_.tolist(),
            bin_counts=[int((codes == c).sum()) for c in self.classes_],
            bin_medians=self.medians_.tolist(),
            bin_means=self.means_.tolist(),
            objective="shared-tree binary threshold logloss"
            if native
            else "binary threshold classifiers",
            projection="unweighted isotonic CDF per example",
        )
        return self

    def predict_distribution(self, x):
        if not hasattr(self, "classes_"):
            raise ValueError("Fit the target distribution before predicting")
        if self.model_ is None:
            return np.ones((len(x), 1))
        probability = self.model_.predict_proba(x)
        if isinstance(self.model_, BinaryThresholds):
            return probability
        if len(self.threshold_classes_) == 1:
            return _masses(probability[:, 1, None])
        return _masses(probability)
