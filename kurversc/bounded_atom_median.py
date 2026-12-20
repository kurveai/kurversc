"""Boundary masses plus a pooled interior target distribution.

For fractional labels, generic quantile bins can merge a large mass at 0 or 1
with interior observations. Learn probabilities of the two atoms and interior
explicitly, then return the exact median of that three-component mixture.
The interior empirical CDF uses mature TRAINING labels only. A multiclass
head or two binary thresholds estimate masses from the same features.
"""

import numpy as np

from . import learners
from .ordered_regression import BinaryThresholds


def bounded_mixture_median(probability, support, cumulative):
    p, values, cdf = [np.asarray(a, float) for a in (probability, support, cumulative)]
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-7)
        or values.ndim != 1
        or not len(values)
        or cdf.shape != values.shape
        or not np.isfinite(values).all()
        or not np.isfinite(cdf).all()
        or (values <= 0).any()
        or (values >= 1).any()
        or (np.diff(values) <= 0).any()
        or (cdf <= 0).any()
        or (cdf > 1).any()
        or (np.diff(cdf) <= 0).any()
        or not np.isclose(cdf[-1], 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "Valid boundary/interior probabilities and a finite ordered TRAINING CDF required"
        )
    result = np.zeros(len(p), dtype=float)
    lower = p[:, 0] >= 0.5
    upper = ~lower & (p[:, 2] >= 0.5)
    result[upper] = 1.0
    middle = ~(lower | upper)
    if middle.any():
        if (p[middle, 1] <= 0).any():
            raise ValueError("An interior median requires positive interior mass")
        level = np.clip((0.5 - p[middle, 0]) / p[middle, 1], 0.0, 1.0)
        indices = np.minimum(np.searchsorted(cdf, level, side="left"), len(values) - 1)
        result[middle] = values[indices]
    return result


class BoundedAtomMedian:
    def __init__(self, *, seed=0, model_params=None, learner=learners.DEFAULT_BACKEND):
        self.learner = learner
        self.seed, self.params = seed, dict(model_params or {})

    def fit(self, features, labels, *, categorical):

        y = np.asarray(labels, float)
        if (
            y.shape != (len(features),)
            or not np.isfinite(y).all()
            or (y < 0).any()
            or (y > 1).any()
        ):
            raise ValueError(
                "Aligned finite mature unit-interval TRAINING labels required"
            )
        codes = np.where(y == 0, 0, np.where(y == 1, 2, 1))
        counts = np.bincount(codes, minlength=3)
        if (counts < 20).any():
            raise ValueError(
                "At least twenty observed labels in each boundary/interior component required"
            )
        self.support, repetitions = np.unique(y[codes == 1], return_counts=True)
        self.cumulative = np.cumsum(repetitions) / repetitions.sum()
        if set(self.params) - {
            "iterations",
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "thread_count",
        }:
            raise ValueError("Unsupported research learner parameters")
        adapter = learners.resolve(self.learner)
        native = getattr(adapter, "accepts_tree_options", False)
        if self.params and not native:
            raise ValueError("This adapter does not accept tree options")
        options = dict(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=10.0)
        options.update(self.params)
        multiclass = learners.supports(adapter, "multiclass_classification")
        if not multiclass:
            self.model = BinaryThresholds(
                adapter,
                features,
                (codes[:, None] <= np.arange(2)).astype(int),
                categorical=categorical,
                seed=self.seed,
            )
        else:
            self.model = learners.fit_objective(
                adapter,
                features,
                codes,
                objective="multiclass_classification",
                seed=self.seed,
                categorical=categorical,
                options=options if native else None,
            )
        np.testing.assert_array_equal(self.model.classes_, [0, 1, 2])
        self.audit = dict(
            strategy="two boundary atoms plus pooled interior empirical CDF",
            rows=len(y),
            columns=len(features.columns),
            models=1 if multiclass else 2,
            classes=[0, 1, 2],
            component_counts=counts.tolist(),
            interior_support=len(self.support),
            learner=adapter.name,
            trees=options["iterations"] if native else None,
            reference_population="Only labels provided to this mature TRAINING fit",
            interior_distribution_conditional_on_predictors=False,
            fitted_statistic="Median of estimated three-component mixture",
            additional_predictors=0,
            graph_changed=False,
            schema_names_used=False,
            unit_interval_inferred_from_training_not_proven_for_future=True,
            compute_note="One three-class head"
            if multiclass
            else "Two binary threshold heads",
        )
        return self

    def predict(self, features):
        if not len(features):
            return np.empty(0, dtype=float)
        return bounded_mixture_median(
            self.model.predict_proba(features), self.support, self.cumulative
        )
