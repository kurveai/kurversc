"""Research-only cached ROC layouts for the unchanged paired confidence gate.

Scores are fixed during a bootstrap: sort them once, then recompute cumulative
class weights. RNG, entity clustering, resample counts, score direction and
policy logic are unchanged. Reject fractional weights; the current gate uses
integer resampling multiplicities. No production monkeypatch/default changes.
"""

import numpy as np

from kurversc.temporal_policy import select_temporal_policy, _temporal_gain_lower_bound


class FrozenAucLayout:
    def __init__(self, truth, prediction):
        self.truth, self.prediction = np.asarray(truth), np.asarray(prediction)
        if (
            self.truth.shape != self.prediction.shape
            or self.truth.ndim != 1
            or set(np.unique(self.truth)) != {0, 1}
            or not np.isfinite(self.prediction).all()
        ):
            raise ValueError("Aligned finite binary ROC inputs required")
        self.order = np.argsort(self.prediction, kind="mergesort")[::-1]
        self.labels = self.truth[self.order].astype("float64")
        score = self.prediction[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]

    def score(self, weights):
        weights = np.asarray(weights)
        if (
            weights.shape != self.truth.shape
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or np.any(weights != np.floor(weights))
        ):
            raise ValueError(
                "Aligned nonnegative integer bootstrap multiplicities required"
            )
        weight = weights[self.order].astype("float64")
        tp = np.cumsum(weight * self.labels, dtype="float64")[self.ends]
        fp = np.cumsum(weight, dtype="float64")[self.ends] - tp
        keep = np.diff(np.r_[0.0, tp + fp]) > 0
        tp, fp = tp[keep], fp[keep]
        if not len(tp) or min(tp[-1], fp[-1]) <= 0:
            raise ValueError("Both weighted target classes required")
        if len(fp) > 2:
            # Same redundant-point elimination as sklearn.metrics.roc_curve.
            keep = np.r_[True, np.logical_or(np.diff(fp, 2), np.diff(tp, 2)), True]
            tp, fp = tp[keep], fp[keep]
        tpr, fpr = np.r_[0.0, tp] / tp[-1], np.r_[0.0, fp] / fp[-1]
        return float(np.trapz(tpr, fpr))


def temporal_lower_bound(pairs, *, task, alpha, repeats):
    """Use the canonical entity ordering and native weighted reductions."""
    return _temporal_gain_lower_bound(pairs, task=task, alpha=alpha, repeats=repeats)


def frozen_auc_select_temporal_policy(evidence, **kwargs):
    """Use the native clustered selector, which now caches weighted metrics.

    The old AST rewrite targeted a resampling loop no longer present upstream.
    Keep the research entry point and pass every validation argument through.
    """
    return select_temporal_policy(evidence, **kwargs)
