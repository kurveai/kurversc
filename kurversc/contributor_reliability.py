"""Estimate mistakes of issued binary forecasts, independently of downstream reach."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .conditional_calibration import ConditionalOutcomeCalibrator, OutcomePeriod
from .forecast_errors import _values


def _aligned(values, index, *, truth=False):
    if isinstance(values, pd.Series) and not values.index.equals(index):
        raise ValueError("Contributor order mismatch")
    return _values(values, "classification", len(index), truth=truth)


def error_target(prediction, outcome):
    """Realized and forecast probabilities of being on the wrong side of 1/2.

    A tie is assigned to the positive class for scoring. A tied forecast
    cannot trigger a reversal of an earlier decision.
    """
    if (
        isinstance(prediction, pd.Series)
        and isinstance(outcome, pd.Series)
        and not prediction.index.equals(outcome.index)
    ):
        raise ValueError("Contributor order mismatch")
    p = _values(prediction, "classification", len(prediction))
    y = _values(outcome, "classification", len(p), truth=True)
    return ((p >= 0.5) != y).astype(float), np.minimum(p, 1 - p)


def forecast_changes(history, current: pd.Series, proposal: pd.Series, *, origin):
    """Describe changes in a contributor's earlier forecasts without any labels.

    Each historical item contains its issue time and a series indexed by
    contributor. Missing forecasts supply no directional evidence. Coverage
    distinguishes a new contributor from one whose forecasts are unchanged.
    """
    ids = current.index
    if not ids.is_unique or ids.hasnans:
        raise ValueError("Expected distinct contributor identifiers")
    p = _aligned(current, ids)
    q = _aligned(proposal, ids)
    previous = None
    count = np.zeros(len(p))
    movement = np.zeros(len(p))
    deviation = np.zeros(len(p))
    opposing = np.zeros(len(p))
    latest = np.zeros(len(p))
    side = np.where(q >= 0.5, 1.0, -1.0)
    for when, scores in history:
        stamp = pd.Timestamp(when)
        if not stamp < pd.Timestamp(origin) or (
            previous is not None and stamp <= previous
        ):
            raise ValueError(
                "Expected increasing historical issue dates before the query"
            )
        previous = stamp
        if not scores.index.is_unique or scores.index.hasnans:
            raise ValueError("Expected distinct historical contributors")
        _aligned(scores, scores.index)
        values = scores.reindex(ids).to_numpy(dtype=float, na_value=np.nan)
        seen = np.isfinite(values)
        change = np.where(seen, (p - values) * side, 0.0)
        count += seen
        movement += change
        deviation += np.abs(change)
        opposing += seen & ((values >= 0.5) != (q >= 0.5))
        latest[seen] = change[seen]
    if previous is None:
        raise ValueError("Expected historical forecasts")
    denom = np.maximum(1, count)
    return pd.DataFrame(
        dict(
            observations=count,
            last_change=latest,
            mean_change=movement / denom,
            absolute_change=deviation / denom,
            opposition=opposing / denom,
        ),
        index=ids,
    )


@dataclass(frozen=True)
class ContributorRisk:
    index: pd.Index
    prediction: np.ndarray
    error_probability: np.ndarray

    def __post_init__(self):
        if self.index.hasnans or not self.index.is_unique:
            raise ValueError("Expected distinct contributor identifiers")
        for name in ("prediction", "error_probability"):
            object.__setattr__(self, name, _aligned(getattr(self, name), self.index))

    def restore(self, previous):
        """Abstain only on an opposing revision more likely wrong than right."""
        p = _aligned(previous, self.index)
        opposed = (p - 0.5) * (self.prediction - 0.5) < 0
        return np.where(opposed & (self.error_probability > 0.5), p, self.prediction)

    def probability(self):
        """Express the predicted error in the original outcome's orientation."""
        return np.where(
            self.prediction >= 0.5, 1 - self.error_probability, self.error_probability
        )


@dataclass(frozen=True)
class ContributorReliability:
    """Estimate the probability a proposed class is wrong given as-of context.

    Supply one held-forward prediction per reporting contributor, including
    all stages of any calibration that produced it. Degree and downstream
    request counts never weight the fit. The caller supplies context that
    was available at the respective forecast origin.
    """

    mapping: ConditionalOutcomeCalibrator

    @classmethod
    def fit(cls, history, *, as_of, prior_rows=100.0):
        records = []
        for t in history:
            index = t.context.index
            p = _aligned(t.prediction, index)
            y = _aligned(t.outcome, index, truth=True)
            wrong, expected = error_target(p, y)
            records.append(
                OutcomePeriod(t.origin, t.available, expected, wrong, t.context)
            )
        return cls(
            ConditionalOutcomeCalibrator.fit(
                records, as_of=as_of, prior_rows=prior_rows
            )
        )

    def predict(self, prediction, context, *, origin):
        p = _aligned(prediction, context.index)
        risk = self.mapping.transform(np.minimum(p, 1 - p), context, origin=origin)
        return ContributorRisk(context.index, p, risk)
