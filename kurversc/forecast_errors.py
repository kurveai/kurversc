"""One-step error correction from time-ordered, out-of-fold forecasts.

A deployment needs one previously issued vector and the corresponding
released outcomes. There is no model fit on the current requests.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit


def _values(values, kind, n, *, truth=False):
    a = np.asarray(values, dtype=float)
    if (
        a.shape != (n,)
        or not n
        or not np.isfinite(a).all()
        or kind not in ("classification", "regression")
    ):
        raise ValueError("Invalid forecast or target")
    if kind == "classification" and (
        ((a < 0) | (a > 1)).any() or (truth and not np.isin(a, [0, 1]).all())
    ):
        raise ValueError("Binary targets and probabilities required")
    return a


def _stamp(t, rows):
    times = rows[t.time_col]
    entities = rows[t.entity_col]
    if (
        times.nunique(dropna=False) != 1
        or times.isna().any()
        or entities.isna().any()
        or not entities.is_unique
    ):
        raise ValueError("Expected one snapshot with one row per entity")
    return pd.Timestamp(times.iloc[0])


def released_errors(source, historical, forecasts, queries, *, boundary):
    """Align one past forecast error by key. Missing or unreleased errors are zero."""
    t = source.task
    now = pd.Timestamp(boundary)
    origin = _stamp(t, historical)
    requested = _stamp(t, queries)
    if pd.isna(now) or not origin < now <= requested:
        raise ValueError("Expected a past snapshot and a valid observation boundary")
    kind = t.definition.kind
    pred = _values(forecasts, kind, len(historical))
    released = source.mature_labels(historical.reset_index(drop=True), now)
    if not len(released):
        return np.zeros(len(queries))
    y = _values(released[t.target_col], kind, len(released), truth=True)
    errors = pd.Series(
        y - pred[released.index.to_numpy()], index=released[t.entity_col]
    )
    return errors.reindex(queries[t.entity_col], fill_value=0.0).to_numpy()


def _slope(kind, delta, y, p):
    # A single logistic score step with the current log odds as offset.
    if kind == "classification":
        information = np.sum(p * (1 - p) * delta**2)
        if not information > 0:
            return 0.0
        return float(np.clip(np.sum(delta * (y - p)) / information, -1, 1))
    # Absolute loss is minimized by the weighted median of the ratios.
    active = delta != 0
    weights = np.abs(delta[active])
    if not len(weights):
        return 0.0
    ratios = (y[active] - p[active]) / delta[active]
    order = np.argsort(ratios)
    cdf = np.cumsum(weights[order])
    mid = np.searchsorted(cdf, cdf[-1] / 2)
    return float(np.clip(ratios[order[mid]], -1, 1))


@dataclass(frozen=True)
class ErrorCorrection:
    """Require a common direction across completed historical transitions."""

    kind: str
    slopes: tuple[float, ...]

    def __post_init__(self):
        b = np.asarray(self.slopes)
        if (
            self.kind not in ("classification", "regression")
            or b.ndim != 1
            or len(b) < 2
            or not np.isfinite(b).all()
            or (np.abs(b) > 1).any()
        ):
            raise ValueError("Expected at least two bounded, finite slopes")

    @property
    def coefficient(self):
        if min(self.slopes) <= 0 <= max(self.slopes):
            return 0.0
        # Use the smallest magnitude supported by every historical transition.
        return min(self.slopes, key=abs)

    @classmethod
    def fit(cls, source, folds, *, boundary):
        """Fit only with outcomes mature by the first reserved origin."""
        t = source.task
        kind = t.definition.kind
        limit = pd.Timestamp(boundary)
        prior, slopes = None, []
        for frame, prediction in folds:
            stamp = _stamp(t, frame)
            if (
                pd.isna(limit)
                or stamp >= limit
                or len(source.mature_labels(frame, limit)) != len(frame)
            ):
                raise ValueError("Unreleased fitting outcome")
            p = _values(prediction, kind, len(frame))
            if prior is not None:
                older, old_prediction = prior
                delta = released_errors(
                    source, older, old_prediction, frame, boundary=stamp
                )
                y = _values(frame[t.target_col], kind, len(frame), truth=True)
                slopes.append(_slope(kind, delta, y, p))
            prior = frame, p
        return cls(kind, tuple(slopes))

    def adjust(self, reference, errors):
        p = _values(reference, self.kind, len(reference))
        e = _values(errors, "regression", len(p))
        change = self.coefficient * e
        if self.kind == "classification":
            if (np.abs(e) > 1).any():
                raise ValueError("Invalid probability residual")
            return np.where(change == 0, p, expit(logit(p) + change))
        return p + change
