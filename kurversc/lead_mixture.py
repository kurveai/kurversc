"""Estimate reliance on historical replay from already completed forecast blocks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from graphreduce.base_reliability import availability_gap
from sklearn.isotonic import IsotonicRegression


def _predictions(kind, first, second, n):
    a, b = np.asarray(first, float), np.asarray(second, float)
    if kind not in ("classification", "regression") or any(
        p.shape != (n,)
        or not np.isfinite(p).all()
        or (kind == "classification" and ((p < 0) | (p > 1)).any())
        for p in (a, b)
    ):
        raise ValueError("Invalid forecasts")
    return a, b


@dataclass(frozen=True)
class LeadMixture:
    """A nondecreasing weight on replay as the observation lag increases."""

    kind: str
    leads: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        x, w = np.asarray(self.leads), np.asarray(self.weights)
        if (
            self.kind not in ("regression", "classification")
            or x.ndim != 1
            or not len(x)
            or x.shape != w.shape
            or not np.isfinite(x).all()
            or not np.isfinite(w).all()
            or x[0] <= 0
            or (np.diff(x) <= 0).any()
            or (np.diff(w) < 0).any()
            or w[0] < 0
            or w[-1] > 1
        ):
            raise ValueError("Invalid replay weights")

    @classmethod
    def fit(cls, source, blocks, *, before):
        t = source.task
        kind = t.definition.kind
        points, targets, masses = [], [], []
        blocks = list(blocks)
        limit = pd.Timestamp(before)
        if pd.isna(limit) or len(blocks) < 2:
            raise ValueError("Supply at least two completed forecasts")
        for origin, frame, plain, replay in blocks[::-1]:
            stamp = pd.Timestamp(origin)
            dates = frame[t.time_col]
            if (
                not len(frame)
                or pd.isna(stamp)
                or stamp >= limit
                or dates.isna().any()
                or dates.min() < stamp
                or dates.max() >= limit
                or len(source.mature_labels(frame, limit)) != len(frame)
            ):
                raise ValueError(
                    "Calibration blocks must be ordered, disjoint and fully released"
                )
            limit = stamp
            a, b = _predictions(kind, plain, replay, len(frame))
            y = frame[t.target_col].to_numpy(float)
            if not np.isfinite(y).all() or (
                kind == "classification" and not np.isin(y, [0, 1]).all()
            ):
                raise ValueError("Invalid historical target")
            gap = np.asarray(
                availability_gap(dates, boundary=stamp, horizon=t.timedelta)
            )
            delta = b - a
            active = (gap > 0) & (np.abs(delta) > np.finfo(float).eps)
            if not active.any():
                continue
            # ||y-a-w*(b-a)||^2 is weighted isotonic regression on the ratio.
            # Normalize each block by its request count. No current labels enter.
            points.append(gap[active])
            targets.append((y[active] - a[active]) / delta[active])
            masses.append(delta[active] ** 2 / len(frame))
        if len(points) < 2:
            raise ValueError("Insufficient informative delayed forecasts")
        model = IsotonicRegression(y_min=0, y_max=1, increasing=True)
        model.fit(
            np.concatenate(points),
            np.concatenate(targets),
            sample_weight=np.concatenate(masses),
        )
        return cls(
            kind,
            tuple(map(float, model.X_thresholds_)),
            tuple(map(float, model.y_thresholds_)),
        )

    def predict(self, dates, plain, replay, *, boundary, horizon):
        a, b = _predictions(self.kind, plain, replay, len(dates))
        lead = availability_gap(dates, boundary=boundary, horizon=horizon)
        w = np.interp(lead, (0.0, *self.leads), (0.0, *self.weights))
        return (1 - w) * a + w * b
