"""Optional calibration for regression requests arriving as complete cohorts.

The number of requests at a given origin must be known at prediction time.
Fit on the complete, released label ledger before any row subsampling.
The caller validates the adjustment against unchanged forecasts on past dates.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CohortCalibration:
    boundary: pd.Timestamp
    average: float
    size_mean: float
    slope: float
    smallest: int
    largest: int

    @classmethod
    def fit(cls, origins, targets, *, boundary, horizon):
        """Use up to 64 mature, equally weighted cohorts at a common horizon."""
        cut, delay = pd.Timestamp(boundary), pd.Timedelta(horizon)
        clock = pd.DatetimeIndex(origins)
        y = np.asarray(targets)
        if pd.isna(cut) or pd.isna(delay) or delay <= pd.Timedelta(0):
            raise ValueError("A valid boundary and positive horizon are required")
        if clock.hasnans or y.shape != (len(clock),):
            raise ValueError("Expected aligned, dated observations")
        ready = clock + delay <= cut
        released = np.asarray(y[ready], dtype=float)
        if not np.isfinite(released).all():
            raise ValueError("Released targets must be finite")
        hist = (
            pd.Series(released, index=clock[ready])
            .groupby(level=0)
            .agg(["size", "mean"])
            .tail(64)
        )
        if len(hist) < 2:
            raise ValueError("At least two completed cohorts are required")
        size = hist["size"].to_numpy(dtype=float)
        offset = size - size.mean()
        average = hist["mean"].mean()
        # Shrink the slope toward zero by four observations at typical variance.
        slope = np.dot(offset, hist["mean"] - average) / max(
            1.0, np.dot(offset, offset) + 4 * size.var()
        )
        return cls(
            cut,
            float(average),
            float(size.mean()),
            float(slope),
            int(size.min()),
            int(size.max()),
        )

    def predict(self, origins, forecasts, *, complete, weight=0.5):
        """Shift same-origin predictions equally, preserving each within-date gap.

        With partial batches or no historical size variation, retain the original
        values. Never use requests at another time to adjust a given cohort.
        """
        clock = pd.DatetimeIndex(origins)
        p = np.asarray(forecasts, dtype=float)
        if clock.hasnans or (clock < self.boundary).any():
            raise ValueError("Query origins must be at or after the fit boundary")
        if p.shape != (len(clock),) or not np.isfinite(p).all():
            raise ValueError("Expected aligned finite regression forecasts")
        if not 0 <= weight <= 1:
            raise ValueError("Weight must lie in [0, 1]")
        if (
            complete is not True
            or self.smallest == self.largest
            or not weight
            or not len(p)
        ):
            return p.copy()
        groups, _ = pd.factorize(clock)
        size = np.bincount(groups)
        center = np.bincount(groups, weights=p) / size
        expected = self.average + self.slope * (
            np.clip(size, self.smallest, self.largest) - self.size_mean
        )
        return p + weight * (expected - center)[groups]
