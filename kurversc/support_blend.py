"""Shrink reliability-dependent combinations toward a frozen global forecast.

The training inputs are out-of-time predictions and released outcomes. The
support frame must contain only as-of measurements. No labels, IDs, role names
or ranks are inferred from a schema.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lead_mixture import _predictions


def replay_support(frame):
    """Select the existing GraphReduce reliability measurements from ReplayGraph."""
    cols = [
        c
        for c in frame
        if c.startswith("support_")
        and c.endswith(("_fresh_support", "_available"))
        or c in ("oes_support", "oes_retention", "oes_team_available")
    ]
    if not cols:
        raise ValueError("No historical support block")
    return frame[cols].fillna(0)


def _check(kind, support, first, second, baseline, columns):
    if (
        not isinstance(support, pd.DataFrame)
        or tuple(support) != columns
        or not columns
        or not support.columns.is_unique
    ):
        raise ValueError("Changed support schema")
    x = support.to_numpy(float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid support")
    a, b = _predictions(kind, first, second, len(x))
    prior = np.asarray(baseline, float)
    if (
        prior.shape != a.shape
        or not np.isfinite(prior).all()
        or np.any((prior < np.minimum(a, b) - 1e-8) | (prior > np.maximum(a, b) + 1e-8))
    ):
        raise ValueError("Baseline must be a convex combination")
    return x, a, b, prior


@dataclass(frozen=True)
class SupportBlend:
    """Bounded correction, trained on residuals of an existing combination."""

    kind: str
    columns: tuple
    center: tuple
    spread: tuple
    coefficients: tuple

    @classmethod
    def fit(cls, kind, folds, *, before):
        # Each fold contains origin, latest release, y, support, first, second, baseline.
        folds = list(folds)
        limit = pd.Timestamp(before)
        if len(folds) < 2 or pd.isna(limit):
            raise ValueError("Two or more released blocks required")
        columns = tuple(folds[0][3])
        xs = []
        deltas = []
        errors = []
        mass = []
        for start, release, target, support, first, second, prior in reversed(folds):
            start, release = pd.Timestamp(start), pd.Timestamp(release)
            if not start < release <= limit:
                raise ValueError("Overlapping or immature calibration data")
            limit = start
            x, a, b, p = _check(kind, support, first, second, prior, columns)
            y = np.asarray(target, float)
            if (
                y.shape != p.shape
                or not np.isfinite(y).all()
                or (kind == "classification" and not np.isin(y, [0, 1]).all())
            ):
                raise ValueError("Invalid outcomes")
            xs.append(x)
            deltas.append(b - a)
            errors.append(y - p)
            mass.append(np.full(len(x), 1 / (len(x) * len(folds))))
        x = np.vstack(xs)
        delta = np.concatenate(deltas)
        error = np.concatenate(errors)
        w = np.concatenate(mass)
        center = w @ x
        spread = np.sqrt(w @ ((x - center) ** 2))
        spread[spread < 1e-8] = 1
        z = np.clip((x - center) / spread, -3, 3)
        # No intercept. Estimate only the extra value of reliability. Give the
        # global rule as much prior mass as a typical direction in the design.
        design = z * delta[:, None]
        if kind == "regression":
            # One weighted absolute-loss update. Limit the effect of large misses.
            w = w / np.maximum(np.abs(error), max(np.median(np.abs(error)), 1e-8))
        gram = design.T @ (w[:, None] * design)
        penalty = max(np.trace(gram) / len(columns), 1e-12)
        coef = np.linalg.solve(
            gram + penalty * np.eye(len(columns)), design.T @ (w * error)
        )
        return cls(
            kind,
            columns,
            tuple(center.tolist()),
            tuple(spread.tolist()),
            tuple(coef.tolist()),
        )

    def predict(self, support, first, second, baseline):
        x, a, b, p = _check(self.kind, support, first, second, baseline, self.columns)
        adjustment = np.clip((x - self.center) / self.spread, -3, 3) @ self.coefficients
        return np.clip(p + (b - a) * adjustment, np.minimum(a, b), np.maximum(a, b))
