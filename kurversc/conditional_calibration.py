"""Binary probability calibration from mature out-of-time contributor forecasts.

Fit once per learner on one record per contributor and origin. The caller
supplies only as-of context such as prior connectivity or a forecast of
activity. No record identifiers or query population statistics are covariates.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtri

from .forecast_errors import _values


@dataclass(frozen=True)
class OutcomePeriod:
    origin: pd.Timestamp
    available: pd.Timestamp
    prediction: np.ndarray
    outcome: np.ndarray
    context: pd.DataFrame
    support: np.ndarray | None = None


def _matrix(frame, fields):
    if not frame.columns.is_unique or tuple(frame.columns) != fields:
        raise ValueError("Changed calibration fields")
    x = frame.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite as-of context")
    return x


def _design(p, x, center, scale):
    # Fit clipping limits and scaling on the historical population only.
    return np.column_stack(
        (
            logit(np.clip(p, 1e-9, 1 - 1e-9)),
            np.ones(len(p)),
            np.clip((x - center) / scale, -3, 3),
        )
    )


@dataclass(frozen=True)
class ConditionalOutcomeCalibrator:
    """Fit a common positive logit slope and regularized context offsets.

    Normalize prior support weights within each period, then give all
    periods equal mass. The effective sample size, rather than the number
    of links, controls shrinkage back to the identity forecast.
    """

    boundary: pd.Timestamp
    fields: tuple
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    effective_rows: float
    information_factor: np.ndarray | None = None

    @classmethod
    def fit(
        cls, history, *, as_of, support_power=0.0, prior_rows=100.0, uncertainty=False
    ):
        stamp = pd.Timestamp(as_of)
        if (
            pd.isna(stamp)
            or not np.isfinite(prior_rows)
            or prior_rows <= 0
            or not 0 <= support_power <= 1
        ):
            raise ValueError("Invalid as-of date, prior or weight exponent")
        fields = previous = None
        forecasts = []
        targets = []
        inputs = []
        weights = []
        for block in history:
            t, ready = pd.Timestamp(block.origin), pd.Timestamp(block.available)
            if not t < ready <= stamp or (previous is not None and previous > t):
                raise ValueError("Expected disjoint, ordered, released outcome periods")
            previous = ready
            if fields is None:
                fields = tuple(block.context.columns)
            n = len(block.context)
            if not block.context.index.is_unique or block.context.index.hasnans:
                raise ValueError("Expected one historical row per contributor")
            for v in (block.prediction, block.outcome, block.support):
                if isinstance(v, pd.Series) and not v.index.equals(block.context.index):
                    raise ValueError("Contributor order mismatch")
            forecasts.append(_values(block.prediction, "classification", n))
            targets.append(_values(block.outcome, "classification", n, truth=True))
            inputs.append(_matrix(block.context, fields))
            if block.support is None:
                if support_power:
                    raise ValueError("Support required for weighting")
                w = np.ones(n)
            else:
                degree = _values(block.support, "regression", n)
                if (degree <= 0).any():
                    raise ValueError("Expected positive historical support")
                w = degree**support_power
            weights.append(w / w.sum())
        if len(weights) < 2:
            raise ValueError("Need at least two completed calibration periods")
        y = np.concatenate(targets)
        if min(y.sum(), len(y) - y.sum()) < 20:
            raise ValueError("Need at least twenty observations per class")
        weights = np.concatenate(weights) / len(weights)
        effective = 1 / np.dot(weights, weights)
        x = np.concatenate(inputs)
        center = weights @ x
        scale = np.sqrt(weights @ ((x - center) ** 2))
        scale[scale < 1e-9] = 1.0
        z = _design(np.concatenate(forecasts), x, center, scale)
        start = np.zeros(z.shape[1])
        start[0] = 1.0
        strength = prior_rows / effective

        def objective(beta):
            score = z @ beta
            delta = beta - start
            loss = weights @ (np.logaddexp(0, score) - y * score) + 0.5 * strength * (
                delta @ delta
            )
            grad = z.T @ (weights * (expit(score) - y)) + strength * delta
            return loss, grad

        opt = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.25, 4.0)] + [(-3.0, 3.0)] * (len(start) - 1),
            options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not opt.success or not np.isfinite(opt.x).all():
            raise ArithmeticError(f"Unresolved calibration fit: {opt.message}")
        factor = None
        if uncertainty:
            fitted = expit(z @ opt.x)
            curvature = effective * weights * fitted * (1 - fitted)
            information = (z.T * curvature) @ z + prior_rows * np.eye(len(start))
            factor = np.linalg.cholesky(information)
        return cls(stamp, fields, center, scale, opt.x, effective, factor)

    def _inputs(self, prediction, context, origin):
        if not pd.Timestamp(origin) >= self.boundary:
            raise ValueError("Prediction precedes the calibration boundary")
        if isinstance(prediction, pd.Series) and not prediction.index.equals(
            context.index
        ):
            raise ValueError("Contributor order mismatch")
        p = _values(prediction, "classification", len(context))
        x = _matrix(context, self.fields)
        return _design(p, x, self.center, self.scale)

    def transform(self, prediction, context, *, origin):
        z = self._inputs(prediction, context, origin)
        return expit(z @ self.coefficients)

    def sensitivity(self, prediction, context, *, origin, level=0.95):
        """Pointwise logit perturbations from regularized calibration curvature.

        This local Gaussian approximation holds the learner, graph and selection
        probabilities fixed. It quantifies only uncertainty in this mapping.
        """
        if self.information_factor is None or not 0 < level < 1:
            raise ValueError("Fit with uncertainty=True and use a level in (0, 1)")
        z = self._inputs(prediction, context, origin)
        scaled = solve_triangular(self.information_factor, z.T, lower=True)
        radius = -ndtri((1 - level) / 2) * np.linalg.norm(scaled, axis=0)
        score = z @ self.coefficients
        return expit(score - radius), expit(score + radius)


@dataclass(frozen=True)
class StableOutcomeCalibration:
    """Retain the correction supported after removing any one historical period.

    Anchor probabilities may come from a simpler frozen calibrator. Every
    child model is fitted before the same forecast boundary. Disagreements
    revert to the anchor on that row, including exact ties.
    """

    models: tuple[ConditionalOutcomeCalibrator, ...]

    @classmethod
    def fit(
        cls, history, *, as_of, support_power=0.0, prior_rows=100.0, uncertainty=False
    ):
        history = tuple(history)
        if len(history) < 3:
            raise ValueError("Need at least three calibration periods")

        def fit_one(blocks, estimate=False):
            return ConditionalOutcomeCalibrator.fit(
                blocks,
                as_of=as_of,
                support_power=support_power,
                prior_rows=prior_rows,
                uncertainty=estimate,
            )

        return cls(
            (
                fit_one(history, uncertainty),
                *(fit_one(history[:i] + history[i + 1 :]) for i in range(len(history))),
            )
        )

    def transform(self, prediction, context, *, origin, anchor=None):
        if isinstance(anchor, pd.Series) and not anchor.index.equals(context.index):
            raise ValueError("Anchor order mismatch")
        reference = _values(
            prediction if anchor is None else anchor, "classification", len(context)
        )
        estimates = np.stack(
            [m.transform(prediction, context, origin=origin) for m in self.models]
        )
        return np.clip(reference, estimates.min(axis=0), estimates.max(axis=0))
