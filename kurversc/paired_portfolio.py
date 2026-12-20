"""Joint context weights from calibration forecasts, with an entity-level penalty."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import fast_selection


def _loss(kind, y, p):
    if kind == "classification":
        # Brier loss is convex in probabilities, including exact zeros and ones.
        return (p - y) ** 2, 2 * (p - y)
    if kind == "regression":
        return np.abs(p - y), np.sign(p - y)
    raise ValueError("Expected a classification or regression forecast")


def optimize(kind, y, entities, reference, members):
    """Minimize total loss change plus the norm of per-entity loss changes.

    For a gain concentrated entirely in one entity the penalty equals the
    gain. More broadly shared improvements receive a smaller relative penalty.
    This is a regularizer. Statistical admission still needs separate data.
    """
    y, baseline = (np.asarray(a, dtype=float) for a in (y, reference))
    if (
        y.ndim != 1
        or not len(y)
        or baseline.shape != y.shape
        or np.shape(entities) != y.shape
        or not np.isfinite(y).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Expected aligned finite targets, entities and control")
    if kind == "classification" and (
        not np.isin(y, [0, 1]).all() or np.any((baseline < 0) | (baseline > 1))
    ):
        raise ValueError("Expected binary outcomes and probability forecasts")
    groups, unique = pd.factorize(np.asarray(entities), sort=True)
    if (groups < 0).any():
        raise ValueError("Missing calibration entities")
    predictions = {"reference": baseline}
    for label in sorted(members):
        values = np.asarray(members[label], dtype=float)
        if (
            label == "reference"
            or values.shape != y.shape
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid supplemental predictions")
        if kind == "classification" and np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid probabilities")
        if not any(np.array_equal(values, col) for col in predictions.values()):
            predictions[label] = values
    incumbent = {"reference": 1.0}
    original = _loss(kind, y, baseline)[0]
    if len(predictions) == 1 or len(unique) < 2 or not np.any(original):
        return incumbent
    deltas = np.column_stack([v - baseline for v in predictions.values()])
    scale = original.sum()

    def evaluate(weights):
        p = baseline + np.einsum("ij,j->i", deltas, weights)
        loss, gradient = _loss(kind, y, p)
        residual = np.bincount(groups, weights=loss - original, minlength=len(unique))
        penalty = np.sqrt(np.sum(residual**2))
        if penalty > 0:
            gradient *= 1 + residual[groups] / penalty
        value = (residual.sum() + penalty) / scale
        return value, np.einsum("i,ij->j", gradient, deltas) / scale

    n = len(predictions)
    result = minimize(
        evaluate,
        np.full(n, 1 / n),
        jac=True,
        bounds=[(0, 1)] * n,
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))
        ],
        method="SLSQP",
        options=dict(ftol=1e-10, maxiter=80),
    )
    if not result.success or not np.isfinite(result.fun) or result.fun >= -1e-10:
        return incumbent
    weights = np.maximum(result.x, 0.0)
    weights /= weights.sum()
    return {k: float(w) for k, w in zip(predictions, weights, strict=True) if w > 0}


def calibrate(source, ev, reference, members):
    """Fit on exactly the established calibration partition."""
    t = source.task
    ids = ev[t.entity_col].to_numpy()
    take = fast_selection.calibration_mask(ids)
    y = ev[t.target_col].to_numpy()[take]
    kind = t.definition.kind
    if not len(y) or (kind == "classification" and len(np.unique(y)) < 2):
        return {"reference": 1.0}
    return optimize(
        kind,
        y,
        ids[take],
        np.asarray(reference)[take],
        {k: np.asarray(v)[take] for k, v in members.items()},
    )
