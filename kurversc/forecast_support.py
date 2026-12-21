"""Optional support checks for a blend of direct and exposure-relative estimates."""

import numpy as np

from .exposure_regression import supported_prediction
from .fast import blend


def supported_blend(predictions, weights, *, training_exposures, query_exposure):
    """Reuse direct members when a relative member lacks exposure support.

    Supply every relative member's exact training exposures, indexed by the
    same keys as predictions. All other members must be direct amount forecasts.
    The caller should validate the rule on historical folds before enabling it.
    """
    if not predictions or predictions.keys() != weights.keys():
        raise ValueError("Expected matching predictions and weights")
    if not training_exposures.keys() <= predictions.keys():
        raise ValueError("Missing relative prediction")
    w = np.asarray(list(weights.values()), dtype=float)
    if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("Expected a convex blend")
    query = np.asarray(query_exposure, dtype=float)
    members = {k: np.asarray(p, dtype=float) for k, p in predictions.items()}
    if query.ndim != 1 or any(
        p.shape != query.shape or not np.isfinite(p).all() for p in members.values()
    ):
        raise ValueError("Expected aligned finite forecasts")
    direct = {
        key: p
        for key, p in members.items()
        if key not in training_exposures and weights[key] > 0
    }
    audit = {}
    if direct and training_exposures:
        fallback = blend(direct, weights) / sum(weights[k] for k in direct)
        for key, train in training_exposures.items():
            if weights[key] > 0:
                members[key], audit[key] = supported_prediction(
                    train, query, members[key], fallback
                )
    return blend(members, weights), audit
