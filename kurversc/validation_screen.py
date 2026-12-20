"""Cheap necessary conditions for KurveRSC's matched multi-control decision."""

from dataclasses import dataclass
from collections.abc import Callable, Mapping
import numpy as np
import pandas as pd

from . import fast_selection


@dataclass(frozen=True)
class MatchedForecast:
    target: np.ndarray
    entities: np.ndarray
    candidate: np.ndarray
    controls: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class FailedGain:
    origin: int
    seed: int
    subset: str
    control: str
    gain: float


def first_failed_gain(
    kind: str, load: Callable[[int, int], MatchedForecast]
) -> FailedGain | None:
    """Return one disqualifying comparison, or None to run the original gate.

    Only for decisions requiring positive gains versus *every* listed control.
    Check earlier dates before requesting additional current seeds. An absent
    failure never admits a model. Full paired evidence is still mandatory.
    """
    if kind not in ("classification", "regression"):
        raise ValueError("Expected binary classification or MAE regression")
    names = None
    for origin, seed in ((1, 0), (2, 0), (0, 0), (0, 1), (0, 2)):
        f = load(origin, seed)
        target = np.asarray(f.target, dtype=float)
        ids = np.asarray(f.entities)
        candidate = np.asarray(f.candidate, dtype=float)
        controls = {k: np.asarray(v, dtype=float) for k, v in f.controls.items()}
        if names is None:
            names = set(controls)
        if not names or names != set(controls):
            raise ValueError("The same nonempty control set is required at each origin")
        if (
            target.ndim != 1
            or not target.size
            or ids.shape != target.shape
            or pd.isna(ids).any()
            or any(
                v.shape != target.shape or not np.isfinite(v).all()
                for v in (target, candidate, *controls.values())
            )
        ):
            raise ValueError("Finite row-aligned forecasts and outcomes required")
        if kind == "classification" and not np.isin(target, [0.0, 1.0]).all():
            raise ValueError("AUROC requires binary outcomes")
        subsets = {"all": slice(None)}
        if not origin:
            subsets["confirmation"] = ~fast_selection.calibration_mask(ids)
        for subset, mask in subsets.items():
            y = target[mask]
            pred = candidate[mask]
            if not len(y):
                return None
            if kind == "classification":
                from sklearn.metrics import roc_auc_score

                if y.min() == y.max():
                    return None
                score = roc_auc_score(y, pred)
            else:
                errors = np.abs(y - pred)
            for name, control in controls.items():
                if kind == "classification":
                    gain = score - roc_auc_score(y, control[mask])
                else:
                    # Preserve the original order of operations at tiny margins.
                    gain = np.mean(np.abs(y - control[mask]) - errors)
                if np.isfinite(gain) and gain <= 0:
                    return FailedGain(origin, seed, subset, name, float(gain))
    return None
