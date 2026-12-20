"""Bind edge-level forecasts to numeric endpoint representations."""

import numpy as np
import pandas as pd

from .contributor_selection import ChoiceSet
from .recovery_payloads import pool


def contributor_payload(choices: ChoiceSet, payload: pd.DataFrame, probabilities):
    """Pool signed vectors with the probability supplied for each choice.

    Endpoint rows use the positional keys from ChoiceSet. Probabilities follow
    its link order, allowing a shared endpoint to have different weights for
    different requests. All-zero groups fall back to the arithmetic mean.
    Requests without a link stay missing. The caller is responsible for
    issuing forecasts and encoding payloads before the request cutoff.
    """
    links = choices.links
    if (
        not payload.columns.is_unique
        or not len(payload.columns)
        or not payload.index.equals(pd.RangeIndex(len(choices.activity)))
    ):
        raise ValueError("Expected one aligned payload row per contributor")
    values = payload.to_numpy(dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if (
        p.shape != (len(links),)
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite payloads and aligned link probabilities")
    rid = links.rid.to_numpy(dtype=np.intp)
    key = links.key.to_numpy(dtype=np.intp)
    # Normalize inside the request. Use GraphReduce's bounded indexed routing
    # for the reduction, just as for scalar contributor responses.
    mass = np.bincount(rid, weights=p, minlength=choices.n)
    count = np.bincount(rid, minlength=choices.n)
    normalized = np.divide(p, mass[rid], out=1.0 / count[rid], where=mass[rid] > 0)
    columns = [f"v{i}" for i in range(values.shape[1])]
    messages = pd.DataFrame(values[key] * normalized[:, None], columns=columns)
    route = links.assign(key=np.arange(len(links)))
    out = pool(route, messages, choices.n)
    result = out[[f"{name}__sum" for name in columns]].copy()
    result.columns = payload.columns
    return result
