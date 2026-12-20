"""Construct a same-size alternative training support without reusing a sampled row."""

import numpy as np
from . import recovery_context


def complementary_pool(task, train, original, *, seed):
    """Draw from the remaining released rows, retaining the standard sample design.

    The caller supplies positions from the exact mature ledger for this origin.
    Ineligible supports return None. Observations of the same entity at other
    dates may still enter the draw. This is not an entity holdout.
    """
    ids = np.asarray(original)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 2
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(train)
    ):
        raise ValueError("Expected valid distinct row positions")
    if len(train) < 2 * len(ids):
        return None
    available = np.ones(len(train), dtype=bool)
    available[ids] = False
    rest = np.flatnonzero(available)
    if (
        task.definition.kind == "classification"
        and train[task.target_col].iloc[rest].nunique() < 2
    ):
        return None
    selected = recovery_context.draw(task, train, rest, len(ids), seed)
    if (
        len(selected) != len(ids)
        or not available[selected].all()
        or len(np.unique(selected)) != len(ids)
    ):
        raise ValueError("Complementary draw changed size or reused an example")
    return selected
