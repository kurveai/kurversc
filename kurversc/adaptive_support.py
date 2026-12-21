"""Nominate one existing historical context before materializing features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Support:
    name: str
    rows: int
    entities: int
    origins: int
    balanced_rows: float
    sufficient: bool


def nominate(task, train, positions, *, cutoff, query_times, budget):
    """Choose the shortest adequate support, falling back to the capped pool.

    Use the positions from recovery_context.supports on the mature ledger or
    their remapping on the projected training frame. No query labels or fitted
    models are needed. For binary labels, 4*n*p*(1-p) discounts class imbalance.
    The screening budget is a heuristic, not a statistical confidence rule.
    """
    if task.definition.kind != "classification":
        raise ValueError("Expected a binary task")
    cutoff = pd.Timestamp(cutoff)
    times = pd.DatetimeIndex(query_times)
    if pd.isna(cutoff) or times.empty or times.hasnans or times.min() < cutoff:
        raise ValueError("Expected query origins on or after the cutoff")
    required = times.nunique()
    if "pool" not in positions:
        raise ValueError("Missing capped pool")
    threshold = min(budget.rows, budget.screen_rows)
    for name in ("recent", "two", "three", "five", "pool"):
        if name not in positions:
            continue
        rows = np.asarray(positions[name])
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not 2 <= len(rows) <= budget.rows
            or rows[0] < 0
            or rows[-1] >= len(train)
            or np.any(rows[1:] <= rows[:-1])
        ):
            raise ValueError("Invalid training support")
        sample = train.iloc[rows]
        entities = sample[task.entity_col]
        origin = sample[task.time_col]
        released = (
            sample[task.label_available_at]
            if getattr(task, "label_available_at", None)
            else origin + task.timedelta
        )
        if (
            entities.isna().any()
            or origin.isna().any()
            or released.isna().any()
            or not ((origin < released) & (released <= cutoff)).all()
        ):
            raise ValueError("Expected mature observations with complete keys")
        y = sample[task.target_col].to_numpy(dtype=float)
        if not np.isin(y, (0, 1)).all() or not y.any() or y.all():
            raise ValueError("Both binary classes required")
        n = len(y)
        positives = int(y.sum())
        balanced = 4 * positives * (n - positives) / n
        population = entities.nunique()
        origins = origin.nunique()
        sufficient = min(population, balanced) >= threshold and origins >= required
        if sufficient or name == "pool":
            return Support(name, n, population, origins, balanced, sufficient)
