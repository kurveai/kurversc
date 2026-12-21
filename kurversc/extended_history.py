"""Bound the width of a historical refit before increasing mature row coverage."""

from dataclasses import dataclass
from math import isqrt

import numpy as np
import pandas as pd

from . import fast_search, learners, recovery_context


@dataclass(frozen=True)
class HistoryPlan:
    columns: tuple[str, ...]
    rows: int
    middle: int
    regularized: bool
    seed: int = 0

    def __post_init__(self):
        if not 0 < len(self.columns) <= 128 or len(set(self.columns)) != len(
            self.columns
        ):
            raise ValueError("Expected at most 128 unique features")
        if not 2 <= self.rows <= 1_500_000 or self.middle < 1:
            raise ValueError("Invalid history budget")


def plan(task, train, columns, learner, *, seed=0, base_rows=250000):
    """Choose the row budget and widths on mature training data alone."""
    if learners.bounded(learner) or task.definition.kind != "classification":
        return None
    periods = train[task.time_col].nunique()
    if len(train) <= base_rows or periods < 5 or not len(columns):
        return None
    width = min(128, getattr(learner, "adaptive_feature_budget", None) or 128)
    complete = len(train) <= 6 * base_rows
    limit = min(1_500_000, (6 if complete else 5) * base_rows)
    return HistoryPlan(
        tuple(columns[:width]),
        limit,
        isqrt(periods - 1) + 1 if complete else 5,
        complete and callable(getattr(learner, "regularized_adapter", None)),
        seed,
    )


def history_positions(task, train, recipe):
    """Select the same supports before and after graph projection."""
    return {
        k: recovery_context.draw(
            task,
            train,
            recovery_context.window(task, train, w),
            recipe.rows,
            recipe.seed,
        )
        for k, w in [("pool", 0), ("middle", recipe.middle)]
    }


def predict(task, x, train, recipe, learner, *, threads=2, positions=None):
    """Use the same feature ordering and fixed windows across both phases."""
    values, report = predict_windows(
        task, x, train, recipe, learner, threads=threads, positions=positions
    )
    return np.mean(values, axis=0), report


def predict_windows(task, x, train, recipe, learner, *, threads=2, positions=None):
    """Keep the individual forecasts so a paired comparison can reuse them."""
    model = learners.resolve(learner, threads=threads)
    if learners.bounded(model):
        raise learners.UnsupportedObjective(
            "Extended history exceeds the learner context"
        )
    if (
        not x.index.equals(pd.RangeIndex(len(x)))
        or not train.index.equals(pd.RangeIndex(len(train)))
        or len(x) <= len(train)
    ):
        raise ValueError("Expected training rows followed by ordered queries")
    cols = list(recipe.columns)
    if set(cols) & {
        task.entity_col,
        task.target_col,
        task.time_col,
        getattr(task, "label_available_at", None),
    } or not set(cols) <= set(x):
        raise ValueError("Expected available non-structural columns")
    if positions is None:
        positions = history_positions(task, train, recipe)
    models = {"primary": model}
    if recipe.regularized:
        models["regularized"] = model.regularized_adapter()
    budget = fast_search.Budget(recipe.rows, query_batch=8192, seed=recipe.seed)
    predictions, report = [], {}
    for label, adapter in models.items():
        seen = set()
        for window in ("middle", "pool"):
            ids = np.asarray(positions[window])
            if (
                ids.ndim != 1
                or not 1 <= len(ids) <= recipe.rows
                or ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= len(train)
                or np.any(np.diff(ids.astype("int64")) <= 0)
            ):
                raise ValueError("Invalid training support")
            key = ids.tobytes()
            if key in seen:
                continue
            seen.add(key)
            p, audit = fast_search.predict(
                adapter, task, x, train, cols, (), ids, budget
            )
            report[label + "_" + window] = audit
            predictions.append(p)
    return predictions, report
