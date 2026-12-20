"""Bound model width to make longer training histories feasible.

The selector only receives mature training data. Freeze its names and ordering
on the inner snapshot before refitting the same learner on newer observations.
"""

from math import isqrt

import numpy as np
import pandas as pd

from . import fast_search, learners, modeling as modeling, recovery_context


def select_numeric(
    task,
    features,
    train,
    *,
    width=128,
    threads=4,
    seed=0,
    learner=learners.DEFAULT_BACKEND,
):
    """Rank the numeric base view on a bounded historical sample."""
    if not 1 <= width <= 1024 or threads < 1:
        raise ValueError("Invalid feature or CPU budget")
    protected = {task.target_col, task.entity_col, task.time_col}
    if (
        not features.index.equals(train.index)
        or not features.index.is_unique
        or not features.columns.is_unique
        or protected.intersection(features.columns)
        or not all(pd.api.types.is_numeric_dtype(d) for d in features.dtypes)
        or len(features) == 0
    ):
        raise ValueError(
            "Provide aligned numeric features without key or target columns"
        )
    adapter = learners.resolve(learner, threads=threads)
    rank = getattr(adapter, "rank_features", None)
    labels = train[task.target_col].reset_index(drop=True)
    if rank is None:
        from .adaptive_search import rank_columns

        cols = [c for c in features if features[c].nunique(dropna=False) > 1]
        if not cols:
            raise ValueError("No usable feature ranking")
        return rank_columns(features, labels, np.arange(len(labels)), cols, seed)[
            :width
        ]
    scores = np.asarray(
        rank(
            features.reset_index(drop=True),
            labels,
            kind=task.definition.kind,
            seed=seed,
        )
    )
    if (
        scores.shape != (features.shape[1],)
        or not np.isfinite(scores).all()
        or not (scores > 0).any()
    ):
        raise ValueError("No usable feature ranking")
    return [
        features.columns[i]
        for i in np.argsort(-scores, kind="stable")[:width]
        if scores[i] > 0
    ]


def predict(learner, task, features, train, columns, *, budget):
    """Blend a recent window and a pooled history subject to the backend's cap.

    Features contain training rows followed by target-free queries. Pass
    a fast_search.Budget with the appropriate context_rows for this learner.
    """
    if (
        not features.index.is_unique
        or not features.columns.is_unique
        or not features.index[: len(train)].equals(train.index)
        or not train.index.equals(pd.RangeIndex(len(train)))
        or {task.entity_col, task.time_col, task.target_col}.intersection(columns)
    ):
        raise ValueError("Invalid training alignment or protected column")
    periods = train[task.time_col].nunique()
    if periods < 3:
        raise ValueError("At least three distinct mature origins are required")
    outputs, audits = [], {}
    for name, width in [("middle", isqrt(periods - 1) + 1), ("all", 0)]:
        support = recovery_context.window(task, train, width)
        ids = recovery_context.draw(
            task, train, support, budget.context_rows, budget.seed
        )
        p, audit = fast_search.predict(
            learner, task, features, train, columns, (), ids, budget
        )
        audits[name] = dict(audit, periods=width or periods)
        outputs.append(p)
    return np.mean(outputs, axis=0), audits
