"""Fixed-cost binary secondary forecast with an optional prior-activity gate.

Operates on a caller's existing feature matrix. The event statistics are outputs
of GraphReduce's residual wait calculation, in forecast horizons. The model
never needs the query outcomes, entity identifiers, or a benchmark name.
"""

import numpy as np
import pandas as pd
from kurversc import fast, learners


def encode_training(frame, categorical):
    maps = {}
    for j in categorical:
        if j < 0 or j >= len(frame.columns) or j in maps:
            raise ValueError("Invalid categorical feature index")
        maps[j] = pd.Index(frame.iloc[:, j].dropna().unique())
    return maps


def overdue(age, median_interval):
    """No visible clock abstains. A single prior clock needs a full quiet horizon."""
    age, median = np.asarray(age, float), np.asarray(median_interval, float)
    if (
        age.ndim != 1
        or median.shape != age.shape
        or np.isinf(age).any()
        or np.isinf(median).any()
        or np.any(age < 0)
        or np.any(median <= 0)
    ):
        raise ValueError("Expected aligned ages and positive completed intervals")
    return age >= np.where(np.isnan(median), 1.0, median)


def prepare(train, query, categorical):
    """Fit category vocabularies only on the supplied training positions."""
    if not train.columns.is_unique or not train.columns.equals(query.columns):
        raise ValueError("Feature names and order must agree")
    x = train.reset_index(drop=True).copy(deep=False)
    q = query.reset_index(drop=True).copy(deep=False)
    for i, idx in encode_training(x, categorical).items():
        c = x.columns[i]
        x[c] = idx.get_indexer(x[c]).astype("int32")
        q[c] = idx.get_indexer(q[c]).astype("int32")
    return x, q


def fit_secondary(
    x,
    labels,
    q,
    *,
    categorical=(),
    seed=37,
    learner=learners.DEFAULT_BACKEND,
    threads=3,
):
    """Fit one model on the whole supplied sample regardless of the gate."""
    y = np.asarray(labels)
    if (
        y.shape != (len(x),)
        or set(np.unique(y)) != {0, 1}
        or not x.columns.equals(q.columns)
    ):
        raise ValueError("Expected two binary classes and aligned features")
    adapter = learners.resolve(learner, threads=threads)
    factory = getattr(adapter, "secondary_adapter", None)
    companion = factory() if callable(factory) else adapter
    if learners.bounded(companion):
        raise learners.UnsupportedObjective(
            "Secondary fit needs a full-context adapter"
        )
    predict = companion.fit(
        x,
        pd.Series(y.astype(int)),
        kind="classification",
        categorical=list(categorical),
        seed=seed,
    )
    return predict(q)


def update(incumbent, secondary, active):
    """Retain every unsupported request exactly."""
    p, z = np.asarray(incumbent, float), np.asarray(secondary, float)
    active = np.asarray(active)
    if (
        p.ndim != 1
        or p.shape != z.shape
        or p.shape != active.shape
        or active.dtype.kind != "b"
    ):
        raise ValueError("Expected aligned vectors and a boolean mask")
    if not all(np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all() for a in (p, z)):
        raise ValueError("Expected finite probabilities")
    mixed = fast.blend(dict(main=p, secondary=z), dict(main=0.75, secondary=0.25))
    return np.where(active, mixed, p)
