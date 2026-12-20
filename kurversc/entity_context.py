"""Same-size training samples with wider entity coverage across snapshots."""

import numpy as np
import pandas as pd


def coverage_rows(entities, *, seed=0):
    """Randomize within each round, drawing every actor once before second copies.

    Reuse the ordinary permutation order for ties. No timestamp, target,
    partner information, or evaluation entity membership is used.
    """
    values = np.asarray(entities)
    if values.ndim != 1 or len(values) < 4 or pd.isna(values).any():
        raise ValueError("Expected at least four complete entity identifiers")
    order = np.random.default_rng(seed).permutation(len(values))
    groups = pd.Series(values[order], copy=False)
    rounds = groups.groupby(groups, sort=False).cumcount().to_numpy()
    positions = np.argsort(rounds, kind="stable")[: len(order) // 2]
    return order[positions]


def support(source, train, features, pool, cutoff, *, seed=0):
    """Select from the supplied mature pool using IDs solely for sampling."""
    t = source.task
    indices = np.asarray(pool)
    if (
        not train.index.equals(features.index)
        or indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or len(indices) < 4
        or indices.min() < 0
        or indices.max() >= len(train)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Invalid training positions")
    df = train.iloc[indices]
    if (df[t.time_col] >= pd.Timestamp(cutoff)).any() or len(
        source.mature_labels(df, cutoff)
    ) != len(df):
        raise ValueError("Unreleased training examples")
    pos = coverage_rows(df[t.entity_col], seed=seed)
    subset = df.iloc[pos]
    if t.definition.kind == "classification" and subset[t.target_col].nunique() != 2:
        return None
    return np.sort(indices[pos]), dict(
        available_entities=int(df[t.entity_col].nunique()),
        selected_entities=int(subset[t.entity_col].nunique()),
        rows=len(pos),
    )
