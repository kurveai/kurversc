"""Paired validation evidence for the two fixed fast graph candidates."""

import numpy as np
import pandas as pd


REPEATS = 1000
CONFIDENCE = 0.95
SPLIT_SEED = 42
BOOTSTRAP_SEED = 0


def _weighted_auc(order, positive, negative, denominator):
    """Count correctly ranked pairs, awarding half credit for ties."""
    pos = np.bincount(order, weights=positive)
    neg = np.bincount(order, weights=negative)
    return np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / denominator


def _resample_gains(kind, y, baseline, propagation, groups, n):
    # Factorize ranks once. No draw needs to sort rows or materialize a
    # resampled table. The two graphs always see identical multiplicities.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if kind == "classification":
        a, b = (np.unique(p, return_inverse=True)[1] for p in (baseline, propagation))
    else:
        changes = np.abs(y - baseline) - np.abs(y - propagation)
        sums = np.bincount(groups, weights=changes)
        counts = np.bincount(groups)
    for _ in range(REPEATS):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        if kind == "regression":
            yield np.sum(sums * weights) / np.sum(counts * weights)
        else:
            rows = weights[groups]
            pos = rows * y
            neg = rows - pos
            pairs = pos.sum() * neg.sum()
            if pairs:
                yield _weighted_auc(b, pos, neg, pairs) - _weighted_auc(
                    a, pos, neg, pairs
                )


def paired_evidence(kind, y, baseline, propagation, entities):
    """Bootstrap the paired AUC increase or MAE reduction by whole entity."""
    if kind not in {"classification", "regression"}:
        raise ValueError("Unsupported validation metric")
    y, baseline, propagation = (
        np.asarray(a, dtype=float) for a in (y, baseline, propagation)
    )
    if y.ndim != 1 or any(
        np.shape(a) != y.shape for a in (baseline, propagation, entities)
    ):
        raise ValueError(
            "Paired validation arrays must have the same one-dimensional shape"
        )
    if not all(np.isfinite(a).all() for a in (y, baseline, propagation)):
        raise ValueError("Validation targets and predictions must be finite")
    groups, unique = pd.factorize(entities, sort=True)
    if (groups < 0).any():
        raise ValueError("Missing validation entity")
    n = len(unique)
    result = dict(
        rows=len(y), entities=n, gain=None, interval=None, valid_draws=0, passed=False
    )
    if kind == "classification":
        if not np.isin(y, [0, 1]).all():
            raise ValueError("AUC requires binary validation labels")
        support = [len(np.unique(groups[y == label])) for label in (0, 1)]
        result["class_entities"] = support
        if min(support) < 5:
            return dict(result, reason="insufficient_class_support")
    if n < 10:
        return dict(result, reason="insufficient_entities")
    if kind == "classification":
        from sklearn.metrics import roc_auc_score

        gain = roc_auc_score(y, propagation) - roc_auc_score(y, baseline)
    else:
        gain = np.mean(np.abs(y - baseline) - np.abs(y - propagation))
    result["gain"] = float(gain)
    if gain <= 0:
        return dict(result, reason="no_gain")
    draws = np.fromiter(
        _resample_gains(kind, y, baseline, propagation, groups, n), dtype=float
    )
    result["valid_draws"] = len(draws)
    if len(draws) < 0.99 * REPEATS:
        return dict(result, reason="insufficient_valid_draws")
    tail = (1 - CONFIDENCE) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail]).tolist()
    result.update(interval=[lower, upper], passed=lower > 0)
    return dict(result, reason="positive_lower_bound" if lower > 0 else "inconclusive")


def calibration_mask(entities):
    """Reserve two thirds of entities for an independent check of blend weights."""
    groups, unique = pd.factorize(entities, sort=True)
    if (groups < 0).any():
        raise ValueError("Missing validation entity")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(unique))
    return order[groups] < len(unique) // 3
