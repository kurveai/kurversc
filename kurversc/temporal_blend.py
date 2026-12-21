"""Select an existing forecast adjustment from completed paired predictions.

Input scores must be oriented so larger is better. A score callback returns
the scalar metric and its per-row influence contributions for a single date.
No task metadata, new outcomes, or standalone challenger scores are needed.
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import t

from . import fast_selection


@dataclass(frozen=True)
class Comparison:
    gain: float
    influence: np.ndarray
    seed_gains: tuple[float, ...] = ()


@dataclass(frozen=True)
class Period:
    origin: object
    available: object
    entities: np.ndarray
    effects: Mapping[str, Comparison]


@dataclass(frozen=True)
class Estimate:
    gains: tuple[float, ...]
    mean: float
    se: float
    lower: float
    upper: float
    status: str
    seed_gains: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class Decision:
    selected: str | None
    status: str
    estimates: Mapping[str, Estimate]
    entities: int


def paired_period(origin, available, entities, y, baseline, alternatives, score):
    """Average seed effects within the period. Never count seeds as more rows.

    Predictions are aligned vectors, or arrays with one row per seed.
    A common baseline or one baseline for each challenger seed is supported.
    """
    ids = np.asarray(entities)
    truth = np.asarray(y, dtype=float)
    if (
        not origin < available
        or ids.ndim != 1
        or truth.shape != ids.shape
        or len(ids) < 2
        or pd.isna(ids).any()
        or not np.isfinite(truth).all()
        or not alternatives
    ):
        raise ValueError("Need a valid period, entity IDs, outcomes and alternatives")

    def evaluate(predictions):
        a = np.atleast_2d(np.asarray(predictions, dtype=float))
        if (
            a.ndim != 2
            or a.shape[1] != len(ids)
            or not len(a)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Predictions must be finite and aligned by entity")
        points, terms = zip(*(score(truth, row) for row in a))
        u = np.asarray(terms, dtype=float)
        v = np.asarray(points, dtype=float)
        if (
            v.shape != (len(a),)
            or u.shape != a.shape
            or not np.isfinite(v).all()
            or not np.isfinite(u).all()
        ):
            raise ValueError("Invalid score or influence contributions")
        return v, u.mean(axis=0)

    ref, influence = evaluate(baseline)
    out = {}
    for name, predictions in alternatives.items():
        values, terms = evaluate(predictions)
        if len(ref) not in (1, len(values)):
            raise ValueError("Expected a common baseline or a matched seed grid")
        delta = values - ref
        out[name] = Comparison(
            float(delta.mean()), terms - influence, tuple(map(float, delta))
        )
    return Period(origin, available, ids.copy(), out)


def select(history, as_of, *, alpha=0.05):
    """Require positive gains each date and a simultaneous lower bound above zero.

    The confidence intervals are conditional on observed dates. Entity clusters
    span all dates. Dates have equal weight regardless of population size.
    """
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    periods = tuple(history)
    if not periods:
        return Decision(None, "insufficient_history", {}, 0)
    names = tuple(periods[0].effects)
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Expected named candidates")
    for i, block in enumerate(periods):
        end = periods[i + 1].origin if i + 1 < len(periods) else as_of
        if not block.origin < block.available <= end:
            raise ValueError("Use ordered nonoverlapping periods with mature labels")
        if (
            set(block.effects) != set(names)
            or np.ndim(block.entities) != 1
            or not len(block.entities)
            or pd.isna(block.entities).any()
        ):
            raise ValueError("Incomplete comparison grid")
        for estimate in block.effects.values():
            if (
                not np.isfinite(estimate.gain)
                or np.shape(estimate.influence) != np.shape(block.entities)
                or not np.isfinite(estimate.influence).all()
            ):
                raise ValueError("Expected finite aligned paired effects")
    ids = pd.concat([pd.Series(b.entities) for b in periods], ignore_index=True)
    codes, unique = pd.factorize(ids)
    n = len(unique)
    if len(periods) < 2 or n < 2:
        return Decision(None, "insufficient_history", {}, n)
    quantile = t.ppf(1 - alpha / (2 * len(names)), n - 1)
    results = {}
    for name in names:
        effects = [block.effects[name] for block in periods]
        gains = tuple(e.gain for e in effects)
        mean = float(np.mean(gains))
        contributions = np.concatenate([e.influence for e in effects])
        clustered = np.bincount(codes, weights=contributions) / len(effects)
        se = float(np.linalg.norm(clustered) * np.sqrt(n / (n - 1)))
        lower, upper = float(mean - quantile * se), float(mean + quantile * se)
        if min(gains) <= 0 or any(
            effect.seed_gains and min(effect.seed_gains) <= 0 for effect in effects
        ):
            status = "inconsistent"
        elif not (lower > 0 and se > 0):
            status = "uncertain"
        else:
            status = "eligible"
        results[name] = Estimate(
            gains, mean, se, lower, upper, status, tuple(e.seed_gains for e in effects)
        )
    passing = {name: r.lower for name, r in results.items() if r.status == "eligible"}
    if not passing:
        return Decision(None, "no_supported_gain", results, n)
    best = max(passing.values())
    winners = [
        k for k, v in passing.items() if np.isclose(v, best, atol=1e-14, rtol=1e-12)
    ]
    if len(winners) != 1:
        return Decision(None, "tied", results, n)
    return Decision(winners[0], "supported", results, n)


def weighted_auc(y, scores, *, weight):
    """ROC AUC and observation-level influence for fixed positive importance weights.

    Each row is compared with the opposite class, counting ties at half weight.
    Derivatives are with respect to row multiplicity, so they can be summed
    within the same entity across dates by temporal_blend.select.
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weight, dtype=float)
    if (
        y.ndim != 1
        or y.shape != s.shape
        or w.shape != y.shape
        or not np.isfinite(s).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or not np.isin(y, [0, 1]).all()
        or not y.any()
        or y.all()
    ):
        raise ValueError("Aligned binary labels, scores and positive weights required")
    _, order = np.unique(s, return_inverse=True)
    pos = w * y
    neg = w - pos
    total_p, total_n = pos.sum(), neg.sum()
    auc = fast_selection._weighted_auc(order, pos, neg, total_p * total_n)

    def below(v):
        groups = np.bincount(order, weights=v)
        return (np.cumsum(groups) - 0.5 * groups)[order]

    terms = (
        pos * (below(neg) / total_n - auc) / total_p
        + neg * (1 - below(pos) / total_p - auc) / total_n
    )
    return float(auc), terms


def auc(y, p):
    return weighted_auc(y, p, weight=np.ones(len(y)))
