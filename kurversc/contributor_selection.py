"""Fit within-request contributor weights from past out-of-time predictions.

The conditional likelihood uses only reporter membership, never the reported
value. The output retains the marginal probability of at least one report
under the original independence approximation. A candidate may receive a
different share in different neighborhoods, without retraining the learner.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .opportunity import (
    BoundaryDecision,
    _vector,
    contributor_decision,
    pool_contributors,
)
from .recovery_payloads import pool


@dataclass(frozen=True)
class ChoiceSet:
    origin: pd.Timestamp
    links: pd.DataFrame
    n: int
    activity: np.ndarray
    response: np.ndarray
    degree: np.ndarray
    design: np.ndarray
    intensity: np.ndarray
    eligible: np.ndarray
    fields: tuple

    @classmethod
    def build(cls, origin, links, n, activity, response, *, degree, attributes):
        """Attributes are nonnegative as-of descriptors, indexed by endpoint.

        Degree must refer to the historical graph, not query batch frequency.
        The integer rid and key columns are routing offsets only.
        """
        origin = pd.Timestamp(origin)
        if pd.isna(origin) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(
                "A valid origin and nonempty request population are required"
            )
        edges = links[["rid", "key"]].reset_index(drop=True)
        if edges.duplicated().any():
            raise ValueError("Duplicate choice")
        for col, limit in (("rid", n), ("key", len(activity))):
            v = edges[col]
            if (
                not pd.api.types.is_integer_dtype(v.dtype)
                or v.isna().any()
                or ((v < 0) | (v >= limit)).any()
            ):
                raise ValueError("Unknown routing offset")
        a = _vector(activity, len(activity))
        r = _vector(response, len(a))
        d = _vector(degree, len(a))
        if np.any((a < 0) | (a > 1) | (r < 0) | (r > 1) | (d < 1)):
            raise ValueError("Expected probabilities and positive historical degree")
        if len(attributes) != len(a) or not attributes.columns.is_unique:
            raise ValueError("Expected one aligned descriptor row per endpoint")
        traits = np.asarray(attributes, dtype=float)
        if not np.isfinite(traits).all() or (traits < 0).any():
            raise ValueError("Expected finite nonnegative descriptors")
        rid = edges.rid.to_numpy(dtype=np.intp)
        key = edges.key.to_numpy(dtype=np.intp)
        # Activate only genuine choices. A structural zero or certainty is left alone.
        h = -np.log1p(-np.minimum(a, np.nextafter(1.0, 0.0)))
        log_h = np.log(np.maximum(h, 1e-15))
        messages = pd.DataFrame(
            dict(
                intensity=h,
                positive=(a > 0).astype(float),
                certain=(a == 1).astype(float),
            )
        )
        stats = pool(edges, messages, n)
        valid = (stats.positive__sum >= 2) & (stats.certain__sum == 0)
        eligible = valid.to_numpy()[rid] & (a[key] > 0)
        # Compare against the strongest competitor and the overall support.
        total = stats.intensity__sum.to_numpy(float)[rid]
        largest = stats.intensity__max.to_numpy(float)[rid]
        relative = log_h[key] - np.log(np.maximum(largest, 1e-15))
        size = np.log1p(stats.neighbor_count.to_numpy(float)[rid])
        dominance = largest / np.maximum(total, 1e-15)
        descriptors = np.column_stack((np.log1p(d), np.log1p(traits)))
        # Conditional logit is invariant to offsets shared by a request.
        # Interactions allow the slope to vary with the field of candidates.
        design = np.column_stack(
            [
                relative,
                relative * (size - 2),
                relative * dominance,
                descriptors[key],
                descriptors[key] * dominance[:, None],
            ]
        )
        return cls(
            origin,
            edges,
            n,
            a,
            r,
            d,
            design,
            h[key],
            eligible,
            tuple(attributes.columns),
        )


@dataclass(frozen=True)
class CompletedChoices:
    choices: ChoiceSet
    available: pd.Timestamp
    active: np.ndarray


def _partition(rid):
    """Sort once for grouped log-sum-exp in the conditional likelihood."""
    order = np.argsort(rid, kind="stable")
    sorted_ids = rid[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    group = np.cumsum(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]) - 1
    return order, starts, group


def _log_prob(score, starts, group):
    shifted = score - np.maximum.reduceat(score, starts)[group]
    return shifted - np.log(np.add.reduceat(np.exp(shifted), starts))[group]


@dataclass(frozen=True)
class ContributorSelector:
    coefficients: np.ndarray
    fields: tuple
    as_of: pd.Timestamp

    @classmethod
    def fit(
        cls, history, *, as_of, temperature_only=False, balance=False, penalty=0.01
    ):
        """Use equal date weights and equal target shares for multiple contributors.

        The ridge prior is the original activity model. Optional balancing
        reduces the impact of positives reused by many roots.
        """
        as_of = pd.Timestamp(as_of)
        if pd.isna(as_of) or not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("Invalid fit boundary or regularization")
        xs, targets, ids = [], [], []
        offset = 0
        previous = None
        fields = None
        for block in history:
            c = block.choices
            ready = pd.Timestamp(block.available)
            if not c.origin < ready <= as_of or (
                previous is not None and previous > c.origin
            ):
                raise ValueError("Expected ordered, mature, disjoint choices")
            previous = ready
            if fields is not None and fields != c.fields:
                raise ValueError("Changed descriptor schema")
            fields = c.fields
            active = _vector(block.active, len(c.activity), binary=True)
            keep = np.flatnonzero(c.eligible)
            rid = c.links.rid.to_numpy(dtype=np.intp)[keep]
            keys = c.links.key.to_numpy(dtype=np.intp)[keep]
            observed = active[keys]
            hits = np.bincount(rid, weights=observed, minlength=c.n)
            valid = hits[rid] > 0
            if not valid.any():
                continue
            target = observed[valid] / hits[rid[valid]]
            if balance:
                # Weight a request as a whole, preserving its relative label shares.
                credit = np.bincount(
                    rid[valid], weights=target / np.sqrt(c.degree[keys[valid]])
                )
                target *= credit[rid[valid]]
            targets.append(target / target.sum())
            ids.append(rid[valid] + offset)
            offset += c.n
            xs.append(c.design[keep[valid], : 1 if temperature_only else None])
        if not xs:
            raise ValueError("No completed choices with a visible contributor")
        order, starts, group = _partition(np.concatenate(ids))
        x = np.concatenate(xs)[order]
        y = np.concatenate(targets)[order] / len(xs)
        weight = np.add.reduceat(y, starts)[group]
        prior = np.zeros(x.shape[1])
        prior[0] = 1.0

        def objective(beta):
            lp = _log_prob(x @ beta, starts, group)
            drift = beta - prior
            loss = -y @ lp + 0.5 * penalty * (drift @ drift)
            gradient = x.T @ (weight * np.exp(lp) - y) + penalty * drift
            return loss, gradient

        opt = minimize(
            objective,
            prior,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.01, None)] + [(None, None)] * (len(prior) - 1),
            options={"maxiter": 100, "ftol": 1e-10},
        )
        if not opt.success or not np.isfinite(opt.x).all():
            raise ArithmeticError(f"Unresolved choice likelihood: {opt.message}")
        return cls(opt.x, fields, as_of)

    def predict_activity(self, c):
        """Return an activity probability for every link, in original row order."""
        if self.fields != c.fields or c.origin < self.as_of:
            raise ValueError(
                "Forecast precedes fit boundary or has incompatible fields"
            )
        adjusted = c.activity[c.links.key.to_numpy(dtype=np.intp)].copy()
        ix = np.flatnonzero(c.eligible)
        if not len(ix):
            return adjusted
        order, starts, group = _partition(c.links.rid.to_numpy()[ix])
        ix = ix[order]
        score = c.design[ix, : len(self.coefficients)] @ self.coefficients
        share = np.exp(_log_prob(score, starts, group))
        total = np.add.reduceat(c.intensity[ix], starts)
        adjusted[ix] = -np.expm1(-share * total[group])
        return adjusted


def choice_decision(c, activity, incumbent):
    """Pool per-choice probabilities and expose the conditional decision margins."""
    edge_activity = _vector(activity, len(c.links))
    if not len(c.links):
        return BoundaryDecision.unsupported(_vector(incumbent, c.n))
    # One version of the same endpoint per competing set.
    route = c.links.assign(key=np.arange(len(c.links)))
    response = c.response[c.links.key.to_numpy(dtype=np.intp)]
    result = pool_contributors(route, edge_activity, response, _vector(incumbent, c.n))
    return contributor_decision(result, route)


def choice_prediction(c, activity, incumbent):
    """Apply the original MAE decision to edge probabilities."""
    return choice_decision(c, activity, incumbent).prediction


@dataclass(frozen=True)
class ReversalGuard:
    """Opt-in protection against high-exposure changes of a boundary median.

    Historical support is each contributor's known degree at that origin.
    No current request frequencies or realized reporting relationships are
    used to estimate how widely a response revision could propagate.
    """

    boundary: pd.Timestamp
    scale: float

    @classmethod
    def fit(cls, periods, *, as_of):
        """Average the degree seen from a random historical link over dates."""
        boundary = pd.Timestamp(as_of)
        previous = None
        scales = []
        for period in periods:
            start = pd.Timestamp(period.origin)
            ready = pd.Timestamp(period.available)
            if not start < ready <= boundary or (
                previous is not None and previous > start
            ):
                raise ValueError("Expected ordered, disjoint historical periods")
            previous = ready
            frame = period.context
            if (
                period.support is None
                or not len(frame)
                or not frame.index.is_unique
                or frame.index.hasnans
            ):
                raise ValueError("Expected historical support per distinct contributor")
            if isinstance(
                period.support, pd.Series
            ) and not period.support.index.equals(frame.index):
                raise ValueError("Contributor order mismatch")
            degree = _vector(period.support, len(frame))
            if (degree < 1).any():
                raise ValueError("Invalid historical degree")
            scales.append(np.average(degree, weights=degree))
        if len(scales) < 2 or not np.isfinite(scales).all():
            raise ValueError("Need at least two completed periods with finite degree")
        return cls(boundary, float(np.mean(scales)))

    def exposure(self, choices, activity, revised_response):
        """Mean prior degree weighted by the change in joint success probability."""
        if not choices.origin >= self.boundary:
            raise ValueError("Choices precede the fitted boundary")
        a = _vector(activity, len(choices.links))
        p = _vector(revised_response, len(choices.response))
        if ((a < 0) | (a > 1)).any() or ((p < 0) | (p > 1)).any():
            raise ValueError("Expected probabilities in [0, 1]")
        if choices.links.empty:
            return np.zeros(choices.n)
        keys = choices.links.key.to_numpy(dtype=np.intp)
        weight = np.abs(choices.response - p)[keys] * a
        messages = pd.DataFrame(
            dict(change=weight, impact=weight * choices.degree[keys])
        )
        route = choices.links.assign(key=np.arange(len(keys)))
        values = pool(route, messages, choices.n)
        total = values.change__sum.to_numpy(float)
        return np.divide(
            values.impact__sum.to_numpy(float),
            total,
            out=np.zeros(choices.n),
            where=total > 0,
        )

    def protect(self, previous, revised, exposure):
        """Retain the prior decision only on above-scale full reversals."""
        reach = _vector(exposure, len(revised.prediction))
        if (reach < 0).any():
            raise ValueError("Negative exposure")
        veto = revised.reversals(previous) & (reach > self.scale)
        return np.where(veto, previous.prediction, revised.prediction)
