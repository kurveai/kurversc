"""Opt-in opportunity mixtures using the standard binary learner contract.

All supervision belongs to completed historical windows. A query supplies only
its as-of feature frame. The target may depend on the entire collection of
events, including dependence between individual responses.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import learners


def _vector(a, n, *, binary=False):
    a = np.asarray(a, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Expected one finite value per row")
    if binary and not np.isin(a, (0, 1)).all():
        raise ValueError("Expected binary outcomes")
    return a


def _fit(learner, x, y, categorical, seed):
    if not len(x):
        raise ValueError("Empty training cohort")
    if np.all(y == y[0]):
        return lambda q: np.full(len(q), float(y[0]))
    fitted = learner.fit(
        x,
        pd.Series(y, index=x.index),
        kind="classification",
        categorical=list(categorical),
        seed=seed,
    )

    def probability(query):
        p = _vector(fitted(query), len(query))
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Expected response probabilities")
        return p

    return probability


def _cuts(values, quantiles):
    edges = np.unique(np.quantile(values, quantiles, method="inverted_cdf"))
    return edges[edges < values.max()]


def _chain(learner, x, code, categorical, seed):
    """Estimate P(level > j | level >= j, X), giving coherent category masses."""
    fits = []
    for j in range(int(code.max())):
        risk = code >= j
        fits.append(
            _fit(
                learner,
                x.loc[risk],
                (code[risk] > j).astype(int),
                categorical,
                seed + j,
            )
        )

    def predict(q):
        remaining = np.ones(len(q))
        mass = []
        for predict_next in fits:
            tail = remaining * predict_next(q)
            mass.append(remaining - tail)
            remaining = tail
        return np.column_stack([*mass, remaining])

    return predict


@dataclass(frozen=True)
class OpportunityForecast:
    prediction: np.ndarray
    marginal: np.ndarray
    mass: np.ndarray
    cuts: np.ndarray


def _response(learner, x, y, binary, categorical, seed):
    if binary:
        predict = _fit(learner, x, y, categorical, seed)
        return lambda q: predict(q)[:, None], lambda mass: mass[:, 0]
    # For discrete MAE, take the median *after* mixing distributions.
    codes = np.searchsorted(_cuts(y, [0.5, 0.9, 0.99]), y)
    support = np.array([np.median(y[codes == j]) for j in range(codes.max() + 1)])
    return _chain(learner, x, codes, categorical, seed), lambda mass: support[
        (mass.cumsum(1) >= 0.5).argmax(1)
    ]


def direct_response(learner, x, y, query, *, binary, categorical=(), seed=0):
    """Matched response-only control with the same loss, bins and input rows."""
    y = _vector(y, len(x), binary=binary)
    if not len(x) or not query.columns.equals(x.columns):
        raise ValueError("Expected training rows and a matching query schema")
    model, point = _response(learners.resolve(learner), x, y, binary, categorical, seed)
    return point(model(query))


def forecast_opportunities(
    learner, x, y, counts, query, *, binary, categorical=(), seed=0
):
    """Marginalize response over the forecast distribution of opportunity count.

    The fixed-frequency counterfactual uses the very same conditional model,
    isolating the effect of forecasting the mixture weights.
    """
    learner = learners.resolve(learner)
    y = _vector(y, len(x), binary=binary)
    n = _vector(counts, len(x))
    if not len(x) or np.any((n < 0) | (n != np.floor(n))):
        raise ValueError("Nonnegative training counts required")
    if not query.columns.equals(x.columns) or "__opportunity" in x:
        raise ValueError("Expected identical as-of schemas without the internal band")
    cuts = _cuts(n, [0.5, 0.8, 0.95])
    if not len(cuts):
        direct = direct_response(
            learner, x, y, query, binary=binary, categorical=categorical, seed=seed
        )
        return OpportunityForecast(
            direct, direct.copy(), np.ones((len(query), 1)), cuts
        )
    codes = np.searchsorted(cuts, n)
    mass = _chain(learner, x, codes, categorical, seed)(query)
    weights = np.bincount(codes) / len(codes)
    model, point = _response(
        learner, x.assign(__opportunity=codes), y, binary, categorical, seed
    )
    weighted = marginal = 0.0
    for j, weight in enumerate(weights):
        response = model(query.assign(__opportunity=np.int64(j)))
        weighted = weighted + mass[:, j, None] * response
        marginal = marginal + weight * response
    return OpportunityForecast(point(weighted), point(marginal), mass, cuts)


@dataclass(frozen=True)
class ContributorForecast:
    prediction: np.ndarray
    uniform: np.ndarray
    activity: np.ndarray
    response: np.ndarray
    support: np.ndarray


def forecast_contributors(
    learner,
    x,
    active,
    outcome,
    query,
    links,
    incumbent,
    *,
    negative_rate=1.0,
    categorical=(),
    seed=0,
):
    """Forecast the mean outcome over unknown contributing neighbors.

    x contains one historical example per distinct endpoint and origin.
    All active examples must be retained. Inactive examples can be sampled
    uniformly with a known retention probability. links maps zero-based root
    positions (rid) to unique as-of query endpoints (key). The normalized
    weights approximate a random-denominator mean. They need not be exact
    probabilities conditional on the root contributing.
    """
    learner = learners.resolve(learner)
    active = _vector(active, len(x), binary=True).astype(bool)
    base = _vector(incumbent, len(incumbent))
    if not 0 < negative_rate <= 1 or not x.columns.equals(query.columns):
        raise ValueError("Invalid sampling rate or inconsistent endpoint inputs")
    if links.duplicated(["rid", "key"]).any():
        raise ValueError("Duplicate contributor within a request")
    if np.shape(outcome) != (len(x),):
        raise ValueError("Outcomes must align with the activity labels")
    y = _vector(np.asarray(outcome)[active], int(active.sum()), binary=True)
    if not len(y):
        raise ValueError("Need observed contributors for conditional fitting")
    if not len(query) and links.empty:
        return ContributorForecast(
            base.copy(), base.copy(), np.empty(0), np.empty(0), np.zeros(len(base))
        )
    sampled = _fit(learner, x, active.astype(int), categorical, seed)(query)
    activity = sampled * negative_rate / (1 - sampled + sampled * negative_rate)
    response = _fit(learner, x.loc[active], y, categorical, seed)(query)
    return pool_contributors(links, activity, response, base)


def pool_contributors(links, activity, response, incumbent):
    """Combine already fitted contributor probabilities through GraphReduce."""
    from .recovery_payloads import pool

    base = _vector(incumbent, len(incumbent))
    activity = _vector(activity, len(activity))
    response = _vector(response, len(activity))
    if np.any((activity < 0) | (activity > 1) | (response < 0) | (response > 1)):
        raise ValueError("Contributor probabilities must be in [0, 1]")
    messages = pd.DataFrame(
        dict(weight=activity, response=response, joint=activity * response)
    )
    grouped = pool(links, messages, len(base))
    weights = grouped.weight__sum.to_numpy(float)
    weighted = np.divide(
        grouped.joint__sum.to_numpy(float), weights, out=base.copy(), where=weights > 0
    )
    uniform = grouped.response__mean.to_numpy(float)
    return ContributorForecast(
        weighted,
        np.where(np.isfinite(uniform), uniform, base),
        activity,
        response,
        grouped.neighbor_count.to_numpy(),
    )


@dataclass(frozen=True)
class BoundaryDecision:
    """Fraction forecast and signed margins for the two possible extremes.

    Each margin is twice the conditional probability of that extreme minus
    one. Missing activity provides no evidence for either extreme.
    """

    prediction: np.ndarray
    zero_margin: np.ndarray
    one_margin: np.ndarray

    @classmethod
    def unsupported(cls, fallback):
        return cls(fallback.copy(), np.zeros(len(fallback)), np.zeros(len(fallback)))

    @property
    def margin(self):
        return np.maximum(self.zero_margin, self.one_margin)

    def reversals(self, previous):
        if self.prediction.shape != previous.prediction.shape:
            raise ValueError("Expected aligned decisions")
        return ((previous.zero_margin > 0) & (self.one_margin > 0)) | (
            (previous.one_margin > 0) & (self.zero_margin > 0)
        )

    def hedge_reversals(self, previous):
        """Split an opposing decision in proportion to each model's margin.

        For binary outcomes this equalizes absolute-loss regret under the
        two models. For fractions it uses the boundary slopes as a proxy.
        Retain the new forecast for all other rows.
        """
        switch = self.reversals(previous)
        old = previous.margin[switch]
        new = self.margin[switch]
        out = self.prediction.copy()
        out[switch] = (
            old * previous.prediction[switch] + new * self.prediction[switch]
        ) / (old + new)
        return out


def contributor_decision(forecast, links):
    """Choose a boundary median when unanimity has more than half the mass.

    Only appropriate for a fraction of binary responses. Conditional on inputs,
    assume independent endpoint draws. Use the existing weighted prediction in
    the interior or if no endpoint can contribute.
    """
    from .recovery_payloads import pool

    if not len(forecast.activity) and links.empty:
        return BoundaryDecision.unsupported(forecast.prediction)
    a = forecast.activity
    r = forecast.response

    def log_none(p):
        return np.log1p(-np.minimum(p, np.nextafter(1.0, 0.0)))

    messages = pd.DataFrame(
        dict(
            inactive=log_none(a),
            no_positive=log_none(a * r),
            no_negative=log_none(a * (1 - r)),
        )
    )
    block = pool(links, messages, len(forecast.prediction))
    if not np.array_equal(block.neighbor_count.to_numpy(), forecast.support):
        raise ValueError("Changed neighborhood support")

    # P(all zero | active) = 1 - P(any positive) / P(any active).
    def any_event(name):
        return -np.expm1(block[name + "__sum"].to_numpy(float))

    active = any_event("inactive")

    def margin(name):
        return np.divide(
            active - 2 * any_event(name),
            active,
            out=np.zeros_like(active),
            where=active > 0,
        )

    lower = margin("no_positive")
    upper = margin("no_negative")
    point = np.where(lower > 0, 0.0, np.where(upper > 0, 1.0, forecast.prediction))
    return BoundaryDecision(point, lower, upper)


def contributor_boundary(forecast, links):
    """Return the unmodified median decision for a fraction of binary outcomes."""
    return contributor_decision(forecast, links).prediction
