"""Pool released forecast surprises on prefiltered, as-of GraphReduce links.

No model instance, target column or schema convention is required. The caller
must supply only memberships visible at each snapshot's own issue time. Keep
validation series with different forecast definitions separate.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kurversc.forecast_errors import _values


@dataclass(frozen=True)
class Neighborhood:
    issued: object
    entities: pd.Index
    links: pd.DataFrame

    def __post_init__(self):
        if (
            pd.isna(pd.Timestamp(self.issued))
            or not self.entities.is_unique
            or self.entities.hasnans
            or not len(self.entities)
            or self.links[["entity", "endpoint"]].isna().any().any()
            or not self.links.entity.isin(self.entities).all()
        ):
            raise ValueError("Expected dated, distinct entities and as-of memberships")


def surprises(kind, outcomes, forecasts):
    y = _values(outcomes, kind, len(forecasts), truth=True)
    p = _values(forecasts, kind, len(y))
    return y - p if kind == "classification" else np.sign(y - p)


def peer_messages(connection, past, queries, *, available, values):
    """Return signed means and support, one tuple per query snapshot.

    Only one released origin is supplied per call. Distinct future sets can
    share a reduction: none has labels and all see the same past origin.
    Encode [-1,1] messages as nonnegative unit-exposure outcomes for GraphReduce.
    """
    ready = pd.Timestamp(available)
    queries = tuple(queries)
    if (
        not queries
        or pd.isna(ready)
        or not pd.Timestamp(past.issued) < ready
        or any(pd.Timestamp(q.issued) < ready for q in queries)
    ):
        raise ValueError("A released origin is required before every query")
    values = _values(values, "regression", len(past.entities))
    if (abs(values) > 1).any():
        raise ValueError("Expected bounded peer messages")
    end = 0
    edges = []
    observations = []
    for i, block in enumerate((past, *queries)):
        n = len(block.entities)
        edges.append(
            pd.DataFrame(
                dict(
                    rid=end + block.entities.get_indexer(block.links.entity),
                    obj=block.links.endpoint.to_numpy(),
                )
            )
        )
        observations.append(
            pd.DataFrame(
                dict(
                    rid=np.arange(end, end + n),
                    entity=block.entities,
                    exposure=1.0,
                    outcome=(1.0 + values if not i else np.nan),
                    cutoff=int(i > 0),
                    ready=(1 if not i else 2),
                )
            )
        )
        end += n
    # Integer clocks preserve the only relevant ordering, past < ready <= query.
    try:
        from graphreduce.base_rates import peer_rate_sql
    except ImportError as error:
        raise ImportError(
            "Forecast propagation requires a GraphReduce build with base_rates.peer_rate_sql"
        ) from error

    sql = peer_rate_sql(
        "pf_history",
        "pf_members",
        as_of_links=True,
        include_support=True,
        pooled_only=True,
    )
    history = pd.concat(observations, ignore_index=True)
    memberships = pd.concat(edges, ignore_index=True)
    # Intern identifiers jointly across origins. DuckDB 1.2 cannot scan pandas 3 str columns.
    history["entity"] = pd.factorize(history.entity)[0]
    memberships["obj"] = pd.factorize(memberships.obj)[0]
    connection.register("pf_history", history)
    try:
        connection.register("pf_members", memberships)
        try:
            start = len(past.entities)
            rows = connection.execute(
                f"SELECT * FROM ({sql}) WHERE rid >= {start} ORDER BY rid"
            ).df()
        finally:
            connection.unregister("pf_members")
    finally:
        connection.unregister("pf_history")
    if not np.array_equal(rows.rid, np.arange(start, end)):
        raise ValueError("Peer response out of order")
    parts = np.cumsum([len(q.entities) for q in queries])[:-1]
    means = np.maximum(-1.0, np.minimum(1.0, rows.pooled.fillna(1.0).to_numpy() - 1))
    return list(
        zip(
            np.split(means, parts),
            np.split(rows.peer_support.fillna(0).to_numpy(dtype=float), parts),
        )
    )


def combine(means, counts, *, prior=5.0):
    """Shrink by total peer memberships. These are not independent sample counts."""
    means = np.asarray(means, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if (
        not np.isfinite(prior)
        or prior <= 0
        or means.ndim != 2
        or means.shape != counts.shape
        or not np.isfinite(means).all()
        or not np.isfinite(counts).all()
        or (counts < 0).any()
    ):
        raise ValueError("Expected aligned contributions with nonnegative support")
    return (means * counts).sum(axis=0) / (counts.sum(axis=0) + prior)


@dataclass(frozen=True)
class Forecast:
    """One issued prediction per entity in neighborhood order.

    Use a distinct series for each learner, feature recipe and relationship.
    The release timestamp must cover the entire cohort. Forecasts never carry
    the query outcomes.
    """

    series: str
    kind: str
    neighborhood: Neighborhood
    prediction: np.ndarray

    def __post_init__(self):
        if not isinstance(self.series, str) or not self.series.strip():
            raise ValueError("Provide a forecast series identifier")
        p = _values(self.prediction, self.kind, len(self.neighborhood.entities))
        if isinstance(self.prediction, pd.Series) and not self.prediction.index.equals(
            self.neighborhood.entities
        ):
            raise ValueError("Forecast series must follow entity order")
        object.__setattr__(self, "prediction", p)

    @property
    def issued(self):
        return pd.Timestamp(self.neighborhood.issued)

    def send(self, connection, queries, *, outcomes, available):
        """Route two time-safe messages from one released cohort to future requests."""
        queries = tuple(queries)
        if any((q.series, q.kind) != (self.series, self.kind) for q in queries):
            raise ValueError("Forecast series mismatch")
        ready = pd.Timestamp(available)
        if (
            pd.isna(ready)
            or not self.issued < ready
            or any(q.issued < ready for q in queries)
        ):
            raise ValueError("Unreleased forecast outcomes")
        y = _aligned(self, outcomes)
        e = surprises(self.kind, y, self.prediction)
        # Center tied ranks on zero. This keeps quantities comparable across
        # tasks, including heavy-tailed targets, without using any future rows.
        ranks = pd.Series(self.prediction).rank(pct=True).to_numpy()
        level = (2 * ranks - 1 - 1 / len(ranks)).clip(-1, 1)

        def pool(v):
            return peer_messages(
                connection,
                self.neighborhood,
                [q.neighborhood for q in queries],
                available=ready,
                values=v,
            )

        rows = []
        for q, (p, n), (err, count) in zip(queries, pool(level), pool(e)):
            if not np.array_equal(n, count):
                raise ArithmeticError("Inconsistent support across messages")
            rows.append(Contribution(q, self.issued, ready, p, err, n))
        return rows


def _aligned(forecast, outcomes):
    if not isinstance(outcomes, pd.Series) or not outcomes.index.equals(
        forecast.neighborhood.entities
    ):
        raise ValueError("Outcomes must be indexed in issued entity order")
    return _values(outcomes, forecast.kind, len(forecast.prediction), truth=True)


@dataclass(frozen=True)
class Contribution:
    """One prior origin's numeric messages, aligned to a single forecast."""

    query: Forecast
    origin: pd.Timestamp
    available: pd.Timestamp
    level: np.ndarray
    error: np.ndarray
    support: np.ndarray


@dataclass(frozen=True)
class Channels:
    query: Forecast
    level: np.ndarray
    error: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        n = len(self.query.prediction)
        for name in ("level", "error", "support"):
            value = _values(getattr(self, name), "regression", n)
            object.__setattr__(self, name, value)
        if np.any(self.support < 0) or np.any(
            (self.support == 0) & ((self.level != 0) | (self.error != 0))
        ):
            raise ValueError("Unsupported queries must receive zero adjustments")

    @classmethod
    def collect(cls, query, history, *, prior=5.0):
        """Combine a caller-bounded history. Zero support leaves the forecast intact."""
        history = tuple(history)
        if not history:
            z = np.zeros_like(query.prediction)
            return cls(query, z, z.copy(), z.copy())
        if any(
            h.query is not query or not h.origin < h.available <= query.issued
            for h in history
        ) or len({h.origin for h in history}) != len(history):
            raise ValueError("Use unique, released messages for this query")
        counts = np.stack([h.support for h in history])
        if counts.shape[1:] != query.prediction.shape:
            raise ValueError("Invalid membership counts")
        level = combine([h.level for h in history], counts, prior=prior)
        error = combine([h.error for h in history], counts, prior=prior)
        support = counts.sum(axis=0)
        p = query.prediction
        # Remove the part predictable from the query mix and peer confidence.
        # The fit is on messages only, never query outcomes.
        covered = support > 0
        residual = np.zeros_like(p)
        if covered.any():
            design = np.column_stack(
                (
                    np.ones(len(p)),
                    level,
                    np.log1p(support),
                    pd.Series(p).rank(pct=True).to_numpy(),
                )
            )[covered]
            residual[covered] = (
                error[covered]
                - design @ np.linalg.lstsq(design, error[covered], rcond=None)[0]
            )
        scale = 1.0 if query.kind == "classification" else abs(p)
        return cls(query, level * scale, residual.clip(-1, 1) * scale, support)


@dataclass(frozen=True)
class PropagationRule:
    """Frozen weights. Keep adoption separate from this candidate generator."""

    kind: str
    level_weight: float
    error_weight: float
    as_of: object

    def __post_init__(self):
        if (
            self.kind not in ("classification", "regression")
            or pd.isna(pd.Timestamp(self.as_of))
            or not -1 <= self.level_weight <= 1
            or not 0 <= self.error_weight <= 1
        ):
            raise ValueError("Invalid propagation rule")

    @classmethod
    def fit(cls, completed, *, as_of):
        """Calibrate on earlier issued channels and their subsequently released outcomes."""
        from .forecast_errors import _slope

        folds = tuple(completed)
        when = pd.Timestamp(as_of)
        if len(folds) < 2 or pd.isna(when):
            raise ValueError("At least two earlier completed periods required")
        first = folds[0][0].query
        records = []
        last = None
        for c, y, available in folds:
            q = c.query
            end = pd.Timestamp(available)
            if (
                (q.series, q.kind) != (first.series, first.kind)
                or not q.issued < end <= when
                or (last is not None and q.issued < last)
            ):
                raise ValueError(
                    "Need ordered, released cohorts from one forecast series"
                )
            records.append((c, _aligned(q, y)))
            last = end
        w = float(
            np.median(
                [_slope(first.kind, c.level, y, c.query.prediction) for c, y in records]
            )
        )
        shifts = [
            _slope(
                first.kind,
                c.error,
                y,
                _shift(first.kind, c.query.prediction, w * c.level),
            )
            for c, y in records
        ]
        return cls(first.kind, w, max(0.0, float(np.median(shifts))), when)

    def candidates(self, channels):
        q = channels.query
        if q.kind != self.kind or q.issued < pd.Timestamp(self.as_of):
            raise ValueError("Rule incompatible with forecast kind or issue time")
        a = self.level_weight * channels.level
        b = self.error_weight * channels.error
        return {
            name: _shift(self.kind, q.prediction, change)
            for name, change in (("level", a), ("error", b), ("joint", a + b))
        }


def _shift(kind, p, delta):
    from scipy.special import expit, logit

    if kind == "classification":
        return np.where(delta == 0, p, expit(logit(p) + delta))
    return p + delta
