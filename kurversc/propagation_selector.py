"""Choose a peer adjustment using only released, paired forecast histories."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .forecast_propagation import PropagationRule

from . import temporal_blend as tb


ARMS = ("level", "error", "joint")


@dataclass(frozen=True)
class Selection:
    arm: str
    status: str
    as_of: pd.Timestamp
    rule: PropagationRule
    reports: Mapping[str, Mapping[str, tb.Decision]]

    def predict(self, channels):
        """Apply the frozen decision, preserving the issued forecast on abstention."""
        query = channels.query
        if query.issued < self.as_of or query.kind != self.rule.kind:
            raise ValueError("Decision incompatible with forecast time or kind")
        if self.arm == "incumbent":
            return query.prediction
        return self.rule.candidates(channels)[self.arm]


class PropagationSelector:
    """Collect completed cohorts for one relationship and a frozen calibration.

    Each entry in 'groups' names a fixed set of seed-specific forecast series.
    The scorer returns a higher-is-better value and per-row influence. Confidence
    bounds condition on observed dates. Both cluster definitions must pass, as
    must every replication group. Only compact paired effects are retained.
    """

    def __init__(self, rule, groups):
        self.rule = rule
        self._series = {name: tuple(keys) for name, keys in groups.items()}
        labels = [key for keys in self._series.values() for key in keys]
        if (
            not labels
            or not all(self._series.values())
            or len(labels) != len(set(labels))
        ):
            raise ValueError("Provide nonempty, distinct forecast series")
        self._history = {name: [] for name in self._series}
        self._peers = []

    def observe(self, groups, *, outcomes, available, peers, score):
        """Record one fully matched date. Outcomes and peer IDs are entity-indexed."""
        if set(groups) != set(self._series):
            raise ValueError("All replication groups are required")
        end = pd.Timestamp(available)
        records = {}
        for name, keys in self._series.items():
            rows = tuple(groups[name])
            if tuple(c.query.series for c in rows) != keys:
                raise ValueError("Forecast series mismatch")
            first = rows[0].query
            ids = first.neighborhood.entities
            if (
                not all(
                    isinstance(a, pd.Series) and a.index.equals(ids)
                    for a in (outcomes, peers)
                )
                or peers.isna().any()
            ):
                raise ValueError(
                    "Outcomes and peer IDs must follow issued entity order"
                )
            if any(
                c.query.issued != first.issued
                or not c.query.neighborhood.entities.equals(ids)
                for c in rows
            ):
                raise ValueError("Forecasts must refer to the same ordered cohort")
            if records and first.issued != next(iter(records.values())).origin:
                raise ValueError("Replication dates differ")
            if self._history[name] and first.issued < self._history[name][-1].available:
                raise ValueError("Use ordered, nonoverlapping periods")
            candidates = [self.rule.candidates(c) for c in rows]
            records[name] = tb.paired_period(
                first.issued,
                end,
                ids,
                outcomes,
                [c.query.prediction for c in rows],
                {arm: [p[arm] for p in candidates] for arm in ARMS},
                score,
            )
        for name, period in records.items():
            self._history[name].append(period)
        self._peers.append(peers.to_numpy(copy=True))

    def select(self, as_of, *, alpha=0.05):
        """Pass the per-task error budget. The paired test adjusts for all three arms."""
        when = pd.Timestamp(as_of)
        if pd.isna(when) or when < pd.Timestamp(self.rule.as_of):
            raise ValueError("Decision must follow calibration")
        reports = {}
        for name, periods in self._history.items():
            peer = [
                replace(p, entities=ids)
                for p, ids in zip(periods, self._peers, strict=True)
            ]
            reports[name] = dict(
                entity=tb.select(periods, when, alpha=alpha),
                peer=tb.select(peer, when, alpha=alpha),
            )
        decisions = [d for tests in reports.values() for d in tests.values()]

        def keep(status):
            return Selection("incumbent", status, when, self.rule, reports)

        if any(not d.estimates for d in decisions):
            return keep("insufficient_history")
        passing = {
            arm: min(d.estimates[arm].lower for d in decisions)
            for arm in ARMS
            if all(d.estimates[arm].status == "eligible" for d in decisions)
        }
        if not passing:
            return keep("no_supported_gain")
        best = max(passing.values())
        winners = [
            a for a, v in passing.items() if np.isclose(v, best, atol=1e-14, rtol=1e-12)
        ]
        if len(winners) != 1:
            return keep("tied")
        return Selection(winners[0], "supported", when, self.rule, reports)
