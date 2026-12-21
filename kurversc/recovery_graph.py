"""Build the union of learner requests, retaining the complete point-in-time source."""

from contextlib import contextmanager

import numpy as np
import pandas as pd

from graphreduce import request_events as recovery_events
from . import fast_graph, recovery_context


def propagation_plan(mode, *, ranking=False):
    """Historical controls repeat the path policy at their own cutoff."""
    from graphreduce.request_propagation import Propagation

    if mode is None:
        return Propagation()
    if not hasattr(Propagation, "restrict"):
        raise ImportError(
            "Relational search requires GraphReduce 1.10.25.dev3 or later"
        )
    return Propagation(
        profile_routes=mode in ("profiled", "change"),
        neighbor_change=ranking and mode == "change",
    )


class RecoveryGraph(fast_graph.SharedGraph):
    """Project only output requests. Keep all mature labels, events and historical links."""

    def __init__(
        self,
        *args,
        budget,
        foundation=False,
        needed=None,
        history_support=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.budget = budget
        self.foundation = foundation
        self.needed = needed
        self.history_support = history_support
        self.projected = False

    def requests(self):
        tr, ev = super().requests()
        self.available = len(tr)
        provider = self.history_support or recovery_context.supports
        self.support = provider(
            self.task,
            tr,
            self.budget,
            foundation=self.foundation,
            inner=self.phase == "inner",
        )
        if self.needed is not None:
            self.support = {k: self.support[k] for k in self.needed}
        self.keep, self.positions = recovery_context.project(self.support, len(tr))
        if len(self.keep) == len(tr):
            return tr, ev
        self.projected = True
        old = np.concatenate([self.keep, np.arange(len(tr), self.n)])
        self._set_requests(old)
        return tr.iloc[self.keep].reset_index(drop=True), ev

    def _set_requests(self, old):
        """Bind dense output IDs to original requests without filtering history."""
        self.con.register(
            "projected_requests",
            pd.DataFrame({"old_id": old, "new_id": np.arange(len(old))}),
        )
        self.sql("DROP TABLE IF EXISTS ordered_q")
        self.sql("DROP TABLE IF EXISTS q")
        self.sql("""CREATE TEMP TABLE q AS
          SELECT p.new_id AS rid,a.entity,a.cut FROM requests_input a
          JOIN projected_requests p ON p.old_id=a.rid ORDER BY p.new_id""")
        self.n = len(old)
        if self.n > 180_000:
            self.sql("""CREATE TEMP TABLE ordered_q AS SELECT *,
                row_number() OVER (ORDER BY entity,rid)-1 AS seq FROM q ORDER BY entity,rid""")

    @contextmanager
    def request_subset(self, support):
        """Temporarily narrow output requests for a single, already selected fit.

        Yield positions in the current matrix, with all queries retained. The
        original request union is restored even when a reduction fails.
        """
        if support not in self.positions:
            raise ValueError("Unknown training support")
        positions = self.positions[support]
        rows = np.concatenate([positions, np.arange(len(self.keep), self.n)])
        if len(rows) == self.n:
            yield rows
            return
        original = self.keep, self.positions, self.support, self.projected
        requests = np.concatenate(
            [self.keep, self.available + np.arange(self.n - len(self.keep))]
        )
        try:
            self._set_requests(requests[rows])
            self.keep = self.keep[positions]
            self.positions = {support: np.arange(len(positions))}
            self.support = {support: self.keep}
            self.projected = True
            yield rows
        finally:
            self.keep, self.positions, self.support, self.projected = original
            self._set_requests(requests)

    def features(
        self, propagation, profile, events, *, adaptive=False, feature_plan=None
    ):
        if adaptive or feature_plan is not None:
            from graphreduce import (
                request_propagation as fast_propagation,
                request_features as recovery_features,
            )

            if adaptive and feature_plan is not None:
                raise ValueError("Use either the inner planner or a frozen plan")
            self.feature_plan = (
                recovery_features.FeaturePlan.fit(self, propagation)
                if adaptive
                else feature_plan
            )
            if self.feature_plan.schema != fast_propagation.schema(self):
                raise ValueError("Adaptive feature schema changed")
            if self.feature_plan.routes and propagation is None:
                raise ValueError("Adaptive routes require the frozen propagation plan")
        x, tr, ev = self.materialize(propagation)
        if events:
            if self.phase == "inner":
                profile = recovery_events.make_plan(self)
            x = self.with_events(x, profile, events)
        return x, tr, ev, profile

    def with_events(self, x, profile, events):
        if profile is None:
            raise ValueError("Inner profile required")
        options = {} if events is True else {"columns": events}
        extra = self.compact(recovery_events.features(self, profile, **options))
        if (
            len(x) != len(extra)
            or not x.index.equals(extra.index)
            or set(x) & set(extra)
        ):
            raise ValueError("Unaligned event summaries")
        return pd.DataFrame(
            {k: part[k] for part in [x, extra] for k in part}, copy=False
        )
