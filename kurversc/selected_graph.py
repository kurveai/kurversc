"""Optional projection of a frozen base-graph column list during refit.

The selection must come from the same ordered schema. The caller is responsible
for verifying its context and ordered paths before using the resulting matrix.
"""

from collections import defaultdict
import re

import pandas as pd

from .fast_graph import col
from .recovery_graph import RecoveryGraph


def _dependencies(columns):
    """Keep both inputs to each requested cross-path ratio."""
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Expected a nonempty selection without duplicates")
    paths = defaultdict(set)
    for key in columns:
        if key == "tenure" or key.startswith(("root_", "labels_")):
            continue
        direct = re.fullmatch(r"p(\d+)_([a-z0-9_]+)", key)
        if direct:
            paths[int(direct[1])].add(direct[2])
            continue
        pair = re.fullmatch(r"ratio_(\d+)_(\d+)_(n|recent|days|last)", key)
        if not pair or int(pair[1]) <= int(pair[2]):
            raise ValueError(f"Unsupported base feature {key!r}")
        for i in pair[1], pair[2]:
            paths[int(i)].add(pair[3])
    return dict(paths)


def _aggregate_inputs(features, clock):
    # SharedGraph.reduce always derives per-unit activity, growth, rates and
    # recency after fetching the aggregates. Leave that implementation intact.
    raw = {"n"}
    if clock:
        raw.update(
            ("days", "hours", "times", "active", "span", "prev", "recent", "last")
        )
    for k in features:
        if not k.startswith("per_") and k not in ("growth", "last_vs_gap"):
            raw.add(k.removesuffix("_rate"))
    return sorted(raw)


class SelectedRecoveryGraph(RecoveryGraph):
    """Let DuckDB prune aggregate outputs while reusing the original graph."""

    def __init__(self, *args, columns, **kwargs):
        self.selection = list(columns)
        self._required = _dependencies(self.selection)
        self._project = None
        super().__init__(*args, **kwargs)

    def frame(self, query):
        if self._project is not None:
            fields = ", ".join(map(col, self._project))
            query = f"SELECT rid, {fields} FROM ({query}) AS selected"
        return super().frame(query)

    def reduce(self, child, fk, via):
        requested = self._required.get(len(self.edges))
        if not requested:
            return pd.DataFrame(index=range(self.n))
        self._project = _aggregate_inputs(requested, child.clock)
        try:
            reduced = super().reduce(child, fk, via)
        finally:
            self._project = None
        return reduced[sorted(requested)]

    def label_features(self):
        if any(k.startswith("labels_") for k in self.selection):
            return super().label_features()
        return pd.DataFrame(index=range(self.n))

    def materialize(self, propagation=None):
        if propagation is not None:
            raise ValueError("Only frozen base features are supported")
        x, tr, ev = super().materialize()
        self.categorical = [k for k in self.selection if k in self.categorical]
        return x[self.selection], tr, ev
