"""Project relationship outputs before backing a frozen refit."""

from collections import defaultdict
import re
import pandas as pd

from .recovery_graph import RecoveryGraph


def dependencies(frozen):
    frozen = tuple(frozen)
    fields = defaultdict(set)
    if not frozen or len(set(frozen)) != len(frozen):
        raise ValueError("Provide a unique frozen base feature list")
    for key in frozen:
        if not isinstance(key, str) or not key:
            raise ValueError("Expected frozen column names")
        local = re.fullmatch(r"p(\d+)_(.+)", key)
        ratio = re.fullmatch(r"ratio_(\d+)_(\d+)_(.+)", key)
        if local:
            fields[int(local[1])].add(local[2])
        elif ratio:
            for i in (int(ratio[1]), int(ratio[2])):
                fields[i].add(ratio[3])
        elif key.startswith("ratio_"):
            raise ValueError("Unknown cross-relationship field")
    return dict(fields)


def select(frame, needed):
    if not frame.columns.is_unique or not needed.issubset(frame.columns):
        raise ValueError("Unavailable or ambiguous projected fields")
    # Detach from the large backing block. Preserve the original arithmetic dtype.
    return pd.DataFrame(
        {c: frame[c] for c in frame if c in needed}, index=frame.index, copy=True
    )


class FrozenBaseGraph(RecoveryGraph):
    """Opt-in refit for frozen direct and selected relational fields.

    Call materialize() with the same input schema, ordered path names and
    selected columns as the training run. The parent handles graph reduction,
    request selection, label availability and arithmetic. Only the temporary
    relationship frames are narrowed. Auxiliary plans must be frozen too.
    """

    def __init__(self, *args, frozen_columns, frozen_edges, **kwargs):
        self.frozen_columns = tuple(frozen_columns)
        self.frozen_edges = tuple(frozen_edges)
        self.fields = dependencies(self.frozen_columns)
        if any(i >= len(self.frozen_edges) for i in self.fields):
            raise ValueError("Unknown relationship in frozen columns")
        self.projection_stats = []
        super().__init__(*args, **kwargs)

    def reduce(self, child, fk, via):
        index = len(self.edges)
        frame = super().reduce(child, fk, via)
        narrowed = select(frame, self.fields.get(index, set()))
        self.projection_stats.append(
            (index, len(frame), len(frame.columns), len(narrowed.columns))
        )
        return narrowed

    def features(
        self, propagation, profile, events, *, adaptive=False, feature_plan=None
    ):
        if events or adaptive or feature_plan is not None or profile is not None:
            raise ValueError(
                "Frozen base refits cannot request additional feature families"
            )
        x, tr, ev = self.materialize(propagation)
        return x, tr, ev, None

    def materialize(self, propagation=None, *, ranked=None):
        if propagation is not None or self.feature_plan is not None or self.edges:
            raise ValueError("Expected a fresh base view without propagation")
        if ranked is not None:
            propagation, self.feature_plan, profile = ranked
        x, tr, ev = super().materialize(propagation)
        events = {k for k in self.frozen_columns if k.startswith("event")}
        if events and ranked is not None:
            x = self.with_events(x, profile, events)
        if tuple(self.edges) != self.frozen_edges:
            raise ValueError("Relationship order changed since feature selection")
        if not x.columns.is_unique or not set(self.frozen_columns).issubset(x):
            raise ValueError("Frozen features unavailable")
        out = pd.DataFrame(
            {name: x[name] for name in self.frozen_columns}, index=x.index, copy=False
        )
        return out, tr, ev
