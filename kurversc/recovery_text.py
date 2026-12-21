"""Opt-in adapter from the optimized graph to the existing parent text readout.

No new graph features. The same adapter can run on a historical training
window or after temporal selection on the masked refit. Only training rows
and target-free query keys are passed to the underlying readout.
"""

import numpy as np
import pandas as pd
import pyarrow as pa

from .fast_graph import col
from .modeling import sample_training_rows
from .parent_features import parent_payload
from .signal_challengers import BoundedTextReadout, ChallengerUnavailable
from .specs import Table


def parent_text(graph, examples, *, columns=None):
    """Pass the graph's effective readiness including ancestors to parent_payload."""
    t = graph.task
    root = graph.root
    graph.build(root)
    excluded = {
        root.pk,
        root.clock,
        *root.parents,
        t.target_col,
        t.time_col,
        "index",
        "__index_level_0__",
    }
    text = [
        f.name
        for f in root.schema
        if f.name not in excluded
        and (pa.types.is_string(f.type) or pa.types.is_large_string(f.type))
    ]
    if columns is not None:
        if not set(columns).issubset(text):
            raise ValueError("Frozen text fields must be eligible parent attributes")
        text = list(columns)
    if not text:
        raise ChallengerUnavailable("No string payload on the parent")
    keys = examples[[t.entity_col, t.time_col]].reset_index(drop=True)
    # Fetch only parents in this batch. Each forecast keeps its original clock.
    graph.con.register("kr_text_keys", keys[[t.entity_col]])
    try:
        fields = ", ".join(col(k) for k in [root.pk, *text, "__kr_ready"])
        data = graph.sql(f"""SELECT {fields} FROM {root.node} a
            SEMI JOIN kr_text_keys k ON a.{col(root.pk)}=k.{col(t.entity_col)}""").fetchdf()
    finally:
        graph.con.unregister("kr_text_keys")
    data["__kr_ready"] = pd.to_datetime(data["__kr_ready"], unit="ns")
    table = Table(source=data, key=root.pk, date="__kr_ready", columns=tuple(text))
    return parent_payload(keys, table, entity_key=t.entity_col, timestamp=t.time_col)[
        text
    ]


def predict_text(graph, train, queries, *, seed=0, row_limit=100_000):
    """Fit a text head on mature observations and apply it in bounded batches."""
    t = graph.task
    if row_limit < 2:
        raise ValueError("At least two training rows required")
    keys = [t.entity_col, t.time_col]
    if (
        train[keys + [t.target_col]].isna().any().any()
        or queries[keys].isna().any().any()
    ):
        raise ValueError("Complete training labels and request keys required")
    ready = (
        train[t.label_available_at]
        if t.label_available_at
        else train[t.time_col] + t.timedelta
    )
    origin = queries[t.time_col].min()
    if (
        train.empty
        or queries.empty
        or ready.isna().any()
        or not ready.le(origin).all()
        or not train[t.time_col].lt(origin).all()
    ):
        raise ValueError("Require complete training outcomes mature before all queries")
    kind = t.definition.kind
    sampled, labels = sample_training_rows(
        train[keys], train[t.target_col], task=kind, limit=row_limit, random_state=seed
    )
    frame = parent_text(graph, sampled)
    model = BoundedTextReadout(task=kind, random_state=seed).fit(
        frame,
        labels.reset_index(drop=True),
        categorical=list(frame),
        row_limit=row_limit,
    )
    del frame
    parts = []
    for start in range(0, len(queries), 8192):
        batch = parent_text(
            graph, queries.iloc[start : start + 8192], columns=model.columns
        )
        parts.append(model.predict_values(batch))
    pred = np.concatenate(parts)
    if pred.shape != (len(queries),) or not np.isfinite(pred).all():
        raise ValueError("Invalid text predictions")
    return pred, model.audit
