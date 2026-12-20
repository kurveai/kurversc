"""Bind GraphReduce's activity runs to timed observations visible at each request."""

from itertools import islice
import pandas as pd

from .request_families import _aligned, _block, _observations


def activity_blocks(g, *, frozen=None, max_paths=4):
    """Return separate numeric blocks so existing model columns retain their order."""
    from graphreduce.activity_runs import activity_runs_sql

    if g.phase != "inner" and frozen is None:
        raise ValueError("Outer predictions require a frozen activity plan")
    if not 1 <= max_paths <= 8:
        raise ValueError("Invalid path budget")
    horizon = int(pd.Timedelta(g.task.timedelta).value)
    paths = list(islice(_observations(g, "direct"), max_paths))
    schema = [[obs["edge"], horizon] for obs in paths]
    if frozen is not None and schema != frozen:
        raise ValueError("Changed observation path or horizon")
    columns = {}
    for j, observation in enumerate(paths):
        aligned = _aligned(dict(observation, measures=[]))
        frame = _block(
            g.frame(activity_runs_sql(aligned, horizon_ns=horizon)), "run", j
        )
        if not frame.index.equals(pd.RangeIndex(g.n)) or not frame.columns.is_unique:
            raise ValueError("Unexpected request alignment")
        columns.update({col: frame[col] for col in frame})
    return schema, pd.DataFrame(columns, index=pd.RangeIndex(g.n), copy=False)
