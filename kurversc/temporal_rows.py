"""Experimental bounded pooled support, planned before wide feature loading.

Availability determines support; labels enter only ordinary estimator row
sampling. The same mature initial/refit lifecycle and sampling implementation
as fit_temporal_policy is used. No schema or task names occur in this module.
Not enabled by the default staged procedure.
"""

import numpy as np
import pandas as pd

from .core import _sample_temporal_frame
from .modeling import sample_training_rows
from .temporal_policy import (
    InsufficientPolicySupport,
    TemporalFitPolicy,
    policy_support,
)


def available_history_policy(
    frame, *, timestamp, origin, label_horizon, refit_frames, maximum_initial_frames=12
):
    if refit_frames < 0 or maximum_initial_frames < 1:
        raise ValueError(
            "Nonnegative refit and positive initial support bounds required"
        )
    times = pd.to_datetime(frame[timestamp])
    ready = (
        pd.to_datetime(frame["__kurversc_label_available_at"])
        if "__kurversc_label_available_at" in frame
        else times + pd.Timedelta(label_horizon)
    )
    if (
        times.isna().any()
        or ready.isna().any()
        or (ready < times + pd.Timedelta(label_horizon)).any()
    ):
        raise ValueError("Complete label clocks after horizon maturity required")
    eligible = sorted(
        times.loc[
            times.lt(pd.Timestamp(origin)) & ready.le(pd.Timestamp(origin))
        ].unique()
    )
    if len(eligible) <= refit_frames:
        raise InsufficientPolicySupport("No mature initial support before refit")
    boundary = eligible[-refit_frames] if refit_frames else pd.Timestamp(origin)
    available = times.loc[
        times.lt(boundary) & ready.le(pd.Timestamp(boundary))
    ].nunique()
    if not available:
        raise InsufficientPolicySupport("No mature initial support before refit")
    return TemporalFitPolicy(
        "available_history",
        mode="pooled",
        training_frames=min(int(available), maximum_initial_frames),
        max_training_frames=maximum_initial_frames,
    )


def pooled_row_plan(
    frame,
    *,
    timestamp,
    target,
    origin,
    label_horizon,
    refit_frames,
    policy,
    task,
    row_limit,
    random_state,
):
    """Return exact original row positions for one native pooled direct fit."""
    if (
        policy.mode != "pooled"
        or policy.readout != "direct"
        or policy.blend_weight != 1
    ):
        raise ValueError("A single pooled direct procedure is required")
    times = pd.to_datetime(frame[timestamp]).reset_index(drop=True)
    labels = frame[target].reset_index(drop=True)
    ready = (
        pd.to_datetime(frame["__kurversc_label_available_at"]).reset_index(drop=True)
        if "__kurversc_label_available_at" in frame
        else times + pd.Timedelta(label_horizon)
    )
    support = policy_support(
        frame,
        timestamp=timestamp,
        origin=origin,
        label_horizon=label_horizon,
        refit_frames=refit_frames,
        policy=policy,
    )
    x = pd.DataFrame({"position": np.arange(len(frame))})
    groups_x, groups_y = [], []
    for group_number, cuts in enumerate((support["initial"], support["refit"])):
        part_x, part_y = [], []
        for number, cutoff in enumerate(cuts):
            boundary = (
                support["refit"][0]
                if cutoff in support["initial"] and support["refit"]
                else pd.Timestamp(origin)
            )
            mask = times.eq(cutoff) & ready.le(pd.Timestamp(boundary))
            tx, ty = _sample_temporal_frame(
                x.loc[mask],
                labels.loc[mask],
                total_limit=row_limit,
                frame_count=len(cuts),
                frame_index=number,
                task=task,
                random_state=random_state
                + (len(support["initial"]) if group_number else 0),
            )
            part_x.append(tx.reset_index(drop=True))
            part_y.append(ty.reset_index(drop=True))
        if part_x:
            gx, gy = (
                pd.concat(part_x, ignore_index=True),
                pd.concat(part_y, ignore_index=True),
            )
            if not group_number:
                gx, gy = sample_training_rows(
                    gx, gy, limit=row_limit, task=task, random_state=random_state
                )
            groups_x.append(gx)
            groups_y.append(gy)
    selected, _ = sample_training_rows(
        pd.concat(groups_x, ignore_index=True),
        pd.concat(groups_y, ignore_index=True),
        limit=row_limit,
        task=task,
        random_state=random_state,
    )
    return selected.position.to_numpy(), support


def read_parquet_positions(path, *, columns, positions, batch_size=4096):
    """Read wide rows in bounded batches, retaining the requested fit order."""
    import pyarrow.parquet as pq

    positions = np.asarray(positions, dtype=np.int64)
    if (
        positions.ndim != 1
        or (positions < 0).any()
        or len(np.unique(positions)) != len(positions)
    ):
        raise ValueError("Distinct nonnegative row positions required")
    parquet = pq.ParquetFile(path)
    if len(positions) and positions.max() >= parquet.metadata.num_rows:
        raise ValueError("Row position outside the frozen parquet")
    ordered = np.sort(positions)
    parts, offset = [], 0
    for batch in parquet.iter_batches(
        columns=list(columns), batch_size=batch_size, use_threads=False
    ):
        left, right = np.searchsorted(ordered, [offset, offset + len(batch)])
        if right > left:
            relative = ordered[left:right] - offset
            parts.append(batch.take(relative).to_pandas())
        offset += len(batch)
    if not parts:
        import pyarrow as pa

        schema = pa.schema([parquet.schema_arrow.field(name) for name in columns])
        return pa.Table.from_batches([], schema=schema).to_pandas()
    frame = pd.concat(parts, ignore_index=True)
    if len(frame) != len(positions):
        raise ValueError("Incomplete selected-row feature read")
    return frame.iloc[np.searchsorted(ordered, positions)].reset_index(drop=True)
