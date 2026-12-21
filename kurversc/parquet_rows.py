"""Bounded reads of exact positions in an immutable Parquet feature cache."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def match_row_positions(
    source, reference, *, entity="__event_entity", timestamp="__event_cutoff"
):
    """Align complete root/time keys without converting identifiers to floats."""
    keys = [entity, timestamp]
    left = reference[keys].copy()
    right = source[keys].copy()
    if left.isna().any().any() or right.isna().any().any():
        raise ValueError("Complete source/reference row keys required")
    for frame in [left, right]:
        frame[timestamp] = pd.to_datetime(frame[timestamp])
    right["__source_position"] = np.arange(len(right), dtype=np.int64)
    order = left.merge(right, on=keys, how="left", validate="one_to_one")
    if order.__source_position.isna().any():
        raise ValueError("Feature-cache source rows are missing")
    return order.__source_position.to_numpy(dtype=np.int64)


def read_parquet_positions(path, *, columns, positions, batch_size=4096):
    """Preserve values and requested order without decoding a wide full table."""
    positions = np.asarray(positions, dtype=np.int64)
    if (
        batch_size < 1
        or positions.ndim != 1
        or (positions < 0).any()
        or len(np.unique(positions)) != len(positions)
    ):
        raise ValueError(
            "Positive batch size and distinct nonnegative row positions required"
        )
    columns = list(columns)
    parquet = pq.ParquetFile(path)
    if len(positions) and positions.max() >= parquet.metadata.num_rows:
        raise ValueError("Row position outside the frozen parquet")
    if not len(positions):
        schema = pa.schema(
            [parquet.schema_arrow.field(name) for name in columns],
            metadata=parquet.schema_arrow.metadata,
        )
        return pa.Table.from_batches([], schema=schema).to_pandas()
    ordered = np.sort(positions)
    parts = []
    offset = 0
    for group in range(parquet.metadata.num_row_groups):
        count = parquet.metadata.row_group(group).num_rows
        left, right = np.searchsorted(ordered, [offset, offset + count])
        if right > left:
            batch_offset = offset
            for batch in parquet.iter_batches(
                columns=columns,
                row_groups=[group],
                batch_size=batch_size,
                use_threads=False,
            ):
                start, stop = np.searchsorted(
                    ordered, [batch_offset, batch_offset + len(batch)]
                )
                if stop > start:
                    parts.append(
                        batch.take(ordered[start:stop] - batch_offset).to_pandas()
                    )
                batch_offset += len(batch)
                if batch_offset > ordered[right - 1]:
                    break
        offset += count
        if offset > ordered[-1]:
            break
    frame = pd.concat(parts, ignore_index=True)
    if len(frame) != len(positions):
        raise ValueError("Incomplete selected-row feature read")
    return (
        frame
        if np.array_equal(ordered, positions)
        else frame.iloc[np.searchsorted(ordered, positions)].reset_index(drop=True)
    )
