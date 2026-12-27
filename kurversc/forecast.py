"""Public inductive forecast API for dataframes and pre-censored splits."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .learners import DEFAULT_BACKEND
from .task_context import ContextDatabase, ContextTable, PredictionTask, TaskContext


def _clocked(table: ContextTable, *, source: bool = False) -> ContextTable:
    """Adapt a table-like object without mutating the caller's metadata."""
    if getattr(table, "cutoff_boundary", None) not in (None, "strict"):
        raise ValueError("KurveRSC requires strict event cutoffs")
    if source and getattr(table, "available_col", None) not in (None, table.time_col):
        raise ValueError("KurveRSC requires availability at event time")
    return ContextTable(
        df=table.df,
        pkey_col=table.pkey_col,
        fkey_col_to_pkey_table=table.fkey_col_to_pkey_table,
        time_col=table.time_col,
        available_col=table.time_col
        if source
        else getattr(table, "available_col", None),
        cutoff_boundary="strict",
    )


def _aliases(db: ContextDatabase, entity: str) -> dict[str, str]:
    """Freeze traversal order on the inner database before bounded path search."""

    def signature(name: str) -> tuple:
        table = db.table_dict[name]
        columns = tuple(
            (
                col == table.pkey_col,
                col == table.time_col,
                col in table.fkey_col_to_pkey_table,
                str(dtype),
            )
            for col, dtype in table.df.dtypes.items()
        )
        return name != entity, columns, len(table.df)

    # Read values only for tables indistinguishable by roles, types and size.
    groups: dict[tuple, list[str]] = {}
    for name in db.table_dict:
        groups.setdefault(signature(name), []).append(name)

    def fingerprint(name: str) -> bytes:
        frame = db.table_dict[name].df
        digest = hashlib.sha256()
        for start in range(0, len(frame), 65536):
            rows = pd.util.hash_pandas_object(
                frame.iloc[start : start + 65536], index=False
            )
            digest.update(rows.to_numpy().tobytes())
        return digest.digest()

    ordered = []
    for _, group in sorted(groups.items()):
        if len(group) > 1:
            group.sort(key=lambda name: (fingerprint(name), name))
        ordered.extend(group)
    return {name: f"table_{index:04d}" for index, name in enumerate(ordered)}


def _fields(
    db: ContextDatabase, aliases: dict[str, str], cutoff: pd.Timestamp, protected: set
) -> dict:
    """Replace field spelling in every bounded search by a frozen training rank."""
    mappings = {}
    for name, table in db.table_dict.items():
        df = table.df
        if table.time_col:
            mask = df[table.time_col].lt(cutoff)
            if not mask.all():
                df = df.loc[mask]
        # Use a bounded profile even for very wide source tables. The same
        # fields receive their inner aliases throughout the outer refit.
        sample = df.iloc[:4096]
        groups = {}
        ignore = {table.pkey_col, table.time_col, "index", "__index_level_0__"}
        for key in df:
            if key in ignore or (
                key in protected and key not in table.fkey_col_to_pkey_table
            ):
                continue
            values = sample[key]
            parent = table.fkey_col_to_pkey_table.get(key)
            try:
                distinct = values.nunique()
            except TypeError:
                values = values.astype(str)
                distinct = values.nunique()
            signature = (
                aliases.get(parent, ""),
                -int(distinct > 1),
                -int(values.count()),
                -int(distinct),
                str(df[key].dtype),
                pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes(),
            )
            groups.setdefault(signature, []).append(key)
        ordered = []
        for _, group in sorted(groups.items()):
            if len(group) > 1:
                # Do not resolve non-identical profile ties by alphabet.
                def fingerprint(key: str, source: pd.DataFrame = df) -> bytes:
                    digest = hashlib.sha256()
                    for start in range(0, len(source), 65536):
                        values = source[key].iloc[start : start + 65536]
                        digest.update(
                            pd.util.hash_pandas_object(values, index=False)
                            .to_numpy()
                            .tobytes()
                        )
                    return digest.digest()

                group.sort(key=fingerprint)
            ordered.extend(group)
        mappings[name] = {k: f"field_{i:04d}" for i, k in enumerate(ordered)}
    return mappings


def _database(
    db: ContextDatabase, aliases: dict[str, str], fields: dict | None = None
) -> ContextDatabase:
    """Reuse the inner layout without copying or mutating the source frames."""
    if db.table_dict.keys() != aliases.keys():
        raise ValueError("Inconsistent source tables between splits")
    tables = {}
    for name, alias in aliases.items():
        view = _clocked(db.table_dict[name], source=True)
        keys = view.fkey_col_to_pkey_table
        mapping = {} if fields is None else fields[name]
        view.df = view.df.rename(columns=mapping, copy=False)
        if not view.df.columns.is_unique:
            raise ValueError("Field alias collision")
        view.fkey_col_to_pkey_table = dict(
            sorted(
                (mapping.get(col, col), aliases[parent]) for col, parent in keys.items()
            )
        )
        tables[alias] = view
    return ContextDatabase(tables)


def _aligned_predictions(
    task: PredictionTask, requests: pd.DataFrame, output: Path
) -> np.ndarray:
    """Match every masked request exactly once, preserving the caller's order."""
    keys = [task.entity_key, task.timestamp]
    frame = pd.read_parquet(output / "predictions.parquet")
    expected = pd.MultiIndex.from_frame(requests[keys])
    actual = pd.MultiIndex.from_frame(frame[keys])
    if not expected.is_unique or not actual.is_unique or len(actual) != len(expected):
        raise ValueError("Expected one KurveRSC prediction per unique request")
    positions = actual.get_indexer(expected)
    if (positions < 0).any():
        raise ValueError("KurveRSC prediction keys differ from the masked requests")
    values = frame["prediction"].to_numpy(dtype=float)[positions]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite KurveRSC predictions")
    if task.kind == "classification" and ((values < 0) | (values > 1)).any():
        raise ValueError("KurveRSC probabilities must be in [0, 1]")
    return values


def prepare_inductive_context(context: TaskContext) -> TaskContext:
    """Freeze the training schema and construct the worker's version-2 snapshots.

    Call .export(directory) on the result for the low-level worker CLI or
    for an in-process learner instance. run_inductive_task does both steps.
    """
    task = context.task
    inner_split, outer_split = context.split("inner"), context.split("outer")
    aliases = _aliases(inner_split.db_state, task.entity_table)
    fields = _fields(
        inner_split.db_state,
        aliases,
        inner_split.cutoff,
        {task.target, task.timestamp, task.label_available_at},
    )

    def labels(table: ContextTable) -> ContextTable:
        view = _clocked(table)
        view.fkey_col_to_pkey_table = {task.entity_key: aliases[task.entity_table]}
        return view

    def snapshot(split, *, outer: bool):
        view = SimpleNamespace(
            cutoff=split.cutoff,
            db_state=_database(split.db_state, aliases, fields),
            train_table=labels(split.train_table),
            eval_table=labels(split.eval_table),
        )
        if outer:
            view.val_table = labels(split.val_table)
        return view

    return TaskContext.from_protocol_splits(
        task=replace(task, entity_table=aliases[task.entity_table], name="prediction"),
        inner_split=snapshot(inner_split, outer=False),
        outer_split=snapshot(outer_split, outer=True),
    )


def run_inductive_task(
    context: TaskContext,
    *,
    model_backend: str = DEFAULT_BACKEND,
    seed: int = 0,
    time_limit: float | None = None,
    threads: int = 4,
    memory: str = "20GiB",
) -> np.ndarray:
    """Search, refit and return finite predictions in the original request order.

    Supply a TaskContext built from tables or from caller-censored splits.
    One built-in learner or installed module:factory owns all supervised fits.
    KURVERSC_SCRATCH_DIR and KURVERSC_AUDIT_DIR select existing directories.
    The time limit is in seconds and includes input preparation and cleanup.
    """
    if seed != 0:
        raise ValueError("KurveRSC uses deployment seed 0")
    if not isinstance(model_backend, str) or not model_backend.strip():
        raise ValueError("An explicit learner name or installed factory is required")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    budget = 23 * 3600
    deadline = time.monotonic() + (
        budget if time_limit is None else min(budget, time_limit)
    )

    def remaining() -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("KurveRSC time budget exhausted")
        return seconds

    remaining()
    prepared = prepare_inductive_context(context)
    scratch_root = os.environ.get("KURVERSC_SCRATCH_DIR")
    audit_root = os.environ.get("KURVERSC_AUDIT_DIR")
    with tempfile.TemporaryDirectory(prefix="kurversc-", dir=scratch_root) as scratch:
        manifest = prepared.export(Path(scratch) / "input")
        output = Path(scratch) / "output"
        command = [
            sys.executable,
            "-m",
            "kurversc.inductive",
            "--context",
            str(manifest),
            "--output",
            str(output),
            "--model-backend",
            model_backend,
            "--threads",
            str(threads),
            "--memory",
            memory,
        ]
        # Limit nested thread pools and ignore inherited search overrides.
        env = {k: v for k, v in os.environ.items() if not k.startswith("KURVERSC_")}
        env.pop("PYTHONPATH", None)
        env.update(
            TMPDIR=str(Path(scratch).resolve()),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        try:
            subprocess.run(command, check=True, timeout=remaining(), env=env)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("KurveRSC time budget exhausted") from exc
        values = _aligned_predictions(prepared.task, context.requests, output)
        if audit_root:
            audit = Path(tempfile.mkdtemp(prefix="kurversc-", dir=audit_root))
            for filename in (
                "selection.json",
                "portable-results.json",
                "predictions.parquet",
            ):
                shutil.copyfile(output / filename, audit / filename)
    remaining()
    return values
