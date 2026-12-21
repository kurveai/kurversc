"""Compile cutoff-safe relational reductions once per masked phase.

Supported inputs are version-2 context bundles, single integer keys, an acyclic
foreign-key graph (plus keyed self edges) and static or strictly time-censored sources.
No benchmark names, task names or score references are used.
"""

import json
import tempfile
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from graphreduce.request_graph import DAY as DAY, Relation, RequestGraph, col as col


def schema_for(node, name, path):
    schema = pq.ParquetFile(path).schema_arrow
    meta = {
        k.decode(): json.loads(v)
        for k, v in schema.metadata.items()
        if k
        in {
            b"pkey_col",
            b"fkey_col_to_pkey_table",
            b"time_col",
            b"available_col",
            b"cutoff_boundary",
        }
    }
    time = meta.get("time_col")
    if meta.get("cutoff_boundary") != "strict" or meta.get("available_col") not in {
        None,
        time,
    }:
        raise ValueError(
            "Only strict event clocks with coincident availability are supported"
        )
    pk = meta["pkey_col"]
    parents = meta["fkey_col_to_pkey_table"] or {}
    for key in list(parents) + ([pk] if pk else []):
        if not pa.types.is_integer(schema.field(key).type):
            raise ValueError("Single integer keys required")
    if any(x.startswith("__kr_") for x in schema.names):
        raise ValueError("Reserved name")
    return Relation(node, name, schema, pk, parents, time)


class SharedGraph(RequestGraph):
    """Bind a masked task bundle to the GraphReduce request engine."""

    @property
    def excluded_fields(self):
        t = self.task
        return {
            t.entity_col,
            t.target_col,
            t.time_col,
            getattr(t, "label_available_at", None),
        }

    def __init__(self, source, phase, spill_dir, threads=4, memory="5GiB"):
        self.source, self.phase = source, phase
        if source.manifest["version"] != 2:
            raise ValueError("Protocol snapshots required")
        self.task = source.task
        self.days = self.task.timedelta / pd.Timedelta(days=1)
        self.con = duckdb.connect(
            config={
                "threads": threads,
                "memory_limit": memory,
                "temp_directory": str(spill_dir),
                "max_temp_directory_size": "64GiB",
                "preserve_insertion_order": False,
            }
        )
        self.db = {}
        self.backing = tempfile.TemporaryDirectory(dir=spill_dir.parent)
        self.backed = 0
        self.dense = {}
        self.timings = {}
        self.categorical = []
        self.edges = []
        self.path = source.root / phase
        for i, name in enumerate(source.manifest["tables"]):
            path = self.path / "db" / f"table{i}.parquet"
            self.db[name] = r = schema_for(f"r{i}", name, path)
            self.con.read_parquet(str(path)).create_view(r.node + "_raw")
            # Fit once on the inner source, including when refitting outer rows.
            # A historical replay supplies its own earlier cutoff.
            excluded = {r.pk, r.clock, "index", "__index_level_0__"}
            if len(set(r.schema.names) - excluded) > 4:
                from graphreduce.request_graph import profile_payload

                inner_source = source.root / "inner" / "db" / path.name
                batch = next(
                    pq.ParquetFile(inner_source).iter_batches(
                        batch_size=2048, use_threads=False
                    ),
                    None,
                )
                frame = batch.to_pandas() if batch is not None else pd.DataFrame()
                if r.clock and not frame.empty:
                    frame = frame[
                        frame[r.clock] < pd.Timestamp(source.manifest["inner_cutoff"])
                    ]
                r.field_scores = profile_payload(r, frame)
        self.root = self.db[self.task.entity_table]
        if not self.root.pk or self.days <= 0:
            raise ValueError("A keyed root and positive horizon are required")

    def route_sample(self, limit):
        """Deterministic, label-free requests for fitting the inner route plan."""
        if self.phase != "inner":
            raise ValueError("Use only the inner ledger to profile paths")
        t = self.task
        names = [t.entity_col, t.time_col]
        if t.label_available_at:
            names.append(t.label_available_at)
        ledger = pq.ParquetFile(self.path / "train_table.parquet")
        cutoff = pd.Timestamp(self.source.manifest["inner_cutoff"])
        sample = None
        for batch in ledger.iter_batches(
            columns=names, batch_size=65536, use_threads=False
        ):
            rows = self.source.mature_labels(batch.to_pandas(), cutoff)
            if rows.empty:
                continue
            keys = pd.DataFrame(
                dict(
                    entity=rows[t.entity_col].astype("int64"),
                    cut=rows[t.time_col].astype("datetime64[ns]").astype("int64"),
                )
            )
            keys["priority"] = pd.util.hash_pandas_object(keys, index=False)
            if sample is not None:
                keys = pd.concat([sample, keys], ignore_index=True)
            sample = keys.nsmallest(limit, ["priority", "entity", "cut"])
        if sample is None:
            return pd.DataFrame(columns=["rid", "entity", "cut"])
        return (
            sample[["entity", "cut"]]
            .reset_index(drop=True)
            .rename_axis("rid")
            .reset_index()
        )

    def requests(self):
        t = self.task
        train = pd.read_parquet(self.path / "train_table.parquet")
        if self.phase == "outer":
            train = pd.concat(
                [train, pd.read_parquet(self.path / "val_table.parquet")],
                ignore_index=True,
            )
        test = pd.read_parquet(self.path / "eval_table.parquet")
        if (t.target_col in test) != (self.phase == "inner"):
            raise ValueError("Invalid evaluation schema")
        cutoff = pd.Timestamp(self.source.manifest[self.phase + "_cutoff"])
        if test[t.time_col].lt(cutoff).any():
            raise ValueError("Forecast origin earlier than the protocol snapshot")
        train = self.source.mature_labels(train, cutoff).reset_index(drop=True)
        train[t.target_col] = train[t.target_col].astype(float)
        if train[t.time_col].max() >= cutoff or train[t.target_col].isna().any():
            raise ValueError("Invalid historical labels")
        keys = [t.entity_col, t.time_col]
        routing = pd.concat([train[keys], test[keys]], ignore_index=True)
        if routing.duplicated().any() or routing.isna().any().any():
            raise ValueError("Expected exactly one request per entity and cutoff")
        # No ordinal feature is exposed to the learner.
        q = pd.DataFrame(
            dict(
                rid=np.arange(len(routing)),
                entity=routing[t.entity_col].astype("int64"),
                cut=pd.to_datetime(routing[t.time_col])
                .astype("datetime64[ns]")
                .astype("int64"),
            )
        )
        matured = (
            pd.to_datetime(train[t.label_available_at])
            if t.label_available_at
            else pd.to_datetime(train[t.time_col]) + t.timedelta
        )
        if (matured <= train[t.time_col]).any():
            raise ValueError("Label availability must follow the origin")
        labels = pd.DataFrame(
            dict(
                rid=np.arange(len(train)),
                entity=train[t.entity_col].astype("int64"),
                y=train[t.target_col],
                ready=matured.astype("datetime64[ns]").astype("int64"),
            )
        )
        if self.feature_plan is not None:
            labels["origin"] = q.cut.to_numpy()[: len(train)]
        self.con.register("requests_input", q)
        self.con.register("historical_labels", labels)
        self.sql("CREATE TEMP TABLE q AS SELECT * FROM requests_input")
        self.n = len(q)
        if self.n > 180000:
            self.sql(
                "CREATE TEMP TABLE ordered_q AS SELECT *,row_number() OVER (ORDER BY entity, rid)-1 AS seq FROM q ORDER BY entity,rid"
            )
        return train, test

    def label_features(self):
        extra = self.feature_plan.label_sql() if self.feature_plan else ""
        return self.frame(f"""SELECT q.rid, count(l.y) AS labels_n, avg(l.y) AS labels_avg,
            stddev_pop(l.y) AS labels_sd, arg_max(l.y,l.ready) AS labels_last,
            (q.cut-max(l.ready))/{DAY} AS labels_age,
            (q.cut-max(l.ready) FILTER (WHERE l.y>0))/{DAY} AS labels_positive_age,
            avg(l.y) FILTER (WHERE q.cut-l.ready<{self.days * DAY * 3}) AS labels_recent
            {extra} FROM q LEFT JOIN historical_labels l ON q.entity=l.entity AND l.ready<=q.cut
            GROUP BY q.rid,q.cut""")

    def materialize(self, propagation=None):
        started = perf_counter()
        train, test = self.requests()
        self.build(self.root)
        frames = [self.compact(self.roots()), self.compact(self.label_features())]
        self.timings["root_and_labels"] = perf_counter() - started
        for i, (child, fk, via) in enumerate(self.paths()):
            start = perf_counter()
            name = f"{child.name}.{fk}" + (
                " via " + via[0].name + "." + via[1] if via else ""
            )
            frame = self.compact(self.reduce(child, fk, via))
            frame.columns = [f"p{i}_{k}" for k in frame]
            frames.append(frame)
            self.edges.append(name)
            self.timings[name] = perf_counter() - start
            print(
                self.phase, name, frame.shape, round(self.timings[name], 2), flush=True
            )
        cross = {}
        for i in range(len(self.edges)):
            for j in range(i):
                for k in ("n", "recent", "days", "last"):
                    a, b = f"p{i}_{k}", f"p{j}_{k}"
                    if a in frames[i + 2] and b in frames[j + 2]:
                        cross[f"ratio_{i}_{j}_{k}"] = (frames[i + 2][a] + 0.1) / (
                            frames[j + 2][b] + 0.1
                        )
        if self.n > 180000:
            frames.append(
                self.compact(pd.DataFrame(cross, index=range(self.n), copy=False))
            )
            if propagation is not None:
                frames.extend(propagation.frames(self))
            ordered = [
                k for f in frames for k in f if k not in self.categorical
            ] + self.categorical
            parts = {k: frame[k] for frame in frames for k in frame}
            if len(ordered) != len(parts) or self.n != len(train) + len(test):
                raise ValueError("Invalid feature keys")
            return pd.DataFrame({k: parts[k] for k in ordered}, copy=False), train, test
        frames.append(pd.DataFrame(cross, index=range(self.n)))
        if propagation is not None:
            frames.extend(propagation.frames(self))
        x = pd.concat(frames, axis=1)
        numeric = [c for c in x if c not in self.categorical]
        x = pd.concat(
            [
                x[numeric].astype("float32").replace([np.inf, -np.inf], np.nan),
                x[self.categorical],
            ],
            axis=1,
        )
        if x.columns.has_duplicates or len(x) != len(train) + len(test):
            raise ValueError("Invalid compiled feature matrix")
        return x, train, test
