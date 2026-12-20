"""Compile cutoff-safe relational reductions once per masked phase.

Supported inputs are version-2 context bundles, single integer keys, an acyclic
foreign-key graph (plus keyed self edges) and static or strictly time-censored sources.
No benchmark names, task names or score references are used.
"""

from dataclasses import dataclass
import json
import tempfile
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DAY = 86_400_000_000_000
EARLIEST = -9223372036854775807


def col(name):
    return '"' + name.replace('"', '""') + '"'


@dataclass
class Relation:
    node: str
    name: str
    schema: pa.Schema
    pk: str | None
    parents: dict
    clock: str | None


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


class SharedGraph:
    feature_plan = None
    # Relationship reductions are independent for each request. Limit the
    # working set of exact distinct and window operations, retaining all rows.
    request_batch_size = 40_000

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
        self.root = self.db[self.task.entity_table]
        if not self.root.pk or self.days <= 0:
            raise ValueError("A keyed root and positive horizon are required")

    def sql(self, query):
        return self.con.execute(query)

    def build(self, r, stack=()):
        # Propagate the latest required ancestor clock. Null references are legal.
        # This also removes dangling keys, even through multiple levels.
        if r.name in self.dense:
            return
        if r.name in stack:
            raise ValueError("Cyclic schemas are not supported in this prototype")
        clocks = [f"epoch_ns(x.{col(r.clock)})" if r.clock else str(EARLIEST)]
        conditions = [f"x.{col(r.clock)} IS NOT NULL"] if r.clock else []
        joins = []
        self_parent = None
        for i, (fk, parent) in enumerate(r.parents.items()):
            if parent == r.name:
                if self_parent is not None or not r.pk:
                    raise ValueError("Expected one keyed self relationship")
                self_parent = fk
                continue
            p = self.db[parent]
            if not p.pk:
                raise ValueError("Parent key missing")
            self.build(p, (*stack, r.name))
            key = f"x.{col(fk)}"
            if self.dense[p.name] is not None:
                lo, hi = self.dense[p.name]
                conditions.append(f"({key} IS NULL OR {key} BETWEEN {lo} AND {hi})")
            else:
                joins.append(f"LEFT JOIN {p.node}_keys p{i} ON {key}=p{i}.k")
                conditions.append(f"({key} IS NULL OR p{i}.k IS NOT NULL)")
                clocks.append(f"coalesce(p{i}.ready, {EARLIEST})")
        time_expr = (
            "greatest(" + ", ".join(clocks) + ")" if len(clocks) > 1 else clocks[0]
        )
        where = " AND ".join(conditions) or "TRUE"
        stmt = f"SELECT x.*, {time_expr} AS __kr_ready FROM {r.node}_raw x {' '.join(joins)} WHERE {where}"
        if self_parent:
            # Every ancestor in the self relationship must exist at the cutoff.
            pk = col(r.pk)
            fk = col(self_parent)
            self.sql(f"CREATE VIEW {r.node}_unlinked AS {stmt}")
            self.sql(f"""CREATE TEMP TABLE {r.node}_linked AS
                WITH RECURSIVE parents(k,ready) AS (
                    SELECT {pk},__kr_ready FROM {r.node}_unlinked WHERE {fk} IS NULL
                    UNION ALL SELECT c.{pk}, greatest(c.__kr_ready,p.ready)
                    FROM {r.node}_unlinked c JOIN parents p ON c.{fk}=p.k
                ) SELECT * FROM parents""")
            self.sql(f"""CREATE VIEW {r.node} AS SELECT c.* EXCLUDE (__kr_ready), p.ready AS __kr_ready
                    FROM {r.node}_unlinked c JOIN {r.node}_linked p ON c.{pk}=p.k""")
        else:
            self.sql(f"CREATE VIEW {r.node} AS {stmt}")
        self.dense[r.name] = None
        if r.pk:
            primary = col(r.pk)
            self.sql(
                f"CREATE TEMP TABLE {r.node}_keys AS SELECT {primary} AS k, __kr_ready AS ready FROM {r.node}"
            )
            n, distinct, lo, hi, latest = self.sql(
                f"SELECT count(*), count(distinct k), min(k), max(k), max(ready) FROM {r.node}_keys"
            ).fetchone()
            if n != distinct:
                raise ValueError("Non-unique primary key")
            if n and hi - lo + 1 == n and latest == EARLIEST:
                self.dense[r.name] = lo, hi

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

    def compact(self, frame):
        if self.n <= 180000:
            return frame
        # One column-major on-disk block per relationship, no global
        # concatenation of all numeric arrays and no estimator subsampling.
        self.backed += 1
        columns = [c for c in frame if c not in self.categorical]
        if not columns:
            return frame
        matrix = np.memmap(
            f"{self.backing.name}/part-{self.backed}",
            mode="w+",
            dtype="float32",
            shape=(len(frame), len(columns)),
            order="F",
        )
        for i, k in enumerate(columns):
            matrix[:, i] = frame[k].to_numpy(dtype="float32", na_value=np.nan)
            matrix[~np.isfinite(matrix[:, i]), i] = np.nan
        matrix.flush()
        values = {key: matrix[:, i] for i, key in enumerate(columns)}
        for k in self.categorical:
            if k in frame:
                values[k] = frame[k]
        return pd.DataFrame(values, copy=False)

    def frame(self, query):
        # Only the edge aggregates partitioned by rid can be chunked. Root and
        # historical-label queries retain the full original request table.
        marker = "JOIN q ON q.entity="
        if self.n > 180000 and marker in query:
            # Each request belongs to one entity-sorted chunk. Process the
            # narrow materialized payload and restore input ordering by rid.
            values = None
            seen = np.zeros(self.n, dtype=bool)
            for start in range(0, self.n, self.request_batch_size):
                stop = start + self.request_batch_size
                limited = f"JOIN (SELECT * FROM ordered_q WHERE seq>={start} AND seq<{stop}) q ON q.entity="
                part = (
                    self.sql(query.replace(marker, limited)).fetchdf().set_index("rid")
                )
                ids = part.index.to_numpy()
                if not part.index.is_unique or seen[ids].any():
                    raise ValueError("Duplicate features")
                seen[ids] = True
                if values is None:
                    values = {k: np.full(self.n, np.nan, dtype="float64") for k in part}
                for k in part:
                    values[k][ids] = part[k].to_numpy(dtype="float64", na_value=np.nan)
            return pd.DataFrame(values, copy=False)
        if marker in query and self.n > self.request_batch_size:
            chunks = []
            for start in range(0, self.n, self.request_batch_size):
                stop = start + self.request_batch_size
                limited = f"JOIN (SELECT * FROM q WHERE rid>={start} AND rid<{stop}) q ON q.entity="
                chunks.append(self.sql(query.replace(marker, limited)).fetchdf())
            frame = pd.concat(chunks, ignore_index=True).set_index("rid")
        else:
            frame = self.sql(query).fetchdf().set_index("rid")
        if not frame.index.is_unique:
            raise ValueError("Duplicate features")
        return frame.reindex(range(self.n))

    def roots(self):
        r = self.root
        values = []
        for field in r.schema:
            name = field.name
            if name in (r.pk, "index", "__index_level_0__"):
                continue
            value = "a." + col(name)
            if name == r.clock:
                values.append(f"(q.cut-epoch_ns({value}))/{DAY} AS tenure")
            elif (
                name in r.parents
                or pa.types.is_integer(field.type)
                or pa.types.is_floating(field.type)
            ):
                values.append(f"cast({value} as double) AS root_{len(values)}")
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                values.append(f"length({value}) AS root_len_{len(values)}")
                values.append(
                    f"length(trim({value}))-length(replace(trim({value}),' ','')) AS root_words_{len(values)}"
                )
                key = f"root_cat_{len(values)}"
                self.categorical.append(key)
                values.append(
                    f"coalesce(CASE WHEN length({value})<=24 THEN {value} END, '_') AS {key}"
                )
        values.append("count(*) OVER (PARTITION BY q.rid) AS __check")
        result = self.frame(
            f"SELECT q.rid, {', '.join(values)} FROM q LEFT JOIN {r.node} a "
            f"ON a.{col(r.pk)}=q.entity AND a.__kr_ready < q.cut"
        )
        if not result.pop("__check").eq(1).all():
            raise ValueError("Invalid root coverage")
        return result

    def label_features(self):
        extra = self.feature_plan.label_sql() if self.feature_plan else ""
        return self.frame(f"""SELECT q.rid, count(l.y) AS labels_n, avg(l.y) AS labels_avg,
            stddev_pop(l.y) AS labels_sd, arg_max(l.y,l.ready) AS labels_last,
            (q.cut-max(l.ready))/{DAY} AS labels_age,
            (q.cut-max(l.ready) FILTER (WHERE l.y>0))/{DAY} AS labels_positive_age,
            avg(l.y) FILTER (WHERE q.cut-l.ready<{self.days * DAY * 3}) AS labels_recent
            {extra} FROM q LEFT JOIN historical_labels l ON q.entity=l.entity AND l.ready<=q.cut
            GROUP BY q.rid,q.cut""")

    def paths(self):
        for node in self.db.values():
            for fk, parent in node.parents.items():
                if parent != self.root.name:
                    continue
                yield node, fk, None
                if not node.pk or not node.clock:
                    continue
                for child in self.db.values():
                    if not child.clock:
                        continue
                    for cfk, cp in child.parents.items():
                        if cp == node.name:
                            yield child, cfk, (node, fk)

    @staticmethod
    def direct_payload(child, fk):
        return [
            f
            for f in child.schema
            if f.name not in (child.pk, fk, child.clock, "index", "__index_level_0__")
        ][:8]

    def reduce(self, child, fk, via):
        self.build(child)
        entity = f"a.{col(fk)}"
        rel = child.node + " a"
        if via is not None:
            middle, parent_fk = via
            rel += f" JOIN {middle.node} m ON {entity}=m.{col(middle.pk)}"
            entity = f"m.{col(parent_fk)}"
        source = ["q.rid AS rid"]
        aggs = {"n": "count(*)"}
        if child.clock:
            source.append(f"(q.cut-epoch_ns(a.{col(child.clock)}))/{DAY} AS age")
            aggs.update(
                last="min(age)",
                first="max(age)",
                span="max(age)-min(age)",
                age_avg="avg(age)",
                # Merging parallel variance states can assign different tiny
                # positive spreads to groups of identical timestamps. Keep
                # true zero exact without clipping any nonconstant groups.
                age_sd="CASE WHEN min(age)=max(age) THEN 0.0 ELSE stddev_pop(age) END",
                days="count(distinct floor(age))",
                hours="count(distinct floor(age*24))",
                times="count(distinct age)",
                decay=f"sum(exp(-age/{self.days}))",
                active="count(distinct floor(age*4))",
                night="avg((age-floor(age)<0.25)::int)",
            )
            for j, window in enumerate(
                sorted(
                    {1 / 24, 6 / 24, 0.5, 1, 2, self.days, 2 * self.days, 4 * self.days}
                )
            ):
                aggs[f"w{j}"] = f"count(*) FILTER (WHERE age<={window})"
            aggs["prev"] = (
                f"count(*) FILTER (WHERE age>{self.days} AND age<={2 * self.days})"
            )
            aggs["recent"] = f"count(*) FILTER (WHERE age<={self.days})"
        if child.clock:
            for n, f in enumerate(self.direct_payload(child, fk)):
                name = f.name
                val, key = "a." + col(name), f"v{n}"
                if name in child.parents:
                    source.append(f"{val} AS {key}")
                    aggs[key + "_uniq"] = f"count(distinct {key})"
                    aggs[key + "_active"] = (
                        f"count(distinct {key}) FILTER (WHERE age<={self.days})"
                    )
                    continue
                if pa.types.is_string(f.type) or pa.types.is_large_string(f.type):
                    source.append(f"length({val}) AS {key}")
                    source.append(f"hash({val}) AS h{n}")
                    aggs[key + "_uniq"] = f"count(distinct h{n})"
                elif (
                    pa.types.is_integer(f.type)
                    or pa.types.is_floating(f.type)
                    or pa.types.is_boolean(f.type)
                ):
                    source.append(f"cast({val} as double) AS {key}")
                else:
                    continue
                for func in ("avg", "max", "min", "stddev_pop", "sum", "count"):
                    aggs[f"{key}_{func}"] = f"{func}({key})"
                aggs[key + "_pos"] = f"count(*) FILTER (WHERE {key}>0)"
                aggs[key + "_age"] = f"min(age) FILTER (WHERE {key}>0)"
                aggs[key + "_latest"] = f"avg({key}) FILTER (WHERE age<=1)"
                aggs[key + "_mean"] = f"avg({key}) FILTER (WHERE age<={self.days})"
                aggs[key + "_sum_recent"] = (
                    f"sum({key}) FILTER (WHERE age<={self.days})"
                )
                aggs[key + "_wmean"] = (
                    f"sum({key}*exp(-age/{self.days}))/nullif(sum(exp(-age/{self.days})) FILTER (WHERE {key} IS NOT NULL),0)"
                )
        if self.feature_plan:
            self.feature_plan.direct_sql(len(self.edges), source, aggs)
        pieces = [f"{v} AS {col(k)}" for k, v in aggs.items()]
        if self.n > 180000 and child.clock:
            # Read and compress text to lengths and hashes once for all cutoffs.
            extra = "".join(", " + s for s in source[2:])
            self.sql(f"""CREATE TEMP TABLE edge AS SELECT {entity} AS __identity,
                     a.__kr_ready, epoch_ns(a.{col(child.clock)}) AS __event {extra}
                     FROM {rel} WHERE {entity} IS NOT NULL ORDER BY __identity""")
            try:
                df = self.frame(f"""SELECT q.rid,{", ".join(pieces)} FROM
                    (SELECT q.rid,(q.cut-a.__event)/{DAY} AS age, a.* FROM edge a
                    JOIN q ON q.entity=a.__identity AND a.__kr_ready<q.cut) q GROUP BY q.rid""")
            finally:
                self.sql("DROP TABLE edge")
        else:
            df = self.frame(f"""SELECT rid, {", ".join(pieces)} FROM (
              SELECT {", ".join(source)} FROM {rel}
              JOIN q ON q.entity={entity} AND a.__kr_ready<q.cut
              ) matched GROUP BY rid""")
        df["n"] = df.n.fillna(0)
        if child.clock:
            ratios = {}
            for k in list(df):
                if k.endswith(("_uniq", "_active", "_pos", "_count")) or k in (
                    "recent",
                    "prev",
                    "days",
                    "hours",
                    "times",
                    "active",
                ):
                    ratios[k + "_rate"] = df[k] / df.n.clip(lower=1)
            for k in ("days", "hours", "times", "active", "span"):
                ratios["per_" + k] = df.n / df[k].clip(lower=1)
            ratios["growth"] = (df["recent"] + 1) / (df.prev + 1)
            ratios["last_vs_gap"] = df["last"] * df.times / (df.span + 0.01)
            df = pd.concat([df, pd.DataFrame(ratios)], axis=1)
        if via and self.feature_plan:
            ages = self.feature_plan.parent_ages(
                self, len(self.edges), rel, entity, fk, child
            )
            if ages is not None:
                df = pd.concat([df, ages], axis=1)
        return df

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
