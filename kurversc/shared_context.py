"""Experimental causal compression of schema-declared shared-object bags.

All eligible foreign-key paths are considered. No response/binary field is
selected, no predictive labels are consumed, and no task type is required.
Each example bag is extracted before its own timestamp. A training-only
TF-IDF/SVD basis makes object identity useful without emitting raw identifiers.
Not enabled by the default staged recipe.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from .signal_challengers import ChallengerUnavailable


def _quote(value):
    return '"' + str(value).replace('"', '""') + '"'


def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


@dataclass(frozen=True)
class SharedContextBudget:
    maximum_depth: int = 4
    maximum_table_occurrences: int = 2
    fit_examples: int = 8192
    query_batch_rows: int = 8192
    vocabulary_size: int = 16384
    dimensions: int = 64
    sparse_pairs: int = 8_000_000
    operation_seconds: float = 900.0


class SharedContextRepresentation:
    """Compress bags reached by owned-event hops followed by FK lookups.

    Path grammar is aggregation* lookup+, allowing self relations but avoiding
    expansion back into unrelated owners after a shared object is reached.
    Every path in that grammar receives equal dictionary capacity. Unavailable
    capacity is recorded, not resolved by choosing a named/rare response role.
    """

    def __init__(self, budget=None):
        self.budget = budget or SharedContextBudget()
        if any(value <= 0 for value in asdict(self.budget).values()):
            raise ValueError("Positive global context budgets required")
        self._con = None

    def _metadata(self, database):
        result = {}
        for file in sorted(Path(database).glob("*.parquet")):
            meta = pq.ParquetFile(file).schema_arrow.metadata or {}

            def get(name):
                return json.loads(meta.get(name.encode(), b"null"))

            result[file.stem] = dict(
                pkey=get("pkey_col"),
                foreign=get("fkey_col_to_pkey_table") or {},
                date=get("time_col"),
                available=get("available_col") or get("available_at"),
                boundary=get("cutoff_boundary") or "strict",
            )
        return result

    def _paths(self):
        adjacency = {name: [] for name in self.metadata_}
        for child, meta in self.metadata_.items():
            for foreign, parent in meta["foreign"].items():
                if parent not in self.metadata_ or not isinstance(
                    self.metadata_[parent]["pkey"], str
                ):
                    continue
                key = self.metadata_[parent]["pkey"]
                token = (child, foreign, parent, key)
                adjacency[parent].append((parent, child, key, foreign, True, token))
                adjacency[child].append((child, parent, foreign, key, False, token))
        result = []

        def visit(node, path, counts, lookup):
            if len(path) == self.budget.maximum_depth:
                return
            for edge in sorted(adjacency[node], key=str):
                if lookup and edge[4]:
                    continue
                if path and edge[5] == path[-1][5] and edge[4] != path[-1][4]:
                    continue
                target = edge[1]
                if counts.get(target, 0) >= self.budget.maximum_table_occurrences:
                    continue
                new = (*path, edge)
                if not edge[4] and isinstance(self.metadata_[target]["pkey"], str):
                    result.append(new)
                visit(
                    target,
                    new,
                    {**counts, target: counts.get(target, 0) + 1},
                    lookup or not edge[4],
                )

        visit(self.root_, (), {self.root_: 1}, False)
        return tuple(result)

    def _connection(self, database):
        if self._con is None:
            Path(self.temporary_).mkdir(parents=True, exist_ok=True)
            self._con = duckdb.connect(
                config=dict(
                    memory_limit="2GiB",
                    threads=1,
                    temp_directory=str(self.temporary_),
                    max_temp_directory_size="20GiB",
                )
            )
            self._con.execute("SET TimeZone='UTC'")
        self.database_ = Path(database)
        self._deadline = time.monotonic() + self.budget.operation_seconds
        return self._con

    def _run(self, sql, consume):
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise ChallengerUnavailable("Shared-context operation budget exhausted")
        expired = threading.Event()

        def interrupt():
            expired.set()
            self._con.interrupt()

        timer = threading.Timer(remaining, interrupt)
        timer.daemon = True
        timer.start()
        try:
            return consume(self._con.execute(sql))
        except duckdb.InterruptException as error:
            raise ChallengerUnavailable(
                "Shared-context operation budget exhausted"
            ) from error
        except duckdb.OutOfMemoryException as error:
            raise ChallengerUnavailable(
                "Shared-context SQL memory/spill capacity exhausted"
            ) from error
        except OSError as error:
            # Arrow wraps an interrupted streaming DuckDB cursor as OSError.
            # Only our own fired deadline may turn that into unavailability;
            # unrelated filesystem/corruption errors must remain visible.
            if not expired.is_set():
                raise
            raise ChallengerUnavailable(
                "Shared-context operation budget exhausted while streaming"
            ) from error
        finally:
            timer.cancel()

    def _source(self, path):
        root = self.metadata_[self.root_]
        sql = f"cooc_queries q JOIN read_parquet({_literal(self.database_ / (self.root_ + '.parquet'))}) n0 ON n0.{_quote(root['pkey'])}=q.entity"
        nodes = [(self.root_, "n0")]
        for i, edge in enumerate(path, 1):
            _, target, left, right, _, _ = edge
            sql += f" JOIN read_parquet({_literal(self.database_ / (target + '.parquet'))}) n{i} ON n{i - 1}.{_quote(left)}=n{i}.{_quote(right)}"
            nodes.append((target, f"n{i}"))
        clauses = []
        for name, alias in nodes:
            meta = self.metadata_[name]
            if meta["date"]:
                op = {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                clauses.append(
                    f"CAST({alias}.{_quote(meta['date'])} AS TIMESTAMP){op}q.cutoff"
                )
            if meta["available"]:
                clauses.append(
                    f"CAST({alias}.{_quote(meta['available'])} AS TIMESTAMP)<=q.cutoff"
                )
        last = path[-1][1]
        key = self.metadata_[last]["pkey"]
        object_id = f"n{len(path)}.{_quote(key)}"
        clauses.append(object_id + " IS NOT NULL")
        if last == self.root_:
            clauses.append(object_id + "<>q.entity")
        return sql, " AND ".join(clauses), f"CAST({object_id} AS VARCHAR)"

    def _query_frame(self, requests, phase_boundary, *, allow_forecast=False):
        if (
            list(requests) != ["entity", "cutoff"]
            or requests.empty
            or requests.isna().any().any()
        ):
            raise ValueError("Complete entity/cutoff requests required")
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        boundary = pd.Timestamp(phase_boundary)
        if allow_forecast:
            # A batch may forecast several future dates from one fixed source
            # snapshot. Never advance source knowledge with the query date.
            frame.cutoff = frame.cutoff.mask(frame.cutoff > boundary, boundary)
        elif frame.cutoff.max() > boundary:
            raise ValueError("Representation fitting exceeds source phase boundary")
        frame["row"] = np.arange(len(frame), dtype=np.int64)
        return frame

    def _matrix(self, queries):
        n = len(queries)
        rows = []
        cols = []
        masses = []
        stored = 0
        totals = np.zeros(n)
        known = np.zeros(n)
        paths = np.zeros(n)
        self._con.register("cooc_queries", queries)
        for path, vocab in zip(self.paths_, self.vocabularies_, strict=True):
            source, where, key = self._source(path)
            if vocab.empty:
                sql = f'SELECT q."row" row_id,-1 column_id,CAST(COUNT(*) AS DOUBLE) mass FROM {source} WHERE {where} GROUP BY q."row"'
            else:
                self._con.register("cooc_vocabulary", vocab)
                sql = (
                    f'WITH bags AS (SELECT q."row" row_id,{key} object_id,COUNT(*) mass FROM {source} WHERE {where} GROUP BY q."row",{key}) '
                    'SELECT b.row_id,COALESCE(v."column",-1) column_id,CAST(SUM(b.mass) AS DOUBLE) mass FROM bags b '
                    'LEFT JOIN cooc_vocabulary v ON b.object_id=v.object_id GROUP BY b.row_id,v."column"'
                )
            seen = np.zeros(n, dtype=bool)

            def consume(cursor):
                nonlocal stored
                for batch in cursor.fetch_record_batch(65536):
                    r = batch.column(0).to_numpy().astype(np.int64)
                    c = batch.column(1).to_numpy().astype(np.int32)
                    value = batch.column(2).to_numpy().astype(np.float32)
                    valid = c >= 0
                    np.add.at(totals, r, value)
                    np.add.at(known, r[valid], value[valid])
                    seen[r] = True
                    stored += int(valid.sum())
                    if stored > self.budget.sparse_pairs:
                        raise ChallengerUnavailable(
                            "Shared-context sparse-pair capacity exhausted"
                        )
                    rows.append(r[valid])
                    cols.append(c[valid])
                    masses.append(value[valid])

            self._run(sql, consume)
            paths += seen
        if rows:
            matrix = sparse.csr_matrix(
                (np.concatenate(masses), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n, self.vocabulary_size_),
                dtype=np.float32,
            )
        else:
            matrix = sparse.csr_matrix((n, self.vocabulary_size_), dtype=np.float32)
        matrix.sort_indices()
        stats = np.column_stack(
            [
                np.log1p(totals),
                np.log1p(matrix.getnnz(axis=1)),
                known / np.maximum(totals, 1),
                paths / max(1, len(self.paths_)),
            ]
        ).astype(np.float32)
        return matrix, stats

    def fit(self, requests, *, database, root, phase_boundary, temporary):
        try:
            return self._fit(
                requests,
                database=database,
                root=root,
                phase_boundary=phase_boundary,
                temporary=temporary,
            )
        finally:
            self.close()

    def _fit(self, requests, *, database, root, phase_boundary, temporary):
        self.metadata_ = self._metadata(database)
        self.root_ = root
        self.temporary_ = Path(temporary)
        if root not in self.metadata_ or not isinstance(
            self.metadata_[root]["pkey"], str
        ):
            raise ChallengerUnavailable("A scalar declared root key is required")
        self.paths_ = self._paths()
        if not self.paths_:
            raise ChallengerUnavailable("No declared shared-object paths")
        frame = self._query_frame(requests, phase_boundary)
        frame = frame.sort_values(["cutoff", "row"], kind="stable").drop_duplicates(
            "entity", keep="last"
        )
        hashed = pd.util.hash_pandas_object(
            frame[["entity", "cutoff"]], index=False
        ).to_numpy()
        order = np.argsort(hashed, kind="stable")[: self.budget.fit_examples]
        frame = frame.iloc[order].reset_index(drop=True)
        frame["row"] = np.arange(len(frame))
        if len(frame) < 3:
            raise ChallengerUnavailable(
                "Insufficient training entities for shared-context compression"
            )
        self._connection(database)
        self._con.register("cooc_queries", frame)
        candidates = []
        for path in self.paths_:
            source, where, key = self._source(path)
            sql = (
                f'SELECT {key} object_id,COUNT(DISTINCT q."row") degree FROM {source} WHERE {where} '
                f'GROUP BY {key} HAVING COUNT(DISTINCT q."row")>=2 ORDER BY degree DESC,object_id LIMIT {self.budget.vocabulary_size}'
            )
            vocab = self._run(sql, lambda cursor: cursor.df())
            candidates.append(vocab)
        active = sum(len(frame) > 0 for frame in candidates)
        if active > self.budget.vocabulary_size:
            raise ChallengerUnavailable(
                "Declared context paths exceed dictionary capacity"
            )
        allocations = np.zeros(len(candidates), dtype=int)
        remaining = self.budget.vocabulary_size
        while remaining:
            eligible = [
                i for i, frame in enumerate(candidates) if allocations[i] < len(frame)
            ]
            if not eligible or remaining < len(eligible):
                break
            share = remaining // len(eligible)
            for i in eligible:
                increment = min(share, len(candidates[i]) - allocations[i])
                allocations[i] += increment
                remaining -= increment
        self.vocabularies_ = []
        offset = 0
        for candidate, allocation in zip(candidates, allocations, strict=True):
            vocab = candidate.iloc[:allocation].copy()
            vocab["column"] = np.arange(offset, offset + len(vocab), dtype=np.int32)
            offset += len(vocab)
            self.vocabularies_.append(vocab[["object_id", "column"]])
        self.vocabulary_size_ = offset
        if offset < 2:
            raise ChallengerUnavailable(
                "No nontrivial training-visible shared contexts"
            )
        matrix, _ = self._matrix(frame)
        self.tfidf_ = TfidfTransformer(sublinear_tf=True).fit(matrix)
        rank = min(self.budget.dimensions, offset - 1, len(frame) - 1)
        self.svd_ = TruncatedSVD(n_components=rank, random_state=0, n_iter=5).fit(
            self.tfidf_.transform(matrix)
        )
        if not np.isfinite(self.svd_.components_).all():
            raise ValueError("Nonfinite shared-context projection")
        self.dimensions_ = rank
        self.audit_ = dict(
            strategy="all_declared_shared_context_paths",
            budget=asdict(self.budget),
            paths=[list(path) for path in self.paths_],
            vocabulary_size=offset,
            fit_entities=len(frame),
            fitting_pairs=matrix.nnz,
            dimensions=rank,
            task_labels_used=False,
            response_fields_used=False,
            raw_identifiers_emitted=False,
            each_source_clock_checked=True,
            fit_phase_boundary=str(phase_boundary),
            path_dictionary_quotas="equal water filling across all training-visible paths; no name/response priority",
        )
        self.close()
        return self

    def transform(self, requests, *, database, phase_boundary):
        current = self._metadata(database)
        if current != self.metadata_:
            raise ValueError("Declared source key/clock schema changed")
        frame = self._query_frame(requests, phase_boundary, allow_forecast=True)
        self._connection(database)
        output = np.zeros((len(frame), self.dimensions_ + 5), dtype=np.float32)
        try:
            for start in range(0, len(frame), self.budget.query_batch_rows):
                batch = frame.iloc[start : start + self.budget.query_batch_rows].copy()
                batch["row"] = np.arange(len(batch))
                matrix, stats = self._matrix(batch)
                z = self.svd_.transform(self.tfidf_.transform(matrix)).astype(
                    np.float32
                )
                norm = np.linalg.norm(z, axis=1)
                z /= np.maximum(norm[:, None], 1e-12)
                output[start : start + len(batch)] = np.column_stack([z, norm, stats])
        finally:
            self.close()
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite shared-context features")
        return pd.DataFrame(
            output,
            columns=[
                *[f"shared_context_{i:02d}" for i in range(self.dimensions_)],
                "shared_context_norm",
                "shared_context_log_mass",
                "shared_context_log_objects",
                "shared_context_known_fraction",
                "shared_context_path_coverage",
            ],
        )

    def close(self):
        if self._con is not None:
            self._con.close()
            self._con = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_con"] = None
        state.pop("_deadline", None)
        return state
