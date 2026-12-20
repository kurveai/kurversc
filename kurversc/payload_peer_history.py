"""Causal peer target encoding for every scalar root descriptor.

Root descriptors can define shared context even when the database has no
separate FK dimension for that value. All scalar columns are considered,
including high-cardinality categories; no text-length/cardinality role rule is
used. Values are grouping keys only. Output consists of peer counts/moments.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .shared_context import SharedContextRepresentation, _literal, _quote
from .signal_challengers import ChallengerUnavailable


@dataclass(frozen=True)
class PayloadPeerBudget:
    operation_seconds: float = 900.0
    maximum_feature_cells: int = 500_000_000


class PayloadPeerHistory:
    """Latest mature targets of OTHER roots sharing each descriptor value.

    The caller supplies numerically encoded binary labels or numeric
    regression outcomes, using its declared target type. No target magnitude
    is used for eligibility, sampling, field selection, or shrinkage.
    """

    def __init__(
        self,
        history,
        *,
        database,
        root,
        entity,
        timestamp,
        target,
        available_at,
        horizon,
        temporary,
        excluded_columns=None,
        budget=None,
    ):
        self.database = Path(database)
        self.root = root
        self.horizon = pd.Timedelta(horizon)
        self.temporary = Path(temporary)
        self.budget = budget or PayloadPeerBudget()
        self._con = None
        if self.horizon <= pd.Timedelta(0) or any(
            v <= 0 for v in asdict(self.budget).values()
        ):
            raise ValueError("Positive horizon and context resource budgets required")
        self.metadata = SharedContextRepresentation()._metadata(database)
        if root not in self.metadata or not isinstance(
            self.metadata[root]["pkey"], str
        ):
            raise ChallengerUnavailable(
                "A normalized scalar predictive root key is required"
            )
        fields = [entity, timestamp, target, available_at]
        if len(set(fields)) != 4 or history[fields].isna().any().any():
            raise ValueError("Complete declared historical target roles required")
        self.history = pd.DataFrame(
            dict(
                entity=history[entity].to_numpy(),
                origin=pd.to_datetime(history[timestamp]).to_numpy(),
                target=history[target].to_numpy(dtype=float),
                ready=pd.to_datetime(history[available_at]).to_numpy(),
            )
        )
        if (
            self.history.duplicated(["entity", "origin"]).any()
            or not np.isfinite(self.history.target).all()
        ):
            raise ValueError(
                "Unique entity/origin rows and finite numeric targets required"
            )
        if (self.history.ready < self.history.origin + self.horizon).any():
            raise ValueError(
                "Historical targets must complete their horizon before availability"
            )
        meta = self.metadata[root]
        excluded = {
            meta["pkey"],
            meta["date"],
            meta["available"],
            *(excluded_columns or ()),
        }
        schema = pq.ParquetFile(self.database / (root + ".parquet")).schema_arrow
        self.fields = sorted(
            field.name
            for field in schema
            if field.name not in excluded
            and (
                pa.types.is_integer(field.type)
                or pa.types.is_floating(field.type)
                or pa.types.is_decimal(field.type)
                or pa.types.is_boolean(field.type)
                or pa.types.is_string(field.type)
                or pa.types.is_large_string(field.type)
                or pa.types.is_date(field.type)
                or pa.types.is_timestamp(field.type)
            )
        )
        if not self.fields:
            raise ChallengerUnavailable("No scalar root descriptors for shared context")
        self.columns = [
            f"payload_peer_c{i:03d}_{stat}"
            for i in range(len(self.fields))
            for stat in ["count", "mean", "std"]
        ]
        self.audit = dict(
            strategy="all_scalar_root_descriptor_mature_peer_targets",
            budget=asdict(self.budget),
            root=root,
            fields=self.fields,
            feature_count=len(self.columns),
            history_source_rows=len(self.history),
            field_cardinality_or_character_length_rules=False,
            all_scalar_fields_considered=True,
            raw_descriptor_values_emitted=False,
            root_identifiers_emitted=False,
            own_root_excluded=True,
            history_sampling=False,
            latest_per_root=True,
            label_origin_boundary="strict",
            label_maturity_boundary="inclusive",
            shrinkage_pseudocounts=None,
            teacher_or_ranker=False,
        )

    def _connection(self):
        if self._con is None:
            self.temporary.mkdir(parents=True, exist_ok=True)
            self._con = duckdb.connect(
                config=dict(
                    memory_limit="2GiB",
                    threads=1,
                    temp_directory=str(self.temporary),
                    max_temp_directory_size="20GiB",
                )
            )
            self._con.execute("SET TimeZone='UTC'")
            self._con.register("descriptor_history", self.history)
        self._deadline = time.monotonic() + self.budget.operation_seconds

    def _run(self, sql, frame=False):
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise ChallengerUnavailable("Payload-peer operation budget exhausted")
        timer = threading.Timer(remaining, self._con.interrupt)
        timer.daemon = True
        timer.start()
        try:
            cursor = self._con.execute(sql)
            return cursor.df() if frame else None
        except duckdb.InterruptException as error:
            raise ChallengerUnavailable(
                "Payload-peer operation budget exhausted"
            ) from error
        except duckdb.OutOfMemoryException as error:
            raise ChallengerUnavailable(
                "Payload-peer memory/spill capacity exhausted"
            ) from error
        finally:
            timer.cancel()

    def _snapshot(self, known):
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(known)))}"
        self._run(
            "CREATE OR REPLACE TEMP TABLE descriptor_latest AS SELECT entity,target FROM ("
            "SELECT *,ROW_NUMBER() OVER (PARTITION BY entity ORDER BY origin DESC,ready DESC) AS rn "
            f"FROM descriptor_history WHERE origin<{stamp} AND ready<={stamp}) WHERE rn=1"
        )
        meta = self.metadata[self.root]
        key = f"r.{_quote(meta['pkey'])}"
        predicates = [
            f"{key} IN (SELECT entity FROM descriptor_latest UNION SELECT entity FROM descriptor_queries)"
        ]
        if meta["date"]:
            op = {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
            predicates.append(f"CAST(r.{_quote(meta['date'])} AS TIMESTAMP){op}{stamp}")
        if meta["available"]:
            predicates.append(
                f"CAST(r.{_quote(meta['available'])} AS TIMESTAMP)<={stamp}"
            )
        payload = [
            f"r.{_quote(column)} AS c{i}" for i, column in enumerate(self.fields)
        ]
        self._run(
            "CREATE OR REPLACE TEMP TABLE descriptor_roots AS SELECT "
            + key
            + " AS entity,"
            + ",".join(payload)
            + f" FROM read_parquet({_literal(self.database / (self.root + '.parquet'))}) r WHERE "
            + " AND ".join(predicates)
        )

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Payload-peer output feature-cell capacity exhausted"
            )
        query = requests.reset_index(drop=True).copy()
        query.cutoff = pd.to_datetime(query.cutoff)
        output = pd.DataFrame(
            np.nan, index=query.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in query.groupby("cutoff", sort=True).indices.items():
                block = query.iloc[positions].copy()
                block["row"] = np.arange(len(block))
                self._con.register("descriptor_queries", block)
                self._snapshot(min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary)))
                for index, _ in enumerate(self.fields):
                    own = "CASE WHEN own.entity IS NULL THEN 0 ELSE 1 END"
                    count = f"(COALESCE(g.n,0)-({own}))"
                    total = "(COALESCE(g.total,0)-COALESCE(own.target,0))"
                    square = "(COALESCE(g.square,0)-COALESCE(own.target*own.target,0))"
                    mean = f"({total}/NULLIF({count},0))"
                    sql = (
                        f"WITH peer_groups AS (SELECT r.c{index} AS value,COUNT(*) AS n,SUM(h.target) AS total,SUM(h.target*h.target) AS square "
                        "FROM descriptor_latest h JOIN descriptor_roots r USING(entity) GROUP BY value) "
                        f'SELECT q."row",CASE WHEN r.entity IS NOT NULL THEN {count} ELSE 0 END AS n,'
                        f"CASE WHEN r.entity IS NOT NULL AND {count}>0 THEN {mean} ELSE NULL END AS mean,"
                        f"CASE WHEN r.entity IS NOT NULL AND {count}>0 THEN SQRT(GREATEST({square}/{count}-{mean}*{mean},0)) ELSE NULL END AS std "
                        "FROM descriptor_queries q LEFT JOIN descriptor_roots r ON q.entity=r.entity "
                        "LEFT JOIN descriptor_latest own ON own.entity=q.entity "
                        f'LEFT JOIN peer_groups g ON r.c{index} IS NOT DISTINCT FROM g.value ORDER BY q."row"'
                    )
                    values = self._run(sql, frame=True)
                    np.testing.assert_array_equal(values["row"], np.arange(len(block)))
                    output.loc[positions, self.columns[3 * index : 3 * (index + 1)]] = (
                        values[["n", "mean", "std"]].to_numpy(dtype=np.float32)
                    )
        finally:
            self.close()
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite payload-peer moments")
        return output

    def close(self):
        if self._con is not None:
            self._con.close()
            self._con = None
