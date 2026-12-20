"""Experimental, label-free numerical context around shared objects.

Every eligible FK path and every numerical payload field is processed. First
aggregate the source interactions of ALL roots by shared object; then subtract
the querying root and compress those object states back to its own grain.
Old associations remain available while peer activity can use the prediction
horizon as a recent window. No response/position/prior role is guessed.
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

from .shared_context import (
    SharedContextBudget,
    SharedContextRepresentation,
    _literal,
    _quote,
)
from .signal_challengers import ChallengerUnavailable


@dataclass(frozen=True)
class SharedNumericBudget:
    maximum_depth: int = 4
    maximum_table_occurrences: int = 2
    operation_seconds: float = 900.0
    maximum_feature_cells: int = 500_000_000


COUNTS = (
    "objects",
    "owned_events",
    "other_events_mean",
    "other_events_sum",
    "peer_coverage",
)
MOMENTS = ("mean", "minimum", "maximum", "weighted_mean", "std")


class SharedNumericContext:
    def __init__(
        self, *, database, root, horizon, temporary, excluded_columns=None, budget=None
    ):
        self.database = Path(database)
        self.root = root
        self.horizon = pd.Timedelta(horizon)
        self.budget = budget or SharedNumericBudget()
        self.temporary = Path(temporary)
        self._con = None
        if self.horizon <= pd.Timedelta(0):
            raise ValueError("A positive prediction horizon is required")
        if any(v <= 0 for v in asdict(self.budget).values()):
            raise ValueError("Positive resource budgets required")
        planner = SharedContextRepresentation(
            SharedContextBudget(
                maximum_depth=self.budget.maximum_depth,
                maximum_table_occurrences=self.budget.maximum_table_occurrences,
            )
        )
        self.metadata = planner._metadata(database)
        planner.metadata_ = self.metadata
        planner.root_ = root
        if root not in self.metadata or not isinstance(
            self.metadata[root]["pkey"], str
        ):
            raise ChallengerUnavailable(
                "A normalized scalar predictive root key is required"
            )
        self.plans = []
        self.columns = []
        excluded_columns = excluded_columns or {}
        for index, path in enumerate(planner._paths()):
            nodes = [root, *[edge[1] for edge in path]]
            owned = max([i for i, edge in enumerate(path, 1) if edge[4]] or [0])
            table = nodes[owned]
            meta = self.metadata[table]
            excluded = {
                meta["pkey"],
                *meta["foreign"],
                meta["date"],
                meta["available"],
                *excluded_columns.get(table, ()),
            }
            schema = pq.ParquetFile(self.database / (table + ".parquet")).schema_arrow
            numeric = sorted(
                field.name
                for field in schema
                if field.name not in excluded
                and (
                    pa.types.is_integer(field.type)
                    or pa.types.is_floating(field.type)
                    or pa.types.is_decimal(field.type)
                    or pa.types.is_boolean(field.type)
                )
            )
            timed = any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            )
            windows = ["all", "recent"] if timed else ["all"]
            prefixes = {
                window: f"object_context_p{index:03d}_{window}" for window in windows
            }
            columns = [
                *[prefixes[w] + "_" + c for w in windows for c in COUNTS],
                *[
                    prefixes[w] + f"_v{j:03d}_{stat}"
                    for w in windows
                    for j in range(len(numeric))
                    for stat in MOMENTS
                ],
            ]
            self.plans.append(
                dict(
                    path=path,
                    nodes=nodes,
                    owned=owned,
                    payload_table=table,
                    numeric=numeric,
                    windows=windows,
                    prefixes=prefixes,
                    columns=columns,
                )
            )
            self.columns.extend(columns)
        if not self.plans:
            raise ChallengerUnavailable("No declared shared-object FK paths")
        self.audit = dict(
            strategy="all_numeric_shared_object_context",
            budget=asdict(self.budget),
            root=root,
            horizon=str(self.horizon),
            plans=self.plans,
            feature_count=len(self.columns),
            target_labels_used=False,
            response_roles_inferred=False,
            all_numeric_columns_considered=True,
            all_eligible_paths_considered=True,
            own_root_excluded=True,
            owned_membership_window="All known history, including for recent peer activity",
            recent_peer_window="One declared prediction horizon; source knowledge never advances beyond phase boundary",
            shrinkage_pseudocounts=None,
            fixed_prediction_mixture=None,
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
        self._deadline = time.monotonic() + self.budget.operation_seconds

    def _run(self, sql, frame=False):
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise ChallengerUnavailable(
                "Shared numeric context operation budget exhausted"
            )
        timer = threading.Timer(remaining, self._con.interrupt)
        timer.daemon = True
        timer.start()
        try:
            cursor = self._con.execute(sql)
            return cursor.df() if frame else None
        except duckdb.InterruptException as error:
            raise ChallengerUnavailable(
                "Shared numeric context operation budget exhausted"
            ) from error
        except duckdb.OutOfMemoryException as error:
            raise ChallengerUnavailable(
                "Shared numeric context memory/spill capacity exhausted"
            ) from error
        finally:
            timer.cancel()

    def _base_sql(self, plan, boundary):
        nodes = plan["nodes"]
        path = plan["path"]
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(boundary)))}"
        root_meta = self.metadata[self.root]
        source = (
            f"read_parquet({_literal(self.database / (self.root + '.parquet'))}) n0"
        )
        for i, edge in enumerate(path, 1):
            _, target, left, right, _, _ = edge
            source += f" JOIN read_parquet({_literal(self.database / (target + '.parquet'))}) n{i} ON n{i - 1}.{_quote(left)}=n{i}.{_quote(right)}"
        predicates = []
        clocks = []
        for index, name in enumerate(nodes):
            meta = self.metadata[name]
            alias = f"n{index}"
            if meta["date"]:
                column = f"CAST({alias}.{_quote(meta['date'])} AS TIMESTAMP)"
                op = {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                predicates.append(column + op + stamp)
                clocks.append(column)
            if meta["available"]:
                column = f"CAST({alias}.{_quote(meta['available'])} AS TIMESTAMP)"
                predicates.append(column + "<=" + stamp)
                if not meta["date"]:
                    clocks.append(column)
        owner = f"n0.{_quote(root_meta['pkey'])}"
        key = f"n{len(path)}.{_quote(self.metadata[nodes[-1]]['pkey'])}"
        predicates.extend([owner + " IS NOT NULL", key + " IS NOT NULL"])
        clock = (
            "GREATEST(" + ",".join(clocks) + ")"
            if clocks
            else "CAST(NULL AS TIMESTAMP)"
        )
        values = []
        for index, column in enumerate(plan["numeric"]):
            value = f"CAST(n{plan['owned']}.{_quote(column)} AS DOUBLE)"
            values.append(
                f"CASE WHEN isfinite({value}) THEN {value} ELSE NULL END AS v{index}"
            )
        fields = [
            owner + " AS __owner",
            key + " AS __object",
            clock + " AS __clock",
            *values,
        ]
        return (
            "SELECT "
            + ",".join(fields)
            + " FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
        )

    def _readout_sql(self, plan, window, cutoff):
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        expressions = ["COUNT(*) AS n"]
        for index, _ in enumerate(plan["numeric"]):
            expressions.extend(
                [
                    f"COUNT(v{index}) AS n{index}",
                    f"SUM(v{index}) AS s{index}",
                    f"SUM(v{index}*v{index}) AS q{index}",
                ]
            )
        aggregate = ",".join(expressions)
        # Only the owner-side reduction is restricted to the request set.
        # Global object statistics always include all authorized source roots.
        requested = "__owner IN (SELECT DISTINCT entity FROM context_queries)"
        ctes = [
            f"own_all AS (SELECT __owner,__object,COUNT(*) AS owned FROM context_base WHERE {requested} GROUP BY __owner,__object)",
            f"global_stats AS (SELECT __object,{aggregate} FROM context_base WHERE {where} GROUP BY __object)",
            f"own_stats AS (SELECT __owner,__object,{aggregate} FROM context_base WHERE {requested} AND {where} GROUP BY __owner,__object)",
        ]
        other = "(COALESCE(g.n,0)-COALESCE(o.n,0))"
        fields = ["a.__owner", "a.owned", other + " AS other_n"]
        for index, _ in enumerate(plan["numeric"]):
            n = f"(COALESCE(g.n{index},0)-COALESCE(o.n{index},0))"
            total = f"(COALESCE(g.s{index},0)-COALESCE(o.s{index},0))"
            square = f"(COALESCE(g.q{index},0)-COALESCE(o.q{index},0))"
            mean = f"({total}/NULLIF({n},0))"
            fields.extend(
                [
                    mean + f" AS mean{index}",
                    f"CASE WHEN {n}>0 THEN SQRT(GREATEST({square}/{n}-{mean}*{mean},0)) ELSE NULL END AS std{index}",
                ]
            )
        ctes.append(
            "moments AS (SELECT "
            + ",".join(fields)
            + " FROM own_all a LEFT JOIN global_stats g USING (__object) "
            "LEFT JOIN own_stats o ON a.__owner=o.__owner AND a.__object=o.__object)"
        )
        prefix = plan["prefixes"][window]
        readouts = [
            f"COUNT(*) AS {_quote(prefix + '_objects')}",
            f"SUM(owned) AS {_quote(prefix + '_owned_events')}",
            f"AVG(other_n) AS {_quote(prefix + '_other_events_mean')}",
            f"SUM(other_n) AS {_quote(prefix + '_other_events_sum')}",
            f"AVG(CASE WHEN other_n>0 THEN 1.0 ELSE 0.0 END) AS {_quote(prefix + '_peer_coverage')}",
        ]
        for index, _ in enumerate(plan["numeric"]):
            alias = prefix + f"_v{index:03d}_"
            readouts.extend(
                [
                    f"AVG(mean{index}) AS {_quote(alias + 'mean')}",
                    f"MIN(mean{index}) AS {_quote(alias + 'minimum')}",
                    f"MAX(mean{index}) AS {_quote(alias + 'maximum')}",
                    f"SUM(owned*mean{index})/NULLIF(SUM(CASE WHEN mean{index} IS NOT NULL THEN owned ELSE 0 END),0) AS {_quote(alias + 'weighted_mean')}",
                    f"AVG(std{index}) AS {_quote(alias + 'std')}",
                ]
            )
        ctes.append(
            "compressed AS (SELECT __owner,"
            + ",".join(readouts)
            + " FROM moments GROUP BY __owner)"
        )
        names = [prefix + "_" + c for c in COUNTS] + [
            prefix + f"_v{j:03d}_" + s
            for j in range(len(plan["numeric"]))
            for s in MOMENTS
        ]
        count_names = {prefix + "_" + c for c in COUNTS}
        selected = [
            (
                f"COALESCE(r.{_quote(name)},0) AS {_quote(name)}"
                if name in count_names
                else f"r.{_quote(name)}"
            )
            for name in names
        ]
        return (
            "WITH "
            + ",".join(ctes)
            + ' SELECT q."row",'
            + ",".join(selected)
            + ' FROM context_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"',
            names,
        )

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Shared numeric context output capacity exhausted"
            )
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        result = pd.DataFrame(
            np.nan, index=frame.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
                query = frame.iloc[positions].copy()
                query["row"] = np.arange(len(query))
                self._con.register("context_queries", query)
                known = min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary))
                for plan in self.plans:
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE context_base AS "
                        + self._base_sql(plan, known)
                    )
                    for window in plan["windows"]:
                        sql, names = self._readout_sql(plan, window, cutoff)
                        values = self._run(sql, frame=True)
                        np.testing.assert_array_equal(
                            values["row"], np.arange(len(query))
                        )
                        result.loc[positions, names] = values[names].to_numpy(
                            dtype=np.float32
                        )
                self._run("DROP TABLE IF EXISTS context_base")
        finally:
            self.close()
        if np.isinf(result.to_numpy()).any():
            raise ValueError("Nonfinite shared numeric context")
        return result

    def close(self):
        if self._con is not None:
            self._con.close()
            self._con = None
