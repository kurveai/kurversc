"""Point-in-time numeric states before intermediate relational reduction.

All aggregation-only FK paths and all numeric payload fields are considered.
Raw rows retain their clocks until the final root reduction, so a mean of
child means cannot replace the event-level mean or erase its recent state.
This is an experimental implementation of existing temporal/state algebra.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .shared_context import SharedContextRepresentation, _literal, _quote
from .shared_numeric_context import SharedNumericContext
from .signal_challengers import ChallengerUnavailable


@dataclass(frozen=True)
class PathTemporalBudget:
    maximum_depth: int = 4
    maximum_table_occurrences: int = 2
    operation_seconds: float = 900.0
    maximum_feature_cells: int = 500_000_000


TIMES = ("events", "first_age", "last_age", "span")
STATES = (
    "observed",
    "sum",
    "mean",
    "minimum",
    "maximum",
    "std",
    "latest_mean",
    "nonzero_last_age",
    "value_age_covariance",
)


class PathTemporalContext(SharedNumericContext):
    """Unsampled event-level moments on every owned, clocked relational path."""

    def __init__(
        self, *, database, root, horizon, temporary, excluded_columns=None, budget=None
    ):
        self.database = Path(database)
        self.root = root
        self.horizon = pd.Timedelta(horizon)
        self.budget = budget or PathTemporalBudget()
        self.temporary = Path(temporary)
        self._con = None
        if self.horizon <= pd.Timedelta(0) or any(
            v <= 0 for v in asdict(self.budget).values()
        ):
            raise ValueError("Positive horizon and path resource budgets required")
        self.metadata = SharedContextRepresentation()._metadata(database)
        if root not in self.metadata or not isinstance(
            self.metadata[root]["pkey"], str
        ):
            raise ChallengerUnavailable(
                "A normalized scalar predictive root key is required"
            )
        self.plans = []
        self.columns = []
        excluded_columns = excluded_columns or {}
        adjacency = {name: [] for name in self.metadata}
        for child, meta in self.metadata.items():
            for foreign, parent in meta["foreign"].items():
                if parent in self.metadata and isinstance(
                    self.metadata[parent]["pkey"], str
                ):
                    adjacency[parent].append(
                        (parent, child, self.metadata[parent]["pkey"], foreign)
                    )
        paths = []

        def visit(node, path, counts):
            if len(path) == self.budget.maximum_depth:
                return
            for edge in sorted(adjacency[node]):
                target = edge[1]
                if counts.get(target, 0) >= self.budget.maximum_table_occurrences:
                    continue
                candidate = (*path, edge)
                paths.append(candidate)
                visit(target, candidate, {**counts, target: counts.get(target, 0) + 1})

        visit(root, (), {root: 1})
        for path in [(), *paths]:
            nodes = [root, *[edge[1] for edge in path]]
            table = nodes[-1]
            meta = self.metadata[table]
            if not any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            ):
                continue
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
            prefix = f"path_temporal_p{len(self.plans):03d}"
            columns = [
                *[
                    prefix + "_" + w + "_" + stat
                    for w in ["all", "recent"]
                    for stat in TIMES
                ],
                *[
                    prefix + "_" + w + f"_v{i:03d}_" + stat
                    for w in ["all", "recent"]
                    for i in range(len(numeric))
                    for stat in STATES
                ],
            ]
            self.plans.append(
                dict(
                    path=path,
                    nodes=nodes,
                    numeric=numeric,
                    prefix=prefix,
                    columns=columns,
                )
            )
            self.columns.extend(columns)
        if not self.plans:
            raise ChallengerUnavailable("No clocked owned FK paths")
        self.audit = dict(
            strategy="raw_path_temporal_numeric_state",
            budget=asdict(self.budget),
            root=root,
            horizon=str(self.horizon),
            plans=self.plans,
            feature_count=len(self.columns),
            all_eligible_paths_considered=True,
            all_numeric_fields_considered=True,
            source_sampling=False,
            target_labels_used=False,
            response_roles_inferred=False,
            windows=["all_known_history", "one_declared_prediction_horizon"],
            intermediate_numeric_reduction=False,
            latest_timestamp_ties="mean_of_all_values_at_latest_event_time",
            raw_routing_identifiers_emitted=False,
            age_unit="declared_prediction_horizon",
        )

    def _base_sql(self, plan, boundary):
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(boundary)))}"
        source = (
            f"read_parquet({_literal(self.database / (self.root + '.parquet'))}) n0"
        )
        for index, (_, target, left, right) in enumerate(plan["path"], 1):
            source += f" JOIN read_parquet({_literal(self.database / (target + '.parquet'))}) n{index} ON n{index - 1}.{_quote(left)}=n{index}.{_quote(right)}"
        owner = "n0." + _quote(self.metadata[self.root]["pkey"])
        predicates = [owner + " IN (SELECT DISTINCT entity FROM path_queries)"]
        clocks = []
        for index, name in enumerate(plan["nodes"]):
            meta = self.metadata[name]
            if meta["date"]:
                value = f"CAST(n{index}.{_quote(meta['date'])} AS TIMESTAMP)"
                predicates.append(
                    value
                    + {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                    + stamp
                )
                clocks.append(value)
            if meta["available"]:
                value = f"CAST(n{index}.{_quote(meta['available'])} AS TIMESTAMP)"
                predicates.append(value + "<=" + stamp)
                if not meta["date"]:
                    clocks.append(value)
        clock = "GREATEST(" + ",".join(clocks) + ")"
        fields = [owner + " AS __owner", clock + " AS __clock"]
        for index, column in enumerate(plan["numeric"]):
            value = f"CAST(n{len(plan['path'])}.{_quote(column)} AS DOUBLE)"
            fields.append(
                f"CASE WHEN isfinite({value}) THEN {value} ELSE NULL END AS v{index}"
            )
        return (
            "SELECT "
            + ",".join(fields)
            + " FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
        )

    def _readout(self, plan, window, cutoff):
        clock = f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff)))}"
        seconds = self.horizon.total_seconds()
        age = f"(EPOCH({clock}-__clock)/{seconds!r})"
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        fields = [
            "COUNT(*)",
            "MAX(" + age + ")",
            "MIN(" + age + ")",
            "EPOCH(MAX(__clock)-MIN(__clock))/" + repr(seconds),
        ]
        names = [plan["prefix"] + "_" + window + "_" + stat for stat in TIMES]
        for index, _ in enumerate(plan["numeric"]):
            value = f"v{index}"
            fields.extend(
                [
                    f"COUNT({value})",
                    f"SUM({value})",
                    f"AVG({value})",
                    f"MIN({value})",
                    f"MAX({value})",
                    f"STDDEV_POP({value})",
                    f"AVG({value}) FILTER(WHERE __clock=__latest)",
                    f"MIN({age}) FILTER(WHERE {value}<>0)",
                    f"COVAR_POP({value},{age})",
                ]
            )
            names.extend(
                plan["prefix"] + "_" + window + f"_v{index:03d}_" + stat
                for stat in STATES
            )
        fields = [
            expression + " AS " + _quote(name)
            for name, expression in zip(names, fields, strict=True)
        ]
        counts = {
            names[0],
            *[
                plan["prefix"] + "_" + window + f"_v{i:03d}_observed"
                for i in range(len(plan["numeric"]))
            ],
        }
        selected = [
            f"COALESCE(r.{_quote(name)},0) AS {_quote(name)}"
            if name in counts
            else "r." + _quote(name)
            for name in names
        ]
        sql = (
            "WITH visible AS (SELECT *,MAX(__clock) OVER(PARTITION BY __owner) AS __latest FROM path_base WHERE "
            + where
            + "),"
            "compressed AS (SELECT __owner,"
            + ",".join(fields)
            + " FROM visible GROUP BY __owner) "
            'SELECT q."row",'
            + ",".join(selected)
            + ' FROM path_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return sql, names

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Path-temporal output feature-cell capacity exhausted"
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
                self._con.register("path_queries", block)
                for plan in self.plans:
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE path_base AS "
                        + self._base_sql(
                            plan,
                            min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary)),
                        )
                    )
                    for window in ["all", "recent"]:
                        sql, names = self._readout(plan, window, cutoff)
                        values = self._run(sql, frame=True)
                        np.testing.assert_array_equal(
                            values["row"], np.arange(len(block))
                        )
                        output.loc[positions, names] = values[names].to_numpy(
                            dtype=np.float32
                        )
                    self._run("DROP TABLE path_base")
        finally:
            self.close()
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite path-temporal state")
        return output
