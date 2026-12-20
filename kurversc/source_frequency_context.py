"""Causal frequency annotation before ordinary relational reduction.

Every non-key scalar payload on every eligible declared path is processed.
Its source-value frequency is computed over the entire authorized population,
independently of the requested entities. No category vocabulary, business role,
text heuristic, target label, pseudocount or learned auxiliary model is used.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .calendar_temporal import utc_stamp
from .path_temporal_context import PathTemporalBudget, PathTemporalContext
from .shared_context import SharedContextRepresentation, _literal, _quote
from .signal_challengers import ChallengerUnavailable


STATISTICS = (
    "distinct",
    "entropy",
    "mean_surprisal",
    "max_surprisal",
    "latest_surprisal",
)


class SourceFrequencyContext(PathTemporalContext):
    def __init__(
        self,
        *,
        database,
        root,
        horizon,
        temporary,
        excluded_columns=None,
        budget=None,
        maximum_output_columns=10_000,
    ):
        self.database, self.root = Path(database), root
        self.horizon, self.temporary = pd.Timedelta(horizon), Path(temporary)
        self.budget, self._con = budget or PathTemporalBudget(), None
        if self.horizon <= pd.Timedelta(0) or any(
            value <= 0 for value in asdict(self.budget).values()
        ):
            raise ValueError("Positive horizon and resource budgets required")
        self.metadata = SharedContextRepresentation()._metadata(database)
        if root not in self.metadata or not isinstance(
            self.metadata[root]["pkey"], str
        ):
            raise ChallengerUnavailable(
                "A normalized scalar predictive root key is required"
            )
        resolver = SharedContextRepresentation()
        resolver.metadata_, resolver.root_, resolver.budget = (
            self.metadata,
            self.root,
            self.budget,
        )
        candidates = {(): ()}
        for path in resolver._paths():
            for length in range(1, len(path) + 1):
                prefix = tuple(tuple(edge[:4]) for edge in path[:length])
                candidates[prefix] = prefix
        adjacency = {name: [] for name in self.metadata}
        for child, meta in self.metadata.items():
            for foreign, parent in meta["foreign"].items():
                if parent in self.metadata and isinstance(
                    self.metadata[parent]["pkey"], str
                ):
                    adjacency[parent].append(
                        (parent, child, self.metadata[parent]["pkey"], foreign)
                    )

        def visit(node, path, counts):
            if len(path) == self.budget.maximum_depth:
                return
            for edge in sorted(adjacency[node]):
                target = edge[1]
                if counts.get(target, 0) >= self.budget.maximum_table_occurrences:
                    continue
                candidate = (*path, edge)
                candidates[candidate] = candidate
                visit(target, candidate, {**counts, target: counts.get(target, 0) + 1})

        visit(root, (), {root: 1})
        excluded = excluded_columns or {}
        self.plans, self.columns = [], []
        for path in sorted(candidates.values(), key=str):
            nodes = [self.root, *[edge[1] for edge in path]]
            table = nodes[-1]
            meta = self.metadata[table]
            forbidden = {
                meta["pkey"],
                *meta["foreign"],
                meta["date"],
                meta["available"],
                *excluded.get(table, ()),
            }
            schema = pq.ParquetFile(self.database / (table + ".parquet")).schema_arrow
            payload, floating = [], []
            for field in sorted(schema, key=lambda field: field.name):
                scalar = (
                    pa.types.is_string(field.type)
                    or pa.types.is_large_string(field.type)
                    or pa.types.is_integer(field.type)
                    or pa.types.is_floating(field.type)
                    or pa.types.is_decimal(field.type)
                    or pa.types.is_boolean(field.type)
                    or (
                        pa.types.is_dictionary(field.type)
                        and pa.types.is_string(field.type.value_type)
                    )
                )
                if field.name in forbidden or not scalar:
                    continue
                payload.append(field.name)
                floating.append(pa.types.is_floating(field.type))
            if not payload:
                continue
            timed = any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            )
            windows = ["all", "recent"] if timed else ["all"]
            prefix = f"source_frequency_p{len(self.plans):03d}"
            columns = [
                f"{prefix}_{window}_v{index:03d}_{statistic}"
                for window in windows
                for index in range(len(payload))
                for statistic in STATISTICS
            ]
            self.plans.append(
                dict(
                    path=path,
                    nodes=nodes,
                    payload=payload,
                    floating=floating,
                    windows=windows,
                    prefix=prefix,
                    columns=columns,
                )
            )
            self.columns.extend(columns)
        if not self.plans:
            raise ChallengerUnavailable("No scalar payload on a declared path")
        if maximum_output_columns < 1:
            raise ValueError("A positive global column capacity is required")
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "All source-frequency payloads exceed the global column capacity"
            )
        self.audit = dict(
            strategy="causal_source_value_frequency",
            budget=asdict(self.budget),
            plans=self.plans,
            feature_count=len(self.columns),
            all_scalar_payloads=True,
            all_eligible_paths=True,
            statistics=STATISTICS,
            source_labels_used=False,
            source_sampling=False,
            category_vocabulary=False,
            cardinality_or_text_gate=False,
            semantic_roles_inferred=False,
            smoothing=None,
            frequency_population="All authorized path rows",
            query_batch_independent=True,
            value_identity="Native scalar equality; no float conversion of integer keys/values",
            information_unit="Natural logarithm",
            windows="All known history and one prediction horizon",
            null_payload="Not a categorical value; no observed payload gives zero distinct/entropy and missing surprisal",
        )

    def _base_sql(self, plan, boundary):
        stamp = "TIMESTAMP " + _literal(str(utc_stamp(boundary).tz_convert(None)))
        source = (
            f"read_parquet({_literal(self.database / (self.root + '.parquet'))}) n0"
        )
        for index, (_, target, left, right) in enumerate(plan["path"], 1):
            source += (
                f" JOIN read_parquet({_literal(self.database / (target + '.parquet'))}) n{index}"
                f" ON n{index - 1}.{_quote(left)}=n{index}.{_quote(right)}"
            )
        owner = "n0." + _quote(self.metadata[self.root]["pkey"])
        predicates, clocks = [owner + " IS NOT NULL"], []
        for index, name in enumerate(plan["nodes"]):
            meta = self.metadata[name]
            if meta["date"]:
                clock = f"CAST(n{index}.{_quote(meta['date'])} AS TIMESTAMP)"
                predicates.append(
                    clock
                    + {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                    + stamp
                )
                clocks.append(clock)
            if meta["available"]:
                ready = f"CAST(n{index}.{_quote(meta['available'])} AS TIMESTAMP)"
                predicates.append(ready + "<=" + stamp)
                if not meta["date"]:
                    clocks.append(ready)
        clock = (
            "GREATEST(" + ",".join(clocks) + ")"
            if clocks
            else "CAST(NULL AS TIMESTAMP)"
        )
        fields = [owner + " AS __owner", clock + " AS __clock"]
        for index, (column, floating) in enumerate(
            zip(plan["payload"], plan["floating"], strict=True)
        ):
            value = f"n{len(plan['path'])}.{_quote(column)}"
            if floating:
                value = f"CASE WHEN isfinite({value}) THEN {value} ELSE NULL END"
            fields.append(value + f" AS v{index}")
        return (
            "SELECT "
            + ",".join(fields)
            + " FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
        )

    def _readout_field(self, plan, window, index, cutoff):
        field = f"v{index}"
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + (
                "TIMESTAMP "
                + _literal(str(utc_stamp(cutoff).tz_convert(None) - self.horizon))
            )
        )
        prefix = f"{plan['prefix']}_{window}_v{index:03d}_"
        names = [prefix + statistic for statistic in STATISTICS]
        # The frequencies never restrict owners to the query batch. Only the
        # final entity-level reduction is restricted to requested entities.
        sql = (
            "WITH frequencies AS (SELECT "
            + field
            + " AS value,COUNT(*) AS n FROM frequency_base "
            "WHERE " + field + " IS NOT NULL GROUP BY " + field + "),"
            "population AS (SELECT SUM(n) AS n FROM frequencies),"
            "windowed AS (SELECT *,MAX(__clock) OVER(PARTITION BY __owner) AS __latest FROM frequency_base "
            "WHERE __owner IN (SELECT DISTINCT entity FROM frequency_queries) AND "
            + where
            + "),"
            "owned AS (SELECT __owner," + field + " AS value,COUNT(*) AS n,"
            "COUNT(*) FILTER(WHERE __clock IS NOT DISTINCT FROM __latest) AS latest_n FROM windowed "
            "WHERE " + field + " IS NOT NULL GROUP BY __owner," + field + "),"
            "scored AS (SELECT o.*,SUM(o.n) OVER(PARTITION BY __owner) AS total,"
            "LN(p.n*1.0/f.n) AS surprisal FROM owned o JOIN frequencies f ON o.value=f.value CROSS JOIN population p),"
            "reduced AS (SELECT __owner,COUNT(*) AS distinct_values,"
            "-SUM(n*1.0/total*LN(n*1.0/total)) AS entropy,"
            "SUM(n*surprisal)/MAX(total) AS mean_surprisal,MAX(surprisal) AS max_surprisal,"
            "SUM(latest_n*surprisal)/NULLIF(SUM(latest_n),0) AS latest_surprisal FROM scored GROUP BY __owner) "
            'SELECT q."row",COALESCE(r.distinct_values,0) AS ' + _quote(names[0]) + ","
            "COALESCE(r.entropy,0) AS "
            + _quote(names[1])
            + ","
            + ",".join(
                "r." + statistic + " AS " + _quote(name)
                for statistic, name in zip(STATISTICS[2:], names[2:], strict=True)
            )
            + ' FROM frequency_queries q LEFT JOIN reduced r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return sql, names

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Source-frequency feature-cell capacity exhausted"
            )
        query = requests.reset_index(drop=True).copy()
        query["cutoff"] = pd.to_datetime(query["cutoff"], utc=True).dt.tz_convert(None)
        boundary = utc_stamp(phase_boundary).tz_convert(None)
        output = pd.DataFrame(
            np.nan, index=query.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in query.groupby("cutoff", sort=True).indices.items():
                block = query.iloc[positions].copy()
                block["row"] = np.arange(len(block))
                self._con.register("frequency_queries", block)
                for plan in self.plans:
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE frequency_base AS "
                        + self._base_sql(plan, min(pd.Timestamp(cutoff), boundary))
                    )
                    for window in plan["windows"]:
                        for index in range(len(plan["payload"])):
                            sql, names = self._readout_field(
                                plan, window, index, cutoff
                            )
                            values = self._run(sql, frame=True)
                            np.testing.assert_array_equal(
                                values["row"], np.arange(len(block))
                            )
                            output.loc[positions, names] = values[names].to_numpy(
                                dtype=np.float32
                            )
                    self._run("DROP TABLE frequency_base")
        finally:
            self.close()
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite source-frequency output")
        return output
