"""Experimental within-entity group moments before relational pooling.

Use every eligible declared intermediate object and non-routing foreign key.
No column is assigned a response, exposure, positive-state or business role.
The operation refines ordinary context/temporal aggregation; no learned head
or new public feature family is introduced.
"""

import copy

import pandas as pd

from .calendar_temporal import utc_stamp
from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable


GROUP_STATS = (
    "groups",
    "events",
    "missing_group_events",
    "size_mean",
    "size_std",
    "size_max",
)
VALUE_STATS = (
    "mean",
    "std",
    "minimum",
    "maximum",
    "latest_mean",
    "within_variance",
    "size_covariance",
    "age_covariance",
)


class GroupedTemporalContext(PathTemporalContext):
    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        plans = []
        for original in self.plans:
            if not original["path"] or not original["numeric"]:
                continue
            terminal = len(original["nodes"]) - 1
            # Every owned intermediate object is a valid group. At the event
            # table, every other FK is a valid grouping axis. The immediate
            # ownership route is already fixed by the path and is redundant.
            contexts = [
                (index, self.metadata[table]["pkey"])
                for index, table in enumerate(original["nodes"][1:-1], 1)
                if isinstance(self.metadata[table]["pkey"], str)
            ]
            route = original["path"][-1][3]
            contexts.extend(
                (terminal, key)
                for key in sorted(self.metadata[original["nodes"][-1]]["foreign"])
                if key != route
            )
            for context in dict.fromkeys(contexts):
                plan = copy.deepcopy(original)
                plan["group"] = context
                plan["prefix"] = f"grouped_temporal_p{len(plans):03d}"
                plan["columns"] = [
                    plan["prefix"] + "_" + window + "_" + suffix
                    for window in ["all", "recent"]
                    for suffix in [
                        *GROUP_STATS,
                        *[
                            f"v{i:03d}_" + stat
                            for i in range(len(plan["numeric"]))
                            for stat in VALUE_STATS
                        ],
                    ]
                ]
                plans.append(plan)
        if not plans:
            raise ChallengerUnavailable(
                "No numeric clocked owned path with a declared grouping identity"
            )
        self.plans = plans
        self.columns = [column for plan in plans for column in plan["columns"]]
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "Every eligible grouping axis exceeds the global output-column capacity"
            )
        self.audit.update(
            strategy="within_entity_grouped_numeric_moments",
            plans=plans,
            feature_count=len(self.columns),
            all_eligible_grouping_axes=True,
            all_numeric_payloads=True,
            source_sampling=False,
            source_labels_used=False,
            context_roles_inferred=False,
            group_identities_emitted=False,
            missing_groups="Counted separately; distinct unknown objects are never assumed to be identical",
            value_statistics=VALUE_STATS,
            group_statistics=GROUP_STATS,
            group_size_scale="Natural log of positive group row count",
            clock_basis="UTC; age in declared prediction horizons",
        )

    def _connection(self):
        super()._connection()
        self._con.execute("SET TimeZone='UTC'")
        self._con.execute("SET threads=1")

    @staticmethod
    def _stamp(value):
        return "TIMESTAMPTZ " + _literal(str(utc_stamp(value)))

    def _base_sql(self, plan, boundary):
        stamp = self._stamp(boundary)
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
                value = f"CAST(n{index}.{_quote(meta['date'])} AS TIMESTAMPTZ)"
                predicates.append(
                    value
                    + {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                    + stamp
                )
                clocks.append(value)
            if meta["available"]:
                value = f"CAST(n{index}.{_quote(meta['available'])} AS TIMESTAMPTZ)"
                predicates.append(value + "<=" + stamp)
                if not meta["date"]:
                    clocks.append(value)
        index, key = plan["group"]
        fields = [
            owner + " AS __owner",
            f"n{index}.{_quote(key)} AS __group",
            "GREATEST(" + ",".join(clocks) + ") AS __clock",
        ]
        for index, column in enumerate(plan["numeric"]):
            value = f"CAST(n{len(plan['path'])}.{_quote(column)} AS DOUBLE)"
            fields.append(
                f"CASE WHEN isfinite({value}) THEN {value} ELSE NULL END AS v{index}"
            )
        order = [
            "__owner",
            "__group",
            "__clock",
            *[f"v{i}" for i in range(len(plan["numeric"]))],
        ]
        return (
            "SELECT "
            + ",".join(fields)
            + " FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
            + " ORDER BY "
            + ",".join(order)
        )

    def _readout(self, plan, window, cutoff):
        where = (
            "TRUE"
            if window == "all"
            else "__clock>=" + self._stamp(pd.Timestamp(cutoff) - self.horizon)
        )
        age = (
            "EPOCH("
            + self._stamp(cutoff)
            + "-__last)/"
            + repr(self.horizon.total_seconds())
        )
        group_fields = ["COUNT(*) AS __size", "MAX(__clock) AS __last"]
        names = [plan["prefix"] + "_" + window + "_" + stat for stat in GROUP_STATS]
        aggregate = [
            "COUNT(*)",
            "SUM(__size)",
            "AVG(__size)",
            "STDDEV_POP(__size)",
            "MAX(__size)",
        ]
        aggregate_names = [names[i] for i in [0, 1, 3, 4, 5]]
        for index in range(len(plan["numeric"])):
            group_fields.extend(
                [
                    f"AVG(v{index}) AS __mean{index}",
                    f"VAR_POP(v{index}) AS __variance{index}",
                ]
            )
            value = f"__mean{index}"
            aggregate.extend(
                [
                    f"AVG({value})",
                    f"STDDEV_POP({value})",
                    f"MIN({value})",
                    f"MAX({value})",
                    f"AVG({value}) FILTER(WHERE __last=__latest)",
                    f"AVG(__variance{index})",
                    f"COVAR_POP({value},LN(__size))",
                    f"COVAR_POP({value},{age})",
                ]
            )
            value_names = [
                plan["prefix"] + "_" + window + f"_v{index:03d}_" + stat
                for stat in VALUE_STATS
            ]
            names.extend(value_names)
            aggregate_names.extend(value_names)
        aggregate = [
            expression + " AS " + _quote(name)
            for expression, name in zip(aggregate, aggregate_names, strict=True)
        ]
        count_names = {names[0], names[1]}
        selected = []
        for name in names:
            if name == names[2]:
                value = "COALESCE(m.__missing,0)"
            elif name in count_names:
                value = "COALESCE(r." + _quote(name) + ",0)"
            else:
                value = "r." + _quote(name)
            selected.append(value + " AS " + _quote(name))
        query = (
            "WITH visible AS (SELECT * FROM path_base WHERE " + where + "),"
            "per_group AS (SELECT __owner,__group,"
            + ",".join(group_fields)
            + " FROM visible WHERE __group IS NOT NULL GROUP BY __owner,__group),"
            "timed_groups AS (SELECT *,MAX(__last) OVER(PARTITION BY __owner) AS __latest FROM per_group),"
            "compressed AS (SELECT __owner,"
            + ",".join(aggregate)
            + " FROM timed_groups GROUP BY __owner),"
            "missing AS (SELECT __owner,COUNT(*) AS __missing FROM visible WHERE __group IS NULL GROUP BY __owner) "
            'SELECT q."row",' + ",".join(selected) + " FROM path_queries q "
            'LEFT JOIN compressed r ON q.entity=r.__owner LEFT JOIN missing m ON q.entity=m.__owner ORDER BY q."row"'
        )
        return query, names
