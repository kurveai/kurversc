"""Experimental factorized activity around declared shared objects.

An entity's object interests and other entities' activity are reduced BEFORE
joining. This avoids materializing the Cartesian product of their event bags.
All declared object paths and activity types participate. An old comment, vote,
view or purchase can therefore connect to NEW activity of another type around
the same object. No response column or business-role inference is required.
"""

from dataclasses import asdict

import numpy as np
import pandas as pd

from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .shared_numeric_context import SharedNumericContext
from .signal_challengers import ChallengerUnavailable


STATISTICS = (
    "peer_events_mean",
    "peer_active_fraction",
    "peer_last_age",
    "peer_actors_mean",
    "unknown_events_mean",
    "unknown_last_age",
)
SCOPES = ("all", "lineage")


class ObjectActivityContext(SharedNumericContext):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        plans = list(self.plans)
        try:
            owned = PathTemporalContext(**kwargs)
        except ChallengerUnavailable:
            owned = None
        for original in owned.plans if owned is not None else []:
            if not original["path"]:
                continue
            table = original["nodes"][-1]
            if not isinstance(self.metadata[table]["pkey"], str):
                continue
            path = tuple(
                (*edge, True, (edge[1], edge[3], edge[0], edge[2]))
                for edge in original["path"]
            )
            plans.append(dict(path=path, nodes=original["nodes"], owned=len(path)))
        if owned is not None:
            owned.close()
        # Keep only distinct declared path programs; a nonbinding option cannot
        # create another copy of the same object-activity channel.
        unique = {tuple(tuple(edge) for edge in plan["path"]): plan for plan in plans}
        self.plans = [{**unique[key], "numeric": []} for key in sorted(unique, key=str)]
        self.targets = sorted({plan["nodes"][-1] for plan in self.plans})
        self.columns = []
        for index, plan in enumerate(self.plans):
            plan["prefix"] = f"object_activity_p{index:03d}"
            plan["lineage"] = all(edge[4] for edge in plan["path"])
            plan["readouts"] = {
                (scope, window): [
                    plan["prefix"] + "_" + scope + "_" + window + "_" + stat
                    for stat in STATISTICS
                ]
                for scope in SCOPES
                for window in ["all", "recent"]
            }
            plan["ratios"] = {
                scope: plan["prefix"] + "_" + scope + "_recent_activity_share"
                for scope in SCOPES
            }
            self.columns.extend(
                [name for names in plan["readouts"].values() for name in names]
                + list(plan["ratios"].values())
            )
        self.membership_columns = {}
        for index, target in enumerate(self.targets):
            for scope in SCOPES:
                name = f"object_activity_membership_t{index:03d}_{scope}"
                self.membership_columns[target, scope] = name
                self.columns.append(name)
        audit_plans = [
            {
                **plan,
                "readouts": {
                    scope + "/" + window: names
                    for (scope, window), names in plan["readouts"].items()
                },
            }
            for plan in self.plans
        ]
        self.audit = dict(
            strategy="factorized_cross_type_object_activity",
            budget=asdict(self.budget),
            plans=audit_plans,
            targets=self.targets,
            feature_count=len(self.columns),
            all_declared_paths_considered=True,
            all_activity_types_considered=True,
            response_columns_used=False,
            target_labels_used=False,
            business_roles_inferred=False,
            source_sampling=False,
            membership_scopes=[
                "Distinct objects reached through any eligible path",
                "Distinct objects reached through aggregation-only paths",
            ],
            raw_identifiers_emitted=False,
            own_root_excluded=True,
            missing_participant_rows_preserved=True,
            missing_participants_require_independent_event_clock=True,
            unknown_participants="Separate activity counts and clock; never counted as known peers or distinct people",
            peer_actor_statistic="Mean distinct other participants per reached object, not union across different objects",
            activity_window="All known history and one declared prediction horizon",
            count_semantics="Peer source events counted once per root/object membership; owned repetitions do not multiply peers",
            execution="Reduce incidence and peer activity before their join",
        )

    def _base_sql(self, plan, boundary):
        # Anchor an owned event on its own table. A nullable participant FK
        # must not erase an otherwise visible event attached to a known object.
        path = plan["path"]
        if not path or not path[0][4]:
            return super()._base_sql(plan, boundary)
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(boundary)))}"
        root_meta = self.metadata[self.root]
        first = path[0]
        source = f"read_parquet({_literal(self.database / (first[1] + '.parquet'))}) n1 LEFT JOIN "
        source += f"read_parquet({_literal(self.database / (self.root + '.parquet'))}) n0 ON n0.{_quote(first[2])}=n1.{_quote(first[3])}"
        for index, edge in enumerate(path[1:], 2):
            source += f" JOIN read_parquet({_literal(self.database / (edge[1] + '.parquet'))}) n{index} ON n{index - 1}.{_quote(edge[2])}=n{index}.{_quote(edge[3])}"
        owner = "n0." + _quote(root_meta["pkey"])
        key = f"n{len(path)}." + _quote(self.metadata[plan["nodes"][-1]]["pkey"])
        predicates = [key + " IS NOT NULL"]
        clocks = []
        independent_clocks = []
        for index, name in enumerate(plan["nodes"]):
            meta = self.metadata[name]
            alias = f"n{index}"
            if meta["date"]:
                value = f"CAST({alias}.{_quote(meta['date'])} AS TIMESTAMP)"
                condition = (
                    value
                    + {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                    + stamp
                )
                predicates.append(
                    "(" + owner + " IS NULL OR " + condition + ")"
                    if index == 0
                    else condition
                )
                clocks.append(value)
                if 0 < index <= plan["owned"]:
                    independent_clocks.append(value)
            if meta["available"]:
                value = f"CAST({alias}.{_quote(meta['available'])} AS TIMESTAMP)"
                condition = value + "<=" + stamp
                predicates.append(
                    "(" + owner + " IS NULL OR " + condition + ")"
                    if index == 0
                    else condition
                )
                if not meta["date"]:
                    clocks.append(value)
                if 0 < index <= plan["owned"]:
                    independent_clocks.append(value)
        # An object's birth date alone cannot timestamp an anonymous event.
        # Its owned chain must have an independent observed clock declaration.
        observed = (
            " OR ".join(value + " IS NOT NULL" for value in independent_clocks)
            or "FALSE"
        )
        predicates.append("(" + owner + " IS NOT NULL OR (" + observed + "))")
        clock = (
            "GREATEST(" + ",".join(clocks) + ")"
            if clocks
            else "CAST(NULL AS TIMESTAMP)"
        )
        return (
            "SELECT "
            + owner
            + " AS __owner,"
            + key
            + " AS __object,"
            + clock
            + " AS __clock FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
        )

    def _table(self, target, scope):
        return "activity_membership_" + str(self.targets.index(target)) + "_" + scope

    def _memberships(self, known):
        created = set()
        requested = "__owner IN (SELECT DISTINCT entity FROM context_queries)"
        for plan in self.plans:
            self._run(
                "CREATE OR REPLACE TEMP TABLE activity_incidence AS "
                + self._base_sql(plan, known)
            )
            target = plan["nodes"][-1]
            for scope in ["all", *(["lineage"] if plan["lineage"] else [])]:
                table = self._table(target, scope)
                select = (
                    "SELECT DISTINCT __owner,__object FROM activity_incidence WHERE "
                    + requested
                )
                if table not in created:
                    self._run("CREATE TEMP TABLE " + table + " AS " + select)
                    created.add(table)
                else:
                    self._run("INSERT INTO " + table + " " + select)
            self._run("DROP TABLE activity_incidence")
        # A root can also receive interactions addressed to itself. Its own
        # identity is a routing membership, never a numeric model input.
        if self.root in self.targets:
            meta = self.metadata[self.root]
            key = _quote(meta["pkey"])
            stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(known)))}"
            predicates = [f"{key} IN (SELECT DISTINCT entity FROM context_queries)"]
            if meta["date"]:
                predicates.append(
                    f"CAST({_quote(meta['date'])} AS TIMESTAMP)"
                    + {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
                    + stamp
                )
            if meta["available"]:
                predicates.append(
                    f"CAST({_quote(meta['available'])} AS TIMESTAMP)<=" + stamp
                )
            for scope in SCOPES:
                table = self._table(self.root, scope)
                select = (
                    f"SELECT {key} AS __owner,{key} AS __object FROM read_parquet({_literal(self.database / (self.root + '.parquet'))}) WHERE "
                    + " AND ".join(predicates)
                )
                if table in created:
                    self._run("INSERT INTO " + table + " " + select)
                else:
                    self._run("CREATE TEMP TABLE " + table + " AS " + select)
                    created.add(table)
        for target in self.targets:
            for scope in SCOPES:
                table = self._table(target, scope)
                if table not in created:
                    self._run(
                        "CREATE TEMP TABLE "
                        + table
                        + " AS SELECT * FROM "
                        + self._table(target, "all")
                        + " WHERE FALSE"
                    )
                self._run(
                    "CREATE OR REPLACE TEMP TABLE "
                    + table
                    + " AS SELECT DISTINCT __owner,__object FROM "
                    + table
                )

    def _activity(self, plan, window, cutoff):
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        self._run(
            "CREATE OR REPLACE TEMP TABLE activity_owner AS SELECT __owner,__object,COUNT(*) AS events,MAX(__clock) AS last_clock "
            "FROM activity_incidence WHERE " + where + " GROUP BY __owner,__object"
        )
        self._run(
            "CREATE OR REPLACE TEMP TABLE activity_totals AS WITH ranked AS "
            "(SELECT *,ROW_NUMBER() OVER(PARTITION BY __object ORDER BY last_clock DESC NULLS LAST,__owner) AS rank FROM activity_owner WHERE __owner IS NOT NULL), "
            "known AS ("
            "SELECT __object,SUM(events) AS events,COUNT(*) AS actors,MAX(__owner) FILTER(WHERE rank=1) AS first_owner,"
            "MAX(last_clock) FILTER(WHERE rank=1) AS first_clock,MAX(last_clock) FILTER(WHERE rank=2) AS second_clock FROM ranked GROUP BY __object), "
            "unknown AS (SELECT __object,SUM(events) AS unknown_events,MAX(last_clock) AS unknown_last_clock FROM activity_owner WHERE __owner IS NULL GROUP BY __object) "
            "SELECT COALESCE(k.__object,u.__object) AS __object,COALESCE(k.events,0) AS events,COALESCE(k.actors,0) AS actors,k.first_owner,k.first_clock,k.second_clock,"
            "COALESCE(u.unknown_events,0) AS unknown_events,u.unknown_last_clock FROM known k FULL OUTER JOIN unknown u USING (__object)"
        )

    def _readout(self, plan, scope, window, cutoff):
        membership = self._table(plan["nodes"][-1], scope)
        names = plan["readouts"][scope, window]
        other = "(COALESCE(g.events,0)-COALESCE(o.events,0))"
        actors = (
            "(COALESCE(g.actors,0)-CASE WHEN o.events IS NOT NULL THEN 1 ELSE 0 END)"
        )
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff)))}"
        last = "CASE WHEN g.first_owner=m.__owner THEN g.second_clock ELSE g.first_clock END"
        age = f"EPOCH({stamp}-({last}))/{self.horizon.total_seconds()!r}"
        unknown_age = (
            f"EPOCH({stamp}-g.unknown_last_clock)/{self.horizon.total_seconds()!r}"
        )
        expressions = [
            f"AVG({other})",
            f"AVG(CASE WHEN {other}>0 THEN 1.0 ELSE 0.0 END)",
            f"MIN(CASE WHEN {other}>0 THEN {age} ELSE NULL END)",
            f"AVG({actors})",
            "AVG(COALESCE(g.unknown_events,0))",
            f"MIN(CASE WHEN g.unknown_events>0 THEN {unknown_age} ELSE NULL END)",
        ]
        fields = ",".join(
            expression + " AS " + _quote(name)
            for name, expression in zip(names, expressions, strict=True)
        )
        selected = ",".join("r." + _quote(name) for name in names)
        sql = (
            "WITH compressed AS (SELECT m.__owner,"
            + fields
            + " FROM "
            + membership
            + " m LEFT JOIN activity_totals g USING (__object) "
            "LEFT JOIN activity_owner o ON m.__owner=o.__owner AND m.__object=o.__object GROUP BY m.__owner) "
            'SELECT q."row",'
            + selected
            + ' FROM context_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return self._run(sql, frame=True)

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Factorized activity output feature-cell capacity exhausted"
            )
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        output = pd.DataFrame(
            np.nan, index=frame.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
                query = frame.iloc[positions].copy()
                query["row"] = np.arange(len(query))
                self._con.register("context_queries", query)
                known = min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary))
                self._memberships(known)
                for target in self.targets:
                    for scope in SCOPES:
                        values = self._run(
                            'SELECT q."row",COALESCE(m.n,0) AS n FROM context_queries q LEFT JOIN '
                            "(SELECT __owner,COUNT(*) n FROM "
                            + self._table(target, scope)
                            + ' GROUP BY __owner) m ON q.entity=m.__owner ORDER BY q."row"',
                            frame=True,
                        )
                        output.loc[
                            positions, self.membership_columns[target, scope]
                        ] = values.n.to_numpy(dtype=np.float32)
                for plan in self.plans:
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE activity_incidence AS "
                        + self._base_sql(plan, known)
                    )
                    for window in ["all", "recent"]:
                        self._activity(plan, window, cutoff)
                        for scope in SCOPES:
                            values = self._readout(plan, scope, window, cutoff)
                            np.testing.assert_array_equal(
                                values["row"], np.arange(len(query))
                            )
                            output.loc[positions, plan["readouts"][scope, window]] = (
                                values[plan["readouts"][scope, window]].to_numpy(
                                    dtype=np.float32
                                )
                            )
                    for scope, name in plan["ratios"].items():
                        all_name = plan["readouts"][scope, "all"][0]
                        recent_name = plan["readouts"][scope, "recent"][0]
                        a = output.loc[positions, all_name].to_numpy()
                        b = output.loc[positions, recent_name].to_numpy()
                        output.loc[positions, name] = np.divide(
                            b,
                            a,
                            out=np.full(len(a), np.nan, dtype=np.float32),
                            where=a > 0,
                        )
                    for table in [
                        "activity_incidence",
                        "activity_owner",
                        "activity_totals",
                    ]:
                        self._run("DROP TABLE " + table)
                for target in self.targets:
                    for scope in SCOPES:
                        self._run("DROP TABLE " + self._table(target, scope))
        finally:
            self.close()
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite factorized object activity")
        return output
