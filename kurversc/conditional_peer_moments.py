"""Target-free own/peer coupling within every declared shared-object context.

Pooling marginal means first loses whether a root's values track the shared
objects' peer values. Retain their aligned covariance/correlation before
reducing objects to the root. Every numeric field receives the same algebra;
no binary response, position, quality or other business role is inferred.
"""

from .shared_numeric_context import SharedNumericContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable
from .calendar_temporal import utc_stamp

import pandas as pd


STATISTICS = (
    "objects",
    "own_observations",
    "coverage",
    "own_mean",
    "peer_mean",
    "covariance",
    "correlation",
)


class ConditionalPeerMoments(SharedNumericContext):
    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        self.plans = [plan for plan in self.plans if plan["numeric"]]
        if not self.plans:
            raise ChallengerUnavailable(
                "No numeric payload on a declared shared-object path"
            )
        self.columns = []
        for index, plan in enumerate(self.plans):
            plan["prefixes"] = {
                window: f"conditional_peer_p{index:03d}_{window}"
                for window in plan["windows"]
            }
            plan["columns"] = [
                plan["prefixes"][window] + f"_v{column:03d}_" + stat
                for window in plan["windows"]
                for column in range(len(plan["numeric"]))
                for stat in STATISTICS
            ]
            self.columns.extend(plan["columns"])
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "All shared-field couplings exceed the global output-column capacity"
            )
        self.audit.update(
            strategy="aligned_own_peer_numeric_coupling",
            plans=self.plans,
            feature_count=len(self.columns),
            all_numeric_fields=True,
            all_eligible_paths=True,
            source_labels_used=False,
            response_roles_inferred=False,
            own_root_excluded=True,
            weights="Number of observed own values within each shared object",
            coupling="Same field on owned observations and leave-own-root-out peer observations",
            statistics=STATISTICS,
            pseudocounts=None,
            learned_model_or_ranker=False,
        )

    def transform(self, requests, *, phase_boundary):
        normalized = requests.copy()
        normalized["cutoff"] = pd.to_datetime(
            normalized["cutoff"], utc=True
        ).dt.tz_convert(None)
        return super().transform(
            normalized, phase_boundary=utc_stamp(phase_boundary).tz_convert(None)
        )

    def _base_sql(self, plan, boundary):
        return super()._base_sql(plan, utc_stamp(boundary).tz_convert(None))

    def _readout_sql(self, plan, window, cutoff):
        cutoff = utc_stamp(cutoff).tz_convert(None)
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        requested = "__owner IN (SELECT DISTINCT entity FROM context_queries)"
        aggregate = ",".join(
            expression
            for index in range(len(plan["numeric"]))
            for expression in [
                f"COUNT(v{index}) AS n{index}",
                f"SUM(v{index}) AS s{index}",
            ]
        )
        ctes = [
            f"own_all AS (SELECT __owner,__object,{aggregate} FROM context_base WHERE {requested} GROUP BY __owner,__object)",
            f"global_window AS (SELECT __object,{aggregate} FROM context_base WHERE {where} GROUP BY __object)",
            f"own_window AS (SELECT __owner,__object,{aggregate} FROM context_base WHERE {requested} AND {where} GROUP BY __owner,__object)",
        ]
        fields = ["a.__owner"]
        for index in range(len(plan["numeric"])):
            peer_n = f"(COALESCE(g.n{index},0)-COALESCE(o.n{index},0))"
            peer_sum = f"(COALESCE(g.s{index},0)-COALESCE(o.s{index},0))"
            fields.extend(
                [
                    f"a.n{index} AS w{index}",
                    f"(a.s{index}/NULLIF(a.n{index},0)) AS x{index}",
                    f"CASE WHEN {peer_n}>0 THEN {peer_sum}/{peer_n} ELSE NULL END AS y{index}",
                ]
            )
        ctes.append(
            "aligned AS (SELECT "
            + ",".join(fields)
            + " FROM own_all a LEFT JOIN global_window g USING (__object) "
            "LEFT JOIN own_window o ON a.__owner=o.__owner AND a.__object=o.__object)"
        )
        fields = ["__owner"]
        for index in range(len(plan["numeric"])):
            x, y, w = f"x{index}", f"y{index}", f"w{index}"
            valid = f"{w}>0 AND {x} IS NOT NULL AND {y} IS NOT NULL"
            fields.extend(
                [
                    f"COUNT(*) FILTER(WHERE {valid}) AS objects{index}",
                    f"SUM({w}) AS total{index}",
                ]
            )
            for suffix, expression in [
                ("w", w),
                ("x", f"{w}*{x}"),
                ("y", f"{w}*{y}"),
                ("xx", f"{w}*{x}*{x}"),
                ("yy", f"{w}*{y}*{y}"),
                ("xy", f"{w}*{x}*{y}"),
            ]:
                fields.append(
                    f"SUM({expression}) FILTER(WHERE {valid}) AS {suffix}{index}"
                )
        ctes.append(
            "moments AS (SELECT " + ",".join(fields) + " FROM aligned GROUP BY __owner)"
        )
        selected = []
        names = []
        for index in range(len(plan["numeric"])):
            denominator = f"NULLIF(m.w{index},0)"
            x, y = f"(m.x{index}/{denominator})", f"(m.y{index}/{denominator})"
            covariance = f"(m.xy{index}/{denominator}-{x}*{y})"
            vx = f"GREATEST(m.xx{index}/{denominator}-{x}*{x},0)"
            vy = f"GREATEST(m.yy{index}/{denominator}-{y}*{y},0)"
            correlation = f"CASE WHEN m.objects{index}>1 AND {vx}>0 AND {vy}>0 THEN GREATEST(-1.,LEAST(1.,{covariance}/SQRT({vx}*{vy}))) ELSE NULL END"
            expressions = [
                f"COALESCE(m.objects{index},0)",
                f"COALESCE(m.w{index},0)",
                f"COALESCE(m.w{index}/NULLIF(m.total{index},0),0)",
                x,
                y,
                covariance,
                correlation,
            ]
            for statistic, expression in zip(STATISTICS, expressions, strict=True):
                name = plan["prefixes"][window] + f"_v{index:03d}_" + statistic
                names.append(name)
                selected.append(expression + " AS " + _quote(name))
        return (
            "WITH "
            + ",".join(ctes)
            + ' SELECT q."row",'
            + ",".join(selected)
            + ' FROM context_queries q LEFT JOIN moments m ON q.entity=m.__owner ORDER BY q."row"'
        ), names
