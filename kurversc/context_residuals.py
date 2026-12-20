"""Experimental numeric peer residuals computed BEFORE root reduction.

Every numeric payload and every declared shared-object path participates.
Compute leave-root-out object moments, compare each root/object's observed
values with its peers, then reduce the aligned differences to the root. A
difference of separately pooled summaries cannot generally reconstruct this.
No response role, pseudo-event prior, target label or predictive teacher is used.
"""

from .shared_numeric_context import SharedNumericContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable

import pandas as pd


STATISTICS = (
    "coverage",
    "peer_support",
    "expected_mean",
    "residual_mean",
    "residual_sum",
    "standardized_mean",
    "positive_share",
)


class ContextResiduals(SharedNumericContext):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.plans = [plan for plan in self.plans if plan["numeric"]]
        if not self.plans:
            raise ChallengerUnavailable(
                "No numeric payload on a declared shared-object path"
            )
        self.columns = []
        for index, plan in enumerate(self.plans):
            plan["prefixes"] = {
                window: f"context_residual_p{index:03d}_{window}"
                for window in plan["windows"]
            }
            plan["columns"] = [
                plan["prefixes"][window] + f"_v{column:03d}_" + stat
                for window in plan["windows"]
                for column in range(len(plan["numeric"]))
                for stat in STATISTICS
            ]
            self.columns.extend(plan["columns"])
        self.audit.update(
            strategy="aligned_leave_root_out_context_residuals",
            feature_count=len(self.columns),
            plans=self.plans,
            all_numeric_columns_considered=True,
            all_eligible_shared_paths_considered=True,
            source_labels_used=False,
            fixed_pseudocounts=None,
            standardization="Empirical peer standard deviation where positive",
            own_value_window="All known owned history",
            peer_value_windows="All history and one declared horizon",
            missing_or_zero_variance_peers="Missing standardized residual; preserve raw difference and coverage",
        )

    def _readout_sql(self, plan, window, cutoff):
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        requested = "__owner IN (SELECT DISTINCT entity FROM context_queries)"
        expressions = []
        for index, _ in enumerate(plan["numeric"]):
            expressions.extend(
                [
                    f"COUNT(v{index}) AS n{index}",
                    f"SUM(v{index}) AS s{index}",
                    f"SUM(v{index}*v{index}) AS q{index}",
                ]
            )
        aggregate = ",".join(expressions)
        ctes = [
            f"own_all AS (SELECT __owner,__object,{aggregate} FROM context_base WHERE {requested} GROUP BY __owner,__object)",
            f"global_window AS (SELECT __object,{aggregate} FROM context_base WHERE {where} GROUP BY __object)",
            f"own_window AS (SELECT __owner,__object,{aggregate} FROM context_base WHERE {requested} AND {where} GROUP BY __owner,__object)",
        ]
        fields = ["a.__owner"]
        for index, _ in enumerate(plan["numeric"]):
            count = f"(COALESCE(g.n{index},0)-COALESCE(o.n{index},0))"
            total = f"(COALESCE(g.s{index},0)-COALESCE(o.s{index},0))"
            square = f"(COALESCE(g.q{index},0)-COALESCE(o.q{index},0))"
            mean = f"({total}/NULLIF({count},0))"
            own = f"(a.s{index}/NULLIF(a.n{index},0))"
            std = f"CASE WHEN {count}>0 THEN SQRT(GREATEST({square}/{count}-{mean}*{mean},0)) ELSE NULL END"
            fields.extend(
                [
                    f"a.n{index} AS own{index}",
                    f"{count} AS peers{index}",
                    f"{mean} AS expected{index}",
                    f"{own}-{mean} AS residual{index}",
                    f"{std} AS std{index}",
                ]
            )
        ctes.append(
            "aligned AS (SELECT "
            + ",".join(fields)
            + " FROM own_all a LEFT JOIN global_window g USING (__object) "
            "LEFT JOIN own_window o ON a.__owner=o.__owner AND a.__object=o.__object)"
        )
        fields = []
        names = []
        coverage = set()
        for index, _ in enumerate(plan["numeric"]):
            matched = f"CASE WHEN peers{index}>0 THEN own{index} ELSE 0 END"
            denominator = f"NULLIF(SUM({matched}),0)"
            prefix = plan["prefixes"][window] + f"_v{index:03d}_"
            values = [
                f"SUM({matched})/NULLIF(SUM(own{index}),0)",
                f"SUM(CASE WHEN peers{index}>0 THEN own{index}*peers{index} ELSE NULL END)/{denominator}",
                f"SUM(own{index}*expected{index})/{denominator}",
                f"SUM(own{index}*residual{index})/{denominator}",
                f"SUM(own{index}*residual{index})",
                f"SUM(own{index}*residual{index}/NULLIF(std{index},0))/NULLIF(SUM(CASE WHEN std{index}>0 THEN own{index} ELSE 0 END),0)",
                f"SUM(CASE WHEN peers{index}>0 AND residual{index}>0 THEN own{index} ELSE 0 END)/{denominator}",
            ]
            for stat, value in zip(STATISTICS, values, strict=True):
                name = prefix + stat
                fields.append(value + " AS " + _quote(name))
                names.append(name)
            coverage.add(prefix + "coverage")
        ctes.append(
            "compressed AS (SELECT __owner,"
            + ",".join(fields)
            + " FROM aligned GROUP BY __owner)"
        )
        selected = [
            f"COALESCE(r.{_quote(name)},0) AS {_quote(name)}"
            if name in coverage
            else "r." + _quote(name)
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
