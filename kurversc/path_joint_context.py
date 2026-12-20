"""Target-free joint moments before relational path reduction.

Every numeric field pair is considered, with no chosen response column,
cardinality-based role inference, fitted teacher, or special task type.
Ordinary marginal state features form the matched input control.
"""

from itertools import combinations

from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable
import pandas as pd


PAIR_STATES = ("observed", "covariance", "correlation", "joint_nonzero_share")


class PathJointContext(PathTemporalContext):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        count = 0
        for plan in self.plans:
            plan["pairs"] = list(combinations(range(len(plan["numeric"])), 2))
            names = [
                plan["prefix"] + "_" + window + f"_pair{index:03d}_" + stat
                for window in ["all", "recent"]
                for index in range(len(plan["pairs"]))
                for stat in PAIR_STATES
            ]
            plan["columns"].extend(names)
            self.columns.extend(names)
            count += len(plan["pairs"])
        if not count:
            raise ChallengerUnavailable(
                "No numeric payload pairs on clocked owned paths"
            )
        self.audit.update(
            strategy="raw_path_joint_numeric_state",
            pair_count=count,
            feature_count=len(self.columns),
            all_numeric_pairs_considered=True,
            joint_moments=[
                "paired_support",
                "covariance",
                "correlation",
                "joint_nonzero_share",
            ],
            marginal_control="Same raw paths, columns, rows, clocks, and temporal/state moments",
        )

    def _readout(self, plan, window, cutoff):
        base, base_names = super()._readout(plan, window, cutoff)
        if not plan["pairs"]:
            return base, base_names
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        fields = []
        names = []
        counts = set()
        for index, (left, right) in enumerate(plan["pairs"]):
            x, y = f"v{left}", f"v{right}"
            valid = f"{x} IS NOT NULL AND {y} IS NOT NULL"
            correlation = f"CORR({x},{y})"
            expressions = [
                f"COUNT(*) FILTER(WHERE {valid})",
                f"COVAR_POP({x},{y})",
                f"CASE WHEN isfinite({correlation}) THEN {correlation} ELSE NULL END",
                f"AVG(CASE WHEN {valid} THEN CASE WHEN {x}<>0 AND {y}<>0 THEN 1.0 ELSE 0.0 END ELSE NULL END)",
            ]
            for stat, expression in zip(PAIR_STATES, expressions, strict=True):
                name = plan["prefix"] + "_" + window + f"_pair{index:03d}_" + stat
                fields.append(expression + " AS " + _quote(name))
                names.append(name)
                if stat == "observed":
                    counts.add(name)
        selected = ["b." + _quote(name) for name in base_names] + [
            "COALESCE(j." + _quote(name) + ",0) AS " + _quote(name)
            if name in counts
            else "j." + _quote(name)
            for name in names
        ]
        sql = (
            "WITH base AS ("
            + base
            + "),joint AS (SELECT __owner,"
            + ",".join(fields)
            + " FROM path_base WHERE "
            + where
            + " GROUP BY __owner) "
            'SELECT q."row",'
            + ",".join(selected)
            + ' FROM path_queries q JOIN base b ON q."row"=b."row" '
            'LEFT JOIN joint j ON q.entity=j.__owner ORDER BY q."row"'
        )
        return sql, [*base_names, *names]
