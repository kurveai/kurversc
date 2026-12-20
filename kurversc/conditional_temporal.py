"""Experimental causal state-conditioned summaries on ordinary owned paths.

Every non-key numeric field receives the same bounded historical state map.
Keep counts, shares, recency and other payload means within every state BEFORE
intermediate relational reduction. A column name ending in 'Id' never removes
a payload: structural exclusions come only from declared PK/FK/clock roles.
There is no selected response column/value, task-type gate or predictive model.
"""

from dataclasses import asdict

import pandas as pd

from .distribution_context import BIN_CAPACITY, DistributionContext, fit_numeric_bins
from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable


class ConditionalTemporalContext(PathTemporalContext):
    _bin = DistributionContext._bin

    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        self.plans = [p for p in self.plans if p["numeric"]]
        if not self.plans:
            raise ChallengerUnavailable(
                "No numeric payload on a declared clocked owned path"
            )
        if maximum_output_columns < 1:
            raise ValueError("Positive global output-column budget required")
        width = sum(
            2 * len(p["numeric"]) * (BIN_CAPACITY + 2) * (2 + len(p["numeric"]))
            for p in self.plans
        )
        if width > maximum_output_columns:
            raise ChallengerUnavailable(
                "All eligible conditional states exceed the global column capacity; no field subset chosen"
            )
        self.cuts = {}
        self.levels = {}
        self.columns = []
        for i, plan in enumerate(self.plans):
            plan["prefix"] = f"conditional_temporal_p{i:03d}"
            plan["columns"] = []
            for window in ["all", "recent"]:
                for j in range(len(plan["numeric"])):
                    for state in range(-2, BIN_CAPACITY):
                        prefix = self._prefix(plan, window, j, state)
                        plan["columns"].extend(
                            prefix + s for s in self._statistics(plan, j)
                        )
            self.columns.extend(plan["columns"])
        self.audit = dict(
            strategy="state_conditioned_owned_temporal_compression",
            budget=asdict(self.budget),
            plans=self.plans,
            feature_count=len(self.columns),
            maximum_output_columns=maximum_output_columns,
            states_per_field=BIN_CAPACITY,
            fit_bins={},
            all_numeric_payloads=True,
            all_eligible_owned_paths=True,
            identifier_roles="Declared PK/FK/clock roles only; payload names do not determine eligibility",
            source_labels_used=False,
            response_or_positive_value=None,
            intermediate_reduction=False,
            windows=["all_known_history", "one_declared_prediction_horizon"],
            age_unit="Declared prediction horizon",
            fit_population="All source rows of initial training-cohort roots, strictly before its timestamp",
            teacher_or_ranker=False,
            pseudocounts=None,
        )

    @staticmethod
    def _statistics(plan, column):
        return [
            "events",
            "share",
            "last_age",
            *[f"mean_v{k:03d}" for k in range(len(plan["numeric"])) if k != column],
        ]

    @staticmethod
    def _prefix(plan, window, column, state):
        label = "missing" if state == -1 else "new" if state == -2 else str(state)
        return plan["prefix"] + "_" + window + f"_v{column:03d}_state{label}_"

    def fit(self, requests, *, phase_boundary):
        if (
            list(requests) != ["entity", "cutoff"]
            or requests.empty
            or requests.isna().any().any()
        ):
            raise ValueError("Complete initial source queries required")
        dates = pd.to_datetime(requests.cutoff)
        if dates.nunique() != 1 or dates.max() > pd.Timestamp(phase_boundary):
            raise ValueError("One historical initial cutoff required")
        self.fit_cutoff = pd.Timestamp(dates.iloc[0])
        self._connection()
        self._con.register("path_queries", requests.drop_duplicates("entity"))
        try:
            for i, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE path_base AS "
                    + self._base_sql(plan, self.fit_cutoff)
                )
                for j, (cuts, values, audit) in enumerate(
                    fit_numeric_bins(self, table="path_base", columns=plan["numeric"])
                ):
                    if values is not None:
                        self.levels[(i, j)] = values
                    self.cuts[(i, j)] = cuts
                    self.audit["fit_bins"][f"{i}/{j}"] = audit
                self._run("DROP TABLE path_base")
        finally:
            self.close()
        self.audit["fit_cutoff"] = str(self.fit_cutoff)
        return self

    def _readout(self, plan, window, cutoff):
        index = next(i for i, p in enumerate(self.plans) if p is plan)
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff)))}"
        age = f"EPOCH({stamp}-__clock)/{self.horizon.total_seconds()!r}"
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        names = []
        expressions = []
        zeros = set()
        for j in range(len(plan["numeric"])):
            for state in range(-2, BIN_CAPACITY):
                condition = self._bin(index, j) + "=" + str(state)
                prefix = self._prefix(plan, window, j, state)
                values = [
                    f"COUNT(*) FILTER(WHERE {condition})",
                    f"(COUNT(*) FILTER(WHERE {condition}))*1.0/NULLIF(COUNT(*),0)",
                    f"MIN({age}) FILTER(WHERE {condition})",
                    *[
                        f"AVG(v{k}) FILTER(WHERE {condition})"
                        for k in range(len(plan["numeric"]))
                        if k != j
                    ],
                ]
                field_names = [prefix + s for s in self._statistics(plan, j)]
                names.extend(field_names)
                expressions.extend(
                    value + " AS " + _quote(name)
                    for value, name in zip(values, field_names, strict=True)
                )
                zeros.update([prefix + "events", prefix + "share"])
        selected = [
            ("COALESCE(r." + _quote(n) + ",0)" if n in zeros else "r." + _quote(n))
            + " AS "
            + _quote(n)
            for n in names
        ]
        sql = (
            "WITH compressed AS (SELECT __owner,"
            + ",".join(expressions)
            + " FROM path_base WHERE "
            + where
            + " GROUP BY __owner) "
            'SELECT q."row",'
            + ",".join(selected)
            + ' FROM path_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return sql, names

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit historical states before inference")
        if pd.Timestamp(phase_boundary) < self.fit_cutoff:
            raise ValueError("Source phase precedes fitted historical states")
        if pd.to_datetime(requests.cutoff).min() < self.fit_cutoff:
            raise ValueError("Query precedes fitted historical states")
        return super().transform(requests, phase_boundary=phase_boundary)
