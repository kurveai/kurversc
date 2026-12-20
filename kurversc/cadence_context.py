"""Experimental continuous-time source summaries on existing temporal paths.

Use an unlabelled source's typical within-entity cadence, the declared task
horizon, and their geometric middle as decay scales. Every numeric payload
participates. This retains sub-day value/activity changes without guessing a
response column or selecting task-specific calendar windows.
"""

from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable


class CadenceContext(PathTemporalContext):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.columns = []
        self.scales = {}
        self.starts = {}
        for index, plan in enumerate(self.plans):
            plan["prefix"] = f"cadence_p{index:03d}"
            plan["columns"] = [
                plan["prefix"] + "_last_age",
                plan["prefix"] + "_source_coverage",
            ]
            for scale in range(3):
                prefix = plan["prefix"] + f"_s{scale}_"
                plan["columns"].extend(
                    prefix + name for name in ["mass", "intensity", "effective_events"]
                )
                plan["columns"].extend(
                    prefix + f"v{column:03d}_" + stat
                    for column in range(len(plan["numeric"]))
                    for stat in ["mean", "std"]
                )
            self.columns.extend(plan["columns"])
        self.audit = dict(
            strategy="cadence_and_horizon_temporal_compression",
            budget=asdict(self.budget),
            plans=self.plans,
            feature_count=len(self.columns),
            all_owned_clocked_paths=True,
            all_numeric_payloads=True,
            predictive_labels_used=False,
            response_roles_inferred=False,
            source_sampling=False,
            scale_rule="Median per-entity positive event gap; geometric middle with prediction horizon; prediction horizon",
            rate_normalization="Exponential kernel exposure over known source coverage; unknown future time adds no observed exposure",
            fit_scales={},
        )

    def _all_source_sql(self, plan, cutoff):
        sql = super()._base_sql(plan, cutoff)
        clause = (
            "n0."
            + _quote(self.metadata[self.root]["pkey"])
            + " IN (SELECT DISTINCT entity FROM path_queries)"
        )
        if clause not in sql:
            raise ValueError("Owned-source predicate changed")
        return sql.replace(
            clause, "n0." + _quote(self.metadata[self.root]["pkey"]) + " IS NOT NULL", 1
        )

    def fit(self, requests, *, phase_boundary):
        if (
            list(requests) != ["entity", "cutoff"]
            or requests.empty
            or requests.isna().any().any()
        ):
            raise ValueError("Complete initial requests required")
        dates = pd.to_datetime(requests.cutoff)
        if dates.nunique() != 1 or dates.max() > pd.Timestamp(phase_boundary):
            raise ValueError("One historical initial cutoff required")
        cutoff = dates.iloc[0]
        self.fit_cutoff = cutoff
        self._connection()
        try:
            for index, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE cadence_base AS "
                    + self._all_source_sql(plan, cutoff)
                )
                row = self._run(
                    "WITH times AS (SELECT DISTINCT __owner,__clock FROM cadence_base WHERE __clock IS NOT NULL), "
                    "gaps AS (SELECT __owner,EPOCH(__clock-LAG(__clock) OVER(PARTITION BY __owner ORDER BY __clock)) AS gap FROM times), "
                    "per_owner AS (SELECT __owner,MEDIAN(gap) FILTER(WHERE gap>0) AS gap FROM gaps GROUP BY __owner) "
                    "SELECT MEDIAN(gap) AS cadence FROM per_owner",
                    frame=True,
                )
                cadence = row.cadence.iloc[0]
                horizon = self.horizon.total_seconds()
                cadence = (
                    float(cadence) if pd.notna(cadence) and cadence > 0 else horizon
                )
                self.scales[index] = [cadence, math.sqrt(cadence * horizon), horizon]
                first = self._run(
                    "SELECT MIN(__clock) AS first FROM cadence_base", frame=True
                )["first"].iloc[0]
                self.starts[index] = None if pd.isna(first) else pd.Timestamp(first)
                self.audit["fit_scales"][str(index)] = dict(
                    half_lives_seconds=self.scales[index],
                    first_known_source=str(self.starts[index]),
                    minimum_gap_observed=bool(pd.notna(row.cadence.iloc[0])),
                )
        finally:
            self.close()
        self.audit["fit_cutoff"] = str(cutoff)
        return self

    def _readout(self, plan, index, cutoff, known):
        stamp = f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff)))}"
        reference = f"TIMESTAMP {_literal(str(pd.Timestamp(known)))}"
        age = f"EPOCH({reference}-__clock)"
        fields = []
        names = []
        zero = set()
        first = self.starts[index]
        coverage = (
            max(0.0, (pd.Timestamp(known) - first).total_seconds())
            if first is not None
            else 0.0
        )
        fields.append(f"MIN(EPOCH({stamp}-__clock))/{self.horizon.total_seconds()!r}")
        names.append(plan["prefix"] + "_last_age")
        fields.append(repr(coverage / self.horizon.total_seconds()))
        names.append(plan["prefix"] + "_source_coverage")
        for scale, half in enumerate(self.scales[index]):
            prefix = plan["prefix"] + f"_s{scale}_"
            rate = math.log(2) / half
            weight = f"EXP(-{rate!r}*({age}))"
            mass = f"SUM({weight})"
            exposure = -math.expm1(-rate * coverage) / rate if coverage > 0 else None
            fields.extend(
                [
                    mass,
                    mass
                    + "*"
                    + repr(self.horizon.total_seconds())
                    + "/"
                    + repr(exposure)
                    if exposure
                    else "CAST(NULL AS DOUBLE)",
                    f"POWER({mass},2)/NULLIF(SUM(POWER({weight},2)),0)",
                ]
            )
            names.extend(
                prefix + stat for stat in ["mass", "intensity", "effective_events"]
            )
            zero.add(prefix + "mass")
            if exposure:
                zero.add(prefix + "intensity")
            for column in range(len(plan["numeric"])):
                value = f"v{column}"
                denominator = (
                    f"NULLIF(SUM({weight}) FILTER(WHERE {value} IS NOT NULL),0)"
                )
                mean = f"SUM({weight}*{value})/{denominator}"
                variance = (
                    f"SUM({weight}*{value}*{value})/{denominator}-POWER({mean},2)"
                )
                fields.extend(
                    [
                        mean,
                        f"CASE WHEN {denominator} IS NOT NULL THEN SQRT(GREATEST({variance},0)) ELSE NULL END",
                    ]
                )
                names.extend(
                    prefix + f"v{column:03d}_" + stat for stat in ["mean", "std"]
                )
        aliases = ",".join(
            expression + " AS " + _quote(name)
            for expression, name in zip(fields, names, strict=True)
        )
        selected = ",".join(
            "COALESCE(r." + _quote(name) + ",0) AS " + _quote(name)
            if name in zero
            else "r." + _quote(name)
            for name in names
        )
        sql = (
            "WITH compressed AS (SELECT __owner,"
            + aliases
            + " FROM cadence_base GROUP BY __owner) "
            'SELECT q."row",'
            + selected
            + ' FROM path_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return sql, names

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit source cadence before inference")
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        if frame.cutoff.min() < self.fit_cutoff:
            raise ValueError("Query precedes the fitted cadence basis")
        if len(frame) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable("Cadence feature-cell capacity exhausted")
        output = pd.DataFrame(
            np.nan, index=frame.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
                query = frame.iloc[positions].copy()
                query["row"] = np.arange(len(query))
                self._con.register("path_queries", query)
                known = min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary))
                for index, plan in enumerate(self.plans):
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE cadence_base AS "
                        + self._base_sql(plan, known)
                    )
                    sql, names = self._readout(plan, index, cutoff, known)
                    values = self._run(sql, frame=True)
                    np.testing.assert_array_equal(values["row"], np.arange(len(query)))
                    output.loc[positions, names] = values[names].to_numpy(
                        dtype=np.float32
                    )
                    self._run("DROP TABLE cadence_base")
        finally:
            self.close()
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite cadence features")
        return output
