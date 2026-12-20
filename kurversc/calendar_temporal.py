"""Experimental circular clock summaries before relational reduction.

Ordinary count/recency endpoints do not retain the distribution of event
phases. Use the same operation on every declared clocked owned path, without
response roles, source labels, text gates or a target-trained representation.
The periods are ordinary calendar units, independent of observed performance.
"""

import math

import pandas as pd

from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable


PERIOD_SECONDS = {"day": 86400.0, "week": 7 * 86400.0, "year": 365.2425 * 86400.0}
MOMENTS = ("sin_mean", "cos_mean", "concentration", "forecast_alignment")


def utc_stamp(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")


class CalendarTemporalContext(PathTemporalContext):
    """Bounded circular moments of raw event clocks, not aggregated dates."""

    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        self.columns = []
        for index, plan in enumerate(self.plans):
            plan["numeric"] = []
            plan["prefix"] = f"calendar_temporal_p{index:03d}"
            plan["columns"] = [
                plan["prefix"] + "_" + window + "_" + suffix
                for window in ["all", "recent"]
                for suffix in [
                    "events",
                    *[
                        period + "_" + moment
                        for period in PERIOD_SECONDS
                        for moment in MOMENTS
                    ],
                ]
            ]
            self.columns.extend(plan["columns"])
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "All clock paths exceed the global calendar representation capacity"
            )
        self.audit.update(
            strategy="circular_event_phase_before_relational_pooling",
            plans=self.plans,
            feature_count=len(self.columns),
            period_seconds=PERIOD_SECONDS,
            period_reason="Day, week and mean Gregorian year; no data-derived or benchmark-selected periods",
            moments=MOMENTS,
            clock_basis="UTC elapsed seconds relative to each query",
            target_labels_used=False,
            all_clocked_owned_paths=True,
            response_roles_inferred=False,
            forecast_alignment="Analytic first-harmonic density average over the declared future horizon",
            new_model_heads=False,
            source_transform_sampling=False,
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
        return (
            "SELECT "
            + owner
            + " AS __owner,GREATEST("
            + ",".join(clocks)
            + ") AS __clock FROM "
            + source
            + " WHERE "
            + " AND ".join(predicates)
            + " ORDER BY __owner,__clock"
        )

    def _readout(self, plan, window, cutoff):
        where = (
            "TRUE"
            if window == "all"
            else "__clock>=" + self._stamp(pd.Timestamp(cutoff) - self.horizon)
        )
        epoch = utc_stamp(cutoff).timestamp()
        prefix = plan["prefix"] + "_" + window + "_"
        names = [prefix + "events"]
        aggregate = ["COUNT(*) AS __events"]
        selected = [f"COALESCE(r.__events,0) AS {_quote(names[0])}"]
        for period, seconds in PERIOD_SECONDS.items():
            theta = f"((EPOCH(__clock)-{epoch!r})*{(2 * math.pi / seconds)!r})"
            sine, cosine = "__s_" + period, "__c_" + period
            aggregate.extend(
                [f"AVG(SIN({theta})) AS {sine}", f"AVG(COS({theta})) AS {cosine}"]
            )
            cycles = self.horizon.total_seconds() / seconds
            angle = 2 * math.pi * cycles
            alignment = (
                "0.0"
                if cycles.is_integer()
                else f"2*(r.{cosine}*{math.sin(angle)!r}+r.{sine}*{(1 - math.cos(angle))!r})/{angle!r}"
            )
            expressions = [
                f"r.{sine}",
                f"r.{cosine}",
                f"LEAST(1.0,SQRT(GREATEST(0.0,r.{sine}*r.{sine}+r.{cosine}*r.{cosine})))",
                alignment,
            ]
            for moment, expression in zip(MOMENTS, expressions, strict=True):
                name = prefix + period + "_" + moment
                names.append(name)
                # An empty history has no phase distribution, including when
                # the complete-period integral would otherwise equal zero.
                selected.append(
                    f"CASE WHEN r.__events>0 THEN {expression} ELSE NULL END AS {_quote(name)}"
                )
        query = (
            "WITH compressed AS (SELECT __owner,"
            + ",".join(aggregate)
            + " FROM path_base WHERE "
            + where
            + ' GROUP BY __owner) SELECT q."row",'
            + ",".join(selected)
            + ' FROM path_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return query, names
