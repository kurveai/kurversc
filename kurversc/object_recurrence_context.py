"""Causal return intervals on every declared shared-object path.

Root-level event marginals do not preserve which events revisited the same
object. Group exact structural identities first, then compress their return
patterns. No response state, business role, text gate or auxiliary learner is
required; classification and regression receive identical features.
"""

from dataclasses import asdict

import pandas as pd

from .calendar_temporal import utc_stamp
from .shared_context import _literal, _quote
from .shared_numeric_context import SharedNumericContext
from .signal_challengers import ChallengerUnavailable


STATISTICS = (
    "objects",
    "events",
    "distinct_object_times",
    "revisited_objects",
    "revisited_fraction",
    "recent_objects",
    "new_recent_objects",
    "returning_recent_objects",
    "returning_recent_fraction",
    "reactivated_recent_objects",
    "recent_repeat_times",
    "past_long_gap_returns",
    "gap_mean",
    "gap_std",
    "gap_max",
    "last_gap_mean",
    "last_gap_max",
    "first_age_mean",
    "last_age_mean",
    "last_age_min",
    "history_span_mean",
    "due_mean",
    "due_max",
    "latest_object_due",
)


class ObjectRecurrenceContext(SharedNumericContext):
    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        self.plans = [
            plan
            for plan in self.plans
            if any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in plan["nodes"]
            )
        ]
        if not self.plans:
            raise ChallengerUnavailable("No clocked declared shared-object paths")
        self.columns = []
        for index, plan in enumerate(self.plans):
            plan["numeric"] = []
            plan["prefix"] = f"object_recurrence_p{index:03d}"
            plan["windows"] = ["all"]
            plan["columns"] = [
                plan["prefix"] + "_" + statistic for statistic in STATISTICS
            ]
            self.columns.extend(plan["columns"])
        if maximum_output_columns < 1:
            raise ValueError("Positive global column capacity required")
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "All object-recurrence paths exceed the global column capacity"
            )
        self.audit = dict(
            strategy="object_conditioned_temporal_recurrence",
            budget=asdict(self.budget),
            plans=self.plans,
            feature_count=len(self.columns),
            statistics=STATISTICS,
            all_eligible_paths=True,
            response_roles_inferred=False,
            source_labels_used=False,
            text_gate=False,
            auxiliary_learner=False,
            minimum_history_length=None,
            source_sampling=False,
            duplicate_times="Retain source event mass; deduplicate root/object/time before computing positive return gaps",
            scale="Declared prediction horizon",
            raw_identifiers_emitted=False,
            windows=["All observed history", "One declared prediction horizon"],
        )

    def transform(self, requests, *, phase_boundary):
        frame = requests.copy()
        frame["cutoff"] = pd.to_datetime(frame["cutoff"], utc=True).dt.tz_convert(None)
        return super().transform(
            frame, phase_boundary=utc_stamp(phase_boundary).tz_convert(None)
        )

    def _base_sql(self, plan, boundary):
        base = super()._base_sql(plan, utc_stamp(boundary).tz_convert(None))
        return (
            "SELECT * FROM ("
            + base
            + ") visible WHERE __owner IN (SELECT DISTINCT entity FROM context_queries)"
        )

    def _readout_sql(self, plan, window, cutoff):
        cutoff = utc_stamp(cutoff).tz_convert(None)
        stamp = "TIMESTAMP " + _literal(str(cutoff))
        recent = "TIMESTAMP " + _literal(str(cutoff - self.horizon))
        unit = repr(self.horizon.total_seconds())
        gap = "EPOCH(__clock-__previous)/" + unit
        first_age = "EPOCH(" + stamp + "-first_time)/" + unit
        last_age = "EPOCH(" + stamp + "-last_time)/" + unit
        due = "(" + last_age + ")/NULLIF(mean_gap,0)"
        ctes = [
            "mass AS (SELECT __owner,__object,COUNT(*) AS events FROM context_base GROUP BY __owner,__object)",
            "times AS (SELECT DISTINCT __owner,__object,__clock FROM context_base WHERE __clock IS NOT NULL)",
            "ordered AS (SELECT *,LAG(__clock) OVER(PARTITION BY __owner,__object ORDER BY __clock) AS __previous FROM times)",
            "gaps AS (SELECT *," + gap + " AS gap FROM ordered)",
            "per_object AS (SELECT __owner,__object,COUNT(*) AS times,MIN(__clock) AS first_time,MAX(__clock) AS last_time,"
            "AVG(gap) AS mean_gap,ARG_MAX(gap,__clock) AS last_gap,"
            "ARG_MAX(__previous,__clock) AS previous_time FROM gaps GROUP BY __owner,__object)",
            "objects AS (SELECT o.*,m.events,MAX(o.last_time) OVER(PARTITION BY __owner) AS latest_time "
            "FROM per_object o JOIN mass m USING (__owner,__object))",
            "object_readout AS (SELECT __owner,COUNT(*) AS objects,SUM(events) AS events,SUM(times) AS distinct_object_times,"
            "COUNT(*) FILTER(WHERE times>1) AS revisited_objects,AVG(CASE WHEN times>1 THEN 1. ELSE 0. END) AS revisited_fraction,"
            "COUNT(*) FILTER(WHERE last_time>=" + recent + ") AS recent_objects,"
            "COUNT(*) FILTER(WHERE first_time>=" + recent + ") AS new_recent_objects,"
            "COUNT(*) FILTER(WHERE first_time<"
            + recent
            + " AND last_time>="
            + recent
            + ") AS returning_recent_objects,"
            "COUNT(*) FILTER(WHERE first_time<"
            + recent
            + " AND last_time>="
            + recent
            + ")*1.0/"
            "NULLIF(COUNT(*) FILTER(WHERE last_time>="
            + recent
            + "),0) AS returning_recent_fraction,"
            "COUNT(*) FILTER(WHERE last_time>="
            + recent
            + " AND previous_time<"
            + recent
            + ") AS reactivated_recent_objects,"
            "AVG(last_gap) AS last_gap_mean,MAX(last_gap) AS last_gap_max,"
            "AVG("
            + first_age
            + ") AS first_age_mean,AVG("
            + last_age
            + ") AS last_age_mean,MIN("
            + last_age
            + ") AS last_age_min,"
            "AVG(EPOCH(last_time-first_time)/" + unit + ") AS history_span_mean,"
            "AVG(" + due + ") AS due_mean,MAX(" + due + ") AS due_max,"
            "AVG("
            + due
            + ") FILTER(WHERE last_time=latest_time) AS latest_object_due FROM objects GROUP BY __owner)",
            "gap_readout AS (SELECT __owner,COUNT(*) FILTER(WHERE gap IS NOT NULL AND __clock>="
            + recent
            + ") AS recent_repeat_times,"
            "COUNT(*) FILTER(WHERE gap>=1) AS past_long_gap_returns,AVG(gap) AS gap_mean,STDDEV_POP(gap) AS gap_std,MAX(gap) AS gap_max "
            "FROM gaps GROUP BY __owner)",
        ]
        gap_fields = {
            "recent_repeat_times",
            "past_long_gap_returns",
            "gap_mean",
            "gap_std",
            "gap_max",
        }
        count_fields = set(STATISTICS[:12])
        selected = []
        names = []
        for statistic in STATISTICS:
            name = plan["prefix"] + "_" + statistic
            expression = ("g." if statistic in gap_fields else "o.") + statistic
            if statistic in count_fields:
                expression = "COALESCE(" + expression + ",0)"
            selected.append(expression + " AS " + _quote(name))
            names.append(name)
        return (
            "WITH "
            + ",".join(ctes)
            + ' SELECT q."row",'
            + ",".join(selected)
            + " FROM context_queries q LEFT JOIN object_readout o ON q.entity=o.__owner "
            'LEFT JOIN gap_readout g ON q.entity=g.__owner ORDER BY q."row"'
        ), names
