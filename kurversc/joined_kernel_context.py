"""Target-free joined-row interactions before relational pooling.

Use the existing fixed-capacity numeric kernel on values from every eligible
non-root source instance along a path. Averages computed separately for each
physical table cannot retain which values occurred together on joined rows.
"""

from dataclasses import asdict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .calendar_temporal import utc_stamp
from .kernel_mean_context import KernelMeanBudget, KernelMeanContext
from .path_temporal_context import PathTemporalContext
from .shared_context import SharedContextRepresentation, _quote
from .signal_challengers import ChallengerUnavailable


class JoinedKernelContext(KernelMeanContext):
    def __init__(self, **kwargs):
        kwargs["budget"] = kwargs.get("budget") or KernelMeanBudget()
        PathTemporalContext.__init__(self, **kwargs)
        resolver = SharedContextRepresentation()
        resolver.metadata_, resolver.root_, resolver.budget = (
            self.metadata,
            self.root,
            self.budget,
        )
        candidates = {}
        for path in resolver._paths():
            for length in range(1, len(path) + 1):
                prefix = tuple(tuple(edge[:4]) for edge in path[:length])
                candidates[prefix] = prefix
        for plan in self.plans:
            path = tuple(tuple(edge) for edge in plan["path"])
            candidates[path] = path
        excluded = kwargs.get("excluded_columns") or {}
        self.plans, self.columns, self.maps = [], [], {}
        for path in sorted(candidates.values(), key=str):
            nodes = [self.root, *[edge[1] for edge in path]]
            if not any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            ):
                continue
            fields = []
            for node, name in enumerate(nodes[1:], 1):
                meta = self.metadata[name]
                forbidden = {
                    meta["pkey"],
                    *meta["foreign"],
                    meta["date"],
                    meta["available"],
                    *excluded.get(name, ()),
                }
                schema = pq.ParquetFile(
                    self.database / (name + ".parquet")
                ).schema_arrow
                for field in sorted(schema, key=lambda field: field.name):
                    if field.name not in forbidden and (
                        pa.types.is_integer(field.type)
                        or pa.types.is_floating(field.type)
                        or pa.types.is_decimal(field.type)
                        or pa.types.is_boolean(field.type)
                    ):
                        fields.append((node, field.name))
            if len({node for node, _ in fields}) < 2:
                continue
            self.plans.append(
                dict(
                    path=path,
                    nodes=nodes,
                    fields=fields,
                    numeric=[f"n{node}:{name}" for node, name in fields],
                    prefix=f"joined_kernel_p{len(self.plans):03d}",
                )
            )
        if not self.plans:
            raise ChallengerUnavailable(
                "No clocked joined path with numeric payload from two source instances"
            )
        if len(self.plans) > self.budget.dimensions:
            raise ChallengerUnavailable(
                "All joined paths exceed the global kernel representation capacity"
            )
        for index, plan in enumerate(self.plans):
            plan["allocation"] = self.budget.dimensions // len(self.plans) + int(
                index < self.budget.dimensions % len(self.plans)
            )
            plan["kernel_columns"] = {
                window: [
                    plan["prefix"] + "_kernel_" + window + f"_{number:03d}"
                    for number in range(plan["allocation"])
                ]
                for window in ["all", "recent"]
            }
            plan["support_columns"] = {
                window: plan["prefix"] + "_kernel_" + window + "_events"
                for window in ["all", "recent"]
            }
            plan["columns"] = [
                column
                for window in ["all", "recent"]
                for column in [
                    *plan["kernel_columns"][window],
                    plan["support_columns"][window],
                ]
            ]
            self.columns.extend(plan["columns"])
        self.audit = dict(
            strategy="joined_row_numeric_kernel_before_pooling",
            budget=asdict(self.budget),
            plans=self.plans,
            fit_maps={},
            feature_count=len(self.columns),
            all_eligible_paths=True,
            all_nonkey_numeric_fields=True,
            root_constants_retained_in_incumbent=True,
            source_labels_used=False,
            response_roles_inferred=False,
            representation="Unchanged NumericKernelMap on joined row values and normalized event age",
            global_capacity_unchanged=True,
            source_rows_sampled_for_transform=False,
        )

    @staticmethod
    def _utc_queries(requests):
        frame = requests.copy()
        frame["cutoff"] = pd.to_datetime(frame["cutoff"], utc=True).dt.tz_convert(None)
        return frame

    def fit(self, requests, *, phase_boundary):
        return super().fit(
            self._utc_queries(requests),
            phase_boundary=utc_stamp(phase_boundary).tz_convert(None),
        )

    def transform(self, requests, *, phase_boundary):
        return super().transform(
            self._utc_queries(requests),
            phase_boundary=utc_stamp(phase_boundary).tz_convert(None),
        )

    def _base_sql(self, plan, boundary):
        base = PathTemporalContext._base_sql(
            self, {**plan, "numeric": []}, utc_stamp(boundary).tz_convert(None)
        )
        head, source = base.split(" FROM ", 1)
        fields = []
        for index, (node, column) in enumerate(plan["fields"]):
            value = f"CAST(n{node}.{_quote(column)} AS DOUBLE)"
            fields.append(
                f"CASE WHEN isfinite({value}) THEN {value} ELSE NULL END AS v{index}"
            )
        return head + "," + ",".join(fields) + " FROM " + source
