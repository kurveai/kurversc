"""Experimental causal state/transition summaries of observed entity targets.

Use every available target value, for numeric regression and declared binary
classification alike. Equality, up/down changes and run lengths are generic
time-series operations. There is no chosen positive state, text prerequisite,
teacher/ranker, fixed correction weight, or minimum history-length trigger.
"""

import numpy as np
import pandas as pd

from .signal_challengers import ChallengerUnavailable


COLUMNS = [
    "observed",
    "latest",
    "previous",
    "delta",
    "latest_age",
    "ready_age",
    "run_length",
    "run_age",
    "longest_run",
    "changes",
    "up_changes",
    "down_changes",
    "same_changes",
    "current_state_seen",
    "current_state_age",
    "current_state_successors",
    "current_state_next_mean",
    "current_state_next_std",
    "current_state_leave_fraction",
    "current_direction",
    "direction_observed",
    "direction_next_mean",
    "direction_change_fraction",
    "mean_change_gap",
]


class TargetDynamics:
    def close(self):
        """Common provider interface; this in-memory representation owns no DB connection."""
        pass

    def __init__(self, history, *, horizon, maximum_feature_cells=500_000_000):
        required = ["entity", "origin", "target", "ready"]
        if set(required) - set(history):
            raise ValueError(
                "Explicit entity/origin/target/availability history required"
            )
        self.history = history[required].copy()
        self.horizon = pd.Timedelta(horizon)
        if self.horizon <= pd.Timedelta(0) or maximum_feature_cells < 1:
            raise ValueError("Positive horizon and resource budget required")
        for name in ["origin", "ready"]:
            self.history[name] = pd.to_datetime(self.history[name], utc=True)
        if (
            self.history.isna().any().any()
            or not np.isfinite(self.history.target).all()
        ):
            raise ValueError("Complete finite observed targets required")
        if (self.history.ready < self.history.origin + self.horizon).any():
            raise ValueError("Targets cannot be known before horizon completion")
        if (
            self.history.groupby(["entity", "origin", "ready"], sort=False)
            .target.nunique()
            .gt(1)
            .any()
        ):
            raise ValueError(
                "Conflicting target revisions have the same entity/origin/availability; no row-order tie-break is valid"
            )
        self.maximum_feature_cells = maximum_feature_cells
        self.columns = ["target_dynamics_" + c for c in COLUMNS]
        self.audit = dict(
            strategy="causal_target_state_transitions",
            feature_count=len(self.columns),
            observed_label_rows=len(history),
            statistics=COLUMNS,
            source="Explicitly authorized observed labels only",
            all_target_types_supported=True,
            preferred_target_state=None,
            text_gate=False,
            teacher_or_ranker=False,
            history_length_trigger=False,
            pseudocounts=None,
            origin_boundary="strict",
            availability_boundary="inclusive",
            scale="Declared prediction horizon",
            target_origin_order_preserved_when_old_labels_arrive_late=True,
        )

    def _summary(self, frame, cutoff):
        row = np.full(len(COLUMNS), np.nan, dtype=float)
        index = {name: i for i, name in enumerate(COLUMNS)}

        def put(**values):
            for name, value in values.items():
                row[index[name]] = value

        target = frame.target.to_numpy(dtype=float)
        dates = frame.origin.array.asi8
        ready = frame.ready.array.asi8
        n = len(target)
        latest = target[-1]
        step = np.diff(target)
        direction = np.sign(step)
        changes = np.r_[True, target[1:] != target[:-1]]
        starts = np.flatnonzero(changes)
        lengths = np.diff(np.r_[starts, n])
        last_start = starts[-1]

        def age(stamp):
            return (pd.Timestamp(cutoff).value - int(stamp)) / self.horizon.value

        matches = target == latest
        state_departures = matches[:-1] if n > 1 else np.zeros(0, dtype=bool)
        next_values = target[1:][state_departures]
        current_direction = direction[-1] if n > 1 else np.nan
        direction_mask = (
            direction[:-1] == current_direction if n > 2 else np.zeros(0, dtype=bool)
        )
        direction_next = target[2:][direction_mask]
        change_dates = dates[starts[1:]]
        change_gap = (
            float(np.mean(np.diff(change_dates)) / self.horizon.value)
            if len(change_dates) > 1
            else np.nan
        )
        put(
            observed=n,
            latest=latest,
            previous=target[-2] if n > 1 else np.nan,
            delta=step[-1] if n > 1 else np.nan,
            latest_age=age(dates[-1]),
            ready_age=age(ready[-1]),
            run_length=lengths[-1],
            run_age=age(dates[last_start]),
            longest_run=lengths.max(),
            changes=(step != 0).sum(),
            up_changes=(step > 0).sum(),
            down_changes=(step < 0).sum(),
            same_changes=(step == 0).sum(),
            current_state_seen=matches.sum(),
            current_state_age=age(dates[np.flatnonzero(matches)[0]]),
            current_state_successors=len(next_values),
            current_state_next_mean=float(next_values.mean())
            if len(next_values)
            else np.nan,
            current_state_next_std=float(next_values.std())
            if len(next_values)
            else np.nan,
            current_state_leave_fraction=float(np.mean(next_values != latest))
            if len(next_values)
            else np.nan,
            current_direction=current_direction,
            direction_observed=len(direction_next),
            direction_next_mean=float(direction_next.mean())
            if len(direction_next)
            else np.nan,
            direction_change_fraction=float(
                np.mean(direction[1:][direction_mask] != current_direction)
            )
            if len(direction_next)
            else np.nan,
            mean_change_gap=change_gap,
        )
        return row

    def transform(self, requests, *, phase_boundary):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        if len(requests) * len(self.columns) > self.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Target-dynamics feature-cell capacity exhausted"
            )
        query = requests.reset_index(drop=True).copy()
        query.cutoff = pd.to_datetime(query.cutoff, utc=True)
        boundary = pd.Timestamp(phase_boundary)
        boundary = (
            boundary.tz_localize("UTC")
            if boundary.tzinfo is None
            else boundary.tz_convert("UTC")
        )
        output = pd.DataFrame(
            np.nan, index=query.index, columns=self.columns, dtype=np.float32
        )
        count_columns = [
            "observed",
            "changes",
            "up_changes",
            "down_changes",
            "same_changes",
            "current_state_seen",
            "current_state_successors",
            "direction_observed",
        ]
        output.loc[:, ["target_dynamics_" + c for c in count_columns]] = 0.0
        for cutoff, positions in query.groupby("cutoff", sort=True).indices.items():
            known = min(pd.Timestamp(cutoff), boundary)
            block = query.iloc[positions]
            visible = self.history.loc[
                self.history.origin.lt(pd.Timestamp(cutoff))
                & self.history.ready.le(known)
                & self.history.entity.isin(block.entity)
            ]
            visible = visible.sort_values(
                ["origin", "ready"], kind="stable"
            ).drop_duplicates(["entity", "origin"], keep="last")
            lookup = {
                key: self._summary(group, cutoff)
                for key, group in visible.groupby("entity", sort=False)
            }
            for entity, rows in block.groupby("entity", sort=False).indices.items():
                if entity in lookup:
                    output.loc[positions[rows], :] = lookup[entity].astype(np.float32)
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite target-dynamics output")
        return output
