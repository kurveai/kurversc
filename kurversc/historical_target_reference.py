"""A parameter-free reference for the existing historical-target signal.

These are ordinary count/moment/state aggregates of observed training labels.
They provide a full-fidelity check when sampled graph selection omitted that
relation. No text rule, target type, special event role, window menu, teacher,
ranker or task-name dispatch is used. Not enabled in the default recipe.
"""

import numpy as np
import pandas as pd


class HistoricalTargetReference:
    columns = (
        "prior_target_count",
        "prior_target_mean",
        "prior_target_std",
        "prior_target_minimum",
        "prior_target_maximum",
        "prior_target_latest",
        "prior_target_origin_age_horizons",
        "prior_target_available_age_horizons",
    )

    def __init__(
        self,
        history,
        *,
        entity,
        timestamp,
        target,
        available_at,
        horizon,
        phase_boundary,
    ):
        fields = [entity, timestamp, target, available_at]
        if len(set(fields)) != 4 or history[fields].isna().any().any():
            raise ValueError(
                "Complete distinct identity, origin, target and availability fields required"
            )
        self.horizon = pd.Timedelta(horizon)
        self.phase_boundary = pd.Timestamp(phase_boundary)
        frame = (
            history[fields]
            .rename(
                columns=dict(zip(fields, ["entity", "origin", "target", "available"]))
            )
            .copy()
        )
        frame.origin = pd.to_datetime(frame.origin)
        frame.available = pd.to_datetime(frame.available)
        frame.target = frame.target.astype(float)
        if (
            self.horizon <= pd.Timedelta(0)
            or (frame.available < frame.origin + self.horizon).any()
        ):
            raise ValueError(
                "Targets must complete their positive prediction horizon before availability"
            )
        if (
            frame.duplicated(["entity", "origin"]).any()
            or not np.isfinite(frame.target).all()
        ):
            raise ValueError(
                "Unique entity/origin rows and finite numeric historical targets required"
            )
        codes = pd.factorize(frame.entity, sort=False)[0]
        frame["__group"] = codes
        frame = frame.sort_values(
            ["__group", "available", "origin"], kind="stable"
        ).reset_index(drop=True)
        grouped = frame.groupby("__group", sort=False)
        frame["__count"] = grouped.cumcount() + 1
        frame["__total"] = grouped.target.cumsum()
        frame["__square"] = frame.target**2
        frame["__square"] = frame.groupby("__group", sort=False)["__square"].cumsum()
        frame["__low"] = grouped.target.cummin()
        frame["__high"] = grouped.target.cummax()
        maximum_origin = grouped.origin.cummax()
        latest = pd.Series(np.arange(len(frame)), index=frame.index).where(
            frame.origin.eq(maximum_origin)
        )
        latest = (
            latest.groupby(frame["__group"], sort=False).ffill().astype(int).to_numpy()
        )
        frame["__latest"] = frame.target.to_numpy()[latest]
        frame["__latest_origin"] = frame.origin.to_numpy()[latest]
        frame["__latest_available"] = frame.available.to_numpy()[latest]
        self.statistics = frame.drop(
            columns=["target", "origin", "__group"]
        ).sort_values("available", kind="stable")

    def transform(self, requests):
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete explicit entity/cutoff requests required")
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        frame["__boundary"] = frame.cutoff.mask(
            frame.cutoff > self.phase_boundary, self.phase_boundary
        )
        frame["__query_row"] = np.arange(len(frame))
        left, right = (
            frame.sort_values("__boundary", kind="stable"),
            self.statistics.copy(deep=False),
        )
        # Object-typed join keys preserve identifier equality without rounding
        # large integers or trying to infer semantic roles from key values.
        left.entity = left.entity.astype(object)
        right = right.assign(entity=right.entity.astype(object))
        merged = pd.merge_asof(
            left,
            right,
            left_on="__boundary",
            right_on="available",
            by="entity",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("__query_row", kind="stable")
        count = merged["__count"].fillna(0).to_numpy()
        mean = merged["__total"].to_numpy() / np.where(count > 0, count, np.nan)
        scale = self.horizon.total_seconds()
        output = np.column_stack(
            [
                count,
                mean,
                np.sqrt(
                    np.maximum(
                        merged["__square"].to_numpy()
                        / np.where(count > 0, count, np.nan)
                        - mean**2,
                        0,
                    )
                ),
                merged["__low"],
                merged["__high"],
                merged["__latest"],
                (merged.cutoff - merged["__latest_origin"]).dt.total_seconds() / scale,
                (merged.cutoff - merged["__latest_available"]).dt.total_seconds()
                / scale,
            ]
        )
        if np.isinf(output).any():
            raise ValueError("Nonfinite historical-target statistics")
        return pd.DataFrame(output, columns=self.columns)
