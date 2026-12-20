"""Bounded mature-label trajectories, isolated from default feature families.

This is a small state/target-history representation, not another graph search
dimension. Every historical label is available only after its whole outcome
window completes. Query rows and their unknown outcomes never join history.
"""

import numpy as np
import pandas as pd


class MatureTargetTrajectory:
    def fit(
        self, history, *, entity, timestamp, target, horizon, maximum_rows=2_000_000
    ):
        horizon = pd.Timedelta(horizon)
        if pd.isna(horizon) or horizon <= pd.Timedelta(0) or maximum_rows < 1:
            raise ValueError(
                "Positive label horizon and bounded history capacity required"
            )
        if len(history) > maximum_rows:
            raise ValueError(
                "Complete unsampled label history exceeds the declared capacity"
            )
        frame = history[[entity, timestamp, target]].copy()
        if frame.isna().any().any() or frame.empty:
            raise ValueError("Complete nonempty observed label history required")
        frame[timestamp] = pd.to_datetime(frame[timestamp])
        if frame[timestamp].dt.tz is not None:
            raise ValueError("Naive exact label timestamps required")
        frame[timestamp] = frame[timestamp].astype("datetime64[ns]")
        frame[target] = pd.to_numeric(frame[target], errors="raise").astype(float)
        if not np.isfinite(frame[target]).all():
            raise ValueError("Finite observed targets required")
        grouped = frame.groupby([entity, timestamp], dropna=False)[target]
        if grouped.nunique().gt(1).any():
            raise ValueError("Conflicting labels for one entity/time")
        frame = frame.drop_duplicates([entity, timestamp]).rename(
            columns={entity: "__entity", timestamp: "__anchor", target: "__value"}
        )
        frame["__entity"] = frame["__entity"].astype(str)
        if frame.duplicated(["__entity", "__anchor"]).any():
            raise ValueError("Entity string encoding merged distinct keys")
        frame = frame.sort_values(["__entity", "__anchor"], kind="stable").reset_index(
            drop=True
        )
        frame["__ready"] = frame["__anchor"] + horizon
        groups = frame.groupby("__entity", sort=False)
        frame["mt_support"] = 1.0
        frame["mt_log_labels"] = np.log1p(groups.cumcount() + 1)
        frame["mt_latest"] = frame["__value"]
        frame["mt_latest_delta"] = groups["__value"].diff()
        for window in (3, 5, 10):
            rolling = groups["__value"].rolling(window, min_periods=1)
            for name in ("mean", "min", "max", "std"):
                value = getattr(rolling, name)()
                frame[f"mt_last{window}_{name}"] = value.reset_index(
                    level=0, drop=True
                ).reindex(frame.index)
        self.columns = [c for c in frame if c.startswith("mt_")] + [
            "mt_label_age_horizons"
        ]
        self.history = frame[
            ["__entity", "__ready", *[c for c in self.columns if c in frame]]
        ]
        self.horizon = horizon
        self.audit = dict(
            strategy="strictly_mature_observed_target_trajectory",
            labels=len(frame),
            maximum_rows=maximum_rows,
            columns=len(self.columns),
            target_window_maturity_required=True,
            history_unsampled=True,
            identifiers_emitted=False,
            query_labels_read=False,
            availability="anchor + label_horizon <= min(query_timestamp, frozen_phase_boundary)",
            current_row_excluded_by_positive_label_horizon=True,
        )
        return self

    def transform(self, requests, *, phase_boundary):
        times = pd.to_datetime(requests["__event_cutoff"])
        boundary = pd.Timestamp(phase_boundary)
        if (
            requests.empty
            or requests["__event_entity"].isna().any()
            or times.isna().any()
            or times.dt.tz is not None
            or pd.isna(boundary)
            or boundary.tz is not None
            or requests.duplicated(["__event_entity", "__event_cutoff"]).any()
        ):
            raise ValueError(
                "Complete unique naive query keys and frozen boundary required"
            )
        times = times.astype("datetime64[ns]")
        query = pd.DataFrame(
            dict(
                __entity=requests["__event_entity"].astype(str).to_numpy(),
                __ceiling=times.clip(upper=boundary).to_numpy(),
                __position=np.arange(len(requests)),
                __forecast_time=times.to_numpy(),
            )
        )
        # Prefix summaries are causal: each source row contains only that
        # entity's labels available by its own __ready timestamp.
        source = self.history.loc[self.history["__ready"] <= boundary]
        joined = pd.merge_asof(
            query.sort_values("__ceiling", kind="stable"),
            source.sort_values("__ready", kind="stable"),
            by="__entity",
            left_on="__ceiling",
            right_on="__ready",
            direction="backward",
            allow_exact_matches=True,
        )
        joined = joined.sort_values("__position", kind="stable")
        joined["mt_label_age_horizons"] = (
            joined["__forecast_time"] - joined["__ready"]
        ) / self.horizon
        output = joined.reindex(columns=self.columns).reset_index(drop=True)
        output["mt_support"] = output.mt_support.fillna(0.0)
        output["mt_log_labels"] = output.mt_log_labels.fillna(0.0)
        self.support = output.mt_support.gt(0).to_numpy()
        if (output.mt_label_age_horizons.dropna() < 0).any():
            raise ValueError("An unavailable label reached a predictor")
        self.last_audit = dict(
            query_rows=len(requests),
            supported_rows=int(self.support.sum()),
            frozen_phase_boundary=str(boundary),
            latest_eligible_label_ready_at=str(source["__ready"].max()),
            current_query_outcomes_accessed=False,
        )
        return output.astype("float32")


class CohortNormalizedHistory:
    """Entity trajectories relative to completed historical outcome cohorts."""

    @staticmethod
    def normalize(values, groups):
        """Normalize complete, released groups before any request sampling."""
        cohort_mean, cohort_std = (
            groups.transform("mean"),
            groups.transform(lambda x: x.std(ddof=0)),
        )
        return {
            "centered": values - cohort_mean,
            "standardized": (
                (values - cohort_mean) / cohort_std.replace(0, np.nan)
            ).fillna(0.0),
            "rank": (groups.rank(method="average") - 0.5) / groups.transform("size"),
        }

    def fit(
        self, history, *, entity, timestamp, target, horizon, maximum_rows=2_000_000
    ):
        # Reuse the existing full input validation before any normalization.
        checked = MatureTargetTrajectory().fit(
            history,
            entity=entity,
            timestamp=timestamp,
            target=target,
            horizon=horizon,
            maximum_rows=maximum_rows,
        )
        self.horizon = checked.horizon
        frame = history[[entity, timestamp, target]].copy()
        frame[timestamp] = pd.to_datetime(frame[timestamp]).astype("datetime64[ns]")
        frame[target] = pd.to_numeric(frame[target]).astype(float)
        frame = frame.drop_duplicates([entity, timestamp])
        groups = frame.groupby(timestamp)[target]
        normalized = self.normalize(frame[target], groups)
        self.providers = {}
        for kind, values in normalized.items():
            data = frame[[entity, timestamp]].assign(__normalized_outcome=values)
            self.providers[kind] = MatureTargetTrajectory().fit(
                data,
                entity=entity,
                timestamp=timestamp,
                target="__normalized_outcome",
                horizon=horizon,
                maximum_rows=maximum_rows,
            )
        self.cohorts = groups.agg(["mean", "count"]).reset_index()
        self.cohorts["std"] = groups.std(ddof=0).to_numpy()
        self.cohorts["__ready"] = self.cohorts[timestamp] + self.horizon
        self.cohorts = self.cohorts.rename(
            columns={
                "mean": "cn_reference_mean",
                "std": "cn_reference_std",
                "count": "cn_reference_count",
            }
        )[["__ready", "cn_reference_mean", "cn_reference_std", "cn_reference_count"]]
        self.columns = [
            f"cn_{kind}_{c}" for kind, p in self.providers.items() for c in p.columns
        ]
        self.columns += ["cn_reference_mean", "cn_reference_std", "cn_reference_count"]
        if len(self.columns) > 64:
            raise ValueError("Normalized history exceeds its declared 64-column budget")
        self.audit = dict(
            strategy="completed_cohort_normalized_entity_history",
            columns=len(self.columns),
            rows=len(frame),
            cohorts=len(self.cohorts),
            maximum_rows=maximum_rows,
            availability=checked.audit["availability"],
            normalization_targets="Fully completed historical cohorts only",
            identifiers_emitted=False,
            query_labels_read=False,
            original_target_history_family_unchanged=True,
        )
        return self

    def transform(self, requests, *, phase_boundary):
        blocks, audits, supports = [], {}, []
        for kind, provider in self.providers.items():
            values = provider.transform(requests, phase_boundary=phase_boundary)
            blocks.append(values.add_prefix(f"cn_{kind}_"))
            audits[kind] = provider.last_audit
            supports.append(provider.support.copy())
        for support in supports[1:]:
            np.testing.assert_array_equal(support, supports[0])
        self.support = supports[0]
        clock = pd.to_datetime(requests["__event_cutoff"]).astype("datetime64[ns]")
        ceiling = clock.clip(upper=pd.Timestamp(phase_boundary))
        query = pd.DataFrame(
            dict(__ceiling=ceiling.to_numpy(), __position=np.arange(len(requests)))
        )
        reference = pd.merge_asof(
            query.sort_values("__ceiling", kind="stable"),
            self.cohorts.sort_values("__ready", kind="stable"),
            left_on="__ceiling",
            right_on="__ready",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("__position", kind="stable")
        blocks.append(
            reference[
                ["cn_reference_mean", "cn_reference_std", "cn_reference_count"]
            ].reset_index(drop=True)
        )
        output = (
            pd.concat(blocks, axis=1).reindex(columns=self.columns).astype("float32")
        )
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Normalized history must be finite or genuinely missing")
        self.last_audit = dict(
            providers=audits,
            supported_rows=int(self.support.sum()),
            current_query_outcomes_accessed=False,
            frozen_phase_boundary=str(phase_boundary),
        )
        return output
