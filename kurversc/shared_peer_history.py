"""Experimental mature-label moments on every declared shared-object path.

The dictionary and path plan are label-free and frozen by the context encoder.
Latest observations are filtered for maturity BEFORE target-blind sampling.
Every group subtracts the querying root's own contribution. No response role,
task-name dispatch, fixed blend, or hand-selected shrinkage constant is used.
"""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .signal_challengers import ChallengerUnavailable


@dataclass(frozen=True)
class SharedPeerBudget:
    maximum_history_roots: int = 50_000
    maximum_membership_pairs: int = 32_000_000
    snapshot_cache_entries: int = 1


NAMES = (
    "mean",
    "minimum",
    "maximum",
    "between_group_std",
    "pooled_mean",
    "support_mean",
    "support_sum",
    "groups",
    "supported_groups",
    "coverage",
)


class SharedPeerHistory:
    """Both classification and regression use the same point-in-time moments.

    Original label timestamps must precede the query. Completed label horizons
    may become available exactly at it, matching the established two-clock
    task contract. Source event timestamps remain strictly earlier whenever
    their declared source clock is strict. Future labels cannot displace past
    labels in a resource-limited sample.
    """

    def __init__(
        self,
        encoder,
        history,
        *,
        entity,
        timestamp,
        target,
        available_at,
        label_horizon,
        database,
        phase_boundary,
        budget=None,
    ):
        self.encoder = encoder
        self.budget = budget or SharedPeerBudget()
        if (
            min(
                self.budget.maximum_history_roots,
                self.budget.maximum_membership_pairs,
                self.budget.snapshot_cache_entries,
            )
            < 1
        ):
            raise ValueError("Positive shared-peer resource budgets required")
        fields = [entity, timestamp, target, available_at]
        if len(set(fields)) != 4 or history[fields].isna().any().any():
            raise ValueError(
                "Complete distinct identity, origin, outcome and maturity fields required"
            )
        frame = (
            history[fields]
            .rename(
                columns=dict(zip(fields, ["entity", "cutoff", "target", "available"]))
            )
            .copy()
        )
        frame.cutoff = pd.to_datetime(frame.cutoff)
        frame.available = pd.to_datetime(frame.available)
        horizon = pd.Timedelta(label_horizon)
        if (
            horizon <= pd.Timedelta(0)
            or (frame.available < frame.cutoff + horizon).any()
        ):
            raise ValueError(
                "Label availability must follow the complete positive prediction horizon"
            )
        if (
            frame.duplicated(["entity", "cutoff"]).any()
            or not np.isfinite(frame.target.to_numpy(dtype=float)).all()
        ):
            raise ValueError(
                "Unique entity/origin observations with finite targets required"
            )
        if encoder._metadata(database) != encoder.metadata_:
            raise ValueError("Shared-peer source schema changed")
        self.history = frame
        self.database = database
        self.phase_boundary = pd.Timestamp(phase_boundary)
        self._snapshots = OrderedDict()
        self.audit = []
        self.columns = [
            "shared_peer_prior",
            "shared_peer_log_population",
            *[
                f"shared_peer_p{i:03d}_{name}"
                for i in range(len(encoder.paths_))
                for name in NAMES
            ],
        ]

    def _latest(self, cutoff):
        cutoff = min(pd.Timestamp(cutoff), self.phase_boundary)
        eligible = self.history.loc[
            self.history.cutoff.lt(cutoff) & self.history.available.le(cutoff)
        ]
        latest = eligible.sort_values(
            ["available", "cutoff", "entity"], kind="stable"
        ).drop_duplicates("entity", keep="last")
        if len(latest) > self.budget.maximum_history_roots:
            hashes = pd.util.hash_pandas_object(
                latest[["entity"]], index=False
            ).to_numpy()
            positions = np.argsort(hashes, kind="stable")[
                : self.budget.maximum_history_roots
            ]
            latest = latest.iloc[positions]
        return latest.sort_values("entity", kind="stable").reset_index(drop=True)

    def _memberships(self, requests):
        if requests.empty:
            return sparse.csr_matrix(
                (0, self.encoder.vocabulary_size_), dtype=np.float32
            )
        frame = self.encoder._query_frame(requests, self.phase_boundary)
        self.encoder._connection(self.database)
        matrices = []
        pairs = 0
        try:
            for start in range(0, len(frame), self.encoder.budget.query_batch_rows):
                block = frame.iloc[
                    start : start + self.encoder.budget.query_batch_rows
                ].copy()
                block["row"] = np.arange(len(block))
                matrix, _ = self.encoder._matrix(block)
                matrix.data[:] = 1.0
                pairs += matrix.nnz
                if pairs > self.budget.maximum_membership_pairs:
                    raise ChallengerUnavailable(
                        "Shared-peer membership capacity exhausted"
                    )
                matrices.append(matrix)
        finally:
            self.encoder.close()
        return (
            sparse.vstack(matrices, format="csr")
            if matrices
            else sparse.csr_matrix((0, self.encoder.vocabulary_size_), dtype=np.float32)
        )

    def _snapshot(self, cutoff):
        if cutoff in self._snapshots:
            self._snapshots.move_to_end(cutoff)
            return self._snapshots[cutoff]
        latest = self._latest(cutoff)
        matrix = self._memberships(latest[["entity", "cutoff"]])
        target = latest.target.to_numpy(dtype=float)
        record = dict(
            history=latest,
            matrix=matrix,
            count=np.asarray(matrix.sum(axis=0)).ravel(),
            total=np.asarray(matrix.T @ target).ravel(),
        )
        self._snapshots[cutoff] = record
        while len(self._snapshots) > self.budget.snapshot_cache_entries:
            self._snapshots.popitem(last=False)
        self.audit.append(
            dict(
                cutoff=str(cutoff),
                sampled_roots=len(latest),
                memberships=matrix.nnz,
                source_eligible_rows=int(
                    (
                        self.history.cutoff.lt(cutoff)
                        & self.history.available.le(cutoff)
                    ).sum()
                ),
                sampled_after_maturity=True,
                latest_per_root=True,
                own_root_excluded=True,
            )
        )
        return record

    @staticmethod
    def _readout(query, own, own_target, record, *, start, end, prior):
        matrix = query[:, start:end].tocsr()
        own = own[:, start:end].tocsr()
        n = len(prior)
        output = np.full((n, len(NAMES)), np.nan, dtype=np.float32)
        output[:, 5:] = 0.0
        row = np.repeat(np.arange(n), np.diff(matrix.indptr))
        column = matrix.indices
        if not len(column):
            return output
        flag = np.asarray(own[row, column]).reshape(-1) > 0
        count = record["count"][start:end][column] - flag
        total = record["total"][start:end][column] - flag * own_target[row]
        supported = count > 0
        valid_row = row[supported]
        mean = total[supported] / count[supported]
        groups = np.bincount(row, minlength=n)
        supported_groups = np.bincount(valid_row, minlength=n)

        def reduced(values):
            return np.bincount(valid_row, weights=values, minlength=n)

        sums = reduced(mean)
        squares = reduced(mean**2)
        positive = supported_groups > 0
        averages = sums / np.maximum(supported_groups, 1)
        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        np.minimum.at(low, valid_row, mean)
        np.maximum.at(high, valid_row, mean)
        support_sum = np.bincount(row, weights=count, minlength=n)
        pooled = np.bincount(row, weights=total, minlength=n) / np.maximum(
            support_sum, 1
        )
        output[positive, 0] = averages[positive]
        output[positive, 1] = low[positive]
        output[positive, 2] = high[positive]
        output[positive, 3] = np.sqrt(
            np.maximum(
                squares[positive] / supported_groups[positive]
                - averages[positive] ** 2,
                0,
            )
        )
        output[positive, 4] = pooled[positive]
        output[:, 5] = support_sum / np.maximum(groups, 1)
        output[:, 6] = support_sum
        output[:, 7] = groups
        output[:, 8] = supported_groups
        output[:, 9] = supported_groups / np.maximum(groups, 1)
        return output

    def transform(self, requests):
        frame = self.encoder._query_frame(
            requests, self.phase_boundary, allow_forecast=True
        ).drop(columns="row")
        output = np.full((len(frame), len(self.columns)), np.nan, dtype=np.float32)
        for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
            cutoff = pd.Timestamp(cutoff)
            snapshot = self._snapshot(cutoff)
            history = snapshot["history"]
            block = frame.iloc[positions].reset_index(drop=True)
            matrix = self._memberships(block)
            if len(history):
                lookup = pd.Series(np.arange(len(history)), index=history.entity)
                indices = block.entity.map(lookup).fillna(-1).to_numpy(dtype=int)
                valid = indices >= 0
                own = (
                    snapshot["matrix"][np.maximum(indices, 0)]
                    .multiply(valid[:, None])
                    .tocsr()
                )
                targets = history.target.to_numpy(dtype=float)
                own_target = np.where(valid, targets[np.maximum(indices, 0)], 0.0)
                count = len(history) - valid.astype(int)
                prior = np.where(
                    count > 0,
                    (targets.sum() - own_target) / np.maximum(count, 1),
                    np.nan,
                )
            else:
                own = sparse.csr_matrix(matrix.shape)
                own_target = np.zeros(len(block))
                count = np.zeros(len(block))
                prior = np.full(len(block), np.nan)
            output[positions, 0] = prior
            output[positions, 1] = np.log1p(count)
            for index, vocabulary in enumerate(self.encoder.vocabularies_):
                if len(vocabulary):
                    start, end = (
                        int(vocabulary.column.min()),
                        int(vocabulary.column.max()) + 1,
                    )
                else:
                    start, end = 0, 0
                result = self._readout(
                    matrix, own, own_target, snapshot, start=start, end=end, prior=prior
                )
                output[
                    positions, 2 + index * len(NAMES) : 2 + (index + 1) * len(NAMES)
                ] = result
        if np.isinf(output).any():
            raise ValueError("Nonfinite shared-peer moments")
        return pd.DataFrame(output, columns=self.columns)
