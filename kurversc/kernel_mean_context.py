"""Label-free kernel means of raw, time-marked relational payloads.

Marginals and pairwise moments can lose higher-order dependence. A bounded
Nyström map is applied BEFORE root pooling, approximating a joint-distribution
representation. All numeric fields and clocked owned paths participate. The
bandwidth and numeric scales use only initial, strictly historical source rows.
No predictive target, selected response field, teacher or task type is used.
"""

from dataclasses import asdict, dataclass
import hashlib
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist, pdist

from .path_temporal_context import PathTemporalBudget, PathTemporalContext
from .shared_context import SharedContextRepresentation, _quote
from .signal_challengers import ChallengerUnavailable


class NumericKernelMap:
    """Deterministic landmarks, empirical mid-CDFs and data-derived bandwidth."""

    def fit(self, frame, *, dimensions, bounded_columns=()):
        if frame.empty or dimensions < 1 or not frame.columns.is_unique:
            raise ValueError("Nonempty numeric corpus and positive capacity required")
        self.columns = list(frame)
        self.bounded_columns = set(bounded_columns)
        if not self.bounded_columns <= set(self.columns):
            raise ValueError("Declared bounded columns are missing")
        array = frame.to_numpy(dtype=float, na_value=np.nan)
        self.observed = [np.sort(column[np.isfinite(column)]) for column in array.T]
        scaled = self._scale(frame)
        unique = np.unique(scaled, axis=0)
        order = np.argsort(
            pd.util.hash_pandas_object(pd.DataFrame(unique), index=False).to_numpy(),
            kind="stable",
        )
        sample = unique[order[:512]]
        distances = pdist(sample, "sqeuclidean") if len(sample) > 1 else np.array([])
        distances = distances[distances > 0]
        self.gamma = 1 / (2 * float(np.median(distances))) if len(distances) else 1.0
        self.anchors = unique[order[:dimensions]]
        gram = np.exp(-self.gamma * cdist(self.anchors, self.anchors, "sqeuclidean"))
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        tolerance = max(float(eigenvalues.max()), 0.0) * len(gram) * np.finfo(float).eps
        keep = eigenvalues > tolerance
        self.normalizer = (
            eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])
        ) @ eigenvectors[:, keep].T
        self.audit = dict(
            source_rows=len(frame),
            distinct_scaled_rows=len(unique),
            input_columns=self.columns,
            dimensions=len(self.anchors),
            effective_rank=int(keep.sum()),
            gamma=self.gamma,
            scale="Empirical mid-CDF plus missing indicators; declared bounded coordinates remain on their native scale",
            bounded_columns=sorted(self.bounded_columns),
            bandwidth="Median positive source-row squared distance",
            landmarks="Content-hashed distinct source rows",
            predictive_labels_used=False,
            landmark_sha256=hashlib.sha256(self.anchors.tobytes()).hexdigest(),
        )
        return self

    def _scale(self, frame):
        if list(frame) != self.columns:
            raise ValueError("Frozen numeric payload schema changed")
        raw = frame.to_numpy(dtype=float, na_value=np.nan)
        result = np.zeros((len(frame), 2 * raw.shape[1]))
        for index, observed in enumerate(self.observed):
            values = raw[:, index]
            finite = np.isfinite(values)
            result[:, 2 * index] = 0.5
            if self.columns[index] in self.bounded_columns:
                if ((values[finite] < 0) | (values[finite] > 1)).any():
                    raise ValueError("Declared bounded coordinates must lie in [0,1]")
                result[finite, 2 * index] = values[finite]
            elif len(observed):
                low = np.searchsorted(observed, values[finite], side="left")
                high = np.searchsorted(observed, values[finite], side="right")
                result[finite, 2 * index] = (low + high) / (2 * len(observed))
            result[:, 2 * index + 1] = ~finite
        return result

    def transform(self, frame):
        scaled = self._scale(frame)
        kernel = np.exp(-self.gamma * cdist(scaled, self.anchors, "sqeuclidean"))
        values = (kernel @ self.normalizer).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite joint kernel map")
        return values


@dataclass(frozen=True)
class KernelMeanBudget(PathTemporalBudget):
    dimensions: int = 128
    fit_source_rows: int = 50_000
    source_batch_rows: int = 8192


class KernelMeanContext(PathTemporalContext):
    def __init__(self, **kwargs):
        kwargs["budget"] = kwargs.get("budget") or KernelMeanBudget()
        super().__init__(**kwargs)
        if len(self.plans) > self.budget.dimensions:
            raise ChallengerUnavailable(
                "Owned paths exceed joint representation capacity"
            )
        self.columns = []
        self.maps = {}
        for index, plan in enumerate(self.plans):
            plan["allocation"] = self.budget.dimensions // len(self.plans) + int(
                index < self.budget.dimensions % len(self.plans)
            )
            plan["kernel_columns"] = {
                window: [
                    plan["prefix"] + "_kernel_" + window + f"_{i:03d}"
                    for i in range(plan["allocation"])
                ]
                for window in ["all", "recent"]
            }
            plan["support_columns"] = {
                window: plan["prefix"] + "_kernel_" + window + "_events"
                for window in ["all", "recent"]
            }
            plan["columns"] = [
                name
                for window in ["all", "recent"]
                for name in [
                    *plan["kernel_columns"][window],
                    plan["support_columns"][window],
                ]
            ]
            self.columns.extend(plan["columns"])
        self.audit.update(
            strategy="raw_path_kernel_mean",
            budget=asdict(self.budget),
            feature_count=len(self.columns),
            representation="Nyström joint numeric payload + continuous horizon-normalized age, pooled before root reduction",
            prediction_target_used=False,
            all_paths_considered=True,
            source_rows_sampled_for_transform=False,
            global_dimensions_shared_equally_across_paths=True,
            fit_maps={},
        )

    def _payload(self, frame, cutoff):
        columns = [c for c in frame if c.startswith("v")]
        payload = frame[columns].astype(float).copy()
        age = (
            pd.Timestamp(cutoff) - pd.to_datetime(frame["__clock"])
        ).dt.total_seconds() / self.horizon.total_seconds()
        payload["horizon_age_fraction"] = age / (1 + age)
        return payload

    def fit(self, requests, *, phase_boundary):
        if (
            list(requests) != ["entity", "cutoff"]
            or requests.empty
            or requests.isna().any().any()
        ):
            raise ValueError("Complete initial source queries required")
        dates = pd.to_datetime(requests.cutoff)
        if dates.nunique() != 1 or dates.max() > pd.Timestamp(phase_boundary):
            raise ValueError(
                "One initial training cutoff within the source boundary required"
            )
        cutoff = dates.iloc[0]
        self.fit_cutoff = cutoff
        keys = requests.drop_duplicates("entity").copy()
        self._connection()
        self._con.register("path_queries", keys)
        try:
            for index, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE path_base AS "
                    + self._base_sql(plan, cutoff)
                )
                fields = [
                    "__owner",
                    "__clock",
                    *[f"v{i}" for i in range(len(plan["numeric"]))],
                ]
                # Resource-only sampling: every path and payload field remains
                # represented; no predictive labels or column roles enter it.
                quota = max(1, self.budget.fit_source_rows // len(self.plans))
                sample = self._run(
                    "SELECT "
                    + ",".join(_quote(c) for c in fields)
                    + " FROM path_base ORDER BY hash("
                    + ",".join(_quote(c) for c in fields)
                    + "),"
                    + ",".join(_quote(c) for c in fields)
                    + f" LIMIT {quota}",
                    frame=True,
                )
                if sample.empty:
                    self.audit["fit_maps"][str(index)] = dict(
                        available=False, reason="No initial source rows"
                    )
                    continue
                model = NumericKernelMap().fit(
                    self._payload(sample, cutoff),
                    dimensions=plan["allocation"],
                    bounded_columns=["horizon_age_fraction"],
                )
                self.maps[index] = model
                self.audit["fit_maps"][str(index)] = model.audit
        finally:
            self.close()
        if not self.maps:
            raise ChallengerUnavailable(
                "No initial source rows for a joint payload basis"
            )
        self.audit["fit_cutoff"] = str(cutoff)
        return self

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit a historical joint basis before inference")
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff queries required")
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        if frame.cutoff.min() < self.fit_cutoff:
            raise ValueError("Queries precede the frozen source basis")
        if len(frame) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable("Kernel-mean feature-cell capacity exhausted")
        output = pd.DataFrame(
            0.0, index=frame.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
                block = frame.iloc[positions].copy()
                roots = pd.Index(pd.unique(block.entity))
                row_positions = roots.get_indexer(block.entity)
                self._con.register("path_queries", pd.DataFrame(dict(entity=roots)))
                for index, plan in enumerate(self.plans):
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE path_base AS "
                        + self._base_sql(
                            plan,
                            min(pd.Timestamp(cutoff), pd.Timestamp(phase_boundary)),
                        )
                    )
                    model = self.maps.get(index)
                    width = len(model.anchors) if model is not None else 0
                    sums = {
                        window: np.zeros((len(roots), width), dtype=np.float64)
                        for window in ["all", "recent"]
                    }
                    counts = {
                        window: np.zeros(len(roots), dtype=np.int64)
                        for window in ["all", "recent"]
                    }
                    fields = [
                        "__owner",
                        "__clock",
                        *[f"v{i}" for i in range(len(plan["numeric"]))],
                    ]

                    def consume(cursor):
                        for batch in cursor.fetch_record_batch(
                            self.budget.source_batch_rows
                        ):
                            if time.monotonic() >= self._deadline:
                                raise ChallengerUnavailable(
                                    "Kernel-mean source operation budget exhausted"
                                )
                            rows = batch.to_pandas()
                            owners = roots.get_indexer(rows["__owner"])
                            if (owners < 0).any():
                                raise ValueError(
                                    "Joint source rows escaped the requested roots"
                                )
                            vectors = (
                                model.transform(self._payload(rows, cutoff))
                                if model is not None
                                else np.zeros((len(rows), 0))
                            )
                            recent = (
                                pd.to_datetime(rows["__clock"])
                                .ge(pd.Timestamp(cutoff) - self.horizon)
                                .to_numpy()
                            )
                            for window, keep in [
                                ("all", np.ones(len(rows), dtype=bool)),
                                ("recent", recent),
                            ]:
                                selected = owners[keep]
                                counts[window] += np.bincount(
                                    selected, minlength=len(roots)
                                )
                                if width and len(selected):
                                    unique, inverse = np.unique(
                                        selected, return_inverse=True
                                    )
                                    membership = sparse.csr_matrix(
                                        (
                                            np.ones(len(selected)),
                                            (inverse, np.arange(len(selected))),
                                        ),
                                        shape=(len(unique), len(selected)),
                                    )
                                    sums[window][unique] += membership @ vectors[keep]

                    SharedContextRepresentation._run(
                        self,
                        "SELECT "
                        + ",".join(_quote(c) for c in fields)
                        + " FROM path_base ORDER BY "
                        + ",".join(_quote(c) for c in fields),
                        consume,
                    )
                    for window in ["all", "recent"]:
                        if width:
                            values = (
                                sums[window] / np.maximum(counts[window][:, None], 1)
                            ).astype(np.float32)
                            output.loc[
                                positions, plan["kernel_columns"][window][:width]
                            ] = values[row_positions]
                        output.loc[positions, plan["support_columns"][window]] = counts[
                            window
                        ][row_positions].astype(np.float32)
                    self._run("DROP TABLE path_base")
        finally:
            self.close()
        if not np.isfinite(output.to_numpy()).all():
            raise ValueError("Nonfinite kernel mean")
        return output
