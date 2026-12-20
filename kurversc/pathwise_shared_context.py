"""Separate bounded, target-free context bases for all declared FK paths.

The global object dictionary, source population, deterministic fitting sample
and membership extraction are unchanged. Each relationship receives the same
existing rank capacity rather than competing for directions in one SVD.
No business column or preferred relationship is selected.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from .calendar_temporal import utc_stamp
from .shared_context import SharedContextRepresentation
from .signal_challengers import ChallengerUnavailable


class PathwiseSharedContext(SharedContextRepresentation):
    def __init__(
        self,
        *,
        database,
        root,
        horizon,
        temporary,
        excluded_columns=None,
        budget=None,
        maximum_output_columns=10_000,
        maximum_feature_cells=500_000_000,
    ):
        super().__init__(budget)
        self.database_, self.root_, self.temporary_ = (
            Path(database),
            root,
            Path(temporary),
        )
        self.horizon = pd.Timedelta(horizon)
        if (
            self.horizon <= pd.Timedelta(0)
            or maximum_output_columns < 1
            or maximum_feature_cells < 1
        ):
            raise ValueError("Positive horizon and representation capacities required")
        self.metadata_ = self._metadata(database)
        if root not in self.metadata_ or not isinstance(
            self.metadata_[root]["pkey"], str
        ):
            raise ChallengerUnavailable("A scalar declared root key is required")
        self.paths_ = self._paths()
        if not self.paths_:
            raise ChallengerUnavailable("No declared shared-object paths")
        self.columns = [
            f"pathwise_context_p{index:03d}_{statistic}"
            for index in range(len(self.paths_))
            for statistic in [
                *[f"z{number:03d}" for number in range(self.budget.dimensions)],
                "norm",
                "log_known_mass",
                "log_known_objects",
            ]
        ]
        self.columns += [
            "pathwise_context_log_mass",
            "pathwise_context_log_objects",
            "pathwise_context_known_fraction",
            "pathwise_context_path_coverage",
        ]
        if len(self.columns) > maximum_output_columns:
            raise ChallengerUnavailable(
                "Equal pathwise context capacities exceed the global column capacity"
            )
        self.maximum_feature_cells = maximum_feature_cells
        self.audit = dict(
            strategy="independent_declared_context_bases",
            feature_count=len(self.columns),
            all_eligible_paths=True,
            path_rank_capacity=self.budget.dimensions,
            context_keys_only=True,
            source_labels_used=False,
            semantic_roles_inferred=False,
            mathematical_rank_limits_only=True,
            source_extraction="Unchanged SharedContextRepresentation",
        )

    @staticmethod
    def _utc_queries(requests):
        frame = requests.copy()
        frame["cutoff"] = pd.to_datetime(frame["cutoff"], utc=True).dt.tz_convert(None)
        return frame

    def _matrix(self, queries):
        matrix, statistics = super()._matrix(queries)
        if getattr(self, "_capture_fitting_matrix", False):
            # Parent fitting already constructs this exact source-only matrix.
            # Reuse it instead of scanning or sampling a second population.
            self._fitting_matrix = matrix
        return matrix, statistics

    def fit(self, requests, *, phase_boundary):
        paths = self.paths_
        self._capture_fitting_matrix = True
        try:
            super().fit(
                self._utc_queries(requests),
                database=self.database_,
                root=self.root_,
                phase_boundary=utc_stamp(phase_boundary).tz_convert(None),
                temporary=self.temporary_,
            )
        finally:
            self._capture_fitting_matrix = False
        if self.paths_ != paths:
            raise ValueError("Declared context paths changed during source fitting")
        matrix = self._fitting_matrix
        self.path_models_, records = [], []
        try:
            for index, vocabulary in enumerate(self.vocabularies_):
                columns = vocabulary["column"].to_numpy(dtype=int)
                if not len(columns):
                    self.path_models_.append(None)
                    records.append(dict(path=index, dictionary=0, rank=0))
                    continue
                block = matrix[:, columns]
                tfidf = TfidfTransformer(sublinear_tf=True).fit(block)
                projector = None
                if len(columns) > 1:
                    rank = min(
                        self.budget.dimensions, len(columns) - 1, matrix.shape[0] - 1
                    )
                    projector = TruncatedSVD(
                        n_components=rank, random_state=0, n_iter=5
                    ).fit(tfidf.transform(block))
                else:
                    rank = 1
                self.path_models_.append(
                    dict(columns=columns, tfidf=tfidf, projector=projector, rank=rank)
                )
                records.append(dict(path=index, dictionary=len(columns), rank=rank))
        finally:
            del self._fitting_matrix
        self.audit.update(
            parent_source_contract=self.audit_,
            paths=records,
            source_fit_cutoffs="Observed training requests only",
            feature_count=len(self.columns),
            fixed_basis_source_matrix=True,
        )
        return self

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "path_models_"):
            raise ValueError("Fit the historical object basis before inference")
        if len(requests) * len(self.columns) > self.maximum_feature_cells:
            raise ChallengerUnavailable(
                "Pathwise context feature-cell capacity exhausted"
            )
        if self._metadata(self.database_) != self.metadata_:
            raise ValueError("Declared source key/clock schema changed")
        frame = self._query_frame(
            self._utc_queries(requests),
            utc_stamp(phase_boundary).tz_convert(None),
            allow_forecast=True,
        )
        self._connection(self.database_)
        output = np.zeros((len(frame), len(self.columns)), dtype=np.float32)
        block_width = self.budget.dimensions + 3
        try:
            for start in range(0, len(frame), self.budget.query_batch_rows):
                batch = frame.iloc[start : start + self.budget.query_batch_rows].copy()
                batch["row"] = np.arange(len(batch))
                matrix, statistics = self._matrix(batch)
                for index, model in enumerate(self.path_models_):
                    if model is None:
                        continue
                    block = matrix[:, model["columns"]]
                    weighted = model["tfidf"].transform(block)
                    projected = (
                        model["projector"].transform(weighted)
                        if model["projector"] is not None
                        else weighted.toarray()
                    ).astype(np.float32)
                    norm = np.linalg.norm(projected, axis=1)
                    projected /= np.maximum(norm[:, None], 1e-12)
                    offset = index * block_width
                    output[
                        start : start + len(batch), offset : offset + model["rank"]
                    ] = projected
                    output[
                        start : start + len(batch), offset + self.budget.dimensions
                    ] = norm
                    output[
                        start : start + len(batch), offset + self.budget.dimensions + 1
                    ] = np.log1p(np.asarray(block.sum(axis=1)).ravel())
                    output[
                        start : start + len(batch), offset + self.budget.dimensions + 2
                    ] = np.log1p(block.getnnz(axis=1))
                output[start : start + len(batch), -4:] = statistics
        finally:
            self.close()
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite pathwise context representation")
        return pd.DataFrame(output, columns=self.columns)
