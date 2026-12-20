"""Experimental label-free compression of relational string payloads.

Every scalar string field on every eligible declared path participates. A
historically fitted TF-IDF/SVD basis is applied to source rows before pooling;
this retains lexical/category content discarded by counts and string lengths.
No text-length rule, business-role guess, selected binary response, predictive
teacher, target label, task type, or earlier-stage admission is consulted.
"""

from dataclasses import asdict, dataclass
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .path_temporal_context import PathTemporalBudget, PathTemporalContext
from .shared_context import SharedContextRepresentation, _quote
from .signal_challengers import ChallengerUnavailable


@dataclass(frozen=True)
class PathPayloadBudget(PathTemporalBudget):
    dimensions: int = 128
    vocabulary: int = 16384
    fit_source_rows: int = 50_000
    source_batch_rows: int = 2048


class StringPayloadMap:
    """Unsupervised, bounded lexical/category basis with no field exclusion."""

    @staticmethod
    def documents(frame):
        # Names are not tokens or inferred semantic roles. Each observed value
        # participates; opaque hashes remain ordinary nominal values.
        result = pd.Series("", index=frame.index, dtype=object)
        for column in frame:
            result = result + "\n" + frame[column].fillna("").astype(str)
        return result.to_numpy()

    def fit(self, frame, *, dimensions, vocabulary):
        self.columns = list(frame)
        documents = self.documents(frame)
        # A source-order invariant corpus also fixes randomized SVD's input.
        documents = np.array(sorted(set(documents)))
        self.vectorizer = TfidfVectorizer(
            max_features=vocabulary,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float64,
        )
        try:
            matrix = self.vectorizer.fit_transform(documents)
        except ValueError as error:
            if "empty vocabulary" not in str(error):
                raise
            raise ChallengerUnavailable(
                "Initial historical string corpus has no tokens"
            ) from error
        width = min(dimensions, matrix.shape[0], matrix.shape[1])
        if width < 1:
            raise ChallengerUnavailable("No historical string basis available")
        self.projector = None
        if matrix.shape[1] > 1:
            self.projector = TruncatedSVD(n_components=width, random_state=0)
            self.projector.fit(matrix)
        self.width = width
        self.audit = dict(
            source_rows=len(frame),
            distinct_documents=len(documents),
            fields=len(self.columns),
            vocabulary=len(self.vectorizer.vocabulary_),
            dimensions=width,
            representation="Word/category TF-IDF followed by unsupervised SVD",
            target_labels_used=False,
            text_length_or_cardinality_gate=False,
        )
        return self

    def transform(self, frame):
        if list(frame) != self.columns:
            raise ValueError("Frozen string payload schema changed")
        matrix = self.vectorizer.transform(self.documents(frame))
        values = (
            self.projector.transform(matrix)
            if self.projector is not None
            else matrix.toarray()
        )
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite lexical payload map")
        return values.astype(np.float32)


class PathPayloadContext(PathTemporalContext):
    """Owned paths followed by lookups, with raw clocks retained until pooling."""

    def __init__(self, **kwargs):
        kwargs["budget"] = kwargs.get("budget") or PathPayloadBudget()
        super().__init__(**kwargs)
        resolver = SharedContextRepresentation()
        resolver.metadata_ = self.metadata
        resolver.root_ = self.root
        resolver.budget = self.budget
        # Include owned intermediate paths as well as terminal FK lookups.
        candidates = {(): ()}
        for path in resolver._paths():
            for length in range(1, len(path) + 1):
                prefix = path[:length]
                candidates[tuple(tuple(edge) for edge in prefix)] = prefix
        for plan in self.plans:
            path = tuple(
                (*edge, True, (edge[1], edge[3], edge[0], edge[2]))
                for edge in plan["path"]
            )
            candidates[tuple(tuple(edge) for edge in path)] = path
        excluded = kwargs.get("excluded_columns") or {}
        plans = []
        for path in sorted(candidates.values(), key=str):
            nodes = [self.root, *[edge[1] for edge in path]]
            table = nodes[-1]
            meta = self.metadata[table]
            if not any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            ):
                continue
            forbidden = {
                meta["pkey"],
                *meta["foreign"],
                meta["date"],
                meta["available"],
                *excluded.get(table, ()),
            }
            schema = pq.ParquetFile(self.database / (table + ".parquet")).schema_arrow
            strings = sorted(
                field.name
                for field in schema
                if field.name not in forbidden
                and (
                    pa.types.is_string(field.type)
                    or pa.types.is_large_string(field.type)
                    or (
                        pa.types.is_dictionary(field.type)
                        and pa.types.is_string(field.type.value_type)
                    )
                )
            )
            if not strings:
                continue
            plans.append(
                dict(
                    path=tuple(edge[:4] for edge in path),
                    nodes=nodes,
                    strings=strings,
                    prefix=f"path_payload_p{len(plans):03d}",
                )
            )
        if not plans:
            raise ChallengerUnavailable(
                "No scalar string payload on a clocked declared path"
            )
        if len(plans) > self.budget.dimensions:
            raise ChallengerUnavailable(
                "String paths exceed the global representation capacity"
            )
        self.plans = plans
        self.maps = {}
        self.columns = []
        for index, plan in enumerate(plans):
            plan["allocation"] = self.budget.dimensions // len(plans) + int(
                index < self.budget.dimensions % len(plans)
            )
            plan["vocabulary"] = max(1, self.budget.vocabulary // len(plans))
            plan["readouts"] = {
                readout: [
                    plan["prefix"] + "_" + readout + f"_{i:03d}"
                    for i in range(plan["allocation"])
                ]
                for readout in [
                    "all_mean",
                    "all_max",
                    "recent_mean",
                    "recent_max",
                    "latest_mean",
                ]
            }
            plan["supports"] = {
                window: plan["prefix"] + "_" + window + "_events"
                for window in ["all", "recent"]
            }
            plan["columns"] = [
                c for names in plan["readouts"].values() for c in names
            ] + list(plan["supports"].values())
            self.columns.extend(plan["columns"])
        self.audit = dict(
            strategy="raw_relational_string_payload",
            budget=asdict(self.budget),
            plans=plans,
            all_scalar_string_fields_considered=True,
            all_eligible_paths_considered=True,
            source_transform_sampling=False,
            task_type_used=False,
            target_labels_used=False,
            text_length_or_cardinality_gate=False,
            semantic_role_inference=False,
            fit_maps={},
            feature_count=len(self.columns),
        )

    def _base_sql(self, plan, boundary):
        # Reuse the tested path joins and visibility predicates, replacing only
        # the numeric SELECT payload with all scalar string fields.
        base = super()._base_sql({**plan, "numeric": []}, boundary)
        head, source = base.split(" FROM ", 1)
        fields = [
            f"CAST(n{len(plan['path'])}.{_quote(column)} AS VARCHAR) AS s{index}"
            for index, column in enumerate(plan["strings"])
        ]
        return head + "," + ",".join(fields) + " FROM " + source

    def _make_mapper(self, index):
        return StringPayloadMap()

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
        self._connection()
        self._con.register("path_queries", requests.drop_duplicates("entity"))
        try:
            for index, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE path_base AS "
                    + self._base_sql(plan, cutoff)
                )
                columns = [f"s{i}" for i in range(len(plan["strings"]))]
                fields = ["__owner", "__clock", *columns]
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
                        available=False, reason="No initial historical source rows"
                    )
                    continue
                try:
                    model = self._make_mapper(index).fit(
                        sample[columns],
                        dimensions=plan["allocation"],
                        vocabulary=plan["vocabulary"],
                    )
                except ChallengerUnavailable as error:
                    self.audit["fit_maps"][str(index)] = dict(
                        available=False, reason=str(error)
                    )
                    continue
                self.maps[index] = model
                self.audit["fit_maps"][str(index)] = model.audit
        finally:
            self.close()
        if not self.maps:
            raise ChallengerUnavailable(
                "No initial historical string basis on any path"
            )
        self.audit["fit_cutoff"] = str(cutoff)
        return self

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit a historical string basis before inference")
        if list(requests) != ["entity", "cutoff"] or requests.isna().any().any():
            raise ValueError("Complete entity/cutoff requests required")
        frame = requests.reset_index(drop=True).copy()
        frame.cutoff = pd.to_datetime(frame.cutoff)
        if frame.cutoff.min() < self.fit_cutoff:
            raise ValueError("Queries precede the frozen string basis")
        if len(frame) * len(self.columns) > self.budget.maximum_feature_cells:
            raise ChallengerUnavailable(
                "String payload feature-cell capacity exhausted"
            )
        output = pd.DataFrame(
            0.0, index=frame.index, columns=self.columns, dtype=np.float32
        )
        self._connection()
        try:
            for cutoff, positions in frame.groupby("cutoff", sort=True).indices.items():
                block = frame.iloc[positions]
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
                    self._run(
                        "CREATE OR REPLACE TEMP TABLE payload_rows AS SELECT *,MAX(__clock) OVER(PARTITION BY __owner) AS __latest FROM path_base"
                    )
                    model = self.maps.get(index)
                    width = model.width if model is not None else 0
                    sums = {
                        w: np.zeros((len(roots), width), dtype=np.float64)
                        for w in ["all", "recent", "latest"]
                    }
                    counts = {w: np.zeros(len(roots), dtype=np.int64) for w in sums}
                    maxima = {
                        w: np.full((len(roots), width), -np.inf, dtype=np.float32)
                        for w in ["all", "recent"]
                    }
                    fields = [
                        "__owner",
                        "__clock",
                        "__latest",
                        *[f"s{i}" for i in range(len(plan["strings"]))],
                    ]

                    def consume(cursor):
                        for batch in cursor.fetch_record_batch(
                            self.budget.source_batch_rows
                        ):
                            if time.monotonic() >= self._deadline:
                                raise ChallengerUnavailable(
                                    "String payload operation budget exhausted"
                                )
                            rows = batch.to_pandas()
                            owners = roots.get_indexer(rows["__owner"])
                            if (owners < 0).any():
                                raise ValueError(
                                    "String payload rows escaped requested roots"
                                )
                            vectors = (
                                model.transform(
                                    rows[[f"s{i}" for i in range(len(plan["strings"]))]]
                                )
                                if model is not None
                                else np.zeros((len(rows), 0))
                            )
                            recent = (
                                pd.to_datetime(rows["__clock"])
                                .ge(pd.Timestamp(cutoff) - self.horizon)
                                .to_numpy()
                            )
                            latest = rows["__clock"].eq(rows["__latest"]).to_numpy()
                            for window, keep in [
                                ("all", np.ones(len(rows), dtype=bool)),
                                ("recent", recent),
                                ("latest", latest),
                            ]:
                                selected = owners[keep]
                                counts[window] += np.bincount(
                                    selected, minlength=len(roots)
                                )
                                if not width or not len(selected):
                                    continue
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
                                if window in maxima:
                                    np.maximum.at(
                                        maxima[window], selected, vectors[keep]
                                    )

                    SharedContextRepresentation._run(
                        self,
                        "SELECT "
                        + ",".join(_quote(c) for c in fields)
                        + " FROM payload_rows ORDER BY "
                        + ",".join(_quote(c) for c in fields),
                        consume,
                    )
                    for readout, names in plan["readouts"].items():
                        window, stat = readout.split("_")
                        if not width:
                            continue
                        values = (
                            sums[window] / np.maximum(counts[window][:, None], 1)
                            if stat == "mean"
                            else maxima[window]
                        )
                        values = np.where(np.isfinite(values), values, 0).astype(
                            np.float32
                        )
                        output.loc[positions, names[:width]] = values[row_positions]
                    for window, name in plan["supports"].items():
                        output.loc[positions, name] = counts[window][
                            row_positions
                        ].astype(np.float32)
                    self._run("DROP TABLE payload_rows")
                    self._run("DROP TABLE path_base")
        finally:
            self.close()
        if not np.isfinite(output.to_numpy()).all():
            raise ValueError("Nonfinite string payload compression")
        return output
