"""Experimental, training-only views of declared parent payload attributes.

Original numeric predictors remain unchanged. Repeated integer payloads gain a
nominal view; ordinary parent text gains a bounded, unsupervised lexical basis.
Keys and clocks are supplied as exclusions, never inferred from column names.
No task labels, task kinds, benchmark names or admission rules enter this class.
This module is not enabled by the default staged recipe.
"""

from dataclasses import asdict, dataclass
import hashlib
import re

import numpy as np
import pandas as pd

from .signal_challengers import ChallengerUnavailable, select_text_columns


@dataclass(frozen=True)
class PayloadRepresentationBudget:
    maximum_nominal_columns: int = 16
    maximum_nominal_categories: int = 8192
    maximum_text_columns: int = 8
    maximum_text_documents: int = 50_000
    maximum_text_characters: int = 100_000_000
    characters_per_field: int = 2048
    vocabulary_size: int = 16_384
    text_dimensions: int = 64

    def __post_init__(self):
        if any(value < 1 for value in asdict(self).values()):
            raise ValueError("Positive global representation budgets required")


def _fingerprint(values):
    """A content tie-break, independent of schema names and input order."""
    hashes = pd.util.hash_pandas_object(values.astype("string").fillna(""), index=False)
    return hashlib.sha256(np.sort(hashes.to_numpy()).tobytes()).hexdigest()


def _numeric_codes(values):
    return values.map(
        lambda value: "__missing__" if pd.isna(value) else str(int(value))
    )


class ParentPayloadRepresentation:
    """Bounded complementary parent views with a frozen training vocabulary."""

    def __init__(self, budget=None):
        self.budget = budget or PayloadRepresentationBudget()

    def _documents(self, frame):
        columns = []
        for name in self.text_columns_:
            values = frame[name].astype("string").fillna("").replace("__missing__", "")
            values = values.str.slice(0, self.budget.characters_per_field)
            values = values.map(
                lambda value: re.sub(
                    r"\s+", " ", re.sub(r"<[^>]*>", " ", value)
                ).strip()
            )
            columns.append(values.tolist())
        return [" ".join(parts) for parts in zip(*columns, strict=True)]

    def fit(
        self,
        features,
        *,
        payload_columns,
        excluded_columns,
        categorical_columns,
        groups,
        timestamps,
        training_mask,
    ):
        payload = tuple(payload_columns)
        if len(set(payload)) != len(payload) or not set(payload) <= set(features):
            raise ValueError("Distinct, retained parent payload columns required")
        if set(payload) & set(excluded_columns):
            raise ValueError("Declared structural keys/clocks/target cannot be payload")
        if not features.columns.is_unique:
            raise ValueError("Unique feature names required")
        mask = np.asarray(training_mask)
        if mask.dtype != bool or mask.shape != (len(features),):
            raise ValueError("Aligned explicit mature-training mask required")
        groups, times = np.asarray(groups), pd.to_datetime(np.asarray(timestamps))
        if len(groups) != len(features) or len(times) != len(features):
            raise ValueError("Aligned entity and training-clock arrays required")
        positions = np.flatnonzero(mask)
        if (
            not len(positions)
            or pd.isna(groups[positions]).any()
            or times[positions].isna().any()
        ):
            raise ChallengerUnavailable("No complete mature parent observations")
        # Each entity supplies its last known profile, not repeated documents
        # for every label cutoff. Unique opaque identifiers therefore do not
        # acquire word document-frequency support through cohort repetition.
        keys = pd.DataFrame(
            dict(group=groups[positions], time=times[positions], position=positions)
        )
        if keys.duplicated(["group", "time"]).any():
            raise ValueError("Unique entity/time parent observations required")
        keys = keys.sort_values(["time", "position"], kind="stable").drop_duplicates(
            "group", keep="last"
        )
        fit = features.iloc[keys.position.to_numpy()].loc[:, payload].copy()
        self.fit_rows_, self.fit_entities_ = int(mask.sum()), len(fit)

        nominal, profiles = [], []
        for name in payload:
            values = fit[name]
            if not pd.api.types.is_numeric_dtype(
                values
            ) or pd.api.types.is_datetime64_any_dtype(values):
                continue
            present = values.dropna()
            count = present.nunique()
            eligible = (
                len(present) >= 4
                and 2
                <= count
                <= min(self.budget.maximum_nominal_categories, len(present) // 2)
                and np.isfinite(present).all()
                and np.equal(present, np.floor(present)).all()
            )
            profile = dict(
                column=name,
                observations=len(present),
                distinct=int(count),
                eligible=bool(eligible),
            )
            if eligible:
                frequencies = present.value_counts(normalize=True)
                entropy = float(-(frequencies * np.log2(frequencies)).sum())
                coverage = len(present) / max(1, len(fit))
                nominal.append((-coverage, -entropy, _fingerprint(values), name))
                profile.update(coverage=coverage, entropy=entropy)
            profiles.append(profile)
        self.nominal_columns_ = tuple(
            item[-1] for item in sorted(nominal)[: self.budget.maximum_nominal_columns]
        )
        self.vocabulary_ = {
            name: frozenset(_numeric_codes(fit[name].dropna()))
            for name in self.nominal_columns_
        }

        text = select_text_columns(
            fit,
            set(categorical_columns) & set(payload),
            np.ones(len(fit), dtype=bool),
            maximum=max(1, len(payload)),
        )
        text = sorted(
            text,
            key=lambda name: (
                -float(
                    fit[name]
                    .astype("string")
                    .fillna("")
                    .replace("__missing__", "")
                    .str.len()
                    .mean()
                ),
                _fingerprint(fit[name]),
            ),
        )
        self.text_columns_ = tuple(text[: self.budget.maximum_text_columns])
        self.vectorizer_, self.projection_ = None, None
        self.text_unavailable_reason_ = None
        self.text_fit_documents_, self.text_fit_characters_, self.dimensions_ = 0, 0, 0
        if self.text_columns_:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer

            docs = self._documents(fit)
            order = sorted(
                range(len(docs)),
                key=lambda index: hashlib.sha256(docs[index].encode()).digest(),
            )
            selected, characters = [], 0
            for index in order:
                if len(selected) == self.budget.maximum_text_documents:
                    break
                length = len(docs[index])
                if characters + length > self.budget.maximum_text_characters:
                    continue
                selected.append(docs[index])
                characters += length
            vectorizer = TfidfVectorizer(
                max_features=self.budget.vocabulary_size,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
                strip_accents="unicode",
                dtype=np.float32,
            )
            try:
                matrix = vectorizer.fit_transform(selected)
            except ValueError as error:
                if not any(
                    token in str(error)
                    for token in (
                        "empty vocabulary",
                        "After pruning",
                        "max_df corresponds",
                    )
                ):
                    raise
                self.text_unavailable_reason_ = str(error)
            else:
                rank = min(
                    self.budget.text_dimensions,
                    matrix.shape[0] - 1,
                    matrix.shape[1] - 1,
                )
                if rank >= 1:
                    projection = TruncatedSVD(
                        n_components=rank, random_state=0, n_iter=5
                    ).fit(matrix)
                    if not np.isfinite(projection.components_).all():
                        raise ValueError("Nonfinite training-only lexical projection")
                    self.vectorizer_, self.projection_, self.dimensions_ = (
                        vectorizer,
                        projection,
                        rank,
                    )
                self.text_fit_documents_, self.text_fit_characters_ = (
                    len(selected),
                    characters,
                )
        if not self.nominal_columns_ and self.projection_ is None:
            raise ChallengerUnavailable(
                "No variable bounded nominal/text parent representation"
            )
        self.nominal_output_columns_ = [
            f"payload_nominal_{i:02d}" for i in range(len(self.nominal_columns_))
        ]
        self.audit_ = dict(
            strategy="training_only_parent_nominal_and_lexical_views",
            budget=asdict(self.budget),
            nominal_columns=list(self.nominal_columns_),
            nominal_profiles=profiles,
            text_columns=list(self.text_columns_),
            lexical_dimensions=self.dimensions_,
            lexical_vocabulary=0
            if self.vectorizer_ is None
            else len(self.vectorizer_.vocabulary_),
            text_fit_documents=self.text_fit_documents_,
            text_fit_characters=self.text_fit_characters_,
            text_unavailable_reason=self.text_unavailable_reason_,
            fit_rows=self.fit_rows_,
            fit_entities=self.fit_entities_,
            original_numeric_columns_preserved=True,
            task_labels_used=False,
            structural_columns_excluded=True,
            unsupervised_seed=0,
            projection_iterations=5,
        )
        return self

    def transform(self, features):
        required = set(self.nominal_columns_) | set(self.text_columns_)
        if not required <= set(features):
            raise ValueError("Frozen parent payload columns are missing")
        result = pd.DataFrame(index=features.index)
        for output, source in zip(
            self.nominal_output_columns_, self.nominal_columns_, strict=True
        ):
            values = _numeric_codes(features[source])
            known = values.isin(self.vocabulary_[source]) | values.eq("__missing__")
            result[output] = values.where(known, "__unknown__").astype(str)
        if self.projection_ is not None:
            matrix = self.vectorizer_.transform(self._documents(features))
            projection = self.projection_.transform(matrix).astype(np.float32)
            norms = np.linalg.norm(projection, axis=1)
            projection /= np.maximum(norms[:, None], 1e-12)
            for i in range(self.dimensions_):
                result[f"payload_text_{i:02d}"] = projection[:, i]
            result["payload_text_norm"] = norms
            result["payload_text_known_terms"] = np.asarray(
                matrix.getnnz(axis=1), dtype=np.float32
            )
        return result
