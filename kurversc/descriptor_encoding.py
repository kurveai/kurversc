"""Entity-cross-fitted target statistics for all declared root descriptors.

This is a fitted supervised compression, not a historical source feature.
Only labels supplied to an ordinary, mature training fit are available. All
rows of a root are withheld together when constructing its training encoding.
No text, cardinality, benchmark name, prior admission or task-size gate exists.
"""

from contextlib import contextmanager
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

from . import learners, temporal_policy
from .modeling import _binary_classes
from .ordered_regression import OrderedTargetRegressor


ROUTING_COLUMN = "__rsc_descriptor_crossfit_entity__"
STATISTICS = ("count", "mean", "median", "std")


class DescriptorEncoding:
    def __init__(self, *, folds=5):
        if folds < 2:
            raise ValueError("At least two entity folds required")
        self.folds = folds

    def _keys(self, frame):
        if not set(self.columns) <= set(frame):
            raise ValueError("Fitted descriptor schema changed")
        encoded = {}
        for column in self.columns:
            values = frame[column].astype("string")
            present = values.notna()
            values = values.fillna("")
            encoded[column] = (
                ("V" + values.str.len().astype(str) + ":" + values)
                .where(present, "N:")
                .reset_index(drop=True)
            )
        return [
            encoded[parts[0]]
            if len(parts) == 1
            else encoded[parts[0]] + encoded[parts[1]]
            for parts in self.groups
        ]

    @staticmethod
    def _statistics(key, labels):
        grouped = labels.groupby(key, sort=False, dropna=False)
        result = grouped.agg(["count", "mean", "median"])
        result["std"] = grouped.std(ddof=0)
        return result

    @staticmethod
    def _lookup(key, table):
        return np.column_stack(
            [
                key.map(table["count"]).fillna(0).to_numpy(dtype=float),
                *[
                    key.map(table[name]).to_numpy(dtype=float)
                    for name in STATISTICS[1:]
                ],
            ]
        )

    def fit_transform(self, frame, labels, *, entities, task):
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Nonempty unique root descriptor columns required")
        if (
            len(frame) != len(labels)
            or len(frame) != len(entities)
            or pd.isna(entities).any()
        ):
            raise ValueError("Aligned complete entity groups required")
        self.columns = list(frame)
        self.groups = [(column,) for column in self.columns] + list(
            combinations(self.columns, 2)
        )
        target = pd.Series(np.asarray(labels)).reset_index(drop=True)
        if task == "classification":
            classes = _binary_classes(target)
            if len(classes) != 2:
                raise ValueError("Declared binary labels required")
            target = target.map(
                {value: index for index, value in enumerate(classes)}
            ).astype(float)
        elif task == "regression":
            target = pd.to_numeric(target, errors="raise").astype(float)
        else:
            raise ValueError("Declared classification or regression task required")
        if not np.isfinite(target).all():
            raise ValueError("Finite observed training labels required")
        names = [
            f"descriptor_group_{index:04d}_{stat}"
            for index in range(len(self.groups))
            for stat in STATISTICS
        ]
        output = pd.DataFrame(
            np.nan, index=np.arange(len(frame)), columns=names, dtype=np.float32
        )
        entity_codes, unique = pd.factorize(pd.Series(np.asarray(entities)), sort=True)
        order = np.argsort(
            pd.util.hash_pandas_object(pd.Series(unique), index=False).to_numpy(),
            kind="stable",
        )
        assigned = np.empty(len(unique), dtype=int)
        assigned[order] = np.arange(len(unique)) % min(self.folds, len(unique))
        codes = assigned[entity_codes]
        self.tables = []
        keys = self._keys(frame)
        for index, key in enumerate(keys):
            self.tables.append(self._statistics(key, target))
            for fold in np.unique(codes):
                held = np.flatnonzero(codes == fold)
                keep = codes != fold
                table = self._statistics(key.loc[keep], target.loc[keep])
                output.iloc[
                    held, len(STATISTICS) * index : len(STATISTICS) * (index + 1)
                ] = self._lookup(key.iloc[held], table).astype(np.float32)
        if np.isinf(output.to_numpy()).any():
            raise ValueError("Nonfinite descriptor statistics")
        self.kept = [
            column for column in names if output[column].nunique(dropna=False) > 1
        ]
        self.output_columns = names
        self.audit = dict(
            strategy="entity_group_crossfit_root_descriptor_statistics",
            folds=self.folds,
            input_fields=self.columns,
            groups=self.groups,
            retained_features=self.kept,
            all_fields_and_pairs_considered=True,
            shrinkage_pseudocounts=None,
            own_entity_targets_excluded_from_training_encoding=True,
            unknown_value_rule="Zero support and missing moments; no own-fold global prior",
            target_source="Only labels supplied to the native mature model-training fit",
            task_specific_dispatch=False,
            character_length_or_cardinality_gates=False,
        )
        return output[self.kept]

    def transform(self, frame):
        result = np.column_stack(
            [
                self._lookup(key, table)
                for key, table in zip(self._keys(frame), self.tables, strict=True)
            ]
        )
        if np.isinf(result).any():
            raise ValueError("Nonfinite descriptor statistics")
        return pd.DataFrame(result.astype(np.float32), columns=self.output_columns)[
            self.kept
        ]


class DescriptorEncodedEstimator:
    def __init__(
        self,
        *,
        columns,
        view,
        task,
        native_kind="direct",
        random_state=0,
        model_params=None,
        learner=learners.DEFAULT_BACKEND,
    ):
        self.learner = learner
        if view not in {"augmented", "context"} or native_kind not in {
            "direct",
            learners.DEFAULT_BACKEND,
            "ordered",
        }:
            raise ValueError("Declared view and native estimator kind required")
        if ROUTING_COLUMN in columns:
            raise ValueError("Root routing identifiers cannot be payload descriptors")
        self.columns = list(columns)
        self.view = view
        self.task = task
        self.native_kind = native_kind
        self.random_state = random_state
        self.model_params = model_params or {}

    def _features(self, frame, extra):
        base = frame.loc[:, self.native_columns].reset_index(drop=True).copy(deep=False)
        base.attrs = {}
        return pd.concat([base, extra.reset_index(drop=True)], axis=1)

    def fit(self, features, labels, *, cat_features):
        if ROUTING_COLUMN not in features:
            raise ValueError("Explicit root grouping required for cross-fitting")
        self.encoder = DescriptorEncoding()
        extra = self.encoder.fit_transform(
            features[self.columns],
            labels,
            entities=features[ROUTING_COLUMN],
            task=self.task,
        )
        self.native_columns = (
            [c for c in features if c != ROUTING_COLUMN]
            if self.view == "augmented"
            else []
        )
        x = self._features(features, extra)
        categorical_names = {features.columns[index] for index in cat_features}
        categorical = [
            index for index, column in enumerate(x) if column in categorical_names
        ]
        if not len(x.columns) or not any(x[c].nunique(dropna=False) > 1 for c in x):
            self.constant = True
            self.model = (
                DummyClassifier(strategy="prior")
                if self.task == "classification"
                else DummyRegressor(strategy="median")
            ).fit(np.zeros((len(labels), 1)), labels)
        else:
            self.constant = False
            if self.native_kind == "ordered":
                self.model = OrderedTargetRegressor(
                    learner=self.learner,
                    random_state=self.random_state,
                    **self.model_params,
                ).fit(x, labels, cat_features=categorical)
            else:
                self.model = learners.fit_final(
                    self.learner,
                    x,
                    labels,
                    task=self.task,
                    categorical=categorical,
                    random_state=self.random_state,
                    model_params=self.model_params,
                )[0]
        if self.task == "classification":
            self.classes_ = self.model.classes_
        self.audit = {
            **self.encoder.audit,
            "view": self.view,
            "native_kind": self.native_kind,
            "native_feature_count": len(x.columns),
            "root_routing_column_passed_to_native_estimator": False,
            "constant_information_fallback": self.constant,
        }
        return self

    def _prediction_features(self, frame):
        return (
            np.zeros((len(frame), 1))
            if self.constant
            else self._features(frame, self.encoder.transform(frame[self.columns]))
        )

    def predict(self, frame):
        return self.model.predict(self._prediction_features(frame))

    def predict_proba(self, frame):
        return self.model.predict_proba(self._prediction_features(frame))


@contextmanager
def descriptor_fitter(*, columns, view, audits):
    """Keep the native S3 estimator, support, sampling and parameters intact."""
    original = temporal_policy.fit_final_catboost
    original_ordered = temporal_policy.OrderedTargetRegressor

    def fit(
        features,
        labels,
        *,
        task,
        categorical,
        random_state=0,
        model_params=None,
        **kwargs,
    ):
        model = DescriptorEncodedEstimator(
            columns=columns,
            view=view,
            task=task,
            random_state=random_state,
            model_params=model_params,
        ).fit(features, labels, cat_features=categorical)
        audits.append(model.audit)
        return model, None, None

    class OrderedFactory:
        def __init__(self, random_state=0, **params):
            self.random_state = random_state
            self.params = params

        def fit(self, features, labels, *, cat_features):
            model = DescriptorEncodedEstimator(
                columns=columns,
                view=view,
                task="regression",
                native_kind="ordered",
                random_state=self.random_state,
                model_params=self.params,
            ).fit(features, labels, cat_features=cat_features)
            audits.append(model.audit)
            return model

    temporal_policy.fit_final_catboost = fit
    temporal_policy.OrderedTargetRegressor = OrderedFactory
    try:
        yield
    finally:
        temporal_policy.fit_final_catboost = original
        temporal_policy.OrderedTargetRegressor = original_ordered
