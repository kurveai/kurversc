"""CatBoost adapter. Importing this module never loads native code."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score


def _types():
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
    except ImportError as exc:
        raise ImportError(
            "CatBoost could not be imported. Run "
            "'python -m pip install --upgrade kurversc' to install its dependencies."
        ) from exc
    return CatBoostClassifier, CatBoostRegressor


def _binary_classes(labels):
    from .modeling import _binary_classes as classes

    return classes(labels)


def fit_catboost(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    *,
    task: str,
    categorical: list[int],
    random_state: int,
    model_params: Mapping[str, Any] | None,
) -> tuple[Any, str, float, float]:
    CatBoostClassifier, CatBoostRegressor = _types()
    params: dict[str, Any] = {
        "iterations": 300,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10.0,
        "random_seed": random_state,
        "verbose": False,
        "allow_writing_files": False,
        # Large RelArena hosts can expose hundreds of logical CPUs. Letting
        # every task use all of them creates hundreds of native worker stacks
        # and severe allocator retention when tasks run in parallel.
        "thread_count": 8,
    }
    params.update(model_params or {})
    started = perf_counter()
    fit_kwargs: dict[str, Any] = {"cat_features": categorical}
    if len(validation_x) >= 20:
        fit_kwargs.update(
            eval_set=(validation_x, validation_y),
            use_best_model=True,
            early_stopping_rounds=min(50, int(params["iterations"]) // 2 or 1),
        )
    if task == "classification":
        classes = _binary_classes(pd.concat([train_y, validation_y], ignore_index=True))
        if len(classes) != 2:
            raise ValueError(
                f"classification requires exactly two target classes; got {len(classes)}"
            )
        class_map = {value: index for index, value in enumerate(classes)}
        encoded_train = train_y.map(class_map).astype("int8")
        encoded_validation = validation_y.map(class_map).astype("int8")
        if encoded_validation.nunique() != 2:
            raise ValueError("validation labels must contain both classes for ROC AUC")
        model = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC", **params)
        if "eval_set" in fit_kwargs:
            fit_kwargs["eval_set"] = (validation_x, encoded_validation)
        model.fit(train_x, encoded_train, **fit_kwargs)
        score = float(
            roc_auc_score(encoded_validation, model.predict_proba(validation_x)[:, 1])
        )
        metric = "roc_auc"
    elif task == "multiclass_classification":
        classes = _binary_classes(pd.concat([train_y, validation_y], ignore_index=True))
        if len(classes) < 2:
            raise ValueError("multiclass classification requires at least two classes")
        class_map = {value: index for index, value in enumerate(classes)}
        encoded_train = train_y.map(class_map).astype("int32")
        encoded_validation = validation_y.map(class_map).astype("int32")
        model = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="Accuracy", **params
        )
        if "eval_set" in fit_kwargs:
            fit_kwargs["eval_set"] = (validation_x, encoded_validation)
        model.fit(train_x, encoded_train, **fit_kwargs)
        score = float(
            accuracy_score(
                encoded_validation, np.asarray(model.predict(validation_x)).reshape(-1)
            )
        )
        metric = "accuracy"
    else:
        numeric_train = pd.to_numeric(train_y, errors="raise").astype("float64")
        numeric_validation = pd.to_numeric(validation_y, errors="raise").astype(
            "float64"
        )
        model = CatBoostRegressor(loss_function="MAE", eval_metric="MAE", **params)
        if "eval_set" in fit_kwargs:
            fit_kwargs["eval_set"] = (validation_x, numeric_validation)
        model.fit(train_x, numeric_train, **fit_kwargs)
        score = float(
            mean_absolute_error(numeric_validation, model.predict(validation_x))
        )
        metric = "mae"
    return model, metric, score, perf_counter() - started


def fit_final_catboost(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    task: str,
    categorical: list[int],
    random_state: int,
    model_params: Mapping[str, Any] | None,
) -> tuple[Any, float, tuple[Any, ...]]:
    """Fit the production estimator without consulting a holdout set."""

    return fit_incremental_catboost_frame(
        features,
        labels,
        task=task,
        categorical=categorical,
        random_state=random_state,
        model_params=model_params,
    )


def fit_incremental_catboost_frame(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    task: str,
    categorical: list[int],
    random_state: int,
    model_params: Mapping[str, Any] | None,
    init_model: Any = None,
    target_classes: tuple[Any, ...] | None = None,
    iterations: int | None = None,
) -> tuple[Any, float, tuple[Any, ...]]:
    """Fit one CatBoost increment and optionally continue an existing model.

    CatBoost continuation appends trees to ``init_model``. The caller owns the
    total tree budget and feeds exactly one materialized cutoff frame per call.
    """

    CatBoostClassifier, CatBoostRegressor = _types()
    params: dict[str, Any] = {
        "iterations": 300,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10.0,
        "random_seed": random_state,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": 8,
    }
    params.update(model_params or {})
    if iterations is not None:
        if iterations < 1:
            raise ValueError("incremental CatBoost iterations must be positive")
        params["iterations"] = int(iterations)
    started = perf_counter()
    fit_kwargs: dict[str, Any] = {"cat_features": categorical}
    if init_model is not None:
        fit_kwargs["init_model"] = init_model
    if task == "classification":
        classes = (
            list(target_classes)
            if target_classes is not None
            else _binary_classes(labels)
        )
        if len(classes) != 2:
            raise ValueError(
                f"classification requires exactly two target classes; got {len(classes)}"
            )
        encoded = labels.map(
            {value: index for index, value in enumerate(classes)}
        ).astype("int8")
        model = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC", **params)
        model.fit(features, encoded, **fit_kwargs)
    elif task == "multiclass_classification":
        classes = (
            list(target_classes)
            if target_classes is not None
            else _binary_classes(labels)
        )
        if len(classes) < 2:
            raise ValueError("multiclass classification requires at least two classes")
        encoded = labels.map(
            {value: index for index, value in enumerate(classes)}
        ).astype("int32")
        model = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="Accuracy", **params
        )
        model.fit(features, encoded, **fit_kwargs)
    else:
        classes = []
        numeric = pd.to_numeric(labels, errors="raise").astype("float64")
        model = CatBoostRegressor(loss_function="MAE", eval_metric="MAE", **params)
        model.fit(features, numeric, **fit_kwargs)
    return model, perf_counter() - started, tuple(classes)


@dataclass(frozen=True)
class CatBoost:
    """A reference model for comparisons on the same bounded contexts."""

    threads: int = 4
    name = "catboost"
    supports_weights = True
    accepts_tree_options = True
    objectives = frozenset(
        {
            "classification",
            "regression",
            "multiclass_classification",
            "ordered",
            "quantiles",
            "poisson",
            "huber",
        }
    )

    def fit_objective(
        self,
        x,
        y,
        *,
        objective,
        categorical,
        seed,
        sample_weight,
        quantiles=(),
        options=None,
    ):
        classifier, regressor = _types()
        params = dict(
            thread_count=self.threads,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
        params.update(options or {})
        if objective == "classification":
            model = classifier(loss_function="Logloss", **params)
        elif objective == "multiclass_classification":
            model = classifier(loss_function="MultiClass", **params)
        elif objective == "ordered":
            loss = "Logloss" if np.ndim(y) == 1 else "MultiLogloss"
            model = classifier(loss_function=loss, **params)
        elif objective == "quantiles":
            model = regressor(
                loss_function="MultiQuantile:alpha=" + ",".join(map(str, quantiles)),
                **params,
            )
        elif objective == "poisson":
            model = regressor(loss_function="Poisson", **params)
        elif objective == "huber":
            model = regressor(
                loss_function=f"Huber:delta={params.pop('delta')}", **params
            )
        elif objective == "regression":
            model = regressor(loss_function="MAE", **params)
        else:
            raise ValueError(f"Unknown objective {objective}")
        return model.fit(x, y, cat_features=categorical, sample_weight=sample_weight)

    def regularized_adapter(self):
        """A lower-depth, higher-penalty alternative for compact history fits."""
        return SmoothedBoost(threads=self.threads)

    def secondary_adapter(self):
        return SecondaryBoost(threads=self.threads)

    def rank_features(self, x, y, *, kind, seed):
        from . import modeling

        model, _, _ = modeling.fit_final_catboost(
            x,
            y,
            task=kind,
            categorical=[],
            random_state=seed,
            model_params=dict(
                iterations=100,
                depth=5,
                thread_count=self.threads,
                learning_rate=0.09,
                l2_leaf_reg=6.0,
                border_count=64,
            ),
        )
        return model.get_feature_importance(thread_count=self.threads)

    def fit(self, x, y, *, kind, categorical, seed):
        return self._fit(x, y, kind, categorical, seed, 6, 270, 0.055)

    def fit_policy(self, x, y, *, policy, kind, categorical, seed):
        params = {
            "shallow": (4, 220, 0.070),
            "pooled": (6, 270, 0.055),
            "signals": (6, 230, 0.060),
            "recent": (5, 200, 0.065),
        }
        return self._fit(x, y, kind, categorical, seed, *params[policy])

    def fit_screen(self, x, y, *, kind, categorical, seed):
        return self._fit(x, y, kind, categorical, seed, 5, 90, 0.09)

    def _fit(self, x, y, kind, categorical, seed, depth, iterations, learning_rate):
        from . import modeling

        model, _, classes = modeling.fit_final_catboost(
            x,
            y,
            task=kind,
            categorical=categorical,
            random_state=seed,
            model_params=dict(
                iterations=iterations,
                depth=depth,
                learning_rate=learning_rate,
                l2_leaf_reg=6.0,
                thread_count=self.threads,
                border_count=64,
            ),
        )
        if kind == "classification":
            if list(classes) != [0, 1]:
                raise ValueError("Binary labels 0 and 1 required")
            return lambda batch: model.predict_proba(batch, thread_count=self.threads)[
                :, 1
            ]
        return lambda batch: model.predict(batch, thread_count=self.threads)


@dataclass(frozen=True)
class SecondaryBoost:
    """Small companion fitted to the same mature binary labels as the incumbent."""

    threads: int
    name = "secondary_boost"

    def fit(self, x, y, *, kind, categorical, seed):
        if kind != "classification" or set(np.asarray(y)) != {0, 1}:
            raise ValueError("Two binary classes required")
        model, _, classes = fit_final_catboost(
            x,
            pd.Series(np.asarray(y, dtype=int)),
            task=kind,
            categorical=list(categorical),
            random_state=seed,
            model_params=dict(
                iterations=90,
                depth=5,
                learning_rate=0.055,
                l2_leaf_reg=6,
                border_count=64,
                thread_count=self.threads,
            ),
        )
        positive = tuple(classes).index(1)
        return lambda q: model.predict_proba(q, thread_count=self.threads)[:, positive]


@dataclass(frozen=True)
class SmoothedBoost:
    threads: int = 4
    name: str = "smoothed"

    def fit(self, x, y, *, kind, categorical, seed):
        from . import modeling

        model, _, _ = modeling.fit_final_catboost(
            x,
            y,
            task=kind,
            categorical=categorical,
            random_state=seed,
            model_params=dict(
                iterations=460,
                learning_rate=0.065,
                depth=5,
                l2_leaf_reg=12,
                border_count=128,
                random_strength=0.6,
                thread_count=self.threads,
            ),
        )
        if kind == "classification":
            return lambda batch: model.predict_proba(batch, thread_count=self.threads)[
                :, 1
            ]
        return lambda batch: model.predict(batch, thread_count=self.threads)


class PlannerAdapter:
    """Explicit optional grouped-ranking recipe and its native artifact format."""

    artifact_type = "kurveplanner_catboost_ranker"

    @staticmethod
    def fit(train, train_x, validation, validation_x, categorical_columns, settings):
        from catboost import CatBoostRanker, Pool

        def pool(frame, x):
            return Pool(
                x,
                label=frame["_relevance"],
                group_id=frame["_episode_id"],
                group_weight=frame["_group_weight"],
                cat_features=list(categorical_columns),
            )

        train_pool = pool(train, train_x)
        validation_pool = None if validation.empty else pool(validation, validation_x)
        model = CatBoostRanker(
            iterations=settings.iterations,
            depth=settings.depth,
            learning_rate=settings.learning_rate,
            loss_function=settings.loss_function,
            eval_metric="NDCG:top=1",
            random_seed=settings.random_state,
            thread_count=settings.thread_count,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            train_pool,
            eval_set=validation_pool,
            use_best_model=validation_pool is not None,
        )
        return model

    @staticmethod
    def save(model, directory):
        model.save_model(str(directory / "ranker.cbm"))

    @staticmethod
    def load(directory):
        from catboost import CatBoostRanker

        model = CatBoostRanker()
        model.load_model(str(directory / "ranker.cbm"))
        return model


# A small capacity/regularization grid, shared by classification and regression.
# Fixed tree budgets avoid transferring a noisy per-fold early-stopping optimum
# (potentially one tree on a tiny AUC fold) to the final model. Three origins
# and three seeds evaluate each complete fitting procedure instead.
TUNING_CANDIDATES = (
    (
        "catboost_d4_600",
        dict(depth=4, iterations=600, learning_rate=0.05, l2_leaf_reg=10.0),
    ),
    (
        "catboost_d4_1200",
        dict(depth=4, iterations=1200, learning_rate=0.03, l2_leaf_reg=30.0),
    ),
    (
        "catboost_d6_900",
        dict(depth=6, iterations=900, learning_rate=0.03, l2_leaf_reg=10.0),
    ),
    (
        "catboost_d6_1200",
        dict(depth=6, iterations=1200, learning_rate=0.03, l2_leaf_reg=30.0),
    ),
    (
        "catboost_d8_600",
        dict(depth=8, iterations=600, learning_rate=0.05, l2_leaf_reg=30.0),
    ),
    (
        "catboost_d8_1200",
        dict(depth=8, iterations=1200, learning_rate=0.03, l2_leaf_reg=30.0),
    ),
)
