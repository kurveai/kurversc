"""Shared downstream contract for search, replay and optional supervised heads.

A plain learner implements fast_learners.Learner. No proxy estimator is implied.
Adapters opt into expensive or nonstandard objectives explicitly.
"""

from dataclasses import asdict, dataclass, is_dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from . import fast_learners, modeling
from .fast_learners import Learner as Learner

DEFAULT_BACKEND = "catboost"
FAST_BACKENDS = (DEFAULT_BACKEND, "sklearn", "tabpfn_v3_5", "kumotabular")
CORE_BACKENDS = (*FAST_BACKENDS, "tabpfn_v3", "tabicl", "tabfm")
VERSIONED_FACTORIES = frozenset(CORE_BACKENDS) - {"sklearn", "kumotabular"}
POINT = frozenset({"classification", "regression"})


class UnsupportedObjective(ValueError):
    """Explicit requests must never change estimators or discard weights."""


def resolve(learner, *, threads=4):
    """Resolve an adapter without importing any optional native package."""
    if not isinstance(learner, str):
        if (
            not isinstance(getattr(learner, "name", None), str)
            or not learner.name
            or not callable(getattr(learner, "fit", None))
        ):
            raise TypeError("Provide a named learner implementing fit")
        return learner
    if learner == DEFAULT_BACKEND:
        return fast_learners.CatBoost(threads)
    if learner == "sklearn":
        return Sklearn()
    if learner == "tabpfn_v3_5":
        return fast_learners.TabPFN35()
    if learner == "kumotabular":
        return fast_learners.KumoTabular()
    if learner in CORE_BACKENDS:
        return Foundation(learner)
    raise ValueError(
        f"Unknown model_backend {learner!r}. Choose from {CORE_BACKENDS} or pass a learner"
    )


def distribution(backend):
    if backend.startswith("tabpfn_"):
        return "tabpfn"
    return {"sklearn": "scikit-learn", "kumotabular": "structured-data-models"}.get(
        backend, backend
    )


def version(backend):
    from importlib import metadata

    try:
        return metadata.version(distribution(backend))
    except metadata.PackageNotFoundError:
        return "unavailable"


def name(learner):
    return learner if isinstance(learner, str) else learner.name


def settings(learner):
    """Only adapter-declared settings belong in a run receipt."""
    if isinstance(learner, str):
        return {}
    if hasattr(learner, "settings"):
        return dict(learner.settings())
    if is_dataclass(learner):
        return asdict(learner)
    return {}


def bounded(learner):
    return bool(getattr(resolve(learner), "bounded_context", False))


def can_order(learner):
    """Allow predictive CDFs via native ordered loss or binary events."""
    return supports(learner, "ordered") or supports(learner, "classification")


def supports(learner, objective):
    return objective in getattr(resolve(learner), "objectives", POINT)


@dataclass
class PointModel:
    """Present the protocol's scalar predictions to sklearn-style consumers."""

    predictor: object
    kind: str

    @property
    def classes_(self):
        return np.array([0, 1])

    def _values(self, x):
        p = np.asarray(self.predictor(x), dtype=float)
        if p.shape != (len(x),) or not np.isfinite(p).all():
            raise ValueError("Expected one finite prediction per row")
        if self.kind == "classification" and ((p < 0) | (p > 1)).any():
            raise ValueError("Expected positive-class probabilities")
        return p

    def predict(self, x):
        p = self._values(x)
        return (p >= 0.5).astype("int8") if self.kind == "classification" else p

    def predict_proba(self, x):
        if self.kind != "classification":
            raise AttributeError("Regression has no probabilities")
        p = self._values(x)
        return np.column_stack([1.0 - p, p])


def fit_objective(
    learner,
    x,
    y,
    *,
    objective,
    categorical=None,
    seed=0,
    sample_weight=None,
    quantiles=(),
    options=None,
):
    """Return a fitted estimator. Native options are scoped to the reference recipe."""
    adapter = resolve(learner)
    if not supports(adapter, objective):
        raise UnsupportedObjective(f"{adapter.name} does not support {objective}")
    if sample_weight is not None and not getattr(adapter, "supports_weights", False):
        raise UnsupportedObjective(f"{adapter.name} does not support sample weights")
    cats = [] if categorical is None else list(categorical)
    if hasattr(adapter, "fit_objective"):
        return adapter.fit_objective(
            x,
            y,
            objective=objective,
            categorical=cats,
            seed=seed,
            sample_weight=sample_weight,
            quantiles=quantiles,
            options=options
            if getattr(adapter, "accepts_tree_options", False)
            else None,
        )
    if objective not in POINT:
        raise UnsupportedObjective(
            f"{adapter.name} needs fit_objective for {objective}"
        )
    kwargs = {} if sample_weight is None else {"sample_weight": sample_weight}
    predictor = adapter.fit(
        x,
        pd.Series(y, copy=False),
        kind=objective,
        categorical=cats,
        seed=seed,
        **kwargs,
    )
    return PointModel(predictor, objective)


def fit_final(
    learner,
    x,
    y,
    *,
    task,
    categorical,
    random_state,
    model_params=None,
    reference_fit=None,
    target_classes=None,
):
    """Unify the public and fast learner APIs. Preserve versioned factories."""
    if isinstance(learner, str) and learner in VERSIONED_FACTORIES:
        factory = (
            reference_fit
            if learner == DEFAULT_BACKEND and reference_fit is not None
            else getattr(modeling, "fit_final_" + learner)
        )
        return factory(
            x,
            y,
            task=task,
            categorical=categorical,
            random_state=random_state,
            model_params=model_params,
        )
    if model_params:
        if isinstance(learner, str) and learner == "sklearn":
            learner = Sklearn(**model_params)
        else:
            raise ValueError("Configure custom learner parameters on the adapter")
    start = perf_counter()
    classes = ()
    if task in ("classification", "multiclass_classification"):
        classes = tuple(target_classes or modeling._binary_classes(y))
        if len(classes) < 2 or (task == "classification" and len(classes) != 2):
            raise ValueError("Expected both binary classes or multiple classes")
        y = y.map({label: i for i, label in enumerate(classes)}).astype("int32")
    else:
        y = pd.to_numeric(y, errors="raise").astype(float)
    model = fit_objective(
        learner, x, y, objective=task, categorical=categorical, seed=random_state
    )
    return model, perf_counter() - start, classes


@dataclass(frozen=True)
class Foundation:
    """Bridge the other versioned point-estimator factories to fast search."""

    name: str
    bounded_context = True

    def fit(self, x, y, *, kind, categorical, seed):
        model, _, _ = fit_final(
            self.name, x, y, task=kind, categorical=categorical, random_state=seed
        )
        return lambda batch: (
            model.predict_proba(batch)[:, 1]
            if kind == "classification"
            else model.predict(batch)
        )


@dataclass(frozen=True)
class Sklearn:
    """A CPU adapter available with the base dependencies, including weighted fits."""

    max_iter: int = 100
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    learning_rate: float = 0.1
    name = "sklearn"
    supports_weights = True
    objectives = POINT | {"multiclass_classification", "poisson"}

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
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OrdinalEncoder

        params = dict(
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            random_state=seed,
        )
        if objective in {"classification", "multiclass_classification"}:
            model = HistGradientBoostingClassifier(**params)
        else:
            loss = "poisson" if objective == "poisson" else "absolute_error"
            model = HistGradientBoostingRegressor(loss=loss, **params)
        if categorical:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            prep = ColumnTransformer(
                [("categorical", encoder, categorical)], remainder="passthrough"
            )
            return Pipeline([("prep", prep), ("model", model)]).fit(
                x, y, model__sample_weight=sample_weight
            )
        return model.fit(x, y, sample_weight=sample_weight)

    def fit(self, x, y, *, kind, categorical, seed, sample_weight=None):
        model = self.fit_objective(
            x,
            y,
            objective=kind,
            categorical=categorical,
            seed=seed,
            sample_weight=sample_weight,
        )
        return lambda batch: (
            model.predict_proba(batch)[:, 1]
            if kind == "classification"
            else model.predict(batch)
        )


def source_files(learner):
    """Include the adapter implementation in reproducibility receipts."""
    import inspect
    from pathlib import Path

    yield Path(__file__)
    try:
        source = inspect.getsourcefile(type(learner))
    except TypeError:
        return
    if source and Path(source).is_file():
        yield Path(source)


def fit_validation(learner, train_x, train_y, validation_x, validation_y, **kwargs):
    if isinstance(learner, str) and learner in VERSIONED_FACTORIES:
        return getattr(modeling, "fit_" + learner)(
            train_x, train_y, validation_x, validation_y, **kwargs
        )
    model, seconds, classes = fit_final(learner, train_x, train_y, **kwargs)
    metric, score, _ = modeling.score_estimator(
        model, validation_x, validation_y, task=kwargs["task"], target_classes=classes
    )
    return model, metric, score, seconds


def identity(learner):
    if isinstance(learner, str):
        return learner
    return dict(
        name=learner.name,
        adapter=f"{type(learner).__module__}.{type(learner).__qualname__}",
        settings=settings(learner),
    )


def final_config(search, params, final, final_params):
    """Preserve a deliberate split between search and refit without leaking options."""
    resolve(search)
    if final is None:
        final = search
    resolve(final)
    same = search is final or (isinstance(search, str) and search == final)
    return final, params if same and final_params is None else final_params, same


def frame_limit(learner, requested):
    if not bounded(learner):
        return requested
    if name(learner) == "tabfm":
        return min(requested, 100) if requested is not None else 100
    return 10_000 if requested is None else requested


def iteration_budget(learner, params):
    if isinstance(learner, str) and learner == DEFAULT_BACKEND:
        return int((params or {}).get("iterations", 300))
    return None


def fit_frame(
    learner,
    x,
    y,
    *,
    target_classes,
    iterations,
    reference_frame_fit,
    final_fit,
    **kwargs,
):
    """Independent frame fits. No continuation state crosses a forecast origin."""
    if isinstance(learner, str) and learner == DEFAULT_BACKEND:
        return reference_frame_fit(
            x,
            y,
            **kwargs,
            init_model=None,
            target_classes=target_classes or None,
            iterations=iterations,
        )
    return final_fit(
        x, y, model_backend=learner, target_classes=target_classes or None, **kwargs
    )


def staged_backend():
    """The supervisor passes the explicit, persisted choice to its child processes."""
    import os

    backend = os.environ.get("KURVERSC_MODEL_BACKEND", DEFAULT_BACKEND)
    resolve(backend)
    return backend


def stage_params(backend, *, threads, materialize=False):
    """Tiny fits for graph materialization are adapter-specific."""
    if backend == DEFAULT_BACKEND:
        return dict(thread_count=threads, **({"iterations": 1} if materialize else {}))
    if backend == "sklearn" and materialize:
        return {"max_iter": 1}
    return {}


def add_learner_arguments(p):
    """Keep the backend contract identical for recovery and submission."""
    p.add_argument(
        "--model-backend",
        choices=FAST_BACKENDS,
        default=DEFAULT_BACKEND,
    )
    p.add_argument("--device", default=None)
    p.add_argument("--estimators", type=int, default=None)
    p.add_argument("--model-path")
