"""Learners for the fast masked graph pipeline. Backends are imported on demand."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from . import modeling
from .catboost_backend import CatBoost as CatBoost


class Learner(Protocol):
    """Return predictions in input order. Plain learners need only name and fit.

    Optional adapter hooks include fit_screen for a cheaper fit of the same
    learner, rank_features for native importance, and fit_objective for
    additional declared objectives. Set bounded_context for in-context models
    and supports_weights only when training actually respects sample weights.
    """

    name: str

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        *,
        kind: str,
        categorical: list[int],
        seed: int,
    ) -> Callable[[pd.DataFrame], np.ndarray]:
        """Return P(y=1) or a numeric forecast, one value per query row."""
        ...


@dataclass(frozen=True)
class TabPFN35:
    """Reuse KurveRSC's versioned factory with a per-fit prediction cache."""

    device: str = "auto"
    estimators: int = 2
    model_path: str | None = None
    name = "tabpfn_v3_5"
    bounded_context = True

    @property
    def adaptive_feature_budget(self):
        # The local 3.5 checkpoint balances 768 columns per estimator.
        return 768 * self.estimators

    def fit(self, x, y, *, kind, categorical, seed):
        if self.estimators < 1:
            raise ValueError("Positive estimator count required")
        options = dict(
            device=self.device,
            n_estimators=self.estimators,
            fit_mode="fit_with_cache",
            memory_saving_mode=True,
            n_preprocessing_jobs=1,
        )
        if self.model_path is not None:
            options["model_path"] = str(self.model_path)
        # Mixed object arrays cause some batches (especially all-missing
        # columns) to be inferred as text. Freeze categorical codes at fit
        # time and pass a homogeneous matrix with the categorical indices.
        levels = {
            x.columns[i]: pd.Index(x.iloc[:, i].dropna().unique()) for i in categorical
        }

        def matrix(frame):
            data = frame.copy(deep=False)
            for name, categories in levels.items():
                codes = categories.get_indexer(frame[name])
                data[name] = np.where(codes < 0, np.nan, codes)
            return data.to_numpy(dtype=np.float64, na_value=np.nan)

        estimator, _, classes = modeling.fit_final_tabpfn_v3_5(
            matrix(x),
            y,
            task=kind,
            categorical=categorical,
            random_state=seed,
            model_params=options,
        )
        if kind == "classification":
            if list(classes) != [0, 1]:
                raise ValueError("Binary labels 0 and 1 required")
            return lambda batch: estimator.predict_proba(matrix(batch))[:, 1]
        return lambda batch: estimator.predict(matrix(batch), output_type="median")


@dataclass(frozen=True)
class KumoTabular:
    """NVIDIA SDM adapter. Keep preprocessing on CPU on Apple Silicon."""

    device: str = "auto"
    estimators: int = 2
    size: str = "large"
    name = "kumotabular"
    bounded_context = True

    def fit(self, x, y, *, kind, categorical, seed):
        try:
            import torch
            import sdm
            from sdm.models import KumoTabular as Native
            from sdm.models.base.callback import Callback
        except ImportError as error:
            raise ImportError(
                "KumoTabular requires the optional NVIDIA structured-data-models package with sdm.models.KumoTabular"
            ) from error
        if self.estimators < 1:
            raise ValueError("Positive estimator count required")
        device = self.device
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        target = torch.device(device)
        metal = target.type == "mps"

        seen = set()

        class Placement(Callback):
            def on_context_preprocessing_end(
                self, model, x, y, x_context_only, related_tables
            ):
                seen.update(x.numerical_columns)
                if metal:
                    return x.to(target), y.to(target), x_context_only, related_tables
                return x, y, x_context_only, related_tables

            def on_query_preprocessing_end(self, model, x, related_tables):
                return (x.to(target) if metal else x), related_tables

            def on_model_forward_end(self, model, out):
                return out.to("cpu") if metal else out

        class MetalModel(Native):
            def _prefetch(self, items, device):
                return super()._prefetch(items, target)

        model_type = MetalModel if metal else Native
        model = model_type(task=kind, size=self.size, pretrained=True, device=target)
        callbacks = [Placement()]
        stypes = {
            k: sdm.Stype.categorical if i in categorical else sdm.Stype.numerical
            for i, k in enumerate(x)
        }
        classification = kind == "classification"
        label_type = sdm.Stype.categorical if classification else sdm.Stype.numerical
        labels = y.astype(int).astype(str) if classification else y
        yt = sdm.TableTensor.from_pandas(
            pd.DataFrame({"target": labels.to_numpy()}), {"target": label_type}
        )

        def as_table(frame):
            return sdm.TableTensor.from_pandas(frame, stypes, device="cpu")

        def precision():
            return (
                torch.autocast("mps", dtype=torch.float16) if metal else nullcontext()
            )

        with torch.inference_mode(), precision():
            model.fit(
                as_table(x),
                yt,
                num_estimators=self.estimators,
                estimator_batch_size=1,
                callbacks=callbacks,
                generator=torch.Generator().manual_seed(seed),
            )

        def predict(batch):
            with torch.inference_mode(), precision():
                output = model.predict(as_table(batch), callbacks=callbacks).to_pandas()
            if classification:
                if set(output) != {"0", "1"} or not np.allclose(
                    output.sum(axis=1), 1.0, atol=1e-4
                ):
                    raise ValueError(
                        "Expected normalized KumoTabular class probabilities"
                    )
                return output["1"].to_numpy(dtype=float)
            return output["q500"].to_numpy(dtype=float)

        predict.audit = {"distinct_preprocessed_columns": len(seen)}
        return predict
