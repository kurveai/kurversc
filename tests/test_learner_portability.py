"""The selected learner owns every supervised fit, including candidate screening."""

import ast
from dataclasses import replace
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kurversc
from kurversc import compact_history, fast_search, learners, recovery
from kurversc.count_regression import CountMedianRegressor
from kurversc.exposure_regression import ExposureScaledRegressor
from kurversc.quantile_regression import JointQuantileRegressor
from kurversc.temporal_policy import TemporalFitPolicy, fit_temporal_policy
from staged_build import stage_sources
from test_protocol_context_20261020 import definition, splits


@pytest.fixture(autouse=True)
def no_catboost(monkeypatch):
    # Simulate an unavailable native library even when CatBoost is installed.
    monkeypatch.setitem(sys.modules, "catboost", None)


def test_only_catboost_adapter_imports_native_package():
    root = Path(__file__).resolve().parents[1]
    sources = [*(root / "kurversc").rglob("*.py"), *stage_sources(root)]
    for path in sources:
        if path == root / "kurversc" / "catboost_backend.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "catboost" for a in node.names), path
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "catboost", path


def bundle(root):
    inner, outer = splits()
    ids = np.arange(500)
    for key, t in inner.db_state.table_dict.items():
        inner.db_state.table_dict[key] = replace(t, cutoff_boundary="strict")
    inner.db_state.table_dict["actors"].df = pd.DataFrame(dict(id=ids, segment=ids % 3))
    inner.train_table.df = pd.DataFrame(
        dict(actor=ids, when=pd.Timestamp("2020-01-01"), answer=ids % 2)
    )
    outer.val_table.df = inner.train_table.df.assign(when=pd.Timestamp("2020-03-01"))
    outer.eval_table.df = outer.val_table.df.drop(columns="answer").assign(
        when=pd.Timestamp("2020-04-01")
    )
    return kurversc.TaskContext.from_protocol_splits(
        task=definition(),
        inner_split=inner,
        outer_split=outer,
        dataset_name="unregistered",
    ).export(root / "src")


@pytest.mark.parametrize("api", [fast_search, recovery])
def test_complete_search_and_outer_refit_without_proxy(tmp_path, api):
    adapter = learners.Sklearn(max_iter=3, min_samples_leaf=1)
    receipt = api.run(
        bundle(tmp_path), tmp_path / "run", learner=adapter, threads=1, memory="1GiB"
    )
    assert receipt["status"] == "completed"
    assert receipt["heldout_targets_used"] is False
    assert receipt["stages"]["learner"] == adapter.name
    assert receipt["stages"]["settings"]["max_iter"] == 3
    if api is recovery:
        fits = receipt["timings"]["inner_learners"]
        assert any(key.startswith("screen/") for key in fits)
        assert {record["learner"] for record in fits.values()} == {"sklearn"}
    predictions = pd.read_parquet(tmp_path / "run" / "predictions.parquet")
    assert len(predictions) == 500
    assert predictions.prediction.between(0, 1).all()


class Plain:
    """A minimal third-party adapter with no tree or foundation assumptions."""

    name = "custom"

    def __init__(self):
        self.calls = []

    def fit(self, x, y, *, kind, categorical, seed):
        self.calls.append((kind, len(y), seed))
        return lambda batch: np.asarray(batch.iloc[:, 0], dtype=float)


def test_public_search_and_distinct_final_adapter():
    learner = Plain()
    result = kurversc.fit(
        parent_node=pd.DataFrame({"id": range(80), "value": np.arange(80) % 2}),
        parent_key="id",
        parent_timeless=True,
        label_node=kurversc.Labels(
            pd.DataFrame(
                {
                    "id": range(80),
                    "target": ["negative", "positive"] * 40,
                    "split": ["train"] * 60 + ["validation"] * 20,
                }
            ),
            key="id",
            target="target",
            split="split",
            target_history=False,
        ),
        task="classification",
        rerank_top_k=0,
        search_full_data=True,
        continue_on_error=False,
        graph_configs=(
            kurversc.GraphConfig(
                feature_families=("base",),
                depth=1,
                auto_annotate_features=False,
                include_target_history=False,
            ),
        ),
        model_backend="sklearn",
        model_params={"max_iter": 3},
        final_model_backend=learner,
    )
    assert result.fitted_model.model_backend == "custom"
    assert result.fitted_model.validation_score == 1
    assert result.fitted_model.target_classes == ("negative", "positive")
    assert learner.calls and learner.calls[-1][1] == 80


def test_temporal_replay_and_blend_use_caller_and_separate_cache():
    x = pd.DataFrame({"x": np.tile([0.0, 1.0], 60)})
    dates = pd.Series(pd.date_range("2026-01-01", periods=6).repeat(20))
    cache = {}
    kwargs = dict(
        task="regression",
        categorical=[],
        origin="2026-01-08",
        label_horizon="1d",
        refit_frames=1,
        frame_model_cache=cache,
    )
    first, second = Plain(), Plain()
    for adapter in (first, second):
        model, _ = fit_temporal_policy(
            x,
            x.x,
            dates,
            learner=adapter,
            policy=TemporalFitPolicy(
                "pool", mode="pooled", training_frames=2, blend_weight=0.5
            ),
            **kwargs,
        )
        np.testing.assert_array_equal(model.predict(x), x.x)
        assert len(adapter.calls) == 3
    ordered, _ = fit_temporal_policy(
        x,
        x.x,
        dates,
        learner=second,
        policy=TemporalFitPolicy("ordered", readout="ordered_median"),
        **kwargs,
    )
    assert second.calls[-1][0] == "classification"
    # Plain returns x as P(Y <= 0), so the upper bin gets probability 1 - x.
    np.testing.assert_array_equal(ordered.predict(x), 1 - x.x)


def test_weights_and_specialized_heads_do_not_substitute_a_learner():
    x = pd.DataFrame({"v": np.arange(64, dtype=float), "category": ["a", "b"] * 32})
    small = learners.Sklearn(max_iter=3, min_samples_leaf=2)
    with pytest.raises(learners.UnsupportedObjective, match="sample weights"):
        ExposureScaledRegressor(learner=Plain()).fit(x, x.v, x[["v"]])
    with pytest.raises(learners.UnsupportedObjective, match="quantiles"):
        JointQuantileRegressor(learner=small).fit(x, x.v, cat_features=[1])
    with pytest.raises(ImportError, match="pip install --upgrade kurversc"):
        learners.resolve("catboost").fit(
            x, x.v, kind="regression", categorical=[1], seed=0
        )
    # Unseen categorical values must not refit the encoder.
    q = x.iloc[:6].assign(category="unseen")
    exposure = ExposureScaledRegressor(learner=small).fit(
        x, x.v, x[["v"]], cat_features=[1]
    )
    prediction = exposure.predict(q, q[["v"]])
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(
        prediction, pickle.loads(pickle.dumps(exposure)).predict(q, q[["v"]])
    )
    count = CountMedianRegressor(learner=small).fit(x, x.v, cat_features=[1])
    assert (count.predict(q) >= 0).all()
    family = kurversc.LearnedMessageFamily(learner=small)
    family.task_ = "regression"
    scorer = family._fit_scorer(x[["v"]], x.v, np.arange(len(x)) // 2)
    assert family._predict_scorer(scorer, x[["v"]]).shape == (64, 1)


def test_compaction_uses_training_only_ranking_for_plain_learner():
    t = SimpleNamespace(
        entity_col="id",
        time_col="t",
        target_col="y",
        definition=SimpleNamespace(kind="regression"),
    )
    x = pd.DataFrame({"x": np.arange(100.0), "constant": np.zeros(100)})
    assert compact_history.select_numeric(
        t, x, pd.DataFrame({"y": x.x}), learner=Plain()
    ) == ["x"]
