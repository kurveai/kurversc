"""Task-independent preset and conservative admission invariants."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kurversc.tuning import (
    TEMPORAL_CONSERVATIVE_V1 as PROFILE,
    catboost_tuning_candidates,
    graph_tuning_options,
    tuning_contract,
)


def test_learner_independent_selection_profile_has_no_catboost_parameter_grid():
    from kurversc.tuning import TEMPORAL_SELECTION_V1, TUNING_PROFILES

    assert TEMPORAL_SELECTION_V1 in TUNING_PROFILES
    assert catboost_tuning_candidates(TEMPORAL_SELECTION_V1) == ()
    assert graph_tuning_options(TEMPORAL_SELECTION_V1) == graph_tuning_options(PROFILE)
    contract = tuning_contract(TEMPORAL_SELECTION_V1)
    assert contract["candidates"] == []
    assert contract["require_recent_confidence_bound"] is True
    assert contract["dataset_specific_choices"] is False


def test_default_profile_is_unchanged_and_candidate_parameters_are_owned():
    assert catboost_tuning_candidates() == ()
    assert graph_tuning_options() == {}
    choices = catboost_tuning_candidates(PROFILE)
    assert len(choices) == 6 and len({name for name, _ in choices}) == 6
    choices[0][1]["iterations"] = 1
    assert catboost_tuning_candidates(PROFILE)[0][1]["iterations"] == 600
    assert all(params["iterations"] >= 300 for _, params in choices[1:])
    with pytest.raises(ValueError, match="Unknown tuning"):
        catboost_tuning_candidates("task-specific-preset")


@pytest.mark.parametrize(
    "metric,old,recent",
    [
        ("roc_auc", (0.99, 0.99, 0.79), (0.7, 0.7, 0.80)),
        ("mae", (1.0, 1.0, 10.1), (9.0, 9.0, 10.0)),
    ],
)
def test_latest_better_graph_cannot_be_replaced_by_smaller_old_fold_winner(
    metric, old, recent
):
    from kurversc import GraphConfig
    from kurversc.core import _select_temporal_rerank_trials
    from kurversc.search import Trial

    def trial(scores, width, depth):
        mean = float(np.mean(scores))
        return Trial(
            config=GraphConfig(depth=depth),
            metric=metric,
            validation_score=mean,
            objective_score=mean if metric == "roc_auc" else -mean,
            feature_count=width,
            train_rows=100,
            validation_rows=100,
            feature_seconds=0.0,
            model_seconds=0.0,
            cutoff_labels=("older-1", "older-2", "recent"),
            cutoff_scores=scores,
            cutoff_standard_errors=(0.1, 0.1, 0.1),
        )

    small, large = trial(old, 50, 1), trial(recent, 1500, 2)
    opts = graph_tuning_options(PROFILE)
    selected = _select_temporal_rerank_trials(
        [small, large],
        classification_negligible_gain=0.002,
        regression_negligible_relative_gain=0.005,
        complexity_uncertainty_multiplier=1.0,
        complexity_selector=opts["complexity_selector"],
        practical_recent_ties=opts["rerank_practical_recent_ties"],
        complexity_classification_loss_cap=opts[
            "rerank_complexity_classification_loss_cap"
        ],
        complexity_regression_relative_loss_cap=opts[
            "rerank_complexity_regression_relative_loss_cap"
        ],
    )[-1]
    assert selected is large


def test_optional_fit_preserves_graph_support_and_uses_fixed_budget(monkeypatch):
    from scripts import benchmark_generic_readouts as module

    x = pd.DataFrame({"signal": [0.0, 1.0]})
    y = pd.Series([0, 1])
    times = pd.Series(pd.to_datetime(["2020-01-01", "2020-02-01"]))
    raw = {"model_params": {"iterations": 300, "thread_count": 1}, "row_limit": 100}
    policy, phase, meta = object(), {"fit_origin": "2020-03-01"}, {"metric": "roc_auc"}
    seen = {}

    def fitter(tx, ty, tt, vx, **kwargs):
        assert tx is x and ty is y and tt is times and vx is x
        seen.update(kwargs)
        return np.array([0.2, 0.8]), {"policy": "unchanged"}

    monkeypatch.setattr(module, "fit_prediction", fitter)
    name, params = catboost_tuning_candidates(PROFILE)[0]
    prediction, audit = module.fit_tuned_catboost(
        name,
        x,
        y,
        times,
        x,
        args=SimpleNamespace(tuning_profile=PROFILE, threads=4),
        raw=raw,
        meta=meta,
        policy=policy,
        phase=phase,
        seed=2,
    )
    assert seen["policy"] is policy and seen["phase"] is phase and seen["seed"] == 2
    assert seen["raw"]["model_params"]["iterations"] == params["iterations"]
    assert raw["model_params"]["iterations"] == 300
    assert not audit["per_fold_early_stopping"]


def test_recent_confidence_required_uniformly_when_profile_enabled(monkeypatch):
    import kurversc.temporal_policy as temporal

    rows = []
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    for origin in ["2020-01-01", "2020-02-01"]:
        for seed in range(3):
            for name, error in [("incumbent", 0.3), ("candidate", 0.2)]:
                rows.append(
                    dict(
                        origin=origin,
                        seed=seed,
                        policy=name,
                        truth=truth,
                        prediction=truth + error,
                        groups=np.arange(4),
                    )
                )
    monkeypatch.setattr(temporal, "_temporal_gain_lower_bound", lambda *a, **kw: 0.1)
    monkeypatch.setattr(temporal.np, "quantile", lambda *a, **kw: -0.001)
    kw = dict(
        task="regression", minimum_origins=2, minimum_seeds=3, bootstrap_repeats=20
    )
    assert temporal.select_temporal_policy(rows, **kw)["selected"] == "candidate"
    result = temporal.select_temporal_policy(
        rows, **kw, require_recent_lower_bound=True
    )
    assert result["selected"] == "incumbent"
    assert (
        result["candidates"]["candidate"]["reason"] == "no_confident_recent_improvement"
    )


def test_production_complexity_substitution_cannot_spend_predictive_loss():
    from test_uniform_finalist_check import trial, cases
    from scripts.benchmark_production_finalists_v2 import compare_cases

    candidate = cases()
    for row in candidate.values():
        row["prediction"][0] = 0.58
    assert (
        compare_cases(trial(1200), trial(450), cases(), candidate)["selected"]
        == "challenger"
    )
    assert (
        compare_cases(
            trial(1200), trial(450), cases(), candidate, require_no_loss=True
        )["selected"]
        == "incumbent"
    )


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_native_candidate_fits_both_task_types_on_unseen_numeric_schema(kind):
    from scripts.benchmark_generic_readouts import fit_tuned_catboost
    from kurversc.temporal_policy import TemporalFitPolicy

    rng = np.random.default_rng(7)
    x = pd.DataFrame({"a": rng.normal(size=96), "b": rng.normal(size=96)})
    y = (x.a > 0).astype(int) if kind == "classification" else x.a * 2 + x.b * 0.2
    times = pd.Series(np.repeat(pd.date_range("2020-01-01", periods=4, freq="MS"), 24))
    policy = TemporalFitPolicy("support", mode="pooled", training_frames=2)
    meta = dict(
        metric="roc_auc" if kind == "classification" else "mae",
        label_horizon="1D",
        feature_schema=dict(
            columns=list(x), categorical_columns=[], datetime_columns=[]
        ),
    )
    raw = dict(model_params={}, row_limit=100000, observed_refit_frames=1)
    name, _ = catboost_tuning_candidates(PROFILE)[0]
    prediction, audit = fit_tuned_catboost(
        name,
        x,
        y,
        times,
        x.tail(8),
        args=SimpleNamespace(tuning_profile=PROFILE, threads=2),
        raw=raw,
        meta=meta,
        policy=policy,
        phase=dict(fit_origin="2020-05-01"),
        seed=0,
    )
    assert prediction.shape == (8,) and np.isfinite(prediction).all()
    assert audit["model_params"]["iterations"] == 600
