"""Independent checks for paired entity validation, no external datasets."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, roc_auc_score

from kurversc import fast_selection as selection
from kurversc.fast import compare_graphs


def compare(y, plain, extra, entities=None, kind="classification"):
    n = len(y)
    src = SimpleNamespace(
        task=SimpleNamespace(
            definition=SimpleNamespace(kind=kind), entity_col="id", target_col="y"
        ),
        metric=roc_auc_score if kind == "classification" else mean_absolute_error,
    )
    test = pd.DataFrame(
        dict(id=np.arange(n) if entities is None else entities, y=y),
        index=np.arange(n) + 17,
    )
    result = compare_graphs(src, test, {"policy": plain}, {"policy": extra})
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_paired_draws_match_explicit_resampling_with_ties_and_repeated_users(
    kind, monkeypatch
):
    monkeypatch.setattr(selection, "REPEATS", 40)
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(16), np.arange(1, 17))
    y = rng.integers(0, 2, len(groups)).astype(float)
    base = rng.integers(0, 3, len(y)) / 2
    extra = rng.integers(0, 3, len(y)) / 2
    got = list(selection._resample_gains(kind, y, base, extra, groups, 16))
    expected = []
    rng = np.random.default_rng(selection.BOOTSTRAP_SEED)
    for _ in range(selection.REPEATS):
        idx = np.concatenate(
            [np.flatnonzero(groups == i) for i in rng.integers(16, size=16)]
        )
        if kind == "classification":
            if len(np.unique(y[idx])) == 2:
                expected.append(
                    roc_auc_score(y[idx], extra[idx]) - roc_auc_score(y[idx], base[idx])
                )
        else:
            expected.append(
                mean_absolute_error(y[idx], base[idx])
                - mean_absolute_error(y[idx], extra[idx])
            )
    np.testing.assert_allclose(got, expected, atol=1e-14)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_clear_improvement_passes_both_checks_and_is_reproducible(kind):
    y = np.tile([0.0, 1.0], 120)
    entities = np.repeat(np.arange(120), 2)
    result = compare(y, 1 - y, y, entities, kind)
    assert result["chosen"] == "propagation"
    for key in ["full", "confirmation"]:
        assert result["evidence"][key]["interval"] == pytest.approx([1.0, 1.0])
        assert result["evidence"][key]["valid_draws"] == selection.REPEATS
    assert result["evidence"]["confirmation"]["entities"] == 80
    assert result == compare(y[::-1], (1 - y)[::-1], y[::-1], entities[::-1], kind)
    for competitor in (1 - y, np.full_like(y, 0.5)):
        assert (
            compare(y, competitor, competitor, entities, kind)["chosen"] == "baseline"
        )
    assert compare(y, y, 1 - y, entities, kind)["chosen"] == "baseline"


def test_single_better_ranking_is_not_enough():
    y = np.tile([0.0, 1.0], 100)
    base = np.arange(len(y), dtype=float) / len(y)
    extra = base.copy()
    extra[1], extra[2] = extra[2], extra[1]
    result = compare(y, base, extra)
    full = result["evidence"]["full"]
    assert full["gain"] == pytest.approx(1 / 10000)
    assert full["interval"][0] <= 0
    assert result["chosen"] == "baseline"
    assert result["evidence"]["reason"] == "full_inconclusive"


def test_many_rows_from_one_better_entity_cannot_force_a_switch():
    entities = np.repeat(np.arange(100), 30)
    y = np.zeros(len(entities))
    base = (entities == 3).astype(float)
    result = compare(y, base, y, entities, "regression")
    assert result["chosen"] == "baseline"
    assert result["evidence"]["full"]["interval"][0] == 0
    assert result["evidence"]["full"]["entities"] == 100


def test_confirmation_can_veto_a_strong_in_sample_gain():
    entities = np.repeat(np.arange(90), 2)
    calibration = selection.calibration_mask(entities)
    assert np.array_equal(calibration[::2], calibration[1::2])
    y = np.zeros(len(entities))
    base = np.ones(len(entities))
    extra = np.where(calibration, 0.0, 1.05)
    result = compare(y, base, extra, entities, "regression")
    assert result["evidence"]["full"]["passed"]
    assert result["evidence"]["confirmation"]["gain"] < 0
    assert result["chosen"] == "baseline"
    assert result["evidence"]["reason"] == "confirmation_no_gain"


def test_confirmation_labels_do_not_fit_confirmation_weights():
    entities = np.arange(150)
    calibration = selection.calibration_mask(entities)
    src = SimpleNamespace(
        task=SimpleNamespace(
            definition=SimpleNamespace(kind="regression"),
            entity_col="id",
            target_col="y",
        ),
        metric=mean_absolute_error,
    )
    # Switch which model is better on the confirmation rows without changing
    # any calibration label. Only the full-validation weights should change.
    plain = {"a": np.full(150, 10.0), "b": np.full(150, 11.0)}
    extra = {"a": np.zeros(150), "b": np.ones(150)}
    results = []
    for value in (0.0, 1.0):
        test = pd.DataFrame({"id": entities, "y": np.where(calibration, 0.0, value)})
        result = compare_graphs(src, test, plain, extra)
        assert result["chosen"] == "propagation"
        results.append(result)
    a, b = results
    assert a["evidence"]["calibration_weights"] == b["evidence"]["calibration_weights"]
    assert a["propagation"]["weights"] != b["propagation"]["weights"]


def test_too_few_usable_draws_cannot_promote(monkeypatch):
    monkeypatch.setattr(selection, "_resample_gains", lambda *args: iter([0.5] * 980))
    y = np.tile([0.0, 1.0], 100)
    result = compare(y, 1 - y, y)
    assert result["evidence"]["reason"] == "full_insufficient_valid_draws"
    assert result["chosen"] == "baseline"


def test_undefined_auc_insufficient_support_or_missing_entities():
    y = np.zeros(60)
    assert compare(y, y, y.copy())["chosen"] == "baseline"
    y[:4] = 1.0
    assert (
        compare(y, 1 - y, y)["evidence"]["reason"] == "full_insufficient_class_support"
    )
    y[:] = ~selection.calibration_mask(np.arange(60))
    assert (
        compare(y, 1 - y, y)["evidence"]["reason"] == "insufficient_calibration_support"
    )
    assert compare(y, 1 - y, y, np.zeros(60), "regression")["chosen"] == "baseline"
    with pytest.raises(ValueError, match="finite"):
        compare(y, 1 - y, y * np.nan)
    with pytest.raises(ValueError, match="entity"):
        selection.paired_evidence("regression", y, y, y, np.full(60, np.nan))
    with pytest.raises(ValueError, match="shape"):
        selection.paired_evidence("classification", y, 1 - y, y[:5], np.arange(60))
