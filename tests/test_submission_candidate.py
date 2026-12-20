"""Protocol checks independent of task names and saved benchmark artifacts."""

from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest

from kurversc import recovery_search as search, submission, submission_policy as policy


def test_same_versioned_policy_for_any_bundle(monkeypatch, tmp_path):
    def capture(context, output, **settings):
        return context, output, settings

    monkeypatch.setattr(submission.recovery, "run", capture)
    a, b, options = submission.run_bundle(
        tmp_path / "unknown", tmp_path / "trial", seed=38, model_backend="sklearn"
    )
    assert a.name == "unknown" and b.name == "trial"
    assert (
        options["candidate_policy"] is policy and policy.PROFILE == submission.PROFILE
    )
    assert options["learner"] == "sklearn" and options["budget"].seed == 38
    assert options["base_rate_features"] and options["adaptive_features"]


def test_temporal_validation_excludes_unmatured_targets():
    horizon = pd.Timedelta("3D")
    cut = pd.Timestamp("2025-02-05")
    task = NS(
        time_col="when",
        target_col="amount",
        timedelta=horizon,
        label_available_at=None,
        definition=NS(kind="regression"),
    )
    src = NS(
        task=task,
        manifest={"inner_cutoff": cut},
        mature_labels=lambda f, t: f[f.when + horizon <= t].copy(),
    )
    ledger = pd.DataFrame(
        {"when": pd.date_range("2025-01-01", periods=45), "amount": np.arange(45)}
    )
    dates = pd.Series([cut, cut + pd.Timedelta("4D")])
    periods = list(policy.windows(src, ledger, dates))
    assert len(periods) == 2
    for (start, train, query), end in zip(periods, [periods[1][0], cut], strict=True):
        assert (train.when + horizon <= start).all()
        assert (query.when >= start).all() and (query.when + horizon <= end).all()
        assert set(train.amount).isdisjoint(query.amount)
    task.label_available_at = "release"
    with pytest.raises(policy.replay.ReplayUnavailable):
        list(policy.windows(src, ledger, dates))


def test_exposure_guard_uses_each_member_training_indices():
    phase = NS(
        source=NS(task=NS()),
        graph=NS(
            positions={"recent": np.array([0, 2])},
            exposure=np.array([1, 100, 2, 1.5, 50.0]),
        ),
        train=range(3),
    )
    keys = {
        "r": search.Candidate("rates", "recent", True, "relative"),
        "a": search.Candidate("base", "pool"),
    }
    log = {}
    actual = policy.combine(
        phase,
        {"weights": {"r": 0.75, "a": 0.25}},
        keys,
        {"r": np.array([12.0, 85.0]), "a": np.array([4.0, 5.0])},
        None,
        log,
    )
    np.testing.assert_equal(actual, [10.0, 5.0])
    assert log["exposure_support"]["r"]["direct"] == 1


def test_replay_never_reorders_or_uses_unsupported_rows():
    phase = NS(
        source=NS(task=NS(entity_col="id", time_col="date")),
        evaluation=pd.DataFrame(dict(id=[10, 11], date=[2, 2])),
    )
    partial = phase.evaluation.assign(
        group=["prior_label", "neither"], replayed=[1.0, 0.0]
    )
    selection = {
        "weights": {"x": 1.0},
        "snapshot_replay": {
            "rule": {
                "weight": 0.5,
                "eligible": ["prior_label"],
                "kind": "classification",
            }
        },
    }
    args = (
        phase,
        selection,
        {"x": search.Candidate("base", "pool")},
        {"x": np.array([0.0, 1.0])},
    )
    np.testing.assert_equal(policy.combine(*args, partial, {}), [0.5, 1.0])
    with pytest.raises(ValueError, match="keys"):
        policy.combine(*args, partial.iloc[::-1], {})


def test_synchronous_schedule_skips_replay():
    cut = pd.Timestamp("2020-01-01")
    phase = NS(
        source=NS(
            task=NS(time_col="date", timedelta=pd.Timedelta("1D")),
            manifest={"inner_cutoff": cut},
        ),
        evaluation=pd.DataFrame({"date": [cut, cut]}),
    )
    result = policy.challenge(phase, {}, memory="1GiB", spill=None)
    assert not result["accepted"] and "No delay" in result["reason"]
