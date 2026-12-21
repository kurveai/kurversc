"""Validation boundaries for the optional portable text ensemble."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kurversc import portable_text_policy as policy
from kurversc import submission


def test_replay_support_matches_mature_rows_and_matrix_order():
    task = SimpleNamespace(
        time_col="date",
        label_available_at="ready",
        target_col="result",
        definition=SimpleNamespace(kind="classification"),
    )
    dates = pd.date_range("2020-01-01", periods=5, freq="7D").repeat(2)
    df = pd.DataFrame(
        dict(date=dates, ready=dates + pd.Timedelta(days=7), result=[0, 1] * 5)
    )
    df.loc[0, "ready"] = dates[6]
    phase = SimpleNamespace(
        graph=SimpleNamespace(projected=False),
        source=SimpleNamespace(task=task, manifest={"inner_cutoff": dates[-1]}),
        train=df.iloc[:8],
        evaluation=df.iloc[8:].reset_index(drop=True),
    )
    origins = list(policy._origins(phase))
    assert [d for d, *_ in origins] == [dates[8], dates[6], dates[4]]
    for date, train, query, rows in origins:
        assert train.date.lt(date).all() and train.ready.le(date).all()
        assert query.date.eq(date).all()
        pd.testing.assert_frame_equal(
            pd.concat([train, query], ignore_index=True),
            df.iloc[rows].reset_index(drop=True),
        )
    np.testing.assert_array_equal(origins[-1][-1], [1, 2, 3, 4, 5])
    phase.graph.projected = True
    with pytest.raises(policy.sc.ChallengerUnavailable):
        list(policy._origins(phase))


def test_text_fallback_preserves_tabular_predictions(monkeypatch):
    def unavailable(*args):
        raise policy.sc.ChallengerUnavailable("No parent text")

    base = np.array([0.7, 0.3])
    monkeypatch.setattr(policy.portable_policy, "select", lambda phase: {})
    monkeypatch.setattr(policy, "_validate", unavailable)
    monkeypatch.setattr(policy.portable_policy, "combine", lambda *args: base)
    selection = policy.select(None)
    assert selection["text_ensemble"] == dict(accepted=False, reason="No parent text")
    assert policy.combine(None, selection, {}, {}, None, {}) is base


def test_text_requires_portable_search(tmp_path):
    with pytest.raises(ValueError, match="portable search"):
        submission.run_bundle(tmp_path, tmp_path / "out", text_ensemble=True)
