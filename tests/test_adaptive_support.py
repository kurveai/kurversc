"""Temporal support nomination and paired, learner-independent forecast decisions."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kurversc import adaptive_support as ad, recovery_context as rc
from kurversc import support_policy as policy


def fixture():
    t = SimpleNamespace(
        definition=SimpleNamespace(kind="classification"),
        entity_col="object",
        time_col="date",
        target_col="response",
        timedelta=pd.Timedelta(days=1),
        label_available_at=None,
    )
    train = pd.DataFrame(
        dict(
            object=np.arange(24),
            date=np.repeat(pd.date_range("2017-03-01", periods=3), 8),
            response=np.tile([0, 1], 12),
        )
    )
    b = rc.Budget(screen_rows=8, rows=24)
    dates = pd.date_range("2017-03-04", periods=2)
    kwargs = dict(cutoff=dates[0], query_times=dates[:1], budget=b)
    return t, train, rc.supports(t, train, b, foundation=False, inner=False), kwargs


def test_shortest_support_and_multiple_forecast_origins():
    task, train, positions, kw = fixture()
    assert ad.nominate(task, train, positions, **kw) == ad.Support(
        "recent", 8, 8, 1, 8.0, True
    )
    kw["query_times"] = pd.date_range(kw["cutoff"], periods=2)
    assert ad.nominate(task, train, positions, **kw).name == "two"
    kw["query_times"] = pd.date_range(kw["cutoff"], periods=4)
    a = ad.nominate(task, train, positions, **kw)
    assert a.name == "pool" and not a.sufficient


def test_label_imbalance_and_repeated_entities():
    task, train, pos, kw = fixture()
    train.loc[16:22, "response"] = 0
    assert ad.nominate(task, train, pos, **kw).name == "two"
    train["object"] = np.arange(len(train)) % 8
    kw["budget"] = replace(kw["budget"], screen_rows=10)
    chosen = ad.nominate(task, train, pos, **kw)
    assert chosen.name == "pool" and chosen.entities == 8 and not chosen.sufficient


def test_mature_ledger_and_late_release():
    t, train, pos, kw = fixture()
    train["ready"] = train.date + t.timedelta
    t.label_available_at = "ready"
    assert ad.nominate(t, train, pos, **kw).name == "recent"
    train.loc[21, "ready"] += t.timedelta
    with pytest.raises(ValueError, match="mature"):
        ad.nominate(t, train, pos, **kw)
    with pytest.raises(ValueError, match="origins"):
        ad.nominate(t, train, pos, **dict(kw, query_times=train.date))


@pytest.mark.parametrize("bad", [[0, 0], [1, 0], [0, 24], [-1, 0], [2.5, 3], []])
def test_invalid_positions(bad):
    t, train, pos, kw = fixture()
    with pytest.raises(ValueError, match="training support"):
        ad.nominate(t, train, dict(pos, recent=bad), **kw)


def test_projected_support_and_rename():
    t, train, pos, kw = fixture()
    pos = {k: pos[k] for k in ["recent", "two", "pool"]}
    pos["pool"] = np.arange(0, 24, 3)
    expected = ad.nominate(t, train, pos, **kw)
    keep, positions = rc.project(pos, len(train))
    tr = train.iloc[keep].rename(columns={"response": "flag"})
    t.target_col = "flag"
    assert ad.nominate(t, tr, positions, **kw) == expected


def test_missing_fields_and_caps():
    t, train, pos, kw = fixture()
    with pytest.raises(ValueError, match="pool"):
        ad.nominate(t, train, {}, **kw)
    with pytest.raises(ValueError, match="training support"):
        ad.nominate(t, train, pos, **dict(kw, budget=rc.Budget(rows=4)))
    train.loc[16:, "response"] = 1
    with pytest.raises(ValueError, match="classes"):
        ad.nominate(t, train, pos, **kw)


SUP = ad.Support("pool", 800, 500, 3, 720.0, False)


def observations(*, equal=False):
    rng = np.random.default_rng(123)
    for j in range(2):
        y = np.tile([0.0, 1.0], 600)
        base = rng.random(len(y))
        timed = np.clip(0.65 * y + 0.35 * rng.random(len(y)), 0.0, 1.0)
        yield policy.observe(
            SUP,
            learner="configured",
            origin=j,
            available=j + 1,
            entities=np.arange(len(y)),
            y=y,
            reference=base,
            timing=timed,
            plain=timed if equal else base,
        )


def test_call_only_the_supported_arm():
    choice = policy.select(observations(), SUP, as_of=2, learner="configured")
    assert choice.arm == "timing"
    values = choice.apply(
        [0.1, 0.9],
        learner=SimpleNamespace(name="configured"),
        companion=[0.3, 0.5],
        support=SUP,
    )
    np.testing.assert_allclose(values, [0.2, 0.7])
    with pytest.raises(ValueError, match="support"):
        choice.apply(
            [0.1, 0.9],
            learner="configured",
            companion=[0.3, 0.5],
            support=replace(SUP, name="two"),
        )
    with pytest.raises(ValueError, match="changed"):
        choice.apply([0.1, 0.9], learner="other")
    with pytest.raises(ValueError, match="Unaligned"):
        choice.apply([0.1, 0.9], learner="configured", companion=[0.3], support=SUP)


def test_tied_increment_prefers_cheaper_arm():
    choice = policy.select(observations(equal=True), SUP, as_of=2, learner="configured")
    assert choice.arm == "plain"


def test_insufficient_history_abstains_without_fit():
    choice = policy.select([next(observations())], SUP, as_of=2, learner="configured")
    assert choice.arm == "reference"
    np.testing.assert_array_equal(
        choice.apply([0.4, 0.6], learner="configured"), [0.4, 0.6]
    )
    with pytest.raises(ValueError, match="No extra"):
        choice.apply([0.4, 0.6], learner="configured", companion=[0.4, 0.6])


def test_reject_immature_or_different_forecasts():
    with pytest.raises(ValueError, match="mature"):
        policy.select(observations(), SUP, as_of=1, learner="configured")
    with pytest.raises(ValueError, match="matching"):
        policy.select(observations(), SUP, as_of=2, learner="other")
    with pytest.raises(ValueError, match="probabilities"):
        policy.observe(
            SUP,
            learner="configured",
            origin=1,
            available=2,
            entities=[1, 2],
            y=[0, 1],
            reference=[0, 0.2],
            timing=[0, np.nan],
            plain=[0.1, 0.2],
        )
