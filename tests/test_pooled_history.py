"""Checks on the optional pooled historical forecast policy."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, logit

from kurversc import pooled_history as ph


def adapter():
    return SimpleNamespace(name="test_adapter", fit=lambda: None, bounded_context=False)


def history():
    rng = np.random.default_rng(17)
    y = rng.integers(2, size=6000)
    p = expit(rng.normal(size=len(y)))
    q = expit(rng.normal(size=len(y)))
    return [
        ph.observe(
            learner=adapter(),
            origin=i,
            available=i + 1,
            entities=np.arange(len(y)),
            y=y,
            reference=p,
            pooled=q,
        )
        for i in range(3)
    ]


def choose(h, learner=None, arm="reference", cutoff=3):
    return ph.select(
        h, learner=learner or adapter(), as_of=cutoff, primary_arm=arm, alpha=0.05 / 12
    )


def favorable(winner="odds"):
    records = []
    for obs in history():
        terms = np.tile([1, -1], len(obs.period.entities) // 2) * 1e-6
        gains = {
            n: ph.tb.Comparison(0.01 if n == winner else 0.001, terms)
            for n in obs.period.effects
        }
        records.append(replace(obs, period=replace(obs.period, effects=gains)))
    return records


@pytest.mark.parametrize("arm", ["prob", "odds"])
def test_quarter_weight_and_adapter(arm):
    h = favorable(arm)
    d = choose(h)
    assert d.arm == arm
    p, q = np.array([0.2, 0.9]), np.array([0.01, 0.6])
    expected = (
        expit(0.75 * logit(p) + 0.25 * logit(q))
        if arm == "odds"
        else 0.75 * p + 0.25 * q
    )
    np.testing.assert_allclose(d.apply(p, learner=adapter(), pooled=q), expected)
    with pytest.raises(ValueError, match="changed"):
        d.apply(p, learner="changed", pooled=q)
    with pytest.raises(ValueError, match="aligned"):
        d.apply(p, learner=adapter(), pooled=q[:1])
    for invalid in [None, [-1.0, 0.0], [np.nan, 0.0]]:
        with pytest.raises(ValueError):
            d.apply(p, learner=adapter(), pooled=invalid)


def test_fallback_only_when_supported():
    h = favorable()
    limited = adapter()
    limited.bounded_context = True
    for decision in [
        choose(h[:2]),
        choose([]),
        choose(h, limited),
        choose(h, arm="timing"),
        choose(h, arm="plain"),
        choose(favorable("half")),
    ]:
        assert decision.arm == "reference"
        np.testing.assert_array_equal(decision.apply([0.1], learner=adapter()), [0.1])
        with pytest.raises(ValueError, match="extra"):
            decision.apply([0.1], learner=adapter(), pooled=[0.9])


def test_dates_consistency_and_entities():
    h = favorable()
    with pytest.raises(ValueError, match="matching"):
        choose([*h[:2], replace(h[-1], backend="changed")])
    with pytest.raises(ValueError, match="mature"):
        choose(h, cutoff=2)
    with pytest.raises(ValueError, match="unique"):
        ph.observe(
            learner=adapter(),
            origin=0,
            available=1,
            entities=[1, 1],
            y=[0, 1],
            reference=[0.4, 0.6],
            pooled=[0.3, 0.7],
        )
    bad = {n: replace(e, gain=-0.0001) for n, e in h[0].period.effects.items()}
    h[0] = replace(h[0], period=replace(h[0].period, effects=bad))
    assert choose(h).arm == "reference"


def test_boundary_odds():
    d = choose(favorable())
    p = d.apply([0.0, 1.0], learner=adapter(), pooled=[1.0, 0.0])
    assert 0 < p[0] < 0.5 < p[1] < 1
