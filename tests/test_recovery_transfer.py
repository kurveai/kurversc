"""Exposure transfer must preserve the exact learner input and sample."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kurversc import recovery_search as search, recovery_transfer as transfer


def phase():
    lib = pytest.importorskip("graphreduce.base_rates")
    graph = SimpleNamespace(
        categorical=["b"],
        exposure=np.array([1.0, 2.0, 4.0, 8.0]),
        foundation=False,
        positions={"early": np.array([0, 1]), "last": np.array([1])},
        budget=SimpleNamespace(seed=9),
        rate_scale=lib.RateScale("magnitude", 1.0),
        phase="inner",
    )
    src = SimpleNamespace(
        task=SimpleNamespace(
            definition=SimpleNamespace(kind="regression"), target_col="y"
        )
    )
    graph.task = src.task
    graph.support = graph.positions
    x = pd.DataFrame(
        dict(a=[11, 22, 33, 44], b=["w", "x", "y", "z"], labels_peer=[9, 8, 7, 6])
    )
    train = pd.DataFrame(dict(y=[9.0, 19.0]))
    ev = pd.DataFrame(dict(other=[0, 1]))
    seen = []

    def fit(data, y, *, kind, categorical, seed):
        seen.append((list(data), data.a.tolist(), categorical, seed))
        np.testing.assert_allclose(y, np.log(10.0))
        return lambda batch: np.full(len(batch), np.log(2.0))

    model = SimpleNamespace(fit=fit)
    groups = {"a": ["b", "labels_peer", "a"], "b": ["a", "labels_peer"]}
    return search.Phase(src, graph, x, train, ev, groups, model, 1, {}), seen


def test_relative_preserves_types_order_support_and_raw_targets():
    p, seen = phase()
    specs = {
        "first": search.Candidate("a", "early", False),
        "second": search.Candidate("b", "last"),
    }
    predictions = transfer.relative_members(p, specs)
    assert list(predictions) == list(specs)
    for v in predictions.values():
        np.testing.assert_allclose(v, [7.0, 15.0])
    assert seen == [(["b", "a"], [11, 22], [0], 9), (["a", "labels_peer"], [22], [], 9)]
    assert "rates" not in p.groups and p.train.y.tolist() == [9.0, 19.0]
    assert set(p.audit) == {"relative/first", "relative/second"}


def test_relative_fails_closed_before_fitting():
    p, seen = phase()
    p.graph.phase = "outer"
    with pytest.raises(ValueError, match="frozen"):
        transfer.attach_scale(p.graph, p.x)
    with pytest.raises(ValueError, match="native"):
        transfer.relative_members(
            p, {"ordered": search.Candidate("a", "early", False, "ordered")}
        )
    p.graph.exposure = np.array([1.0])
    with pytest.raises(ValueError, match="exposure"):
        transfer.relative_members(p, {"native": search.Candidate("a", "early")})
    p.graph.task.definition.kind = "classification"
    with pytest.raises(ValueError, match="requires regression"):
        transfer.attach_scale(p.graph, p.x)
    assert not seen
