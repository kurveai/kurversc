"""Portable calibration and refit boundaries for the context search."""

from types import SimpleNamespace as NS
import sys
import numpy as np
import pandas as pd
import pytest
from kurversc import adaptive_search, context_search, submission
from test_portable_policy import BinaryAdapter, regression_bundle


def test_masked_run_on_bounded_adapter(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)
    backend = BinaryAdapter()
    result = submission.run_bundle(
        regression_bundle(tmp_path),
        tmp_path / "out",
        model_backend=backend,
        portable=True,
        text_ensemble=True,
        context_search=True,
        threads=1,
        memory="1GiB",
    )
    assert result["profile"] == context_search.Policy.PROFILE
    assert result["heldout_targets_used"] is False
    assert result["stages"]["learner"] == "plain" and backend.calls
    assert "full_calibration" not in result["stages"]["adaptive"]


def test_training_window_and_numeric_selection_use_no_query_labels(monkeypatch):
    tr = pd.DataFrame(dict(y=np.tile([0.0, 2.0], 60), date=np.repeat(np.arange(4), 30)))
    task = NS(target_col="y", time_col="date", definition=NS(kind="regression"))
    g = NS(
        positions={"pool": np.arange(120), "three": np.arange(30, 120)}, projected=True
    )
    phase = NS(
        source=NS(task=task),
        train=tr,
        graph=g,
        learner=BinaryAdapter(),
        groups={"base": ["v"]},
    )
    monkeypatch.setattr(context_search, "_ranked", lambda p: ["v"])
    spec = context_search.C("base", "three")
    found = list(context_search.finalists(phase, {"weights": {spec.name: 1}}))
    assert found == [
        (
            "ranked_distribution",
            [context_search.C("ranked", "three", True, "zero_aware")],
        )
    ]


def test_sparse_median_uses_occurrence_ranking_on_training_rows_only():
    rng = np.random.default_rng(58)
    x = pd.DataFrame(rng.normal(size=(630, 150)), columns=[f"v{i}" for i in range(150)])
    train = pd.DataFrame({"response": (x.v149.iloc[:600] > 0.5).astype(float)})
    task = NS(target_col="response", definition=NS(kind="regression"))
    graph = NS(
        positions={"pool": np.arange(600)},
        projected=False,
        budget=NS(screen_rows=1000, seed=0),
    )
    phase = NS(
        source=NS(task=task),
        train=train,
        x=x,
        graph=graph,
        learner=BinaryAdapter(),
        groups={"base": ["v0"], "joint": list(x), "compact": list(x)[:32]},
    )
    reference = {"weights": {context_search.C("base", "pool").name: 1.0}}

    def chosen():
        [(name, [spec])] = context_search.finalists(phase, reference)
        assert name == "window_median" and spec.estimator == "context_median"
        return phase.groups[spec.view]

    columns = chosen()
    assert len(columns) == 32 and columns[0] == "v149"
    x.iloc[len(train) :] = 1e6
    train["response"] *= rng.uniform(2, 20, size=len(train))
    assert chosen() == columns
    train["response"] = 1.0 - (train.response > 0).astype(float)
    assert chosen() == ["v0"]


@pytest.mark.parametrize("held_truth", [0.0, 1.0])
def test_confirmation_cannot_pick_winner(monkeypatch, held_truth):
    n = 360
    mask = np.arange(n) < 120
    task = NS(target_col="y", entity_col="id", definition=NS(kind="regression"))
    source = NS(task=task, metric=lambda y, p: float(np.mean(np.abs(y - p))))
    ev = pd.DataFrame(dict(id=np.arange(n), y=np.where(mask, 0.0, held_truth)))
    phase = NS(
        source=source,
        evaluation=ev,
        graph=NS(foundation=False),
        learner=BinaryAdapter(),
        predict=lambda spec: np.full(n, 0.0 if spec.view == "first" else 1.0),
    )
    monkeypatch.setattr(adaptive_search, "candidates", lambda phase: [])

    def finalists(phase, reference):
        for name in ["first", "second"]:
            yield name, [context_search.C(name, "pool")]

    base = {"base": np.full(n, 0.6)}
    info, winner = adaptive_search.challenge(
        phase, mask, np.flatnonzero(mask), base, base, base, finalists=finalists
    )
    assert info["challenger"] == "first-pool-history-native"
    assert (winner is not None) == (held_truth == 0.0)


def test_constant_ages_and_nonzero_spread(tmp_path):
    from test_fast_propagation import fixture
    from kurversc.fast_graph import SharedGraph

    src = fixture(tmp_path)
    graph = SharedGraph(src, "inner", tmp_path / "spill", threads=4, memory="512MiB")
    try:
        graph.requests()
        graph.build(graph.root)
        graph.sql("CREATE TEMP TABLE moments(owner INTEGER, stamp BIGINT)")
        # Force partial groups across row blocks, with nonintegral ages.
        graph.sql("""INSERT INTO moments SELECT 1, epoch_ns(TIMESTAMP '2020-01-01 01:01:01')
                     FROM range(260000)""")
        graph.sql("""INSERT INTO moments VALUES (2,epoch_ns(TIMESTAMP '2020-01-01')),
                      (2,epoch_ns(TIMESTAMP '2020-01-02'))""")
        rel = graph.db["orders"]
        graph.build(rel)
        graph.sql("""CREATE TEMP VIEW test_orders AS
                       SELECT owner,make_timestamp_ns(stamp) AS placed, stamp AS __kr_ready,
                       row_number() over () AS number FROM moments""")
        rel.node = "test_orders"
        values = graph.reduce(rel, "owner", None)
        assert values.age_sd.iloc[0] == 0
        assert values.age_sd.iloc[1] == pytest.approx(0.5)
        assert pd.isna(values.age_sd.iloc[2])
    finally:
        graph.con.close()
        graph.backing.cleanup()
