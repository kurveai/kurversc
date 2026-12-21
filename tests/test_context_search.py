"""Portable calibration and refit boundaries for the context search."""

from types import SimpleNamespace as NS
import sys
import numpy as np
import pandas as pd
import pytest
from kurversc import adaptive_search, context_search, submission
from test_portable_policy import BinaryAdapter, regression_bundle


@pytest.mark.parametrize("mode", [None, "change"])
def test_masked_run_on_bounded_adapter(tmp_path, monkeypatch, mode):
    monkeypatch.setitem(sys.modules, "catboost", None)
    backend = BinaryAdapter()
    result = submission.run_bundle(
        regression_bundle(tmp_path),
        tmp_path / "out",
        model_backend=backend,
        portable=True,
        text_ensemble=True,
        context_search=True,
        relational_search=mode,
        threads=1,
        memory="1GiB",
    )
    assert result["profile"] == context_search.Policy.PROFILE
    assert result["heldout_targets_used"] is False
    assert result["stages"]["learner"] == "plain" and backend.calls
    assert result["stages"].get("relational_search") == mode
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


def test_mixed_ranking_uses_one_screen_and_adapter_cap():
    class Ranker:
        name = "local"
        adaptive_feature_budget = 3

        def fit(self, *args, **kwargs):
            raise AssertionError("No model fits during ranking")

        def rank_features(self, x, y, *, kind, seed):
            assert len(x) == 4 and sorted(y.tolist()) == [0, 0, 1, 1]
            assert list(x) == [
                "direct",
                "prop0_v1",
                "event0_a",
                "extra",
                "prop0_change_mean",
            ]
            assert x.max().max() < 10
            return [0.1, 0.4, 0.2, 0.3, 0.5]

    g = NS(
        relational_search="change",
        positions={"pool": np.arange(6), "screen_pool": np.arange(4)},
        categorical=["code"],
        varying_extras=["extra"],
        change_columns=["prop0_change_mean"],
        budget=NS(seed=11),
    )
    t = NS(
        target_col="y",
        time_col="when",
        entity_col="entity",
        definition=NS(kind="classification"),
    )
    cols = [
        "direct",
        "prop0_v1",
        "event0_a",
        "extra",
        "prop0_change_mean",
        "code",
        "unused",
    ]
    x = pd.DataFrame({c: [0, 1, 2, 3, 100, 200, 300] for c in cols})
    phase = NS(
        source=NS(task=t),
        graph=g,
        learner=Ranker(),
        x=x,
        threads=1,
        groups={"base": ["direct"], "joint": cols[:3] + ["code"]},
        train=pd.DataFrame({"y": [0, 1, 0, 1, 1, 0]}),
    )
    assert context_search._ranked(phase) == ["prop0_change_mean", "prop0_v1", "extra"]


def test_relational_search_requires_a_fresh_context(tmp_path):
    with pytest.raises(ValueError, match="Relational search"):
        submission.run_bundle(None, tmp_path, relational_search="joint")
    with pytest.raises(ValueError, match="Unknown relational"):
        context_search.Policy(relational_search="unknown")
