"""Check bounded context sampling and holdout isolation without model downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from kurversc import fast_search as search
from kurversc.fast_learners import CatBoost


def task(kind="classification"):
    return SimpleNamespace(
        definition=SimpleNamespace(kind=kind),
        time_col="date",
        target_col="y",
        entity_col="id",
    )


def test_recent_extends_to_first_usable_class_and_preserves_row_cap():
    tr = pd.DataFrame(
        {"y": [0] * 50 + [1] + [0] * 10, "date": [1] * 50 + [2] + [3] * 10},
        index=np.arange(61) + 5,
    )
    budget = search.Budget(6, 2)
    rows = search.contexts(task(), tr, budget)
    assert min(rows["recent"]) == 50
    for k, v in rows.items():
        assert len(v) == len(set(v)) == 6
        assert set(tr.iloc[v].y) == {0, 1}
        np.testing.assert_array_equal(v, search.contexts(task(), tr, budget)[k])
    with pytest.raises(ValueError, match="binary"):
        search.contexts(task(), tr.assign(y=1), budget)
    with pytest.raises(ValueError):
        search.Budget(1, 3)


def test_regression_samples_only_latest_period():
    tr = pd.DataFrame({"y": [1.0, 3.0, -2.0, 0.0, 5.0], "date": [2, 1, 1, 2, 1]})
    ids = search.contexts(task("regression"), tr, search.Budget(history="recent"))
    assert set(ids) == {"recent"}
    np.testing.assert_array_equal(ids["recent"], [0, 3])


class Recording:
    name = "recording"

    def __init__(self):
        self.calls = []
        self.batches = []

    def fit(self, x, y, *, kind, categorical, seed):
        assert list(x.index) == list(y.index) == list(range(len(x)))
        assert "y" not in x and "id" not in x and "future_only" not in x
        assert categorical == [list(x).index("group")]
        assert seed == 7
        self.calls.append((list(x), len(y)))

        def predict(batch):
            assert list(batch) == list(x)
            self.batches.append(len(batch))
            return (
                batch.signal.to_numpy()
                if "signal" in batch
                else 1 - batch.weak.to_numpy()
            )

        return predict


@pytest.mark.parametrize("benefit", [False, True])
def test_custom_learner_and_selected_refit(tmp_path, monkeypatch, benefit):
    src = SimpleNamespace(task=task(), identity_digest="dummy", metric=roc_auc_score)
    monkeypatch.setattr(search, "ContextTaskSource", lambda _: src)
    cleanup = []

    class Graph:
        edges = ["edge"]
        categorical = ["group"]

        def __init__(self, source, phase, *args, **kwargs):
            self.phase = phase
            self.con = SimpleNamespace(close=lambda: None)
            self.backing = SimpleNamespace(cleanup=lambda: cleanup.append(phase))

        def materialize(self, plan):
            inner = self.phase == "inner"
            n = 120 if inner else 9
            y = np.arange(n) % 2
            ev = pd.DataFrame(dict(id=np.arange(n)[::-1], date=3))
            if inner:
                ev["y"] = y
            tr = pd.DataFrame(dict(y=np.arange(60) % 2, date=np.arange(60) // 30))
            x = pd.DataFrame(
                dict(
                    weak=np.arange(n + 60) % 2,
                    labels_avg=np.arange(n + 60),
                    group=np.resize(["a", "b"], n + 60),
                    future_only=[0] * 60 + [1] * n,
                )
            )
            if plan:
                x["signal"] = x.weak if benefit else 1 - x.weak
            elif not inner:
                assert not benefit
            return x, tr, ev

    monkeypatch.setattr(search.fast_graph, "SharedGraph", Graph)
    learner = Recording()
    p = tmp_path / "run"
    plan = SimpleNamespace(describe=lambda: {"columns": {"signal": {}}})
    result = search.run(
        tmp_path / "c",
        p,
        learner=learner,
        budget=search.Budget(10, 4, seed=7),
        propagation=plan,
        auto=True,
    )
    assert result["stages"]["chosen"] == ("propagation" if benefit else "baseline")
    assert result["heldout_targets_used"] is False
    assert cleanup == ["inner", "outer"]
    assert len(learner.calls) == 6
    for i, (columns, n) in enumerate(learner.calls):
        assert n == 10 and ("labels_avg" in columns) == (i % 2 == 0)
        if i >= 4:
            assert ("signal" in columns) == benefit
    assert learner.batches == [4] * 120 + [4, 4, 1] * 2
    rows = result["timings"]["inner_learners"]
    assert (
        rows["baseline"]["recent"]["positions_sha256"]
        == rows["propagation"]["recent"]["positions_sha256"]
    )
    assert json.loads((p / "selection.json").read_text()) == result["stages"]
    out = pd.read_parquet(p / "predictions.parquet")
    assert list(out) == ["id", "date", "prediction"]
    assert list(out.id) == list(range(8, -1, -1))
    assert result["predictions_sha256"] == search.fast.digest(p / "predictions.parquet")
    with pytest.raises(FileExistsError):
        search.run(tmp_path / "c", p, learner=learner)


@pytest.mark.parametrize("bad", [[1.0], [np.nan, 0.5], [1.1, 0.5], [[1.0], [0.0]]])
def test_invalid_outputs_rejected(bad):
    x = pd.DataFrame(dict(v=range(4)))
    learner = SimpleNamespace(name="bad", fit=lambda *a, **kw: lambda batch: bad)
    with pytest.raises(ValueError):
        search.predict(
            learner,
            task(),
            x,
            pd.DataFrame(dict(y=[0, 1])),
            ["v"],
            [],
            np.arange(2),
            search.Budget(),
        )


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_real_catboost_batches(kind):
    x = pd.DataFrame(dict(val=np.arange(22), group=list("ab") * 11))
    tr = pd.DataFrame(dict(y=np.arange(15) % 2))
    pred, audit = search.predict(
        CatBoost(1),
        task(kind),
        x,
        tr,
        list(x),
        ["group"],
        np.arange(15),
        search.Budget(query_batch=3),
    )
    assert len(pred) == 7 and np.isfinite(pred).all() and audit["rows"] == 15
    if kind == "classification":
        assert ((pred >= 0) & (pred <= 1)).all()


def test_tabpfn_freezes_codes_and_batches_without_refitting(monkeypatch):
    from kurversc.fast_learners import TabPFN35

    calls = []

    def fit(x, y, *, task, categorical, random_state, model_params):
        assert task == "regression" and categorical == [1] and random_state == 7
        assert model_params["fit_mode"] == "fit_with_cache"
        assert model_params["n_estimators"] == 3
        assert x.dtype.kind == "f"
        np.testing.assert_array_equal(x[:, 1], [0, 1, 0])
        calls.append("fit")

        def predict(batch, *, output_type):
            assert output_type == "median"
            calls.append(batch[:, 1].tolist())
            return batch[:, 0]

        return SimpleNamespace(predict=predict), 0.0, ()

    monkeypatch.setattr(search.modeling, "fit_final_tabpfn_v3_5", fit)
    x = pd.DataFrame(dict(v=range(6), group=["b", "a", "b", "a", "unknown", "b"]))
    pred, _ = search.predict(
        TabPFN35(estimators=3),
        task("regression"),
        x,
        pd.DataFrame(dict(y=[2, 1, 4])),
        list(x),
        ["group"],
        np.arange(3),
        search.Budget(query_batch=2, seed=7),
    )
    np.testing.assert_array_equal(pred, [3, 4, 5])
    assert len(calls) == 3 and calls[0] == "fit"
    np.testing.assert_array_equal(calls[1], [1.0, np.nan])
    assert calls[2] == [0.0]


def test_deduplicates_views_if_only_peer_labels_are_added():
    tr = pd.DataFrame(dict(y=[0, 1]))
    src = SimpleNamespace(task=task())
    g = SimpleNamespace(categorical=["group"], phase="inner")
    learner = Recording()
    x = pd.DataFrame(
        dict(weak=[0, 1, 0, 1], group=["a", "b"] * 2, labels_peer=[0, 1, 2, 3])
    )
    cols = {"baseline": ["weak", "group"], "propagation": list(x)}
    preds, stats = search._phase(
        learner,
        src,
        g,
        x,
        tr,
        cols,
        list(cols),
        {"recent": np.arange(2)},
        search.Budget(seed=7),
    )
    assert len(learner.calls) == 1
    assert preds["baseline"]["recent"] is preds["propagation"]["recent"]
    assert stats["propagation"]["recent"] == {"reused": "baseline"}
