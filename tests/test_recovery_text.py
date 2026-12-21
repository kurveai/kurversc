"""Check the opt-in text adapter with a renamed account and address schema."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_fast_propagation import fixture, table

from kurversc.recovery_context import Budget
from kurversc.recovery_graph import RecoveryGraph
from kurversc.recovery_text import parent_text, predict_text
from kurversc.signal_challengers import BoundedTextReadout, ChallengerUnavailable


def graph_at(folder, *, description="description", rows=60):
    src = fixture(folder)
    src.task.definition = SimpleNamespace(kind="classification")
    src.manifest["tables"].append("addresses")
    p = folder / "inner" / "db"
    accounts = pd.DataFrame(
        dict(
            account=np.arange(rows),
            address=[1] * (rows - 3) + [2, 1, 100],
            registered=pd.to_datetime(
                ["2020-01-01"] * (rows - 2) + ["2020-01-06", "2020-01-01"]
            ),
            y=["labels must never be visible"] * rows,
        )
    )
    accounts[description] = [
        f"Long text about an {'orange' if i % 2 else 'apple'} shipment with reference {i}"
        for i in range(rows)
    ]
    table(
        p / "table0.parquet",
        accounts,
        "account",
        {"address": "addresses"},
        "registered",
    )
    addresses = pd.DataFrame(
        dict(id=[1, 2], known=pd.to_datetime(["2020-01-01", "2020-01-05"]))
    )
    table(p / "table6.parquet", addresses, "id", {}, "known")
    return RecoveryGraph(
        src, "inner", folder / "spill", threads=1, memory="512MiB", budget=Budget()
    )


def test_payload_requires_ancestor_and_root_strictly_before_each_query(tmp_path):
    graph = graph_at(tmp_path)
    try:
        query = pd.DataFrame(
            {
                "account": [57, 57, 58, 58, 59, 999],
                "when": pd.to_datetime(
                    [
                        "2020-01-05",
                        "2020-01-06",
                        "2020-01-06",
                        "2020-01-07",
                        "2020-01-10",
                        "2020-01-10",
                    ]
                ),
            }
        )
        frame = parent_text(graph, query)
        assert list(frame) == ["description"]
        assert frame.description.notna().tolist() == [
            False,
            True,
            False,
            True,
            False,
            False,
        ]
    finally:
        graph.con.close()
        graph.backing.cleanup()


def test_existing_readout_replays_on_masked_queries(tmp_path):
    graph = graph_at(tmp_path, description="notes")
    try:
        tr = pd.DataFrame(
            dict(
                account=np.arange(50),
                when=pd.Timestamp("2020-01-02"),
                released=pd.Timestamp("2020-01-04"),
                y=np.arange(50) % 2,
            )
        )
        ev = pd.DataFrame(dict(account=[52, 53], when=pd.Timestamp("2020-01-04")))
        pred, audit = predict_text(graph, tr, ev)
        model = BoundedTextReadout(task="classification").fit(
            parent_text(graph, tr), tr.y, categorical=["notes"]
        )
        np.testing.assert_allclose(pred, model.predict_values(parent_text(graph, ev)))
        assert audit["columns"] == ["notes"] and pred[1] > pred[0]
        altered, _ = predict_text(graph, tr, ev.assign(y=[0, 1]))
        np.testing.assert_array_equal(pred, altered)
        with pytest.raises(ValueError, match="mature"):
            predict_text(graph, tr.assign(released=pd.Timestamp("2020-01-05")), ev)
        with pytest.raises(ChallengerUnavailable):
            predict_text(graph, tr.iloc[:10], ev)
        with pytest.raises(ValueError, match="eligible"):
            parent_text(graph, ev, columns=["y"])
        with pytest.raises(ValueError, match="Complete"):
            predict_text(graph, tr.assign(y=np.nan), ev)
        with pytest.raises(ValueError, match="mature"):
            predict_text(graph, tr.assign(when=ev.when.min()), ev)
        with pytest.raises(ValueError, match="two"):
            predict_text(graph, tr, ev, row_limit=0)
    finally:
        graph.con.close()
        graph.backing.cleanup()


def test_sampled_readout_preserves_repeated_queries_across_batches(tmp_path):
    graph = graph_at(tmp_path, description="notes")
    try:
        tr = pd.DataFrame(
            dict(
                account=np.arange(50),
                when=pd.Timestamp("2020-01-02"),
                released=pd.Timestamp("2020-01-04"),
                y=np.arange(50) % 2,
            )
        )
        ev = pd.DataFrame(
            dict(account=[53, 52] * 4097, when=pd.Timestamp("2020-01-04"))
        )
        pred, audit = predict_text(graph, tr, ev, seed=11, row_limit=30)
        assert audit["training_rows"] == 30
        assert pred[0] > pred[1]
        np.testing.assert_allclose(pred, np.tile(pred[:2], 4097))
        again, _ = predict_text(graph, tr, ev.iloc[:2], seed=11, row_limit=30)
        np.testing.assert_allclose(again, pred[:2])
    finally:
        graph.con.close()
        graph.backing.cleanup()
