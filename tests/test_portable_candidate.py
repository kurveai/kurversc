"""The configured adapter owns every supervised tabular fit."""

import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kurversc import portable_candidate as candidate, submission, extended_history
from test_portable_policy import BinaryAdapter, regression_bundle


@pytest.fixture(autouse=True)
def no_native_tree_packages(monkeypatch):
    for name in ("catboost", "lightgbm"):
        monkeypatch.setitem(sys.modules, name, None)


def test_bounded_primary_preserves_identity(tmp_path):
    model = BinaryAdapter()
    out = tmp_path / "output"
    receipt = submission.run_bundle(
        regression_bundle(tmp_path),
        out,
        model_backend=model,
        portable=True,
        portable_challengers=True,
    )
    d = json.loads((out / "decision.json").read_text())
    assert (
        d["method"] == "incumbent" and d["learner"] == receipt["learner"] == model.name
    )
    assert model.calls and receipt["heldout_targets_used"] is False
    assert (out / "predictions.parquet").read_bytes() == (
        out / "primary/predictions.parquet"
    ).read_bytes()


class Recording(BinaryAdapter):
    bounded_context = False


def test_secondary_uses_only_injected_adapter(tmp_path):
    t = NS(
        entity_col="i",
        target_col="target",
        time_col="date",
        definition=NS(kind="classification"),
    )
    trial = object.__new__(candidate.Trial)
    trial.src = NS(task=t, mature_labels=lambda tr, cut: tr[tr.date < cut])
    trial.t = t
    trial.keys = ["i", "date"]
    trial.model = Recording()
    trial.folder = tmp_path
    trial.s = dict(companion_columns=["f"], categorical=[])
    trial.plan = {}
    trial.v = pd.DataFrame(
        dict(i=np.arange(60), target=np.tile([0, 1], 30), date=3, prediction=0.5)
    )
    tr = pd.DataFrame(dict(i=np.arange(120), target=np.tile([0, 1], 60), date=1))
    tr.to_parquet(tmp_path / "inner-train.parquet")
    pd.DataFrame(dict(f=np.arange(180))).to_parquet(tmp_path / "inner-matrix.parquet")
    p = trial.secondary("inner")
    assert np.allclose(p, 0.5)
    assert [x[2] for x in trial.model.calls] == trial.plan["seeds"] + trial.plan[
        "replication"
    ]
    assert not trial.plan["replication_gate"]["accepted"]


def test_projected_long_history_uses_only_supplied_learner():
    t = NS(
        entity_col="id",
        time_col="date",
        target_col="target",
        definition=NS(kind="classification"),
    )
    train = pd.DataFrame(
        dict(date=np.repeat(np.arange(8), 8), target=np.tile([0, 1], 32))
    )
    model = Recording()
    recipe = extended_history.plan(t, train, ["a"], model, base_rows=13)
    support = extended_history.history_positions(t, train, recipe)
    assert len(support["middle"]) < len(support["pool"])
    p, audit = extended_history.predict(
        t, pd.DataFrame(dict(a=np.arange(68))), train, recipe, model, positions=support
    )
    assert len(model.calls) == 2 and set(audit) == {"primary_middle", "primary_pool"}
    np.testing.assert_allclose(p, 0.5)


def test_challengers_require_portable_policy(tmp_path):
    with pytest.raises(ValueError, match="portable"):
        submission.run_bundle(tmp_path, tmp_path / "out", portable_challengers=True)


def test_sklearn_runs_primary_and_sampled_candidates_without_native_extras(tmp_path):
    from dataclasses import replace
    from kurversc import TaskContext, learners
    from test_protocol_context_20261020 import splits, definition

    inner, outer = splits()
    for key, t in inner.db_state.table_dict.items():
        inner.db_state.table_dict[key] = replace(t, cutoff_boundary="strict")
    ids = np.arange(360)
    rng = np.random.default_rng(52)
    x = rng.normal(size=(len(ids), 6))
    inner.db_state.table_dict["actors"].df = pd.DataFrame(
        x, columns=list("abcdef")
    ).assign(id=ids)
    inner.train_table.df = pd.DataFrame(
        dict(
            actor=ids, when=pd.Timestamp("2020-01-01"), answer=(x[:, 0] > 0).astype(int)
        )
    )
    outer.val_table.df = inner.train_table.df.assign(when=pd.Timestamp("2020-03-01"))
    outer.eval_table.df = outer.val_table.df.drop(columns="answer").assign(
        when=pd.Timestamp("2020-04-01")
    )
    context = TaskContext.from_protocol_splits(
        task=replace(definition(), kind="classification"),
        inner_split=inner,
        outer_split=outer,
        dataset_name="unknown",
    ).export(tmp_path / "source")
    out = tmp_path / "out"
    model = learners.Sklearn(max_iter=4)
    meta = submission.run_bundle(
        context,
        out,
        portable=True,
        portable_challengers=True,
        model_backend=model,
        threads=1,
    )
    decision = json.loads((out / "decision.json").read_text())
    assert decision["method"] == "secondary" and "replication_gate" in decision
    assert meta["learner"] == decision["learner"] == "sklearn"
    assert len(pd.read_parquet(out / "predictions.parquet")) == len(ids)
    with pytest.raises(ValueError, match="match the primary"):
        candidate.Trial(
            context, out / "primary", tmp_path / "mismatch", learner=Recording()
        )
