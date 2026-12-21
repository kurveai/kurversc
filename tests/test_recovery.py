"""Opt-in recovery search safety checks. Synthetic schema, no external labels."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_fast_propagation import fixture
from kurversc.fast_graph import SharedGraph
from graphreduce.request_propagation import Propagation
from kurversc import fast_selection, recovery_context as rc, recovery_search as rs
from kurversc.recovery_graph import RecoveryGraph


def make_task(kind):
    return SimpleNamespace(
        definition=SimpleNamespace(kind=kind),
        target_col="y",
        time_col="t",
        entity_col="i",
    )


def test_support_and_dense_mapping():
    n = 13001
    train = pd.DataFrame(
        dict(t=np.arange(n) // 2000, y=(np.arange(n) % 2000 == 1).astype(int))
    )
    train.loc[train.t >= 5, "y"] = 0
    task = make_task("classification")
    small = rc.supports(task, train, rc.Budget(), foundation=True, inner=True)
    assert all(
        len(ids) <= 4000 and set(train.y.iloc[ids]) == {0, 1} for ids in small.values()
    )
    assert not np.array_equal(small["alternate"], small["pool"])
    assert train.t.iloc[small["recent"]].min() == 4
    full = rc.supports(task, train, rc.Budget(), foundation=False, inner=True)
    assert len(full["pool"]) == n and len(full["screen_pool"]) == 10000
    keep, mapping = rc.project(small, len(train))
    for k, ids in mapping.items():
        np.testing.assert_array_equal(keep[ids], small[k])
    for bad in [[-1], [1, 1], [3, 1], [n]]:
        with pytest.raises(ValueError):
            rc.project({"pool": np.array(bad)}, n)


def test_heldout_confirmation_decides():
    task = make_task("classification")
    src = SimpleNamespace(task=task, metric=roc_auc_score)
    y = np.arange(600) % 2
    table = pd.DataFrame(dict(i=np.repeat(np.arange(300), 2), y=y))
    m = fast_selection.calibration_mask(table.i)
    base = {"a": np.full(len(y), 0.5)}
    assert rc.admit(src, table, base, {"b": y}, m)["accepted"]
    cheating = np.where(m, y, 1 - y)
    decision = rc.admit(src, table, base, {"b": cheating}, m)
    assert not decision["accepted"] and decision["reason"] == "confirmation_no_gain"
    with pytest.raises(ValueError, match="overlap"):
        rc.admit(src, table, base, {"b": y}, y.astype(bool))


def test_small_or_degenerate_calibration_declines():
    src = SimpleNamespace(task=make_task("classification"), metric=roc_auc_score)
    ev = pd.DataFrame(dict(i=range(12), y=np.arange(12) % 2))
    assert not rc.admit(
        src,
        ev,
        {"a": ev.y.to_numpy()},
        {"a": np.zeros(12)},
        ev.y.to_numpy().astype(bool),
    )["accepted"]


def test_view_semantics():
    cols = ["labels_n", "direct", "event0_x", "prop0_v0", "labels_peer0_n"]
    g = rs.views(cols, {"prop0_v0", "labels_peer0_n"})
    assert g["base"] == cols[:2]
    assert g["shared"] == ["labels_n", "direct", "prop0_v0"]
    assert g["events"] == cols[:3]
    assert rs.fields(rs.Candidate("joint", "recent", False), g) == (
        "direct",
        "event0_x",
        "prop0_v0",
    )
    assert all(s.estimator == "native" for s in rs.menu("regression", True))


def test_confirmation_cannot_change_the_shortlist():
    task = make_task("classification")
    src = SimpleNamespace(task=task, metric=roc_auc_score)
    ev = pd.DataFrame(dict(i=np.arange(600), y=np.arange(600) % 2))
    cal = fast_selection.calibration_mask(ev.i)
    alternate = ev.copy()
    alternate.loc[~cal, "y"] = 1 - alternate.loc[~cal, "y"]
    candidate_ids = {c.support for c in rs.menu("classification", False)}
    support = {k: np.array([i]) for i, k in enumerate(sorted(candidate_ids))}
    support.update(control_pool=np.array([30]), control_recent=np.array([31]))
    groups = rs.views(
        ["a", "labels_b", "event0_d", "prop0_e", "labels_peer0_n"],
        ["prop0_e", "labels_peer0_n"],
    )
    graph = SimpleNamespace(budget=rc.Budget(), support=support, foundation=False)

    def predict(spec, *, screen=None):
        values = (
            np.full(len(ev), 0.5)
            if spec.support.startswith("control")
            else ev.y.to_numpy(float)
        )
        if screen is not None:
            assert cal[screen].all()
            return values[screen]
        return values

    def decide(query):
        return rs.choose(
            SimpleNamespace(
                source=src,
                graph=graph,
                evaluation=query,
                groups=groups,
                predict=predict,
            )
        )

    good, bad = decide(ev), decide(alternate)
    for key in ["screen", "finalists", "proposal", "calibration_control"]:
        assert good[key] == bad[key]
    assert good["chosen"] == "proposal"
    assert bad["chosen"] == "control"
    assert bad["gate"]["reason"] == "confirmation_no_gain"
    assert set(bad["specs"]) == {"pool", "recent"}
    assert all(c["support"].startswith("control") for c in bad["specs"].values())


@pytest.mark.parametrize("reverse", [True, False])
def test_projected_requests_preserve_peer_and_own_history(tmp_path, reverse):
    src = fixture(tmp_path, reverse=reverse)
    path = tmp_path / "inner/train_table.parquet"
    past = pd.read_parquet(path)
    past.loc[3, "released"] = pd.Timestamp("2020-01-05")
    past.to_parquet(path, index=False)
    src.task.definition = SimpleNamespace(kind="regression")
    baseline = SharedGraph(src, "inner", tmp_path / "spill", threads=1, memory="512MiB")
    projected = RecoveryGraph(
        src,
        "inner",
        tmp_path / "reduced",
        threads=1,
        memory="512MiB",
        budget=rc.Budget(),
        needed={"recent"},
    )
    try:
        x, tr, ev = baseline.materialize(Propagation())
        z, short, test, profile = projected.features(Propagation(), None, True)
        assert projected.projected and len(short) == 1
        expected = x.iloc[[3, 4, 5, 6]].reset_index(drop=True)
        assert any(k.startswith("labels_peer") for k in x)
        assert any(k.startswith("event") for k in z)
        pd.testing.assert_frame_equal(z[list(x)], expected, check_dtype=False)
        pd.testing.assert_frame_equal(test, ev)
        pd.testing.assert_frame_equal(short, tr.iloc[[3]].reset_index(drop=True))
        assert profile["tables"]
    finally:
        for g in (projected, baseline):
            g.con.close()
            g.backing.cleanup()


def test_mixed_ranked_refit_preserves_selected_origins(tmp_path):
    from kurversc.frozen_base import FrozenBaseGraph
    from kurversc.portable_candidate import Trial
    import json

    src = fixture(tmp_path)
    fixture(tmp_path, phase="outer")
    src.manifest["outer_cutoff"] = "2020-01-06"
    src.task.definition = SimpleNamespace(kind="regression")
    trial = Trial.__new__(Trial)
    trial.prop = Propagation(profile_routes=True, neighbor_change=True)
    full = Propagation(profile_routes=True, neighbor_change=True)
    profile = plan = None
    opts = dict(budget=rc.Budget(), threads=1, memory="512MiB")
    for stage in ("inner", "outer"):
        graph = RecoveryGraph(src, stage, tmp_path / "spill", **opts)
        try:
            x, train, query, profile = graph.features(
                full, profile, True, adaptive=stage == "inner", feature_plan=plan
            )
            if stage == "inner":
                plan = graph.feature_plan
                picked = [
                    next(c for c in x if c.startswith(prefix))
                    for prefix in (
                        "p0_",
                        "event0_",
                        "labels_peer",
                        "prop",
                        "labels_clock_",
                    )
                ]
                picked.append(
                    next(c for c, spec in plan.specs.items() if spec.route is not None)
                )
                trial.s = json.loads(
                    json.dumps(
                        dict(
                            relational_search="change",
                            profile=profile,
                            columns={"ranked": picked},
                            propagation=full.describe(),
                            feature_plan=plan.describe(),
                        )
                    )
                )
                edges = graph.edges
        finally:
            graph.con.close()
            graph.backing.cleanup()
        reduced = FrozenBaseGraph(
            src,
            stage,
            tmp_path / "frozen",
            frozen_columns=picked,
            frozen_edges=edges,
            **opts,
        )
        try:
            if stage == "outer":
                reduced.route_sample = None
            matrix, tr, q = trial._ranked_matrix(reduced, picked)
            pd.testing.assert_frame_equal(matrix, x[picked])
            pd.testing.assert_frame_equal(tr, train)
            pd.testing.assert_frame_equal(q, query)
        finally:
            reduced.con.close()
            reduced.backing.cleanup()
