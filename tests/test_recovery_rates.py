"""Optional GraphReduce base rates on an unrelated purchase/stock schema."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from graphreduce import request_propagation as fast_propagation
from graphreduce import request_rates as recovery_rates
from kurversc import recovery_context, recovery_search
from kurversc.recovery_graph import RecoveryGraph
from test_fast_propagation import fixture, table


def test_rate_view_does_not_change_existing_candidates():
    cols = ["root_1", "labels_peer0_value", "event0_x"]
    original = recovery_search.views(cols, {"labels_peer0_value"})
    rates = recovery_search.views(
        [*cols, "labels_rate0_avg_rate"], {"labels_peer0_value"}
    )
    assert rates.pop("rates") == [*cols, "labels_rate0_avg_rate"]
    assert rates == original
    for foundation in (True, False):
        assert recovery_search.menu(
            "classification", foundation, rates=True
        ) == recovery_search.menu("classification", foundation)
        assert all(
            c.view != "rates" for c in recovery_search.menu("regression", foundation)
        )
        assert any(
            c.estimator == "relative"
            for c in recovery_search.menu("regression", foundation, rates=True)
        )


def run_frame(
    folder,
    plan,
    *,
    needed=None,
    phase="inner",
    future=1,
    scale=None,
    signal="units",
    negative=False,
    reverse=False,
):
    pytest.importorskip("graphreduce.base_rates")
    src = fixture(
        folder, phase=phase, future=future, reverse=reverse, own=-1 if negative else 1
    )
    src.task.definition = SimpleNamespace(kind="regression")
    frame = pd.DataFrame(
        {
            "account": [1, 2, 3, 4],
            signal: [10.0, 20.0, 100.0, 200.0],
            "active": [True] * 4,
        }
    )
    table(folder / phase / "db/table0.parquet", frame, "account", {}, None)
    graph = RecoveryGraph(
        src,
        phase,
        folder / "spill",
        threads=1,
        memory="512MiB",
        budget=recovery_context.Budget(),
        needed=needed,
    )
    try:
        x, train, ev, _ = graph.features(plan, None, False)
        if phase == "inner":
            scale = recovery_rates.discover(graph)
        else:
            with pytest.raises(ValueError, match="training-only"):
                recovery_rates.discover(graph)
        if scale is None:
            return None, None, None
        result = recovery_rates.augment(graph, x, plan, scale)
        prefix = next(
            f"labels_rate{p['id']}_"
            for p in plan.describe()["routes"]
            if p["terminal"] == "stock"
        )
        rates = result.filter(regex="^" + prefix).rename(
            columns=lambda k: k[len(prefix) :]
        )
        return (
            rates.iloc[-len(ev) :].reset_index(drop=True),
            scale,
            graph.exposure[-len(ev) :],
        )
    finally:
        graph.con.close()
        graph.backing.cleanup()


def test_generic_scale_and_projection_keep_asof_history(tmp_path):
    data, scale, exposure = run_frame(tmp_path, fast_propagation.Propagation())
    assert scale == dict(column="units", fallback=60.0)
    np.testing.assert_array_equal(exposure, [10, 200, 10])
    # One shared item, with the two duplicate links of the first peer counted once.
    assert data.loc[1, "pooled"] == pytest.approx((1 + 2) / (10 + 20))
    assert data.loc[1, "expected"] == pytest.approx(20.0)
    assert data.loc[0, "typical"] == pytest.approx(0.1)
    # Future validation outcomes, input order and projection cannot change the rates.
    other, scale2, _ = run_frame(
        tmp_path,
        fast_propagation.Propagation(),
        needed={"recent"},
        future=999999,
        reverse=True,
        signal="capacity",
    )
    assert scale2["column"] == "capacity"
    pd.testing.assert_frame_equal(other, data)


def test_decline_signed_outcomes_and_replay_frozen_scale(tmp_path):
    negative = run_frame(tmp_path, fast_propagation.Propagation(), negative=True)
    assert negative == (None, None, None)
    plan = fast_propagation.Propagation()
    _, scale, _ = run_frame(tmp_path, plan)
    outer, _, _ = run_frame(
        tmp_path, plan, phase="outer", scale=scale, needed={"recent"}
    )
    # The previously unavailable later label matures at this request cutoff.
    assert outer.loc[0, "pooled"] == pytest.approx(8 / 20)


@pytest.mark.parametrize("needed", [None, {"recent"}])
def test_dated_rates_preserve_complete_and_projected_history(
    tmp_path, monkeypatch, needed
):
    full, scale, exposure = run_frame(
        tmp_path, fast_propagation.Propagation(), needed=needed
    )
    monkeypatch.setattr(recovery_rates, "MAX_UNPARTITIONED_ROWS", 0)
    sliced, fitted, units = run_frame(
        tmp_path, fast_propagation.Propagation(), needed=needed
    )
    assert fitted == scale
    pd.testing.assert_frame_equal(sliced, full, check_exact=True)
    np.testing.assert_equal(units, exposure)
