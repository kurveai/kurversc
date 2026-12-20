"""Check the optional inner adapter on non-trial data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_fast_propagation import fixture, table

from kurversc import fast_propagation, recovery_context
from kurversc import recovery_conditionals as c
from kurversc.recovery_graph import RecoveryGraph


def graph_at(
    path,
    *,
    future=1.0,
    reverse=False,
    segment="segment",
    own=1.0,
    last=200.0,
    phase="inner",
):
    src = fixture(path, future=future, reverse=reverse, own=own, phase=phase)
    src.task.definition = SimpleNamespace(kind="regression")
    root = pd.DataFrame(
        {
            "account": [1, 2, 3, 4],
            segment: ["a", "b", "a", "a"],
            "units": [10.0, 20.0, 100.0, last],
        }
    )
    table(path / phase / "db/table0.parquet", root, "account", {}, None)
    orders = pd.read_parquet(path / phase / "db/table1.parquet")
    orders["kind"] = orders.number.map(
        {10: "A", 11: "B", 20: "A", 30: "B", 40: "A", 50: "A"}
    )
    orders["amount"] = orders.number.map(
        {10: 10.0, 11: 5.0, 20: 3.0, 30: 8.0, 40: 1.0, 50: future}
    )
    table(
        path / phase / "db/table1.parquet",
        orders,
        "number",
        {"owner": "accounts"},
        "placed",
    )
    g = RecoveryGraph(
        src,
        phase,
        path / "spill",
        threads=1,
        memory="512MiB",
        budget=recovery_context.Budget(),
    )
    g.requests()
    return g


def test_gating_precedes_numeric_reduction_and_uses_strict_clock(tmp_path):
    g = graph_at(tmp_path, future=777.0)
    try:
        profile = {
            "tables": {
                "orders": {
                    "categories": [("kind", ["A", "B"], False)],
                    "numeric": [("amount", [])],
                }
            }
        }
        x, _ = c.gated_events(g, profile)
        # Account 1 has two earlier orders, but a third only appears after day 5.
        assert x.iloc[-3].tolist() == [10.0, 10.0, 5.0, 5.0]
        assert x.iloc[-1].tolist() == [393.5, 787.0, 5.0, 5.0]
    finally:
        g.con.close()
        g.backing.cleanup()


def test_matching_respects_historical_links_and_query_categories(tmp_path):
    pytest.importorskip("graphreduce.base_rates")

    def compute(directory, **kwargs):
        g = graph_at(directory, **kwargs)
        try:
            routes, _ = fast_propagation.routes(g, fast_propagation.Budget())
            route = next(d for d in routes if d["terminal"] == "stock")
            x, profile = c.matched_rates(
                g, [route], dict(column="units", fallback=60.0)
            )
            category = next(
                i
                for i, k in enumerate(profile["categories"])
                if k[0] == kwargs.get("segment", "segment")
            )
            return x[f"matched{route['id']}_c{category}_pooled"].to_numpy()
        finally:
            g.con.close()
            g.backing.cleanup()

    first = compute(tmp_path / "first")
    # Account 4 matches account 1, while account 2 has a different category.
    # Account 3's stock link postdates the original historical request.
    assert first[-2] == pytest.approx(0.1)
    assert np.isnan(first[-3]) and np.isnan(first[-1])
    second = compute(tmp_path / "second", reverse=True, future=9876.0, segment="cohort")
    np.testing.assert_allclose(first, second, equal_nan=True)


def test_scale_matching_uses_only_comparable_mature_peers(tmp_path):
    pytest.importorskip("graphreduce.base_rates")
    pytest.importorskip("graphreduce.distribution_sketch")
    for last, expected in [(10.0, 0.1), (200.0, None)]:
        g = graph_at(tmp_path / str(last), last=last, future=1e6)
        try:
            routes, _ = fast_propagation.routes(g, fast_propagation.Budget())
            route = next(d for d in routes if d["terminal"] == "stock")
            x, audit = c.matched_rates(
                g, [route], dict(column="units", fallback=60.0), by_scale=True
            )
            assert 0 < len(audit["cutpoints"]) <= 7
            result = x[f"scale{route['id']}_pooled"]
            # The second peer has a different size. The third link was
            # invisible at the time its historical forecast was issued.
            assert np.isnan(result.iloc[-3])
            if expected is None:
                assert np.isnan(result.iloc[-2])
            else:
                assert result.iloc[-2] == pytest.approx(expected)
        finally:
            g.con.close()
            g.backing.cleanup()


def test_frozen_cohort_boundaries_are_training_only(tmp_path):
    pytest.importorskip("graphreduce.base_rates")
    pytest.importorskip("graphreduce.distribution_sketch")
    scale = dict(column="units", fallback=60.0)
    inner = graph_at(tmp_path)
    try:
        routes, _ = fast_propagation.routes(inner, fast_propagation.Budget())
        route = next(d for d in routes if d["terminal"] == "stock")
        fitted = c.fit_scale_cohorts(inner, scale)
        with pytest.raises(ValueError, match="inner"):
            c.matched_rates(inner, [route], scale, by_scale=True, frozen=fitted)
        _, plan = c.matched_rates(inner, [route], scale, by_scale=True)
    finally:
        inner.con.close()
        inner.backing.cleanup()
    outer = graph_at(tmp_path, phase="outer", last=1e10)
    try:
        with pytest.raises(ValueError, match="inner"):
            c.fit_scale_cohorts(outer, scale)
        with pytest.raises(ValueError, match="frozen"):
            c.matched_rates(outer, [route], scale, by_scale=True)
        x, audit = c.matched_rates(outer, [route], scale, by_scale=True, frozen=fitted)
        assert plan == audit and len(x) == outer.n
    finally:
        outer.con.close()
        outer.backing.cleanup()


def test_paired_leave_self_out_and_maturity(tmp_path):
    g = graph_at(tmp_path)
    try:
        routes, _ = fast_propagation.routes(g, fast_propagation.Budget())
        route = next(d for d in routes if d["terminal"] == "stock")
        link = c.peer_links(g, [route])[route["id"]]
        # Construct a second shared dimension. The first two accounts are the
        # only mature peers of the fourth; the first account has duplicate lines.
        second = pd.DataFrame(
            {"__example_id": range(g.n), "__neighbor_key_0": ["a"] * g.n}
        )
        single, pair = c.paired_blocks(g, {0: link, 1: second})
        assert pair.loc[4, "pair0_1_mean"] == pytest.approx(1.5)
        assert pair.loc[4, "pair0_1_support_max"] == 2
        assert pair.loc[5, "pair0_1_support_max"] == 1
        assert np.isnan(pair.loc[5, "pair0_1_mean"])
        assert single.loc[4, "single0_mean"] == pytest.approx(1.5)
        assert pair.loc[0, "pair0_1_supported_groups"] == 0
        assert pair.loc[3, "pair0_1_support_max"] == 1
        assert g.sql("select count(*) from historical_labels").fetchone()[0] == 3
    finally:
        g.con.close()
        g.backing.cleanup()
