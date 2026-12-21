"""Time and identity invariants on a multi-hop store with changing stock."""

from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd
import pytest
from test_fast_propagation import fixture, table

from graphreduce import (
    request_propagation as fast_propagation,
    request_payloads as payloads,
)
from kurversc.fast_graph import SharedGraph


@contextmanager
def context(path, phase="inner", *, future=1.0, own=1.0, reverse=False, static=False):
    src = fixture(path, phase=phase, own=own, future=future, reverse=reverse)
    stock = pd.DataFrame(
        dict(
            code=[100, 200, 300, 400],
            units=[5.0, 2.0, 999.0, 2000.0],
            y=[own, future, 100.0, 1.0],
            listed=pd.to_datetime(
                ["2020-01-01", "2020-01-01", "2020-01-05", "2020-01-07"]
            ),
        )
    )
    if static:
        stock = stock.drop(columns="listed")
    table(
        path / phase / "db/table3.parquet",
        stock,
        "code",
        {},
        None if static else "listed",
    )
    g = SharedGraph(src, phase, path / "spill", threads=1, memory="512MiB")
    try:
        g.requests()
        routes, _ = fast_propagation.routes(g, fast_propagation.Budget())
        route = next(p for p in routes if p["terminal"] == "stock")
        yield g, route
    finally:
        g.con.close()
        g.backing.cleanup()


def fit(sample):
    assert list(sample) == ["units"]
    assert sorted(sample.units) == [2.0, 5.0]
    return SimpleNamespace(
        plan={"numeric": ["units"]},
        transform=lambda f: f.rename(columns={"units": "metric"}),
    )


def test_strict_clock_and_repeating_entities(tmp_path):
    if not hasattr(
        pytest.importorskip("graphreduce.learned_messages"), "pool_indexed_messages"
    ):
        pytest.skip("Requires indexed pooling in GraphReduce")
    with context(tmp_path) as (g, route):
        links, values, encoder = payloads.prepare(g, route, fit_encoder=fit)
        pooled = payloads.pool(links, values, g.n)
        assert set(values).isdisjoint(
            {"account", "code", "listed", "y", "rid", "obj", "cut"}
        )
        assert not links.duplicated(["rid", "obj"]).any()
        assert not (links.obj == 999).any()
        assert pooled.iloc[0].neighbor_count == 2
        assert pooled.iloc[0].metric__mean == 3.5
        # The record released on the 5th is invisible on the 5th.
        assert pooled.iloc[-3].metric__max == 5.0
        assert pooled.iloc[-1].metric__max == 999.0
        assert pooled.iloc[2].available == 0
        assert pd.isna(pooled.iloc[2].metric__mean)
        again = payloads.prepare(g, route, encoder)
        pd.testing.assert_frame_equal(again[0], links)
        pd.testing.assert_frame_equal(again[1], values)
        bounded, _, _ = payloads.prepare(g, route, encoder, max_neighbors=1)
        assert bounded.rid.is_unique
    with context(tmp_path / "changed", own=500.0, future=100.0, reverse=True) as (
        g,
        route,
    ):
        other, info, _ = payloads.prepare(g, route, fit_encoder=fit)
        pd.testing.assert_frame_equal(links, other)
        alt = payloads.pool(other, info, g.n)
        pd.testing.assert_frame_equal(pooled.iloc[:-1], alt.iloc[:-1])
        assert not pooled.iloc[-1].equals(alt.iloc[-1])
    with context(tmp_path, "outer") as (g, route):
        with pytest.raises(ValueError, match="training|inner"):
            payloads.prepare(g, route, fit_encoder=fit)
        with pytest.raises(ValueError, match="fitted"):
            payloads.prepare(g, route)
        links, values, _ = payloads.prepare(g, route, encoder)
        assert payloads.pool(links, values, g.n).iloc[-1].metric__max == 999.0


def test_undeclared_structural_features_and_alignment_rejected(tmp_path):
    with context(tmp_path) as (g, route):
        with pytest.raises(ValueError, match="structural"):
            payloads.prepare(g, route, SimpleNamespace(plan={"key": ["code"]}))
        with pytest.raises(ValueError, match="Invalid source annotation"):
            payloads.prepare(
                g,
                route,
                SimpleNamespace(
                    plan={"numeric": ["units"]}, transform=lambda f: f.iloc[::-1]
                ),
            )
        with pytest.raises(ValueError, match="supported"):
            payloads.prepare(g, route, fit_encoder=fit, max_links=2)
        with pytest.raises(ValueError, match="Positive"):
            payloads.prepare(g, route, fit_encoder=fit, max_neighbors=0)
        assert payloads.prepare(g, route, fit_encoder=fit)[1].index.is_unique


def test_timeless_fit_excludes_unreferenced_objects(tmp_path):
    def seen(sample):
        assert sorted(sample.units) == [2.0, 5.0, 999.0]
        return SimpleNamespace(plan={})

    with context(tmp_path, static=True) as (g, route):
        payloads.prepare(g, route, fit_encoder=seen)
