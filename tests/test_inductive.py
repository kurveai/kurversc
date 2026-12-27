"""Invariants of the inductive search and worker output contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kurversc.task_context import (
    ContextDatabase as Database,
    ContextTable as Table,
    PredictionTask,
)


@pytest.mark.parametrize(
    ("ids", "values", "message"),
    [
        ([2, 2], [0.1, 0.2], "unique request"),
        ([2, 8], [0.1, 0.2], "keys differ"),
        ([2, 9], [0.1, np.nan], "Non-finite"),
        ([2, 9], [0.1, 2.5], "probabilities"),
    ],
)
def test__optimized__rejects_corrupt_predictions(
    tmp_path: Path, ids: list[int], values: list[float], message: str
) -> None:
    from kurversc.forecast import _aligned_predictions

    task = PredictionTask("accounts", "account", "asof", "amount", "1D")
    query = pd.DataFrame({"account": [9, 2], "asof": pd.Timestamp("2020-01-03")})
    query.assign(account=ids, prediction=values).to_parquet(
        tmp_path / "predictions.parquet", index=False
    )
    with pytest.raises(ValueError, match=message):
        _aligned_predictions(task, query, tmp_path)


def test__optimized__traversal_uses_inner_schema_and_keys() -> None:
    from kurversc.forecast import _aliases, _database

    accounts = Table(pd.DataFrame({"id": [2, 9]}), pkey_col="id")

    def build(entity: str, first: str, second: str, reverse: bool) -> Database:
        tables = {entity: accounts}
        for name, value in ((first, 2), (second, 9)):
            frame = pd.DataFrame(
                {"owner": [value], "event": [pd.Timestamp("2018-01-01")]}
            )
            tables[name] = Table(
                frame, fkey_col_to_pkey_table={"owner": entity}, time_col="event"
            )
        db = Database(dict(reversed(list(tables.items()))) if reverse else tables)
        mapped = _database(db, _aliases(db, entity))
        assert tables[first].fkey_col_to_pkey_table == {"owner": entity}
        return mapped

    left = build("accounts", "alpha", "omega", False)
    right = build("root", "z", "a", True)
    assert list(left.table_dict) == list(right.table_dict)
    for key, table in left.table_dict.items():
        pd.testing.assert_frame_equal(table.df, right.table_dict[key].df)
        assert (
            table.fkey_col_to_pkey_table == right.table_dict[key].fkey_col_to_pkey_table
        )
        if key != "table_0000":
            assert table.fkey_col_to_pkey_table == {"owner": "table_0000"}


def test__vintage__uses_only_released_observations() -> None:
    import duckdb

    from kurversc.vintage import OriginGraph

    g = object.__new__(OriginGraph)
    with duckdb.connect(config={"threads": 1}) as connection:
        g.con = connection
        connection.execute(
            "create table historical_labels(entity int,ready int,y double)"
        )
        connection.execute(
            "insert into historical_labels values (1,5,2),(2,5,4),(1,8,50),(2,8,10)"
        )
        connection.execute("create table q(rid int,entity int,cut int)")
        connection.execute("insert into q values (0,1,5)")
        g.n = 1
        alone = g.trajectory()
        assert alone.loc[0, "centered_3_avg"] == -1.0
        connection.execute("insert into q values (1,2,5),(2,1,4),(3,1,8)")
        g.n = 4
        together = g.trajectory()
        pd.testing.assert_frame_equal(alone, together.iloc[:1])
        assert together.loc[1, "centered_3_avg"] == 1.0
        assert together.loc[2].isna().all()
        assert together.loc[3, "centered_3_avg"] == 9.5
        connection.execute("update historical_labels set y=-999 where ready=8")
        pd.testing.assert_frame_equal(together.iloc[:3], g.trajectory().iloc[:3])


def test__vintage__training_origins_ignore_request_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb
    from kurversc.fast_graph import SharedGraph

    from kurversc.vintage import OriginGraph

    graph = object.__new__(OriginGraph)
    graph.source = SimpleNamespace(
        manifest={"inner_cutoff": "2020-01-08", "outer_cutoff": "2020-01-14"}
    )
    graph.task = SimpleNamespace(
        time_col="when", entity_col="key", timedelta=pd.Timedelta(days=1)
    )
    graph.phase = "outer"
    tr = pd.DataFrame(
        {"when": pd.to_datetime(["2020-01-01", "2020-01-08"]), "key": [12, 13]}
    )
    ev = pd.DataFrame(
        {"when": pd.to_datetime(["2020-01-17", "2020-01-14"]), "key": [13, 14]}
    )

    def tables(g: OriginGraph) -> tuple[pd.DataFrame, pd.DataFrame]:
        g.con.execute("create or replace table q(rid int)")
        return tr, ev

    monkeypatch.setattr(SharedGraph, "requests", tables)
    with duckdb.connect(config={"threads": 1}) as con:
        graph.con = con
        train, _ = graph.requests()
        assert len(train) == 6
        np.testing.assert_array_equal(graph.delay, [0, 0, 3, 3, 6, 6, 3, 0])
        old = graph.observation
        ev = ev.iloc[:1]
        again, _ = graph.requests()
        pd.testing.assert_frame_equal(train, again)
        pd.testing.assert_series_equal(old.iloc[:-1], graph.observation)


def test__optimized__parallel_keys_and_payloads_ignore_spelling() -> None:
    from kurversc.forecast import _aliases, _database, _fields

    def map_fields(left: str, right: str, measure: str, total: str) -> Table:
        root = Table(pd.DataFrame({"id": [1, 2, 3]}), pkey_col="id")
        events = Table(
            pd.DataFrame(
                {
                    left: [1, 2, 3],
                    right: [3, 2, 1],
                    measure: [1.0, 2.0, 3.0],
                    total: [5.0, 6.0, 7.0],
                    "recorded": pd.Timestamp("2020-02-01"),
                }
            ),
            fkey_col_to_pkey_table={left: "root", right: "root"},
            time_col="recorded",
        )
        db = Database({"root": root, "events": events})
        aliases = _aliases(db, "root")
        fields = _fields(db, aliases, pd.Timestamp("2020-03-01"), set())
        mapped = _database(db, aliases, fields)
        assert list(events.fkey_col_to_pkey_table) == [left, right]
        return mapped.table_dict[aliases["events"]]

    a = map_fields("parent_a", "parent_z", "count", "value")
    b = map_fields("z", "a", "weight", "amount")
    assert a.fkey_col_to_pkey_table == b.fkey_col_to_pkey_table
    pd.testing.assert_frame_equal(a.df, b.df)


def test__vintage__ratios_have_consistent_precision(tmp_path: Path) -> None:
    from kurversc.vintage import OriginGraph

    g = object.__new__(OriginGraph)
    g.categorical = []
    g.backing = SimpleNamespace(name=str(tmp_path))
    g.backed = 0
    values = pd.DataFrame(dict(first=[5.0, 0.0], second=[1.0, 3.0]))

    def ratio(n: int) -> pd.Series:
        g.n = n
        x = g.compact(values)
        return (x["second"] + 0.1) / (x["first"] + 0.1)

    pd.testing.assert_series_equal(ratio(180000), ratio(180001), check_exact=True)


def test__vintage__do_not_learn_from_cancellation_noise(tmp_path: Path) -> None:
    from kurversc.vintage import OriginGraph

    graph = object.__new__(OriginGraph)
    graph.categorical = []
    graph.backing = SimpleNamespace(name=str(tmp_path))
    graph.backed = 0
    expected = np.array([0, 0, 0, 1e-8, -0.01, np.nan], dtype=np.float32)
    for n in (180000, 180001):
        graph.n = n
        data = pd.DataFrame({"values": [1e-15, -5e-15, 2e-14, 1e-8, -0.01, np.nan]})
        observed = graph.compact(data)
        np.testing.assert_array_equal(observed["values"], expected)
        assert data.iloc[0, 0] != 0


def test__portfolio__quartile_cells_handle_shifted_ties() -> None:
    from kurversc import learners

    from kurversc.portfolio import histogram

    x = pd.DataFrame({"x": np.tile([-1.0, 0.0, 1.0], 61)})
    phase = SimpleNamespace(
        x=x,
        learner=learners.resolve("catboost", threads=1),
        train=pd.DataFrame({"y": np.tile([-9.0, 3.0, 11.0], 60)}),
        evaluation=x.tail(3),
        source=SimpleNamespace(task=SimpleNamespace(target_col="y")),
        graph=SimpleNamespace(
            positions={"pool": np.arange(180)},
            support={"pool": np.arange(180)},
            categorical=[],
            budget=SimpleNamespace(seed=0),
        ),
        audit={},
        threads=1,
    )
    pred = histogram(phase, ["x"], "pool")
    np.testing.assert_array_equal(pred, [-9.0, 3.0, 11.0])
    assert phase.audit["histogram"]["counts"] == [60, 60, 60]


def test__inductive__timing_can_inherit_rate_columns() -> None:
    from kurversc.inductive import needs_rates

    timing = {"winner": SimpleNamespace(view="timing")}
    assert needs_rates(timing, {"p0_n", "labels_rate1_avg"})
    assert not needs_rates(timing, {"p0_n"})
    assert needs_rates({"winner": SimpleNamespace(view="rates")}, {"p0_n"})


def test__vintage__age_weights_are_row_local() -> None:
    from kurversc.vintage import age_average

    multi = np.full(3, 0.1)
    fresh = np.full(3, 0.7)
    gaps = np.array([0.0, 3.0, 24.0])
    p = age_average(multi, fresh, gaps)
    np.testing.assert_allclose(p, [0.4, 0.3, 0.2])
    np.testing.assert_array_equal(p[:1], age_average(multi[:1], fresh[:1], gaps[:1]))
    with pytest.raises(ValueError, match="forecast delays"):
        age_average(multi, fresh, -gaps)


def test__portfolio__normalizes_three_reference_weights_once() -> None:
    from kurversc.portfolio import reference
    from kurversc.vintage import age_average

    phase = SimpleNamespace(
        source=SimpleNamespace(
            task=SimpleNamespace(time_col="clock", timedelta=pd.Timedelta("1d")),
            manifest={"inner_cutoff": "2025-01-01"},
        ),
        graph=SimpleNamespace(phase="inner"),
        evaluation=pd.DataFrame(
            {"clock": pd.to_datetime(["2025-01-01", "2025-01-04"])}
        ),
    )
    warm = age_average(np.ones(2), np.zeros(2), np.array([0, 3]))
    result = reference(phase, warm, np.full(2, 0.5))
    np.testing.assert_allclose(result, [0.5, 0.6])


def test__attributes__refit_retains_the_frozen_dictionary() -> None:
    from kurversc.inductive import Neighborhoods

    plan = Neighborhoods()
    plan._schema = ()
    plan._paths = [{"id": 0}, {"id": 1}]
    plan.attribute_id = 1
    plan.encoder = object()
    key = "prop1_attribute_number0_sum"
    plan._lineage = {key: {"route": 1}}
    selected = plan.restrict({key})
    assert selected.encoder is plan.encoder
    assert selected.attribute_id == 1
    assert selected._paths == [{"id": 1}]
    assert selected._needs("prop1_attribute_")
    assert not selected._needs("prop0_attribute_")
