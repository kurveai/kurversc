"""Point-in-time and grain invariants for the optimized graph. No benchmark data."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kurversc.fast_graph import SharedGraph
from graphreduce.request_propagation import Propagation


def table(path, frame, key, parents, date):
    metadata = dict(
        pkey_col=key,
        fkey_col_to_pkey_table=parents,
        time_col=date,
        available_col=date,
        cutoff_boundary="strict",
    )
    data = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(
        data.replace_schema_metadata(
            {k.encode(): json.dumps(v).encode() for k, v in metadata.items()}
        ),
        path,
    )


def fixture(tmp_path, *, own=1.0, future=1.0, reverse=False, phase="inner"):
    p = tmp_path / phase
    folder = p / "db"
    folder.mkdir(parents=True, exist_ok=True)

    def dates(*ds):
        return pd.to_datetime([f"2020-01-{d:02}" for d in ds])

    root = pd.DataFrame(dict(account=[1, 2, 3, 4]))
    orders = pd.DataFrame(
        dict(
            number=[10, 11, 20, 30, 40, 50],
            owner=[1, 1, 2, 3, 4, 1],
            placed=dates(1, 1, 2, 1, 1, 5),
        )
    )
    lines = pd.DataFrame(
        dict(
            basket=[10, 10, 10, 11, 20, 30, 40, 50, 10, 10],
            sku=[100, 100, 200, 200, 100, 100, 100, 100, 300, 999],
            linked=dates(2, 2, 2, 2, 2, 4, 3, 1, 2, 1),
            amount=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
        )
    )
    stock = pd.DataFrame(
        dict(code=[100, 200, 300], price=[5.0, 2.0, 999.0], listed=dates(1, 1, 5))
    )
    returns = pd.DataFrame(
        dict(
            product=[100, 100, 200, 100, 300],
            returned=[0.0, 1.0, 0.0, future, 1.0],
            observed=dates(1, 2, 3, 5, 1),
        )
    )
    ratings = pd.DataFrame(
        dict(
            item=[100, 100, 100, 200],
            stars=[1.0, 2.0, 3.0, 5.0],
            recorded=dates(1, 1, 1, 1),
        )
    )
    specs = [
        ("accounts", root, "account", {}, None),
        ("orders", orders, "number", {"owner": "accounts"}, "placed"),
        ("lines", lines, None, {"basket": "orders", "sku": "stock"}, "linked"),
        ("stock", stock, "code", {}, "listed"),
        ("returns", returns, None, {"product": "stock"}, "observed"),
        ("ratings", ratings, None, {"item": "stock"}, "recorded"),
    ]
    for i, (_, frame, key, parents, date) in enumerate(specs):
        table(
            folder / f"table{i}.parquet",
            frame.iloc[::-1, ::-1] if reverse else frame,
            key,
            parents,
            date,
        )
    task = SimpleNamespace(
        entity_table="accounts",
        entity_col="account",
        time_col="when",
        target_col="y",
        label_available_at="released",
        timedelta=pd.Timedelta(days=1),
    )
    train = pd.DataFrame(
        dict(
            account=[1, 2, 3, 2],
            when=dates(3, 3, 3, 4),
            released=dates(4, 5, 4, 6),
            y=[own, 2.0, 100.0, 8.0],
        )
    )
    valid = pd.DataFrame(
        dict(account=[1, 4, 1], when=dates(5, 5, 6), y=[future, 0.0, 1.0])
    )
    train.to_parquet(p / "train_table.parquet")
    if phase == "outer":
        train.iloc[:0].to_parquet(p / "val_table.parquet")
        valid = valid.iloc[-1:].drop(columns="y")
    valid.to_parquet(p / "eval_table.parquet")
    return SimpleNamespace(
        root=tmp_path,
        task=task,
        manifest={
            "version": 2,
            "tables": [x[0] for x in specs],
            phase + "_cutoff": "2020-01-06" if phase == "outer" else "2020-01-05",
        },
        mature_labels=lambda df, end: df[df.released <= end].copy(),
    )


def compute(source, plan, phase="inner", integrated=False):
    g = SharedGraph(source, phase, source.root / "spill", threads=1, memory="512MiB")
    try:
        if integrated:
            return g.materialize(plan)[0]
        g.requests()
        g.build(g.root)
        return pd.concat(list(plan.frames(g)), axis=1)
    finally:
        g.con.close()
        g.backing.cleanup()


def column(plan, origin):
    return next(
        name
        for name, line in plan.describe()["columns"].items()
        if line.get("origin") == origin
    )


def test_each_parent_keeps_its_grain_and_each_source_is_reduced_once(tmp_path):
    plan = Propagation()
    x = compute(fixture(tmp_path), plan, integrated=True)
    assert x.prop0_unique.iloc[3] == 2
    # Order one has three lines, order two has one. The product return
    # rates are .5 and zero. The correct mean is (.3333 + 0)/2, not .25.
    rate = column(plan, ("returns", "product", "returned", "value_avg"))
    assert x[rate].iloc[3] == pytest.approx(1 / 6)
    assert x[column(plan, ("stock", None, "price", "value"))].iloc[3] == pytest.approx(
        3.0
    )
    assert x[column(plan, ("ratings", "item", "stars", "value_avg"))].iloc[
        3
    ] == pytest.approx(4.0)
    assert x[column(plan, ("returns", "product", None, "count"))].iloc[
        3
    ] == pytest.approx(4 / 3)
    # Revisit the original association in a distinct role. All owners'
    # visible quantities, including a root with no training labels, count.
    quantity = column(plan, ("lines", "sku", "amount", "value_avg"))
    assert x[quantity].iloc[4] == pytest.approx((2 + 4 + 10 + 12 + 14) / 5)
    assert not any(
        v.get("origin", (None, None, None))[2]
        in {"account", "number", "owner", "basket", "sku", "code", "product", "item"}
        for v in plan.describe()["columns"].values()
    )


def test_no_future_data_or_label_self_contribution(tmp_path):
    x = compute(fixture(tmp_path), Propagation())
    altered = compute(fixture(tmp_path, own=900.0, future=500.0), Propagation())
    # Even many shared lines cannot increase peer support. The third
    # owner's association came after its historical forecast.
    assert x.labels_peer0_observations.iloc[3] == 1
    assert x.labels_peer0_peer_mean.iloc[3] == 2
    assert x.labels_peer0_peer_mean.iloc[4] == 1.5
    assert np.isnan(x.labels_peer0_peer_mean.iloc[0])
    pd.testing.assert_series_equal(x.iloc[3], altered.iloc[3])
    assert x.labels_peer0_peer_mean.iloc[4] != altered.labels_peer0_peer_mean.iloc[4]
    assert (
        x.prop0_unique.iloc[3] == 2
    )  # product born at cutoff and dangling FK excluded
    assert np.allclose(
        x.filter(like="prop").iloc[3],
        altered.filter(like="prop").iloc[3],
        equal_nan=True,
    )


def test_replay_preserves_plan_handles_explicit_label_delay_and_checks_schema(tmp_path):
    plan = Propagation()
    a = compute(fixture(tmp_path), plan)
    contract = json.dumps(plan.describe())
    b = compute(fixture(tmp_path, phase="outer"), plan, "outer")
    assert json.dumps(plan.describe()) == contract
    assert b.labels_peer0_peer_mean.iloc[-1] == 8.0
    assert b.prop0_unique.iloc[-1] == 3
    pd.testing.assert_frame_equal(a.iloc[:3], b.iloc[:3])
    with pytest.raises(ValueError, match="schema changed"):
        compute(fixture(tmp_path, phase="outer", reverse=True), plan, "outer")
    with pytest.raises(ValueError, match="inner phase"):
        compute(fixture(tmp_path, phase="outer"), Propagation(), "outer")


def test_column_order_fresh_plans_and_budgets(tmp_path):
    x = compute(fixture(tmp_path), Propagation())
    xx = compute(fixture(tmp_path, reverse=True), Propagation())
    pd.testing.assert_frame_equal(x, xx)
    source = fixture(tmp_path)
    plan = Propagation(peer_labels=False, max_occurrences=1)
    y = compute(source, plan)
    assert not y.filter(like="labels_").shape[1]
    assert all(h[0] != "lines" for h in plan.describe()["routes"][0]["histories"])
    shallow = Propagation(max_depth=3)
    compute(source, shallow)
    assert shallow.describe()["routes"][0]["histories"] == []
    with pytest.raises(ValueError):
        Propagation(max_paths=0)


def test_native_graphreduce_four_hop_reference(tmp_path):
    """Check values against actual staged materialization at the same cutoff."""
    from kurversc import Labels
    from kurversc.core import (
        _materialize_at_cutoff,
        _normalize_tables,
        _table_workspace,
    )
    from kurversc.relbench import _edge_instances
    from kurversc.search import GraphConfig

    src = fixture(tmp_path)
    native = {}
    for i, name in enumerate(src.manifest["tables"]):
        path = tmp_path / "inner" / "db" / f"table{i}.parquet"
        meta = pq.ParquetFile(path).schema_arrow.metadata
        native[name] = SimpleNamespace(
            df=pd.read_parquet(path),
            **{
                k: json.loads(meta[k.encode()])
                for k in ["pkey_col", "time_col", "fkey_col_to_pkey_table"]
            },
        )
    root = native["accounts"].df
    parent, children, rels = _edge_instances(
        SimpleNamespace(table_dict=native),
        root_table="accounts",
        root_frame=root,
        search_root_frame=root,
        schema_depth=4,
        sample_rows=None,
        random_state=0,
    )
    root_name, tm = _normalize_tables(parent, children)
    labels = pd.read_parquet(tmp_path / "inner/eval_table.parquet").iloc[:2]
    with _table_workspace(
        None, tm, random_state=0, search=False, sample_rows=None
    ) as workspace:
        reference = _materialize_at_cutoff(
            workspace,
            tm,
            rels,
            root_name,
            GraphConfig(
                depth=4,
                auto_annotate_features=False,
                include_target_history=False,
                base_distribution_features=False,
            ),
            labels,
            Labels(
                source=labels,
                target="y",
                key="account",
                timestamp="when",
                target_history=False,
            ),
            cut_date=pd.Timestamp("2020-01-05").to_pydatetime(),
            compute_period_days=3650,
            verbose=False,
        )
    plan = Propagation(all_reductions=True)
    actual = compute(src, plan).iloc[3:5]
    comparisons = 0
    for key, feature in plan.describe()["columns"].items():
        if "origin" not in feature:
            continue
        table_name, _, field, _ = feature["origin"]
        if field not in {"price", "returned", "stars"}:
            continue
        fn = feature["reduction"].split("_")[0]
        suffix = field + ("_" + fn) * (2 if table_name == "stock" else 3)
        matching = [k for k in reference if k.endswith("_" + suffix)]
        assert len(matching) == 1
        np.testing.assert_allclose(
            reference[matching[0]], actual[key], rtol=1e-6, atol=1e-7
        )
        comparisons += 1
    assert comparisons == 12


def test_no_new_features_keeps_baseline():
    from kurversc.fast import compare_graphs
    from kurversc.task_source import mae

    source = SimpleNamespace(
        task=SimpleNamespace(
            entity_col="id",
            target_col="y",
            definition=SimpleNamespace(kind="regression"),
        ),
        metric=mae,
    )
    frame = pd.DataFrame({"id": range(20), "y": np.ones(20)})
    preds = {"shallow": np.ones(20)}
    result = compare_graphs(source, frame, preds, preds)
    assert result["chosen"] == "baseline"
    assert result["evidence"]["reason"] == "no_extra_features"
    assert result["baseline"] == result["propagation"]


def test_direct_lookup_and_two_roles_share_history_without_mixing(
    tmp_path, monkeypatch
):
    src = fixture(tmp_path)
    db = tmp_path / "inner/db"
    src.manifest["tables"] = ["accounts", "stock", "returns"]
    table(
        db / "table0.parquet",
        pd.DataFrame(
            dict(
                account=[1, 2, 3, 4],
                origin=[100, 100, 100, 200],
                dest=[200, 200, 100, 100],
            )
        ),
        "account",
        {"origin": "stock", "dest": "stock"},
        None,
    )
    table(
        db / "table1.parquet",
        pd.DataFrame(dict(code=[100, 200], weight=[7.0, 12.0])),
        "code",
        {},
        None,
    )
    table(
        db / "table2.parquet",
        pd.DataFrame(
            dict(
                ref=[100, 100, 200],
                flag=[True, False, True],
                at=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            )
        ),
        None,
        {"ref": "stock"},
        "at",
    )
    plan = Propagation()
    executed = []
    original = plan._history

    def track(g, t, k, slot, **options):
        executed.append((t.name, k))
        return original(g, t, k, slot, **options)

    monkeypatch.setattr(plan, "_history", track)
    x = compute(src, plan)
    assert executed.count(("returns", "ref")) == 1
    results = {}
    for key, desc in plan.describe()["columns"].items():
        if desc.get("origin") == ("returns", "ref", "flag", "value_avg"):
            path = plan.describe()["routes"][desc["route"]]["path"]
            results[path[0][2]] = x[key].iloc[3]
    assert results == {"origin": 0.5, "dest": 1.0}
    limited = Propagation(max_paths=1)
    compute(src, limited)
    assert limited.describe()["candidates"] > 1
    assert len(limited.describe()["routes"]) == 1


def test_self_lookup_and_no_eligible_path(tmp_path):
    src = fixture(tmp_path)
    src.manifest["tables"] = ["accounts", "connections"]
    db = tmp_path / "inner/db"
    table(
        db / "table0.parquet",
        pd.DataFrame(dict(account=[1, 2, 3, 4], score=[5.0, 7.0, 12.0, 15.0])),
        "account",
        {},
        None,
    )
    table(
        db / "table1.parquet",
        pd.DataFrame(dict(sender=[1, 1, 1], receiver=[2, 3, 1])),
        None,
        {"sender": "accounts", "receiver": "accounts"},
        None,
    )
    plan = Propagation(peer_labels=False)
    x = compute(src, plan)
    route = next(r for r in plan.describe()["routes"] if r["path"][0][3] == "sender")
    feature = next(
        k
        for k, v in plan.describe()["columns"].items()
        if v["route"] == route["id"]
        and v.get("origin") == ("accounts", None, "score", "value")
    )
    assert x[feature].iloc[3] == 9.5
    no_repeated = compute(src, Propagation(max_occurrences=1), integrated=True)
    assert not any(k.startswith(("prop", "labels_peer")) for k in no_repeated)


def test_route_sample_ignores_unreleased_labels_and_storage_order(tmp_path):
    src = fixture(tmp_path)
    path = tmp_path / "inner/train_table.parquet"
    # Cross a batch boundary. The ledger deliberately has no response column.
    frame = pd.DataFrame(
        dict(
            account=range(65538),
            when=pd.Timestamp("2020-01-03"),
            released=pd.Timestamp("2020-01-06"),
        )
    )
    frame.loc[[0, 65537], "released"] = pd.Timestamp("2020-01-05")
    g = SharedGraph(src, "inner", tmp_path / "spill", threads=1, memory="512MiB")
    try:
        frame.to_parquet(path, index=False)
        first = g.route_sample(512)
        assert sorted(first.entity) == [0, 65537]
        frame.iloc[::-1].to_parquet(path, index=False)
        pd.testing.assert_frame_equal(first, g.route_sample(512))
        pd.testing.assert_frame_equal(first.iloc[:1], g.route_sample(1))
    finally:
        g.con.close()
        g.backing.cleanup()
