"""Synthetic clocks and renamed source schemas, independent of benchmark names."""

from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from test_fast_propagation import fixture, table
from kurversc import recovery_context
from kurversc import snapshot_replay as replay


def test_synchronized_rows_skip_the_graph_entirely(tmp_path):
    src = source(tmp_path)
    ev = pd.DataFrame({"when": [pd.Timestamp("2020-01-05")]})
    result = replay.challenge(
        SimpleNamespace(source=src, evaluation=ev), {}, memory="512MiB", spill=None
    )
    assert not result["accepted"] and "No delay" in result["reason"]


def test_compare_keeps_frozen_weights_and_requires_independent_confirmation():
    task = SimpleNamespace(
        entity_col="id",
        target_col="value",
        definition=SimpleNamespace(kind="regression"),
    )

    def mae(y, p):
        return float(np.mean(np.abs(y - p)))

    src = SimpleNamespace(task=task, metric=mae)
    ev = pd.DataFrame(dict(id=range(160), value=np.zeros(160)))
    ordinary = SimpleNamespace(
        source=src,
        evaluation=ev,
        predict=lambda spec, seed: np.full(160, float(spec.support == "pool")),
    )
    proposal = SimpleNamespace(predict=lambda spec, seed: np.full(160, 0.25))
    selection = dict(
        chosen="proposal",
        weights={"a": 0.75, "b": 0.25},
        specs={
            "a": dict(view="base", support="pool"),
            "b": dict(view="base", support="recent"),
        },
    )
    row = replay._compare(ordinary, proposal, selection, seed=1)
    assert row["reference"] == 0.75 and row["replay"] == 0.25
    # Re-estimating the incumbent on calibration favors the correct second
    # member, so a gain against the full blend alone must never suffice.
    assert not row["gate"]["accepted"]
    assert row["gate"]["reason"] == "confirmation_no_gain"


def source(path, phase="inner"):
    data = fixture(path, phase=phase)
    data.task.definition = SimpleNamespace(kind="regression")
    accounts = pd.DataFrame(
        dict(
            account=[1, 2, 3, 4],
            joined=pd.to_datetime(
                ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-05"]
            ),
        )
    )
    table(path / phase / "db/table0.parquet", accounts, "account", {}, None)
    return data


def materialize(src, phase, *, plan=None, budget=20, foundation=False, spread=False):
    g = replay.ReplayGraph(
        src,
        phase,
        src.root / "spill",
        threads=1,
        memory="512MiB",
        budget=recovery_context.Budget(rows=budget),
        foundation=foundation,
        plan=plan,
        spread=spread,
    )
    try:
        x, tr, ev = g.features(base=["labels_n", "labels_last", "p0_n", "p1_n"])
        ledger_size = g.sql("SELECT count(*) FROM historical_labels").fetchone()[0]
        assert ledger_size == len(g.ledger)
        assert len(tr) <= budget and len(x) == len(tr) + len(ev)
        return x, tr, ev, g
    finally:
        g.con.close()
        g.backing.cleanup()


def test_replays_only_training_rows_and_respects_real_release_times(tmp_path):
    data = source(tmp_path)
    x, tr, ev, g = materialize(data, "inner")
    assert (
        g.plan.lags == (0.0, 1.0) and not g.plan.cohort and g.plan.relationship is None
    )
    assert len(g.ledger) == 3 and len(tr) == 6 and len(ev) == 3
    assert x.source_delay.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 1]
    # A child observed on the shifted ceiling and its not-yet-visible ancestor
    # cannot contribute. A timestamp on the boundary is likewise unavailable.
    assert x.p1_n.iloc[0] == 4 and x.p1_n.iloc[3] == 0
    assert x.observed_age_0.iloc[0] == x.observed_age_0.iloc[3] == 2
    assert pd.isna(x.observed_age_0.iloc[7])
    assert x.support_0_age_at_forecast.iloc[-1] == 5
    assert x.labels_n.iloc[:6].eq(0).all()
    assert x.labels_n.iloc[-1] == 1 and x.labels_last.iloc[-1] == 1
    assert x.p0_n.iloc[-1] == 2
    assert g.clocks.observed.max() == pd.Timestamp("2020-01-05")
    assert not {"account", "y", "when", "released"}.intersection(x)
    # A changed validation outcome cannot alter the snapshot, plan or features.
    ev["y"] = 999
    ev.to_parquet(tmp_path / "inner/eval_table.parquet", index=False)
    y, _, _, h = materialize(data, "inner")
    pd.testing.assert_frame_equal(x, y)
    assert h.plan == g.plan


def test_freeze_inner_schedule_native_scores_and_outer_alignment(tmp_path):
    data = source(tmp_path)
    x, _, _, g = materialize(data, "inner")
    outer = source(tmp_path, "outer")
    plan = replay.ReplayPlan(**asdict(g.plan))
    y, tr, ev, h = materialize(outer, "outer", plan=plan)
    assert h.plan == plan and "y" not in ev and len(tr) == 8
    assert list(y) == list(x)
    assert y.source_delay.iloc[-1] == 0 and y.p0_n.iloc[-1] == 3
    assert y.labels_n.iloc[-1] == 1
    with pytest.raises(ValueError, match="freeze"):
        materialize(outer, "outer")
    with pytest.raises(ValueError, match="not admitted"):
        replay.forecast(outer, dict(accepted=False), tmp_path / "spill")


def test_stratified_fit_cap_and_nonduplicated_ledger(tmp_path):
    data = source(tmp_path)
    data.task.label_available_at = None
    data.mature_labels = lambda df, end: df[df.when + data.task.timedelta <= end].copy()
    x, tr, _, g = materialize(data, "inner", budget=4, foundation=True)
    assert g.plan.cohort and len(g.ledger) == 4 and len(tr) == 4
    assert x.cn_reference_count.iloc[-1] == 1
    assert x.cn_reference_mean.iloc[-1] == 8
    assert x.labels_n.iloc[-1] == 1
    assert (g.clocks.observed <= g.clocks.forecast).all()
    with pytest.raises(replay.ReplayUnavailable):
        materialize(data, "inner", budget=3)


def test_synchronous_data_has_no_replay_and_delays_are_dimensionless():
    series = pd.Series(pd.to_datetime(["2022-01-01", "2022-01-03", "2022-01-07"]))
    assert replay.schedule(series, boundary="2022-01-01", horizon="2D") == (
        0.0,
        1.0,
        3.0,
    )
    with pytest.raises(replay.ReplayUnavailable):
        replay.schedule(series, boundary="2022-01-07", horizon="2D")
    assert replay.knowledge_ceiling(
        "2022-01-01", boundary="2022-01-07", horizon="2D", lag=0
    ) == pd.Timestamp("2022-01-01")


def test_group_discovery_uses_only_visible_shared_events(tmp_path):
    data = source(tmp_path)
    rows = pd.DataFrame(
        [
            dict(
                account_ref=person,
                batch=j,
                desk=(2 if person == 1 and j >= 3 else (person - 1) // 2),
                observed=pd.Timestamp("2019-12-28") + pd.Timedelta(days=j),
                sequence=person,
            )
            for j in range(7)
            for person in range(1, 5)
        ]
    )
    calendar = rows[["batch", "observed"]].drop_duplicates().copy()
    calendar.loc[calendar.batch.eq(6), "observed"] = pd.Timestamp("2020-01-05")
    for name, frame, key, parents, clock in [
        ("batches", calendar, "batch", {}, "observed"),
        ("desks", pd.DataFrame({"desk": [0, 1, 2]}), "desk", {}, None),
        (
            "allocations",
            rows,
            None,
            dict(account_ref="accounts", batch="batches", desk="desks"),
            "observed",
        ),
    ]:
        index = len(data.manifest["tables"])
        data.manifest["tables"].append(name)
        table(
            tmp_path / "inner/db" / f"table{index}.parquet", frame, key, parents, clock
        )
    x, _, _, graph = materialize(data, "inner")
    assert graph.plan.relationship == dict(
        table="allocations",
        actor="account_ref",
        context="batch",
        metric="sequence",
        group="desk",
    )
    # An event with a late ancestor stays hidden, even for a later forecast.
    assert x.oes_log_events.iloc[-1] == pytest.approx(np.log1p(6))
    assert x.oes_retention.iloc[-1] < x.oes_retention.iloc[-3]
    assert x.oes_rating.iloc[-1] == x.oes_rating.iloc[-3]
    assert not set(rows).intersection(x)


def test_only_admitted_replay_can_produce_outer_forecasts(tmp_path):
    class Model:
        name = "catboost"

        def fit(self, x, y, **kwargs):
            assert len(x) == len(y) and "source_delay" in x and "y" not in x
            return lambda batch: np.full(len(batch), y.mean())

    x, _, _, g = materialize(source(tmp_path), "inner")
    decision = dict(accepted=True, plan=asdict(g.plan), columns=list(x))
    frame, rows = replay.forecast(
        source(tmp_path, "outer"),
        decision,
        tmp_path / "spill",
        budget=recovery_context.Budget(),
        learner=Model(),
        threads=1,
        memory="512MiB",
        audit={},
    )
    assert list(frame) == ["account", "when", "prediction"]
    assert frame.prediction.tolist() == [27.75]
    assert rows == dict(eligible=4, materialized=8, queries=1)


def test_spread_assigns_weighted_leads_per_date_independent_of_rows():
    end = pd.Timestamp("2025-04-30")
    unit = pd.Timedelta("1D")
    queries = pd.Series(end + unit * np.array([0, 1, 1, 1, 3, 4]))
    lags = replay.schedule(queries, boundary=end, horizon=unit)
    interior = replay.interior_delays(queries, boundary=end, horizon=unit, lags=lags)
    assert interior == ((1.0, 3), (3.0, 1))
    dates = (
        pd.Series(pd.date_range(end=end, periods=20)).repeat(2).reset_index(drop=True)
    )

    def assign(x):
        return replay.spread_clocks(
            x, boundary=end, horizon=unit, lags=lags, interior=interior
        )

    observed = assign(dates)
    pd.testing.assert_series_equal(
        observed, assign(dates.sample(frac=1, random_state=9)).sort_index()
    )
    assert ((dates - observed) / unit).value_counts().to_dict() == {1.0: 30, 3.0: 10}
    assert observed.groupby(dates).nunique().eq(1).all()


def test_spread_preserves_keys_anchors_and_frozen_outer_schedule(tmp_path):
    import json

    src = source(tmp_path)
    q = tmp_path / "inner/eval_table.parquet"
    frame = pd.DataFrame(
        dict(
            account=[1, 2, 3, 4, 1],
            when=pd.date_range("2020-01-05", periods=5),
            y=range(5),
        )
    )
    frame.to_parquet(q, index=False)
    x, tr, ev, base = materialize(src, "inner")
    z, alt, v, spread = materialize(src, "inner", spread=True)
    assert len(tr) == len(alt) == 9
    pd.testing.assert_frame_equal(tr, alt)
    pd.testing.assert_frame_equal(ev, v)
    assert base.plan.lags == spread.plan.lags == (0.0, 2.0, 4.0)
    assert not base.plan.interior and len(spread.plan.interior) == 3
    pd.testing.assert_frame_equal(x.iloc[:3], z.iloc[:3])
    pd.testing.assert_frame_equal(x.iloc[6:], z.iloc[6:])
    assert set(z.source_delay.iloc[3:6]) <= {1.0, 2.0, 3.0}
    # Replacement target values cannot change the discovery or any feature.
    frame.assign(y=-99).to_parquet(q, index=False)
    again, _, _, other = materialize(src, "inner", spread=True)
    pd.testing.assert_frame_equal(again, z)
    assert spread.plan == other.plan
    frozen = replay.ReplayPlan(**json.loads(json.dumps(asdict(spread.plan))))
    out, train, query, refit = materialize(
        source(tmp_path, "outer"), "outer", plan=frozen
    )
    assert refit.plan.interior == frozen.interior and len(train) == 12
    assert len(query) == 1 and "y" not in query
    assert len(set(out.source_delay.iloc[4:8])) == 2
    assert list(out) == list(x)


def test_spread_is_inert_without_multiple_interior_leads(tmp_path):
    src = source(tmp_path)
    x, _, _, g = materialize(src, "inner")
    z, _, _, h = materialize(src, "inner", spread=True)
    pd.testing.assert_frame_equal(x, z)
    legacy = asdict(g.plan)
    del legacy["interior"]
    assert replay.ReplayPlan(**legacy) == h.plan
    assert (
        replay.interior_delays(
            pd.Series(pd.date_range("2020-01-01", periods=3)),
            boundary="2020-01-01",
            horizon="1D",
            lags=(0.0, 1.0, 2.0),
        )
        == ()
    )


@pytest.mark.parametrize(
    "bad",
    [
        ((1.0, 0), (2.0, 1)),
        ((1.0, 1.5), (2.0, 1)),
        ((1.0, 2), (3.0, 1)),
        ((2.0, 1), (1.0, 1)),
    ],
)
def test_spread_rejects_invalid_distributions(bad):
    with pytest.raises(ValueError):
        replay.spread_clocks(
            pd.Series(pd.date_range("2020-01-01", periods=5)),
            boundary="2020-01-05",
            horizon="1D",
            lags=(0.0, 1.0, 3.0),
            interior=bad,
        )
