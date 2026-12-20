"""As-of and reproducibility checks for the calendar-matched training contexts."""

from types import SimpleNamespace
import pandas as pd
import numpy as np
import pytest
from kurversc.snapshot_context import (
    annual_origins,
    matched_supports,
    cohort_distances,
    cohort_supports,
)
from kurversc.task_source import ContextTaskSource


def source():
    task = SimpleNamespace(
        time_col="cut",
        target_col="outcome",
        entity_col="customer",
        label_available_at="published",
        timedelta=pd.Timedelta(days=90),
        definition=SimpleNamespace(kind="classification"),
    )
    src = SimpleNamespace(task=task)
    src.mature_labels = lambda df, dt: ContextTaskSource.mature_labels(src, df, dt)
    return src


def test_calendar_rounding_gaps_and_leap_year():
    dates = pd.to_datetime(
        [
            "2018-02-27",
            "2019-01-01",
            "2020-02-29",
            "2018-03-01",
            "2018-02-27",
            "2023-03-01",
        ]
    )
    actual = annual_origins(dates, "2024-02-29", "30D")
    assert actual.equals(pd.to_datetime(["2018-02-27", "2020-02-29", "2023-03-01"]))
    with pytest.raises(ValueError, match="historical"):
        annual_origins(dates, "2023-03-01", "30D")
    with pytest.raises(ValueError, match="positive horizon"):
        annual_origins(dates, "2024-02-29", "0D")


def test_maturity_original_positions_determinism_and_equal_cost():
    dates = pd.to_datetime(
        ["2018-01-01", "2019-01-01", "2019-06-01", "2019-10-01", "2020-01-01"]
    )
    events = pd.DataFrame(
        dict(cut=dates.repeat(20), customer=np.arange(100), outcome=np.arange(100) % 2)
    )
    events["published"] = events.cut + pd.Timedelta(days=90)
    events.loc[:4, "published"] = pd.Timestamp("2020-02-01")
    events.loc[5, "published"] = pd.Timestamp("2020-01-01")
    events.loc[80:, "published"] = pd.Timestamp("2019-01-01")
    events.index = np.arange(100) + 300
    s = source()
    choices = matched_supports(s, events, "2020-01-01", rows=12, seed=9)
    changed = events.copy()
    changed.loc[changed.index[:5], "outcome"] = 99
    changed.loc[changed.index[80:], "outcome"] = 99
    same = matched_supports(s, changed, "2020-01-01", rows=12, seed=9)
    assert set(choices) == {"annual", "recent", "pool"}
    for name, ix in choices.items():
        assert len(np.unique(ix)) == len(ix) == 12
        assert np.all(np.diff(ix) > 0) and ix.min() >= 5 and ix.max() < 80
        np.testing.assert_array_equal(ix, same[name])
        assert set(events.iloc[ix].outcome) == {0, 1}
    assert choices["annual"].max() < 40 and choices["recent"].min() >= 60
    with pytest.raises(ValueError, match="Insufficient"):
        matched_supports(s, events.iloc[20:], "2020-01-01", rows=10)
    events.loc[events.index[:40], "outcome"] = 1
    with pytest.raises(ValueError, match="classes"):
        matched_supports(s, events, "2020-01-01", rows=10)


def cohorts():
    dates = pd.date_range("2018-01-01", periods=4, freq="100D").repeat(12)
    tr = pd.DataFrame(
        dict(
            cut=dates,
            published=dates + pd.Timedelta(days=65),
            outcome=np.arange(48) % 2,
            customer=np.arange(48),
        )
    )
    x = pd.DataFrame(
        dict(
            units=np.repeat([11.0, 40.0, 86.0, 11.0], 12),
            missing=np.repeat([np.nan, 1, 1, np.nan], 12),
        )
    )
    return tr, x


def test_distances_and_transfer():
    tr, x = cohorts()
    distances = cohort_distances(tr.cut, x)
    np.testing.assert_allclose(distances, [0, 1, 1, 0])
    plan = cohort_supports(source(), tr, x, np.arange(len(tr)), "2020-01-01")
    assert set(plan) == {"random", "newer", "older", "similar", "full"}
    np.testing.assert_array_equal(plan["similar"], np.r_[0:12, 36:48])
    np.testing.assert_array_equal(plan["newer"], np.arange(24, 48))
    np.testing.assert_array_equal(
        np.union1d(plan["newer"], plan["older"]), plan["full"]
    )
    assert not np.intersect1d(plan["newer"], plan["older"]).size
    other = source()
    other.task.definition.kind = "regression"
    other.task.time_col = "as_of"
    alt = cohort_supports(
        other,
        tr.rename(columns={"cut": "as_of"}),
        x * 10,
        np.arange(len(tr)),
        "2020-01-01",
    )
    for k in plan:
        np.testing.assert_array_equal(plan[k], alt[k])


def test_cohort_pool_guards_and_no_query_dependence():
    tr, x = cohorts()
    tr.loc[36:, "published"] = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError, match="Unreleased"):
        cohort_supports(source(), tr, x, np.arange(48), "2020-01-01")
    with pytest.raises(ValueError, match="distinct"):
        cohort_supports(source(), tr, x, [0, 1, 0, 1], "2020-01-01")
    with pytest.raises(ValueError, match="targets"):
        cohort_supports(
            source(), tr, x.assign(outcome=tr.outcome), np.arange(24), "2020-01-01"
        )
    with pytest.raises(ValueError, match="aligned"):
        cohort_supports(source(), tr, x.iloc[::-1], np.arange(24), "2020-01-01")
    a = cohort_supports(source(), tr, x, np.arange(35), "2020-01-01")
    x.loc[35:] = 1e10
    b = cohort_supports(source(), tr, x, np.arange(35), "2020-01-01")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert len(a["newer"]) + len(a["older"]) == 35
    tr.loc[:11, "outcome"] = 1
    assert "older" not in cohort_supports(source(), tr, x, np.arange(24), "2020-01-01")
