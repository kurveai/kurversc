from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from kurversc.snapshot_shift import matched_draw, cohort_odds, shifted_support
from kurversc.snapshot_context import cohort_supports


def sample():
    t = SimpleNamespace(
        entity_col="id",
        time_col="when",
        target_col="y",
        definition=SimpleNamespace(kind="classification"),
    )
    src = SimpleNamespace(
        task=t,
        mature_labels=lambda rows, cut: rows[rows.when + pd.Timedelta("1D") <= cut],
    )
    times = pd.date_range("2020-01-01", periods=4)
    data = pd.DataFrame(
        dict(
            when=times.repeat(400), id=np.tile(np.arange(400), 4), y=np.arange(1600) % 2
        )
    )
    features = pd.DataFrame(dict(trend=np.repeat(np.arange(4, dtype=float), 400)))
    return (
        src,
        data,
        features,
        np.random.default_rng(42).permutation(len(data)),
        pd.Timestamp("2020-01-05"),
    )


def test_random_reference_exact_and_latest_rows_enriched():
    src, train, x, ids, cutoff = sample()
    expected = cohort_supports(src, train, x, ids, cutoff)["random"]
    np.testing.assert_array_equal(
        np.sort(ids[matched_draw(np.ones(len(ids)))]), expected
    )
    chosen, record = shifted_support(src, train, x, ids, cutoff)
    assert len(np.unique(chosen)) == len(ids) // 2
    assert record["sampled_share"] > record["recent_share"]
    assert record["effective_rows"] <= len(ids)
    assert record["separation"] > 0.9
    train.y = 1 - train.y
    again, record2 = shifted_support(src, train, x, ids, cutoff)
    np.testing.assert_array_equal(chosen, again)
    assert record == record2


def test_domain_model_excludes_each_entity(monkeypatch):
    from kurversc import snapshot_shift

    src, train, x, ids, cutoff = sample()

    class Spy:
        def __init__(self, **kw):
            pass

        def fit(self, x, y):
            self.ids = set(x[:, 0])

        def predict_proba(self, x):
            assert self.ids.isdisjoint(x[:, 0])
            return np.full((len(x), 2), 0.5)

    monkeypatch.setattr(snapshot_shift, "HistGradientBoostingClassifier", Spy)
    out = cohort_odds(train[["id"]], train.id, train.when == train.when.max())
    assert np.isfinite(out).all()


def test_invalid_or_ineligible_support():
    src, train, x, ids, cutoff = sample()
    for bad in (x.assign(id=train.id), x.assign(y=train.y), x.iloc[:-1]):
        with pytest.raises(ValueError):
            shifted_support(src, train, bad, ids, cutoff)
    with pytest.raises(ValueError):
        shifted_support(src, train, x, ids, cutoff - pd.Timedelta("1h"))
    with pytest.raises(ValueError):
        shifted_support(src, train, x, ids % 20, cutoff)
    with pytest.raises(ValueError):
        matched_draw([1, 0, 3, 4])
    assert shifted_support(src, train, x, np.arange(400), cutoff) is None
    assert shifted_support(src, train, x.assign(trend=1.0), ids, cutoff) is None
