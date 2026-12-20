from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from kurversc import extended_history, sampled_history


@pytest.mark.parametrize("rare", [0, 1])
def test_class_sampling_and_prior(rare):
    y = np.array([rare] * 18 + [1 - rare] * 120)
    ids, adjustment = sampled_history.sample(y, limit=53, seed=17)
    assert len(ids) == 50 and np.all(np.diff(ids) > 0)
    assert (y[ids] == rare).sum() == 10
    assert expit(logit(y[ids].mean()) + adjustment) == pytest.approx(y.mean())
    again, _ = sampled_history.sample(y, limit=53, seed=17)
    np.testing.assert_array_equal(ids, again)
    full, _ = sampled_history.sample(y, limit=250000, seed=17)
    assert (y[full] == rare).sum() == 18


def test_ineligible_samples():
    for y in ([0, 1] * 100, [1] * 10, [0, 0, 0, 0, 1], []):
        assert sampled_history.sample(y, limit=10, seed=0) is None
    for y in ([0, np.nan], [1, 2], [[0], [1]]):
        with pytest.raises(ValueError):
            sampled_history.sample(y, limit=10, seed=0)
    for limit in (4, 250001, 10.5):
        with pytest.raises(ValueError):
            sampled_history.sample([1, 0], limit=limit, seed=0)


class Adapter:
    name = "test"

    def __init__(self, calls, regular=False):
        self.calls = calls
        self.regular = regular

    def regularized_adapter(self):
        return Adapter(self.calls, True)

    def fit(self, x, y, *, categorical, seed, kind):
        assert kind == "classification" and list(x) == ["value"]
        assert x.value.max() < 100 and len(x) == len(y)
        self.calls.append((self.regular, len(y)))
        return lambda q: np.full(len(q), 0.5 if self.regular else y.mean())


def test_history_uses_only_eligible_rows_and_selected_adapter():
    task = SimpleNamespace(
        entity_col="id",
        time_col="date",
        target_col="y",
        definition=SimpleNamespace(kind="classification"),
    )
    source = SimpleNamespace(
        task=task, mature_labels=lambda table, date: table[table.date < date]
    )
    tr = pd.DataFrame({"date": np.repeat(np.arange(5), 20), "y": [1] + [0] * 99})
    x = pd.DataFrame({"value": np.arange(108)})
    recipe = extended_history.HistoryPlan(("value",), 100, 3, True)
    calls = []
    model = Adapter(calls)
    model.bounded_context = True
    assert sampled_history.predict(source, x, tr, recipe, model, as_of=5) is None
    model.bounded_context = False
    with pytest.raises(ValueError, match="released"):
        sampled_history.predict(source, x, tr, recipe, model, as_of=4)
    assert not calls
    p, receipt = sampled_history.predict(source, x, tr, recipe, model, as_of=5)
    assert calls[-1] == (False, 5)
    assert all(regular for regular, _ in calls[:-1])
    np.testing.assert_allclose(p, 0.255)
    assert receipt["sampled"]["queries"] == 8


@pytest.mark.parametrize("middle,windows", [(2, 2), (5, 1)])
def test_paired_forecasts_match_two_independent_calls(middle, windows):
    task = SimpleNamespace(
        entity_col="id",
        time_col="date",
        target_col="y",
        definition=SimpleNamespace(kind="classification"),
    )
    source = SimpleNamespace(
        task=task, mature_labels=lambda table, date: table[table.date < date]
    )
    data = pd.DataFrame({"date": np.repeat(np.arange(5), 20), "y": [0] * 99 + [1]})
    x = pd.DataFrame({"value": np.arange(108)})
    recipe = extended_history.HistoryPlan(("value",), 100, middle, True)
    calls = []
    model = Adapter(calls)
    sample, _ = sampled_history.predict(source, x, data, recipe, model, as_of=5)
    control, _ = extended_history.predict(task, x, data, recipe, model)
    assert len(calls) == 3 * windows + 1
    calls.clear()
    a, b = sampled_history.compare(source, x, data, recipe, model, as_of=5)
    np.testing.assert_array_equal(a, control)
    np.testing.assert_array_equal(b, sample)
    assert len(calls) == 2 * windows + 1
    assert sum(regular for regular, _ in calls) == windows
