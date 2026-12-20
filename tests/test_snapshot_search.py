"""Context selection depends on mature cohorts and calibration entities only."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, roc_auc_score
from kurversc import fast_search, fast_selection
from kurversc.snapshot_search import Search
from kurversc.task_source import ContextTaskSource


def src(kind):
    t = SimpleNamespace(
        time_col="origin",
        target_col="response",
        entity_col="key",
        timedelta=pd.Timedelta("1D"),
        label_available_at=None,
        definition=SimpleNamespace(kind=kind),
    )
    result = SimpleNamespace(
        task=t,
        metric=roc_auc_score if kind == "classification" else mean_absolute_error,
    )
    result.mature_labels = lambda frame, when: ContextTaskSource.mature_labels(
        result, frame, when
    )
    return result


class Recorder:
    name = "recorder"

    def __init__(self):
        self.samples = []

    def fit(self, x, y, *, kind, categorical, seed):
        assert list(x) == ["feature"] and not categorical
        assert y.index.equals(x.index) and x.index.equals(pd.RangeIndex(len(x)))
        self.samples.append((x.feature.to_numpy(), seed))
        return lambda q: np.full(len(q), y.mean())


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_budget_and_reuse(kind):
    tr = pd.DataFrame(
        dict(
            origin=pd.date_range("2010", periods=4).repeat(8),
            response=np.arange(32) % 2,
        )
    )
    x = pd.DataFrame(dict(feature=np.r_[np.arange(32), np.full(5, 1000)]))
    learner = Recorder()
    plan = Search()
    args = (
        src(kind),
        x,
        tr,
        np.arange(32),
        "2011",
        ["feature"],
        learner,
        fast_search.Budget(32, query_batch=2, seed=9),
    )
    p, a = plan.predictions(*args)
    assert set(p) == {"full", "random", "newer", "older", "similar", "separate"}
    assert len(learner.samples) == len({tuple(i) for i, _ in learner.samples}) <= 5
    assert all(
        len(i) <= 32 and np.max(i) < 32 and seed == 9 for i, seed in learner.samples
    )
    assert a["full"]["rows"] == 32 and a["full"]["queries"] == 5
    refit = Recorder()
    again, _ = plan.predictions(*args[:-2], refit, args[-1], selected="separate")
    assert set(again) == {"separate"} and len(refit.samples) == 2
    np.testing.assert_array_equal(again["separate"], p["separate"])
    with pytest.raises(ValueError, match="budget"):
        plan.predictions(*args[:-1], fast_search.Budget(16))
    with pytest.raises(ValueError, match="Keys"):
        plan.predictions(*args[:5], ["key"], *args[6:])


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_unseen_entity_labels_never_affect_nomination(kind):
    ev = pd.DataFrame(dict(key=np.arange(600) // 2, response=np.arange(600) % 2))
    y = ev.response.to_numpy().copy()
    cal = fast_selection.calibration_mask(ev.key)
    ref = np.full(len(y), 0.5)
    arms = {"good": y, "bad": 1 - y}
    plan = Search()
    before = plan.nominate(src(kind), ev, ref, arms)
    assert before[0] == "good"
    ev.loc[~cal, "response"] = 1 - ev.loc[~cal, "response"]
    assert plan.nominate(src(kind), ev, ref, arms) == before
    assert plan.nominate(src(kind), ev, ref, {"equal": ref})[0] is None
