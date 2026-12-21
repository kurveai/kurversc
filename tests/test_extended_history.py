from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kurversc import extended_history as eh, timed_history as th, learners


class Adapter:
    name = "portable"

    def __init__(self):
        self.rows = []

    def fit(self, x, y, *, kind, categorical, seed):
        assert list(x) == ["f"] and len(y) == len(x)
        self.rows.append(x.f.to_list())
        return lambda q: np.full(len(q), 0.25)


@pytest.fixture
def data():
    t = NS(
        entity_col="id",
        target_col="label",
        time_col="date",
        definition=NS(kind="classification"),
    )
    tr = pd.DataFrame({"date": np.repeat(np.arange(6), 2), "label": [0, 1] * 6})
    return t, tr, pd.DataFrame({"f": np.arange(15)})


def test_no_query_rows_and_no_duplicate_work(data):
    t, tr, x = data
    model = Adapter()
    recipe = eh.plan(t, tr, ["f"], model, base_rows=3)
    assert not recipe.regularized
    pred, report = eh.predict(t, x, tr, recipe, model)
    assert model.rows == [list(range(6, 12)), list(range(12))]
    np.testing.assert_allclose(pred, [0.25] * 3)
    assert len(report) == 2
    pool = np.arange(len(tr))
    _, report = eh.predict(
        t, x, tr, recipe, model, positions={"middle": pool, "pool": pool}
    )
    assert len(report) == 1


def test_optional_adapter_and_abstention(data):
    t, tr, x = data
    model = Adapter()
    assert eh.plan(t, tr, ["f"], model) is None
    other = Adapter()
    model.regularized_adapter = lambda: other
    recipe = eh.plan(t, tr, ["f"], model, base_rows=3)
    assert recipe.regularized
    eh.predict(t, x, tr, recipe, model)
    assert model.rows == other.rows
    model.bounded_context = True
    assert eh.plan(t, tr, ["f"], model, base_rows=3) is None
    with pytest.raises(learners.UnsupportedObjective):
        eh.predict(t, x, tr, recipe, model)


@pytest.mark.parametrize("bad", ["label", "id", "date", "absent"])
def test_protected_columns(data, bad):
    t, tr, x = data
    for c in ("label", "id", "date"):
        x[c] = 1
    with pytest.raises(ValueError, match="non-structural"):
        eh.predict(t, x, tr, eh.HistoryPlan((bad,), 12, 2, False), Adapter())


@pytest.mark.parametrize("ids", [[0, 12], [-1, 0], [1, 1], [2, 0], [0.5], []])
def test_support_must_be_sorted_unique_train_positions(data, ids):
    t, tr, x = data
    with pytest.raises(ValueError, match="training support"):
        eh.predict(
            t,
            x,
            tr,
            eh.HistoryPlan(("f",), 12, 2, False),
            Adapter(),
            positions={"middle": ids, "pool": ids},
        )


def test_timing_requires_matching_native_contexts(data):
    t, _, _ = data
    specs = {s: NS(support="recent", view=s, estimator="native") for s in "ab"}
    groups = {"a": ["u", "v"], "b": ["v", "w"]}
    assert th.nominate(t, specs, groups, Adapter()) == ("recent", ("u", "v", "w"))
    specs["a"].support = "all"
    assert th.nominate(t, specs, groups, Adapter()) is None
    specs["a"].support = "recent"
    specs["a"].estimator = "other"
    assert th.nominate(t, specs, groups, Adapter()) is None


def test_families_preserve_clock_plans(monkeypatch):
    seen = []

    def frames(graph, mode, *, frozen, max_paths):
        seen.append((mode, frozen))
        yield {"feature": mode}, pd.DataFrame({mode: [1, 2]})

    monkeypatch.setattr(th.request_families, "request_frames", frames)
    meta, x = th.blocks(None)
    assert set(x) == {"wait", "tempo"}
    assert th.blocks(None, frozen=meta)[0] == meta
    assert seen[-1] == ("tempo", meta["tempo"])
    with pytest.raises(ValueError, match="Changed"):
        th.blocks(None, linked=True, frozen=meta)
