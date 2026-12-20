"""Check that every supervised stage uses the requested backend."""

from dataclasses import replace
import sys
import numpy as np
import pandas as pd
import pytest

from kurversc import TaskContext, median_challenger, submission
from kurversc.ordered_regression import OrderedTargetRegressor
from test_protocol_context_20261020 import splits, definition


class BinaryAdapter:
    name = "plain"
    bounded_context = True

    def __init__(self):
        self.calls = []

    def fit(self, x, y, *, kind, categorical, seed):
        assert len(y) == len(x) <= 4000
        self.calls.append((kind, len(y), seed))
        if kind == "regression":
            return lambda batch: np.zeros(len(batch))
        p = float(np.mean(y))
        return lambda batch: np.full(len(batch), p)


def test_crossings_are_projected_per_query():
    class Crossing(BinaryAdapter):
        def fit(self, x, y, **kw):
            p = 1 - y.mean()

            def predict(batch):
                assert len(batch) <= 128
                return np.full(len(batch), p)

            return predict

    x = pd.DataFrame({"a": np.arange(100)})
    model = OrderedTargetRegressor(learner=Crossing(), bins=100).fit(x, x.a)
    q = pd.concat([x, x, x])
    masses = model.predict_distribution(q)
    assert masses.shape == (300, 4)
    np.testing.assert_allclose(masses, np.tile([0.5, 0, 0, 0.5], (300, 1)))


@pytest.mark.parametrize("family", ["bounded", "zero_aware"])
def test_point_only_adapter_owns_every_component(family, monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)
    x = pd.DataFrame({"feature": np.arange(120)})
    y = (
        np.repeat([0.0, 0.25, 1.0], 40)
        if family == "bounded"
        else np.r_[np.zeros(40), np.arange(1, 81)]
    )
    a = BinaryAdapter()
    m = median_challenger.fit(x, y, categorical=[], learner=a, seed=13, expected=family)
    assert len(a.calls) == (2 if family == "bounded" else 4)
    assert all(kind == "classification" and seed == 13 for kind, _, seed in a.calls)
    if family == "zero_aware":
        assert [n for _, n, _ in a.calls] == [120, 80, 80, 80]
    prediction = m.predict(x)
    assert prediction.shape == (120,) and np.isfinite(prediction).all()
    np.testing.assert_equal(m.predict(x.iloc[:2]), prediction[:2])


def regression_bundle(root):
    inner, outer = splits()
    ids = np.arange(360)
    for k, t in inner.db_state.table_dict.items():
        inner.db_state.table_dict[k] = replace(t, cutoff_boundary="strict")
    rng = np.random.default_rng(17)
    x = rng.normal(size=(len(ids), 8))
    labels = np.select([x[:, 0] < -0.4, x[:, 0] > 0.4], [0.0, 1.0], default=0.25)
    inner.db_state.table_dict["actors"].df = pd.DataFrame(
        x, columns=list("abcdefgh")
    ).assign(id=ids)
    inner.train_table.df = pd.DataFrame(
        dict(actor=ids, when=pd.Timestamp("2020-01-01"), answer=labels)
    )
    outer.val_table.df = inner.train_table.df.assign(when=pd.Timestamp("2020-03-01"))
    outer.eval_table.df = outer.val_table.df.drop(columns="answer").assign(
        when=pd.Timestamp("2020-04-01")
    )
    return TaskContext.from_protocol_splits(
        task=replace(definition(), kind="regression"),
        inner_split=inner,
        outer_split=outer,
        dataset_name="anonymous",
    ).export(root / "src")


def test_end_to_end_portable_search(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)
    learner = BinaryAdapter()
    receipt = submission.run_bundle(
        regression_bundle(tmp_path),
        tmp_path / "out",
        model_backend=learner,
        portable=True,
        threads=1,
        memory="1GiB",
    )
    assert receipt["profile"] == "kurversc-0.3.0-portable"
    assert receipt["heldout_targets_used"] is False
    assert "bounded" in receipt["stages"]["adaptive"]["screen"]
    assert any(kind == "classification" for kind, _, _ in learner.calls)
    assert receipt["stages"]["learner"] == "plain"
    assert len(pd.read_parquet(tmp_path / "out/predictions.parquet")) == 360


def test_cli_uses_requested_adapter_and_options(monkeypatch):
    captured = []
    monkeypatch.setattr(submission, "run_bundle", lambda *a, **kw: captured.append(kw))
    args = [
        "--portable",
        "--context",
        "x",
        "--output",
        "y",
        "--model-backend",
        "tabpfn_v3_5",
        "--device",
        "mps",
        "--estimators",
        "1",
        "--model-path",
        "weights.safetensors",
    ]
    submission.main(args)
    a = captured[0]["model_backend"]
    assert captured[0]["portable"]
    assert (a.name, a.device, a.estimators, a.model_path) == (
        "tabpfn_v3_5",
        "mps",
        1,
        "weights.safetensors",
    )
    with pytest.raises(SystemExit):
        submission.main(args + ["--model-backend", "sklearn"])


def test_unsuitable_binary_predictions_fail_closed():
    class Invalid(BinaryAdapter):
        def fit(self, x, y, **kwargs):
            return lambda batch: np.full(len(batch), 1.2)

    x = pd.DataFrame({"v": np.arange(90)})
    y = np.repeat([0.0, 0.2, 1.0], 30)
    model = median_challenger.fit(x, y, categorical=[], learner=Invalid())
    with pytest.raises(ValueError, match="probabilities"):
        model.predict(x)


def test_no_fallback_to_a_different_learner():
    from kurversc.learners import UnsupportedObjective

    class RegressionOnly(BinaryAdapter):
        objectives = {"regression"}

    a = RegressionOnly()
    x = pd.DataFrame({"v": np.arange(90)})
    y = np.repeat([0.0, 0.2, 1.0], 30)
    assert median_challenger.proposal(y, learner=a) is None
    with pytest.raises(UnsupportedObjective):
        OrderedTargetRegressor(learner=a).fit(x, y)
    assert not a.calls


def test_pure_binary_zero_mass_and_constant_positive_amount():
    x = pd.DataFrame({"v": np.arange(90)})
    for nonzero in [30, 60]:
        a = BinaryAdapter()
        y = np.where(x.v < nonzero, 4.0, 0.0)
        m = median_challenger.fit(x, y, categorical=[], learner=a)
        assert len(a.calls) == 1
        np.testing.assert_array_equal(m.predict(x), np.full(len(x), np.median(y)))
