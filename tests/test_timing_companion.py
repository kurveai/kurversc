"""Timing readouts must preserve row selection and respect injected learners."""

from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest
from kurversc import timed_history as th, recovery_search as rs


class Learner:
    name = "recording"

    def __init__(self, value):
        self.value = value
        self.calls = []

    def fit(self, x, y, *, kind, categorical, seed):
        assert kind == "classification" and seed == 7 and categorical == [0]
        assert x.a.tolist() == [1, 3] and y.tolist() == [1, 0]
        self.calls.append(list(x))

        def apply(q):
            assert q.a.tolist() == [4, 5]
            return np.full(len(q), self.value)

        return apply


@pytest.fixture
def case():
    task = NS(
        entity_col="id",
        time_col="date",
        target_col="y",
        label_available_at="released",
        definition=NS(kind="classification"),
    )
    graph = NS(
        positions={"latest": np.array([1, 3]), "pool": np.arange(4)}, categorical=["a"]
    )
    x = pd.DataFrame({"a": np.arange(6), "unused": 0})
    phase = NS(
        graph=graph,
        x=x,
        train=pd.DataFrame({"y": [0, 1, 1, 0]}),
        source=NS(task=task),
        learner=Learner(0.25),
        threads=1,
        groups={"all": ["a"]},
    )
    frames = {n: pd.DataFrame({n: np.arange(6)}) for n in ("tempo", "wait", "linked")}
    return phase, frames, th.TimingPlan("latest", ("a",), dict.fromkeys(frames), 7)


def test_single_fit_uses_requested_support_and_preserves_existing_ensemble(case):
    phase, frames, recipe = case
    model = Learner(0.75)
    phase.learner.regularized_adapter = lambda: model
    p, receipt = th.predict_companion(phase, frames, plan=recipe)
    assert not phase.learner.calls and model.calls == [["a", "linked", "wait", "tempo"]]
    np.testing.assert_allclose(p, 0.75)
    specs = {"m": rs.Candidate("all", "latest")}
    out, audit = th.predict(phase, specs, {"m": 1.0}, frames, plan=recipe)
    np.testing.assert_allclose(out, 0.5)
    assert phase.learner.calls == [["a", "linked", "wait"]]
    assert audit["timing_companion"]["positions_sha256"] == receipt["positions_sha256"]


def test_plain_adapter_and_mixed_windows(case):
    phase, frames, recipe = case
    specs = {s: rs.Candidate("all", s) for s in phase.graph.positions}
    assert th.nominate(phase.source.task, specs, phase.groups, phase.learner) is None
    with pytest.raises(ValueError, match="shared context"):
        th.predict(phase, specs, dict.fromkeys(specs, 0.5), frames, plan=recipe)
    p, audit = th.predict_companion(phase, frames, plan=recipe)
    np.testing.assert_allclose(p, 0.25)
    assert audit["rows"] == 2 and len(phase.learner.calls) == 1


@pytest.mark.parametrize("key", ["id", "date", "y", "released"])
def test_key_leakage(case, key):
    phase, frames, recipe = case
    with pytest.raises(ValueError, match="Key or target"):
        th.predict_companion(phase, frames, plan=replace(recipe, columns=(key,)))
    frames["wait"][key] = 0
    with pytest.raises(ValueError, match="Key or target"):
        th.predict_companion(phase, frames, plan=recipe)
    assert not phase.learner.calls


@pytest.mark.parametrize("bad", [[1, 4], [3, 1], [0, 0], [-1, 0], [0.1, 0.2]])
def test_invalid_support(case, bad):
    phase, frames, recipe = case
    phase.graph.positions["latest"] = np.array(bad)
    with pytest.raises(ValueError, match="training support"):
        th.predict_companion(phase, frames, plan=recipe)


def test_skip_bounded_or_unaligned(case):
    phase, frames, recipe = case
    phase.learner.bounded_context = True
    with pytest.raises(ValueError, match="classification support"):
        th.predict_companion(phase, frames, plan=recipe)
    phase.learner.bounded_context = False
    frames["wait"] = frames["wait"].iloc[::-1]
    with pytest.raises(ValueError, match="align"):
        th.predict_companion(phase, frames, plan=recipe)
    assert not phase.learner.calls
