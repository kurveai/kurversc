"""Exercise the public API and the real isolated worker on small masked inputs."""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

import kurversc

example = Path(__file__).resolve().parents[1] / "examples" / "inductive_forecast.py"
example_context = run_path(str(example))["example_context"]


@pytest.mark.parametrize(
    "kind, learner", [("classification", "catboost"), ("regression", "sklearn")]
)
def test_inductive_task_uses_one_backend_and_respects_request_order(
    kind, learner, tmp_path, monkeypatch
):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    audit = tmp_path / "audit"
    audit.mkdir()
    monkeypatch.setenv("KURVERSC_SCRATCH_DIR", str(scratch))
    monkeypatch.setenv("KURVERSC_AUDIT_DIR", str(audit))
    monkeypatch.setenv("KURVERSC_MODEL_BACKEND", "untrusted")
    context = example_context(kind)
    options = dict(model_backend=learner, threads=1, memory="1GiB", time_limit=180)
    full = kurversc.run_inductive_task(context, **options)
    assert full.shape == (80,) and np.isfinite(full).all()
    if kind == "classification":
        assert ((0 <= full) & (full <= 1)).all()
    assert not list(scratch.iterdir())
    [receipt] = audit.glob("*/portable-results.json")
    data = json.loads(receipt.read_text())
    assert data["profile"] == "inductive-v9" and data["heldout_targets_used"] is False
    assert data["stages"]["learner_binding"]["requested"] == {
        "kind": "builtin",
        "spec": learner,
    }
    for phase in ("inner", "outer"):
        assert {fit["learner"] for fit in data["timings"][phase + "_fits"]} == {learner}
    subset = kurversc.run_inductive_task(example_context(kind, count=9), **options)
    np.testing.assert_allclose(full[:9], subset, atol=1e-9, rtol=0)
    assert not list(scratch.iterdir())


def test_inductive_task_rejects_invalid_configuration():
    context = example_context()
    with pytest.raises(TimeoutError):
        kurversc.run_inductive_task(context, time_limit=0)
    with pytest.raises(ValueError, match="seed"):
        kurversc.run_inductive_task(context, seed=4)
    with pytest.raises(ValueError, match="learner"):
        kurversc.run_inductive_task(context, model_backend="")
    with pytest.raises(ValueError, match="threads"):
        kurversc.run_inductive_task(context, threads=0)
    context.database.table_dict[context.task.entity_table].cutoff_boundary = "inclusive"
    with pytest.raises(ValueError, match="strict"):
        kurversc.prepare_inductive_context(context)


def test_worker_cli_is_in_the_distribution():
    result = subprocess.run(
        [sys.executable, "-m", "kurversc.inductive", "--help"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert "--model-backend" in result.stdout
