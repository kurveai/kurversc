"""Coverage of the packaged history entry point and its masked-input checks."""

import json
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from kurversc import fast, history_evidence, history_worker, submission
from kurversc.recovery_context import Budget
from test_portable_policy import BinaryAdapter, regression_bundle


def test_regression_without_binary_history_preserves_primary(tmp_path):
    history = tmp_path / "validation"
    history.mkdir()
    out = tmp_path / "output"
    record = submission.run_bundle(
        regression_bundle(tmp_path),
        out,
        model_backend=BinaryAdapter(),
        portable=True,
        portable_challengers=True,
        history_dir=history,
    )
    support = json.loads((out / "support.json").read_text())
    assert support["arm"] == "reference"
    assert support["reason"] == "outside_binary_scope"
    assert record["predictions_sha256"] == support["base_prediction_sha256"]
    assert record["heldout_targets_used"] is False


def test_short_history_abstains_and_checks_context(tmp_path):
    src = NS(
        task=NS(definition=NS(kind="classification")),
        manifest={"outer_cutoff": "2025-06-01"},
        identity_digest="synthetic",
    )
    meta = dict(
        budget=asdict(Budget()), backend="sklearn", context="synthetic", periods=[]
    )
    file = tmp_path / "synthetic.json"
    file.write_text(json.dumps(meta))
    choice, info = history_worker.choose(src, "sklearn", Budget(), tmp_path)
    assert choice is None and info["reason"] == "insufficient_history"
    with pytest.raises(ValueError, match="learner"):
        history_worker.choose(src, "other", Budget(), tmp_path)
    with pytest.raises(ValueError, match="budget"):
        history_worker.choose(src, "sklearn", Budget(seed=9), tmp_path)
    file.write_text(json.dumps(dict(meta, context="different")))
    with pytest.raises(ValueError, match="context"):
        history_worker.choose(src, "sklearn", Budget(), tmp_path)


def test_forecasts_must_be_mature_and_unchanged(tmp_path):
    src = NS(manifest={"outer_cutoff": "2025-06-01"})
    file = tmp_path / "past.parquet"
    file.write_bytes(b"original")
    block = dict(file=file.name, digest=fast.digest(file), available="2025-06-01")
    history_evidence.require_mature(src, block)
    assert history_evidence.history_file(tmp_path, block) == file.resolve()
    with pytest.raises(ValueError, match="unavailable"):
        history_evidence.require_mature(src, dict(block, available="2025-06-02"))
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        history_evidence.history_file(tmp_path, block)


def test_no_implicit_history_or_incompatible_policy(tmp_path):
    assert history_evidence.sampled(None, None, None, None) is False
    with pytest.raises(ValueError, match="portable-challengers"):
        submission.run_bundle(tmp_path, tmp_path / "out", history_dir=tmp_path)


def test_missing_engine_modules_are_actionable(monkeypatch):
    monkeypatch.setattr(submission, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="base_reliability"):
        submission.require_engine()
