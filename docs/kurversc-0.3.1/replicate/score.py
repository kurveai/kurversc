"""Never import the learner here. Read held-out targets only after final predictions are frozen."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from setup_run import counts, q, save
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score


def score(k):
    assert k in counts
    job = q / "jobs" / k
    meta = json.loads((job / "prepared.json").read_text())
    run = job / "run"
    report = run / "portable-results.json"
    if not report.exists():
        report = run / "native-results.json"
    p = json.loads(report.read_text())
    assert (
        p["status"] == "completed"
        and p["heldout_targets_used"] is False
        and p["test_score"] is None
    )
    f = run / "predictions.parquet"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == p["predictions_sha256"]
    if k in counts:
        assert tuple(meta["rows"]) == counts[k], (meta["rows"], counts[k])
    cols = [meta["entity"], meta["time"]]
    pred = pd.read_parquet(f)
    assert meta["target"] not in pred.columns
    assert len(pred) == meta["rows"][2] and not pred.duplicated(cols).any()
    yhat = pred.prediction.to_numpy()
    assert np.isfinite(yhat).all()
    truth = pd.read_parquet(
        Path(meta["source"]) / "test.parquet", columns=cols + [meta["target"]]
    )
    for c in cols:
        a, b = pred[c].reset_index(drop=True), truth[c].reset_index(drop=True)
        if c == meta["time"]:
            a, b = (
                pd.to_datetime(x, utc=True).astype("datetime64[ns, UTC]")
                for x in [a, b]
            )
        pd.testing.assert_series_equal(a, b, check_dtype=False, check_exact=True)
    y = truth[meta["target"]].to_numpy()
    if meta["kind"] == "multiclass":
        scores = {"Accuracy": accuracy_score(y, yhat) * 100}
    elif meta["kind"] == "classification":
        if not truth[meta["target"]].isin([0, 1]).all():
            y = (
                truth[meta["target"]]
                .astype(str)
                .str.lower()
                .map({"f": 0, "t": 1, "false": 0, "true": 1, "0": 0, "1": 1})
                .astype(int)
                .to_numpy()
            )
        scores = {"AUROC": roc_auc_score(y, yhat) * 100}
    else:
        scores = {"R²": r2_score(y, yhat), "MAE": mean_absolute_error(y, yhat)}
    assert all(np.isfinite(list(scores.values())))
    record = dict(
        key=k,
        profile=p["profile"],
        test_rows=len(y),
        scores=scores,
        sha256=p["predictions_sha256"],
        seconds=p["elapsed_seconds"],
    )
    if meta["kind"] == "multiclass":
        record.update(
            predicted_classes=len(np.unique(yhat)), observed_classes=len(np.unique(y))
        )
    save(job / "scores.json", json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(record)


if __name__ == "__main__":
    score(*sys.argv[1:])
