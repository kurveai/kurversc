"""Repeat one forecast at its recorded budget with RelArena as caller and scorer."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from relarena.runner import run_system_experiment
from relbench.tasks import get_task
from setup_run import counts, q, rows
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from resample import bootstrap
from resources import with_budget


def main(k):
    row = rows[k]
    assert row["protocol"] in {"inherited", "transfer"}
    ds, name = k.split("/")
    out = q / "forecasts" / k
    out.mkdir(parents=True, exist_ok=False)
    os.environ["KURVERSC_AUDIT_DIR"] = str(out)
    system = with_budget(
        row["duckdb_memory"],
        int(row["threads"]),
        int(row["request_batch"]),
        row["peer_date_partition"] == "always",
    )
    run = run_system_experiment(system, ds, name, seed=0, download=False)
    [path] = out.glob("*/portable-results.json")
    audit = json.loads(path.read_text())
    assert audit["status"] == "completed" and audit["heldout_targets_used"] is False
    f = path.with_name("predictions.parquet")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == audit["predictions_sha256"]
    for phase in ("inner", "outer"):
        fits = audit["timings"][phase + "_fits"]
        assert fits and {item["learner"] for item in fits} == {"catboost"}
    task = get_task(ds, name, download=False)
    test = pd.read_parquet(Path(task.cache_dir) / "test.parquet")
    keys = [task.entity_col, task.time_col]
    output = pd.read_parquet(f)
    assert task.target_col not in output
    assert len(output) == len(test) == counts[k][-1]
    assert not output.duplicated(keys).any() and not test.duplicated(keys).any()
    p = (
        output.set_index(keys)
        .prediction.reindex(pd.MultiIndex.from_frame(test[keys]))
        .to_numpy(dtype=float)
    )
    np.testing.assert_array_equal(p, run.result.test_pred)
    y = test[task.target_col].to_numpy(dtype=float)
    metric = row["metric"]
    score = mean_absolute_error(y, p) if metric == "MAE" else roc_auc_score(y, p)
    assert abs(score - run.result.test_score) < 1e-10
    results = {metric: float(score) * (100 if metric == "AUROC" else 1)}
    if metric == "MAE":
        results["R²"] = float(r2_score(y, p))
    if row["protocol"] == "transfer":
        assert test[task.entity_col].is_unique
        results["intervals"] = bootstrap(y, p, metric)
    results["selected"] = audit["stages"]["chosen"]
    results["prediction_sha256"] = audit["predictions_sha256"]
    results["system_seconds"] = run.result.time_total
    (out / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    print(k, results)


if __name__ == "__main__":
    main(sys.argv[1])
