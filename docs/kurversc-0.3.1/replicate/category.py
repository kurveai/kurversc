"""Multiclass entity forecasting with KurveRSC's native API and supplied task clocks."""

import copy
import hashlib
import json
import time
from pathlib import Path

import kurversc
import numpy as np
import pandas as pd
from relarena.dataset import drop_noncanonical_columns
from relbench.base import TaskType
from relbench.tasks import get_task
from setup_run import counts, q, save

start = time.monotonic()
k = "rel-arxiv/author-category"
ds, name = k.split("/")
j = q / "jobs" / k
dest = j / "run"
dest.mkdir(parents=True, exist_ok=True)
if (dest / "native-results.json").exists():
    raise FileExistsError(k)
t = get_task(ds, name, download=False)
assert t.task_type == TaskType.MULTICLASS_CLASSIFICATION
td = Path(t.cache_dir)
id, ts, y = t.entity_col, t.time_col, t.target_col
train, val = [pd.read_parquet(td / (s + ".parquet")) for s in ["train", "val"]]
query = pd.read_parquet(td / "test.parquet", columns=[id, ts])
assert (
    train[ts].max() + t.timedelta <= val[ts].min()
    and val[ts].max() + t.timedelta <= query[ts].min()
)
assert (len(train), len(val), len(query)) == counts[k]
assert y not in query
meta = dict(
    dataset=ds,
    name=name,
    kind="multiclass",
    rows=counts[k],
    entity=id,
    time=ts,
    target=y,
    source=str(td),
)
save(j / "prepared.json", json.dumps(meta, indent=2))
db = drop_noncanonical_columns(t.dataset.get_db(), ds)
# Explicit original entity clocks prevent autocomplete's next-day grouping.
schema = copy.copy(t)
schema.task_type = TaskType.BINARY_CLASSIFICATION
p = kurversc.relbench_problem_from_objects(
    schema,
    db,
    train,
    val,
    dataset_name=ds,
    task_name=name,
    include_target_history=False,
    sample_rows=10000,
    search_training_frames=3,
    schema_depth=2,
)
assert p.label_node.timestamp == ts
config = dict(
    model_backend="catboost",
    max_depth=2,
    sample_rows=10000,
    feature_family_stages=[("base",)],
    target_history_options=[False],
    search_training_frames=3,
    full_training_frames=None,
    rerank_top_k=0,
    model_params=dict(iterations=100, thread_count=2),
    random_state=42,
)
config["final_model_params"] = dict(
    config["model_params"], classes_count=int(t.num_classes)
)
limits = dict(duckdb_memory_limit="4GiB", duckdb_max_temp_directory_size="20GiB")
result = kurversc.fit(
    p.parent_node,
    p.label_node,
    tables=p.tables,
    relationships=p.relationships,
    task="multiclass_classification",
    class_labels=tuple(range(t.num_classes)),
    **limits,
    **config,
)
pred = kurversc.predict(
    result,
    p.parent_node,
    query,
    tables=p.tables,
    relationships=p.relationships,
    label_key=id,
    label_timestamp=ts,
    **limits,
)
assert pred[[id, ts]].equals(query.reset_index(drop=True))
labels = np.array(result.fitted_model.target_classes)
probs = pred[["prediction_" + str(i) for i in range(len(labels))]].to_numpy()
assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1)
f = dest / "predictions.parquet"
query.assign(prediction=labels[probs.argmax(axis=1)]).to_parquet(f, index=False)
save(
    dest / "native-results.json",
    json.dumps(
        dict(
            status="completed",
            profile="0.3.1 native multiclass forecast",
            elapsed_seconds=time.monotonic() - start,
            heldout_targets_used=False,
            test_score=None,
            predictions_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            params=config,
        ),
        indent=2,
    ),
)
