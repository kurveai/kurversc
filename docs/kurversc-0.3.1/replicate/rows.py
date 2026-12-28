"""Reproduce the native one-hop autocomplete tests with the public split files."""

import gc
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import kurversc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from relbench.base import TaskType
from setup_run import auto, counts, q, save


def projected(ds, name):
    # Same root keys and schema as RelBench's get_modified_db, without
    # loading excluded free text or labels into the worker's database.
    from types import SimpleNamespace

    from relbench.base import Database, Table
    from relbench.datasets import get_dataset
    from relbench.tasks import task_registry

    kw = dict(task_registry[ds][name][2])
    kw.setdefault("remove_columns", [])
    t = SimpleNamespace(**kw, dataset=get_dataset(ds, download=False))
    excluded = {(t.entity_table, t.target_col), *t.remove_columns}
    tables = {}
    directory = Path(t.cache_dir).parents[1] / "db"
    for path in directory.glob("*.parquet"):
        schema = pq.read_schema(path)
        meta = {
            key: json.loads(schema.metadata[key.encode()])
            for key in ("pkey_col", "time_col", "fkey_col_to_pkey_table")
        }
        columns = [
            c
            for c in schema.names
            if (path.stem, c) not in excluded and not c.startswith("Unnamed:")
        ]
        frame = pq.read_table(path, columns=columns, use_threads=False).to_pandas()
        for col in frame.columns:
            if isinstance(frame[col].dtype, pd.StringDtype):
                frame[col] = frame[col].astype(object)
        if path.stem == t.entity_table:
            if meta["pkey_col"] is None:
                meta["pkey_col"] = "primary_key"
                frame["primary_key"] = np.arange(len(frame))
            t.entity_col = meta["pkey_col"]
            t.time_col = meta["time_col"]
        tables[path.stem] = Table(df=frame, **meta)
    db = Database(tables)
    t.dataset.validate_and_correct_db(db)
    return t, db


def run(k):
    assert k in auto
    if (q / "jobs" / k / "run" / "native-results.json").exists():
        raise FileExistsError(k)
    ds, name = k.split("/")
    j = q / "jobs" / k
    out = j / "run"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    t, db = projected(ds, name)
    td = Path(t.cache_dir)
    if not (td / "test.parquet").exists():
        td = q / "splits" / k
    assert (td / "test.parquet").exists()
    t.dataset.get_db.cache_clear()
    gc.collect()
    id, ts, y = t.entity_col, t.time_col, t.target_col
    train, val = [pd.read_parquet(td / (s + ".parquet")) for s in ["train", "val"]]
    keys = pd.read_parquet(td / "test.parquet", columns=[id, ts])
    assert train[ts].max() < val[ts].min() <= val[ts].max() < keys[ts].min()
    kind = {
        TaskType.MULTICLASS_CLASSIFICATION: "multiclass",
        TaskType.REGRESSION: "regression",
        TaskType.BINARY_CLASSIFICATION: "classification",
    }[t.task_type]
    info = dict(
        dataset=ds,
        name=name,
        kind=kind,
        rows=[len(train), len(val), len(keys)],
        entity=id,
        time=ts,
        target=y,
        source=str(td),
        prep=time.monotonic() - start,
    )
    print(info, flush=True)
    save(j / "prepared.json", json.dumps(info, indent=2))
    if kind == "multiclass":
        t.num_classes = int(train[y].max()) + 1
        assert set(train[y].unique()) == set(range(t.num_classes))
    root = db.table_dict[t.entity_table]
    assert y not in root.df and id == root.pkey_col and root.df[id].is_unique
    assert all(c not in db.table_dict[a].df for a, c in t.remove_columns)
    assert tuple(info["rows"]) == counts[k], (info["rows"], counts[k])
    original = Path(t.cache_dir).parent.parent / "db" / (t.entity_table + ".parquet")
    if json.loads(pq.read_schema(original).metadata[b"pkey_col"]) is None:
        # RelBench numbers rows AFTER applying the database boundary to train/val.
        # Restore their physical keys, preserving original test routing.
        ids = root.df.loc[root.df[ts] <= t.dataset.test_timestamp, id].to_numpy()
        for observed in [train, val]:
            observed[id] = ids[observed[id].to_numpy()]
        del ids, observed
    assert not train[id].isin(keys[id]).any() and not val[id].isin(keys[id]).any()
    for frame in [train, val, keys]:
        assert frame[id].min() >= 0 and frame[id].max() < len(root.df)
        assert np.all(
            root.df[ts].to_numpy()[frame[id].to_numpy(dtype="int64")]
            == frame[ts].to_numpy()
        )
    for tab in db.table_dict.values():
        if hasattr(tab, "removed_cols"):
            tab.removed_cols = None
    from relarena.dataset import drop_noncanonical_columns

    db = drop_noncanonical_columns(db, ds)
    root = db.table_dict[t.entity_table]
    db.exclude_structural_aliases = True
    # The query row itself is observed at request time with its target removed.
    # Only direct relations, no return to the root. Other tables use strict time.
    # Coarsen requests to the START of a block so relational evidence can only go backwards.
    root.time_col = None
    root.df = root.df.drop(columns=[ts])
    clock = "__observation_cutoff"
    for frame, blocks in [(train, 15), (val, 4), (keys.copy(), None)]:
        if y in frame:
            values = np.sort(frame[ts].unique())
            cutoffs = np.array(
                [x[0] for x in np.array_split(values, min(len(values), blocks))]
            )
            frame[clock] = cutoffs[
                np.searchsorted(cutoffs, frame[ts].to_numpy(), side="right") - 1
            ]
        else:
            # The evidence cutoff for a masked request is independent of the other queries.
            origin = pd.Timestamp(t.dataset.test_timestamp)
            assert (frame[ts] >= origin).all()
            step = pd.Timedelta("90D")
            frame[clock] = origin + ((frame[ts] - origin) // step) * step
        assert (frame[clock] <= frame[ts]).all()
        if y not in frame:
            requests = frame[[id, clock]].copy()
    del frame
    train = train[[id, clock, y]].copy()
    val = val[[id, clock, y]].copy()
    for frame in [train, val]:
        if kind == "classification":
            if not frame[y].isin([0, 1]).all():
                frame[y] = (
                    frame[y]
                    .astype(str)
                    .str.lower()
                    .map({"f": 0, "t": 1, "false": 0, "true": 1, "0": 0, "1": 1})
                )
            frame[y] = frame[y].astype(int)

    def bounded(frame, cap):
        if len(frame) <= cap:
            return frame
        return frame.sample(n=cap, random_state=42).sort_index().reset_index(drop=True)

    train = bounded(train, 20000 if kind == "multiclass" else 1000000)
    val = bounded(val, 5000 if kind == "multiclass" else 200000)
    info["fit_rows"] = [len(train), len(val)]
    save(j / "prepared.json", json.dumps(info, indent=2))
    gc.collect()
    t.time_col = clock
    p = kurversc.relbench_problem_from_objects(
        t,
        db,
        train,
        val,
        dataset_name=ds,
        task_name=name,
        include_target_history=False,
        sample_rows=10000,
        search_training_frames=3,
        schema_depth=1,
        max_base_table_occurrences=1,
    )
    label = replace(p.label_node, timestamp=clock)
    assert not any(t.entity_table in x.path_base_tables[1:] for x in p.tables)
    classes = tuple(range(t.num_classes)) if kind == "multiclass" else None
    params = dict(
        model_backend="catboost",
        max_depth=1,
        sample_rows=10000,
        feature_family_stages=[("base",)],
        target_history_options=[False],
        search_training_frames=3,
        full_training_frames=None,
        rerank_top_k=0,
        model_params=dict(iterations=100, thread_count=2),
        random_state=42,
    )
    if kind == "multiclass":
        params.update(
            model_params=dict(
                iterations=40,
                depth=4,
                thread_count=2,
                border_count=32,
                max_ctr_complexity=1,
                simple_ctr=["Counter"],
                counter_calc_method="SkipTest",
                boosting_type="Plain",
            )
        )
        params["final_model_params"] = dict(
            params["model_params"], classes_count=len(classes)
        )
    import tempfile

    import duckdb

    with (
        tempfile.TemporaryDirectory(dir=q) as tmp,
        duckdb.connect(
            ":memory:",
            config=dict(
                threads=2,
                memory_limit="5GiB",
                temp_directory=tmp,
                max_temp_directory_size="48GiB",
            ),
        ) as con,
    ):
        limits = dict(connection=con)
        res = kurversc.fit(
            p.parent_node,
            label,
            tables=p.tables,
            relationships=p.relationships,
            task="multiclass_classification" if kind == "multiclass" else kind,
            class_labels=classes,
            **limits,
            **params,
        )
        pred = kurversc.predict(
            res,
            p.parent_node,
            requests,
            tables=p.tables,
            relationships=p.relationships,
            label_key=id,
            label_timestamp=clock,
            **limits,
        )
    assert pred[list(requests)].equals(requests.reset_index(drop=True))
    if kind == "multiclass":
        labels = np.array(res.fitted_model.target_classes)
        probs = pred[["prediction_" + str(i) for i in range(len(labels))]].to_numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1)
        v = labels[probs.argmax(axis=1)]
    else:
        v = pred.prediction.to_numpy()
    dest = out / "predictions.parquet"
    keys.assign(prediction=v).to_parquet(dest, index=False)
    save(
        out / "native-results.json",
        json.dumps(
            dict(
                status="completed",
                profile="0.3.1 native autocomplete",
                elapsed_seconds=time.monotonic() - start,
                heldout_targets_used=False,
                test_score=None,
                predictions_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                params=params,
            ),
            indent=2,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
