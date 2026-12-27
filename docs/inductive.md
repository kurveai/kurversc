# KurveRSC 0.3.1

The inductive workflow runs on Python 3.10–3.12 with your own tables.
It takes observed training and validation outcomes, two time boundaries
and a target-free request frame. A forecast uses the history available
to that request. The caller owns any later evaluation.

```bash
python -m pip install kurversc==0.3.1
```

The default installation provides GraphReduce, CatBoost and the worker.
[Run the complete synthetic example](../examples/inductive_forecast.py)
with `python inductive_forecast.py` after downloading it. It builds a
membership table, time-stamped events and 80 requests in descending ID
order. It needs no benchmark data, registry or extra packages.

## Use your own data

```python
from kurversc import PredictionTask, SourceTable, TaskContext, run_inductive_task

context = TaskContext.from_tables(
    tables={
        "members": SourceTable(members, primary_key="id", timeless=True),
        "events": SourceTable(events, foreign_keys={"member_id": "members"}, timestamp="when"),
    },
    task=PredictionTask("members", "member", "asof", "outcome", "1D", "classification"),
    training=training,
    validation=validation,
    requests=requests,
    inner_cutoff="2024-01-05",
    outer_cutoff="2024-01-06",
)
values = run_inductive_task(context)
predictions = context.request_keys.assign(prediction=values)
```

Use a positive horizon and choose `classification` for a binary 0/1 outcome
or `regression` for a finite numeric target. Here the observed frames
contain `member`, `asof` and `outcome`. The request frame contains only
`member` and `asof`. Each entity and time pair must be unique. The result
is a NumPy vector aligned to the input order, including when the database
uses internal IDs. Classification returns probabilities for class 1.

Training labels must mature by the inner cutoff. Validation rows start at
the inner cutoff and their labels must mature by the outer cutoff. Requests
start at the outer cutoff. Labels mature at the end of the horizon unless
you declare a later label availability column. Event data must be available
when the event occurs. Event joins use strict time boundaries. Declare a
table timeless only for attributes known throughout the observed history.
For separate caller-censored snapshots, use `TaskContext.from_protocol_splits`
with the same prediction definition. The caller must remove future rows
and all held-out targets.

## Forecast and learner

[Schema planning](../kurversc/forecast.py) freezes traversal and field
ordering from the inner snapshot. The [worker](../kurversc/inductive.py)
builds the [reference forecast](../kurversc/vintage.py) and searches
[feature sets and time windows](../kurversc/portfolio.py) on shared
GraphReduce features. A proposal nominated on calibration entities must
clear a positive lower 95% paired bootstrap bound on confirmation entities
and again on full validation. Otherwise the reference stays in place.
The worker refits the frozen choice on mature training and validation
outcomes. It never calibrates a prediction against other requests.

CatBoost is the default. Pass `model_backend="sklearn"` for a separate run
or `model_backend="your_package:make_learner"` for a trusted installed
factory accepting `threads` as a keyword. The [learner binding](../kurversc/backend.py)
supplies all supervised fits. A plugin implements `name` and
`fit(x, y, *, kind, categorical, seed)`, returning a callable that
predicts one finite scalar per row. The worker skips unsupported optional
objectives. It clears inherited search settings and `PYTHONPATH`.

For an existing learner instance, use the in-process worker with a new
output directory. The prepared context carries the same frozen schema as
the isolated API.

```python
from pathlib import Path
from kurversc import prepare_inductive_context
from kurversc.inductive import run

manifest = prepare_inductive_context(context).export(Path("input"))
run(manifest, Path("output"), model_backend=your_learner)
```

The module CLI accepts the same prepared version-2 manifest.

```bash
python -m kurversc.inductive --context input/context.json --output another-output
```

## Operating limits and records

The isolated API defaults to four threads, a 20 GiB DuckDB memory budget,
seed 0 and an upper limit of 23 hours. Use `threads`, `memory` and
`time_limit` (seconds) to constrain a run. The DuckDB budget excludes
dataframes, learners and the caller. For large tasks plan for 48 GiB of
RAM and at least 64 GiB of local scratch per concurrent worker, with extra
headroom for spill. Set `KURVERSC_SCRATCH_DIR` to an existing node-local
directory on machines with NFS home directories.

Set `KURVERSC_AUDIT_DIR` to an existing directory to retain `selection.json`,
`portable-results.json` and `predictions.parquet` in a unique subdirectory.
The worker records training support, fitted learners, gates and file hashes.
Keep predictions private. The isolated API cleans up its temporary inputs.

The [0.3.0 workflow](kurversc-0.3.0/README.md) and `kurversc-optimized`
command remain available to reproduce historical runs. Use
`run_inductive_task` for the current architecture.
