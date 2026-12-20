# KurveRSC 0.3.0 run guide

[Task results](../../README.md#per-task-comparison) · [Full-precision scores and resources](benchmark.csv) · [Run environment](environment.json) · [GraphReduce features](graphreduce.md)

## Running the optimized worker

The native API, the earlier staged pipeline and the optimized worker have separate entry points.
CatBoost is the default learner and is now an optional installation extra.
For the native quickstart, run `python -m pip install ".[catboost]"` from the repository root.

**The optimized worker currently needs a GraphReduce research checkout.**
The public GraphReduce 1.10.24 wheel lacks modules used for point-in-time
reductions, reliability and event histories. The source used in the benchmark
identifies itself as 1.10.19, so a version string alone cannot identify it.
[The environment record](environment.json) lists SHA-256 hashes for the 43
GraphReduce Python files in the run. The dependency is maintained separately.
The optimized worker checks the required modules before fitting.

With a compatible GraphReduce checkout, install in a clean environment and
point Python at the directory containing its `graphreduce/` package.

```bash
python -m pip install ".[optimized,catboost]"
export PYTHONPATH="/path/to/graphreduce${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from kurversc.submission import require_engine; require_engine()'
kurversc-optimized --context ./context --output ./predictions \
  --seed 0 --model-backend catboost --threads 4 --memory 12GiB \
  --portable --text-ensemble --context-search --portable-challengers
```

Use a new output directory and a masked version-2 bundle produced by
[`TaskContext.export`](../../kurversc/task_context.py). The inner phase selects
features and training support. The outer phase refits the selected procedure
and writes `predictions.parquet` and `portable-results.json`. Keep held-out
targets outside both phases. The DuckDB memory limit applies to the engine.
Python arrays, model state and other allocations also contribute to peak RSS.

The [learner interface](../../kurversc/learners.py) also supports `sklearn`,
`tabpfn_v3_5` and `kumotabular` in the optimized worker. Install the relevant
backend and provide any required weights separately. The table reports only
the CatBoost configuration. The text option allows a separate sparse linear
model subject to validation.

## Optional historical selection

The December 20 run added `--history-dir PATH` to the command above. This
directory holds released validation forecasts, keyed by context digest.
The worker checks learner identity, budget, availability and file hashes.
It can retain the primary prediction, select a historically supported
companion, or apply an eligible sampling or offset adjustment. With no
history directory the worker runs the portable search alone. It does not
reproduce the history-assisted scores in that mode.

- For binary tasks, supply `<context_sha256>.json` with `context`, `backend`,
  `budget` and `periods`. An empty period list keeps the reference in the
  absence of other evidence. A companion refit also needs the frozen
  `schema` with its seed, support, columns and feature families.
- Each period records `origin`, `available`, `support`, a relative Parquet
  `file` and its SHA-256 `digest`. Rows contain `entity`, `origin`, `y`, `ref`,
  `timed` and `plain`. The labels must have matured by the outer cutoff.
  [Support selection](../../kurversc/support_policy.py) compares paired
  forecasts with uncertainty clustered by entity.
- [Additional checks](../../kurversc/history_evidence.py) handle optional
  `pooled`, `sampling` and `offset` evidence. The complete-batch diagnostic
  is stored separately and excluded from the README scores.

The repository includes aggregate results. Input datasets, row-level
forecasts and fitted caches stay outside the repository. Reproducing the
exact reported run requires those inputs and the matching engine checkout.

## Reading the benchmark

On December 20, 2026 a frozen source snapshot ran all 21 tasks locally on
Apple silicon, with seed 0 and four CPU threads per worker. A separate process
scored fresh predictions after each worker finished. The benchmark predates
the packaging changes that make history inputs explicit. It is a local
evaluation, separate from the [0.2.0 submission](https://github.com/PriorLabs/relarena/pull/80).

The local 20-method Elo replay replaces the score vector of
`kurversc-2026-10-22` in the [archived field](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv).
The comparison uses the selected seed-zero rows of
`tabpfn-rel-client-2026-12-01` with `tabpfn-v4-api-simple`.
The archived field gives KurveRSC 2,071.2 Elo (−63.6, +99.0) and
TabPFN-Rel 4 2,049.0 (−108.5, +151.3). The uncertainty ranges overlap.

The [resource chart](../../output/figures/kurversc-task-resources.svg) joins
the [November 5 reproduction](../assets/kurversc-relarena-reproduction-20261105.json)
to [the local run](benchmark.csv) by dataset and task. The arithmetic means
use one successful run per task per version. The original run used
application time and Slurm MaxRSS on 48-core or 96-vCPU hosts. The local run
used prediction worker time and sampled resident memory. It excluded data
export, historical forecast preparation, system sleep and external scoring.
The figures compare observed resource use across environments. They cannot
attribute the full difference to the algorithm.

Run `python tools/plot_task_resources.py` from the repository root to regenerate
the chart. PNG export requires `rsvg-convert`.

## Figures and reports

- [Workflow comparison](../../output/figures/kurversc-workflow-comparison.svg) · [Execution and architecture PDF](../../output/pdf/kurversc-execution-and-architecture.pdf)
- [GraphReduce diagram](../../output/figures/kurversc-graphreduce.svg) · [GraphReduce PDF](../../output/pdf/kurversc-graphreduce.pdf)
- [Architecture design 1](../../output/figures/kurversc-dense-architecture-v1/kurversc-dense-architecture-v1.png) · [Architecture design 2](../../output/figures/kurversc-dense-architecture-v2/kurversc-dense-architecture-v2.png)
- [Earlier white paper draft](../../output/pdf/kurversc-0.3.0-draft.pdf) · [Paper figures](../../output/figures/paper/)

The earlier diagrams and draft describe experiments at the time they were
written. The README tables report the December 20 run.
