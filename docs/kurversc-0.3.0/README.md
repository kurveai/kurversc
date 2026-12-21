# KurveRSC 0.3.0 run guide

[Task results](../../README.md#per-task-comparison) · [Full-precision scores and resources](benchmark.csv) · [Run environment](environment.json) · [GraphReduce features](graphreduce.md)

## Running the optimized worker

The native API, the earlier staged pipeline and the optimized worker have separate entry points.
CatBoost is the default learner and is now an optional installation extra.
For the native quickstart, run `python -m pip install ".[catboost]"` from the repository root.

**The optimized worker requires the companion GraphReduce implementation.**
The current revision uses [GraphReduce commit 4eff8df](https://github.com/wesmadrigal/GraphReduce/commit/4eff8df9e00209ee95fe8fe9666c58c9f0205574)
from [GraphReduce #42](https://github.com/wesmadrigal/GraphReduce/pull/42).
The development version is `1.10.25.dev2`. It keeps the standard deviation
of constant payload groups at zero across parallel reductions.
The public 1.10.24 wheel lacks the request APIs. The native quickstart and
the staged pipeline keep their previous dependency requirements.

In a clean environment, run the following commands from this checkout.
The optimized entry point checks for the required modules before fitting.

```bash
python -m pip install "graphreduce[point-in-time] @ git+https://github.com/wesmadrigal/GraphReduce.git@4eff8df9e00209ee95fe8fe9666c58c9f0205574" ".[optimized,catboost]"
python -c 'from kurversc.submission import require_engine; require_engine()'
kurversc-optimized --context ./context --output ./predictions \
  --seed 0 --model-backend catboost --threads 4 --memory 12GiB \
  --portable --text-ensemble --context-search --portable-challengers --auto-history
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

## Selecting features for sparse regression

When the target is nonnegative and its median is zero, the probability of
a positive outcome determines whether the conditional median exceeds zero.
For eligible full-history regressions, the existing window-median candidate
ranks joint features by how well they distinguish zero from a positive value
on mature training rows. It uses the compact view's width and the original
target values for its three historical windows. The ranking does not use
query labels or require another model fit.

The candidate competes on calibration entities. It must improve MAE on
separate confirmation entities and across validation, with positive paired
lower bounds in both checks. The outer refit keeps the selected columns.
Projected histories and bounded-context learners keep their existing paths.

## Automatic historical evidence

With `--auto-history`, [the generator](../../kurversc/history_generation.py)
uses the inner training ledger and validation requests of this one context.
Held-out targets must be absent. It writes a context-keyed record to
`predictions/history/`, including the reason for abstaining when no comparison
is possible. This work is part of the prediction worker's elapsed time.

- A binary task needs at least two non-overlapping, completed forecast windows
  with both classes. Each refit uses only labels released by its cutoff.
  The feature graph hides each prediction window's labels. Older controls use
  fixed recent and pooled fits. The newest comparison uses the issued validation
  forecast. The learner adapter stays the same across the comparison.
- One graph per period supplies the plain and timing candidates. Each
  candidate uses two learner seeds against the same reference. Every
  seed must improve on every date. The paired test averages seed effects
  within dates and clusters uncertainty by entity across dates.
- With complete mature history, the sampling check reuses the regularized
  fits shared by both candidates. Its two seeds and two periods use the
  same statistical rule. A third window can support a pooled alternative
  in the ordinary support search.
- An accepted timing forecast can still receive a regularized correction.
  Two earlier windows use a fixed timing recipe with capped training rows.
  The newest window reuses the issued validation forecast. Search for
  forecast errors and evaluation of the correction use disjoint entities.
  The correction must improve both forward comparisons. It applies once
  to the accepted forecast. Insufficient evidence keeps the original choice.
- `--history-alpha` defaults to 0.05 per task, divided among four potential
  changes (support, pooling, sampling and offset). The paired tests account for
  repeated entities and multiple candidates. The number of benchmark tasks
  plays no role. This is a validation rule, not an estimate of test-set gain.
- Regression, explicit delayed-label schedules, bounded-context learners and
  previously accepted replay models skip the extra comparisons. Ordinary search
  and its own validation still apply. Read `support.json` for the final decision
  and `decision.json` for the generation time and reason.

## Replaying archived evidence

`--history-dir PATH` accepts a previously prepared set of validation forecasts
instead of generating new evidence. It is mutually exclusive with
`--auto-history`. Omit both options for the portable search alone.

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

The completed December 20 benchmark predates adaptive field coverage and
the two-seed support checks. To reproduce those tables use KurveRSC
[`abd3cfb`](https://github.com/kurveai/kurversc/commit/abd3cfb494cc07c1224e27873114ba6dfecac203)
and GraphReduce [`0f46f06`](https://github.com/wesmadrigal/GraphReduce/commit/0f46f060f4b29838c41d297d40f80e3d926d1f20).
The full dependency hashes and flags are recorded in
[environment.json](environment.json). Each of the 21 workers ran on Apple
silicon with CatBoost, seed 0 and four CPU threads. The worker generated
its own historical evidence using the masked input. A separate process
scored predictions after the worker finished. The results are local.
The [0.2.0 submission](https://github.com/PriorLabs/relarena/pull/80)
remains the published entry.

The local 20-method Elo replay replaces the score vector of
`kurversc-2026-10-22` in the [archived field](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv).
The comparison uses the selected seed-zero rows of
`tabpfn-rel-client-2026-12-01` with `tabpfn-v4-api-simple`.
The archived field gives KurveRSC 2,016.5 Elo (−67.4, +97.7) and
TabPFN-Rel 4 2,046.1 (−107.5, +149.2). The uncertainty ranges overlap.

The [resource chart](../../output/figures/kurversc-task-resources.svg) joins
the [November 5 reproduction](../assets/kurversc-relarena-reproduction-20261105.json)
to [the local run](benchmark.csv) by dataset and task. The arithmetic means
use one successful run per task per version. The original run used
application time and Slurm MaxRSS on 48-core or 96-vCPU hosts. The local run
used prediction worker time and sampled resident memory. The workers took
2 h 38 min 44 s in total, including 35.3 minutes generating historical evidence.
The `history_seconds` column is part of `worker_seconds`. Data export, system
sleep and external scoring are excluded. Other experiments ran on the same
machine during user-engagement and user-badge.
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
