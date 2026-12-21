# KurveRSC 0.3.0 run guide

[Task results](../../README.md#per-task-comparison) · [Full-precision scores and resources](benchmark.csv) · [Run environment](environment.json) · [GraphReduce features](graphreduce.md)

## Running the optimized worker

The native API, the earlier staged pipeline and the optimized worker have separate entry points.
CatBoost is the default learner and is now an optional installation extra.
For the native quickstart, run `python -m pip install ".[catboost]"` from the repository root.

**The optimized worker requires the companion GraphReduce implementation.**
The current revision uses [GraphReduce commit 833f707](https://github.com/wesmadrigal/GraphReduce/commit/833f7072f44fdc56de9ff5a63923519286f4548a)
from [GraphReduce #42](https://github.com/wesmadrigal/GraphReduce/pull/42).
GraphReduce `1.10.25` keeps the standard deviation
of constant payload groups at zero across parallel reductions.
The public 1.10.24 wheel lacks the request APIs. The native quickstart and
the staged pipeline keep their previous dependency requirements.

In a clean environment, run the following commands from this checkout.
The optimized entry point checks for the required modules before fitting.

```bash
python -m pip install "graphreduce[point-in-time] @ git+https://github.com/wesmadrigal/GraphReduce.git@833f7072f44fdc56de9ff5a63923519286f4548a" ".[optimized,catboost]"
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

## Experimental relational search

Leave `--relational-search` unset to keep the benchmark search policy.
Append one of these options to the command above for a separate experiment.
Each row includes the preceding changes.

| Option | Change |
|---|---|
| `--relational-search joint` | Rank numeric direct, propagated, event and adaptive columns together on the mature training screen. Reuse the adapter's feature ranking or the existing statistical fallback. |
| `--relational-search profiled` | When the path budget is oversubscribed, compare paths at the contested depth on at most 512 mature requests. Keep up to eight paths. |
| `--relational-search change` | Compare two adjacent forecast-length windows of external activity at shared neighbors. Exclude all links belonging to the focal entity. Offer the mean, dispersion and supported neighbor count to the compact views. |

The ranked history candidate retains at most 128 columns and honors a
smaller adapter limit. Eligible small classification problems try one
pooled fit. Projected classification problems retain the existing history
windows. Bounded learners keep the compact screening path. The outer fit
uses frozen selections. When a companion or rate calculation depends on
a broader view, it still receives its required inputs.

Use a fresh output directory. Reusing an external `--history-dir` with
these modes could mix feature definitions. Generate new evidence with
`--auto-history` when using the portable challengers.

### Historical transfer check

The following are exploratory comparisons on two previously released
origins per task and two seeds. Each arm used the same rows, at most 10,000
training examples and 12,000 queries per origin, with a single CatBoost fit
after feature ranking. The base column uses ranked direct features.
The complete search can already select stronger models. These averages
do not replace any of the 21 benchmark scores.

| Task | Metric | Base | Joint | Profiled | Change |
|---|---|---:|---:|---:|---:|
| Amazon item-churn | AUROC ↑ | 0.801326 | 0.804348 | 0.804348 | 0.803985 |
| Amazon user-churn | AUROC ↑ | 0.677770 | 0.685341 | 0.685341 | 0.685129 |
| Avito user-clicks | AUROC ↑ | 0.642755 | 0.656450 | 0.660926 | 0.661957 |
| Event user-repeat | AUROC ↑ | 0.703835 | 0.707067 | 0.707067 | 0.705482 |
| Stack post-votes | MAE ↓ | 0.068407 | 0.068472 | 0.068775 | 0.068156 |
| Stack user-engagement | AUROC ↑ | 0.880808 | 0.881423 | 0.879780 | 0.880459 |

For Amazon user-churn we also compared the joint ranking against the
previously selected compact representation. Both used up to 250,000
rows per training window and the same three windows. On 273,195
confirmation entities the two AUROC differences were +0.000197 and
−0.000045. Neither passed the paired confirmation check. The historical
screen alone would have overstated the benefit.

### Full masked user-clicks check

| Configuration | Test AUROC ↑ | Wall time | Peak RSS |
|---|---:|---:|---:|
| December 20 benchmark | 0.661687 | 275.4 s | 11.81 GiB |
| Joint ranking | 0.661687 | 279.8 s | 11.83 GiB |
| Joint ranking, path profiling and external activity | 0.613596 | 109.3 s | 11.92 GiB |

With joint ranking, confirmation was inconclusive. The final predictions
and all five historical evidence files matched the benchmark byte for byte.
The combined mode changed which paths the ordinary search used. Its proposed
blend failed the full validation check. The fallback scored 0.576056 on
the test set before a secondary model recovered part of the loss. That
acceptance skipped additional historical fits, shortening the run.
The paired 95% bootstrap interval for the final AUROC loss was 0.0322
to 0.0650 across 47,996 entities. This comparison cannot separate the
effect of changing paths from their interaction with the activity summaries.

The masked runs used seed zero and four threads. A separate scorer joined
predictions to held-out outcomes only after each run finished. The two new
runs used the worker process high-water mark. The benchmark used sampled
RSS. Small resource differences are within the limits of this comparison.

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

The December 21 run used KurveRSC
[`da4b17c`](https://github.com/kurveai/kurversc/commit/da4b17cf5a33361fc63425daf13ad18125e58480)
and GraphReduce [`a863801`](https://github.com/wesmadrigal/GraphReduce/commit/a863801d20ec3c76bc4c5932591f84ab93bbcefd).
These revisions identify the source files used in the run. The later
GraphReduce 1.10.25 release changed version metadata and the changelog.
KurveRSC updated the corresponding dependency message and run guide.

The GraphReduce source hashes, library versions and flags are recorded in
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
The archived field gives KurveRSC 2,050.0 Elo (−57.0, +90.2) and
TabPFN-Rel 4 2,046.9 (−107.9, +150.3). These ranges overlap.
Each method faces 19 others on 21 tasks. KurveRSC won 10 of its 21 direct
comparisons with TabPFN-Rel 4 and 318 of 378 against the other 18 methods.
TabPFN-Rel 4 won 11 and 316, respectively. That leaves a one-win advantage
across the field. A one-place drop on a single task could erase it.

### Reading the per-task results

The [0.3.0 report](../../output/pdf/kurversc-0.3.0-technical-report.pdf)
lists all 21 scores on page 15 and resource measurements on page 17.
The [editable source](../../output/pdf/kurversc-0.3.0-source.zip) includes
the comparison data and figure code.

Twenty prediction files matched the December 20 run byte for byte. Amazon
item-ltv MAE improved from 41.184625 to 41.167818 without changing its
position in the field. The local Elo estimate stayed at 2,050.0.

### Measuring runtime and RAM

The [resource chart](../../output/figures/kurversc-task-resources.svg) joins
the [November 5 reproduction](../assets/kurversc-relarena-reproduction-20261105.json)
to [the local run](benchmark.csv) by dataset and task. The arithmetic means
use one successful run per task per version. The original run used
application time and Slurm MaxRSS on 48-core or 96-vCPU hosts. The local run
used prediction worker time and sampled resident memory. The workers took
2 h 39 min 13 s in total, including 35.9 minutes generating historical evidence.
The `history_seconds` column is part of `worker_seconds`. Data export, system
sleep and external scoring are excluded.

The figures compare observed resource use across environments. They cannot
attribute the full difference to the algorithm.

Run `python tools/plot_task_resources.py` from the repository root to regenerate
the chart. PNG export requires `rsvg-convert`.

## Figures and reports

- [Workflow comparison](../../output/figures/kurversc-workflow-comparison.svg) · [Execution and architecture PDF](../../output/pdf/kurversc-execution-and-architecture.pdf)
- [GraphReduce diagram](../../output/figures/kurversc-graphreduce.svg) · [GraphReduce PDF](../../output/pdf/kurversc-graphreduce.pdf)
- [Architecture design 1](../../output/figures/kurversc-dense-architecture-v1/kurversc-dense-architecture-v1.png) · [Architecture design 2](../../output/figures/kurversc-dense-architecture-v2/kurversc-dense-architecture-v2.png)
- [0.3.0 technical report](../../output/pdf/kurversc-0.3.0-technical-report.pdf) · [Editable sources](../../output/pdf/kurversc-0.3.0-source.zip) · [Report figures](../../output/figures/paper/)
