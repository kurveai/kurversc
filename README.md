# KurveRSC

**KurveRSC 0.3.1** runs the full inductive forecast from your own tables.
Install with `python -m pip install kurversc` on Python 3.10–3.12.
[Run the standalone example](https://github.com/kurveai/kurversc/blob/v0.3.1/examples/inductive_forecast.py)
or follow the [input and learner guide](https://github.com/kurveai/kurversc/blob/v0.3.1/docs/inductive.md).

```python
from kurversc import run_inductive_task

# context is a TaskContext containing observations and target-free requests.
predictions = context.request_keys.assign(prediction=run_inductive_task(context))
```

KurveRSC owns schema planning, graph search, validation, refit and prediction.
RelArena supplies masked inputs and scores the returned predictions. The
default installation needs neither RelArena nor RelBench. One learner handles
all supervised fits. Pass `model_backend="sklearn"` or a trusted installed
factory to replace CatBoost for the whole run.

## KurveRSC 0.3.1 on RelBench v2

[Technical report (PDF)](output/pdf/kurversc-0.3.1-technical-report.pdf) · [Task comparison with the paper](docs/kurversc-0.3.1/comparison.md) · [Scores and prediction checksums](docs/kurversc-0.3.1/scores.csv) · [Reproduction guide](docs/kurversc-0.3.1/README.md)

We applied the same feature selection rule and CatBoost learner to six
additional binary and regression forecasts. One local run beat the strongest
test mean in the [RelBench v2 paper](https://arxiv.org/pdf/2602.12606v2#page=20)
on all six. Both regressions also improved on R².

| Dataset | Task | Metric | KurveRSC | Paper best | DuckDB limit |
|---|---|---|---:|---:|---:|
| rel-arxiv | author-publication | MAE ↓ | **0.487** | 0.513 | 20 GiB |
| rel-arxiv | paper-citation | AUROC ↑ | **82.89** | 82.50 | 20 GiB |
| rel-ratebeer | brewer-dormant | AUROC ↑ | **83.71** | 80.51 | 20 GiB |
| rel-ratebeer | beer-churn | AUROC ↑ | **82.30** | 78.67 | 32 GiB |
| rel-ratebeer | user-churn | AUROC ↑ | **97.11** | 94.27 | 32 GiB |
| rel-ratebeer | user-count | MAE ↓ | **6.085** | 7.374 | 32 GiB |

AUROC is on a 0–100 scale. The paper’s GNN led all six comparisons.
The first three ran at the registered settings. The last three required more
memory, and the two user tasks ran with a single thread. User count also
needed date-partitioned peer joins and used 115.1 GiB of scratch. These are
single-seed results on two databases used in earlier experiments. All six
had requests at the snapshot boundary, so delayed forecasting remains open.

The [full comparison](docs/kurversc-0.3.1/comparison.md) separates these
forecasts from the original 21 tasks, native multiclass and autocomplete
runs, and an independent recommendation experiment. We scored 65 of the 66
tasks. The MIMIC-IV database was unavailable. Only the original 21 forecasts
enter the local RelArena ranking.

## Historical results for 0.3.0

The diagrams, scores and resource measurements below describe the earlier
December 21 procedure. The [current submission](https://github.com/PriorLabs/relarena/pull/101)
uses the inductive worker in 0.3.1.

[![How KurveRSC changed from 0.2.0 to 0.3.0. The new workflow shares relational features across candidates and refits the selected model.](output/figures/kurversc-workflow-comparison.png)](output/figures/kurversc-workflow-comparison.svg)

[0.3.0 technical report](output/pdf/kurversc-0.3.0-technical-report.pdf) · [Workflow PDF](output/pdf/kurversc-execution-and-architecture.pdf) · [0.3.0 run guide](docs/kurversc-0.3.0/README.md) · [RelArena scores](#per-task-comparison) · [0.3.0 RelBench v2 results](#relbench-v2-results-030) · [Runtime and RAM chart](#measured-resources)

**KurveRSC 0.3.0** beat 0.2.0 on **16 of 21 tasks**. In a local
replay of the archived 20-method RelArena field, it ranked first by **3.1 Elo**.
The uncertainty ranges overlap.

On a Mac with four CPU threads per task, the workers took **2 h 39 min 13 s**
in total, including **35.9 minutes** to generate historical forecasts.
The highest sampled worker RSS was **17.87 GiB**.

KurveRSC uses GraphReduce to select relational fields within a fixed budget.
It checks historical
support across seeds and tests corrections after a timing model passes
validation. For sparse regression it can [rank features by how well they predict
a positive outcome](docs/kurversc-0.3.0/README.md#selecting-features-for-sparse-regression).

KurveRSC is an integrated relational representation and model-selection
system. It uses [GraphReduce](https://github.com/wesmadrigal/graphreduce) as
its relational feature engine, searches graph configurations
across temporal frames, and selects them by downstream validation performance.

<p align="center">
  <a href="https://kurve.ai/research">Kurve Research</a> ·
  <a href="https://kurve.ai/blog/kurversc-learning-the-shape-of-relational-signal">KurveRSC Article</a> ·
  <a href="docs/staged-release.md">0.2.0 Procedure</a> ·
  <a href="docs/kurversc-staged-technical-report.pdf">0.2.0 Technical Report</a> ·
  <a href="#citation">Citation</a> ·
  <a href="https://pypi.org/project/kurversc/">PyPI</a>
</p>

> **Thesis.** Relational signal compression is a first-class optimization
> surface. Long-term progress will come not only from improving the downstream
> learner, but from learning which paths, time windows, reductions, and feature
> families should carry a database's task-relevant signal into that learner.
> Keeping this boundary explicit makes the learner pluggable: today CatBoost;
> tomorrow TabPFN-3 or another tabular or relational foundation model.

Kurve has pursued this direction from the outset: predictive performance
depends on adapting the relational representation as well as the learner that
consumes it. Recent independent results validate that longstanding bet from
adjacent directions. KumoRFM-2 reports that task-specific fine-tuning improves
its average SALT MRR from 0.83 in-context to 0.89, showing that even a strong
relational foundation model benefits materially from task adaptation
([KumoRFM-2](https://arxiv.org/abs/2604.12596)). Prior Labs' TabPFN-Rel couples
Deep Feature Synthesis with TabPFN-3 and obtains leading RelArena results,
demonstrating the value of giving a foundation learner a separately constructed
relational representation
([RelArena and TabPFN-Rel](https://arxiv.org/abs/2608.16319)). Neither system
optimizes exactly the same object as KurveRSC, but both reinforce KurveRSC's
original modular thesis: relational representation and downstream learning
should be adapted jointly without permanently binding either layer to the
other.

### How KurveRSC differs from Deep Feature Synthesis

**Deep Feature Synthesis generates a relational feature space; KurveRSC
selects a relational program by measuring how well its complete feature frame
works with the downstream learner.**

| Dimension | Deep Feature Synthesis | GraphReduce | KurveRSC |
|---|---|---|---|
| Primary object | Composed feature definitions | Executable table graph and node operations | Search over complete GraphReduce programs |
| Learner role | Normally fitted after synthesis | External to the execution engine | In the loop: AUROC or MAE scores every candidate frame |
| Task adaptation | Caller chooses primitives and depth; later feature selection can remove columns | Caller configures one graph program | Search jointly chooses depth, families, annotations, budgets, and temporal policy |
| Final artifact | Feature definitions and materialized table | Reduced frame and operation lineage | Selected configuration, frozen execution plan, schema, and fitted learner |
| Inference | Recompute the chosen definitions | Re-execute the configured graph | Replay the learned plan with feature discovery disabled |

Learner regularization over a wide DFS matrix can choose among columns that
were generated, but it cannot recover paths, time windows, feature families,
or propagation depths that were never materialized. KurveRSC makes those
upstream choices part of validation-guided selection while retaining a
replaceable downstream model. See the technical report's
[discussion of relational feature construction](docs/kurversc-staged-technical-report.md#relational-feature-construction-and-learned-neighborhood-representations).

The [KurveRSC 0.2.0 technical report](docs/kurversc-staged-technical-report.md)
([PDF](docs/kurversc-staged-technical-report.pdf)) specifies the architecture,
GraphReduce feature families, staged graph search, shared selection rules,
strict temporal boundaries, frozen-plan lifecycle, maintainer-reproduced results
and measured resources for this release.

## Installation

With Python 3.10–3.12, one command installs GraphReduce, the default CatBoost
learner and the prediction worker.

```bash
pip install kurversc
```

To install directly from this checkout, run `pip install .` in the repository
root. The worker and the native API share the same installation. Other
downstream learners remain optional.

For current predictions, use [the 0.3.1 API](docs/inductive.md).
The `kurversc-optimized` and `kurversc-staged` commands preserve the earlier workflows.

## Optimized workflow (0.3.0)

KurveRSC builds a shared feature matrix for each time split. It screens
candidate feature sets and training windows on a sample, then validates the
finalists on a larger population. Historical forecasts can support a second
fit when the same learner improves across earlier periods. The worker writes
predictions before a separate evaluator sees the test labels.

The [run guide](docs/kurversc-0.3.0/README.md) covers the worker and its inputs.
Use `--auto-history` with `--portable-challengers` to build
[historical comparisons](kurversc/history_generation.py) directly from a masked
context. The worker records the periods, decisions and additional runtime.
See the [execution diagram](output/figures/kurversc-workflow.png),
[optimization diagram](output/figures/kurversc-speedup.png) and
[GraphReduce additions](output/pdf/kurversc-graphreduce.pdf).

## Complete staged pipeline (0.2.0)

The complete staged procedure is available through `TaskContext`,
`run_staged_task` and the `kurversc-staged` command. It includes graph search,
production-faithful finalist checks, temporal support/readout selection and
final refitting. Native `fit` / `predict` remain component interfaces.

See [the published procedure](docs/staged-release.md),
[maintainer-reproduced results](docs/kurversc-reproduced-results.md) and
[0.2.0 resource measurements](docs/kurversc-staged-resources.md).

## Quickstart

The native graph-fitting API is one function. The complete
[0.2.0 staged procedure](docs/staged-release.md) includes temporal-policy and
readout selection. For the native API, give `fit` an entity table, a
label table, their join keys, target, and authoritative train/validation split.

```python
import kurversc

result = kurversc.fit(
    parent_node="customers.parquet",
    label_node="churn_labels.parquet",
    parent_key="customer_id",
    label_key="customer_id",
    target="churn",
    split_column="split",  # values: train / validation
)

print(result.best_config)         # highest validation ROC AUC or lowest MAE
print(result.recommended_config)  # simpler config when the gain is negligible
print(result.full_validation_score)
print(result.results)             # complete configuration-search audit trail
```

`result` is the fitted KurveRSC artifact: the selected `GraphConfig`, frozen
GraphReduce feature-operation plan, downstream learner, feature schema, and
validation metadata. Pass it to `kurversc.predict(...)` to replay the exact
learned relational program at new cutoff dates.

## RelArena performance (0.3.0)

All 21 tasks ran on December 21, 2026 with the [same configuration](docs/kurversc-0.3.0/environment.json),
CatBoost, seed 0 and automatically generated historical evidence.
KurveRSC won **10** direct comparisons and TabPFN-Rel 4 won **11**.
Across all 399 comparisons per method, KurveRSC won **328** and TabPFN-Rel 4
won **327**. KurveRSC ranked first at **2,050.0 Elo** and TabPFN-Rel 4
second at **2,046.9**. The margin is small relative to the
[uncertainty in both ratings](docs/kurversc-0.3.0/README.md#reading-the-benchmark).

The [technical report](output/pdf/kurversc-0.3.0-technical-report.pdf) shows each score change
alongside its runtime ratio.

For this replay we replaced the published KurveRSC scores in the
[RelArena archive](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv)
with our local results. The official [KurveRSC submission](https://github.com/PriorLabs/relarena/pull/80)
covers [0.2.0](docs/kurversc-reproduced-results.md). The 0.3.0 results are local.

### Per-task comparison

Higher AUROC and lower MAE are better. **Bold** highlights the winner between
0.3.0 and TabPFN-Rel 4 using unrounded scores. The 0.2.0 column shows the
previous release for context. [Download all scores and measurements](docs/kurversc-0.3.0/benchmark.csv).

| Dataset | Task | Metric | 0.2.0 | 0.3.0 | TabPFN-Rel 4 |
|---|---|:---:|---:|---:|---:|
| rel-amazon | item-churn | AUROC ↑ | 0.828712 | 0.829113 | **0.832503** |
| rel-amazon | item-ltv | MAE ↓ | 42.382802 | 41.167818 | **38.802721** |
| rel-amazon | user-churn | AUROC ↑ | 0.712558 | 0.711801 | **0.715092** |
| rel-amazon | user-ltv | MAE ↓ | 13.989374 | **13.762786** | 13.767461 |
| rel-avito | ad-ctr | MAE ↓ | 0.033258 | 0.032111 | **0.030966** |
| rel-avito | user-clicks | AUROC ↑ | 0.660062 | 0.661687 | **0.665545** |
| rel-avito | user-visits | AUROC ↑ | 0.672515 | **0.673455** | 0.671935 |
| rel-event | user-attendance | MAE ↓ | 0.234934 | **0.241573** | 0.241755 |
| rel-event | user-ignore | AUROC ↑ | 0.850888 | **0.857391** | 0.835232 |
| rel-event | user-repeat | AUROC ↑ | 0.782152 | **0.785896** | 0.773797 |
| rel-f1 | driver-dnf | AUROC ↑ | 0.722017 | **0.752608** | 0.716430 |
| rel-f1 | driver-position | MAE ↓ | 4.060516 | 3.752661 | **3.705230** |
| rel-f1 | driver-top3 | AUROC ↑ | 0.834154 | **0.809110** | 0.786319 |
| rel-hm | item-sales | MAE ↓ | 0.033636 | 0.033139 | **0.032888** |
| rel-hm | user-churn | AUROC ↑ | 0.707174 | **0.712062** | 0.709245 |
| rel-stack | post-votes | MAE ↓ | 0.062864 | 0.062465 | **0.062207** |
| rel-stack | user-badge | AUROC ↑ | 0.876020 | **0.889761** | 0.887843 |
| rel-stack | user-engagement | AUROC ↑ | 0.903861 | 0.907320 | **0.909456** |
| rel-trial | site-success | MAE ↓ | 0.398749 | **0.347160** | 0.386141 |
| rel-trial | study-adverse | MAE ↓ | 33.175026 | 33.625519 | **27.023389** |
| rel-trial | study-outcome | AUROC ↑ | 0.760476 | 0.757377 | **0.772632** |

### Measured resources

[![Per-task runtime and peak RAM for both releases. Mean runtime fell from 253.7 to 7.6 minutes and mean peak RSS fell from 129.9 to 9.8 GiB.](output/figures/kurversc-task-resources.png)](output/figures/kurversc-task-resources.svg)

Across all 21 tasks, **mean runtime fell 97.0%** and **mean peak RAM fell
92.5%**. Each task has equal weight. These are observations from two runs on
different hardware. The [0.2.0 reproduction](docs/kurversc-staged-resources.md)
reported application time and Slurm MaxRSS on CPU hosts. We measured 0.3.0
worker time and sampled peak RSS on a Mac. The comparison cannot isolate the
effect of the software changes.

The 0.3.0 worker times include feature computation, search, historical
forecast generation, validation, refitting and writing predictions. They
exclude one-time data export, system sleep and external scoring. Peak RSS is the
largest sampled resident memory of the prediction worker.
The archived TabPFN-Rel 4 rows report four timing components. The
[report](output/pdf/kurversc-0.3.0-technical-report.pdf) lists their sum
separately because total time and peak memory are unavailable.

| Dataset | Task | 0.2.0 time (h:mm:ss) | 0.3.0 time (m:ss) | 0.2.0 GiB | 0.3.0 GiB |
|---|---|---:|---:|---:|---:|
| rel-amazon | item-churn | 3:16:55 | 9:54 | 364 | 13.54 |
| rel-amazon | item-ltv | 6:26:35 | 5:56 | 202 | 16.12 |
| rel-amazon | user-churn | 4:56:50 | 21:05 | 262 | 13.27 |
| rel-amazon | user-ltv | 8:49:08 | 4:38 | 327 | 14.73 |
| rel-avito | ad-ctr | 0:41:48 | 0:52 | 34 | 4.50 |
| rel-avito | user-clicks | 1:12:12 | 4:35 | 51 | 11.12 |
| rel-avito | user-visits | 1:07:57 | 7:35 | 64 | 11.26 |
| rel-event | user-attendance | 3:20:17 | 1:43 | 46 | 3.43 |
| rel-event | user-ignore | 1:48:56 | 4:27 | 283 | 4.51 |
| rel-event | user-repeat | 1:42:30 | 1:51 | 44 | 3.83 |
| rel-f1 | driver-dnf | 5:52:38 | 1:32 | 6 | 3.51 |
| rel-f1 | driver-position | 4:52:28 | 1:04 | 4 | 2.55 |
| rel-f1 | driver-top3 | 3:55:39 | 1:11 | 4 | 1.64 |
| rel-hm | item-sales | 3:27:28 | 9:59 | 27 | 17.65 |
| rel-hm | user-churn | 1:37:50 | 5:35 | 21 | 14.09 |
| rel-stack | post-votes | 10:35:19 | 11:38 | 257 | 14.59 |
| rel-stack | user-badge | 10:22:19 | 24:23 | 370 | 17.87 |
| rel-stack | user-engagement | 4:21:06 | 28:40 | 219 | 13.93 |
| rel-trial | site-success | 1:43:29 | 5:51 | 89 | 13.61 |
| rel-trial | study-adverse | 6:21:23 | 2:29 | 30 | 6.43 |
| rel-trial | study-outcome | 2:15:39 | 4:14 | 23 | 3.45 |

The totals above use unrounded times. See [run conditions and limitations](docs/kurversc-0.3.0/README.md)
and [0.2.0 resource measurements](docs/kurversc-staged-resources.md).

## RelBench v2 results (0.3.0)

We scored **15 tasks** on the RelBench 2.1.2 test splits. Thirteen ask for a
masked field on an observed row. The two arXiv tasks forecast future outcomes.
This evaluation is separate from the 21 tasks used for RelArena Elo.

[Appendix A, pp. 26–27](output/pdf/kurversc-0.3.0-technical-report.pdf#page=26) · [Full scores, times and prediction checksums](docs/kurversc-0.3.0/data/relbench-v2.csv) · [Published GNN results](https://arxiv.org/pdf/2602.12606v2#page=19)

Both versions produced identical predictions on all 13 tasks run with the same
native settings. **Matched** shows that 0.3.0 run. **Search** shows the later
0.3.0 run where KurveRSC compared GraphReduce parent attributes, related text
and interaction history independently. We report the deployed choice on all
five reruns. A dash means only 0.2.0 has a completed result.

### Binary classification

Scores are test AUROC on a 0–100 scale. Higher is better.

| Dataset | Task | 0.3.0 run | 0.2.0 | 0.3.0 | GNN | 0.2.0 (s) | 0.3.0 (s) |
|---|---|---|---:|---:|---:|---:|---:|
| rel-avito | `searchinfo-isuserloggedon` | Matched | 61.46 | 61.46 | 73.00 | 143.7 | 127.1 |
| rel-avito | `searchstream-click` | Matched | 66.86 | 66.86 | 55.92 | 54.0 | 48.9 |
| rel-event | `event_interest-interested` | Search | 56.89 | 68.47 | 47.64 | 21.6 | 14.2 |
| rel-event | `event_interest-not_interested` | Search | 26.38 | 71.57 | 60.40 | 20.0 | 15.3 |
| rel-trial | `eligibilities-adult` | Search | 56.52 | 90.59 | 93.73 | 22.1 | 74.7 |
| rel-trial | `eligibilities-child` | Search | 57.72 | 83.41 | 87.25 | 22.8 | 75.1 |
| rel-trial | `studies-has_dmc` | Matched | 75.08 | 75.08 | 75.72 | 173.7 | 163.7 |
| rel-arxiv | `paper-citation` | Matched | 82.49 | 82.49 | 82.50 | 199.2 | 200.5 |

![AUROC and elapsed seconds for the four classification tasks with operation search](output/figures/paper/relbench-v2.svg)

The figure compares two 0.3.0 runs. Compared with the matched run, operation
search gained **34.07** AUROC points for adult eligibility and **25.69** for
child eligibility. Combined runtime rose from 39.1 to 149.8 seconds. Both
Event tasks improved in less time. Only four of the 420 test rows were positive for
`event_interest-not_interested`, so its AUROC is sensitive to individual rows.

### Regression

Each score cell gives **MAE / R²**. Lower MAE and higher R² are better.

| Dataset | Task | 0.3.0 run | 0.2.0 | 0.3.0 | GNN | 0.2.0 (s) | 0.3.0 (s) |
|---|---|---|---:|---:|---:|---:|---:|
| rel-event | `users-birthyear` | Matched | 5.0949 / 0.0205 | 5.0949 / 0.0205 | 5.2240 / -0.0300 | 152.2 | 144.0 |
| rel-f1 | `qualifying-position` | Search | 5.0664 / 0.0043 | 5.2857 / -0.0861 | 5.3120 / 0.0150 | 8.0 | 8.5 |
| rel-f1 | `results-position` | Matched | 2.9110 / 0.4972 | 2.9110 / 0.4972 | 3.1390 / 0.3940 | 8.2 | 10.1 |
| rel-hm | `transactions-price` | — | 0.0107 / 0.3220 | — | 0.0040 / 0.7360 | 736.8 | — |
| rel-ratebeer | `beer_ratings-total_score` | — | 0.3857 / 0.1693 | — | 0.3230 / 0.3940 | 581.8 | — |
| rel-trial | `studies-enrollment` | Matched | 17,626.1859 / -0.0002 | 17,626.1859 / -0.0002 | 17,604.6330 / 0.0000 | 173.1 | 165.7 |
| rel-arxiv | `author-publication` | Matched | 0.5176 / 0.1409 | 0.5176 / 0.1409 | 0.5130 / 0.2490 | 54.5 | 43.0 |

On F1 qualifying position, the default complexity rule chose 46 parent
features and dropped interaction history. The selected model scored **5.2857**
MAE. A separate replay of the 128-feature validation winner scored 5.0322.

The two arXiv rows use bounded native fits. A separate full staged 0.2.0 run on
the same 39,655 author-publication requests scored 0.4969 MAE and 0.2499 R²
in 8,004.5 seconds.

**Run conditions.** Each KurveRSC entry is one local CatBoost run with seed 42,
100 iterations, two learner threads and up to 10,000 search rows. The GNN
columns are five-run test means from Appendix D of the RelBench v2 paper.
Native elapsed time spans task loading through prediction export and excludes
offline scoring. Other jobs ran concurrently. The five search runs used local
development builds of KurveRSC 0.3.0 and GraphReduce 1.10.26.

## Native API details

Both node arguments accept a pandas DataFrame, CSV/Parquet path, or the name of
a table/view on a supplied DuckDB connection. For explicit metadata, use
`Table` and `Labels`:

```python
result = kurversc.fit(
    parent_node=kurversc.Table(
        "users", name="users", key="Id", date="CreationDate"
    ),
    label_node=kurversc.Labels(
        "user_labels",
        key="user_id",
        target="will_return",
        timestamp="timestamp",
        split="split",
    ),
    tables=[
        kurversc.Table(
            "posts", name="posts", key="Id", date="CreationDate"
        ),
        kurversc.Table(
            "comments", name="comments", key="Id", date="CreationDate"
        ),
    ],
    relationships=[
        kurversc.Relationship(
            parent="users",
            child="posts",
            parent_key="Id",
            child_key="OwnerUserId",
        ),
        kurversc.Relationship(
            parent="posts",
            child="comments",
            parent_key="Id",
            child_key="PostId",
        ),
    ],
    connection=duckdb_connection,
)
```

When the target is a future aggregation over one of the graph's event tables,
let GraphReduce generate it natively instead of supplying a materialized label
table:

```python
label_node=kurversc.GraphLabels(
    table="orders",
    field="id",
    operation="bool",
    period_days=365,
    train_cutoffs=("2023-01-01", "2024-01-01"),
    validation_cutoffs=("2025-01-01",),
    test_cutoffs=("2026-01-01",),
    target="will_order",
)
```

This executes GraphReduce's `prep_for_labels()` and automatic `do_labels`
aggregation at every cutoff. `Labels` remains the correct interface for
authoritative external targets such as official RelBench task tables.

Relationships are required when the compute graph contains feature tables:
file names alone cannot determine foreign-key direction or whether a join is
one-to-many. The two label/entity keys are also explicit so label attachment is
never guessed.

<details>
<summary><strong>What <code>fit</code> searches</strong></summary>

The default search is deterministic and starts with the smallest base-only
configuration. Before building a graph, KurveRSC profiles a small sample from
every node and utility-ranks its source columns. Structural keys and cutoff
dates are always retained. A cap therefore admits the strongest observed
source columns instead of whichever columns happen to occur first in the
physical schema.

```python
result = kurversc.fit(
    ...,
    feature_family_max_columns=4,           # fixed columns per family
    feature_family_max_features_per_column=32,
    feature_propagation_max_functions_per_column=1,
    feature_ranking_rows=2_000,
    forward_search_beam_width=2,
    screening_rows=10_000,
    sample_rows=50_000,                     # confirmation fidelity
    confirmation_top_k=8,                  # diverse 50K candidates
    rerank_top_k=3,                         # full-data finalists
    rerank_cutoff_frames=3,                 # sequential walk-forward folds
    adaptive_depth_promotion=True,
    capability_pruning=True,
    search_max_features=8_000,
    random_state=42,                        # CatBoost and sampling seed
)
```

`random_state` is a reproducibility seed, not a trial count. KurveRSC uses the
same deterministic seed for competing graph configurations so stochastic model
behavior does not favor one shape over another.

The family lattice contains independent additions of `temporal`, `sequence`,
`conditional`, and `episode` to `base`, including their combinations. It does
not require a weak family to be present before a later family can be tested.
Depth 3 is limited to combinations of `base`, `temporal`, and `sequence`; wider
conditional and episode programs use depths 1 and 2.

At the default four-column budget, the forward beam executes at most 24 graph
shapes: up to four adaptive base variants, then at most 8, 6, 4, and 2
survivors across the successive family levels. The complete 72-shape lattice remains in the audit
trail with non-executed candidates marked `pruned`. A wider budget is opt-in:
`feature_family_max_column_options=(4, 8)` adds another 72 potential records,
but only the raw narrow-budget winner and the complexity-aware narrow-budget
recommendation are promoted from four to eight source columns (with the next
score-ranked shape filling the second slot when they are identical). That
expanded funnel normally materializes at most 28 configurations rather than
exhaustively running all 144 potential combinations.

```text
default cap:       4 base + 8 singles + 6 pairs + 4 triples + 2 quadruples = 24
optional wide cap: top-2 complete narrow-cap shapes                          =  2
                                                                           ----
maximum materialized by the opt-in expanded funnel                          = 26
```

The default search is multi-fidelity. Beam-admitted configurations are first
screened with at most 10,000 rows per node. Eight structurally diverse
candidates are rebuilt and rescored with `sample_rows`: the raw and
complexity-aware leaders plus representatives of available families, deeper
propagation, and both annotation policies. The strongest three confirmed
shapes are then reranked over three complete relational cutoff folds before the
final graph program is selected. `result.results`,
`result.confirmation_results`, and `result.rerank_results` expose the three
audit trails separately.

Adaptive depth promotion evaluates both annotation policies at depth 1,
promotes only the stronger policy to depth 2, and admits depth 3 only when the
depth-2 gain exceeds both the task tolerance and validation uncertainty.
Capability pruning removes families that cannot produce operations for the
available graph schema. Finally, `search_max_features` uses the source-column
audit and observed parent widths to reject a predicted feature explosion before
its SQL is materialized. All three guards can be disabled independently.

Customize the stages with `max_depth`, `auto_annotate_options`, and
`feature_family_stages`, or pass explicit `graph_configs` to override the
frontier. Set `feature_family_max_column_options=(4, 8)` to opt into wider
refinement, or include `None` as a tier to test an uncapped finalist.
`feature_family_max_features_per_column` is a separate GraphReduce guardrail:
it prevents a single temporal or categorical source from expanding into an
unbounded number of derived SQL features. The propagation cap prevents each
already-derived column from branching again at every graph hop while retaining
its canonical continuation (`max→max`, `min→min`, `sum→sum`, `count→sum`, and
`avg→avg`). Inspect `result.feature_audit` to see every source column's role,
utility score, family rank, eligible budget tiers, and exclusion reason.

`semantic` uses automatic annotations when `auto_annotate_features=True` (or
caller-supplied GraphReduce annotations). `context` requires peer-group keys;
`Table.context_keys` supplies them directly, and the RelBench adapter derives
them from foreign keys other than the edge currently being reduced.

Every candidate holds the remaining node policy fixed: GraphReduce's native
1/3/4/7/14/30/60/90/180/365/730-day time-series periods (plus the compute
horizon when it exceeds 365 days) unless `infer_ts_periods=True`, categorical
cardinality threshold 20, categorical top-k 5, automatic text features disabled, and annotation
bounds 10 categorical columns, 4 gated numeric columns, and top-k 3. These settings are assigned to
each node explicitly so they are effective with GraphReduce 1.10.

### Optional TabPFN v3 estimator

CatBoost remains the default downstream estimator. Install the local TabPFN
integration and select v3 explicitly with:

```bash
pip install "kurversc[relbench,tabpfn]"
```

```python
result = kurversc.fit(
    **problem.fit_kwargs(),
    model_backend="tabpfn_v3",
    estimator_train_rows=10_000,
    model_params={
        "n_estimators": 2,
        "fit_mode": "low_memory",
    },
)
```

`estimator_train_rows` is applied consistently to sampled configuration
screening, full-history finalist fitting, and final train-plus-validation
fitting. Classification samples are stratified and deterministic. When the
TabPFN backend is selected without an explicit cap, KurveRSC defaults it to
10,000 rows. Graph materialization remains independent of this estimator-only
cap, and the fitted artifact can be replayed with `kurversc.predict(...)`.

By default, each search source—including labels—is exposed to GraphReduce
through a temporary DuckDB view capped at `sample_rows`. Set
`search_full_data=True` to evaluate every candidate against complete source
tables instead:

```python
result = kurversc.fit(
    parent_node=parent,
    label_node=labels,
    tables=tables,
    relationships=relationships,
    sample_rows=50_000,       # still used for ordinary sampled searches
    search_full_data=True,    # disables row sampling during config search
    full_training_frames=3,   # cutoff dates used for final frame ensembling
    infer_ts_periods=True,
    auto_text_features=False,
)
```

`search_full_data=True` uses complete rows at every eligible search cutoff
selected by `search_training_frames` for every configuration admitted by the
forward funnel. The winning
configuration is selected
directly from those validation scores unless temporal reranking is enabled,
and is then fit across the requested full-training cutoff dates. Adapters can
attach a separate connected `search_source` while retaining their uncapped
production source. A
new graph is created for every candidate because GraphReduce execution mutates
node state. If labels contain a timestamp, features are built at each label
cutoff; otherwise labels are split randomly (or by `split_column`) and the
current time is used as the feature cutoff.

Classification candidates use CatBoost and validation ROC AUC. Regression
candidates use CatBoost and validation MAE. The highest-performing candidate
is always retained as `best_trial`. KurveRSC also records feature count,
feature/model time, and an estimated validation-metric standard error. Trials
that add at least 2x as many features without improving beyond both the fixed
0.002 AUC / 0.5% relative MAE floor and the configured uncertainty threshold
are marked in `result.complexity_notes`. `recommended_trial` is the
lowest-feature candidate statistically indistinguishable from the raw winner;
`best_trial` remains the unpenalized validation winner. Set
`complexity_uncertainty_multiplier=0` to use only the fixed tolerances.

By default, rerank the three strongest confirmed finalists over three
walk-forward full-data cutoff folds:

```python
result = kurversc.fit(
    ...,
    rerank_top_k=3,
    rerank_cutoff_frames=3,
    rerank_stability_penalty=0.25,
)
```

The reranker learns and scores one cutoff frame at a time, releases it, and
then advances to the next fold. Classification maximizes mean ROC AUC minus
the configured standard-deviation penalty; regression minimizes mean MAE plus
that penalty. The raw stability-adjusted winner is selected; the complexity
guard remains a screening and audit mechanism but cannot override this
full-frame evidence. The audit trail is available as `result.rerank_results`.
Set `rerank_cutoff_frames=1` for a single full-data train-to-validation rerank;
the stability penalty is then zero because there is only one score.

</details>

<details>
<summary><strong>What the returned fitted model means</strong></summary>

`fit` has a nine-stage lifecycle:

1. Utility-rank source columns and record the capped feature-funnel audit.
2. Build beam-admitted candidates from sampled source views, or from complete
   source rows when `search_full_data=True`.
3. Rank candidates by one-frame validation ROC AUC or MAE and promote only the
   strongest graph shapes to broader source-column budgets.
4. Confirm a structurally diverse bounded candidate set at medium fidelity.
5. Rerank the three strongest confirmed candidates over sequential full-data
   walk-forward cutoff folds and select the raw stability-adjusted winner.
6. Freeze its exact GraphReduce operation plan and training-only feature schema.
7. Materialize one production cutoff at a time and fit an independent CatBoost
   model for that frame.
8. Score validation with the training-frame ensemble, then add independently
   fitted validation-frame models to the final train-plus-validation ensemble.
9. Replay the plan with `GraphReduce(train=False)` at test cutoffs and expose
   predictions as `result.test_predictions`. If an external `Labels` test
   split contains targets, KurveRSC also records a test score.

The resulting production artifact is `result.fitted_model`: selected
`GraphConfig`, frozen execution plan, ordered feature schema, CatBoost model,
and validation/test metadata. `result.model` returns its final CatBoost model;
`result.execution_plan` returns the production GraphReduce plan. Validation
and test never run feature inference or annotation again.

When `infer_ts_periods=True`, KurveRSC asks GraphReduce to infer
relationship-specific event-cadence windows. Each dated node or relationship
can then replace the initial `[7, 30, 90]` windows with compact, data-derived
lookbacks spanning the configured compute horizon. KurveRSC stores those
inferred periods inside the frozen execution plan and restores them during
validation, outer refit, and prediction; replay never re-infers them.

Replay the fitted artifact on another timestamped entity frame with the same
declarative graph metadata:

```python
predictions = kurversc.predict(
    result,
    parent_node=parent,
    prediction_node=kurversc.Labels(
        scoring_rows, key="customer_id", timestamp="timestamp"
    ),
    tables=tables,
    relationships=relationships,
)
```

The output preserves prediction-row order and adds a `prediction` column.

Point-in-time production training can use many frames. By default, every
configuration is screened on one frame at the latest eligible cutoff. With
`search_full_data=True`, that frame uses all available rows. Supply all valid
cutoffs through `GraphLabels.train_cutoffs`, or all timestamped rows through
`Labels`, then choose the incremental production frame count:

```python
result = kurversc.fit(
    ...,
    search_full_data=True,     # evaluate all candidates on complete rows
    full_training_frames=3,    # 3 evenly spaced available train cutoffs
)
```

`full_training_frames=None` (the default) uses every available training
cutoff. These are point-in-time graph frames, not partitions of raw event
tables: every frame sees the complete history allowed by its cutoff, and all
frames replay the selected operation plan. KurveRSC releases each materialized
feature frame before constructing the next one. Independent CatBoost models are
combined as an ensemble, so the final fit never concatenates those wide frames
in memory. When
`full_training_frames=1`, KurveRSC always uses the latest eligible training
cutoff. The search audit trail is available as `result.results`.

</details>

<details>
<summary><strong>Official RelBench tasks</strong></summary>

`load_relbench_problem` uses the production RelBench dataset, task tables,
date keys, primary keys, and foreign keys without adding task-specific feature
expressions:

```python
import kurversc

problem = kurversc.load_relbench_problem(
    "rel-stack",
    "user-badge",
    sample_rows=10_000,
    max_train_timestamps=1,
    max_enrichment_columns=8,
)
result = kurversc.fit(**problem.fit_kwargs(), sample_rows=10_000)
```

For a full-data configuration search followed by a three-cutoff production
fit, use:

```python
problem = kurversc.load_relbench_problem(
    "rel-stack",
    "user-badge",
    sample_rows=50_000,
    search_full_data=True,
    max_train_timestamps=3,
)
result = kurversc.fit(
    **problem.fit_kwargs(),
    sample_rows=50_000,
    search_full_data=True,
    full_training_frames=3,
    infer_ts_periods=True,
    auto_text_features=False,
)
```

This runs the beam-admitted graph configurations on complete rows at the latest
training cutoff, promotes only the strongest shapes to the wider source-column
budget, and fits the selected configuration across three cutoff dates while
retaining only one materialized feature frame.

Install the optional adapter with `pip install "kurversc[relbench]"`. The object
adapter `relbench_problem_from_objects(...)` accepts a task, an already-censored
RelBench database, and its train/validation tables; RelArena uses this path so
its official inner and outer database cutoffs remain authoritative.

Relational schemas do require keys. This adapter reads them from official
RelBench metadata; for ordinary files or database tables, provide them with
`Table` and `Relationship`. Self-referential/cyclic foreign keys are omitted
because GraphReduce currently uses an acyclic `DiGraph`; every reachable
acyclic foreign-key path is represented as its own node instance. Referenced
dimension tables reached through association/event tables are joined with
`reduce=False`; by default their projected feature attributes are capped at
eight, excluding high-cardinality free text. Pass
`max_enrichment_columns=None` to retain every dimension attribute.

For temporally meaningful relational evaluation, provide `Labels.timestamp`
and date columns on event tables. A dated parent is always filtered with
`parent.date <= Labels.timestamp` before feature inference and again through
GraphReduce's `do_filters_ops`. If the parent is a genuinely timeless entity
table, declare `Table(..., timeless=True)` explicitly; an omitted parent date
is otherwise rejected for temporal labels. Without event dates, KurveRSC
cannot distinguish historical features from future data.

</details>

<details>
<summary><strong>Local customer example</strong></summary>

[`examples/cust_data_future_order.py`](examples/cust_data_future_order.py)
contains a complete run for `/usr/local/lake/cust_data`. It derives train and
validation labels through GraphReduce for “places an order in the following
365 days,” declares
the customer root as explicitly timeless, supplies every primary/foreign key
and event date, and runs the default beam-pruned configuration funnel. The example enables
the `kurversc` logger at `INFO`, showing every attempted configuration, its
score/feature count/timing, and the selected configuration.

</details>

## Citation

If you use KurveRSC in research, please cite the
[KurveRSC technical report](docs/kurversc-staged-technical-report.pdf):

```bibtex
@techreport{madrigal2026kurversc,
  title       = {KurveRSC 0.2.0: Task-Conditioned Relational Signal Compression},
  author      = {Madrigal, Wes},
  institution = {Kurve AI},
  year        = {2026},
  month       = nov,
  url         = {https://github.com/kurveai/kurversc/blob/main/docs/kurversc-staged-technical-report.pdf}
}
```
