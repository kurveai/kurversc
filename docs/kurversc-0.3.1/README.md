# KurveRSC 0.3.1 on RelArena and RelBench v2

[Technical report](../../output/pdf/kurversc-0.3.1-technical-report.pdf) · [Task comparison](comparison.md) · [All scores](scores.csv) · [Local ranking](replay.json) · [Submission audit](https://github.com/wesmadrigal/relarena/blob/c9462576823003bc950e91a9dae9a4cd1095de52/README.md)

We scored 65 of 66 tasks on December 27–28, 2026. The six additional binary and regression forecasts all exceeded the strongest reported test mean in [Gu et al.](https://arxiv.org/pdf/2602.12606v2#page=20). Three used the registered settings and three needed the local resource changes below. These results support the same selection procedure on two more databases. They cover a single seed, two previously studied databases and no delayed requests.

Two runs of the registered worker on the original 21 tasks agreed on all 1,852,294 predictions. They gave **2,009.8 local Elo**, second of 21 in the archived field, 40.7 behind the leader. On H&M item sales the rejected histogram candidate’s calibration MAE shifted from 0.08072023 to 0.08069442. All other selection fields agreed. Independent reproduction by the RelArena maintainers is pending.

The native procedures performed less well. Across the 23 autocomplete tasks, four local results led, two tied to published precision and 17 trailed on the paper’s primary metric. [Five of the nine multiclass autocomplete runs](comparison.md#multiclass-predictions) predicted one class throughout. The 14 recommendation results measure a separate ranking experiment.

## Reproduce the measurements

The [harness checkout](https://github.com/wesmadrigal/relarena/tree/7932789bbfe94ce66f739d2cfa8e545064019d38) registers the dated system. Its locked extra pins [KurveRSC 0.3.1](https://pypi.org/project/kurversc/0.3.1/) and [GraphReduce 1.10.25](https://pypi.org/project/graphreduce/1.10.25/). The standalone package owns the forecasting procedure. The scripts in `replicate/` are measurement code for this report.

Use Python 3.12.10 and the [pinned CPU environment](https://github.com/wesmadrigal/relarena/blob/7932789bbfe94ce66f739d2cfa8e545064019d38/docs/models/kurversc-optimized.md). Run the following in the specified RelArena checkout.

```bash
uv sync --locked --all-packages --no-dev --group cpu --extra kurversc --python 3.12
export RELARENA="$PWD"
export PY="$RELARENA/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RUN_DIR="$(mktemp -d)"
export KURVERSC_SCRATCH_DIR="$RUN_DIR/scratch"
mkdir -p "$KURVERSC_SCRATCH_DIR"
```

Keep the run directory private. Use node-local storage. The measured machine had 48 GiB of RAM. Run one large task at a time. For each task check the process-tree RSS and sampled peak scratch in [scores.csv](scores.csv) and allow extra headroom for missed peaks, the data, exports and outputs. The 64 GiB recommendation for the original panel is insufficient for the largest new joins. One failed unpartitioned join used over 300 GiB of scratch. NFS cleanup remains untested.

The registered worker uses a DuckDB memory limit of 20 GiB, four threads and a 40,000-row request batch. The original 21 tasks and three new ones ran under these settings. The other three forecasts are local runs. Beer churn used 32 GiB and four threads. User churn and user count used 32 GiB and one thread. User count additionally used the existing date-partitioned GraphReduce path for every peer-rate join by setting `MAX_UNPARTITIONED_ROWS` to zero in a private child process. The [execution wrapper](replicate/resources.py) applies that change without modifying the installed distributions. We cannot establish numerical equivalence on the affected tasks because the default runs failed before scoring. [Forecast attempts](forecast-attempts.csv) lists the resource settings and outcomes of the six new forecasts, including failures. The list covers forecast worker invocations. An additional launch stopped during input preparation when macOS denied access to process sampling. It produced no fit or score.

Prepare the official [RelBench 2.1.2](https://relbench.stanford.edu/) database and task caches first. The forecast scripts use `download=False`. For a public task, load its database with `get_dataset(dataset, download=True)` from `relbench.datasets` and its task with `get_task(dataset, task, download=True)` from `relbench.tasks`. Autocomplete and ranking also accept the three official split Parquet files under `$RUN_DIR/splits/<dataset>/<task>/` if the task is absent from the cache. Keep the official order for sampling. The MIMIC-IV row is excluded.

From this report directory, use the task keys in [tasks.csv](tasks.csv). Each example below runs a separate experiment. The scripts use the task inventory and local input data. All scoring takes place after predictions have been written.

```bash
# Forecasts at the recorded settings, one task per process
"$PY" replicate/forecast.py rel-arxiv/paper-citation

# Native multiclass forecast
"$PY" replicate/category.py
"$PY" replicate/score.py rel-arxiv/author-category

# Native autocomplete
"$PY" replicate/rows.py rel-f1/results-position
"$PY" replicate/score.py rel-f1/results-position

# Historical recommendation diagnostic
"$PY" replicate/links.py predict rel-f1/driver-circuit-compete
"$PY" replicate/links.py score rel-f1/driver-circuit-compete
```

Each supervised fit uses CatBoost. The two native procedures use the package's `fit` and `predict` interfaces with a 10,000-row search budget, three search frames, base features and seed 42. The multiclass refits retain probability slots for classes missing from a sample. The autocomplete procedure uses the registered row mask and one-hop relationships. It bounds the train and validation samples before refitting and keeps every test request. The recommendation experiment uses a separate candidate generator and the package's CatBoost adapter at seed zero. Its MAP values depend on historical candidate coverage.

### How to read the data

- The [side-by-side comparison](comparison.md) uses the strongest test result shown in each appendix table, including simple baselines. Ranking references are transcribed from Table 20. The comparisons use the displayed precision and the paper's primary metric, including R² on regressions. The second regression table compares MAE. Run `python compare.py` here to rebuild the comparison from the score file and the published baselines.
- [scores.csv](scores.csv) contains one row per task. All AUROC, accuracy and MAP values are on a 0–100 scale. MAE uses each target's units. Higher is better except for MAE. The `r2` column uses the same frozen predictions as MAE. Empty cells indicate unavailable or inapplicable measurements.
- The `paper_` columns are published five-run means from [Gu et al., Tables 12–19](https://arxiv.org/pdf/2602.12606v2#page=19). They are descriptive references. The LightGBM column is a published comparison only. The six-task count gives each forecast one vote using the registered AUROC or MAE objective. The paper also reports R², which can favor a different method. The paper's two RateBeer autocomplete regression tables differ on the task name. The row uses the registry name and the MAE table's label.
- The `confirmation_` and `full_` bounds are paired validation gains in **raw** AUROC units (0–1) or MAE reductions. A missing interval can indicate no point gain. The `ci_` and `r2_` bounds are separate percentile intervals from 1,000 resamples of the six new tasks' test entities, with predictions fixed and bootstrap seed 42. They do not measure between-fit or between-database variation.
- For multiclass tasks, `predicted_classes` counts distinct top predictions and `observed_classes` counts distinct test labels. These are post-scoring diagnostics. The autocomplete learner uses CatBoost's [frequency counters](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic) with combinations limited to a single field and validation rows excluded from frequency counts.
- The `seconds` column measures a RelArena system call, a native run through prediction, or a ranking run through prediction, depending on the protocol. Only the 27 binary and numeric forecasts have whole-process timings and sampled process-tree memory and scratch usage. Process peaks are in GiB. The experiments overlapped in wall time and the host suspended overnight. Timing data should not be used to rank systems by speed.
- Prediction hashes cover the original prediction Parquet or ranking NPZ files. File serialization can vary across environments. The repeated forecast comparison uses aligned numeric values. The first 21-task run has [archived decision records](https://github.com/wesmadrigal/relarena/blob/c9462576823003bc950e91a9dae9a4cd1095de52/README.md). The `identical_selection` field compares serialized selection files and `same_recipe` compares the chosen proposal, weights and refit fields.
- Counts for the excluded clinical task come from the paper. The local split sizes differed and the database was unavailable. No substitute score enters a comparison.

### Rebuild the local ranking and report

The archived field in the pinned checkout matches [the base results at 80788a2](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv). The ranking script reads only the 21 inherited forecasts and **adds** the dated system. The archived October submission stays in the field.

```bash
"$PY" replay.py "$RELARENA/baseline_results/results.csv"
```

The typesetting source is [paper.tex](paper.tex) with [the results summary](conclusion.tex). With Python 3.12, ReportLab 4.4 and XeLaTeX (TeX Live with TeX Gyre fonts), run `python build.py` in this directory to regenerate the vector figures, tables and PDF. The [published PDF](../../output/pdf/kurversc-0.3.1-technical-report.pdf) is stored separately from the source.
