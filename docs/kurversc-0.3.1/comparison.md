# KurveRSC 0.3.1 and the RelBench v2 baselines

**65 of 66 tasks scored** on the official test splits with CatBoost. The new binary and regression forecasts give the closest comparison with the original RelArena system. The native multiclass and autocomplete runs use separate procedures. The 14 recommendation rows use a separate historical candidate ranker outside KurveRSC’s submission.

Each row compares one local seed with the strongest test result printed for that metric in [Gu et al., Tables 12–20](https://arxiv.org/pdf/2602.12606v2#page=19), including simple baselines. AUROC, accuracy and MAP are on a 0–100 scale. Regression uses R² here and [MAE](#regression-by-mean-absolute-error) separately. See [multiclass predictions](#multiclass-predictions) for the number of classes returned. **Positive edges favor the local run** after rounding both scores to the paper’s precision. A tie at that precision does not imply equal predictions. These comparisons are descriptive.

| Procedure | Scored | Ahead | Tied | Behind | No paper value |
|---|---:|---:|---:|---:|---:|
| New binary and regression forecasts | 6 | 6 | 0 | 0 | 0 |
| Original RelArena forecasts | 21 | 7 | 0 | 2 | 12 |
| Multiclass forecasting | 1 | 0 | 0 | 1 | 0 |
| Autocomplete | 23 | 4 | 2 | 17 | 0 |
| Recommendation diagnostic | 14 | 3 | 0 | 11 | 0 |

The v2 appendix omits per-task AUROC for the original binary forecasts and MAE for the original regressions. Dashes keep them out of comparisons. The figures in parentheses after a GNN name give the layer count.

## New binary and regression forecasts

Three tasks ran at the registered settings. Beer churn and user churn needed higher memory limits. User count also used date partitions for peer rates. All used the same learner and selection rule.

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-arxiv | `author-publication` | R² | **0.260** | 0.249 | +0.011 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-arxiv | `paper-citation` | AUROC | **82.89** | 82.50 | +0.39 | GNN | [16](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `beer-churn` | AUROC | **82.30** | 78.67 | +3.63 | GNN | [16](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `brewer-dormant` | AUROC | **83.71** | 80.51 | +3.20 | GNN | [16](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `user-churn` | AUROC | **97.11** | 94.27 | +2.84 | GNN | [16](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `user-count` | R² | **0.759** | 0.625 | +0.134 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |

## Original RelArena forecasts

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-amazon | `item-churn` | AUROC | 82.92 | — | — | Not reported | — |
| rel-amazon | `item-ltv` | R² | **0.280** | 0.099 | +0.181 | Entity median | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-amazon | `user-churn` | AUROC | 71.14 | — | — | Not reported | — |
| rel-amazon | `user-ltv` | R² | **0.293** | 0.172 | +0.121 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-avito | `ad-ctr` | R² | **0.210** | -0.001 | +0.211 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-avito | `user-clicks` | AUROC | 65.84 | — | — | Not reported | — |
| rel-avito | `user-visits` | AUROC | 67.02 | — | — | Not reported | — |
| rel-event | `user-attendance` | R² | **0.036** | 0.003 | +0.033 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-event | `user-ignore` | AUROC | 85.86 | — | — | Not reported | — |
| rel-event | `user-repeat` | AUROC | 78.82 | — | — | Not reported | — |
| rel-f1 | `driver-dnf` | AUROC | 73.96 | — | — | Not reported | — |
| rel-f1 | `driver-position` | R² | **0.196** | 0.068 | +0.128 | LightGBM | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-f1 | `driver-top3` | AUROC | 81.39 | — | — | Not reported | — |
| rel-hm | `item-sales` | R² | **0.726** | 0.215 | +0.511 | GNN | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-hm | `user-churn` | AUROC | 71.27 | — | — | Not reported | — |
| rel-stack | `post-votes` | R² | **0.334** | 0.294 | +0.040 | Entity mean | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-stack | `user-badge` | AUROC | 88.93 | — | — | Not reported | — |
| rel-stack | `user-engagement` | AUROC | 90.55 | — | — | Not reported | — |
| rel-trial | `site-success` | R² | -0.338 | **-0.001** | -0.337 | Mean | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-trial | `study-adverse` | R² | 0.181 | **0.307** | -0.126 | LightGBM | [18](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-trial | `study-outcome` | AUROC | 74.59 | — | — | Not reported | — |

## Multiclass forecasting

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-arxiv | `author-category` | Accuracy | 45.44 | **50.74** | -5.30 | GNN | [17](https://arxiv.org/pdf/2602.12606v2#page=21) |

## Autocomplete

Tables 14 and 15 give the RateBeer regression different names. The registry and Table 15 identify it as `beer_ratings-total_score`.

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-amazon | `review-rating` | R² | -0.330 | **-0.014** | -0.316 | Mean | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-avito | `searchinfo-isuserloggedon` | AUROC | 60.81 | **73.00** | -12.19 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-avito | `searchstream-click` | AUROC | **66.54** | 55.92 | +10.62 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-event | `event_interest-interested` | AUROC | **55.03** | 49.57 | +5.46 | LightGBM | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-event | `event_interest-not_interested` | AUROC | 23.74 | **60.40** | -36.66 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-event | `users-birthyear` | R² | **0.005** | -0.030 | +0.035 | GNN | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-f1 | `qualifying-position` | R² | 0.004 | **0.015** | -0.011 | GNN | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-f1 | `results-position` | R² | **0.497** | 0.394 | +0.103 | GNN | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-hm | `transactions-price` | R² | 0.362 | **0.736** | -0.374 | GNN | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `beer_ratings-total_score` | R² | 0.293 | **0.394** | -0.101 | GNN | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-salt | `item-incoterms` | Accuracy | 58.05 | **69.36** | -11.31 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `item-plant` | Accuracy | 59.69 | **99.46** | -39.77 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `item-shippoint` | Accuracy | 59.84 | **98.39** | -38.55 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `sales-group` | Accuracy | 11.77 | **15.76** | -3.99 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `sales-incoterms` | Accuracy | 56.63 | **62.23** | -5.60 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `sales-office` | Accuracy | 99.88 | 99.88 | 0.00 | Majority & GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `sales-payterms` | Accuracy | 33.19 | **37.47** | -4.28 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-salt | `sales-shipcond` | Accuracy | 51.63 | **56.85** | -5.22 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-stack | `badges-class` | Accuracy | 79.15 | **82.83** | -3.68 | GNN | [13](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-trial | `eligibilities-adult` | AUROC | 56.52 | **93.73** | -37.21 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-trial | `eligibilities-child` | AUROC | 57.72 | **87.25** | -29.53 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |
| rel-trial | `studies-enrollment` | R² | 0.000 | 0.000 | 0.000 | All methods | [14](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-trial | `studies-has_dmc` | AUROC | 75.08 | **75.72** | -0.64 | GNN | [12](https://arxiv.org/pdf/2602.12606v2#page=19) |

## Recommendation diagnostic

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-amazon | `user-item-purchase` | MAP@10 | 0.61 | **0.91** | -0.30 | GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-amazon | `user-item-rate` | MAP@10 | 0.68 | **0.98** | -0.30 | GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-amazon | `user-item-review` | MAP@10 | 0.35 | **0.63** | -0.28 | GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-arxiv | `paper-paper-cocitation` | MAP@10 | 17.95 | **35.39** | -17.44 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-avito | `user-ad-visit` | MAP@12 | 2.16 | **3.92** | -1.76 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-f1 | `driver-circuit-compete` | MAP@10 | 58.54 | **76.18** | -17.64 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-hm | `user-item-purchase` | MAP@12 | **2.94** | 2.91 | +0.03 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-ratebeer | `user-beer-favorite` | MAP@10 | 0.83 | **1.89** | -1.06 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-ratebeer | `user-beer-liked` | MAP@10 | 0.73 | **1.46** | -0.73 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-ratebeer | `user-place-liked` | MAP@10 | 0.37 | **1.85** | -1.48 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-stack | `post-post-related` | MAP@100 | 2.52 | **12.46** | -9.94 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-stack | `user-post-comment` | MAP@100 | 1.64 | **13.75** | -12.11 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-trial | `condition-sponsor-run` | MAP@10 | **11.50** | 11.36 | +0.14 | ID-GNN (2) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |
| rel-trial | `site-sponsor-run` | MAP@10 | **22.44** | 19.04 | +3.40 | ID-GNN (4) | [20](https://arxiv.org/pdf/2602.12606v2#page=22) |

## Regression by mean absolute error

Lower MAE is better. Here the edge is the paper value minus local MAE, in the target’s units. These use the same predictions as R² above and contribute no extra tasks.

| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |
|---|---|---|---:|---:|---:|---|---:|
| rel-arxiv | `author-publication` | MAE | **0.487** | 0.513 | +0.026 | GNN | [19](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-ratebeer | `user-count` | MAE | **6.085** | 7.374 | +1.289 | GNN | [19](https://arxiv.org/pdf/2602.12606v2#page=21) |
| rel-amazon | `item-ltv` | MAE | 41.355 | — | — | Not reported | — |
| rel-amazon | `user-ltv` | MAE | 13.763 | — | — | Not reported | — |
| rel-avito | `ad-ctr` | MAE | 0.032 | — | — | Not reported | — |
| rel-event | `user-attendance` | MAE | 0.240 | — | — | Not reported | — |
| rel-f1 | `driver-position` | MAE | 3.850 | — | — | Not reported | — |
| rel-hm | `item-sales` | MAE | 0.033 | — | — | Not reported | — |
| rel-stack | `post-votes` | MAE | 0.062 | — | — | Not reported | — |
| rel-trial | `site-success` | MAE | 0.352 | — | — | Not reported | — |
| rel-trial | `study-adverse` | MAE | 34.711 | — | — | Not reported | — |
| rel-amazon | `review-rating` | MAE | 0.549 | **0.547** | -0.002 | Median & LightGBM | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-event | `users-birthyear` | MAE | **5.139** | 5.224 | +0.085 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-f1 | `qualifying-position` | MAE | **5.066** | 5.312 | +0.246 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-f1 | `results-position` | MAE | **2.911** | 3.139 | +0.228 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-hm | `transactions-price` | MAE | 0.010 | **0.004** | -0.006 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-ratebeer | `beer_ratings-total_score` | MAE | 0.352 | **0.323** | -0.029 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |
| rel-trial | `studies-enrollment` | MAE | 17626.186 | **17604.633** | -21.553 | GNN | [15](https://arxiv.org/pdf/2602.12606v2#page=20) |

## Multiclass predictions

The counts show distinct test labels and distinct top predictions. Five of the nine autocomplete runs returned the same class on every row. Majority is the published baseline in [Table 13](https://arxiv.org/pdf/2602.12606v2#page=19) or [Table 17](https://arxiv.org/pdf/2602.12606v2#page=21). A constant local prediction can differ from the paper’s chosen class. Accuracy is on a 0–100 scale.

| Dataset | Task | Observed classes | Predicted classes | Local | Paper majority | Paper best |
|---|---|---:|---:|---:|---:|---:|
| rel-arxiv | `author-category` | 49 | 28 | 45.44 | 9.09 | 50.74 |
| rel-salt | `item-incoterms` | 12 | 1 | 58.05 | 58.05 | 69.36 |
| rel-salt | `item-plant` | 34 | 1 | 59.69 | 59.69 | 99.46 |
| rel-salt | `item-shippoint` | 60 | 2 | 59.84 | 1.99 | 98.39 |
| rel-salt | `sales-group` | 326 | 19 | 11.77 | 0.75 | 15.76 |
| rel-salt | `sales-incoterms` | 12 | 1 | 56.63 | 56.63 | 62.23 |
| rel-salt | `sales-office` | 6 | 1 | 99.88 | 99.88 | 99.88 |
| rel-salt | `sales-payterms` | 107 | 5 | 33.19 | 0.47 | 37.47 |
| rel-salt | `sales-shipcond` | 42 | 6 | 51.63 | 4.91 | 56.85 |
| rel-stack | `badges-class` | 3 | 1 | 79.15 | 18.34 | 82.83 |
