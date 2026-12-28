"""Compare scored rows against Gu et al. (arXiv 2602.12606v2), Tables 12–20."""

import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent
PAPER = "https://arxiv.org/pdf/2602.12606v2"
SECTIONS = {
    "transfer": "New binary and regression forecasts",
    "inherited": "Original RelArena forecasts",
    "multiclass": "Multiclass forecasting",
    "autocomplete": "Autocomplete",
    "link diagnostic": "Recommendation diagnostic",
}
PAGES = {12: 19, 13: 19, 14: 20, 15: 20, 16: 20, 17: 21, 18: 21, 19: 21, 20: 22}
# Include simple baselines when they lead or match the best reported mean.
R2 = {
    "rel-amazon/item-ltv": ("0.099", "Entity median"),
    "rel-amazon/review-rating": ("-0.014", "Mean"),
    "rel-stack/post-votes": ("0.294", "Entity mean"),
    "rel-trial/site-success": ("-0.001", "Mean"),
    "rel-trial/studies-enrollment": ("0", "All methods"),
}
MAP = {
    "rel-amazon/user-item-purchase": ("0.91", "GNN (4)"),
    "rel-amazon/user-item-rate": ("0.98", "GNN (4)"),
    "rel-amazon/user-item-review": ("0.63", "GNN (4)"),
    "rel-arxiv/paper-paper-cocitation": ("35.39", "ID-GNN (4)"),
    "rel-avito/user-ad-visit": ("3.92", "ID-GNN (4)"),
    "rel-f1/driver-circuit-compete": ("76.18", "ID-GNN (4)"),
    "rel-hm/user-item-purchase": ("2.91", "ID-GNN (4)"),
    "rel-ratebeer/user-beer-favorite": ("1.89", "ID-GNN (4)"),
    "rel-ratebeer/user-beer-liked": ("1.46", "ID-GNN (4)"),
    "rel-ratebeer/user-place-liked": ("1.85", "ID-GNN (4)"),
    "rel-stack/post-post-related": ("12.46", "ID-GNN (4)"),
    "rel-stack/user-post-comment": ("13.75", "ID-GNN (4)"),
    "rel-trial/condition-sponsor-run": ("11.36", "ID-GNN (2)"),
    "rel-trial/site-sponsor-run": ("19.04", "ID-GNN (4)"),
}


def comparison(row, metric):
    key = row["dataset"] + "/" + row["task"]
    protocol = row["protocol"]
    if metric.startswith("MAP"):
        return *MAP[key], 20
    if protocol == "inherited" and metric in ("AUROC", "MAE"):
        return None, "Not reported", None
    num = {"AUROC": 12, "Accuracy": 13, "R²": 14, "MAE": 15}[metric]
    if protocol != "autocomplete":
        num += 4
    suffix = "_r2" if metric == "R²" else ""
    methods = {
        s: Decimal(row["paper_" + s.lower() + suffix]) for s in ("LightGBM", "GNN")
    }
    best = (min if metric == "MAE" else max)(methods.values())
    name = " & ".join(n for n, v in methods.items() if v == best)
    if metric == "R²" and key in R2:
        score, name = R2[key]
        assert Decimal(score) >= best
        best = Decimal(score)
    if metric == "MAE" and key == "rel-amazon/review-rating":
        assert best == Decimal("0.547")
        name = "Median & LightGBM"
    if metric == "Accuracy" and key == "rel-salt/sales-office":
        assert best == Decimal("99.88")
        name = "Majority & GNN"
    return str(best), name, num


# Test accuracy of the paper's majority baseline in Tables 13 and 17.
MAJORITY = {
    "author-category": 9.09,
    "item-incoterms": 58.05,
    "item-plant": 59.69,
    "item-shippoint": 1.99,
    "sales-group": 0.75,
    "sales-incoterms": 56.63,
    "sales-office": 99.88,
    "sales-payterms": 0.47,
    "sales-shipcond": 4.91,
    "badges-class": 18.34,
}


def result(row, mae=False):
    metric = "R²" if row["metric"] == "MAE" and not mae else row["metric"]
    value = Decimal(row["r2" if metric == "R²" else "score"])
    assert value.is_finite()
    paper, method, num = comparison(row, metric)
    places = 3 if metric in ("R²", "MAE") else 2
    unit = Decimal(1).scaleb(-places)
    local = value.quantize(unit, rounding=ROUND_HALF_UP) + Decimal(0)
    gap = None
    if paper is not None:
        paper = Decimal(paper).quantize(unit)
        gap = (local - paper) * (1 if metric != "MAE" else -1)
    return dict(
        dataset=row["dataset"],
        task=row["task"],
        protocol=row["protocol"],
        metric=metric,
        raw=float(value),
        local=str(local),
        best=str(paper) if paper is not None else None,
        method=method,
        table=num,
        rows=int(row["test_rows"]),
        seed=int(row["seed"]),
        gap=None if gap is None else (f"{gap:+f}" if gap else str(abs(gap))),
    )


def counts(data):
    available = [Decimal(d["gap"]) for d in data if d["gap"] is not None]
    return [
        len(data),
        sum(x > 0 for x in available),
        available.count(0),
        sum(x < 0 for x in available),
        len(data) - len(available),
    ]


def block(data):
    yield "| Dataset | Task | Metric | Local | Paper best | Local edge | Best method | Table |"
    yield "|---|---|---|---:|---:|---:|---|---:|"
    for r in data:
        n = r["table"]
        ref = f"[{n}]({PAPER}#page={PAGES[n]})" if n else "—"
        a, b = r["local"], r["best"] or "—"
        if r["gap"] is not None:
            if Decimal(r["gap"]) > 0:
                a = "**" + a + "**"
            if Decimal(r["gap"]) < 0:
                b = "**" + b + "**"
        yield f"| {r['dataset']} | `{r['task']}` | {r['metric']} | {a} | {b} | {r['gap'] or '—'} | {r['method']} | {ref} |"


def run(source, export=None):
    with source.open() as f:
        rows = [r for r in csv.DictReader(f) if r["score"]]
    assert len(set((r["dataset"], r["task"]) for r in rows)) == len(rows)
    rows.sort(
        key=lambda r: (list(SECTIONS).index(r["protocol"]), r["dataset"], r["task"])
    )
    primary = [result(r) for r in rows]
    extra = [result(r, True) for r in rows if r["metric"] == "MAE"]
    classes = [
        dict(
            result(r),
            observed=int(r["observed_classes"]),
            predicted=int(r["predicted_classes"]),
            majority=MAJORITY[r["task"]],
        )
        for r in rows
        if r["metric"] == "Accuracy"
    ]
    if export:
        export.write_text(
            json.dumps(
                dict(scores=primary, mae=extra, classes=classes, paper=PAPER),
                ensure_ascii=False,
            )
        )
    lines = [
        "# KurveRSC 0.3.1 and the RelBench v2 baselines",
        "",
        f"**{len(rows)} of 66 tasks scored** on the official test splits with CatBoost. "
        "The new binary and regression forecasts give the closest comparison with the original RelArena system. "
        "The native multiclass and autocomplete runs use separate procedures. The 14 recommendation rows use a separate historical candidate ranker outside KurveRSC’s submission.",
        "",
        f"Each row compares one local seed with the strongest test result printed for that metric in [Gu et al., Tables 12–20]({PAPER}#page=19), including simple baselines. "
        "AUROC, accuracy and MAP are on a 0–100 scale. Regression uses R² here and [MAE](#regression-by-mean-absolute-error) separately. See [multiclass predictions](#multiclass-predictions) for the number of classes returned. "
        "**Positive edges favor the local run** after rounding both scores to the paper’s precision. A tie at that precision does not imply equal predictions. These comparisons are descriptive.",
        "",
        "| Procedure | Scored | Ahead | Tied | Behind | No paper value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, title in SECTIONS.items():
        group = [r for r in primary if r["protocol"] == key]
        print(key, counts(group))
        lines.append("| " + title + " | " + " | ".join(map(str, counts(group))) + " |")
    lines += [
        "",
        "The v2 appendix omits per-task AUROC for the original binary forecasts and MAE for the original regressions. Dashes keep them out of comparisons. The figures in parentheses after a GNN name give the layer count.",
    ]
    for key, title in SECTIONS.items():
        lines += ["", "## " + title, ""]
        if key == "transfer":
            lines += [
                "Three tasks ran at the registered settings. Beer churn and user churn needed higher memory limits. "
                + (
                    "User count also used date partitions for peer rates. "
                    if any(r["task"] == "user-count" for r in primary)
                    else ""
                )
                + "All used the same learner and selection rule.",
                "",
            ]
        if key == "autocomplete":
            lines += [
                "Tables 14 and 15 give the RateBeer regression different names. The registry and Table 15 identify it as `beer_ratings-total_score`.",
                "",
            ]
        lines += list(block(r for r in primary if r["protocol"] == key))
    lines += [
        "",
        "## Regression by mean absolute error",
        "",
        "Lower MAE is better. Here the edge is the paper value minus local MAE, in the target’s units. These use the same predictions as R² above and contribute no extra tasks.",
        "",
        *block(extra),
    ]
    lines += [
        "",
        "## Multiclass predictions",
        "",
        "The counts show distinct test labels and distinct top predictions. Five of the nine autocomplete runs returned the same class on every row. Majority is the published baseline in [Table 13](https://arxiv.org/pdf/2602.12606v2#page=19) or [Table 17](https://arxiv.org/pdf/2602.12606v2#page=21). A constant local prediction can differ from the paper’s chosen class. Accuracy is on a 0–100 scale.",
        "",
        "| Dataset | Task | Observed classes | Predicted classes | Local | Paper majority | Paper best |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in classes:
        lines.append(
            f"| {c['dataset']} | `{c['task']}` | {c['observed']} | {c['predicted']} | {c['local']} | {c['majority']:.2f} | {c['best']} |"
        )
    (HERE / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=HERE / "scores.csv")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    run(args.source, args.export)
