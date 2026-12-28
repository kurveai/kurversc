"""Build the report with Python 3.12, ReportLab 4.4, and XeLaTeX."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import tempfile
from math import ceil
from pathlib import Path

from compare import result
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

here = Path(__file__).resolve().parent
data = list(csv.DictReader((here / "scores.csv").open(encoding="utf-8")))
board = json.loads((here / "replay.json").read_text())
out = here / "kurversc-0.3.1-technical-report.pdf"
ink, muted, green, mist = "#14354B", "#435C6E", "#006D64", "#B6CBCD"


def group(mode):
    return [r for r in data if r["protocol"] == mode]


panel, new, auto, links = (
    group(s) for s in ("inherited", "transfer", "autocomplete", "link diagnostic")
)
[category] = group("multiclass")
assert len(data) == len({(r["dataset"], r["task"]) for r in data}) == 66
assert [len(x) for x in [panel, new, auto, links, group("blocked")]] == [
    21,
    6,
    23,
    14,
    1,
]
assert all(
    len(r["prediction_sha256"]) == 64 for r in data if r["protocol"] != "blocked"
)
assert all(r["seed"] == "0" and int(r["fits"]) > 0 for r in panel + new)
assert all(r["late_test_rows"] == "0" for r in new)
assert {r["dataset"] for r in panel if int(r["late_test_rows"])} == {"rel-f1"}
assert sum(int(r["test_rows"]) for r in panel) == 1852294
assert board["completed"] == 21 and 1 <= board["rank"] <= 21


def name(r):
    return r["dataset"].removeprefix("rel-")


def task(r):
    return r["task"].replace("_", r"\_")


def number(s, digits=2):
    return f"{float(s):,.{digits}f}" if s != "" else "--"


def value(r, field):
    d = 2 if r["metric"] != "MAE" else (5 if abs(float(r["score"])) < 0.1 else 4)
    return number(r[field], d)


def line(*cells):
    return " & ".join(cells) + r"\\" + "\n"


def metric_rows():
    for r in new:
        yield line(
            f"{name(r)} / {task(r)}"
            + (r"$^\ast$" if r["system"] != "kurversc-2026-12-26" else ""),
            r["metric"],
            number(r["test_rows"], 0),
            number(r["paper_lightgbm"], 3 if r["metric"] == "MAE" else 2),
            number(r["paper_gnn"], 3 if r["metric"] == "MAE" else 2),
            r"\resultvalue{" + value(r, "score") + "}",
        )
        if r["metric"] == "MAE":
            yield line(
                "",
                "$R^2$",
                "",
                number(r["paper_lightgbm_r2"], 3),
                number(r["paper_gnn_r2"], 3),
                r"\resultvalue{" + number(r["r2"], 3) + "}",
            )


def bound_rows():
    for row in new:
        auc = row["metric"] == "AUROC"

        def lower(field):
            return (
                number(float(row[field]) * (100 if auc else 1), 4)
                if row[field]
                else "--"
            )

        yield line(
            task(row),
            "AUROC points" if auc else "MAE",
            lower("confirmation_lower"),
            lower("full_lower"),
            "Reference" if row["selected"] == "reference" else "Proposal",
        )


def panel_rows():
    for r in panel:
        auc = r["metric"] == "AUROC"
        yield line(
            name(r),
            task(r),
            number(r["test_rows"], 0),
            number(r["score"], 3) if auc else "--",
            "--" if auc else value(r, "score"),
            "Reference" if r["selected"] == "reference" else "Proposal",
        )


def native_rows():
    for r in sorted(auto, key=lambda r: (r["metric"], r["dataset"], r["task"])):
        yield line(
            name(r),
            task(r),
            number(r["test_rows"], 0),
            r["metric"],
            value(r, "score"),
            number(result(r, mae=True)["best"], 3 if r["metric"] == "MAE" else 2),
        )


def link_rows():
    for r in links:
        yield line(
            name(r),
            task(r),
            number(r["test_rows"], 0),
            r["metric"].split("@")[1],
            number(r["score"], 2),
            number(result(r)["best"], 2),
        )


def total(rows, key):
    return sum(float(r[key]) for r in rows)


def resource_rows():
    for title, rows in [("RelArena repeat", panel), ("Additional forecasts", new)]:
        yield line(
            title,
            number(total(rows, "fits"), 0),
            number(total(rows, "seconds") / 3600),
            number(max(float(r["tree_peak_gib"]) for r in rows)),
            number(max(float(r["scratch_peak_gib"]) for r in rows)),
        )


def macros():
    driver = next(r for r in panel if r["task"] == "driver-position")
    pairs = dict(
        localelo=number(board["elo"], 1),
        localrank={1: "first", 2: "second", 3: "third"}.get(
            board["rank"], str(board["rank"])
        ),
        leaderelo=number(board["top_other"], 1),
        wins=number(board["wins"], 0),
        positionmae=number(driver["score"], 6),
        categoryaccuracy=number(category["score"]),
    )
    for key, val in pairs.items():
        yield "\\newcommand{\\" + key + "}{" + val + "}\n"


def admissions():
    def count(rows):
        return sum(r["selected"] != "reference" for r in rows)

    a, b = count(panel), count(new)
    return (
        f"The proposal replaced the reference on {a} of the 21 original tasks and {b} of the six "
        "additional forecasts. The data file lists each nominee and the evidence used for its decision. "
        "A positive result in just one column is insufficient."
    )


def repeat():
    changed = int(total(panel, "changed_predictions"))
    same = sum(r["same_recipe"] == "True" for r in panel)
    exact = sum(r["identical_selection"] == "True" for r in panel)
    return (
        f"Across two independent invocations of version 0.3.1 on this machine, {changed:,} of "
        f"1,852,294 aligned values changed. The runs agreed on the chosen recipe, fields and "
        f"weights for {same} of 21 tasks. They produced byte-identical selection files for {exact} of 21."
    )


class Figure(Canvas):
    def label(self, x, y, text, size=9, color=ink, bold=False, right=False):
        self.setFillColor(HexColor(color))
        self.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        method = self.drawRightString if right else self.drawString
        method(x, y, text)

    def segment(self, x, y, end_x, end_y, color=mist, width=1):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.line(x, y, end_x, end_y)

    def dot(self, x, y, size=3.3, color=green):
        self.setFillColor(HexColor(color))
        self.circle(x, y, size, stroke=0, fill=1)


def transfer_figure(path):
    canvas = Figure(str(path), pagesize=(486, 163), invariant=1)
    for metric, header, y in [
        ("AUROC", "AUROC gain in percentage points", 151),
        ("MAE", "Reduction in MAE as a percentage of the GNN mean", 54),
    ]:
        rows = [r for r in new if r["metric"] == metric]
        points = []
        for r in rows:
            mu = float(r["paper_gnn"])
            scale = 1 if metric == "AUROC" else -100 / mu
            delta, a, b = [
                scale * (float(r[c]) - mu) for c in ["score", "ci_low", "ci_high"]
            ]
            points.append((task(r), delta, min(a, b), max(a, b)))
        extent = max(1, ceil(max(max(abs(a), abs(b)) for _, _, a, b in points)))

        def x(diff):
            return 220 + 103 * diff / extent

        canvas.label(0, y, header, bold=True)
        canvas.label(486, y, "Gain   [95% range]", color=muted, right=True)
        canvas.segment(x(0), y - 7, x(0), y - 17 * len(rows) - 6, muted, 0.8)
        for i, (label, delta, a, b) in enumerate(points):
            h = y - 17 * (i + 1) - 1
            color = green if delta >= 0 else "#9C4B26"
            canvas.label(0, h - 3, label, size=9)
            canvas.segment(x(-extent), h, x(extent), h, "#D9E6E8", 0.5)
            canvas.segment(x(a), h, x(b), h, color, 1.7)
            for z in (a, b):
                canvas.segment(x(z), h - 2.5, x(z), h + 2.5, color)
            canvas.dot(x(delta), h, color=color)
            canvas.label(
                486,
                h - 3,
                f"{delta:+.2f}   [{a:+.2f}, {b:+.2f}]",
                9.1,
                color,
                True,
                True,
            )
    canvas.save()


def clock_figure(path):
    canvas = Figure(str(path), pagesize=(486, 99), invariant=1)
    for p, title in [(110, "Inner cutoff"), (293, "Outer cutoff")]:
        canvas.segment(p, 85, p, 11, mist, 0.9)
        canvas.label(p + 6, 87, title, size=8.7, color=muted, bold=True)
    for y, title, segments in [
        (63, "Selection", [(104, "Train", green), (287, "Validate the proposal", ink)]),
        (
            34,
            "Refit",
            [
                (287, "Train + mature validation outcomes", green),
                (484, "Predict masked test requests", ink),
            ],
        ),
    ]:
        canvas.label(0, y - 3, title, bold=True)
        start = 67
        for end, text, color in segments:
            canvas.segment(start, y + 7, end, y + 7, color, 2.2)
            canvas.label(start + 2, y - 6, text, size=8.7, color=color)
            start = end + 12
    canvas.segment(67, 11, 484, 11, muted, 0.8)
    canvas.segment(479, 14, 484, 11, muted, 0.8)
    canvas.segment(479, 8, 484, 11, muted, 0.8)
    canvas.label(67, 0.5, "Past", size=8, color=muted)
    canvas.label(484, 0.5, "Time", size=8, color=muted, right=True)
    canvas.save()


def build():
    with tempfile.TemporaryDirectory() as path:
        temp = Path(path)
        for f in ("paper.tex", "conclusion.tex", "resource-note.tex"):
            shutil.copy(here / f, temp)
        for k, fn in dict(
            transfer=metric_rows,
            inherited=panel_rows,
            autocomplete=native_rows,
            links=link_rows,
            bounds=bound_rows,
            resources=resource_rows,
            measures=macros,
            admissions=admissions,
            repeat=repeat,
        ).items():
            (temp / (k + ".tex")).write_text("".join(fn()), encoding="utf-8")
        paper = (temp / "paper.tex").read_text(encoding="utf-8")
        for key in (
            "inherited",
            "transfer",
            "autocomplete",
            "links",
            "resources",
            "bounds",
        ):
            body = (temp / (key + ".tex")).read_text(encoding="utf-8")
            paper = paper.replace(r"\input{" + key + ".tex}", body.rstrip())
        (temp / "paper.tex").write_text(paper, encoding="utf-8")
        transfer_figure(temp / "transfer.pdf")
        clock_figure(temp / "clocks.pdf")
        for _ in range(2):
            run = subprocess.run(
                [
                    "xelatex",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "paper.tex",
                ],
                cwd=temp,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if run.returncode:
                raise RuntimeError(run.stdout[-2000:])
        for entry in run.stdout.splitlines():
            if "Warning" in entry or "Overfull" in entry or "Output written" in entry:
                print(entry)
        shutil.copy(temp / "paper.pdf", out)


if __name__ == "__main__":
    build()
