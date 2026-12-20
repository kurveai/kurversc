"""Render the README's 21-task release comparison with Python and rsvg-convert."""

import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "docs/assets/kurversc-relarena-reproduction-20261105.json"
NEW = ROOT / "docs/kurversc-0.3.0/benchmark.csv"
FIGURE = ROOT / "output/figures/kurversc-task-resources"
INK, MUTED, OLD_COLOR, NEW_COLOR = "#132D42", "#455E6E", "#9C4528", "#006B62"
SETS = {"hm": "H&M", "f1": "F1"}


def measurements():
    """Join by full task key, keeping the two runs' memory and time scopes."""
    old = {(r["dataset"], r["task"]): r for r in json.loads(OLD.read_text())["tasks"]}
    with NEW.open(newline="") as f:
        new = list(csv.DictReader(f))
    if len(old) != 21 or len(new) != 21:
        raise ValueError("Expected 21 tasks from each run")
    for row in new:
        name, task = row["dataset"], row["task"]
        a = old.pop((name, task))
        if not math.isclose(a["current"], float(row["kurversc_0_2_0"]), abs_tol=1e-12):
            raise ValueError(f"Check baseline for {name} / {task}")
        key = name.removeprefix("rel-")
        yield (
            SETS.get(key, key.title()),
            task,
            a["application_seconds"] / 60,
            float(row["worker_seconds"]) / 60,
            a["slurm_maxrss_gib"],
            float(row["peak_rss_gib"]),
        )


def render(rows):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 1140" width="1120" height="1140" role="img" aria-labelledby="title desc">',
        '<title id="title">KurveRSC runtime and peak RAM on 21 tasks</title>',
        '<desc id="desc">Two paired dot plots compare 0.2.0 and 0.3.0. Each horizontal scale is logarithmic. Lower is better.</desc>',
        '<rect width="1120" height="1140" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    add = parts.append

    def text(x, y, value, size=17, color=INK, bold=False, anchor="start"):
        add(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def line(x, y, x2, y2, color="#D9E4E7", width=1):
        add(f'<path d="M{x},{y} L{x2},{y2}" stroke="{color}" stroke-width="{width}"/>')

    def pair(a, b, y):
        offset = 6 if abs(a - b) < 12 else 0
        line(a, y - offset, b, y + offset, "#9DB3BA", 3)
        add(
            f'<rect x="{a - 5}" y="{y - 5 - offset}" width="10" height="10" rx="1" fill="{OLD_COLOR}"/>'
        )
        add(
            f'<circle cx="{b}" cy="{y + offset}" r="6" stroke="white" stroke-width="1" fill="{NEW_COLOR}"/>'
        )

    text(30, 43, "KurveRSC   /   Runtime and peak RAM by task", 31, bold=True)
    text(
        30,
        74,
        "21 tasks across 7 datasets    •    Equal weight per task    •    Lower is better",
        18,
        MUTED,
    )
    add('<rect x="28" y="97" width="1064" height="101" rx="10" fill="#EFF6F6"/>')
    line(558, 114, 558, 181, "#C6D9DC")
    for x, index, label, unit in (
        (50, 2, "MEAN RUNTIME", "min"),
        (585, 4, "MEAN PEAK RAM", "GiB"),
    ):
        old, new = [mean(r[i] for r in rows) for i in (index, index + 1)]
        text(x, 128, label, 15, MUTED, True)
        text(x, 174, f"{old:.1f}", 36, OLD_COLOR, True)
        text(x + 114, 172, "→", 30, MUTED)
        text(x + 160, 174, f"{new:.1f} {unit}", 36, NEW_COLOR, True)
        text(
            x + 472,
            171,
            f"{100 * (1 - new / old):.1f}% lower",
            19,
            NEW_COLOR,
            True,
            "end",
        )

    # Paired marks use a log scale. Each value also has a printed number.
    axes = (
        (304, 520, 590, 667, (0.5, 2, 10, 50, 250, 800), "Runtime  (minutes)"),
        (723, 939, 1005, 1082, (1, 4, 16, 64, 200, 512), "Peak RAM  (GiB)"),
    )
    text(30, 240, "Dataset", 17, bold=True)
    text(122, 240, "Task", 17, bold=True)
    for x1, x2, v1, v2, ticks, title in axes:
        text(x1, 240, title, 18, bold=True)
        text(v1, 240, "0.2.0", 17, OLD_COLOR, True, "end")
        text(v2, 240, "0.3.0", 17, NEW_COLOR, True, "end")
    for n, row in enumerate(rows):
        if n and row[0] != rows[n - 1][0]:
            line(28, 284 + n * 35, 1092, 284 + n * 35, "#C8D8DB", 1.5)
        y = 307 + n * 35
        if n == 0 or row[0] != rows[n - 1][0]:
            text(30, y, row[0], 17, bold=True)
        text(122, y, row[1])
    for i, (x1, x2, v1, v2, ticks, _) in enumerate(axes):

        def scale(value):
            return round(
                x1
                + (x2 - x1)
                * math.log(value / ticks[0])
                / math.log(ticks[-1] / ticks[0]),
                2,
            )

        for tick in ticks:
            x = scale(tick)
            line(x, 284, x, 1019, "#E3EBEE")
            text(x, 270, tick, 14, MUTED, False, "middle")
        for n, row in enumerate(rows):
            a, b = row[2 + i * 2 : 4 + i * 2]
            y = 307 + n * 35
            pair(scale(a), scale(b), y - 6)
            text(v1, y, f"{a:.1f}" if i == 0 else str(a), 17, OLD_COLOR, False, "end")
            text(v2, y, f"{b:.2f}", 17, NEW_COLOR, True, "end")
    line(28, 284, 1092, 284)
    line(28, 1019, 1092, 1019)
    add(f'<rect x="30" y="1040" width="11" height="11" fill="{OLD_COLOR}"/>')
    text(
        52,
        1052,
        "0.2.0   November 5, 2026  ·  CPU hosts  ·  application time and Slurm MaxRSS",
        17,
        OLD_COLOR,
        True,
    )
    add(f'<circle cx="35.5" cy="1075" r="6" fill="{NEW_COLOR}"/>')
    text(
        52,
        1081,
        "0.3.0   December 20, 2026  ·  Mac, four threads  ·  worker time and sampled peak RSS",
        17,
        NEW_COLOR,
        True,
    )
    text(
        30,
        1118,
        "Both axes use a log scale. Hardware and measurement scope differed between runs.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    svg = FIGURE.with_suffix(".svg")
    svg.write_text(render(list(measurements())), encoding="utf-8")
    subprocess.run(
        [
            "rsvg-convert",
            "--width",
            "2240",
            "--output",
            FIGURE.with_suffix(".png"),
            svg,
        ],
        check=True,
    )
