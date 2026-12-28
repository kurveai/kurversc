"""Rebuild the 21-task local Elo calculation from the report CSV and pinned archive."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
from relarena.evaluation import compute_leaderboard

here = Path(__file__).resolve().parent
results = list(csv.DictReader((here / "scores.csv").open(encoding="utf-8")))
name = "kurversc-2026-12-26"
items = []
for row in results:
    if row["protocol"] != "inherited":
        continue
    auc = row["metric"] == "AUROC"
    assert auc or row["metric"] == "MAE"
    items.append(
        dict(
            model=name,
            kind="system",
            dataset=row["dataset"],
            task=row["task"],
            metric="roc_auc" if auc else "mae",
            seed=0,
            selected=True,
            test_score=float(row["score"]) / (100 if auc else 1),
            time_total=float(row["seconds"]),
        )
    )
assert len(items) == len({(r["dataset"], r["task"]) for r in items}) == 21
archive = pd.read_csv(sys.argv[1], low_memory=False)
assert name not in set(archive.model)
combined = pd.concat([archive, pd.DataFrame(items)], ignore_index=True)
board = compute_leaderboard(combined).sort_values("elo", ascending=False, kind="stable")
assert len(board) == 21
ours = board.loc[name]
leader = board.drop(index=name).iloc[0]
report = dict(
    completed=len(items),
    rank=int(board.index.get_loc(name)) + 1,
    elo=float(ours.elo),
    leader=str(leader.name),
    top_other=float(leader.elo),
    gap=round(float(leader.elo - ours.elo), 1),
    wins=round(float(ours.winrate * 420), 3),
    other_wins=round(float(leader.winrate * 420), 3),
)
(here / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
