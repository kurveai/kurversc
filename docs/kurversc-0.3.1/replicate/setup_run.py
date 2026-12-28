"""Utilities for the RelBench 2.1.2 experiments. Use a private working directory."""

import csv
import os
from pathlib import Path

q = Path(os.environ["RUN_DIR"]).resolve()
q.mkdir(parents=True, exist_ok=True)
inventory = Path(__file__).resolve().parents[1] / "tasks.csv"
rows = {
    r["dataset"] + "/" + r["task"]: r
    for r in csv.DictReader(inventory.open(encoding="utf-8"))
}
counts = {
    k: tuple(int(r[s + "_rows"]) for s in ("train", "val", "test"))
    for k, r in rows.items()
}
auto = {k for k, r in rows.items() if r["protocol"] == "autocomplete"}


def save(file, data):
    tmp = file.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_text(data)
    tmp.replace(file)
