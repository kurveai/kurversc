"""One bounded, validation-only search over historical training cohorts."""

from dataclasses import dataclass

import numpy as np

from . import compact_history, fast_search, fast_selection, recovery_context
from .snapshot_context import cohort_supports


@dataclass(frozen=True)
class Search:
    width: int = 128
    rank_rows: int = 20000
    distance_width: int = 16
    weight: float = 0.25

    def __post_init__(self):
        if not (
            0 < self.distance_width <= self.width <= 1024
            and self.rank_rows >= 2
            and 0 < self.weight <= 1
        ):
            raise ValueError("Invalid search budget")

    def columns(self, task, matrix, train, pool, categorical, *, threads):
        """Use the existing training-only, bounded column ranker once per origin."""
        rank = recovery_context.draw(task, train, pool, self.rank_rows, 0)
        x = (
            matrix.iloc[rank]
            .drop(columns=list(set(categorical).intersection(matrix)))
            .select_dtypes(include="number")
        )
        return compact_history.select_numeric(
            task, x, train.iloc[rank], width=self.width, threads=threads
        )

    def predictions(
        self,
        source,
        matrix,
        train,
        pool,
        cutoff,
        columns,
        learner,
        budget,
        *,
        selected=None,
    ):
        """Only use mature input rows. Query rows are passed directly to inference."""
        if (
            len(pool) > budget.context_rows
            or len(matrix) <= len(train)
            or not columns
            or not matrix.index[: len(train)].equals(train.index)
        ):
            raise ValueError("Check the row and column budgets and matrix alignment")
        t = source.task
        if set(columns).intersection([t.entity_col, t.time_col, t.target_col]) or len(
            set(columns)
        ) != len(columns):
            raise ValueError("Keys, targets and duplicate columns are ineligible")
        fields = matrix.columns.get_indexer(columns[: self.distance_width])
        if (fields < 0).any():
            raise ValueError("Unknown distance inputs")
        controls = cohort_supports(
            source, train, matrix.iloc[: len(train), fields], pool, cutoff
        )
        if selected is not None:
            names = ("newer", "older") if selected == "separate" else (selected,)
            if not set(names).issubset(controls):
                return {}, {}
            controls = {k: controls[k] for k in names}
        results, audits, cache = {}, {}, {}
        for arm, rows in controls.items():
            token = rows.tobytes()
            if token not in cache:
                pred, audit = fast_search.predict(
                    learner, t, matrix, train, columns, (), rows, budget
                )
                cache[token] = arm
                results[arm], audits[arm] = pred, audit
            else:
                results[arm] = results[cache[token]]
                audits[arm] = {"reused": cache[token]}
        if {"newer", "older"}.issubset(results):
            results["separate"] = 0.5 * (results["newer"] + results["older"])
        if selected is not None:
            results = {selected: results[selected]}
        return results, audits

    def mix(self, reference, predictions):
        return (1 - self.weight) * np.asarray(reference) + self.weight * np.asarray(
            predictions
        )

    def nominate(self, source, evaluation, reference, predictions):
        """Nominate once on calibration entities, before paired confirmation."""
        t = source.task
        mask = fast_selection.calibration_mask(evaluation[t.entity_col].to_numpy())
        y = evaluation[t.target_col].to_numpy()[mask]
        if not mask.any() or (
            t.definition.kind == "classification" and len(np.unique(y)) < 2
        ):
            return None, {}
        base = source.metric(y, np.asarray(reference)[mask])
        sign = 1 if t.definition.kind == "classification" else -1
        gains = {
            name: float(
                sign * (source.metric(y, self.mix(reference, pred)[mask]) - base)
            )
            for name, pred in predictions.items()
        }
        best = max(gains, key=gains.get, default=None)
        return (best if best is not None and gains[best] > 0 else None), gains
