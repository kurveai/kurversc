"""Optional sparse text ensemble over the frozen portable tabular selection."""

from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import (
    fast,
    fast_graph,
    fast_selection,
    learners,
    parent_features,
    portable_policy,
    recovery_context,
    recovery_search,
    recovery_text,
    signal_challengers as sc,
    temporal_policy,
)
from .portable_policy import challenge as challenge, forecast as forecast

PROFILE = "kurversc-0.3.0-portable-text"


def sources():
    return [
        *portable_policy.sources(),
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (parent_features, recovery_text, sc, temporal_policy)
        ),
    ]


@contextmanager
def _reader(phase):
    # The feature builder has already closed its database before the learner search.
    with TemporaryDirectory() as folder:
        g = fast_graph.SharedGraph(
            phase.source,
            phase.graph.phase,
            Path(folder) / "spill",
            threads=min(phase.threads, 4),
            memory="2GiB",
        )
        try:
            yield g
        finally:
            g.con.close()
            g.backing.cleanup()


def _origins(phase):
    t = phase.source.task
    tr, ev = phase.train, phase.evaluation
    clock = t.time_col
    if phase.graph.projected or ev[clock].nunique() != 1 or tr[clock].nunique() < 3:
        raise sc.ChallengerUnavailable(
            "Need complete training history and a single validation date"
        )
    latest = ev[clock].iloc[0]
    if latest > pd.Timestamp(phase.source.manifest["inner_cutoff"]):
        raise sc.ChallengerUnavailable("Delayed forecasts use snapshot replay")
    ready = (
        tr[t.label_available_at] if t.label_available_at else tr[clock] + t.timedelta
    )
    for origin in [latest, *sorted(tr[clock].unique(), reverse=True)[:2]]:
        ids = np.flatnonzero((tr[clock] < origin) & (ready <= origin))
        if origin == latest:
            if len(ids) != len(tr):
                raise sc.ChallengerUnavailable("Incomplete mature support")
            held = np.arange(len(tr), len(tr) + len(ev))
            query = ev
        else:
            held = np.flatnonzero(tr[clock] == origin)
            query = tr.iloc[held].reset_index(drop=True)
        train = tr.iloc[ids].reset_index(drop=True)
        if (
            len(train) < 2
            or len(query) < 2
            or (
                t.definition.kind == "classification"
                and min(train[t.target_col].nunique(), query[t.target_col].nunique())
                < 2
            )
        ):
            raise sc.ChallengerUnavailable("Insufficient historical outcomes")
        yield origin, train, query, np.r_[ids, held]


def _validate(phase, selection):
    t = phase.source.task
    specs = {k: recovery_search.Candidate(**v) for k, v in selection["specs"].items()}
    if any(s.estimator != "native" for s in specs.values()):
        raise sc.ChallengerUnavailable(
            "Text comparison requires direct tabular forecasts"
        )
    budget = phase.graph.budget
    keys = [t.entity_col, t.time_col]
    menu = sc.challenger_menu(support=False)
    evidence = []
    with _reader(phase) as g:
        for i, (date, tr, ev, rows) in enumerate(_origins(phase)):
            text, audit = recovery_text.predict_text(g, tr, ev[keys], seed=budget.seed)
            graph = copy(phase.graph)
            graph.positions = graph.support = recovery_context.supports(
                t, tr, budget, foundation=learners.bounded(phase.learner), inner=True
            )
            matrix = phase.x if i == 0 else phase.x.iloc[rows].reset_index(drop=True)
            y = ev[t.target_col].to_numpy()
            groups = ev[t.entity_col].to_numpy()
            for seed in range(budget.seed, budget.seed + 3):
                graph.budget = replace(budget, seed=seed)
                trial = recovery_search.Phase(
                    phase.source,
                    graph,
                    matrix,
                    tr,
                    ev,
                    selection["columns"],
                    phase.learner,
                    phase.threads,
                    {},
                )
                base = fast.blend(
                    {k: trial.predict(s) for k, s in specs.items()},
                    selection["weights"],
                )
                preds = {
                    "incumbent": base,
                    **{c.name: sc.apply_challenger_weight(c, base, text) for c in menu},
                }
                if i == 0 and seed == budget.seed:
                    latest = preds, y, groups, audit
                    if not np.isclose(
                        phase.source.metric(y, base),
                        selection["blend_score"],
                        atol=1e-8,
                        rtol=0,
                    ):
                        raise sc.ChallengerUnavailable(
                            "Historical control did not reproduce"
                        )
                for name, pred in preds.items():
                    evidence.append(
                        dict(
                            origin=date,
                            seed=seed,
                            truth=y,
                            groups=groups,
                            prediction=pred,
                            policy=name,
                        )
                    )
    decision = temporal_policy.select_temporal_policy(
        evidence,
        task=t.definition.kind,
        minimum_origins=3,
        minimum_seeds=3,
        deployment_seed=budget.seed,
        require_recent_lower_bound=True,
        bootstrap_repeats=2000,
    )
    name = decision["selected"]
    preds, y, groups, audit = latest
    result = dict(
        accepted=False, decision=decision, readout=audit, reason=decision["reason"]
    )
    if name == "incumbent":
        return result
    for key, mask in [
        ("full", np.ones(len(y), bool)),
        ("confirmation", ~fast_selection.calibration_mask(groups)),
    ]:
        report = fast_selection.paired_evidence(
            t.definition.kind,
            y[mask],
            preds["incumbent"][mask],
            preds[name][mask],
            groups[mask],
        )
        result[key] = report
        if not report["passed"]:
            return dict(result, reason=key + "_inconclusive")
    return dict(
        result,
        accepted=True,
        weight=next(c.weight for c in menu if c.name == name),
        validation_score=float(phase.source.metric(y, preds[name])),
    )


def select(phase):
    return with_text(phase, portable_policy.select(phase))


def with_text(phase, selection):
    try:
        result = _validate(phase, selection)
    except sc.ChallengerUnavailable as e:
        result = dict(accepted=False, reason=str(e))
    selection["text_ensemble"] = result
    print("text ensemble", result["accepted"], result["reason"], flush=True)
    return selection


def combine(phase, selection, specs, predictions, partial, timings):
    base = portable_policy.combine(
        phase, selection, specs, predictions, partial, timings
    )
    choice = selection["text_ensemble"]
    if not choice["accepted"]:
        return base
    if partial is not None:
        raise ValueError("Cannot apply text to a different replay baseline")
    t = phase.source.task
    with _reader(phase) as g:
        full = phase.source.mature_labels(
            pd.read_parquet(g.path / "train_table.parquet"),
            pd.Timestamp(phase.source.manifest["outer_cutoff"]),
        ).reset_index(drop=True)
        text, audit = recovery_text.predict_text(
            g,
            full,
            phase.evaluation[[t.entity_col, t.time_col]],
            seed=phase.graph.budget.seed,
        )
    timings["text_refit"] = audit
    return sc.combine_predictions(base, text, choice["weight"])
