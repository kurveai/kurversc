"""Masked chronological replay must work without a task registry or cached forecasts."""

from dataclasses import replace
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

import kurversc
from kurversc import history_adjustments as adjust, history_evidence as evidence
from kurversc import history_generation as generation, submission, learners
from test_protocol_context_20261020 import splits, definition


def source():
    t = NS(
        time_col="origin",
        target_col="y",
        entity_col="entity",
        timedelta=pd.Timedelta("1D"),
        label_available_at=None,
    )
    return NS(
        task=t,
        manifest=dict(inner_cutoff="2025-03-01", outer_cutoff="2025-03-04"),
        mature_labels=lambda df, boundary: df[df.origin + t.timedelta <= boundary],
    )


def ledger():
    return pd.DataFrame(
        dict(
            origin=np.repeat(pd.date_range("2025-02-17", periods=15), 6),
            entity=np.tile(np.arange(6), 15),
            y=np.tile([0, 1], 45),
        )
    )


def test_use_only_disjoint_completed_periods_and_mature_labels():
    src = source()
    df = ledger()
    folds = list(generation.periods(src, df.iloc[:-18], df.iloc[-18:]))
    assert len(folds) == 3
    end = pd.Timestamp(src.manifest["outer_cutoff"])
    for cut, ready, tr, q in folds:
        assert ready <= end and (tr.origin + src.task.timedelta <= cut).all()
        assert q.origin.min() == cut and q.origin.max() + src.task.timedelta == ready
        assert len(q) == 18
        end = cut


def test_unmatured_or_unobserved_classes_cannot_create_evidence():
    src = source()
    df = ledger()
    src.manifest["outer_cutoff"] = "2025-03-03"
    assert not list(generation.periods(src, df.iloc[:-18], df.iloc[-18:]))
    src.manifest["outer_cutoff"] = "2025-03-04"
    assert not list(generation.periods(src, df.iloc[:-18], df.iloc[-18:].assign(y=0)))
    src.task.label_available_at = "delayed"
    assert not list(generation.periods(src, df.iloc[:-18], df.iloc[-18:]))


def test_alpha_depends_on_policy_and_rejects_invalid_input(tmp_path):
    assert evidence.comparison_alpha(0.02) * len(
        evidence.INTERVENTIONS
    ) == pytest.approx(0.02)
    for a in (0, 1, np.nan):
        with pytest.raises(ValueError):
            evidence.comparison_alpha(a)
    with pytest.raises(ValueError):
        submission.run_bundle(
            tmp_path,
            tmp_path / "out",
            portable=True,
            portable_challengers=True,
            history_dir=tmp_path,
            auto_history=True,
        )


def test_entity_assignments_stable_across_origins_and_no_categorical_offsets():
    rng = np.random.default_rng(22)
    n = 500
    z = pd.DataFrame(
        dict(
            entity=np.arange(n),
            y=rng.integers(0, 2, n),
            ref=rng.uniform(0.1, 0.9, n),
            timed=rng.uniform(0.1, 0.9, n),
        )
    )
    x = pd.DataFrame(dict(category=rng.integers(0, 2, n), value=rng.normal(size=n)))
    a = adjust.summarize(x, [0], z)
    b = adjust.summarize(x.iloc[::-1], [0], z.iloc[::-1])
    assert list(a[0]) == ["value"]
    np.testing.assert_array_equal(a[1].entity[a[2]], b[1].entity[b[2]])
    assert not set(a[1].entity[a[2]]) & set(b[1].entity[~b[2]])
    fit = adjust._fit([(None, None, None, a)])
    assert fit and np.isfinite(evidence.apply_offset(x, fit)).all()


def test_new_binary_context_generates_own_history_with_swapped_learner(tmp_path):
    inner, outer = splits()
    ids = np.arange(180)
    for name, table in inner.db_state.table_dict.items():
        inner.db_state.table_dict[name] = replace(table, cutoff_boundary="strict")
    inner.db_state.table_dict["actors"].df = pd.DataFrame(dict(id=ids, segment=ids % 7))
    inner.db_state.table_dict["activity"].df = pd.DataFrame(
        dict(
            eid=np.arange(6 * len(ids)),
            uid=np.tile(ids, 6),
            value=np.arange(6 * len(ids)) % 11,
            at=np.repeat(
                pd.date_range(end="2020-02-28", periods=6, freq="28D"), len(ids)
            ),
        )
    )

    def labels(j):
        return pd.DataFrame(
            dict(
                actor=ids,
                when=inner.cutoff - pd.Timedelta(days=28 * j),
                answer=(ids + j) % 2,
            )
        )

    inner.train_table.df = pd.concat(
        [labels(j) for j in range(6, 0, -1)], ignore_index=True
    )
    outer.val_table.df = labels(0)
    outer.eval_table.df = labels(0).drop(columns="answer").assign(when=outer.cutoff)
    context = kurversc.TaskContext.from_protocol_splits(
        task=definition(),
        inner_split=inner,
        outer_split=outer,
        dataset_name="unregistered",
    ).export(tmp_path / "src")
    out = tmp_path / "predictions"
    record = submission.run_bundle(
        context,
        out,
        model_backend=learners.Sklearn(max_iter=3),
        portable=True,
        portable_challengers=True,
        auto_history=True,
        threads=1,
    )
    doc = json.loads(
        (out / "history" / (record["context_sha256"] + ".json")).read_text()
    )
    assert doc["backend"] == record["learner"] == "sklearn"
    assert record["heldout_targets_used"] is False
    assert doc["reason"] == "evaluated"
    assert len(doc["periods"]) == 2
    for block in doc["periods"]:
        frame = pd.read_parquet(evidence.history_file(out / "history", block))
        assert (frame.origin + pd.Timedelta(days=28) <= outer.cutoff).all()
        assert "answer" not in frame


def test_class_sampling_assessed_on_two_mature_periods_and_seeds():
    from kurversc.extended_history import HistoryPlan
    from test_sampled_history import Adapter

    src = source()
    src.task.definition = NS(kind="classification")
    cut = pd.Timestamp(src.manifest["inner_cutoff"])
    n = 360
    data = pd.DataFrame(
        dict(
            origin=np.repeat(pd.date_range(end=cut, periods=6), n),
            entity=np.tile(np.arange(n), 6),
            y=(np.arange(n * 6) % 10 == 0).astype(int),
        )
    )
    tr, q = data.iloc[:-n].copy(), data.iloc[-n:].reset_index(drop=True)
    calls = []
    recipe = HistoryPlan(("value",), len(data), 3, True)
    trial = NS(
        src=src,
        t=src.task,
        model=Adapter(calls),
        budget=NS(rows=300),
        sampling_inputs=(pd.DataFrame(dict(value=data.entity % 99)), tr, q, recipe),
    )
    doc = {}
    adjust.sampling(trial, doc, evidence.comparison_alpha())
    assert doc["sampling"]["controls"] == ["seed_0", "seed_1"]
    assert not evidence.supported(doc["sampling"]["estimates"])
    assert all(count <= len(tr) for _, count in calls)
    assert sum(count == 300 for _, count in calls) == 4
    src.manifest["outer_cutoff"] = str(cut)
    no_release = {}
    adjust.sampling(trial, no_release, evidence.comparison_alpha())
    assert no_release == {}
