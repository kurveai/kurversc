"""Regression, ranking, readiness and admission checks on anonymous requests."""

from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import pytest

from kurversc import replay_safeguards as guard

DATES = pd.date_range("2021-01-01", periods=4, freq="7D")


def batch(j, estimate=0.0, n=48):
    return guard.Period(
        DATES[j],
        DATES[j + 1],
        np.arange(n),
        np.repeat("prior_label", n),
        np.zeros(n),
        np.ones((n, 3)),
        np.full((n, 3), estimate, dtype=float),
    )


def select(first, second, kind="regression", **opts):
    return guard.screen(kind, [first, second], before=DATES[2], **opts)


def test_classify_without_using_future_or_outcome_values():
    x = pd.DataFrame(
        {
            "support_1_available": [0, 0, 1, 0],
            "support_3_available": [0, 1, 1, np.nan],
            "not_support_0_available": [0, 0, 0, 1],
            "target": [0, 1, 0, 1],
        }
    )
    groups = guard.coverage(["a", "c"], ["a", "b", "c", "d"], x)
    assert list(groups) == ["prior_label", "links_only", "prior_label", "neither"]
    assert (
        list(guard.coverage([], ["a", "b"], pd.DataFrame(index=range(2))))
        == ["neither"] * 2
    )
    with pytest.raises(ValueError):
        guard.coverage([], ["a"], x)
    with pytest.raises(ValueError):
        guard.coverage([], ["a"], pd.DataFrame({"support_0_available": [-1]}))


def test_sparse_groups_require_entities_in_both_periods():
    a, b = batch(0), batch(1)
    for block in (a, b):
        block.groups[20:35] = "links_only"
        block.groups[35:] = "neither"
    a.entities[20:35] = np.arange(15) % 9 + 100
    rule, evidence = select(a, b)
    assert rule.eligible == ("prior_label", "neither")
    assert evidence["counts"]["links_only"] == [9, 15]
    pred = rule.predict([1, 2, 3], [0, 0, 0], guard.GROUPS)
    np.testing.assert_array_equal(pred, [0, 2, 0])


def test_separate_dates_and_all_seeds_required():
    a, b = batch(0), batch(1)
    b.replay[:, 1] = 4
    rule, evidence = select(a, b)
    assert rule.weight == 0 and evidence["attempts"][0]["periods"][0]["passed"]
    assert guard.screen("regression", [a], before=DATES[2])[0].weight == 0
    with pytest.raises(ValueError, match="Overlapping"):
        select(a, replace(b, start=a.start))
    with pytest.raises(ValueError, match="unreleased"):
        select(a, replace(b, released=DATES[3]))
    with pytest.raises(ValueError, match="Three"):
        select(a, replace(b, baseline=b.baseline[:, :2]))


def test_equal_blend_only_if_full_replacement_is_unsupported():
    a, b = batch(0, -1.5), batch(1, -1.5)
    rule, evidence = select(a, b)
    assert rule.weight == 0.5 and len(evidence["attempts"]) == 2
    assert select(a, b, blend=False)[0].weight == 0
    assert select(batch(0), batch(1))[0].weight == 1
    np.testing.assert_allclose(
        rule.predict([1, 1], [-1.5, -1.5], ["prior_label", "neither"]), [-0.25, 1]
    )


def test_protects_a_small_group_despite_large_aggregate_gain():
    a, b = batch(0), batch(1)
    for block in (a, b):
        block.groups[:12] = "neither"
        block.replay[:12, :] = 2
    assert select(a, b, protect=False)[0].weight == 1
    rule, checks = select(a, b)
    assert rule.weight == 0
    assert checks["attempts"][0]["periods"][0]["harm"][0]["group"] == "neither"


def test_auc_counts_pairs_across_groups_and_handles_absent_classes():
    a, b = batch(0), batch(1)
    for block in (a, b):
        block.groups[24:] = "links_only"
        block.target[24:] = 1
        block.baseline[:] = 0.5
        block.replay[:24] = 0.2
        block.replay[24:] = 0.8
    rule, info = select(a, b, "classification")
    assert rule.weight == 1
    assert info["attempts"][0]["periods"][0]["gains"] == [0.5] * 3
    b.target[:] = 1
    assert select(a, b, "classification")[0].weight == 0
    b.replay[0, 0] = np.nan
    with pytest.raises(ValueError):
        select(a, b, "classification")


def test_serialization_and_admission_require_both_checks():
    rule, evidence = select(batch(0), batch(1))
    rule = guard.Rule(**json.loads(json.dumps(asdict(rule))))
    current = batch(2)

    def validate(controls):
        return guard.validate(
            rule, evidence, current, before=DATES[3], confirmation_baseline=controls
        )

    assert validate(current.baseline)["accepted"]
    controls = current.baseline.copy()
    controls[:, 2] = current.replay[:, 2]
    verdict = validate(controls)
    assert not verdict["accepted"]
    assert verdict["matched"][2]["all"]["passed"]
    assert not verdict["matched"][2]["confirmation"]["passed"]
    with pytest.raises(ValueError, match="Mismatched"):
        guard.validate(
            rule, evidence, batch(1), before=DATES[3], confirmation_baseline=controls
        )
    with pytest.raises(ValueError, match="Mismatched"):
        guard.validate(
            replace(rule, eligible=guard.GROUPS),
            evidence,
            current,
            before=DATES[3],
            confirmation_baseline=controls,
        )


def test_full_regression_and_relabelled_entities():
    a, b = batch(0), batch(1)
    rule, info = select(a, b)
    for block in (a, b):
        block.entities[:] = 1000 - 7 * block.entities
    other, records = select(a, b)
    assert rule == other and info == records
    with pytest.raises(ValueError):
        rule.predict([1], [0], ["unknown"])
    with pytest.raises(ValueError):
        guard.Rule("classification", 0.7, guard.GROUPS)
