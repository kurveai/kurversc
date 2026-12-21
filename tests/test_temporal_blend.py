import numpy as np
import pytest

from kurversc.temporal_blend import Comparison, Period, paired_period, select


def point(y, p):
    loss = np.abs(p - y)
    return -loss.mean(), (loss.mean() - loss) / len(y)


def block(i, g=0.02, ids=None, **extra):
    if ids is None:
        ids = np.arange(40)

    def delta(value):
        return Comparison(value, np.tile([-0.0001, 0.0001], len(ids) // 2))

    return Period(
        i, i + 1, ids, {k: delta(v) for k, v in dict(first=g, **extra).items()}
    )


def test_equal_dates_and_best_bound():
    a = block(0, 0.03, second=0.02)
    b = block(1, 0.04, np.arange(200), second=0.02)
    result = select([a, b], 2)
    assert result.selected == "first"
    assert result.estimates["first"].mean == pytest.approx(0.035)
    assert result.entities == 200


def test_repeated_entities_do_not_multiply_support():
    a, b = block(0), block(1)
    z = select([a, b], 2)
    assert z.estimates["first"].se == pytest.approx(
        np.sqrt(40 / 39) * 0.0001 * np.sqrt(40)
    )
    c = block(1, ids=np.arange(40, 80))
    assert select([a, c], 2).estimates["first"].se < z.estimates["first"].se
    d = block(1, ids=np.arange(40)[::-1])
    assert select([a, d], 2).estimates["first"].se == 0
    assert select([a, d], 2).selected is None


@pytest.mark.parametrize(
    "history",
    [
        [],
        [block(0)],
        [block(0), block(1, -0.001)],
        [block(0), block(1, 0)],
        [block(0, 0.0001), block(1, 0.0001)],
    ],
)
def test_abstain_on_unsupported(history):
    assert select(history, 3).selected is None


def test_adjustment_and_tie():
    many = select([block(0, z=0.02), block(1, z=0.02)], 2)
    assert many.status == "tied" and many.selected is None
    single = select([block(0), block(1)], 2)
    assert many.estimates["first"].lower < single.estimates["first"].lower


@pytest.mark.parametrize(
    "history",
    [
        [block(0), block(2)],
        [block(1), block(0)],
        [block(0), block(0)],
        [block(0), block(1, z=0.04)],
        [block(0, np.nan), block(1)],
    ],
)
def test_refuse_incomplete_future_and_unsorted(history):
    with pytest.raises(ValueError):
        select(history, 2)


def test_paired_seeds_have_one_vote_per_date():
    y = np.arange(100.0)
    base = y - 2
    pred = np.stack([y, y + 0.5 * np.arange(100) / 100])

    def make(i, baseline, p):
        return paired_period(i, i + 1, np.arange(100), y, baseline, {"added": p}, point)

    one = make(0, base, pred)
    two = make(1, np.stack([base] * 4), np.vstack([pred, pred]))
    assert one.effects["added"].gain == pytest.approx(2 - 0.12375)
    np.testing.assert_allclose(
        one.effects["added"].influence, two.effects["added"].influence
    )
    assert select([one, two], 2).selected == "added"


def test_seed_reversal_blocks_an_average_gain():
    y = np.arange(100.0)
    baseline = y - 2
    predictions = np.stack([y, y - 2.1 - y / 1000])
    periods = [
        paired_period(
            i, i + 1, np.arange(len(y)), y, baseline, {"test": predictions}, point
        )
        for i in range(2)
    ]
    d = select(periods, 2)
    assert d.entities == len(y) and d.estimates["test"].lower > 0
    assert d.selected is None and d.estimates["test"].status == "inconsistent"


def test_candidate_identity_is_irrelevant():
    a = [block(0, 0.01, b=0.03), block(1, 0.01, b=0.03)]
    b = [
        Period(
            z.origin,
            z.available,
            z.entities,
            {"one": z.effects["b"], "two": z.effects["first"]},
        )
        for z in a
    ]
    before, after = select(a, 2), select(b, 2)
    assert before.selected == "b" and after.selected == "one"
    assert before.estimates["b"] == after.estimates["one"]


@pytest.mark.parametrize("bad", [[1, np.nan], [1], [1, 1, 1], []])
def test_reject_invalid_predictions(bad):
    with pytest.raises(ValueError):
        paired_period(0, 1, [1, 2], [0, 1], [0, 0], {"added": bad}, point)


def test_no_missing_entity_or_unpaired_seeds():
    y = [0, 1]
    with pytest.raises(ValueError):
        paired_period(0, 1, [1, None], y, y, {"added": y}, point)
    with pytest.raises(ValueError):
        paired_period(0, 1, [1, 2], y, [y, y], {"added": [y] * 3}, point)
