import numpy as np
import pandas as pd
import pytest

from kurversc.cohort_calibration import CohortCalibration


def fitted(last=np.nan):
    return CohortCalibration.fit(
        ["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"],
        [2, 3, 5, last],
        boundary="2020-01-04",
        horizon="2D",
    )


def test_history_is_censored_by_release_and_uses_equal_cohort_weights():
    model = fitted()
    assert model == fitted(1e8)
    assert model.average == 3
    assert model.slope == pytest.approx(2 / 3)
    p = np.array([1.0, 5.0])
    pred = model.predict(["2020-01-04"] * 2, p, complete=True)
    np.testing.assert_allclose(pred, p + 1 / 6)
    assert pred[1] - pred[0] == pytest.approx(4)


def test_only_contemporaneous_requests_affect_each_other():
    model = fitted()
    a = ["2020-01-05", "2020-01-04", "2020-01-05"]
    p = [1.0, 2.0, 3.0]
    first = model.predict(a, p, complete=True)
    later = model.predict(a[::-1], p[::-1], complete=True)
    np.testing.assert_allclose(first, later[::-1])
    assert first[1] == model.predict(a[1:2], p[1:2], complete=True)[0]
    np.testing.assert_array_equal(model.predict(a, p, complete=False), p)
    np.testing.assert_array_equal(model.predict(a, p, complete=True, weight=0), p)
    np.testing.assert_allclose(
        model.predict([a[0]] * 4, [2] * 4, complete=True),
        model.predict([a[0]] * 2, [2] * 2, complete=True)[0],
    )


def test_abstention_and_bad_inputs():
    model = CohortCalibration.fit(
        pd.date_range("2020-01-01", periods=3),
        [1, 2, 3],
        boundary="2020-01-04",
        horizon="1D",
    )
    np.testing.assert_array_equal(
        model.predict(["2020-01-04"], [7], complete=True), [7]
    )
    for origin, pred in [(["2020-01-03"], [1]), (["2020-01-05"], [np.nan]), ([], [1])]:
        with pytest.raises(ValueError):
            model.predict(origin, pred, complete=True)
    for h in ["0D", "4D"]:
        with pytest.raises(ValueError):
            CohortCalibration.fit(
                ["2020-01-01", "2020-01-02"],
                [3, 4],
                boundary="2020-01-03",
                horizon=h,
            )
