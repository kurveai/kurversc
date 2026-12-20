import numpy as np
import pandas as pd
import pytest
from kurversc.replay_evidence import replay_evidence

DATES = pd.date_range("2023-01-01", periods=5, freq="D")
H = pd.Timedelta(days=1)


def ledger():
    return pd.DataFrame(
        dict(
            entity=[3, 3, 3, 3, 1], available=DATES[[0, 1, 2, 3, 0]], y=[0, 0, 1, 1, 1]
        )
    )


def features(data):
    return replay_evidence(
        data,
        [3, 1, 2, 4, 3],
        DATES[[3, 3, 3, 3, 4]],
        ["prior_label", "prior_label", "links_only", "neither", "prior_label"],
        boundary=DATES[3],
        horizon=H,
    )


def test_replay_alignment_shift_freshness_and_sparse_entities():
    x = features(ledger())
    assert x.both_windows.tolist() == [1, 0, 0, 0, 1]
    assert x.links_only.tolist() == [0, 0, 1, 0, 0]
    assert x.freshness[0] > x.freshness[4] > x.freshness[1] > x.freshness[2] == 0
    np.testing.assert_allclose(x.recent_fraction, [0.5, 0, 0, 0, 0.5])
    assert np.isfinite(x).all().all()
    assert x.population_drift[0] > 0 and x.relative_drift[0] > 0
    pd.testing.assert_frame_equal(x, features(ledger().iloc[::-1]))


def test_inconsistent_ledger_is_rejected():
    h = ledger()
    with pytest.raises(ValueError, match="Coverage"):
        features(h[h.entity == 3])
    with pytest.raises(ValueError, match="mature"):
        features(pd.concat([h, h]))
    h.loc[0, "available"] = DATES[-1]
    with pytest.raises(ValueError, match="mature"):
        features(h)
