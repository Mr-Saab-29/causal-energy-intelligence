import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_blend as blend


def test_weights_follow_lead_direction_and_weekday():
    hours = pd.to_datetime(
        [
            "2025-01-03 17:00",
            "2025-01-03 18:00",
            "2025-01-03 23:00",
            "2025-01-04 18:00",
            "2025-01-01 12:00",
        ],
        utc=True,
    )
    shift = blend.revision(hours, np.array([250, -400, 400, -400, 0]))
    np.testing.assert_allclose(shift, [100, 200, 300, 0, -3000])


def test_coverage_feedback_waits_two_days_and_distinguishes_leads():
    q = np.tile([-5000.0, 0.0, 6000.0], (96, 1))
    y = np.zeros(96)
    y[18:24] = 7000
    scale = blend.calibrate(q, y)
    np.testing.assert_allclose(scale[:48], 1.0)
    assert scale[71] > scale[48] > 1
    y[24:] = 9000
    np.testing.assert_allclose(blend.calibrate(q, y)[:72], scale[:72])


def test_rejects_crossing_and_incomplete_days():
    with pytest.raises(ValueError, match="quantiles"):
        blend.calibrate(np.tile([1, 0, 2], (24, 1)), np.ones(24))
    with pytest.raises(ValueError, match="complete"):
        blend.calibrate(np.zeros((23, 3)), np.ones(23))


def test_replay_rejects_missing_delivery_hours():
    data = pd.DataFrame(columns=["winter", "method", "timestamp_utc"])
    with pytest.raises(ValueError, match="grid"):
        blend.replay(data, 2021)
