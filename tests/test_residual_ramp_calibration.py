import numpy as np
import pytest

from src.benchmarks.residual_ramp_calibration import calibrate


def test_replay_respects_two_day_delay_and_lead_boundaries():
    q = np.tile([-1.0, 0.0, 1.0], (6, 24, 1))
    actual = np.zeros((6, 24))
    initial = calibrate(q, actual)
    actual[1:, 2] = 2
    revised = calibrate(q, actual)
    np.testing.assert_array_equal(revised[:3], initial[:3])
    np.testing.assert_array_equal(revised[:, 3:], initial[:, 3:])
    np.testing.assert_array_equal(revised[:, :, 1], q[:, :, 1])
    assert revised[3, 2, 2] > initial[3, 2, 2]


def test_corrected_bounds_drive_future_updates():
    q = np.tile([-1.0, 0.0, 1.0], (90, 24, 1))
    actual = np.full((90, 24), 1.1)
    issued = calibrate(q, actual)
    assert issued[2, 0, 2] > 1.1
    assert issued[4, 0, 2] < issued[3, 0, 2]
    assert (np.diff(issued, axis=-1) > 0).all()
    np.testing.assert_array_equal(issued[:, :, 1], q[:, :, 1])


def test_invalid_input_rejected():
    q = np.tile([-1.0, 0.0, 1.0], (3, 24, 1))
    actual = np.zeros((3, 24))
    for invalid in [q[:, :23], q[:, :, ::-1], q * np.nan]:
        with pytest.raises(ValueError, match="complete"):
            calibrate(invalid, actual)
