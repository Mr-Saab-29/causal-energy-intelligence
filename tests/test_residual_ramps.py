import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_ramps as ramps


def test_changes_reset_each_day_and_preserve_paths():
    paths = np.zeros((2, 24, 2))
    paths[0, :2] = [[10, 30], [30, 10]]
    paths[0, -1] = 999
    paths[1, 0] = 7
    delta = ramps.changes(paths, np.array([15, 10]))
    np.testing.assert_array_equal(delta[0, :2], [[-5, 15], [20, -20]])
    np.testing.assert_array_equal(delta[1, 0], [-3, -3])
    with pytest.raises(ValueError, match="complete"):
        ramps.changes(paths[:, :23], np.array([15, 10]))


def test_product_forecast_matches_explicit_scenarios_including_ties():
    rng = np.random.default_rng(42)
    center = rng.integers(0, 5, size=2160)
    anchors = rng.integers(0, 5, size=90)
    errors = ramps.rl.independent_errors(rng.integers(-2, 3, size=(3, 24, 3)))
    paths = center.reshape(90, 24, 1) + errors.T
    expected = ramps.distribution("product", ramps.changes(paths, anchors))
    actual = ramps.reference("product", center, errors, anchors)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-10)


def test_current_delivery_cannot_anchor_first_ramp():
    with pytest.raises(ValueError, match="before each origin"):
        ramps.forecast(None, None, pd.Series(1, index=ramps.rl.TEST[::24]))
