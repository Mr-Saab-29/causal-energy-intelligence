import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_evening as ev


def test_daily_forecast_ignores_future_observations():
    index = pd.date_range("2023-01-01", periods=24 * 20, freq="h", tz="UTC")
    keys = [ev.peaks.rl.TARGET, *ev.peaks.rl.COMPONENTS, *ev.peaks.WEATHER]
    frame = pd.DataFrame(
        np.random.default_rng(42).normal(size=(len(index), len(keys))), index=index, columns=keys
    )
    days = index[-24:-23]
    x, y, temp = ev.daily_design(frame)
    frame.loc[days[0] :] += 500
    changed, labels, weather = ev.daily_design(frame)
    pd.testing.assert_frame_equal(x, changed)
    pd.testing.assert_series_equal(temp, weather)
    np.testing.assert_allclose(
        ev.issue(x, y, days, days[0]), ev.issue(changed, labels, days, days[0])
    )


def test_width_update_waits_two_days():
    q = np.tile([-1.0, 0.0, 1.0], (96, 1))
    y = np.zeros(96)
    y[:24] = 2
    scale = ev.feedback(q, y)
    np.testing.assert_allclose(scale, np.repeat([1, 1, 1.08, 1.06], 24))
    with pytest.raises(ValueError, match="Crossing"):
        ev.feedback(q[:, ::-1], y)


def test_evening_boundary_and_temperature_cap():
    base = pd.DataFrame({"lead_hour": [18, 19, 24], "q50": [0.0, 0.0, 0.0]})
    blend, cold = ev.shifts(base, np.full(3, 100.0), np.array([-20.0, -20.0, 10.0]), 0.4, 300)
    np.testing.assert_allclose(blend, [25, 40, 40])
    np.testing.assert_allclose(cold, [0, 3200, -300])


def test_selection_rejects_holdout():
    with pytest.raises(ValueError, match="Development"):
        ev.choose(dict.fromkeys((*ev.winter.DEVELOPMENT, ev.winter.HOLDOUT)))
