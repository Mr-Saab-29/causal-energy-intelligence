import numpy as np
import pandas as pd
import pytest

from src.benchmarks import probabilistic_intervals as intervals


def test_nested_quantiles_match_explicit_daily_paths():
    rng = np.random.default_rng(42)
    center = rng.normal(size=48)
    errors = rng.normal(size=(28, 24))
    anchors = np.array([5.0, -3.0])
    load, ramp = intervals.reference_quantiles(center, errors, anchors)
    paths = center.reshape(2, 24, 1) + errors.T
    changes = np.diff(paths, axis=1, prepend=np.broadcast_to(anchors[:, None, None], (2, 1, 28)))
    for values, expected in [(load, paths), (ramp, changes)]:
        assert (np.diff(values, axis=2) >= 0).all()
        np.testing.assert_allclose(
            values, np.quantile(expected, intervals.LEVELS, axis=2).transpose(1, 2, 0), atol=1e-12
        )


def test_scoring_matches_weighted_interval_formula():
    pred = pd.DataFrame([range(7)] * 3, columns=intervals.COLUMNS)
    pred["timestamp_utc"] = intervals.rl.TEST[:3]
    actual = pd.Series([-2.0, 2.0, 8.0], index=intervals.rl.TEST[:3])
    scored = intervals.score(pred, actual)
    assert scored.coverage50.tolist() == [False, True, False]
    expected = (
        0.5 * scored.mae
        + 0.25 * scored.interval_score50
        + 0.1 * scored.interval_score80
        + 0.05 * scored.interval_score90
    ) / 3.5
    np.testing.assert_allclose(scored.wis_multi, expected)
    with pytest.raises(ValueError, match="invalid"):
        intervals.score(pred.assign(q95=0), actual)


def test_future_calibration_and_wrong_anchor_dates_rejected():
    with pytest.raises(ValueError, match="pre-origin"):
        intervals.forecast(None, None, pd.Series(1, index=intervals.rl.TEST[::24]))
    anchors = pd.Series(1, index=intervals.rl.TEST[::24] - intervals.ramps.HOUR)
    centers = pd.DataFrame(index=intervals.rec.CAL.append(intervals.rl.TEST))
    with pytest.raises(ValueError, match="Misaligned"):
        intervals.forecast(centers, centers, anchors)
