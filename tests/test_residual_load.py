import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_load as rl


def test_paired_errors_preserve_cancellation_and_hour_order():
    demand = np.arange(72).reshape(3, 24)
    solar = np.arange(24)[None, :].repeat(3, axis=0)
    errors = np.stack([demand, demand, solar], axis=-1)
    np.testing.assert_array_equal(rl.paired_errors(errors), -solar)
    product = rl.independent_errors(errors)
    assert product.shape == (27, 24)
    assert (product.std(axis=0) > 0).all()
    np.testing.assert_allclose(product.mean(axis=0), -solar[0])
    with pytest.raises(ValueError, match="complete"):
        rl.paired_errors(errors[:, :-1])


def test_origin_and_fit_exclude_later_observations():
    idx = pd.date_range(rl.CAL - pd.Timedelta(days=10), rl.TEST[-1], freq="h")
    frame = pd.DataFrame(np.arange(len(idx) * 3).reshape(-1, 3), index=idx, columns=rl.COMPONENTS)
    frame[rl.TARGET] = frame.to_numpy() @ rl.SIGNS
    cfg = {"horizon_hours": 24, "history_forward_fill_limit_hours": 24}
    fit, x = rl.design(frame, cfg)
    assert fit.index.max() == rl.CAL - pd.Timedelta(hours=1)
    frame.loc[rl.START :] *= 10
    fit2, x2 = rl.design(frame, cfg)
    pd.testing.assert_frame_equal(fit, fit2)
    pd.testing.assert_frame_equal(x.loc[rl.TEST[:24]], x2.loc[rl.TEST[:24]])
    assert not x.loc[rl.TEST[24:48]].equals(x2.loc[rl.TEST[24:48]])


def test_fixed_grid_and_calibration_do_not_accept_test_labels():
    idx = pd.date_range(rl.CAL, rl.TEST[-1], freq="h")
    centers = pd.DataFrame(
        0.0, index=idx, columns=[*rl.COMPONENTS, "direct", "lag_24h", "lag_168h"]
    )
    actual = pd.DataFrame(0.0, index=idx, columns=[*rl.COMPONENTS, rl.TARGET])
    actual[rl.COMPONENTS[0]] = actual[rl.TARGET] = idx.hour
    with pytest.raises(ValueError, match="Misaligned"):
        rl.forecast(centers, actual)
    with pytest.raises(ValueError, match="Misaligned"):
        rl.forecast(centers.iloc[1:], actual.iloc[:672])
    pred, _ = rl.forecast(centers, actual.iloc[:672])
    assert len(pred) == 5 * 2160
    assert not pred.duplicated(["method", "origin", "lead_hour"]).any()
    assert pred.timestamp_utc.eq(pred.origin + pd.to_timedelta(pred.lead_hour - 1, unit="h")).all()
    assert pred.q50.eq(pred.lead_hour - 1).all()
    scored = rl.score(pred, actual.loc[rl.TEST, rl.TARGET])
    assert scored.wis.eq(0).all()
    with pytest.raises(ValueError, match="labels"):
        rl.score(pred, actual.loc[rl.TEST[:-1], rl.TARGET])


def test_weighted_interval_score_and_pinball():
    pred = pd.DataFrame({"timestamp_utc": rl.TEST, "q10": 0.0, "q50": 1.0, "q90": 2.0})
    s = rl.score(pred, pd.Series(3.0, index=rl.TEST))
    assert not s.coverage80.any()
    np.testing.assert_allclose(s.interval_score80, 12)
    np.testing.assert_allclose(s.wis, 2.2 / 1.5)
    np.testing.assert_allclose(s.pinball_q90, 0.9)
