import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_ramp_winter as replay


def test_winter_forecast_uses_only_prior_labels_and_pre_origin_anchors():
    prior = pd.DataFrame(0.0, index=replay.PRIOR, columns=replay.TARGETS)
    centers = np.zeros((len(prior) + len(replay.TEST), 4))
    anchors = pd.Series(1.0, index=replay.TEST[::24] - replay.ramps.HOUR)
    with pytest.raises(ValueError, match="anchor"):
        replay.predict(centers, prior, anchors.shift(freq="h"))
    with pytest.raises(ValueError, match="calibration"):
        replay.predict(centers, prior.iloc[1:], anchors)
    pred = replay.predict(centers, prior, anchors)
    for _, part in pred.groupby("method"):
        assert pd.DatetimeIndex(part.timestamp_utc).equals(replay.TEST)
        assert pd.DatetimeIndex(part.origin).equals(replay.TEST.normalize())
        np.testing.assert_array_equal(part.q50, -(part.lead_hour == 1).astype(int))
    actual = pd.Series(0.0, index=replay.TEST)
    actual.iloc[0] = 10
    scored = replay.evaluate(pred, actual)
    new = scored[scored.method == "calibrated"]
    assert new.q90.iloc[0] == new.q90.iloc[24]
    np.testing.assert_array_equal(new.q50, scored[scored.method == "reconciled"].q50)
