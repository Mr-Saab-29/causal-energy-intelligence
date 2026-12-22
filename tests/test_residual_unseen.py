import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_unseen as replay


def test_rejects_v3_overlap():
    frame = pd.DataFrame(index=pd.date_range("2023-01-15", periods=24, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="before v3"):
        replay.replay(frame, {}, {})


def test_paired_blocks_match_by_time_and_keep_peak_hours():
    hours = pd.date_range("2021-12-01", periods=2160, freq="h", tz="UTC")
    base = pd.DataFrame(
        {
            "timestamp_utc": hours,
            "actual": np.arange(2160),
            "method": "delta_recent",
            "mae": 4.0,
            "bias": -4.0,
            "coverage80": False,
        }
    )
    improved = base.assign(method="adaptive", mae=3.0, bias=-3.0, coverage80=True)
    stats = replay.uncertainty(pd.concat([base, improved.iloc[::-1]]))
    assert stats["mae_change"] == stats["evening_peak_mae_change"] == [-1.0, -1.0]
    assert stats["evening_peak_bias_change"] == stats["coverage"] == [1.0, 1.0]
