import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_peaks as peaks


def test_context_uses_only_history_before_issue():
    t = pd.date_range("2025-11-27", periods=120, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            key: np.arange(len(t), dtype=float)
            for key in [peaks.rl.TARGET, *peaks.rl.COMPONENTS, *peaks.WEATHER]
        },
        index=t,
    )
    out = peaks.context(frame, t[-24:])
    frame.loc[t[-24] :] = -999
    pd.testing.assert_frame_equal(out, peaks.context(frame, t[-24:]))
    assert out[peaks.rl.TARGET + "_recent_6"].eq(np.arange(90, 96).mean()).all()
    np.testing.assert_array_equal(out[peaks.WEATHER[0] + "_lag24"], np.arange(72, 96))


def test_selection_rejects_later_winter_and_non_peak_regression():
    data = pd.DataFrame(
        [
            {
                "winter": year,
                "method": method,
                "group": group,
                "mae": cost if group == "other" else loss,
                "wis": 10,
                "shortfall": loss,
            }
            for year in peaks.winter.DEVELOPMENT
            for method, cost, loss in [(peaks.BASE, 10, 5), ("safe", 10, 3), ("unsafe", 11, 1)]
            for group in ["all", "other", "peak"]
        ]
    )
    assert peaks.select(data) == "safe"
    data.loc[0, "winter"] = peaks.winter.HOLDOUT
    with pytest.raises(ValueError, match="development"):
        peaks.select(data)


def test_paired_peak_differences_keep_same_delivery_hours():
    t = pd.date_range("2025-12-01", periods=2160, freq="h", tz="UTC")
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "method": name,
                    "timestamp_utc": t,
                    "actual": np.arange(len(t)),
                    "bias": np.where(np.arange(len(t)) >= 1944, bias, 100.0),
                }
            )
            for name, bias in [(peaks.BASE, -5.0), ("new", -2.0)]
        ],
        ignore_index=True,
    )
    stats = peaks.peak_comparison(data, "new")
    assert stats["bias"]["change"] == 3
    assert stats["shortfall"]["bootstrap_95"] == [-3, -3]
