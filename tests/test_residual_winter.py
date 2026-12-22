import numpy as np
import pandas as pd
import pytest

from src.benchmarks import residual_winter as winter


def make_fold(year):
    cal, _, end = winter.bounds(year)
    t = pd.date_range(cal, end, inclusive="left", freq="h")
    return pd.DataFrame({"center": 0.0, "actual": np.arange(len(t), dtype=float)}, index=t)


def test_reference_reproduces_per_lead_empirical_quantiles():
    fold = make_fold(2023)
    pred = winter.predict(fold, 2023, "original")
    assert len(pred) == 91 * 24
    expected = np.quantile(
        fold.actual.iloc[:672].to_numpy().reshape(28, 24), [0.1, 0.5, 0.9], axis=0
    ).T
    np.testing.assert_allclose(pred[["q10", "q50", "q90"]], np.tile(expected, (91, 1)))
    data = winter.score(pred, fold.actual)
    np.testing.assert_allclose(
        data.wis, 2 * data[["pinball_q10", "pinball_q50", "pinball_q90"]].mean(axis=1)
    )


def test_rolling_calibration_excludes_latest_day_and_future():
    fold = make_fold(2025)
    _, start, _ = winter.bounds(2025)
    origin = start + 20 * winter.DAY
    before = winter.predict(fold, 2025, "rolling", days=21, radius=2)
    fold.loc[origin - winter.DAY :, "actual"] += 100000
    after = winter.predict(fold, 2025, "rolling", days=21, radius=2)
    pd.testing.assert_frame_equal(before[before.origin <= origin], after[after.origin <= origin])
    assert (before.q90[before.origin > origin] != after.q90[after.origin > origin]).any()


def test_nearby_hours_do_not_wrap():
    errors = np.tile(np.arange(24), (28, 1))
    q = winter.offsets(errors, 2, 0)
    assert q[0, 2] <= 2 and q[-1, 0] >= 21


def test_reject_holdout_tuning_and_gaps():
    fold = make_fold(2025)
    with pytest.raises(ValueError, match="development"):
        winter.select({2025: fold})
    with pytest.raises(ValueError, match="timestamps"):
        winter.predict(fold.iloc[:-1], 2025, "rolling")
    with pytest.raises(ValueError, match="history length"):
        winter.predict(fold, 2025, "rolling", days=28)


def test_skip_only_ineligible_calibration_days(monkeypatch):
    cal, start, end = winter.bounds(2024)
    t = pd.date_range(cal - 3 * winter.DAY, end, freq="h", inclusive="left")
    x = pd.DataFrame({"feature": 1.0}, index=t[t.normalize() != cal])
    y = pd.Series(1.0, index=t)

    class CheckFit:
        def fit(self, inputs, labels):
            assert inputs.index.equals(labels.index)
            assert inputs.index.max() < cal - winter.DAY

        def predict(self, inputs):
            return np.ones(len(inputs))

    monkeypatch.setattr(winter.lightgbm, "LGBMRegressor", lambda **kwargs: CheckFit())
    fold, window = winter.fit_fold(x, y, 2024)
    assert window["skipped_dates"] == ["2024-11-03"]
    assert len(winter.predict(fold, 2024, "original")) == 2160
    with pytest.raises(ValueError, match="Incomplete winter"):
        winter.fit_fold(x.drop(start), y, 2024)
