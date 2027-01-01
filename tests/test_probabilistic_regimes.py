import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_regimes as regimes


def test_forecast_thresholds_use_only_initial_window():
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.random((40 * 24, 4)), columns=["ramp", "load", "share", "demand"])
    original, limits = regimes.classify(features)
    features.iloc[-24:] = 100
    changed, new_limits = regimes.classify(features)
    assert limits == new_limits
    np.testing.assert_array_equal(original[:-1], changed[:-1])
    assert (changed[-1] == "large_ramp").all()


def test_sparse_fallback_nesting_and_delayed_updates():
    rng = np.random.default_rng(42)
    q = np.sort(rng.normal(size=(45, 24, 7)), axis=2)
    y = rng.normal(size=(45, 24))
    groups = np.full(y.shape, "normal")
    groups[30:32, :] = "rare"
    ref, issued, weights = regimes.adjust(q, y, groups)
    np.testing.assert_array_equal(issued[30:32], ref[30:32])
    assert (weights[30:32] == 0).all()
    assert (weights[35] > 0).all()
    assert (np.diff(issued, axis=-1) >= 0).all()
    np.testing.assert_array_equal(issued[:, :, 3], q[:, :, 3])
    y[34:] += 50
    _, modified, _ = regimes.adjust(q, y, groups)
    np.testing.assert_array_equal(issued[:36], modified[:36])
    assert not np.array_equal(issued[36:], modified[36:])
