import numpy as np
import pytest

from src.benchmarks import probabilistic_hybrid as hybrid


def test_delayed_taper_and_exact_handoff():
    standard = np.broadcast_to(np.arange(-3, 4, dtype=float), (90, 24, 7))
    seeded = standard * 2
    q = hybrid.blend(standard, seeded)
    np.testing.assert_array_equal(q[:2], seeded[:2])
    np.testing.assert_allclose(q[2], standard[2] * (1 + 27 / 28))
    np.testing.assert_array_equal(q[15], standard[15] * 1.5)
    np.testing.assert_allclose(q[28], standard[28] * (1 + 1 / 28))
    np.testing.assert_array_equal(q[29:], standard[29:])
    assert (np.diff(q, axis=-1) >= 0).all()


def test_no_future_forecasts_or_median_changes():
    standard = np.random.default_rng(42).normal(size=(90, 24, 7))
    standard.sort(axis=-1)
    seeded = standard.copy()
    seeded[10:, :, 4:] += 10
    q = hybrid.blend(standard, seeded)
    np.testing.assert_array_equal(q[:10], standard[:10])
    np.testing.assert_array_equal(q[..., 3], standard[..., 3])
    with pytest.raises(ValueError):
        hybrid.blend(standard, seeded[1:])
    seeded[0, 0, 3] += 1
    with pytest.raises(ValueError):
        hybrid.blend(standard, seeded)
