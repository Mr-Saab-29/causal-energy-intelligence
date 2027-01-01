import numpy as np
import pytest

from src.benchmarks import probabilistic_conformal as conformal


def test_finite_sample_order_statistics():
    scores = np.broadcast_to(np.arange(1, 29)[:, None, None], (28, 24, 3))
    np.testing.assert_array_equal(conformal.cutoff(scores, conformal.ALPHA)[0], [15, 24, 27])
    with pytest.raises(ValueError, match="Insufficient"):
        conformal.cutoff(scores[:5], conformal.ALPHA)


def test_delayed_feedback_is_specific_to_lead_and_uses_issued_band():
    q = np.tile(np.arange(-3.0, 4.0), (45, 24, 1))
    actual = np.ones((45, 24))
    first = conformal.FIRST
    old, levels = conformal.replay(q, actual)
    actual[first:, 3] = 2.5  # Inside raw 90% band but outside corrected band.
    new, changed = conformal.replay(q, actual)
    for name in conformal.METHODS:
        np.testing.assert_array_equal(new[name][: first + 2], old[name][: first + 2])
        np.testing.assert_array_equal(new[name][:, 4:], old[name][:, 4:])
        np.testing.assert_array_equal(new[name][:first], q[:first])
    for name in ["split", "cqr", "empirical"]:
        np.testing.assert_array_equal(new[name], old[name])
    np.testing.assert_array_equal(changed[:2], levels[:2])
    np.testing.assert_allclose(
        changed[2, 3], conformal.ALPHA + conformal.GAMMA * (conformal.ALPHA - 1)
    )


def test_nesting_preserves_medians_and_bounds_adaptive_levels():
    rng = np.random.default_rng(42)
    q = np.sort(rng.normal(size=(90, 24, 7)), axis=2)
    result, levels = conformal.replay(q, np.full((90, 24), 100.0))
    for bands in result.values():
        np.testing.assert_array_equal(bands[:, :, 3], q[:, :, 3])
        assert (np.diff(bands, axis=2) >= 0).all()
    assert levels.min() >= 1 / 29
    with pytest.raises(ValueError, match="nested"):
        conformal.replay(q[:, :, ::-1], np.zeros((90, 24)))
