import numpy as np
import pytest

from src.benchmarks import probabilistic_joint as joint


def test_independent_sampling_preserves_each_source_day_and_lead():
    indices = joint.independent_indices(np.random.default_rng(42), 3)
    paths = np.arange(24 * 28 * 9).reshape(24, 28, 9)
    shuffled = paths[:, indices, np.arange(9)]
    assert shuffled.shape == (24, 84, 9)
    np.testing.assert_array_equal(np.sort(shuffled, axis=1), np.repeat(paths, 3, axis=1))
    assert (np.diff(shuffled, axis=0) == 28 * 9).all()
    assert not np.array_equal(indices[:, 0], indices[:, 1])


def test_generation_and_signed_supply_gap():
    values = np.arange(1, 10, dtype=float)
    values[-1] = 40
    result = joint.aggregate(values)
    assert result == {"generation": 36, "gap": -4, "wind_solar": 11}


def test_paired_errors_cancel_but_shuffled_errors_do_not(monkeypatch):
    monkeypatch.setattr(joint, "REPEATS", 2)
    centers = np.full((2160, 10), 100.0)
    errors = np.zeros((28, 24, 10))
    errors[:, :, 0] = np.arange(28)[:, None]
    errors[:, :, 1] = -errors[:, :, 0]
    errors[:, :, 2] = -200
    pred, paths = joint.scenarios(centers, errors)
    assert (paths >= 0).all()
    gen = pred[pred.target == "generation"]
    assert gen[gen.method == "joint"].q90.eq(700).all()
    independent = gen[gen.method == "independent"]
    assert (independent.q90 > independent.q10).all()
    with pytest.raises(ValueError, match="complete"):
        joint.scenarios(centers, errors[:-1])
