import numpy as np
import pandas as pd
import pytest

from src.benchmarks import probabilistic_cold_start as cold


def test_history_split_excludes_test_and_incomplete_days():
    start = pd.Timestamp("2026-05-26", tz="UTC")
    index = pd.date_range(start - pd.Timedelta(days=60), periods=62 * 24, freq="h").delete(50 * 24)
    cal, seed = cold.split(index, start)
    assert len(cal) == 28 * 24 and len(seed) == 29 * 24
    assert cal[-1] < seed[0] < seed[-1] < start
    assert start - pd.Timedelta(days=10) not in seed.normalize()
    with pytest.raises(ValueError):
        cold.split(index[-500:], start)


def test_delayed_seed_and_feedback():
    prior = np.zeros((29, 24, 7))
    history = np.ones((29, 24))
    q = np.zeros((90, 24, 7))
    y = np.zeros((90, 24))
    result = cold.seeded(prior, history, q, y)
    assert (result[0, :, 5] == 1).all()
    history[-1] = 0
    altered = cold.seeded(prior, history, q, y)
    np.testing.assert_array_equal(result[0], altered[0])
    y[:] = 10
    shifted = cold.seeded(prior, history, q, y)
    np.testing.assert_array_equal(shifted[:2], altered[:2])
    assert (shifted[10, :, 5] == 10).all()
    np.testing.assert_array_equal(shifted[:, :, 3], q[:, :, 3])
    assert (np.diff(shifted, axis=-1) >= 0).all()
    with pytest.raises(ValueError):
        cold.seeded(prior[1:], history[1:], q, y)


def test_first_day_uses_only_eligible_scores_by_lead():
    prior = np.zeros((29, 24, 7))
    history = np.broadcast_to(np.arange(24), (29, 24)).copy()
    history[-1] = 1000
    history[0] = 0
    result = cold.seeded(prior, history, prior, history)
    np.testing.assert_array_equal(result[0, :, 6], np.arange(24))
