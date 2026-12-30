import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from src.benchmarks import residual_reconciliation as rec


def test_projection_matches_weighted_nonnegative_least_squares():
    draws = np.array(
        [[10, 20, 3, -2], [-40, 2, 20, 5], [90, 30, 0, 0], [1, -10, 2, 3]], dtype=float
    )
    variance = np.array([3.0, 7.0, 2.0, 1.0])
    dark = np.array([False, True, False, True])
    paths = rec.project(draws, variance, dark)
    mapping = np.vstack([rec.rl.SIGNS, np.eye(3)])
    for raw, actual, night in zip(draws, paths, dark, strict=True):
        matrix = mapping[:, :2] if night else mapping
        solution, _ = nnls(matrix / np.sqrt(variance[:, None]), raw / np.sqrt(variance))
        np.testing.assert_allclose(actual, matrix @ solution, atol=1e-9)
    assert paths[1, 0] < 0


def test_coherent_calibration_paths_keep_day_pairing():
    centers = pd.DataFrame(0.0, index=rec.CAL.append(rec.rl.TEST), columns=rec.COLUMNS)
    calibration = pd.DataFrame(0.0, index=rec.CAL, columns=[rec.rl.TARGET, *rec.rl.COMPONENTS])
    load = np.arange(len(rec.CAL), dtype=float)
    calibration[rec.rl.TARGET] = load
    calibration["consumption_mwh"] = load + 5
    calibration["wind_mwh"] = 5.0
    forecasts, paths, _ = rec.reconcile(centers, calibration)
    np.testing.assert_allclose(paths[:24, :, 0], load.reshape(28, 24).T)
    np.testing.assert_allclose(paths[:24], paths[-24:])
    np.testing.assert_allclose(forecasts.q50, np.median(paths[:, :, 0], axis=1))
    with pytest.raises(ValueError, match="dates"):
        rec.reconcile(centers, calibration.reindex(centers.index))


def test_invalid_variance_rejected():
    with pytest.raises(ValueError, match="variances"):
        rec.project(np.ones((1, 4)), np.zeros(4), False)
