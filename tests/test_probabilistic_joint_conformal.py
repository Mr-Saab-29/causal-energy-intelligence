import numpy as np
import pandas as pd
import pytest

from src.benchmarks import probabilistic_joint_conformal as experiment


def inputs():
    hours = experiment.rl.TEST
    part = pd.DataFrame(
        {
            "timestamp_utc": hours,
            "origin": hours.normalize(),
            "lead_hour": hours.hour + 1,
            "method": "joint",
            "target": "gap",
            "actual": -5.0,
        }
    )
    part[experiment.intervals.COLUMNS] = np.tile(np.arange(-8.0, -1.0), (len(hours), 1))
    return part


def test_signed_gap_medians_and_feedback_delay():
    part = inputs()

    def run():
        data = experiment.evaluate(part, part.set_index("timestamp_utc").actual)
        return data[data.calibrator == "aci"].reset_index(drop=True)

    before = run()
    first = experiment.aci.FIRST * 24
    assert before.evaluation.sum() == 61 * 24
    part.loc[first:, "actual"] = 100.0
    after = run()
    cols = experiment.intervals.COLUMNS
    np.testing.assert_array_equal(before.loc[: first + 47, cols], after.loc[: first + 47, cols])
    assert after.alpha80.iloc[first + 48] < before.alpha80.iloc[first + 48]
    np.testing.assert_array_equal(after.q50, part.q50)
    assert (np.diff(after[cols], axis=1) >= 0).all()


def test_rejects_misaligned_origin_and_labels():
    part = inputs()
    truth = part.set_index("timestamp_utc").actual
    with pytest.raises(AssertionError):
        experiment.evaluate(part, -truth)
    with pytest.raises(ValueError, match="grid"):
        experiment.evaluate(part.assign(origin=part.timestamp_utc), truth)
