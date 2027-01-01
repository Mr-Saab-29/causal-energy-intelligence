import numpy as np
import pandas as pd
import pytest

from src.benchmarks import probabilistic_joint_winter as replay


def test_signed_generation_and_incomplete_half_hours():
    grid = pd.date_range(replay.START, periods=2, freq="h")
    rows = [dict.fromkeys(replay.FIELDS, 10.0) for _ in range(4)]
    for row, hour in zip(rows, pd.date_range(grid[0], periods=4, freq="30min"), strict=True):
        row["date_heure"] = hour.isoformat()
    rows[0]["charbon"] = -2
    rows[2]["gaz"] = None
    raw = replay.hourly(rows, grid, False)
    clipped = replay.hourly(rows, grid, True)
    assert raw.iloc[0][replay.joint.TOTAL] == 74
    assert clipped.iloc[0][replay.joint.TOTAL] == 75
    assert pd.isna(raw.iloc[1][replay.joint.TOTAL])


def test_replay_alignment_and_delay(monkeypatch):
    monkeypatch.setattr(replay.joint, "REPEATS", 1)
    centers = np.full((2160, 10), 10.0)
    centers[:, replay.joint.SERIES.index(replay.joint.DEMAND)] = 90.0
    errors = np.zeros((28, 24, 10))
    labels = pd.DataFrame({replay.joint.TOTAL: 80.0, replay.joint.DEMAND: 90.0}, index=replay.TEST)
    with pytest.raises(ValueError, match="winter"):
        replay.evaluate(centers, errors, labels.iloc[:-1])
    first = replay.aci.FIRST * 24
    labels.iloc[first:, 0] = 100.0
    result = replay.evaluate(centers, errors, labels)
    for _, g in result.groupby(["target", "method", "calibrator"]):
        assert pd.DatetimeIndex(g.timestamp_utc).equals(replay.TEST)
        assert pd.DatetimeIndex(g.origin).equals(replay.TEST.normalize())
        assert g.evaluation.sum() == 61 * 24
    gap = result.query("target=='gap' and method=='joint' and calibrator=='aci'")
    assert gap.actual.iloc[0] == -10
    assert gap.actual.iloc[first] == 10
    assert gap.alpha80.iloc[first + 48] < gap.alpha80.iloc[first + 47]
    assert (gap.q50 == -10).all()
