import pandas as pd
import pytest

from src.benchmarks import residual_blend_validation as validation


def test_signed_solar_and_conflicting_source_records():
    grid = pd.date_range("2019-12-01", periods=2, freq="h", tz="UTC")
    records = [
        {"date_heure": time.isoformat(), "consommation": 100, "eolien": 10, "solaire": solar}
        for time, solar in zip(
            pd.date_range(grid[0], periods=4, freq="30min"), [-1, 0, 1, 2], strict=True
        )
    ]
    records.extend([records[0], dict(records[-1], consommation=99)])
    signed = validation.hourly(records, grid, False)
    clipped = validation.hourly(records, grid, True)
    assert signed.iloc[0][validation.rl.TARGET] == 90.5
    assert clipped.iloc[0][validation.rl.TARGET] == 90
    assert pd.isna(signed.iloc[1][validation.rl.TARGET])


def test_replay_requires_leap_day_and_disjoint_history():
    assert validation.END < pd.Timestamp("2021-01-15", tz="UTC")
    assert len(validation.GRID[validation.GRID >= validation.START]) == 91 * 24
    with pytest.raises(ValueError, match="Incomplete winter"):
        validation.replay(pd.DataFrame(index=validation.GRID[:-24]), {}, {})
