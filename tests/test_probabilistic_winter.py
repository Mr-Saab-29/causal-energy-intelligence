import pandas as pd
import pytest

from src.benchmarks import probabilistic_winter as replay


def test_historical_intervals_and_midnight_ramps():
    prior = pd.DataFrame(
        0.0,
        index=pd.date_range(
            replay.START - pd.Timedelta(days=28), replay.START, inclusive="left", freq="h"
        ),
        columns=replay.TARGETS,
    )
    centers = prior.reindex(prior.index.append(replay.TEST), fill_value=0.0)
    anchors = pd.Series(10.0, index=replay.TEST[::24] - replay.ramps.HOUR)
    outputs = dict(replay.forecasts(centers, prior, anchors))
    assert set(outputs) == {"reconciled", *replay.rec.REFERENCES}
    for load, ramp in outputs.values():
        assert load.shape == ramp.shape == (90, 24, 7)
        assert (load == 0).all()
        assert (ramp[:, 0] == -10).all()
        assert (ramp[:, 1:] == 0).all()
    with pytest.raises(ValueError, match="grid"):
        next(replay.forecasts(centers, prior, anchors.shift(freq="h")))
    with pytest.raises(ValueError, match="grid"):
        next(replay.forecasts(centers, prior.shift(freq="24h"), anchors))


def test_incomplete_winter_rejected_before_training():
    assert replay.END < replay.rl.CAL
    with pytest.raises(ValueError, match="Incomplete"):
        replay.fit(pd.DataFrame(index=replay.GRID[:-1]), {})
