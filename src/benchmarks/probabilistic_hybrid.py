"""Offline forecast combination with a delayed handoff to standard ACI."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_cold_start as cold
from src.benchmarks import probabilistic_conformal as aci
from src.benchmarks import probabilistic_intervals as intervals
from src.benchmarks.probabilistic_joint_conformal import METRICS
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/probabilistic_hybrid")
GROUP = ["start", "target", "method"]
BASELINES = ("empirical", "aci", "seeded_aci")


def seed_weight(day):
    """Fraction of the score window still supplied by pre-period days."""
    available = day - aci.DELAY
    return 1 - np.clip(available, 0, aci.WINDOW) / aci.WINDOW


def blend(standard, seeded):
    if standard.shape != seeded.shape or standard.shape[1:] != (24, 7):
        raise ValueError("Expected aligned daily quantiles")
    if not np.array_equal(standard[..., 3], seeded[..., 3]):
        raise ValueError("Point forecasts differ")
    weight = seed_weight(np.arange(1, len(standard) + 1))[:, None, None]
    result = weight * seeded + (1 - weight) * standard
    np.copyto(result, standard, where=standard == seeded)
    return result


def evaluate(part):
    grid = pd.date_range(part.start.iloc[0], periods=90 * 24, freq="h", tz="UTC")
    forecasts = {}
    for name in BASELINES:
        row = part[part.calibrator == name].sort_values("timestamp_utc").reset_index(drop=True)
        if not (
            pd.DatetimeIndex(row.timestamp_utc).equals(grid)
            and pd.DatetimeIndex(row.origin).equals(grid.normalize())
            and np.array_equal(row.lead_hour, grid.hour + 1)
            and np.array_equal(row.day, np.arange(len(grid)) // 24 + 1)
        ):
            raise ValueError(f"Invalid forecast grid for {name}")
        if name == "empirical":
            truth = row.set_index("timestamp_utc").actual
        else:
            np.testing.assert_array_equal(row.actual.to_numpy(), truth.to_numpy())
        forecasts[name] = row[intervals.COLUMNS].to_numpy().reshape(-1, 24, 7)
    forecasts["hybrid"] = blend(forecasts["aci"], forecasts["seeded_aci"])
    np.testing.assert_array_equal(forecasts["hybrid"][aci.FIRST :], forecasts["aci"][aci.FIRST :])
    keys = row[["start", "target", "day", *intervals.KEYS]]
    scores = []
    for name, q in forecasts.items():
        np.testing.assert_array_equal(q[..., 3], forecasts["empirical"][..., 3])
        pred = keys.assign(calibrator=name)
        pred[intervals.COLUMNS] = q.reshape(-1, 7)
        scores.append(intervals.score(pred, truth))
    return pd.concat(scores, ignore_index=True)


def main():
    source = cold.OUTPUT / "predictions.csv"
    data = pd.read_csv(
        source,
        parse_dates=["timestamp_utc", "origin"],
        converters={c: float for c in [*intervals.COLUMNS, "actual"]},
    )
    results = pd.concat([evaluate(part) for _, part in data.groupby(GROUP)], ignore_index=True)
    summary = []
    for period, rows in [
        ("first29", results[results.day <= aci.FIRST]),
        ("remaining61", results[results.day > aci.FIRST]),
        ("full90", results),
    ]:
        metrics = rows.groupby([*GROUP, "calibrator"])[METRICS].mean().reset_index()
        summary.append(metrics.assign(period=period))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    hybrid = results[results.calibrator == "hybrid"]
    hybrid.assign(seed_weight=seed_weight(hybrid.day)).to_csv(
        OUTPUT / "predictions.csv", index=False
    )
    pd.concat(summary).to_csv(OUTPUT / "summary.csv", index=False)
    write_json(
        OUTPUT / "manifest.json",
        {
            "source": str(source),
            "sha256": digest(source),
            "delay": aci.DELAY,
            "window": aci.WINDOW,
            "code_sha256": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
