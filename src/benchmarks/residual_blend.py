"""Retrospective replay of frozen winter forecasts with asymmetric Ridge weights."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_evening as ev
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_blend")
SOURCES = {Path("reports/residual_load_unseen"): (2021,), ev.OUTPUT: (2023, 2024, 2025)}
QUANTILES = ["q10", "q50", "q90"]
INITIAL_WIDTH = 11000
RATE = 0.4


def revision(hours, blended_delta):
    """Reweight the archived Ridge contribution, retaining the existing cold term."""
    evening = hours.hour >= 18
    previous = np.where(evening, 0.40, 0.25)
    downward = np.where(hours.day_of_week < 5, 0.20, 0.40)
    weight = np.where(evening, np.where(blended_delta > 0, 0.70, downward), 0.35)
    holiday = hours.strftime("%m%d").isin(["1225", "0101"])
    return (weight / previous - 1) * blended_delta - 3000 * holiday


def calibrate(q, actual):
    """Apply delayed coverage feedback to four consecutive six-hour lead groups."""
    if len(actual) % 24 or q.shape != (len(actual), 3) or not len(actual):
        raise ValueError("Expected complete days")
    if not np.isfinite(q).all() or not np.isfinite(actual).all() or (np.diff(q, axis=1) <= 0).any():
        raise ValueError("Invalid observations or quantiles")
    initial = INITIAL_WIDTH / np.mean(q[:24, 2] - q[:24, 0])
    scales = np.full((len(q) // 24, 4), np.clip(initial, 0.3, 2.0))
    for day in range(len(scales) - 2):
        section = slice(24 * day, 24 * (day + 1))
        lo, mid, hi = q[section].T
        scale = np.repeat(scales[day], 6)
        y = actual[section]
        hits = (y >= mid + scale * (lo - mid)) & (y <= mid + scale * (hi - mid))
        gap = 0.8 - hits.reshape(4, 6).mean(axis=1)
        scales[day + 2] = np.clip(scales[day + 1] + RATE * (0.9 * gap.mean() + 0.1 * gap), 0.3, 2.0)
    return np.repeat(scales.ravel(), 6)


def replay(data, year):
    _, start, end = winter.bounds(year)
    hours = pd.date_range(start, end, freq="h", inclusive="left")

    def aligned(method):
        part = (
            data[(data.winter == year) & (data.method == method)]
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )
        if not (
            pd.DatetimeIndex(part.timestamp_utc).equals(hours)
            and pd.DatetimeIndex(part.origin).equals(hours.normalize())
            and np.array_equal(part.lead_hour, hours.hour + 1)
        ):
            raise ValueError("Misaligned forecast grid")
        return part

    base, blend, raw, old = map(aligned, [ev.BASE, "blend", "evening", "adaptive"])
    for part in (blend, raw, old):
        pd.testing.assert_series_equal(base.actual, part.actual)
    np.testing.assert_allclose(raw.q50, old.q50)
    shift = revision(hours, (blend.q50 - base.q50).to_numpy())
    q = raw[QUANTILES].to_numpy() + shift[:, None]
    scale = calibrate(q, base.actual.to_numpy())
    median = q[:, 1:2]
    pred = base[["winter", "origin", "timestamp_utc", "lead_hour"]].copy()
    pred[QUANTILES] = median + scale[:, None] * (q - median)
    pred["method"] = "reweighted"
    pred["width_factor"] = scale
    truth = base.set_index("timestamp_utc").actual
    return pd.concat([winter.score(part, truth) for part in (base, old, pred)], ignore_index=True)


def main():
    hashes = {}
    runs = []
    for folder, years in SOURCES.items():
        path = folder / "predictions.csv"
        hashes[str(path)] = digest(path)
        data = pd.read_csv(path, parse_dates=["timestamp_utc", "origin"])
        runs.extend(replay(data, year) for year in years)
    results = pd.concat(runs, ignore_index=True)
    stats = ev.summarize(results)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    results.to_csv(OUTPUT / "predictions.csv", index=False)
    stats.to_csv(OUTPUT / "scores.csv", index=False)
    winter.metrics(results)[1].to_csv(OUTPUT / "by_lead.csv")
    write_json(
        OUTPUT / "manifest.json",
        {"status": "retrospective", "inputs": hashes, "code_sha256": digest(Path(__file__))},
    )
    print(
        stats[stats.group.isin(["all", "evening_peak"]) & stats.method.ne(ev.BASE)]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
