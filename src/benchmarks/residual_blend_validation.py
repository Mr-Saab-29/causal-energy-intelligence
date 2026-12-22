"""Frozen 2019–20 winter replay on the previously unused part of the ODRE archive."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_blend as blend
from src.benchmarks import residual_evening as ev
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_peaks as peaks
from src.benchmarks import residual_unseen as archive
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_blend_validation")
FROZEN = "6e06554355dc7819cb7339c802f9c78909fea403fb7be613bb2c8edc60fd0928"
YEAR = 2019
_, START, END = winter.bounds(YEAR)
GRID = pd.date_range("2019-01-15T00:00Z", END, inclusive="left", freq="h", tz="UTC")


def hourly(records, grid, floor):
    # Historical solar can be negative. Integrate both signed MW readings explicitly.
    fields = ["consommation", "eolien", "solaire"]
    rows = pd.DataFrame(records)
    rows.index = pd.to_datetime(rows.date_heure, utc=True)
    values = rows[fields].dropna(how="all")
    values = values.loc[
        (values.index >= grid[0]) & (values.index < grid[-1] + pd.Timedelta(hours=1))
    ]
    if not values.index.minute.isin([0, 30]).all():
        raise ValueError("Unexpected energy cadence")
    # Discard conflicting instants instead of choosing one of two readings.
    values = values.reset_index().drop_duplicates().set_index("date_heure")
    values = values[~values.index.duplicated(keep=False)]
    halves = values.reindex(pd.date_range(grid[0], periods=2 * len(grid), freq="30min"))
    if floor:
        halves["solaire"] = halves.solaire.clip(lower=0)
    frame = pd.DataFrame(
        halves.to_numpy().reshape(-1, 2, 3).mean(axis=1), index=grid, columns=rl.COMPONENTS
    )
    frame[rl.TARGET] = frame.to_numpy() @ rl.SIGNS
    return frame


def weather():
    regions = []
    for site in archive.FRANCE_REGIONAL_WEATHER_LOCATIONS:
        payload = json.loads((archive.OUTPUT / f"{site.city}.json").read_text())
        hourly_data = pd.DataFrame(payload["hourly"])
        hourly_data.index = pd.to_datetime(hourly_data.time, utc=True)
        if payload["utc_offset_seconds"] or not hourly_data.index.is_unique:
            raise ValueError("Invalid archive timestamps")
        regions.append(
            hourly_data.loc[
                GRID, ["temperature_2m", "wind_speed_10m", "shortwave_radiation"]
            ].to_numpy()
        )
    return pd.DataFrame(np.mean(regions, axis=0), index=GRID, columns=peaks.WEATHER)


def replay(frame, cfg, settings):
    if not frame.index.equals(GRID) or not np.isfinite(frame.loc[START:]).all().all():
        raise ValueError("Incomplete winter")
    x = winter.features(frame[[rl.TARGET, *rl.COMPONENTS]], cfg)
    base, window = peaks.forecasts(
        x, peaks.context(frame, x.index), frame[rl.TARGET], YEAR, [ev.BASE]
    )
    design, labels, temp = ev.daily_design(frame)
    days = pd.date_range(START, END, inclusive="left")
    ridge = ev.issue(design, labels, days, pd.Timestamp(window["calibration_start"]))
    data = ev.adjust(
        base,
        ridge,
        np.repeat(temp.loc[days].to_numpy(), 24),
        settings["evening_weight"],
        settings["evening_intercept"],
    )
    return blend.replay(data, YEAR), window


def uncertainty(data):
    old, new = [
        data[data.method == method].set_index("timestamp_utc").sort_index()
        for method in ("adaptive", "reweighted")
    ]
    pd.testing.assert_series_equal(old.actual, new.actual)
    peak = old.index.isin(old.actual.nlargest(216).index) & (old.index.hour >= 18)
    # Thirteen matched circular weeks cover all 91 days including February 29.
    starts = np.random.default_rng(42).integers(91, size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % 91).reshape(5000, 91)
    result = {"evening_peak_days": int(peak.reshape(91, 24).any(axis=1).sum())}
    for key, values, mask in [
        ("evening_mae_change", new.mae - old.mae, peak),
        ("evening_bias_change", new.bias - old.bias, peak),
        ("coverage", new.coverage80, np.ones(len(old), bool)),
        ("mae_change", new.mae - old.mae, np.ones(len(old), bool)),
    ]:
        n = mask.reshape(91, 24).sum(axis=1)[idx].sum(axis=1)
        totals = np.where(mask, values, 0.0).reshape(91, 24).sum(axis=1)[idx].sum(axis=1)
        result[key] = np.quantile(totals[n > 0] / n[n > 0], [0.025, 0.975]).tolist()
    return result


def main():
    frozen = ev.OUTPUT / "manifest.json"
    settings = json.loads(frozen.read_text())
    if (
        digest(Path(blend.__file__)) != FROZEN
        or digest(frozen) != archive.FROZEN
        or digest(Path(ev.__file__)) != settings["code_sha256"]
    ):
        raise ValueError("Forecast specification changed")
    hashes = json.loads((archive.OUTPUT / "manifest.json").read_text())["inputs"]
    for name, expected in hashes.items():
        if digest(archive.OUTPUT / f"{name}.json") != expected:
            raise ValueError("Archive changed")
    _, cfg, _ = rl.source()
    records = json.loads((archive.OUTPUT / "energy.json").read_text())
    observations = weather()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    manifest = {"inputs": hashes, "blend_sha256": FROZEN, "code_sha256": digest(Path(__file__))}
    for name in ("signed", "floored"):
        frame = hourly(records, GRID, name == "floored").join(observations)
        data, window = replay(frame, cfg, settings)
        stats = ev.summarize(data)
        print(
            name,
            stats[stats.group.isin(["all", "evening_peak"])].round(4).to_string(index=False),
            flush=True,
        )
        data.to_csv(OUTPUT / f"{name}_predictions.csv", index=False)
        stats.to_csv(OUTPUT / f"{name}_scores.csv", index=False)
        manifest[name] = {
            "window": window,
            "bootstrap_95": uncertainty(data),
            "missing_labels": int(frame[rl.TARGET].isna().sum()),
        }
    write_json(OUTPUT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
