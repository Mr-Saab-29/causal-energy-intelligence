"""Frozen historical replay outside the v3 data window."""

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.benchmarks import residual_evening as ev
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_peaks as peaks
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json
from src.data.france_regions import FRANCE_REGIONAL_WEATHER_LOCATIONS
from src.data.source_config import (
    ODRE_BASE_URL,
    ODRE_NATIONAL_HISTORICAL_DATASET,
    OPEN_METEO_ARCHIVE_BASE_URL,
)
from src.data.sources.odre import aggregate_odre_to_hourly_mwh

OUTPUT = Path("reports/residual_load_unseen")
YEAR = 2021
START = "2019-01-15"
END = "2022-03-01"
FROZEN = "c9540feb6f023671ac5460dd0bafafdfa75b0d8aac9f6d5b1bb65d3431e229cd"


def fetch(name, url, params, hashes):
    path = OUTPUT / f"{name}.json"
    if not path.exists():
        response = httpx.get(url, params=params, timeout=120, follow_redirects=True)
        response.raise_for_status()
        response.json()
        path.write_bytes(response.content)
    hashes[name] = digest(path)
    return json.loads(path.read_text())


def history(hashes):
    index = pd.date_range(START, END, inclusive="left", freq="h", tz="UTC")
    dataset = ODRE_NATIONAL_HISTORICAL_DATASET
    records = fetch(
        "energy",
        f"{ODRE_BASE_URL}/api/explore/v2.1/catalog/datasets/{dataset}/exports/json",
        {
            "where": f"date_heure >= date'{START}' AND date_heure < date'{END}'",
            "select": "date_heure,nature,consommation,eolien,solaire",
        },
        hashes,
    )
    observations = aggregate_odre_to_hourly_mwh(
        [r for r in records if r["date_heure"][:10] >= "2021-01-15"],
        scope="national",
        dataset=dataset,
    )
    frame = (
        pd.DataFrame(
            [[getattr(row, c) for c in rl.COMPONENTS] for row in observations],
            index=[row.timestamp_utc for row in observations],
            columns=rl.COMPONENTS,
        )
        .astype(float)
        .reindex(index)
    )
    frame[rl.TARGET] = frame.to_numpy() @ rl.SIGNS
    fields = ["temperature_2m", "wind_speed_10m", "shortwave_radiation"]
    weather = []
    for site in FRANCE_REGIONAL_WEATHER_LOCATIONS:
        data = fetch(
            site.city,
            f"{OPEN_METEO_ARCHIVE_BASE_URL}/v1/archive",
            {
                "latitude": site.latitude,
                "longitude": site.longitude,
                "start_date": START,
                "end_date": str(index[-1].date()),
                "hourly": ",".join(fields),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
            hashes,
        )
        hourly = pd.DataFrame(data["hourly"])
        if data["utc_offset_seconds"] or not pd.DatetimeIndex(
            pd.to_datetime(hourly.time, utc=True)
        ).equals(index):
            raise ValueError(f"Invalid weather grid for {site.city}")
        weather.append(hourly[fields].to_numpy())
    frame[peaks.WEATHER] = np.mean(weather, axis=0)
    if not np.isfinite(frame[peaks.WEATHER]).all().all():
        raise ValueError("Incomplete weather")
    return frame.loc["2021-01-15":]


def replay(frame, cfg, settings):
    _, start, end = winter.bounds(YEAR)
    if frame.index.max() != end - pd.Timedelta(hours=1) or end > pd.Timestamp(
        "2023-01-15", tz="UTC"
    ):
        raise ValueError("Expected historical window before v3")
    x = winter.features(frame[[rl.TARGET, *rl.COMPONENTS]], cfg)
    base, window = peaks.forecasts(
        x, peaks.context(frame, x.index), frame[rl.TARGET], YEAR, [ev.BASE]
    )
    design, labels, temp = ev.daily_design(frame)
    days = pd.date_range(start, end, inclusive="left")
    ridge = ev.issue(design, labels, days, pd.Timestamp(window["calibration_start"]))
    data = ev.adjust(
        base,
        ridge,
        np.repeat(temp.loc[days].to_numpy(), 24),
        settings["evening_weight"],
        settings["evening_intercept"],
    )
    return data, window


def uncertainty(data):
    """Paired circular seven-day blocks over 90 complete UTC days."""
    old, new = [
        data[data.method == m].set_index("timestamp_utc").sort_index()
        for m in (ev.BASE, "adaptive")
    ]
    pd.testing.assert_series_equal(old.actual, new.actual)
    starts = np.random.default_rng(42).integers(90, size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % 90).reshape(5000, -1)[:, :90]
    peak = old.index.isin(old.actual.nlargest(216).index) & (old.index.hour >= 18)
    result = {}
    for key, values, mask in [
        ("mae_change", new.mae - old.mae, np.ones(len(old), bool)),
        ("coverage", new.coverage80, np.ones(len(old), bool)),
        ("evening_peak_mae_change", new.mae - old.mae, peak),
        ("evening_peak_bias_change", new.bias - old.bias, peak),
    ]:
        n = mask.reshape(90, 24).sum(axis=1)[idx].sum(axis=1)
        totals = np.where(mask, values, 0.0).reshape(90, 24).sum(axis=1)[idx].sum(axis=1)
        result[key] = np.quantile(totals[n > 0] / n[n > 0], [0.025, 0.975]).tolist()
    return result


def main():
    frozen = ev.OUTPUT / "manifest.json"
    settings = json.loads(frozen.read_text())
    if digest(frozen) != FROZEN or digest(Path(ev.__file__)) != settings["code_sha256"]:
        raise ValueError("Evening specification changed")
    _, cfg, _ = rl.source()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    hashes = {}
    frame = history(hashes)
    print(frame.isna().sum(), flush=True)
    manifest = OUTPUT / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["inputs"] != hashes:
        raise ValueError("Historical inputs changed")
    data, window = replay(frame, cfg, settings)
    stats = ev.summarize(data)
    print(stats[stats.method.isin([ev.BASE, "adaptive"])].round(4).to_string(index=False))
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    stats.to_csv(OUTPUT / "scores.csv", index=False)
    write_json(
        manifest,
        {
            "inputs": hashes,
            "window": window,
            "frozen_sha256": FROZEN,
            "bootstrap_95": uncertainty(data),
            "missing_labels": int(frame[rl.TARGET].isna().sum()),
            "code_sha256": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
