"""Offline evening adjustment of the saved six-hour LightGBM winter forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmarks import residual_peaks as peaks
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, load_frame, write_json

OUTPUT = Path("reports/residual_load_evening")
BASE = "delta_recent"
BLEND = 0.25
SLOPE = 300.0
COLD = 8.0
CAP = 3500.0
RATE = 0.1


def daily_design(frame):
    """One feature row per midnight, with all 24 outputs forecast together."""
    days = frame.index[::24]
    if not frame.index.equals(pd.date_range(days[0].normalize(), periods=len(days) * 24, freq="h")):
        raise ValueError("Expected complete UTC grid")
    angle = 2 * np.pi * days.day_of_year.to_numpy()[:, None] / 365
    blocks = [np.eye(7)[days.day_of_week], np.sin(angle), np.cos(angle)]
    for key in [peaks.rl.TARGET, *peaks.rl.COMPONENTS, *peaks.WEATHER]:
        s = frame[key].ffill(limit=24)
        for lag in (1, 2, 7):
            blocks.append(s.shift(lag * 24).to_numpy().reshape(-1, 6, 4).mean(axis=-1))
        for hours in (1, 3, 6, 12, 24, 48, 168):
            blocks.append(s.shift(1).rolling(hours).mean().loc[days].to_numpy()[:, None])
    x = pd.DataFrame(np.column_stack(blocks), index=days)
    y = pd.DataFrame(frame[peaks.rl.TARGET].to_numpy().reshape(-1, 24), index=days)
    temp = frame.avg_temperature_c.shift(1).rolling(24).mean().loc[days]
    return x, y, temp


def issue(x, y, days, cutoff):
    if cutoff > days.min() or not x.loc[days].notna().all().all():
        raise ValueError("Invalid training cutoff or incomplete history")
    train = (x.index < cutoff) & x.notna().all(axis=1) & y.notna().all(axis=1)
    model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    model.fit(x.loc[train], y.loc[train])
    return model.predict(x.loc[days]).ravel()


def feedback(q, actual):
    """Adjust both half-widths equally. At day d, only d-2 is newly available."""
    if (
        len(q) % 24
        or q.shape != (len(actual), 3)
        or not np.isfinite(q).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Complete days required")
    if (np.diff(q, axis=1) < 0).any():
        raise ValueError("Crossing quantiles")
    scales = [1.0, 1.0]
    for day in range(len(q) // 24 - 2):
        section = slice(day * 24, day * 24 + 24)
        lo, mid, hi = q[section].T
        y = actual[section]
        covered = (y >= mid + scales[day] * (lo - mid)) & (y <= mid + scales[day] * (hi - mid))
        scales.append(np.clip(scales[-1] + RATE * (0.8 - covered.mean()), 0.7, 1.4))
    return np.repeat(scales, 24)[: len(q)]


def shifts(base, ridge, temp, weight, intercept):
    evening = base.lead_hour.to_numpy() >= 19
    blend = np.where(evening, weight, BLEND) * (ridge - base.q50.to_numpy())
    cold = (np.clip(SLOPE * (COLD - temp), 0, CAP) - intercept) * evening
    return blend, cold


def choose(inputs):
    """Protect both overall and ordinary evening MAE in each development winter."""
    if set(inputs) != set(winter.DEVELOPMENT):
        raise ValueError("Development winters only")
    rows = []
    for weight in (0.25, 0.4):
        for intercept in (0, 300, 600, 900):
            for year, (base, ridge, temp) in inputs.items():
                evening = base.lead_hour.to_numpy() >= 19
                peak = base.index.isin(base.nlargest(216, "actual").index)
                blend, cold = shifts(base, ridge, temp, weight, intercept)
                original = (base.q50 - base.actual).to_numpy()
                err = original + blend + cold
                difference = np.abs(err) - np.abs(original)

                rows.append(
                    {
                        "winter": year,
                        "weight": weight,
                        "intercept": intercept,
                        "overall": difference.mean(),
                        "ordinary_evening": difference[evening & ~peak].mean(),
                        "peak_evening": difference[evening & peak].mean(),
                        "peak_bias_change": err[evening & peak].mean()
                        - original[evening & peak].mean(),
                    }
                )
    table = pd.DataFrame(rows)
    groups = table.groupby(["weight", "intercept"])
    valid = (
        (groups.overall.max() <= 0)
        & (groups.ordinary_evening.max() <= 0)
        & (groups.peak_bias_change.min() > 0)
    )
    if not valid.any():
        raise ValueError("No evening candidate passed the development checks")
    best = groups.peak_evening.mean()[valid].idxmin()
    table["selected"] = table.weight.eq(best[0]) & table.intercept.eq(best[1])
    return best, table


def adjust(base, ridge, temp, weight, intercept):
    q = base[["q10", "q50", "q90"]].to_numpy()
    blend, cold = shifts(base, ridge, temp, weight, intercept)
    raw = q + (blend + cold)[:, None]
    scale = feedback(raw, base.actual.to_numpy())
    median = raw[:, 1:2]
    adjusted = median + scale[:, None] * (raw - median)
    results = []
    for name, values in [
        (BASE, q),
        ("blend", q + blend[:, None]),
        ("evening", raw),
        ("adaptive", adjusted),
    ]:
        pred = base[["winter", "origin", "timestamp_utc", "lead_hour"]].copy()
        pred["method"] = name
        pred[["q10", "q50", "q90"]] = values
        pred["width_factor"] = scale if name == "adaptive" else 1.0
        results.append(winter.score(pred, base.set_index("timestamp_utc").actual))
    return pd.concat(results, ignore_index=True)


def summarize(data):
    rows = []
    for (year, method), g in data.groupby(["winter", "method"]):
        peak = g.index.isin(g.nlargest(216, "actual").index)
        evening = g.lead_hour >= 19
        for label, part in [
            ("all", g),
            ("peak", g[peak]),
            ("evening_peak", g[evening & peak]),
            ("evening_other", g[evening & ~peak]),
            ("other", g[~peak]),
        ]:
            rows.append(
                {
                    "winter": year,
                    "method": method,
                    "group": label,
                    "n": len(part),
                    "bias": part.bias.mean(),
                    "mae": part.mae.mean(),
                    "rmse": np.sqrt(part.mse.mean()),
                    "shortfall": (-part.bias).clip(lower=0).mean(),
                    "wis": part.wis.mean(),
                    "coverage": part.coverage80.mean(),
                    "width": part.width80.mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    frame, cfg, audit = peaks.rl.source()
    source = peaks.OUTPUT / "predictions.csv"
    manifest = json.loads((peaks.OUTPUT / "manifest.json").read_text())
    if manifest["source_sha256"] != audit["source_sha256"] or manifest["selected"] != BASE:
        raise ValueError("Unexpected peak experiment")
    x, y, temp = daily_design(frame.join(load_frame(Path(cfg["source"]))[peaks.WEATHER]))
    saved = pd.read_csv(source, parse_dates=["origin", "timestamp_utc"])
    inputs = {}
    for year in (*winter.DEVELOPMENT, winter.HOLDOUT):
        _, start, end = winter.bounds(year)
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        b = saved[(saved.winter == year) & (saved.method == BASE)].sort_values("timestamp_utc")
        if not (
            pd.DatetimeIndex(b.timestamp_utc).equals(hours)
            and pd.DatetimeIndex(b.origin).equals(hours.normalize())
            and np.array_equal(b.lead_hour, hours.hour + 1)
        ):
            raise ValueError("Mismatched delivery grid")
        np.testing.assert_allclose(b.actual, frame.loc[hours, peaks.rl.TARGET], rtol=0, atol=0.001)
        cutoff = pd.Timestamp(manifest["windows"][str(year)]["calibration_start"])
        ridge = issue(x, y, hours[::24], cutoff)
        inputs[year] = (b, ridge, temp.loc[hours.normalize()].to_numpy())
    settings, search = choose({y: inputs[y] for y in winter.DEVELOPMENT})
    runs = [adjust(*args, *settings) for args in inputs.values()]
    data = pd.concat(runs, ignore_index=True)
    stats = summarize(data)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    search.to_csv(OUTPUT / "development.csv", index=False)
    stats.to_csv(OUTPUT / "scores.csv", index=False)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    winter.metrics(data)[1].to_csv(OUTPUT / "by_lead.csv")
    write_json(
        OUTPUT / "manifest.json",
        {
            "code_sha256": digest(Path(__file__)),
            "baseline_sha256": digest(source),
            "source_sha256": audit["source_sha256"],
            "windows": manifest["windows"],
            "ridge_weight": BLEND,
            "evening_weight": float(settings[0]),
            "evening_intercept": float(settings[1]),
            "cold_threshold_c": COLD,
            "mwh_per_degree": SLOPE,
            "cap_mwh": CAP,
            "rate": RATE,
            "embargo_days": 1,
            "status": "retrospective_exploratory",
        },
    )
    print(stats[stats.method.isin([BASE, "adaptive"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
