"""Offline winter peak diagnostics and direct LightGBM changes with fixed pooling."""

from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, load_frame, write_json

OUTPUT = Path("reports/residual_load_peaks")
POOL = {"radius": 2, "correction": 0.03}
BASE = "fixed_pool"
WEATHER = ["avg_temperature_c", "avg_wind_speed_mps", "avg_shortwave_radiation_wm2"]


def context(frame, index):
    """Daily features frozen at midnight UTC, using only prior hourly observations."""
    origins = index.normalize()
    features = {}
    for key in [rl.TARGET, *rl.COMPONENTS, *WEATHER]:
        s = frame[key].asfreq("h").ffill(limit=24)
        for hours in (1, 6, 24):
            recent = s.shift(1).rolling(hours).mean()
            features[f"{key}_recent_{hours}"] = recent.reindex(origins).to_numpy()
            features[f"{key}_change_{hours}"] = recent.diff(24).reindex(origins).to_numpy()
        if key in WEATHER:
            features[f"{key}_lag24"] = s.shift(24).reindex(index).to_numpy()
    return pd.DataFrame(features, index=index)


def forecasts(x, extra, y, year, methods):
    base, window = winter.fit_fold(x, y, year)
    train = x.index[x.index < base.index[0]]
    enhanced = x.join(extra)
    frames = []
    for method in methods:
        fold = base.copy()
        if method != BASE:
            # The anchor is known at issuance. Reconstruct the level before calibration.
            anchor = {
                "context": 0 * x.last_observation,
                "delta_day": x.lag_24h,
                "delta_mean": x.history_mean_24h,
                "delta_recent": extra[rl.TARGET + "_recent_6"],
            }[method]
            model = lightgbm.LGBMRegressor(**rl.PARAMS)
            model.fit(enhanced.loc[train], (y.loc[train] - anchor.loc[train]))
            fold["center"] = model.predict(enhanced.loc[fold.index]) + anchor.loc[fold.index]
        pred = winter.predict(fold, year, "pooled", **POOL)
        pred["method"] = method
        frames.append(winter.score(pred, y))
    return pd.concat(frames, ignore_index=True), window


def diagnostics(pred):
    rows = []
    for (year, method), g in pred.groupby(["winter", "method"]):
        peak = g.nlargest(216, "actual")
        top = g.nlargest(216, "q50")
        for group, part in [
            ("all", g),
            ("peak", peak),
            ("other", g.drop(peak.index)),
            ("forecast_top", top),
        ]:
            rows.append(
                {
                    "winter": year,
                    "method": method,
                    "group": group,
                    "n": len(part),
                    "bias": part.bias.mean(),
                    "mae": part.mae.mean(),
                    "wis": part.wis.mean(),
                    "shortfall": (-part.bias).clip(lower=0).mean(),
                    "under_rate": (part.bias < 0).mean(),
                    "above_q90": (part.actual > part.q90).mean(),
                    "coverage": part.coverage80.mean(),
                    "width": part.width80.mean(),
                    "peak_overlap": len(peak.index.intersection(top.index)),
                }
            )
    return pd.DataFrame(rows)


def select(dev):
    if set(dev.winter) != set(winter.DEVELOPMENT):
        raise ValueError("Selection requires development winters only")
    m = dev.groupby(["method", "group"]).mean(numeric_only=True).unstack()
    eligible = (m["wis", "all"] <= 1.02 * m.loc[BASE, ("wis", "all")]) & (
        m["mae", "other"] <= 1.02 * m.loc[BASE, ("mae", "other")]
    )
    loss = m["mae", "peak"] + m["shortfall", "peak"]
    return loss[eligible].idxmin()


def peak_comparison(test, chosen):
    """Resample matched weeks, retaining peak membership from the original ranking."""
    by_method = test.pivot(index="timestamp_utc", columns="method", values=["actual", "bias"])
    actual = by_method["actual"][BASE]
    peak = actual.index.isin(actual.nlargest(216).index)
    bias = by_method["bias"]
    delta = pd.DataFrame(
        {
            "bias": bias[chosen] - bias[BASE],
            "mae": bias[chosen].abs() - bias[BASE].abs(),
            "shortfall": (-bias[chosen]).clip(lower=0) - (-bias[BASE]).clip(lower=0),
        }
    )
    counts = peak.reshape(-1, 24).sum(axis=1)
    rng = np.random.default_rng(42)
    starts = rng.integers(len(counts), size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % len(counts)).reshape(5000, -1)[:, : len(counts)]
    n = counts[idx].sum(axis=1)
    idx = idx[n > 0]
    result = {}
    for col in delta:
        daily = np.where(peak, delta[col], 0.0).reshape(-1, 24).sum(axis=1)
        draws = daily[idx].sum(axis=1) / n[n > 0]
        result[col] = {
            "change": float(delta.loc[peak, col].mean()),
            "bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return result


def main():
    frame, cfg, audit = rl.source()
    x = winter.features(frame, cfg)
    weather = load_frame(Path(cfg["source"]))[WEATHER]
    extra = context(frame.join(weather), x.index)
    methods = [BASE, "context", "delta_day", "delta_mean", "delta_recent"]
    windows = {}
    development = []
    for year in winter.DEVELOPMENT:
        pred, windows[year] = forecasts(x, extra, frame[rl.TARGET], year, methods)
        development.append(pred)
    dev = pd.concat(development, ignore_index=True)
    chosen = select(diagnostics(dev))
    print("Selected", chosen, flush=True)
    test, windows[winter.HOLDOUT] = forecasts(
        x, extra, frame[rl.TARGET], winter.HOLDOUT, list(dict.fromkeys([BASE, chosen]))
    )
    data = pd.concat([dev, test], ignore_index=True)
    reference = pd.read_csv(winter.OUTPUT / "predictions.csv")
    reference = reference[reference.method == "pooled"]
    baseline = data[data.method == BASE]
    if (
        not pd.to_datetime(reference.timestamp_utc, utc=True)
        .reset_index(drop=True)
        .equals(baseline.timestamp_utc.reset_index(drop=True))
    ):
        raise ValueError("Winter benchmark grid mismatch")
    cols = ["q10", "q50", "q90", "actual"]
    np.testing.assert_allclose(baseline[cols], reference[cols], atol=1e-6, rtol=0)
    stats = diagnostics(data)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    peaks = (
        test.sort_values("actual", ascending=False, kind="stable")
        .groupby("method")
        .head(216)
        .copy()
    )
    peaks["lead_start"] = 1 + 6 * ((peaks.lead_hour - 1) // 6)
    peaks.groupby(["method", "lead_start"]).agg(
        hours=("actual", "size"),
        bias=("bias", "mean"),
        mae=("mae", "mean"),
        coverage=("coverage80", "mean"),
    ).to_csv(OUTPUT / "peak_leads.csv")
    stats.to_csv(OUTPUT / "scores.csv", index=False)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    winter.metrics(data)[1].to_csv(OUTPUT / "by_lead.csv")
    write_json(
        OUTPUT / "manifest.json",
        {
            "windows": windows,
            "selected": chosen,
            "peak_changes": peak_comparison(test, chosen),
            "development": winter.DEVELOPMENT,
            "evaluation": winter.HOLDOUT,
            "source_sha256": audit["source_sha256"],
            "code_sha256": digest(Path(__file__)),
            "params": rl.PARAMS,
            "pooling": POOL,
            "extra_features": list(extra.columns),
            "lightgbm": lightgbm.__version__,
        },
    )
    print(stats[stats.group.isin(["all", "peak"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
