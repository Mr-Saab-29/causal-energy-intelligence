"""Offline v3 residual load experiment. Run from the repository root."""

import json
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from src.benchmarks.baselines import origin_features, training_examples
from src.benchmarks.rebuild_energy import verify_energy_source
from src.benchmarks.t0 import digest, load_frame, write_json

SNAPSHOT = Path("reports/benchmarks/t0_2026_05_26_to_08_23_v3")
OUTPUT = Path("reports/residual_load_experiment")
START = pd.Timestamp("2026-05-26", tz="UTC")
CAL = START - pd.Timedelta(days=28)
TEST = pd.date_range(START, periods=90 * 24, freq="h")
COMPONENTS = ["consumption_mwh", "wind_mwh", "solar_mwh"]
TARGET = "residual_load_mwh"
SIGNS = np.array([1.0, -1.0, -1.0])
LEVELS = [0.1, 0.5, 0.9]
PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 2,
    "verbosity": -1,
}


def source():
    audit = json.loads((SNAPSHOT / "audit.json").read_text())
    for name in ("config.json", "origins.csv", "dataset.csv"):
        if digest(SNAPSHOT / name) != audit[Path(name).stem + "_sha256"]:
            raise ValueError(f"Frozen v3 input changed: {name}")
    config = json.loads((SNAPSHOT / "config.json").read_text())
    verify_energy_source(config)
    if (
        config["benchmark_id"] != SNAPSHOT.name
        or pd.Timestamp(config["evaluation_start"]) != START
        or config["evaluation_days"] != 90
        or config["horizon_hours"] != 24
        or digest(Path(config["source"])) != audit["source_sha256"]
    ):
        raise ValueError("Expected corrected v3 with the fixed 90-day window")
    origins = pd.read_csv(SNAPSHOT / "origins.csv")
    eligible = origins.loc[origins.context_days.eq(7) & origins.eligible, "origin"]
    if not pd.DatetimeIndex(pd.to_datetime(eligible, utc=True)).equals(TEST[::24]):
        raise ValueError("Missing or repeated v3 origin")
    frame = load_frame(Path(config["source"]))[COMPONENTS].copy()
    frozen = load_frame(SNAPSHOT / "dataset.csv")[COMPONENTS]
    pd.testing.assert_frame_equal(frame.loc[frozen.index], frozen)
    frame[TARGET] = frame[COMPONENTS].to_numpy() @ SIGNS
    return frame, config, audit


def design(frame, config):
    # All four models see the same inputs. Each feature block is built
    # independently from the seven days strictly before the daily origin.
    train, future = [], []
    days = pd.date_range(CAL, TEST[-1].normalize(), freq="D")
    for target in [TARGET, *COMPONENTS]:
        x, _, _ = training_examples(
            frame, target, {**config, "evaluation_start": CAL.isoformat()}, "calendar"
        )
        z = pd.concat([origin_features(frame, d, target, config) for d in days])
        if target != TARGET:
            cols = [c for c in x if c.startswith(("lag_", "history_", "last_"))]
            x, z = (a[cols].add_prefix(target + "_") for a in (x, z))
        train.append(x)
        future.append(z)
    fit = pd.concat(train, axis=1, join="inner")
    predict = pd.concat(future, axis=1)
    if (
        fit.empty
        or fit.index.max() >= CAL
        or not predict.index.equals(pd.date_range(CAL, TEST[-1], freq="h"))
    ):
        raise ValueError("Unexpected fit or inference boundary")
    return fit, predict


def paired_errors(errors):
    """Keep each complete calibration day intact across leads and components."""
    if errors.ndim != 3 or errors.shape[1:] != (24, 3) or not np.isfinite(errors).all():
        raise ValueError("Expected complete daily component errors")
    return errors @ SIGNS


def independent_errors(errors):
    # Exact empirical product at each lead, no Monte Carlo noise.
    c, w, s = errors.transpose(2, 0, 1)
    return (c[:, None, None, :] - w[None, :, None, :] - s[None, None, :, :]).reshape(-1, 24)


def forecast(centers, calibration):
    """Only calibration labels enter this function. Later rows are forecast centers."""
    dates = pd.date_range(CAL, START, freq="h", inclusive="left")
    if not calibration.index.equals(dates) or not centers.index.equals(dates.append(TEST)):
        raise ValueError("Misaligned calibration or forecast timestamps")
    cal = centers.loc[dates]
    component_errors = (calibration[COMPONENTS] - cal[COMPONENTS]).to_numpy().reshape(-1, 24, 3)
    bottom = centers.loc[TEST, COMPONENTS].to_numpy() @ SIGNS
    cases = {}
    for method in ["direct", "lag_24h", "lag_168h"]:
        errors = (calibration[TARGET] - cal[method]).to_numpy().reshape(-1, 24)
        cases[method] = centers.loc[TEST, method].to_numpy(), errors
    cases["bottom_up_paired"] = bottom, paired_errors(component_errors)
    cases["bottom_up_independent"] = bottom, independent_errors(component_errors)
    rows = []
    for method, (center, errors) in cases.items():
        offsets = np.quantile(errors, LEVELS, axis=0).T
        values = center[:, None] + offsets[TEST.hour]
        if not np.isfinite(values).all() or (np.diff(values, axis=1) < 0).any():
            raise ValueError("Invalid forecast quantiles")
        rows.append(
            pd.DataFrame(
                {
                    "method": method,
                    "origin": TEST.normalize(),
                    "timestamp_utc": TEST,
                    "lead_hour": TEST.hour + 1,
                    "center": center,
                    "q10": values[:, 0],
                    "q50": values[:, 1],
                    "q90": values[:, 2],
                }
            )
        )
    return pd.concat(rows, ignore_index=True), component_errors


def score(pred, actual):
    if not actual.index.equals(TEST) or not np.isfinite(actual).all():
        raise ValueError("All test labels required")
    out = pred.copy()
    out["actual"] = out.timestamp_utc.map(actual)
    y = out.actual
    out["bias"] = out.q50 - y
    out["mae"] = out.bias.abs()
    out["mse"] = out.bias**2
    for level, q in zip(LEVELS, ["q10", "q50", "q90"]):
        e = y - out[q]
        out["pinball_" + q] = np.maximum(level * e, (level - 1) * e)
    out["coverage80"] = y.between(out.q10, out.q90)
    out["width80"] = out.q90 - out.q10
    out["interval_score80"] = out.width80 + 10 * (
        (out.q10 - y).clip(lower=0) + (y - out.q90).clip(lower=0)
    )
    # Weighted interval score with one central interval and the median.
    out["wis"] = (0.5 * out.mae + 0.1 * out.interval_score80) / 1.5
    return out


def summarize(scored, keys):
    means = scored.groupby(keys)[
        [
            "wis",
            "mae",
            "mse",
            "bias",
            "coverage80",
            "width80",
            "interval_score80",
            "pinball_q10",
            "pinball_q50",
            "pinball_q90",
        ]
    ].mean()
    means["rmse"] = np.sqrt(means.pop("mse"))
    return means


def paired_comparison(scored):
    daily = scored.groupby(["origin", "method"]).wis.mean().unstack()
    rng = np.random.default_rng(42)
    # Circular 7-day blocks preserve within-week dependence across matched methods.
    starts = rng.integers(len(daily), size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % len(daily)).reshape(5000, -1)[:, : len(daily)]
    results = {}
    for ref in ["direct", "bottom_up_independent"]:
        diff = (daily.bottom_up_paired - daily[ref]).to_numpy()
        results[ref] = {
            "mean_delta": float(diff.mean()),
            "bootstrap_95": np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "days_paired_won": int((diff < 0).sum()),
        }
    return results


def main():
    frame, config, audit = source()
    fit, x = design(frame, config)
    centers = x[["lag_24h", "lag_168h"]].copy()
    for target in [TARGET, *COMPONENTS]:
        model = lightgbm.LGBMRegressor(**PARAMS)
        model.fit(fit, frame.loc[fit.index, target])
        centers["direct" if target == TARGET else target] = model.predict(x)
    predictions, errors = forecast(centers, frame.loc[CAL : START - pd.Timedelta(hours=1)])
    scored = score(predictions, frame.loc[TEST, TARGET])
    summary = summarize(scored, ["method"]).sort_values("wis")
    manifest = {
        "benchmark": SNAPSHOT.name,
        "source_sha256": audit["source_sha256"],
        "config_sha256": audit["config_sha256"],
        "code_sha256": digest(Path(__file__)),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "parameters": PARAMS,
        "features": list(fit.columns),
        "training_rows": len(fit),
        "training_start": fit.index.min().isoformat(),
        "training_end": fit.index.max().isoformat(),
        "calibration_start": CAL.isoformat(),
        "test_start": START.isoformat(),
        "test_end": TEST[-1].isoformat(),
        "quantiles": LEVELS,
        "component_order": COMPONENTS,
        "calibration_error_correlation": np.corrcoef(errors.reshape(-1, 3).T).tolist(),
        "paired_minus_reference_wis": paired_comparison(scored),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "scores.csv")
    summarize(scored, ["method", "lead_hour"]).to_csv(OUTPUT / "by_lead.csv")
    summarize(scored, ["method", "origin"]).to_csv(OUTPUT / "daily.csv")
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    centers.to_csv(OUTPUT / "centers.csv", index_label="timestamp_utc")
    np.save(OUTPUT / "calibration_errors.npy", errors)
    write_json(OUTPUT / "manifest.json", manifest)
    print(summary.round(3).to_string())
    print(manifest["paired_minus_reference_wis"])


if __name__ == "__main__":
    main()
