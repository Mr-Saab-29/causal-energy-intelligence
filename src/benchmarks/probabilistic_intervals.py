"""Section 2 baseline: nested empirical intervals on frozen v3 load and ramp paths."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks import residual_ramps as ramps
from src.benchmarks import residual_reconciliation as rec
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/probabilistic_intervals")
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
LEVELS = np.array(PERCENTILES) / 100
COLUMNS = [f"q{p:02d}" for p in PERCENTILES]
KEYS = ["method", "origin", "timestamp_utc", "lead_hour"]


def reference_quantiles(center, errors, anchors):
    """Use translation invariance to avoid expanding 28^3 draws across 90 origins."""
    base = center.reshape(-1, 24, 1)
    load = base + np.quantile(errors, LEVELS, axis=0).T
    # Keep the calibration-day index paired across adjacent hours.
    differences = np.diff(errors, axis=1, prepend=0.0)
    ramp = ramps.changes(base, anchors) + np.quantile(differences, LEVELS, axis=0).T
    return load, ramp


def forecast(centers, calibration, anchors):
    if not anchors.index.equals(rl.TEST[::24] - ramps.HOUR):
        raise ValueError("Expected pre-origin ramp anchors")
    _, components = rl.forecast(centers, calibration)
    paths = ramps.load_paths(centers, calibration)
    forecasts = {
        "reconciled": tuple(
            np.quantile(x, LEVELS, axis=2).transpose(1, 2, 0)
            for x in (paths, ramps.changes(paths, anchors.to_numpy()))
        )
    }
    direct = (calibration[rl.TARGET] - centers.loc[rec.CAL, "direct"]).to_numpy().reshape(-1, 24)
    test = centers.loc[rl.TEST]
    bottom = test[rl.COMPONENTS].to_numpy() @ rl.SIGNS
    for name, center, errors in [
        ("direct", test.direct.to_numpy(), direct),
        ("bottom_up_paired", bottom, rl.paired_errors(components)),
        ("bottom_up_independent", bottom, rl.independent_errors(components)),
    ]:
        forecasts[name] = reference_quantiles(center, errors, anchors.to_numpy())
    rows = []
    for method, pair in forecasts.items():
        for target, values in zip(("load", "ramp"), pair, strict=True):
            part = pd.DataFrame(values.reshape(len(rl.TEST), -1), columns=COLUMNS)
            rows.append(
                part.assign(
                    target=target,
                    method=method,
                    origin=rl.TEST.normalize(),
                    timestamp_utc=rl.TEST,
                    lead_hour=rl.TEST.hour.astype("int64") + 1,
                )
            )
    return pd.concat(rows, ignore_index=True)


def score(pred, truth):
    out = pred.copy()
    q = out[COLUMNS].to_numpy()
    y = out.timestamp_utc.map(truth).to_numpy()
    if not np.isfinite(y).all() or not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("Missing observations or invalid quantiles")
    out["actual"] = y
    out["mae"] = abs(y - out.q50)
    err = y[:, None] - q
    loss = np.maximum(LEVELS * err, (LEVELS - 1) * err)
    out[["pinball_" + col for col in COLUMNS]] = loss
    # Standard central-interval WIS equals twice the mean of the seven pinball losses.
    out["wis_multi"] = 2 * loss.mean(axis=1)
    for tail in (25, 10, 5):
        level = 100 - 2 * tail
        lo, hi = out[f"q{tail:02d}"], out[f"q{100 - tail}"]
        out[f"coverage{level}"] = out.actual.between(lo, hi)
        out[f"width{level}"] = hi - lo
        out[f"interval_score{level}"] = (
            hi - lo + 100 / tail * ((lo - y).clip(lower=0) + (y - hi).clip(lower=0))
        )
    return out


def main():
    frame, _, audit = rl.source()
    manifest = json.loads((rec.OUTPUT / "manifest.json").read_text())
    if manifest["source_sha256"] != audit["source_sha256"]:
        raise ValueError("Unexpected reconciliation source")
    for name, expected in manifest["inputs"].items():
        if digest(rl.OUTPUT / name) != expected:
            raise ValueError(f"Original benchmark changed: {name}")
    centers = pd.read_csv(rl.OUTPUT / "centers.csv", index_col="timestamp_utc", parse_dates=True)
    truth = frame[rl.TARGET]
    predictions = forecast(centers, frame.loc[rec.CAL], truth.loc[rl.TEST[::24] - ramps.HOUR])
    inputs = [rl.OUTPUT / "centers.csv", rec.OUTPUT / "scenarios.npz", rec.OUTPUT / "manifest.json"]
    results = []
    for target, folder, labels in [
        ("load", rec.OUTPUT, truth),
        ("ramp", ramps.OUTPUT, truth.diff()),
    ]:
        path = folder / "predictions.csv"
        inputs.append(path)
        old = pd.read_csv(path, parse_dates=["timestamp_utc", "origin"])
        part = score(predictions[predictions.target == target], labels)
        cols = ["q10", "q50", "q90", "actual"]
        pd.testing.assert_frame_equal(
            part.set_index(KEYS).sort_index()[cols],
            old.set_index(KEYS).sort_index()[cols],
            rtol=0,
            atol=1e-7,
            check_dtype=False,
        )
        results.append(part)
    data = pd.concat(results, ignore_index=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    metrics = data.columns[data.columns.get_loc("mae") :]
    for name, extra in [("scores", []), ("by_lead", ["lead_hour"]), ("daily", ["origin"])]:
        summary = data.groupby(["target", "method", *extra])[list(metrics)].mean()
        summary.to_csv(OUTPUT / f"{name}.csv")
        if not extra:
            print(summary[["wis_multi", "mae", "coverage50", "coverage80", "coverage90"]].round(4))
    write_json(
        OUTPUT / "manifest.json",
        {
            "benchmark": manifest["benchmark"],
            "source_sha256": audit["source_sha256"],
            "inputs": {str(p): digest(p) for p in inputs},
            "code_sha256": digest(Path(__file__)),
            "percentiles": list(PERCENTILES),
            "calibration_days": 28,
            "method": "empirical",
        },
    )


if __name__ == "__main__":
    main()
