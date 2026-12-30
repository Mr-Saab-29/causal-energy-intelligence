"""Offline scenario reconciliation of the frozen v3 direct and component forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_reconciliation")
REFERENCES = ["direct", "bottom_up_paired", "bottom_up_independent"]
COLUMNS = ["direct", *rl.COMPONENTS]
CAL = pd.date_range(rl.CAL, rl.START, freq="h", inclusive="left")


def project(draws, variance, dark):
    """Minimize variance-weighted squared changes subject to balance and lower bounds."""
    if (
        draws.shape[-1] != 4
        or not np.isfinite(draws).all()
        or not np.isfinite(variance).all()
        or (variance <= 0).any()
    ):
        raise ValueError("Expected finite four-series draws and positive variances")

    # For a given multiplier the component solution is a clipped linear shift.
    # The balance gap decreases monotonically, at least at rate variance[..., 0].
    def components(multiplier):
        values = np.maximum(
            0, draws[..., 1:] + multiplier[..., None] * variance[..., 1:] * rl.SIGNS
        )
        values[..., 2] = np.where(dark, 0, values[..., 2])
        return values

    direct = draws[..., 0]
    bound = (direct - components(np.zeros_like(direct)) @ rl.SIGNS) / variance[..., 0]
    low, high = np.minimum(bound, 0), np.maximum(bound, 0)
    for _ in range(50):
        mid = (low + high) / 2
        positive = direct - mid * variance[..., 0] > components(mid) @ rl.SIGNS
        low, high = np.where(positive, mid, low), np.where(positive, high, mid)
    parts = components((low + high) / 2)
    return np.concatenate([(parts @ rl.SIGNS)[..., None], parts], axis=-1)


def reconcile(centers, calibration):
    if not centers.index.equals(CAL.append(rl.TEST)) or not calibration.index.equals(CAL):
        raise ValueError("Unexpected calibration or delivery dates")
    errors = (
        calibration[[rl.TARGET, *rl.COMPONENTS]].to_numpy() - centers.loc[CAL, COLUMNS].to_numpy()
    ).reshape(28, 24, 4)
    variance = np.maximum(errors.var(axis=0, ddof=1), 1.0)
    # A scenario uses the same historical day for all 24 leads and all four series.
    draws = centers.loc[rl.TEST, COLUMNS].to_numpy()[:, None, :] + errors[
        :, rl.TEST.hour, :
    ].transpose(1, 0, 2)
    dark = ((rl.TEST.hour >= 21) | (rl.TEST.hour < 3))[:, None]
    paths = project(draws, variance[rl.TEST.hour, None, :], dark)
    q = np.quantile(paths[:, :, 0], rl.LEVELS, axis=1).T
    pred = pd.DataFrame(
        {
            "method": "reconciled",
            "origin": rl.TEST.normalize(),
            "timestamp_utc": rl.TEST,
            "lead_hour": rl.TEST.hour + 1,
            "center": paths[:, :, 0].mean(axis=1),
        }
    )
    pred[["q10", "q50", "q90"]] = q
    gap = draws[:, :, 0] - draws[:, :, 1:] @ rl.SIGNS
    diagnostics = {
        "raw_mean_absolute_imbalance": float(np.abs(gap).mean()),
        "max_absolute_imbalance": float(np.abs(paths[:, :, 0] - paths[:, :, 1:] @ rl.SIGNS).max()),
        "raw_negative_component_draws": int((draws[:, :, 1:] < 0).any(axis=2).sum()),
    }
    return pred, paths, diagnostics


def comparison(scored):
    daily = scored.groupby(["origin", "method"]).wis.mean().unstack()
    starts = np.random.default_rng(42).integers(90, size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % 90).reshape(5000, -1)[:, :90]
    results = {}
    for method in REFERENCES:
        diff = (daily.reconciled - daily[method]).to_numpy()
        results[method] = {
            "mean_delta": float(diff.mean()),
            "days_won": int((diff < 0).sum()),
            "bootstrap_95": np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return results


def main():
    frame, _, audit = rl.source()
    source = rl.OUTPUT
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["source_sha256"] != audit["source_sha256"]
        or manifest["code_sha256"] != digest(Path(rl.__file__))
        or pd.Timestamp(manifest["training_end"]) >= rl.CAL
    ):
        raise ValueError("Unexpected source benchmark")
    centers = pd.read_csv(source / "centers.csv", index_col="timestamp_utc", parse_dates=True)
    calibration = frame.loc[CAL]
    pred, paths, diagnostics = reconcile(centers, calibration)
    original, errors = rl.forecast(centers, calibration)
    np.testing.assert_allclose(
        errors, np.load(source / "calibration_errors.npy"), atol=1e-7, rtol=0
    )
    saved = pd.read_csv(source / "predictions.csv", parse_dates=["timestamp_utc", "origin"])
    pd.testing.assert_frame_equal(
        original, saved[original.columns], atol=1e-7, rtol=0, check_dtype=False
    )
    forecasts = pd.concat([original[original.method.isin(REFERENCES)], pred], ignore_index=True)
    scored = rl.score(forecasts, frame.loc[rl.TEST, rl.TARGET])
    stats = rl.summarize(scored, ["method"]).sort_values("wis")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    stats.to_csv(OUTPUT / "scores.csv")
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    rl.summarize(scored, ["method", "lead_hour"]).to_csv(OUTPUT / "by_lead.csv")
    rl.summarize(scored, ["method", "origin"]).to_csv(OUTPUT / "daily.csv")
    np.savez_compressed(
        OUTPUT / "scenarios.npz",
        values=paths,
        columns=[rl.TARGET, *rl.COMPONENTS],
        delivery_utc=rl.TEST.astype(str).to_numpy(dtype=str),
        calibration_days=CAL[::24].astype(str).to_numpy(dtype=str),
    )
    report = {
        "benchmark": manifest["benchmark"],
        "source_sha256": audit["source_sha256"],
        "code_sha256": digest(Path(__file__)),
        "inputs": {
            name: digest(source / name)
            for name in [
                "centers.csv",
                "manifest.json",
                "predictions.csv",
                "calibration_errors.npy",
            ]
        },
        "diagnostics": diagnostics,
        "reconciled_minus_reference_wis": comparison(scored),
    }
    write_json(OUTPUT / "manifest.json", report)
    print(stats.round(3).to_string())
    print(diagnostics, comparison(scored))


if __name__ == "__main__":
    main()
