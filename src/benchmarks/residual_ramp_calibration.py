"""Delayed online interval calibration for the isolated v3 ramp replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks import residual_ramps as ramps
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_ramp_calibration")
RATE = 0.1
DELAY = 2
MIN_HALF_WIDTH = 0.05
QUANTILES = ["q10", "q50", "q90"]


def calibrate(q, actual):
    """Update each lead using only misses of previously issued intervals through d-2."""
    if (
        q.ndim != 3
        or q.shape[1:] != (24, 3)
        or actual.shape != q.shape[:2]
        or not np.isfinite(q).all()
        or not np.isfinite(actual).all()
        or (np.diff(q, axis=2) < 0).any()
    ):
        raise ValueError("Expected complete days and ordered quantiles")
    issued = q.astype(float, copy=True)
    offsets = np.zeros((2, 24))
    for day in range(DELAY, len(q)):
        past = day - DELAY
        lower, _, upper = issued[past].T
        misses = np.array([actual[past] < lower, actual[past] > upper])
        offsets += RATE * (misses - 0.1)
        # Shared width feedback supplements the individual 10% tail targets.
        left, right = offsets + offsets.sum(axis=0) / 2
        lo, mid, hi = q[day].T
        width = hi - lo
        issued[day, :, 0] = np.minimum(lo - left * width, mid - MIN_HALF_WIDTH * width)
        issued[day, :, 2] = np.maximum(hi + right * width, mid + MIN_HALF_WIDTH * width)
    return issued


def main():
    source = ramps.OUTPUT / "predictions.csv"
    manifest = json.loads((ramps.OUTPUT / "manifest.json").read_text())
    frame, _, audit = rl.source()
    if manifest["source_sha256"] != audit["source_sha256"] or manifest["code_sha256"] != digest(
        Path(ramps.__file__)
    ):
        raise ValueError("Unexpected ramp benchmark")
    saved = pd.read_csv(source, parse_dates=["timestamp_utc", "origin"])
    truth = frame[rl.TARGET].loc[rl.START - ramps.HOUR : rl.TEST[-1]].diff().loc[rl.TEST]
    methods = ["reconciled", *ramps.rec.REFERENCES]
    columns = ["timestamp_utc", "origin", "lead_hour", "method", *QUANTILES]
    inputs = []
    for method in methods:
        part = saved.loc[saved.method == method, columns].sort_values("timestamp_utc")
        if not (
            pd.DatetimeIndex(part.timestamp_utc).equals(rl.TEST)
            and pd.DatetimeIndex(part.origin).equals(rl.TEST.normalize())
            and np.array_equal(part.lead_hour, rl.TEST.hour + 1)
        ):
            raise ValueError("Unexpected forecast grid")
        inputs.append(part)
    candidate = inputs[0].copy()
    raw = candidate[QUANTILES].to_numpy().reshape(-1, 24, 3)
    candidate[QUANTILES] = calibrate(raw, truth.to_numpy().reshape(-1, 24)).reshape(-1, 3)
    candidate["method"] = "calibrated"
    scored = rl.score(pd.concat([*inputs, candidate], ignore_index=True), truth)
    scored["direction_accuracy"] = np.sign(scored.q50) == np.sign(scored.actual)
    scored["below"] = scored.actual < scored.q10
    scored["above"] = scored.actual > scored.q90
    OUTPUT.mkdir(exist_ok=True, parents=True)
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    for name, keys in [
        ("scores", ["method"]),
        ("by_lead", ["method", "lead_hour"]),
        ("daily", ["method", "origin"]),
    ]:
        stats = rl.summarize(scored, keys).join(
            scored.groupby(keys)[["direction_accuracy", "below", "above"]].mean()
        )
        stats.to_csv(OUTPUT / f"{name}.csv")
        if name == "scores":
            print(stats.sort_values("wis").round(4).to_string())
    write_json(
        OUTPUT / "manifest.json",
        {
            "benchmark": manifest["benchmark"],
            "status": "retrospective_online",
            "source_sha256": audit["source_sha256"],
            "predictions_sha256": digest(source),
            "code_sha256": digest(Path(__file__)),
            "rate": RATE,
            "delay_days": DELAY,
            "minimum_half_width_fraction": MIN_HALF_WIDTH,
        },
    )


if __name__ == "__main__":
    main()
