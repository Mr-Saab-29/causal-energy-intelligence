"""One-hour residual load ramp distributions from frozen v3 daily paths."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks import residual_reconciliation as rec
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_ramps")
HOUR = pd.Timedelta(hours=1)


def changes(paths, anchors):
    """Difference within each origin and scenario, using one observed anchor per day."""
    if (
        paths.ndim != 3
        or paths.shape[:2] != (len(anchors), 24)
        or not (np.isfinite(paths).all() and np.isfinite(anchors).all())
    ):
        raise ValueError("Expected complete daily paths and finite anchors")
    first = np.broadcast_to(anchors[:, None, None], paths[:, :1].shape)
    return np.diff(paths, axis=1, prepend=first)


def distribution(method, ramps):
    if ramps.shape[:2] != (len(rl.TEST) // 24, 24):
        raise ValueError("Unexpected ramp grid")
    q = np.quantile(ramps, rl.LEVELS, axis=2).reshape(3, -1)
    return predictions(method, q, (ramps > 0).mean(axis=2).ravel())


def predictions(method, q, p_up):
    return pd.DataFrame(
        {
            "timestamp_utc": rl.TEST,
            "origin": rl.TEST.normalize(),
            "lead_hour": rl.TEST.hour + 1,
            "method": method,
            "q10": q[0],
            "q50": q[1],
            "q90": q[2],
            "p_up": p_up,
        }
    )


def reference(method, center, errors, anchors):
    # The same calibration day is used at adjacent leads even in the independent
    # product. Difference the offsets once to avoid materializing 90 x 28^3 paths.
    base = changes(center.reshape(-1, 24, 1), anchors)
    offsets = np.diff(errors, axis=1, prepend=0.0).T
    q = np.quantile(offsets, rl.LEVELS, axis=1)
    values = base.reshape(-1, 1) + q.T[rl.TEST.hour]
    sorted_errors = np.sort(offsets, axis=1)
    p_up = np.column_stack(
        [
            1 - np.searchsorted(row, -base[:, h, 0], side="right") / len(row)
            for h, row in enumerate(sorted_errors)
        ]
    ).ravel()
    return predictions(method, values.T, p_up)


def load_paths(centers, calibration):
    with np.load(rec.OUTPUT / "scenarios.npz") as saved:
        np.testing.assert_array_equal(saved["columns"], [rl.TARGET, *rl.COMPONENTS])
        np.testing.assert_array_equal(saved["delivery_utc"], rl.TEST.astype(str))
        np.testing.assert_array_equal(saved["calibration_days"], rec.CAL[::24].astype(str))
        paths = saved["values"]
    # Also detect permutations that leave hourly marginal quantiles unchanged.
    _, expected, _ = rec.reconcile(centers, calibration)
    np.testing.assert_allclose(paths, expected, rtol=0, atol=1e-7)
    return paths[:, :, 0].reshape(-1, 24, 28)


def forecast(centers, calibration, anchors):
    if not anchors.index.equals(rl.TEST[::24] - HOUR):
        raise ValueError("Expected the hour immediately before each origin")
    _, components = rl.forecast(centers, calibration)
    paths = load_paths(centers, calibration)
    ramps = changes(paths, anchors.to_numpy())
    rows = [distribution("reconciled", ramps)]
    direct = (calibration[rl.TARGET] - centers.loc[rec.CAL, "direct"]).to_numpy().reshape(-1, 24)
    test = centers.loc[rl.TEST]
    bottom = test[rl.COMPONENTS].to_numpy() @ rl.SIGNS
    for name, center, errors in [
        ("direct", test.direct.to_numpy(), direct),
        ("bottom_up_paired", bottom, rl.paired_errors(components)),
        ("bottom_up_independent", bottom, rl.independent_errors(components)),
    ]:
        rows.append(reference(name, center, errors, anchors.to_numpy()))
    return pd.concat(rows, ignore_index=True), ramps


def main():
    frame, _, audit = rl.source()
    manifest = json.loads((rec.OUTPUT / "manifest.json").read_text())
    if manifest["source_sha256"] != audit["source_sha256"] or manifest["code_sha256"] != digest(
        Path(rec.__file__)
    ):
        raise ValueError("Reconciliation source changed")
    for name, expected in manifest["inputs"].items():
        if digest(rl.OUTPUT / name) != expected:
            raise ValueError(f"Original benchmark changed: {name}")
    centers = pd.read_csv(rl.OUTPUT / "centers.csv", index_col="timestamp_utc", parse_dates=True)
    truth = frame[rl.TARGET]
    pred, ramps = forecast(centers, frame.loc[rec.CAL], truth.loc[rl.TEST[::24] - HOUR])
    scored = rl.score(pred, truth.loc[rl.START - HOUR : rl.TEST[-1]].diff().loc[rl.TEST])
    scored["direction_accuracy"] = np.sign(scored.q50) == np.sign(scored.actual)
    scored["up_brier"] = (scored.p_up - (scored.actual > 0).astype(float)) ** 2
    OUTPUT.mkdir(exist_ok=True, parents=True)
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    np.save(OUTPUT / "reconciled_ramps.npy", ramps)
    for name, keys in [
        ("scores", ["method"]),
        ("by_lead", ["method", "lead_hour"]),
        ("daily", ["method", "origin"]),
    ]:
        stats = rl.summarize(scored, keys).join(
            scored.groupby(keys)[["direction_accuracy", "up_brier"]].mean()
        )
        stats.to_csv(OUTPUT / f"{name}.csv")
        if name == "scores":
            print(stats.sort_values("wis").round(4).to_string())
    report = {
        "benchmark": manifest["benchmark"],
        "source_sha256": audit["source_sha256"],
        "code_sha256": digest(Path(__file__)),
        "scenarios_sha256": digest(rec.OUTPUT / "scenarios.npz"),
        "reconciliation_manifest_sha256": digest(rec.OUTPUT / "manifest.json"),
        "reconciled_minus_reference_wis": rec.comparison(scored),
    }
    write_json(OUTPUT / "manifest.json", report)
    print(report["reconciled_minus_reference_wis"])


if __name__ == "__main__":
    main()
