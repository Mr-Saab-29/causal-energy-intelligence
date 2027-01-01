"""Delayed adaptive conformal intervals for archived generation and net supply."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_conformal as aci
from src.benchmarks import probabilistic_intervals as intervals
from src.benchmarks import probabilistic_joint as joint
from src.benchmarks import residual_load as rl
from src.benchmarks.t0 import digest, load_frame, write_json

OUTPUT = Path("reports/probabilistic_joint_conformal")
METHODS = {"generation": ("joint", "independent", "direct"), "gap": ("joint", "independent")}
METRICS = [
    "mae",
    "wis_multi",
    "coverage50",
    "coverage80",
    "coverage90",
    "width50",
    "width80",
    "width90",
]


def evaluate(part, truth):
    part = part.sort_values("timestamp_utc").reset_index(drop=True)
    if not (
        truth.index.equals(rl.TEST)
        and pd.DatetimeIndex(part.timestamp_utc).equals(rl.TEST)
        and pd.DatetimeIndex(part.origin).equals(rl.TEST.normalize())
        and np.array_equal(part.lead_hour, rl.TEST.hour + 1)
    ):
        raise ValueError("Unexpected delivery grid")
    np.testing.assert_allclose(part.actual, truth, atol=1e-6, rtol=0)
    q = part[intervals.COLUMNS].to_numpy().reshape(-1, 24, 7)
    issued, levels = aci.replay(q, truth.to_numpy().reshape(-1, 24))
    rows = []
    for name in ("empirical", "aci"):
        pred = part[[*intervals.KEYS, "target"]].copy()
        pred["calibrator"] = name
        pred["evaluation"] = pred.origin >= rl.TEST[aci.FIRST * 24]
        pred[intervals.COLUMNS] = issued[name].reshape(-1, 7)
        np.testing.assert_array_equal(pred.q50, part.q50)
        if name == "aci":
            pred.loc[pred.evaluation, ["alpha50", "alpha80", "alpha90"]] = levels.reshape(-1, 3)
        rows.append(intervals.score(pred, truth))
    return pd.concat(rows, ignore_index=True)


def main():
    _, cfg, audit = rl.source()
    hashes = {}
    for module in (joint, aci, intervals):
        path = module.OUTPUT / "manifest.json"
        info = json.loads(path.read_text())
        if (
            digest(Path(module.__file__)) != info["code_sha256"]
            or info["source_sha256"] != audit["source_sha256"]
        ):
            raise ValueError(f"Frozen benchmark changed: {module.__name__}")
        hashes[str(path)] = digest(path)
    source = joint.OUTPUT / "predictions.csv"
    hashes[str(source)] = digest(source)
    saved = pd.read_csv(source, parse_dates=["timestamp_utc", "origin"])
    frame = load_frame(Path(cfg["source"])).loc[rl.TEST]
    labels = {"generation": frame[joint.TOTAL], "gap": frame[joint.TOTAL] - frame[joint.DEMAND]}
    results = []
    for target, methods in METHODS.items():
        for method in methods:
            part = saved[(saved.target == target) & (saved.method == method)]
            results.append(evaluate(part, labels[target]))
    data = pd.concat(results, ignore_index=True)
    keys = ["target", "method"]
    original = pd.read_csv(joint.OUTPUT / "scores.csv").set_index(keys)
    reproduced = data[data.calibrator == "empirical"].groupby(keys)[METRICS].mean()
    np.testing.assert_allclose(
        reproduced, original.loc[reproduced.index, METRICS], atol=1e-7, rtol=0
    )
    test = data[data.evaluation]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    for label, rows, extra in [
        ("scores", test, []),
        ("full_replay", data, []),
        ("by_lead", test, ["lead_hour"]),
        ("daily", test, ["origin"]),
    ]:
        summary = rows.groupby([*keys, "calibrator", *extra])[METRICS].mean()
        summary.to_csv(OUTPUT / f"{label}.csv")
        if label == "scores":
            print(summary.round(4).to_string())
    aci.compare(test).to_csv(OUTPUT / "comparison.csv", index=False)
    write_json(
        OUTPUT / "manifest.json",
        {
            "benchmark": rl.SNAPSHOT.name,
            "code_sha256": digest(Path(__file__)),
            "inputs": hashes,
            "window": aci.WINDOW,
            "delay_days": aci.DELAY,
            "gamma": aci.GAMMA,
            "evaluation_start": test.timestamp_utc.min().isoformat(),
            "evaluation_end": test.timestamp_utc.max().isoformat(),
        },
    )


if __name__ == "__main__":
    main()
