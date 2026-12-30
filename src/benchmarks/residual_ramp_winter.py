"""Frozen out-of-period ramp validation, December 2020 through February 2021."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import residual_blend_validation as history
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_ramp_calibration as calibration
from src.benchmarks import residual_ramps as ramps
from src.benchmarks import residual_reconciliation as rec
from src.benchmarks import residual_unseen as archive
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_ramp_winter")
CAL, START, END = winter.bounds(2020)
GRID = pd.date_range("2019-01-15T00:00Z", END, freq="h", inclusive="left")
TEST = GRID[GRID >= START]
PRIOR = GRID[(GRID >= CAL) & (GRID < START)]
TARGETS = [rl.TARGET, *rl.COMPONENTS]


def verify():
    hashes = {}
    for module in (rl, rec, ramps, calibration):
        path = module.OUTPUT / "manifest.json"
        if digest(Path(module.__file__)) != json.loads(path.read_text())["code_sha256"]:
            raise ValueError(f"Frozen implementation changed: {module.__name__}")
        hashes[module.__name__] = digest(path)
    energy = archive.OUTPUT / "energy.json"
    hashes["energy"] = digest(energy)
    if (
        hashes["energy"]
        != json.loads((archive.OUTPUT / "manifest.json").read_text())["inputs"]["energy"]
    ):
        raise ValueError("Historical archive changed")
    return hashes


def fit(frame, cfg):
    if not frame.index.equals(GRID) or not np.isfinite(frame.loc[CAL - ramps.HOUR :]).all().all():
        raise ValueError("Incomplete historical grid")
    blocks = []
    for target in TARGETS:
        x, _, _ = rl.training_examples(
            frame, target, {**cfg, "evaluation_start": END.isoformat()}, "calendar"
        )
        if target != rl.TARGET:
            x = x[[c for c in x if c.startswith(("lag_", "history_", "last_"))]].add_prefix(
                target + "_"
            )
        blocks.append(x)
    design = pd.concat(blocks, axis=1, join="inner")
    train = design.loc[design.index < CAL]
    future = design.loc[PRIOR.append(TEST)]
    centers = []
    for target in TARGETS:
        model = rl.lightgbm.LGBMRegressor(**rl.PARAMS)
        model.fit(train, frame.loc[train.index, target])
        centers.append(model.predict(future))
    return np.column_stack(centers), len(train)


def predict(centers, prior, anchors):
    if not prior.index.equals(PRIOR) or not anchors.index.equals(TEST[::24] - ramps.HOUR):
        raise ValueError("Unexpected calibration or anchor dates")
    errors = (prior[TARGETS].to_numpy() - centers[: len(PRIOR)]).reshape(28, 24, 4)
    point = centers[len(PRIOR) :]
    variance = np.maximum(errors.var(axis=0, ddof=1), 1.0)
    draws = point[:, None, :] + errors[:, TEST.hour, :].transpose(1, 0, 2)
    dark = ((TEST.hour >= 21) | (TEST.hour < 3))[:, None]
    paths = rec.project(draws, variance[TEST.hour, None, :], dark)
    delta = ramps.changes(paths[:, :, 0].reshape(-1, 24, 28), anchors.to_numpy())
    rows = [ramps.distribution("reconciled", delta)]
    bottom = point[:, 1:] @ rl.SIGNS
    for name, center, offsets in [
        ("direct", point[:, 0], errors[:, :, 0]),
        ("bottom_up_paired", bottom, rl.paired_errors(errors[:, :, 1:])),
        ("bottom_up_independent", bottom, rl.independent_errors(errors[:, :, 1:])),
    ]:
        rows.append(ramps.reference(name, center, offsets, anchors.to_numpy()))
    # Frozen helpers use summer timestamps for their 90 x 24 output templates.
    for row in rows:
        np.testing.assert_array_equal(row.lead_hour, TEST.hour + 1)
        row["timestamp_utc"] = TEST
        row["origin"] = TEST.normalize()
    return pd.concat(rows, ignore_index=True)


def evaluate(pred, actual):
    if not actual.index.equals(TEST):
        raise ValueError("Expected complete winter")
    candidate = pred[pred.method == "reconciled"].copy()
    raw = candidate[calibration.QUANTILES].to_numpy().reshape(90, 24, 3)
    issued = calibration.calibrate(raw, actual.to_numpy().reshape(90, 24))
    np.testing.assert_array_equal(issued[:, :, 1], raw[:, :, 1])
    candidate[calibration.QUANTILES] = issued.reshape(-1, 3)
    candidate["method"] = "calibrated"
    scored = winter.score(pd.concat([pred, candidate], ignore_index=True), actual)
    scored["direction_accuracy"] = np.sign(scored.q50) == np.sign(scored.actual)
    return scored


def intervals(scored):
    daily = scored.groupby(["origin", "method"])[["wis", "mae", "coverage80"]].mean().unstack()
    starts = np.random.default_rng(42).integers(90, size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % 90).reshape(5000, -1)[:, :90]
    result = {}
    for metric in ["coverage80", "wis", "mae"]:
        values = daily[metric]
        for ref in [None] if metric == "coverage80" else ["reconciled", *rec.REFERENCES]:
            diff = values.calibrated if ref is None else values.calibrated - values[ref]
            result[f"{metric}_{ref or 'calibrated'}"] = np.quantile(
                diff.to_numpy()[idx].mean(axis=1), [0.025, 0.975]
            ).tolist()
    return result


def main():
    hashes = verify()
    _, cfg, _ = rl.source()
    records = json.loads((archive.OUTPUT / "energy.json").read_text())
    OUTPUT.mkdir(exist_ok=True, parents=True)
    report = {
        "inputs": hashes,
        "code_sha256": digest(Path(__file__)),
        "train_before": CAL.isoformat(),
        "start": START.isoformat(),
        "end_exclusive": END.isoformat(),
    }
    for name in ["signed", "floored"]:
        frame = history.hourly(records, GRID, name == "floored")
        centers, n = fit(frame, cfg)
        y = frame[rl.TARGET]
        pred = predict(centers, frame.loc[PRIOR], y.loc[TEST[::24] - ramps.HOUR])
        scored = evaluate(pred, y.diff().loc[TEST])
        scored.to_csv(OUTPUT / f"{name}_predictions.csv", index=False)
        for label, keys in [
            ("scores", ["method"]),
            ("by_lead", ["method", "lead_hour"]),
            ("daily", ["method", "origin"]),
        ]:
            stats = rl.summarize(scored, keys).join(scored.groupby(keys).direction_accuracy.mean())
            stats.to_csv(OUTPUT / f"{name}_{label}.csv")
            if label == "scores":
                print(
                    name,
                    stats[["wis", "mae", "rmse", "coverage80", "width80", "direction_accuracy"]]
                    .round(4)
                    .to_string(),
                    flush=True,
                )
        report[name] = {
            "training_rows": n,
            "missing_labels": int(y.isna().sum()),
            "bootstrap_95": intervals(scored),
        }
    write_json(OUTPUT / "manifest.json", report)


if __name__ == "__main__":
    main()
