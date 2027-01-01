"""Frozen Section 2.2 replay on the unseen 2017–18 French winter."""

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_conformal as conformal
from src.benchmarks import probabilistic_intervals as baseline
from src.benchmarks import residual_blend_validation as history
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_ramps as ramps
from src.benchmarks import residual_reconciliation as rec
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json
from src.data.source_config import ODRE_BASE_URL, ODRE_NATIONAL_HISTORICAL_DATASET

OUTPUT = Path("reports/probabilistic_winter")
_, START, END = winter.bounds(2017)
GRID = pd.date_range("2017-01-15T00:00Z", END, freq="h", inclusive="left")
TEST = GRID[GRID >= START]
TARGETS = [rl.TARGET, *rl.COMPONENTS]
URL = f"{ODRE_BASE_URL}/api/explore/v2.1/catalog/datasets/{ODRE_NATIONAL_HISTORICAL_DATASET}/exports/json"


def archive():
    path = OUTPUT / "energy.json"
    if not path.exists():
        response = httpx.get(
            URL,
            params={
                "where": "date_heure >= date'2017-01-15' AND date_heure < date'2019-03-01'",
                "select": "date_heure,nature,consommation,eolien,solaire",
            },
            timeout=120,
            follow_redirects=True,
        )
        response.raise_for_status()
        response.json()
        path.write_bytes(response.content)
    previous = OUTPUT / "manifest.json"
    if previous.exists() and digest(path) != json.loads(previous.read_text())["energy_sha256"]:
        raise ValueError("Archived energy changed")
    return json.loads(path.read_text())


def fit(frame, cfg):
    if not frame.index.equals(GRID) or not np.isfinite(frame.loc[START - ramps.HOUR :]).all().all():
        raise ValueError("Incomplete winter")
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
    # Use the same last 28 complete eligible dates as the winter benchmarks.
    prior = design.index[design.index < START]
    counts = prior.normalize().value_counts().sort_index()
    days = counts[counts == 24].index[-28:]
    calibration = prior[prior.normalize().isin(days)]
    train = design.loc[design.index < days[0]]
    future = design.loc[calibration.append(TEST)]
    centers = []
    for target in TARGETS:
        model = rl.lightgbm.LGBMRegressor(**rl.PARAMS)
        model.fit(train, frame.loc[train.index, target])
        centers.append(model.predict(future))
    return (
        pd.DataFrame(np.column_stack(centers), index=future.index, columns=TARGETS),
        calibration,
        len(train),
    )


def forecasts(centers, prior, anchors):
    if (
        len(prior) != 28 * 24
        or not prior.index.is_unique
        or not prior.index.is_monotonic_increasing
        or prior.index.max() >= START
        or not np.array_equal(prior.index.hour, np.tile(np.arange(24), 28))
        or not centers.index.equals(prior.index.append(TEST))
        or not anchors.index.equals(TEST[::24] - ramps.HOUR)
    ):
        raise ValueError("Invalid calibration or anchor grid")
    errors = (prior[TARGETS] - centers.loc[prior.index, TARGETS]).to_numpy().reshape(28, 24, 4)
    point = centers.loc[TEST, TARGETS].to_numpy()
    variance = np.maximum(errors.var(axis=0, ddof=1), 1.0)
    draws = point[:, None, :] + errors[:, TEST.hour, :].transpose(1, 0, 2)
    dark = ((TEST.hour >= 21) | (TEST.hour < 3))[:, None]
    paths = rec.project(draws, variance[TEST.hour, None, :], dark)[:, :, 0].reshape(-1, 24, 28)
    yield (
        "reconciled",
        tuple(
            np.quantile(x, baseline.LEVELS, axis=2).transpose(1, 2, 0)
            for x in (paths, ramps.changes(paths, anchors.to_numpy()))
        ),
    )
    bottom = point[:, 1:] @ rl.SIGNS
    for name, center, offsets in [
        ("direct", point[:, 0], errors[:, :, 0]),
        ("bottom_up_paired", bottom, rl.paired_errors(errors[:, :, 1:])),
        ("bottom_up_independent", bottom, rl.independent_errors(errors[:, :, 1:])),
    ]:
        yield name, baseline.reference_quantiles(center, offsets, anchors.to_numpy())


def evaluate(frame, cfg):
    centers, cal, n = fit(frame, cfg)
    truth = frame[rl.TARGET]
    rows = []
    for method, pair in forecasts(centers, frame.loc[cal], truth.loc[TEST[::24] - ramps.HOUR]):
        for target, labels, q in zip(("load", "ramp"), (truth, truth.diff()), pair, strict=True):
            issued, levels = conformal.replay(q, labels.loc[TEST].to_numpy().reshape(-1, 24))
            for name in ("empirical", "aci"):
                pred = pd.DataFrame(issued[name].reshape(-1, 7), columns=baseline.COLUMNS)
                np.testing.assert_array_equal(pred.q50.to_numpy(), q[:, :, 3].ravel())
                pred = pred.assign(
                    target=target,
                    method=method,
                    calibrator=name,
                    timestamp_utc=TEST,
                    origin=TEST.normalize(),
                    lead_hour=TEST.hour + 1,
                    evaluation=TEST >= TEST[24 * conformal.FIRST],
                )
                if name == "aci":
                    pred.loc[pred.evaluation, ["alpha50", "alpha80", "alpha90"]] = levels.reshape(
                        -1, 3
                    )
                rows.append(baseline.score(pred, labels))
    return pd.concat(rows, ignore_index=True), {
        "train_rows": n,
        "train_before": cal[0].isoformat(),
        "empirical_days": cal[::24].astype(str).tolist(),
        "missing_labels": int(truth.isna().sum()),
    }


def main():
    hashes = {}
    for module in (rl, rec, ramps, baseline, conformal):
        manifest = module.OUTPUT / "manifest.json"
        if digest(Path(module.__file__)) != json.loads(manifest.read_text())["code_sha256"]:
            raise ValueError(f"Frozen implementation changed: {module.__name__}")
        hashes[module.__name__] = digest(manifest)
    _, cfg, _ = rl.source()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = archive()
    report = {
        "frozen_manifests": hashes,
        "energy_sha256": digest(OUTPUT / "energy.json"),
        "url": URL,
        "code_sha256": digest(Path(__file__)),
        "evaluation_start": TEST[24 * conformal.FIRST].isoformat(),
        "end_exclusive": END.isoformat(),
    }
    for name in ("signed", "floored"):
        frame = history.hourly(records, GRID, name == "floored")
        data, report[name] = evaluate(frame, cfg)
        test = data[data.evaluation]
        data.to_csv(OUTPUT / f"{name}_predictions.csv", index=False)
        metrics = [
            "mae",
            "wis_multi",
            "coverage50",
            "coverage80",
            "coverage90",
            "width50",
            "width80",
            "width90",
        ]
        for label, part, extra in [
            ("scores", test, []),
            ("full_replay", data, []),
            ("by_lead", test, ["lead_hour"]),
            ("daily", test, ["origin"]),
        ]:
            summary = part.groupby(["target", "method", "calibrator", *extra])[metrics].mean()
            summary.to_csv(OUTPUT / f"{name}_{label}.csv")
            if label == "scores":
                print(
                    name, summary.xs("reconciled", level="method").round(4).to_string(), flush=True
                )
        conformal.compare(test).to_csv(OUTPUT / f"{name}_comparison.csv", index=False)
    write_json(OUTPUT / "manifest.json", report)


if __name__ == "__main__":
    main()
