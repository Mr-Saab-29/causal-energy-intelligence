"""Frozen joint generation and gap calibration on winter 2014–15."""

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmarks import probabilistic_conformal as aci
from src.benchmarks import probabilistic_intervals as intervals
from src.benchmarks import probabilistic_joint as joint
from src.benchmarks import probabilistic_joint_conformal as experiment
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_winter as winter
from src.benchmarks.t0 import digest, write_json
from src.data.source_config import ODRE_BASE_URL, ODRE_NATIONAL_HISTORICAL_DATASET
from src.data.sources.odre import NATIONAL_MW_FIELDS

OUTPUT = Path("reports/probabilistic_joint_winter")
URL = f"{ODRE_BASE_URL}/api/explore/v2.1/catalog/datasets/{ODRE_NATIONAL_HISTORICAL_DATASET}/exports/json"
FIELDS = {k: v for k, v in NATIONAL_MW_FIELDS.items() if v in joint.SERIES}
CAL, START, END = winter.bounds(2014)
GRID = pd.date_range("2012-01-15T00:00Z", END, freq="h", inclusive="left")
PRIOR = GRID[(GRID >= CAL) & (GRID < START)]
TEST = GRID[GRID >= START]


def archive():
    path = OUTPUT / "energy.json"
    if not path.exists():
        r = httpx.get(
            URL,
            params={
                "where": "date_heure >= date'2012-01-15' AND date_heure < date'2015-03-01'",
                "select": ",".join(["date_heure", *FIELDS]),
            },
            timeout=300,
            follow_redirects=True,
        )
        r.raise_for_status()
        r.json()
        path.write_bytes(r.content)
    previous = OUTPUT / "manifest.json"
    if previous.exists() and json.loads(previous.read_text())["energy_sha256"] != digest(path):
        raise ValueError("Archived energy changed")
    return json.loads(path.read_text())


def hourly(records, grid, floor):
    rows = pd.DataFrame(records)
    rows["date_heure"] = pd.to_datetime(rows.date_heure, utc=True)
    values = (
        rows[["date_heure", *FIELDS]].drop_duplicates().set_index("date_heure").dropna(how="all")
    )
    if not values.index.minute.isin([0, 30]).all():
        raise ValueError("Unexpected cadence")
    values = values[~values.index.duplicated(keep=False)].rename(columns=FIELDS)
    halves = values.reindex(pd.date_range(grid[0], periods=2 * len(grid), freq="30min"))[
        joint.SERIES
    ]
    if floor:
        halves[joint.SOURCES] = halves[joint.SOURCES].clip(lower=0)
    frame = pd.DataFrame(
        halves.to_numpy().reshape(len(grid), 2, -1).mean(axis=1), index=grid, columns=joint.SERIES
    )
    frame[joint.TOTAL] = frame[joint.SOURCES].sum(axis=1, skipna=False)
    return frame


def fit(frame, cfg):
    if not frame.index.equals(GRID) or not np.isfinite(frame.loc[CAL:]).all().all():
        raise ValueError("Incomplete winter or calibration grid")
    centers, errors, counts = [], [], {}
    for key in [*joint.SERIES, joint.TOTAL]:
        x, y, _ = rl.training_examples(
            frame, key, {**cfg, "evaluation_start": END.isoformat()}, "calendar"
        )
        train = x.index < CAL
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x.loc[train], y.loc[train])
        counts[key] = int(train.sum())
        centers.append(model.predict(x.loc[TEST]))
        errors.append((y.loc[PRIOR].to_numpy() - model.predict(x.loc[PRIOR])).reshape(28, 24))
    return np.column_stack(centers), np.stack(errors, axis=-1), counts


def evaluate(centers, errors, labels):
    if not labels.index.equals(TEST) or not np.array_equal(TEST.hour, rl.TEST.hour):
        raise ValueError("Expected complete winter delivery grid")
    # The frozen scenario and scoring helpers use v3 timestamps as 90-day array keys.
    # No calendar features are computed here. Restore winter dates before reporting.
    pred, _ = joint.scenarios(centers, errors)
    truth = {"generation": labels[joint.TOTAL], "gap": labels[joint.TOTAL] - labels[joint.DEMAND]}
    results = []
    for target, methods in experiment.METHODS.items():
        actual = pd.Series(truth[target].to_numpy(), index=rl.TEST)
        for method in methods:
            part = pred[(pred.target == target) & (pred.method == method)].copy()
            part["actual"] = part.timestamp_utc.map(actual)
            scored = experiment.evaluate(part, actual)
            scored["timestamp_utc"] = TEST[rl.TEST.get_indexer(scored.timestamp_utc)]
            scored["origin"] = scored.timestamp_utc.dt.normalize()
            results.append(scored)
    return pd.concat(results, ignore_index=True)


def main():
    hashes = {}
    for module in (joint, aci, intervals, experiment):
        path = module.OUTPUT / "manifest.json"
        if digest(Path(module.__file__)) != json.loads(path.read_text())["code_sha256"]:
            raise ValueError(f"Frozen implementation changed: {module.__name__}")
        hashes[module.__name__] = digest(path)
    _, cfg, _ = rl.source()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = archive()
    report = {
        "frozen_manifests": hashes,
        "url": URL,
        "energy_sha256": digest(OUTPUT / "energy.json"),
        "code_sha256": digest(Path(__file__)),
        "train_before": CAL.isoformat(),
        "winter_start": START.isoformat(),
        "evaluation_start": TEST[aci.FIRST * 24].isoformat(),
        "end_exclusive": END.isoformat(),
    }
    for name in ("signed", "floored"):
        frame = hourly(records, GRID, name == "floored")
        centers, errors, counts = fit(frame, cfg)
        data = evaluate(centers, errors, frame.loc[TEST])
        test = data[data.evaluation]
        report[name] = {
            "training_rows": counts,
            "missing_hours": int(frame.isna().any(axis=1).sum()),
        }
        data.to_csv(OUTPUT / f"{name}_predictions.csv", index=False)
        for label, rows, extra in [
            ("scores", test, []),
            ("full_replay", data, []),
            ("by_lead", test, ["lead_hour"]),
            ("daily", test, ["origin"]),
        ]:
            summary = rows.groupby(["target", "method", "calibrator", *extra])[
                experiment.METRICS
            ].mean()
            summary.to_csv(OUTPUT / f"{name}_{label}.csv")
            if label == "scores":
                print(name, summary.round(4).to_string(), flush=True)
        aci.compare(test).to_csv(OUTPUT / f"{name}_comparison.csv", index=False)
    write_json(OUTPUT / "manifest.json", report)


if __name__ == "__main__":
    main()
