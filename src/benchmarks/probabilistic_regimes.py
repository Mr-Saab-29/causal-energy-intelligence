"""Section 2.4: pool delayed conformal scores by forecast regime and lead."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_conformal as aci
from src.benchmarks import probabilistic_intervals as base
from src.benchmarks import probabilistic_winter as winter
from src.benchmarks import residual_load as rl
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/probabilistic_regimes")
MIN_DAYS = 7
PRIOR = 56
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


def classify(features):
    """Fixed precedence and thresholds shared across methods and targets."""
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Missing forecast features")
    initial = features.iloc[: aci.WINDOW * 24]
    limits = initial.quantile(0.9).to_dict()
    limits["low_demand"] = initial.demand.quantile(0.1)
    groups = np.select(
        [
            features.ramp >= limits["ramp"],
            features.load >= limits["load"],
            features.share >= limits["share"],
            (features.demand >= limits["demand"]) | (features.demand <= limits["low_demand"]),
        ],
        ["large_ramp", "high_load", "high_renewables", "unusual_demand"],
        default="normal",
    )
    return groups.reshape(-1, 24), limits


def adjust(q, actual, groups):
    """Blend frozen ACI with a relative correction pooled across similar hours."""
    original, levels = aci.replay(q, actual)
    reference = original["aci"]
    issued = reference.copy()
    weights = np.zeros_like(actual, dtype=float)
    lo, mid, hi = q[:, :, 2::-1], q[:, :, 3:4], q[:, :, 4:]
    scale = q[:, :, 5] - q[:, :, 1]
    if groups.shape != actual.shape or (scale <= 0).any():
        raise ValueError("Invalid regime grid or empirical width")
    scores = np.maximum(lo - actual[:, :, None], actual[:, :, None] - hi) / scale[:, :, None]
    for day, alpha in enumerate(levels, start=aci.FIRST):
        end = day - aci.DELAY + 1
        history = slice(end - aci.WINDOW, end)
        for group in np.unique(groups[day]):
            mask = groups[history] == group
            n = int(mask.sum())
            if n < aci.WINDOW or mask.any(axis=1).sum() < MIN_DAYS:
                continue
            idx = groups[day] == group
            # One sorted pool, different ACI ranks for each lead and band.
            pool = np.sort(scores[history][mask], axis=0)
            rank = np.ceil((n + 1) * (1 - alpha[idx]) - 1e-12).astype(int)
            correction = pool[rank - 1, np.arange(3)] * scale[day, idx, None]
            local = aci.bands(lo[day, idx], mid[day, idx], hi[day, idx], correction)
            weight = n / (n + PRIOR)
            weights[day, idx] = weight
            issued[day, idx] += weight * (local - reference[day, idx])
    return reference, issued, weights


def components(season, cfg):
    if season == "summer":
        path = rl.OUTPUT / "centers.csv"
        metadata = json.loads((base.rec.OUTPUT / "manifest.json").read_text())
        if digest(path) != metadata["inputs"]["centers.csv"]:
            raise ValueError("Summer centers changed")
        centers = pd.read_csv(path, index_col="timestamp_utc", parse_dates=True)
        return centers.loc[rl.TEST, rl.COMPONENTS]
    # The winter replay saved quantiles only. Reproduce its pre-winter fit locally.
    path = winter.OUTPUT / "energy.json"
    if digest(path) != json.loads((winter.OUTPUT / "manifest.json").read_text())["energy_sha256"]:
        raise ValueError("Winter archive changed")
    frame = winter.history.hourly(json.loads(path.read_text()), winter.GRID, False)
    centers, _, _ = winter.fit(frame, cfg)
    return centers.loc[winter.TEST, rl.COMPONENTS]


def evaluate(saved, centers):
    hours = centers.index

    def select(target, method, calibrator):
        part = saved[
            (saved.target == target) & (saved.method == method) & (saved.calibrator == calibrator)
        ].sort_values("timestamp_utc")
        if not (
            pd.DatetimeIndex(part.timestamp_utc).equals(hours)
            and pd.DatetimeIndex(part.origin).equals(hours.normalize())
            and np.array_equal(part.lead_hour, hours.hour + 1)
        ):
            raise ValueError("Forecast grid mismatch")
        return part.reset_index(drop=True)

    demand = centers.consumption_mwh
    share = (centers.wind_mwh + centers.solar_mwh) / demand
    features = pd.DataFrame(
        {
            "load": select("load", "reconciled", "empirical").q50,
            "ramp": select("ramp", "reconciled", "empirical").q50.abs(),
            "demand": demand.to_numpy(),
            "share": share.to_numpy(),
        }
    )
    groups, limits = classify(features)
    rows = []
    for target in ["load", "ramp"]:
        for method in ["reconciled", *base.rec.REFERENCES]:
            raw = select(target, method, "empirical")
            archived = select(target, method, "aci")
            q = raw[base.COLUMNS].to_numpy().reshape(-1, 24, 7)
            actual = raw.actual.to_numpy().reshape(-1, 24)
            ref, issued, weights = adjust(q, actual, groups)
            np.testing.assert_allclose(
                ref.reshape(-1, 7), archived[base.COLUMNS], atol=1e-6, rtol=0
            )
            np.testing.assert_array_equal(issued[:, :, 3], q[:, :, 3])
            for name, values in [("aci", ref), ("regime", issued)]:
                pred = raw[[*base.KEYS, "target"]].copy()
                pred[base.COLUMNS] = values.reshape(-1, 7)
                pred["calibrator"] = name
                pred["regime"] = groups.ravel()
                pred["pool_weight"] = weights.ravel() if name == "regime" else 0.0
                rows.append(base.score(pred, raw.set_index("timestamp_utc").actual))
    return pd.concat(rows, ignore_index=True), limits


def compare(data):
    """Paired weekly blocks, separately within each historical replay."""
    daily = (
        data.groupby(["season", "target", "method", "origin", "calibrator"])
        .wis_multi.mean()
        .unstack()
    )
    rows = []
    for keys, part in daily.groupby(level=[0, 1, 2]):
        delta = (part.regime - part.aci).to_numpy()
        n = len(delta)
        starts = np.random.default_rng(42).integers(n, size=(5000, (n + 6) // 7, 1))
        idx = ((starts + np.arange(7)) % n).reshape(5000, -1)[:, :n]
        low, high = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
        rows.append([*keys, delta.mean(), low, high, int((delta < 0).sum())])
    return pd.DataFrame(
        rows, columns=["season", "target", "method", "wis_change", "lower95", "upper95", "days_won"]
    )


def main():
    _, cfg, _ = rl.source()
    report = {"code_sha256": digest(Path(__file__)), "min_days": MIN_DAYS, "prior": PRIOR}
    for module in (base, aci, winter):
        if (
            digest(Path(module.__file__))
            != json.loads((module.OUTPUT / "manifest.json").read_text())["code_sha256"]
        ):
            raise ValueError("Frozen experiment changed")
    runs = []
    for season, path in [
        ("summer", aci.OUTPUT / "predictions.csv"),
        ("winter", winter.OUTPUT / "signed_predictions.csv"),
    ]:
        saved = pd.read_csv(path, parse_dates=["timestamp_utc", "origin"])
        data, limits = evaluate(saved, components(season, cfg))
        data["season"] = season
        data["evaluation"] = data.origin >= data.origin.min() + pd.Timedelta(days=aci.FIRST)
        runs.append(data)
        report[season] = {"thresholds": limits, "source_sha256": digest(path)}
    all_rows = pd.concat(runs, ignore_index=True)
    test = all_rows[all_rows.evaluation]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    all_rows.to_csv(OUTPUT / "predictions.csv", index=False)
    for name, extra in [
        ("scores", []),
        ("by_regime", ["regime"]),
        ("by_lead", ["lead_hour"]),
        ("daily", ["origin"]),
    ]:
        grouped = test.groupby(["season", "target", "method", "calibrator", *extra])
        scores = grouped[METRICS].mean()
        scores["hours"] = grouped.size()
        scores.to_csv(OUTPUT / f"{name}.csv")
        if not extra:
            print(scores.xs("reconciled", level="method").round(4).to_string())
    compare(test).to_csv(OUTPUT / "comparison.csv", index=False)
    write_json(OUTPUT / "manifest.json", report)


if __name__ == "__main__":
    main()
