"""Section 2.5: joint propagation of archived v3 generation and demand errors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import probabilistic as models
from src.benchmarks import probabilistic_intervals as intervals
from src.benchmarks import residual_load as rl
from src.benchmarks.t0 import digest, load_frame, write_json

OUTPUT = Path("reports/probabilistic_joint")
SOURCES = [
    "nuclear_mwh",
    "gas_mwh",
    "coal_mwh",
    "oil_mwh",
    "wind_mwh",
    "solar_mwh",
    "hydro_mwh",
    "bioenergy_mwh",
]
DEMAND = "consumption_mwh"
TOTAL = "total_production_mwh"
SERIES = [*SOURCES, DEMAND]
CAL = pd.date_range(rl.CAL, rl.START, freq="h", inclusive="left")
ARCHIVE = models.OUTPUT / "local" / "ridge_residual-calendar_30d.csv"
SEED = 42
REPEATS = 128


def recover(cfg):
    """Recover the pre-offset center and verify all three archived marginal quantiles."""
    meta = json.loads(ARCHIVE.with_suffix(".metadata.json").read_text())
    if digest(ARCHIVE) != meta["prediction_sha256"]:
        raise ValueError("Archived predictions changed")
    saved = pd.read_csv(ARCHIVE, parse_dates=["timestamp_utc", "origin"])
    centers, errors, hashes = [], [], {}
    for key in [*SERIES, TOTAL]:
        part = saved[saved.target == key].sort_values("timestamp_utc")
        if not (
            pd.DatetimeIndex(part.timestamp_utc).equals(rl.TEST)
            and pd.DatetimeIndex(part.origin).equals(rl.TEST.normalize())
            and np.array_equal(part.lead_hour, rl.TEST.hour + 1)
        ):
            raise ValueError(f"Bad delivery grid for {key}")
        bundle, info = models.fit_bundle("ridge_residual", key, "calendar", cfg)
        x, y, origins, times, hashes[key] = models.read_training(key, "calendar", rl.START)
        mask = origins >= rl.CAL
        if not (
            pd.DatetimeIndex(times[mask]).equals(CAL)
            and pd.DatetimeIndex(origins[mask]).equals(CAL.normalize())
            and pd.Timestamp(info["fit_label_end"]) < rl.CAL
        ):
            raise ValueError(f"Bad calibration grid for {key}")
        residual = (y[mask].to_numpy() - bundle["estimator"].predict(x.loc[mask])).reshape(28, 24)
        offsets = np.quantile(residual, rl.LEVELS, axis=0).T[rl.TEST.hour]
        center = part["q0.5"].to_numpy() - offsets[:, 1]
        np.testing.assert_allclose(
            center[:, None] + offsets, part[["q0.1", "q0.5", "q0.9"]], rtol=0, atol=1e-6
        )
        centers.append(center)
        errors.append(residual)
    return np.column_stack(centers), np.stack(errors, axis=-1), hashes


def independent_indices(rng, repeats):
    # Every block uses each calibration day exactly once for each series.
    return rng.random((repeats, 28, len(SERIES))).argsort(axis=1).reshape(-1, len(SERIES))


def aggregate(paths):
    generation = paths[..., : len(SOURCES)].sum(axis=-1)
    return {
        "generation": generation,
        "gap": generation - paths[..., -1],
        "wind_solar": paths[..., SOURCES.index("wind_mwh")]
        + paths[..., SOURCES.index("solar_mwh")],
    }


def scenarios(centers, errors):
    if (
        centers.shape != (len(rl.TEST), len(SERIES) + 1)
        or errors.shape != (28, 24, len(SERIES) + 1)
        or not np.isfinite(centers).all()
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Expected complete aligned forecast centers and calibration paths")
    rng = np.random.default_rng(SEED)
    joint = np.maximum(0, centers[:, None, :-1] + errors[:, rl.TEST.hour, :-1].transpose(1, 0, 2))
    rows = []
    for day, origin in enumerate(rl.TEST[::24]):
        section = slice(day * 24, day * 24 + 24)
        paths = joint[section]
        idx = independent_indices(rng, REPEATS)
        independent = paths[:, idx, np.arange(len(SERIES))]
        direct = centers[section, -1, None] + errors[:, :, -1].T
        for method, draws in [
            ("joint", aggregate(paths)),
            ("independent", aggregate(independent)),
            ("direct", {"generation": direct}),
        ]:
            for target, values in draws.items():
                part = pd.DataFrame(
                    np.quantile(values, intervals.LEVELS, axis=1).T, columns=intervals.COLUMNS
                )
                rows.append(
                    part.assign(
                        target=target,
                        method=method,
                        origin=origin,
                        timestamp_utc=rl.TEST[section],
                        lead_hour=np.arange(1, 25),
                    )
                )
    return pd.concat(rows, ignore_index=True), joint


def source_scores(centers, errors, paths, frame):
    """Distinguish changes from nonnegative clipping from dependence effects."""
    rows = []
    for i, key in enumerate(SERIES):
        raw = centers[:, i, None] + errors[:, rl.TEST.hour, i].T
        for method, draws in [("archived", raw), ("joint", paths[:, :, i])]:
            quantiles = np.quantile(draws, intervals.LEVELS, axis=1).T
            pred = pd.DataFrame(quantiles, columns=intervals.COLUMNS)
            pred["timestamp_utc"] = rl.TEST
            scores = intervals.score(pred, frame[key])
            rows.append(scores.assign(target=key, method=method))
    return pd.concat(rows, ignore_index=True)


def variogram(paths, actual):
    """Mean squared error of expected sqrt absolute source differences (order 0.5)."""
    scores = np.zeros((len(paths), 2))
    pairs = np.triu_indices(len(SOURCES), 1)
    for i, j in zip(*pairs, strict=True):
        a, b = paths[:, :, i], paths[:, :, j]
        observed = np.sqrt(abs(actual[:, i] - actual[:, j]))
        joint = np.sqrt(abs(a - b)).mean(axis=1)
        # Exact product expectation for each source pair.
        independent = np.sqrt(abs(a[:, :, None] - b[:, None, :])).mean(axis=(1, 2))
        scores[:, 0] += (observed - joint) ** 2
        scores[:, 1] += (observed - independent) ** 2
    return pd.DataFrame(scores / len(pairs[0]), index=rl.TEST, columns=["joint", "independent"])


def compare(scored):
    daily = scored.groupby(["target", "origin", "method"]).wis_multi.mean().unstack()
    starts = np.random.default_rng(SEED).integers(90, size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % 90).reshape(5000, -1)[:, :90]
    result = {}
    for target, part in daily.groupby(level=0):
        delta = (part.joint - part.independent).to_numpy()
        result[target] = {
            "mean": float(delta.mean()),
            "days_won": int((delta < 0).sum()),
            "bootstrap_95": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return result


def main():
    _, cfg, audit = rl.source()
    centers, errors, hashes = recover(cfg)
    pred, paths = scenarios(centers, errors)
    frame = load_frame(Path(cfg["source"])).loc[rl.TEST]
    actual = frame[SERIES].to_numpy()
    truth = aggregate(actual)
    np.testing.assert_allclose(truth["generation"], frame[TOTAL], rtol=0, atol=1e-6)
    scored = pd.concat(
        [
            intervals.score(pred[pred.target == key], pd.Series(y, index=rl.TEST))
            for key, y in truth.items()
        ],
        ignore_index=True,
    )
    multi = variogram(paths, actual)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    multi.to_csv(OUTPUT / "variogram.csv", index_label="timestamp_utc")
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    np.savez_compressed(
        OUTPUT / "joint_paths.npz",
        values=paths,
        series=SERIES,
        delivery_utc=rl.TEST.astype(str).to_numpy(dtype=str),
        calibration_days=CAL[::24].astype(str).to_numpy(dtype=str),
    )
    pd.DataFrame(errors[:, :, :-1].reshape(-1, len(SERIES)), columns=SERIES).corr().to_csv(
        OUTPUT / "error_correlations.csv"
    )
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
    source_scores(centers, errors, paths, frame).groupby(["target", "method"])[
        metrics
    ].mean().to_csv(OUTPUT / "by_source.csv")
    for name, extra in [("scores", []), ("daily", ["origin"]), ("by_lead", ["lead_hour"])]:
        summary = scored.groupby(["target", "method", *extra])[metrics].mean()
        summary.to_csv(OUTPUT / f"{name}.csv")
        if not extra:
            print(summary.round(4).to_string())
    report = {
        "benchmark": rl.SNAPSHOT.name,
        "source_sha256": audit["source_sha256"],
        "code_sha256": digest(Path(__file__)),
        "training_hashes": hashes,
        "archive_sha256": digest(ARCHIVE),
        "seed": SEED,
        "repeats": REPEATS,
        "variogram": multi.mean().to_dict(),
        "joint_minus_independent_wis": compare(scored),
    }
    write_json(OUTPUT / "manifest.json", report)
    print(report["variogram"], compare(scored))


if __name__ == "__main__":
    main()
