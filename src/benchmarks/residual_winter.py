"""Chronological winter backtests of the direct residual load model only."""

from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from src.benchmarks import residual_load as rl
from src.benchmarks.baselines import training_examples
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/residual_load_winter")
DEVELOPMENT = (2023, 2024)
HOLDOUT = 2025
DAY = pd.Timedelta(days=1)
CAL_DAYS = 28


def bounds(year):
    start = pd.Timestamp(year=year, month=12, day=1, tz="UTC")
    end = pd.Timestamp(year=year + 1, month=3, day=1, tz="UTC")
    return start - CAL_DAYS * DAY, start, end


def features(frame, config):
    """Build the same 29 origin-safe columns as the fixed experiment."""
    blocks = []
    config = {**config, "evaluation_start": bounds(HOLDOUT)[2].isoformat()}
    for target in [rl.TARGET, *rl.COMPONENTS]:
        x, _, _ = training_examples(frame, target, config, "calendar")
        if target != rl.TARGET:
            cols = [c for c in x if c.startswith(("lag_", "history_", "last_"))]
            x = x[cols].add_prefix(target + "_")
        blocks.append(x)
    return pd.concat(blocks, axis=1, join="inner")


def fit_fold(x, y, year):
    _, start, end = bounds(year)
    # A missing first hour of history cannot be forward-filled inside the
    # seven-day context. Use the last 28 complete, eligible pre-winter days.
    prior = x.loc[x.index < start].index
    counts = prior.normalize().value_counts().sort_index()
    eligible = counts[counts == 24].index[-CAL_DAYS:]
    if len(eligible) != CAL_DAYS:
        raise ValueError("Insufficient calibration days")
    cal = eligible[0]
    hours = prior[prior.normalize().isin(eligible)].append(
        pd.date_range(start, end, freq="h", inclusive="left")
    )
    train = x.loc[x.index < cal]
    if train.empty or not x.index.is_unique or not y.index.is_unique:
        raise ValueError("Invalid training history")
    if not np.isfinite(y.reindex(hours)).all() or not np.isfinite(x.reindex(hours)).all().all():
        raise ValueError("Incomplete winter or calibration grid")
    model = lightgbm.LGBMRegressor(**rl.PARAMS)
    model.fit(train, y.loc[train.index])
    fold = pd.DataFrame(
        {"center": model.predict(x.loc[hours]), "actual": y.loc[hours]}, index=hours
    )
    return fold, {
        "train_rows": len(train),
        "train_end": train.index.max().isoformat(),
        "calibration_start": cal.isoformat(),
        "skipped_dates": [
            str(d.date()) for d in pd.date_range(cal, start, inclusive="left").difference(eligible)
        ],
        "test_start": start.isoformat(),
        "test_end_exclusive": end.isoformat(),
    }


def offsets(history, radius, correction):
    """Pool nearby leads without wrapping across the issuance boundary."""
    if history.ndim != 2 or history.shape[1] != 24 or not np.isfinite(history).all():
        raise ValueError("Expected complete daily residuals")
    p = 0.1 - correction
    return np.array(
        [
            np.quantile(history[:, max(0, h - radius) : h + radius + 1], [p, 0.5, 1 - p])
            for h in range(24)
        ]
    )


def predict(fold, year, method, days=27, radius=0, correction=0.0):
    _, start, end = bounds(year)
    if method not in ("original", "rolling", "pooled") or not 1 <= days < CAL_DAYS:
        raise ValueError("Invalid calibration method or history length")
    before = fold.index[: 24 * CAL_DAYS]
    if (
        not fold.index.is_monotonic_increasing
        or not fold.index.is_unique
        or not before.normalize().value_counts().eq(24).all()
        or not fold.index[24 * CAL_DAYS :].equals(
            pd.date_range(start, end, freq="h", inclusive="left")
        )
    ):
        raise ValueError("Unexpected fold timestamps")
    evaluation = fold.loc[start:]
    errors = (fold.actual - fold.center).to_numpy().reshape(-1, 24)
    initial = offsets(errors[:CAL_DAYS], radius, correction)
    daily = []
    for i in range(CAL_DAYS, len(errors)):
        if method == "rolling":
            # Leave one full day for reporting. No same-day or previous-day errors.
            adj = offsets(errors[i - 1 - days : i - 1], radius, correction)
        else:
            adj = initial
        daily.append(adj)
    q = np.vstack(daily) + evaluation.center.to_numpy()[:, None]
    if not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("Invalid winter forecast")
    t = evaluation.index
    return pd.DataFrame(
        {
            "winter": year,
            "method": method,
            "origin": t.normalize(),
            "timestamp_utc": t,
            "lead_hour": t.hour + 1,
            "center": evaluation.center,
            "q10": q[:, 0],
            "q50": q[:, 1],
            "q90": q[:, 2],
        }
    )


def score(pred, truth):
    data = pred.copy()
    y = data.timestamp_utc.map(truth)
    if not np.isfinite(y).all():
        raise ValueError("Missing label")
    data["actual"] = y
    data["bias"] = data.q50 - y
    data["mae"] = data.bias.abs()
    data["mse"] = data.bias**2
    for level, key in zip(rl.LEVELS, ["q10", "q50", "q90"]):
        err = y - data[key]
        data["pinball_" + key] = np.maximum(level * err, (level - 1) * err)
    data["coverage80"] = y.between(data.q10, data.q90)
    data["width80"] = data.q90 - data.q10
    data["interval_score80"] = data.width80 + 10 * (
        (data.q10 - y).clip(lower=0) + (y - data.q90).clip(lower=0)
    )
    data["wis"] = (0.5 * data.mae + 0.1 * data.interval_score80) / 1.5
    return data


def metrics(data):
    leads = rl.summarize(data, ["winter", "method", "lead_hour"])
    summary = rl.summarize(data, ["winter", "method"])
    deviation = (leads.coverage80 - 0.8).abs().groupby(level=[0, 1])
    summary["mean_lead_gap"] = deviation.mean()
    summary["worst_lead_gap"] = deviation.max()
    return summary, leads


def select(folds):
    if set(folds) != set(DEVELOPMENT):
        raise ValueError("Only development winters may enter selection")
    rows = []
    for days in (14, 21, 27):
        for radius in (0, 1, 2, 4):
            for correction in (0.0, 0.015, 0.03):
                params = {"days": days, "radius": radius, "correction": correction}
                data = pd.concat(
                    [
                        score(predict(f, year, "rolling", **params), f.actual)
                        for year, f in folds.items()
                    ]
                )
                result, _ = metrics(data)
                rows.append(
                    {
                        **params,
                        "mean_lead_gap": result.mean_lead_gap.mean(),
                        "wis": result.wis.mean(),
                    }
                )
    table = pd.DataFrame(rows)
    # Favor calibration among candidates within 5% of the lowest development WIS.
    pool = table[table.wis <= 1.05 * table.wis.min()]
    best = pool.sort_values(["mean_lead_gap", "wis"]).index[0]
    table["selected"] = table.index == best
    return {k: rows[best][k] for k in ("days", "radius", "correction")}, table


def compare_holdout(data):
    """Resample matched weeks to estimate variation in daily WIS differences."""
    daily = data.groupby(["origin", "method"]).wis.mean().unstack()
    rng = np.random.default_rng(42)
    starts = rng.integers(len(daily), size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % len(daily)).reshape(5000, -1)[:, : len(daily)]
    result = {}
    for method in ("pooled", "rolling"):
        delta = (daily[method] - daily.original).to_numpy()
        result[method] = {
            "mean": float(delta.mean()),
            "bootstrap_95": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return result


def main():
    frame, config, audit = rl.source()
    x = features(frame, config)
    folds, windows = {}, {}
    for year in DEVELOPMENT:
        folds[year], windows[year] = fit_fold(x, frame[rl.TARGET], year)
    params, search = select(folds)
    print("Selected on development winters", params, flush=True)
    folds[HOLDOUT], windows[HOLDOUT] = fit_fold(x, frame[rl.TARGET], HOLDOUT)
    results = []
    for year, f in folds.items():
        for method, settings in [("original", {}), ("pooled", params), ("rolling", params)]:
            results.append(score(predict(f, year, method, **settings), f.actual))
    data = pd.concat(results, ignore_index=True)
    summary, leads = metrics(data)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    holdout = data[data.winter == HOLDOUT]
    peak = holdout.sort_values("actual", ascending=False).groupby("method").head(216)
    rl.summarize(peak, ["method"]).to_csv(OUTPUT / "peak_decile.csv")
    summary.to_csv(OUTPUT / "scores.csv")
    leads.to_csv(OUTPUT / "by_lead.csv")
    search.to_csv(OUTPUT / "development.csv", index=False)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    write_json(
        OUTPUT / "manifest.json",
        {
            "source_sha256": audit["source_sha256"],
            "benchmark": rl.SNAPSHOT.name,
            "code_sha256": digest(Path(__file__)),
            "windows": windows,
            "params": rl.PARAMS,
            "features": list(x.columns),
            "development": DEVELOPMENT,
            "holdout": HOLDOUT,
            "calibration": params,
            "holdout_wis_minus_original": compare_holdout(holdout),
            "rolling_embargo_days": 1,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
