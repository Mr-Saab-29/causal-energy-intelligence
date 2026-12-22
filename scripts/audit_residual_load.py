"""Read-only residual load audit. Run from repository root with optional --cloud."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("reports/benchmarks/t0_2026_05_26_to_08_23_v3")
E = B / "experiments_v1"
R = B.with_name(B.name + "_energy_rebuild")
OUT = Path("reports/residual_load_audit")
T = "timestamp_utc"
C = ["consumption_mwh", "wind_mwh", "solar_mwh"]
Q = ["q0.1", "q0.5", "q0.9"]
START = pd.Timestamp("2026-05-26", tz="UTC")
TEST = pd.date_range(START, periods=2160, freq="h", name=T)


def residual(x):
    return x[C[0]] - x[C[1]] - x[C[2]]


def history(name, frame):
    t = pd.to_datetime(frame[T], utc=True)
    assert frame[T].astype(str).str.contains(r"(?:Z|[+]00:00)$").all()
    assert t.eq(t.dt.floor("h")).all()
    print(name, t.min(), t.max(), len(t), "duplicates", t.duplicated().sum())
    if t.duplicated().any():
        raise ValueError("Resolve duplicate hours before computing lags")
    x = frame.set_index(t).drop(columns=T).sort_index().asfreq("h")
    y = residual(x)
    print(
        "absent",
        len(x) - len(t),
        "nulls",
        x[C].isna().sum().tolist(),
        "zeros",
        x[C].eq(0).sum().tolist(),
        "strict",
        y.count(),
        "negative",
        (y < 0).sum(),
    )
    monthly = (
        pd.DataFrame(
            {"expected_in_span": 1, "present": x.index.isin(t), "complete": y.notna()},
            index=x.index,
        )
        .resample("MS")
        .sum()
    )
    monthly["coverage"] = monthly.complete / monthly.expected_in_span
    monthly.to_csv(OUT / f"{name}_monthly.csv")
    print(monthly[monthly.coverage < 1].head(6))
    x.loc[y.isna(), C].to_csv(OUT / f"{name}_gaps.csv")
    if "residual_demand_mwh" in x:
        stored = x.residual_demand_mwh
        print(
            "stored-only",
            (stored.notna() & y.isna()).sum(),
            "strict-only",
            (stored.isna() & y.notna()).sum(),
            "different",
            ((stored - y).abs() > 1e-6).sum(),
        )
        for lag in (24, 168):
            z = x[f"residual_demand_lag_{lag}h"]
            print(
                lag,
                "different",
                ((z - y.shift(lag)).abs() > 1e-6).sum(),
                "unsupported",
                (z.notna() & y.shift(lag).isna()).sum(),
            )
    return x


def compare(x, ref, name):
    both = pd.concat([residual(x), residual(ref)], axis=1, keys=["source", "corrected"]).dropna()
    same = np.isclose(both.source, both.corrected, rtol=0, atol=0.001)
    half = np.isclose(2 * both.source, both.corrected, rtol=0, atol=0.001)
    print(
        name,
        "overlap, equal, half, other",
        len(both),
        same.sum(),
        half.sum(),
        (~(same | half)).sum(),
    )
    both.assign(equal=same, half=half).resample("MS").agg(
        {"source": "size", "equal": "sum", "half": "sum"}
    ).to_csv(OUT / f"{name}_units.csv")


def verify_raw(x):
    manifest = json.loads((R / "rebuild.json").read_text())
    assert (
        hashlib.sha256((R / "observed_source.csv").read_bytes()).hexdigest()
        == manifest["output_sha256"]
    )
    provenance = pd.read_csv(R / "hourly_provenance.csv", index_col=T, parse_dates=True).dataset
    rows = []
    for item in manifest["upstream_inputs"]:
        data = Path(item["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        for r in json.loads(data):
            rows.append(
                (
                    r["date_heure"],
                    item["dataset"],
                    r.get("consommation"),
                    r.get("eolien"),
                    r.get("solaire"),
                )
            )
    raw = pd.DataFrame(rows, columns=[T, "dataset", *C]).drop_duplicates()
    raw[T] = pd.to_datetime(raw[T], utc=True)
    assert not raw.duplicated([T, "dataset"]).any()
    raw[C] = raw[C].astype(float)
    for dataset, group in raw.dropna(subset=C, how="all").groupby("dataset"):
        n = 2 if dataset.endswith("cons-def") else 4
        assert group[T].dt.minute.mod(60 // n).eq(0).all()
        hourly = group.groupby(group[T].dt.floor("h"))[C].sum(min_count=n) / n
        idx = provenance[provenance == dataset].index
        print(dataset, len(idx))
        np.testing.assert_allclose(hourly.loc[idx], x.loc[idx, C], atol=0.001, rtol=0)


def explore(x):
    import matplotlib
    from statsmodels.tsa.stattools import adfuller, kpss

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = residual(x).rename("residual_mwh")
    ramp = y.diff()
    pd.concat([x[C], y, ramp.rename("ramp_mwh")], axis=1).to_csv(OUT / "strict.csv")
    print(
        pd.concat([y, ramp.rename("ramp")], axis=1).describe(
            percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
        )
    )
    print(y.idxmin(), y.idxmax(), ramp.idxmin(), ramp.idxmax(), x[C].corr())
    lo, hi = y.quantile([0.01, 0.99])
    for mask in [y <= lo, y >= hi]:
        print("tail", mask.sum(), x.loc[mask, C].mean().round().tolist())
    local = y.index.tz_convert("Europe/Paris")
    season = np.array(["DJF", "MAM", "JJA", "SON"])[local.month % 12 // 3]
    for name, key in [("hour", local.hour), ("weekday", local.weekday), ("month", local.month)]:
        summary = y.groupby(key).agg(["mean", "median", "count"])
        summary.to_csv(OUT / f"{name}.csv")
        print(name, summary["mean"].round().tolist())
    curve = y.groupby([season, local.hour]).mean().unstack(0)
    curve.to_csv(OUT / "curves.csv")
    print(curve.loc[[4, 8, 13, 14, 19, 20]])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    (curve / 1000).plot(ax=ax[0], color=["#30518e", "#e69027", "#168579", "#9e4661"], lw=2.3)
    ax[0].set(
        xlabel="Hour in Paris",
        ylabel="Mean hourly load (GWh)",
        title="Residual load by season",
        xticks=range(0, 24, 3),
    )
    ax[1].hist(ramp.dropna() / 1000, bins=65, color="#167873")
    ax[1].set(xlabel="Change in hourly load (GWh)", ylabel="Hours", title="One-hour ramps")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "profiles.png", dpi=150)
    print("acf", [(i, round(y.autocorr(i), 4)) for i in [1, 24, 168]])
    block = max((v.dropna() for _, v in y.groupby(y.isna().cumsum())), key=len)
    print(
        "continuous",
        block.index.min(),
        block.index.max(),
        len(block),
        adfuller(block, maxlag=24, autolag=None)[:2],
        kpss(block, nlags=168)[:2],
    )


def legacy():
    rows = []
    keys = {}
    for f in Path("reports/predictions").glob("*_baseline_predictions.csv"):
        d = pd.read_csv(f)
        if "target" not in d:
            continue
        d[T] = pd.to_datetime(d[T])
        keys[f.name.split("_baseline")[0]] = {
            k: set(zip(v.window, v.model, v[T])) for k, v in d.groupby("target")
        }
        for (window, target, model), g in d.groupby(["window", "target", "model"]):
            t = g[T]
            rows.append(
                [
                    f.stem,
                    window,
                    target,
                    model,
                    t.min(),
                    t.max(),
                    len(t),
                    t.duplicated().sum(),
                    len(pd.date_range(t.min(), t.max(), freq="h")) - t.nunique(),
                    g.actual_mwh.isna().sum(),
                    g.predicted_mwh.isna().sum(),
                ]
            )
    for a, b in [("supply_demand", "production_sources"), ("consumption", "production")]:
        assert keys[a]["consumption"] == keys[b]["wind"] == keys[b]["solar"]
    a = pd.DataFrame(
        rows,
        columns=[
            "file",
            "window",
            "target",
            "model",
            "start",
            "end",
            "rows",
            "duplicates",
            "internal_gaps",
            "null_actual",
            "null_prediction",
        ],
    )
    a.to_csv(OUT / "legacy.csv", index=False)
    print(a.groupby("file").sum(numeric_only=True).to_string(), a.model.unique())


def benchmark(x):
    truth = x.loc[TEST, C]
    assert truth.notna().all().all()
    y = residual(truth)
    origins = pd.read_csv(B / "origins.csv")
    assert origins.eligible.all() and len(origins) == 270
    np.testing.assert_allclose(
        pd.read_csv(B / "dataset.csv", index_col=T, parse_dates=True).loc[TEST, C], truth
    )
    scores = []

    def score(name, pred):
        error = pred - y
        assert error.notna().all()
        scores.append([name, error.abs().mean(), np.sqrt((error**2).mean()), error.mean()])

    for lag in [24, 168]:
        score(f"lag_{lag}", residual(x).shift(lag).loc[TEST])
    # Resample whole daily error vectors, preserving lead and component dependence.
    calibration = pd.date_range(START - pd.Timedelta(days=28), periods=28 * 24, freq="h")
    joint = x[C].diff(24).loc[calibration].to_numpy().reshape(28, 24, 3)
    assert np.isfinite(joint).all()
    errors = joint @ np.array([1, -1, -1])
    q = np.quantile(errors, [0.1, 0.5, 0.9], axis=0).T
    naive = residual(x).shift(24).loc[TEST]
    intervals = pd.DataFrame(naive.to_numpy()[:, None] + np.tile(q, (90, 1)), index=TEST, columns=Q)
    intervals["actual"] = y
    intervals.to_csv(OUT / "paired_daily_intervals.csv")
    print(
        "paired 80%",
        y.between(intervals[Q[0]], intervals[Q[2]]).mean(),
        (intervals[Q[2]] - intervals[Q[0]]).mean(),
    )
    groups = []
    reference = {}
    for path in [
        *B.glob("baselines/*.manifest.json"),
        *(E / "probabilistic_v1/models").glob("*.manifest.json"),
    ]:
        meta = json.loads(path.read_text())
        for field in ("label_end", "fit_label_end", "calibration_end"):
            if meta.get(field):
                assert pd.Timestamp(meta[field]) < START

    files = [E / "predictions.csv.gz", *sorted((E / "probabilistic_v1/local").glob("*.csv"))]
    for f in files:
        d = pd.read_csv(f)
        d = d[d.target.isin(C)].copy()
        d[T] = pd.to_datetime(d[T], utc=True)
        d.origin = pd.to_datetime(d.origin, utc=True)
        for (model, variant), g in d.groupby(["model", "variant"]):
            if not set(C).issubset(g.target):
                groups.append([f.name, model, variant, len(g), "partial targets", None, None])
                continue
            assert g.origin.eq(g[T].dt.normalize()).all() and g.lead_hour.eq(g[T].dt.hour + 1).all()
            assert not g.duplicated([T, "target"]).any()
            p = g.pivot(index=T, columns="target", values="prediction").reindex(TEST)[C]
            assert len(g) == 6480 and np.isfinite(p).all().all()
            if "actual" in g:
                np.testing.assert_allclose(
                    g.pivot(index=T, columns="target", values="actual")[C], truth, atol=0.001
                )
            q = g[Q].notna().all(axis=1)
            crossed = ((g[Q[0]] > g[Q[1]]) | (g[Q[1]] > g[Q[2]])).sum()
            groups.append([f.name, model, variant, len(g), "aligned", q.sum(), crossed])
            if f == files[0]:
                reference[model, variant] = p
            else:
                np.testing.assert_allclose(reference[model, variant], p)
            if variant == "calendar_30d" and f == files[0]:
                err = (p - truth).corr()
                score(model, residual(p))
                err.to_csv(OUT / f"{model}_errors.csv")
                print(model, err.values[np.triu_indices(3, 1)].round(3))
    a = pd.DataFrame(
        groups,
        columns=["file", "model", "variant", "rows", "status", "quantile_triplets", "crossed"],
    )
    a.to_csv(OUT / "alignment.csv", index=False)
    print(
        a.groupby(["model", "status"]).agg(
            {"rows": "sum", "quantile_triplets": "sum", "crossed": "sum"}
        )
    )
    result = pd.DataFrame(scores, columns=["model", "MAE", "RMSE", "bias"])
    result.to_csv(OUT / "scores.csv", index=False)
    assert result.model.is_unique
    print(result.round(2))


def training_probe():
    """Fit one fixed direct Ridge in memory. Do not select or persist a model."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.benchmarks.baselines import origin_features, training_examples
    from src.benchmarks.rebuild_energy import verify_energy_source
    from src.benchmarks.t0 import load_frame

    cfg = json.loads((B / "config.json").read_text())
    verify_energy_source(cfg)
    frame = load_frame(Path(cfg["source"]))
    target = "residual_load_mwh"
    frame[target] = residual(frame)
    features, labels, _ = training_examples(frame, target, cfg, "calendar")
    assert labels.index.max() < START
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(features, labels)
    test = pd.concat([origin_features(frame, day, target, cfg) for day in TEST[::24]])
    assert test.index.equals(TEST)
    changed = frame.copy()
    changed.loc[START:, target] = -1
    pd.testing.assert_frame_equal(test.iloc[:24], origin_features(changed, START, target, cfg))
    error = ridge.predict(test) - frame.loc[TEST, target]
    print(features.shape, labels.index.min(), labels.index.max())
    print(
        "Direct Ridge MAE, RMSE, bias", error.abs().mean(), np.sqrt((error**2).mean()), error.mean()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument(
        "--probe", action="store_true", help="Run the separate training resource check only"
    )
    args = parser.parse_args()
    if args.probe:
        training_probe()
        raise SystemExit
    OUT.mkdir(exist_ok=True, parents=True)
    x = history("v3", pd.read_csv(R / "observed_source.csv"))
    local = history(
        "features",
        pd.read_csv(
            "data/processed/modeling_price_features.csv",
            usecols=[
                T,
                *C,
                "residual_demand_mwh",
                "residual_demand_lag_24h",
                "residual_demand_lag_168h",
            ],
        ),
    )
    compare(local, x, "features")
    if args.cloud:
        import psycopg
        from dotenv import dotenv_values

        with psycopg.connect(dotenv_values(".env")["DATABASE_URL"].replace("+psycopg", "")) as conn:
            conn.read_only = True
            records = conn.execute(
                "select timestamp_utc, consumption_mwh, wind_mwh, solar_mwh from hourly_electricity_mix where region='FR' and scope='national'"
            ).fetchall()
        cloud = history(
            "cloud", pd.DataFrame(records, columns=[T, *C]).astype(dict.fromkeys(C, float))
        )
        compare(cloud, x, "cloud")
    verify_raw(x)
    explore(x)
    legacy()
    benchmark(x)
