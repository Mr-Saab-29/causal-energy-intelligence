"""Offline delayed ACI initialized with earlier out-of-sample forecast errors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmarks import probabilistic_conformal as aci
from src.benchmarks import probabilistic_intervals as intervals
from src.benchmarks import probabilistic_joint as joint
from src.benchmarks import probabilistic_joint_conformal as jc
from src.benchmarks import probabilistic_joint_winter as jw
from src.benchmarks import probabilistic_winter as pw
from src.benchmarks import residual_load as rl
from src.benchmarks import residual_ramps as ramps
from src.benchmarks import residual_reconciliation as rec
from src.benchmarks.t0 import digest, load_frame, write_json

OUTPUT = Path("reports/probabilistic_cold_start")


def split(index, start):
    """Reserve separate days for scenario construction and forecast scoring."""
    prior = index[index < start]
    counts = prior.normalize().value_counts().sort_index()
    days = counts[counts == 24].index
    n = aci.WINDOW + aci.FIRST
    if (
        len(days) <= n
        or not prior.is_unique
        or not prior.is_monotonic_increasing
        or days[-1] != start - pd.Timedelta(days=1)
    ):
        raise ValueError("Insufficient or invalid pre-period history")
    return tuple(
        prior[prior.normalize().isin(d)] for d in (days[-n : -aci.FIRST], days[-aci.FIRST :])
    )


def fit(frame, cfg, start, generation):
    targets = [*joint.SERIES, joint.TOTAL] if generation else pw.TARGETS
    blocks = []
    for target in targets:
        x, _, _ = rl.training_examples(
            frame, target, {**cfg, "evaluation_start": start.isoformat()}, "calendar"
        )
        if not generation and target != rl.TARGET:
            x = x[[c for c in x if c.startswith(("lag_", "history_", "last_"))]].add_prefix(
                target + "_"
            )
        blocks.append(x)
    design = pd.concat(blocks, axis=1, join="inner")
    cal, seed = split(design.index, start)
    centers = []
    for target, x in zip(targets, blocks, strict=True):
        if generation:
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        else:
            x = design
            model = rl.lightgbm.LGBMRegressor(**rl.PARAMS)
        train = x.loc[x.index < cal[0]]
        model.fit(train, frame.loc[train.index, target])
        centers.append(model.predict(x.loc[cal.append(seed)]))
    fitted = np.column_stack(centers)
    errors = (frame.loc[cal, targets].to_numpy() - fitted[: len(cal)]).reshape(28, 24, -1)
    return cal, seed, fitted[len(cal) :], errors


def quantiles(paths):
    return np.quantile(paths.reshape(len(paths) // 24, 24, -1), intervals.LEVELS, axis=2).transpose(
        1, 2, 0
    )


def forecasts(frame, seed, point, errors, generation):
    draws = point[:, None, :] + errors[:, seed.hour, :].transpose(1, 0, 2)
    if generation:
        rng = np.random.default_rng(joint.SEED)
        paths = np.maximum(0, draws[:, :, :-1])
        paired = joint.aggregate(paths)
        independent = []
        for day in np.split(paths, len(seed) // 24):
            idx = joint.independent_indices(rng, joint.REPEATS)
            independent.append(joint.aggregate(day[:, idx, np.arange(len(joint.SERIES))]))
        for target in jc.METHODS:
            yield target, "joint", quantiles(paired[target])
            yield target, "independent", quantiles(np.concatenate([d[target] for d in independent]))
        yield "generation", "direct", quantiles(draws[:, :, -1])
        return
    anchors = frame.loc[seed[::24] - ramps.HOUR, rl.TARGET].to_numpy()
    variance = np.maximum(errors.var(axis=0, ddof=1), 1.0)
    dark = ((seed.hour >= 21) | (seed.hour < 3))[:, None]
    paths = rec.project(draws, variance[seed.hour, None, :], dark)[:, :, 0]
    yield "load", "reconciled", quantiles(paths)
    changes = ramps.changes(paths.reshape(-1, 24, 28), anchors)
    yield "ramp", "reconciled", quantiles(changes.reshape(len(seed), 28))
    bottom = point[:, 1:] @ rl.SIGNS
    for method, center, offset in [
        ("direct", point[:, 0], errors[:, :, 0]),
        ("bottom_up_paired", bottom, rl.paired_errors(errors[:, :, 1:])),
        ("bottom_up_independent", bottom, rl.independent_errors(errors[:, :, 1:])),
    ]:
        load, ramp = intervals.reference_quantiles(center, offset, anchors)
        yield "load", method, load
        yield "ramp", method, ramp


def seeded(seed_q, seed_y, q, y):
    if len(seed_q) != aci.FIRST or seed_y.shape != seed_q.shape[:2]:
        raise ValueError("Expected 29 pre-period days")
    issued, _ = aci.replay(np.concatenate([seed_q, q]), np.concatenate([seed_y, y]))
    return issued["aci"][aci.FIRST :]


def evaluate(frame, cfg, test, archive, generation):
    cal, seed, point, errors = fit(frame, cfg, test[0], generation)
    saved = pd.read_csv(archive, parse_dates=["timestamp_utc", "origin"])
    labels = (
        {"generation": frame[joint.TOTAL], "gap": frame[joint.TOTAL] - frame[joint.DEMAND]}
        if generation
        else {"load": frame[rl.TARGET], "ramp": frame[rl.TARGET].diff()}
    )
    rows = []
    history = []
    for target, method, prior in forecasts(frame, seed, point, errors, generation):
        truth = labels[target]
        hist = pd.DataFrame(prior.reshape(-1, 7), columns=intervals.COLUMNS)
        history.append(
            hist.assign(
                timestamp_utc=seed, target=target, method=method, actual=truth.loc[seed].to_numpy()
            )
        )
        part = saved[(saved.target == target) & (saved.method == method)].sort_values(
            "timestamp_utc"
        )
        base = part[part.calibrator == "empirical"]
        q = base[intervals.COLUMNS].to_numpy().reshape(-1, 24, 7)
        y = truth.loc[test].to_numpy().reshape(-1, 24)
        issued, _ = aci.replay(q, y)
        issued["seeded_aci"] = seeded(prior, truth.loc[seed].to_numpy().reshape(-1, 24), q, y)
        for name in ("empirical", "aci", "seeded_aci"):
            values = issued[name].reshape(-1, 7)
            if name != "seeded_aci":
                old = part[part.calibrator == name]
                if (
                    not pd.DatetimeIndex(old.timestamp_utc).equals(test)
                    or not pd.DatetimeIndex(old.origin).equals(test.normalize())
                    or not np.array_equal(old.lead_hour, test.hour + 1)
                ):
                    raise ValueError("Archive grid mismatch")
                np.testing.assert_allclose(old.actual, y.ravel(), atol=1e-6, rtol=0)
                np.testing.assert_allclose(old[intervals.COLUMNS], values, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(values[:, 3], q[:, :, 3].ravel())
            pred = pd.DataFrame(values, columns=intervals.COLUMNS).assign(
                timestamp_utc=test,
                origin=test.normalize(),
                lead_hour=test.hour + 1,
                day=np.arange(len(test)) // 24 + 1,
                target=target,
                method=method,
                calibrator=name,
            )
            rows.append(intervals.score(pred, truth))
    return (
        pd.concat(rows),
        pd.concat(history),
        {
            "archive": str(archive),
            "sha256": digest(archive),
            "fit_before": str(cal[0]),
            "scenario_days": list(map(str, cal[::24])),
            "seed_days": list(map(str, seed[::24])),
        },
    )


def main():
    load, cfg, audit = rl.source()
    rows, history, meta = [], [], {}
    for module, generation in [(aci, False), (jc, True), (pw, False), (jw, True)]:
        print(module.OUTPUT, flush=True)
        winter = module in (pw, jw)
        if winter:
            path = module.OUTPUT / "energy.json"
            sha = digest(path)
            if sha != json.loads((module.OUTPUT / "manifest.json").read_text())["energy_sha256"]:
                raise ValueError("Winter source changed")
            hourly = jw.hourly if generation else pw.history.hourly
            frame = hourly(json.loads(path.read_text()), module.GRID, False)
            test = module.TEST
        else:
            sha = audit["source_sha256"]
            frame = load_frame(Path(cfg["source"])) if generation else load
            test = rl.TEST
        archive = module.OUTPUT / ("signed_predictions.csv" if winter else "predictions.csv")
        scored, hist, info = evaluate(frame, cfg, test, archive, generation)
        case = str(test[0].date())
        rows.append(scored.assign(start=case))
        history.append(hist.assign(start=case))
        meta[module.OUTPUT.name] = dict(**info, source_sha256=sha)
    data = pd.concat(rows, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT / "predictions.csv", index=False)
    pd.concat(history).to_csv(OUTPUT / "history.csv", index=False)
    groups = ["start", "target", "method", "calibrator"]
    summary = []
    for period, part in [
        ("first29", data[data.day <= aci.FIRST]),
        ("remaining61", data[data.day > aci.FIRST]),
        ("full90", data),
    ]:
        summary.append(part.groupby(groups)[jc.METRICS].mean().reset_index().assign(period=period))
    pd.concat(summary).to_csv(OUTPUT / "summary.csv", index=False)
    write_json(OUTPUT / "manifest.json", meta)


if __name__ == "__main__":
    main()
