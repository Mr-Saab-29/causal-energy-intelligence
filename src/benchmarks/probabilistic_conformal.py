"""Section 2.2: delayed conformal replay on archived load and ramp intervals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import probabilistic_intervals as baseline
from src.benchmarks import residual_load as rl
from src.benchmarks.t0 import digest, write_json

OUTPUT = Path("reports/probabilistic_conformal")
WINDOW = 28
DELAY = 2
FIRST = WINDOW + DELAY - 1
GAMMA = 0.02
ALPHA = np.array([0.5, 0.2, 0.1])
METHODS = ("empirical", "split", "cqr", "rolling_cqr", "aci")


def cutoff(scores, alpha):
    """Finite-sample upper order statistic per lead and central interval."""
    n = len(scores)
    rank = np.ceil((n + 1) * (1 - alpha) - 1e-12).astype(int)
    if (rank < 1).any() or (rank > n).any():
        raise ValueError("Insufficient calibration scores for a finite interval")
    return np.take_along_axis(
        np.sort(scores, axis=0), np.broadcast_to(rank, scores.shape[1:])[None] - 1, axis=0
    )[0]


def bands(lo, mid, hi, correction):
    # Work outwards from P50 so nesting can only enlarge a corrected interval.
    lower = np.minimum.accumulate(np.minimum(mid, lo - correction), axis=-1)
    upper = np.maximum.accumulate(np.maximum(mid, hi + correction), axis=-1)
    return np.concatenate([lower[..., ::-1], mid, upper], axis=-1)


def replay(q, actual):
    if (
        q.ndim != 3
        or q.shape[1:] != (24, 7)
        or len(q) <= FIRST
        or actual.shape != q.shape[:2]
        or not np.isfinite(q).all()
        or not np.isfinite(actual).all()
        or (np.diff(q, axis=-1) < 0).any()
    ):
        raise ValueError("Expected complete days of nested empirical forecasts")
    lo, mid, hi = q[:, :, 2::-1], q[:, :, 3:4], q[:, :, 4:]
    y = actual[:, :, None]
    scores = np.maximum(lo - y, y - hi)
    output = {name: q.astype(float, copy=True) for name in METHODS}
    radius = cutoff(np.broadcast_to(abs(y[:WINDOW] - mid[:WINDOW]), scores[:WINDOW].shape), ALPHA)
    output["split"][FIRST:] = bands(mid[FIRST:], mid[FIRST:], mid[FIRST:], radius)
    output["cqr"][FIRST:] = bands(
        lo[FIRST:], mid[FIRST:], hi[FIRST:], cutoff(scores[:WINDOW], ALPHA)
    )
    alpha = np.broadcast_to(ALPHA, (24, 3)).copy()
    levels = []
    for day in range(FIRST, len(q)):
        past = day - DELAY
        if past >= FIRST:
            issued = output["aci"][past]
            miss = (y[past] < issued[:, 2::-1]) | (y[past] > issued[:, 4:])
            alpha = np.clip(alpha + GAMMA * (ALPHA - miss), 1 / (WINDOW + 1), 1 - 1 / (WINDOW + 1))
        levels.append(alpha.copy())
        history = scores[past + 1 - WINDOW : past + 1]
        for name, level in (("rolling_cqr", ALPHA), ("aci", alpha)):
            output[name][day] = bands(lo[day], mid[day], hi[day], cutoff(history, level))
    return output, np.stack(levels)


def compare(scored):
    daily = scored.groupby(["target", "method", "origin", "calibrator"]).wis_multi.mean().unstack()
    rows = []
    for (target, method), part in daily.groupby(level=[0, 1]):
        n = len(part)
        starts = np.random.default_rng(42).integers(n, size=(5000, (n + 6) // 7, 1))
        idx = ((starts + np.arange(7)) % n).reshape(5000, -1)[:, :n]
        delta = (part.aci - part.empirical).to_numpy()
        low, high = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
        rows.append([target, method, delta.mean(), low, high, int((delta < 0).sum())])
    return pd.DataFrame(
        rows, columns=["target", "method", "wis_change", "lower95", "upper95", "days_won"]
    )


def main():
    source = baseline.OUTPUT / "predictions.csv"
    manifest = json.loads((baseline.OUTPUT / "manifest.json").read_text())
    frame, _, audit = rl.source()
    if manifest["source_sha256"] != audit["source_sha256"] or manifest["code_sha256"] != digest(
        Path(baseline.__file__)
    ):
        raise ValueError("Unexpected empirical benchmark")
    for path, expected in manifest["inputs"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Empirical input changed: {path}")
    saved = pd.read_csv(source, parse_dates=["timestamp_utc", "origin"])
    results = []
    for target, truth in [("load", frame[rl.TARGET]), ("ramp", frame[rl.TARGET].diff())]:
        for method in ["reconciled", *baseline.rec.REFERENCES]:
            part = saved[(saved.target == target) & (saved.method == method)].sort_values(
                "timestamp_utc"
            )
            if not (
                pd.DatetimeIndex(part.timestamp_utc).equals(rl.TEST)
                and pd.DatetimeIndex(part.origin).equals(rl.TEST.normalize())
                and np.array_equal(part.lead_hour, rl.TEST.hour + 1)
            ):
                raise ValueError("Unexpected delivery grid")
            actual = truth.loc[rl.TEST].to_numpy()
            np.testing.assert_allclose(part.actual, actual, rtol=0, atol=1e-7)
            q = part[baseline.COLUMNS].to_numpy().reshape(-1, 24, 7)
            forecasts, levels = replay(q, actual.reshape(-1, 24))
            for name, values in forecasts.items():
                pred = part[[*baseline.KEYS, "target"]].copy()
                pred["calibrator"] = name
                pred["evaluation"] = pred.origin >= rl.TEST[FIRST * 24]
                pred[baseline.COLUMNS] = values.reshape(-1, 7)
                np.testing.assert_array_equal(pred.q50.to_numpy(), q[:, :, 3].ravel())
                if name == "aci":
                    pred.loc[pred.evaluation, ["alpha50", "alpha80", "alpha90"]] = levels.reshape(
                        -1, 3
                    )
                results.append(baseline.score(pred, truth))
    scored = pd.concat(results, ignore_index=True)
    test = scored[scored.evaluation]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    metrics = [
        c
        for c in scored
        if c in ("mae", "wis_multi")
        or c.startswith(("coverage", "width", "interval_score", "pinball_"))
    ]
    for name, data, extra in [
        ("scores", test, []),
        ("full_replay", scored, []),
        ("by_lead", test, ["lead_hour"]),
        ("daily", test, ["origin"]),
    ]:
        summary = data.groupby(["target", "method", "calibrator", *extra])[metrics].mean()
        summary.to_csv(OUTPUT / f"{name}.csv")
        if name == "scores":
            print(
                summary.xs("reconciled", level="method")[
                    ["mae", "wis_multi", "coverage50", "coverage80", "coverage90"]
                ]
                .round(4)
                .to_string()
            )
    compare(test).to_csv(OUTPUT / "aci_vs_empirical.csv", index=False)
    write_json(
        OUTPUT / "manifest.json",
        {
            "benchmark": manifest["benchmark"],
            "source_sha256": audit["source_sha256"],
            "predictions_sha256": digest(source),
            "code_sha256": digest(Path(__file__)),
            "calibration_days": WINDOW,
            "delay_days": DELAY,
            "gamma": GAMMA,
            "evaluation_start": rl.TEST[FIRST * 24].isoformat(),
            "evaluation_end": rl.TEST[-1].isoformat(),
        },
    )


if __name__ == "__main__":
    main()
