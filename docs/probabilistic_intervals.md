# Section 2. Probabilistic forecasting and uncertainty

## Multi-interval baseline

The first experiment extends the frozen May 26 through August 23, 2026 replay to seven quantiles. P25–P75, P10–P90 and P5–P95 give central 50%, 80% and 90% prediction intervals. Each row covers 2,160 delivery hours.

| Target | Method | 50% coverage | 80% coverage | 90% coverage | Multi-interval WIS |
|---|---|---:|---:|---:|---:|
| Load | Reconciled | 50.19% | 81.81% | 89.81% | 1,159.4 |
| Load | Direct | 55.79% | 80.51% | 91.62% | 1,163.5 |
| Load | Paired bottom-up | 49.86% | 80.60% | 87.41% | 1,258.0 |
| Load | Independent bottom-up | 56.48% | 86.34% | 93.15% | 1,266.8 |
| Ramp | Reconciled | 45.32% | 74.77% | 84.40% | 461.7 |
| Ramp | Direct | 47.18% | 74.86% | 85.14% | 492.2 |
| Ramp | Paired bottom-up | 45.05% | 73.66% | 82.59% | 504.5 |
| Ramp | Independent bottom-up | 49.03% | 77.31% | 86.44% | 499.7 |

Reconciliation had the lowest multi-interval weighted interval score (WIS) for both targets. All raw ramp methods fell short of nominal coverage at all three levels. The previous adaptive ramp candidate remains separate. It adjusts only P10 and P90, so inserting those bounds into the raw seven-quantile forecast could break nesting.

The experiment reuses the 28 calibration days, archived centers and reconciled scenarios. Differencing within each trajectory before computing quantiles preserves cross-hour dependence. Midnight ramps use the prior observed hour. Direct, paired and reconciled tails rely on just 28 samples per lead. The independent product combines those same days and adds no new observations. These empirical intervals have no conformal guarantee.

WIS equals twice the mean pinball loss across all seven quantiles. Lower scores are better. Compare methods within a target using the same quantile set. Earlier single-interval scores use different weights.

## Reproduction

Run `python -m src.benchmarks.probabilistic_intervals` with the v3 data and original load, reconciliation and ramp artifacts. The runner checks archived P10, P50, P90 and actual values to within 0.0000001 before writing to `reports/probabilistic_intervals/`. Outputs include predictions, daily and lead-specific scores, overall scores and input hashes. Run `python -m pytest -q tests/test_probabilistic_intervals.py` for focused checks.
