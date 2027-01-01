# Adaptive conformal validation on winter 2017–18

The frozen procedure brought all eight model and target combinations within 0.61 percentage points of 80% after warm-up. It widened the reconciled 80% intervals by 69% for load and 38% for ramps. All median predictions remained unchanged.

## Matched evaluation

December 30, 2017 through February 28, 2018 provided 1,464 hourly observations per target. Each pair shows empirical then adaptive conformal inference (ACI). Lower multi-interval weighted interval score (WIS) is better.

| Target | Model | 80% coverage | WIS | MAE for both |
|---|---|---:|---:|---:|
| Load | Direct | 60.11% → 80.53% | 2,633 → 2,472 | 4,297 |
| Load | Independent bottom-up | 60.04% → 80.40% | 2,369 → 2,287 | 3,919 |
| Load | Paired bottom-up | 60.38% → 80.12% | 2,387 → 2,302 | 3,948 |
| Load | Reconciled | 61.89% → 80.60% | 2,462 → 2,343 | 4,019 |
| Ramp | Direct | 69.47% → 80.12% | 603 → 588 | 1,018 |
| Ramp | Independent bottom-up | 70.77% → 79.99% | 560 → 554 | 934 |
| Ramp | Paired bottom-up | 68.85% → 79.78% | 571 → 556 | 949 |
| Ramp | Reconciled | 66.87% → 79.64% | 542 → 526 | 902 |

For reconciled load, 50% coverage rose from 31.08% to 53.07% and 90% coverage from 71.11% to 89.82%. For ramps the corresponding changes were 41.60% to 49.52% and 77.60% to 90.16%. Load is in MWh and ramps in MWh per hour.

The 95% paired bootstrap intervals for reconciled WIS changes were −398 to +136 for load and −36.4 to +5.5 for ramps. All eight intervals included zero. The lower observed scores do not establish a repeatable advantage. The comparison uses 5,000 circular seven-day block samples.

## Timing and limitations

The runner verifies the Section 2 code against saved manifests. The [ODRE archive](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) starts in January 2017 for this replay. Only records through February 2018 enter the hourly grid. Four LightGBM models were refit on 6,768 training hours before November 2. Two missing historical labels preceded winter. The last 28 eligible November days supplied empirical scenario errors. All winter labels were complete.

The 90-day replay starts December 1. December 1–28 supplied conformal scores and December 29 allowed for the feedback delay. The frozen rolling rule uses the latest 28 days through day d−2, with gain 0.02 and separate state by lead and interval. The first 29 days use empirical forecasts. Including them, reconciled 80% coverage rose from 63.52% to 76.20% for load and 66.06% to 74.72% for ramps.

The primary analysis retained signed historical solar readings. Repeating the fit with negative readings floored at zero gave 80.94% load and 79.92% ramp coverage after warm-up. This winter is now evaluated and cannot independently validate further tuning.

Run `python -m src.benchmarks.probabilistic_winter` with the previous benchmark manifests and v3 snapshot. The first run downloads public energy records. Only `reports/probabilistic_winter/` receives outputs. The signed and floored files report scores, forecasts, full replay, daily and by-lead metrics, and bootstrap comparisons. The manifest records hashes and calibration dates.
