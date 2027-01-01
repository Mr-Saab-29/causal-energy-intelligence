# Section 2.2. Adaptive conformal prediction

Adaptive conformal inference (ACI) moved all three reconciled ramp bands closer to their target coverage. Empirical intervals retained a better multi-interval weighted interval score (WIS) for residual load. Every method preserved the original median and therefore the same point errors.

## Matched evaluation

The original 28 days of empirical residuals already informed the input quantiles. This experiment takes separate conformal scores from May 26 through June 22, 2026. June 23 allows time for observations to arrive. All methods are compared from June 24 through August 23 on 1,464 hourly observations per target. The following results use reconciled forecasts. Lower WIS is better.

| Target | Interval method | 50% coverage | 80% coverage | 90% coverage | WIS |
|---|---|---:|---:|---:|---:|
| Load | Empirical | 51.57% | 83.61% | 91.26% | 1,106.15 |
| Load | Split | 55.05% | 86.20% | 96.65% | 1,148.33 |
| Load | Fixed CQR | 55.40% | 87.36% | 96.58% | 1,150.12 |
| Load | Rolling CQR | 53.42% | 83.95% | 93.58% | 1,121.90 |
| Load | ACI | 52.12% | 81.76% | 90.92% | 1,123.63 |
| Ramp | Empirical | 45.01% | 74.59% | 84.29% | 448.99 |
| Ramp | Split | 51.64% | 84.22% | 94.47% | 442.67 |
| Ramp | Fixed CQR | 51.50% | 83.33% | 94.33% | 451.23 |
| Ramp | Rolling CQR | 51.84% | 82.99% | 93.92% | 444.58 |
| Ramp | ACI | 51.57% | 81.69% | 91.67% | 443.80 |

Load MAE stayed at 1,923.33 MWh and ramp MAE at 728.74 MWh per hour. ACI narrowed the 80% load band from 6,767 to 6,439 MWh and widened the ramp band from 2,403 to 2,658 MWh per hour. ACI lowered ramp WIS and increased load WIS for all four base methods. For reconciled forecasts, 5,000 paired circular seven-day bootstrap samples gave 95% intervals of −10.78 to +0.40 for the ramp WIS change and +1.07 to +34.00 for load. The ramp WIS improvement remains uncertain.

Including 29 days of unchanged empirical forecasts, full 90-day ACI coverage was 50.56%, 80.56%, 89.58% for load and 49.77%, 79.58%, 89.40% for ramps. The input ramp baseline is the raw scenario distribution. The earlier single-interval adaptive candidate stays separate.

## Protocol

Each method and target has independent state for each of 24 leads and three bands. Split conformal uses absolute median errors. Conformalized quantile intervals (CQR) use the larger of lower bound minus observation and observation minus upper bound. Negative scores allow contraction. The correction uses the ceiling of (n + 1) times target coverage as a one-based rank. Fixed methods retain the first 28 days. Rolling methods use the latest 28 days through day d−2.

ACI starts at each nominal miscoverage rate. It adds 0.02 times nominal miscoverage minus 0.02 times the delayed miss indicator from the actual issued band. Rates stay between 1/29 and 28/29 to keep empirical ranks finite. Intervals expand outward as needed to contain the median and all inner bands. These adjustments apply to marginal intervals only. Serial dependence, bounded feedback and the previously inspected benchmark limit generalization. There is no guaranteed per-lead coverage under distribution shifts.

Run `python -m src.benchmarks.probabilistic_conformal` after the Section 2.1 baseline. Run `python -m pytest -q tests/test_probabilistic_conformal.py` for focused checks. Only `reports/probabilistic_conformal/` receives outputs. The predictions file includes the evaluation flag and ACI rates. Separate files contain matched scores, full replay scores, lead and daily metrics, paired comparisons and the manifest.
