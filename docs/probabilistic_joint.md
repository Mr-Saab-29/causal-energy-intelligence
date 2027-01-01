# Section 2.5. Joint generation uncertainty

The joint model brought total-generation coverage closer to nominal levels. The archived direct forecast had the lowest total-generation MAE and multi-interval weighted interval score (WIS). For the supply-demand gap, joint intervals were too narrow. Retain the independent comparison and keep this experiment offline.

## Fixed v3 replay

Each row covers the same 2,160 delivery hours from May 26 through August 23, 2026. MAE and widths are in MWh. Lower WIS is better.

| Target | Method | MAE | WIS | 50% coverage | 80% coverage | 90% coverage | 80% width |
|---|---|---:|---:|---:|---:|---:|---:|
| Total generation | Independent | 2,100 | 1,300 | 62.59% | 87.92% | 93.19% | 8,727 |
| Total generation | Joint | 2,199 | 1,298 | 58.29% | 83.38% | 90.05% | 7,729 |
| Total generation | Direct | 1,962 | 1,216 | 52.96% | 76.99% | 86.48% | 7,014 |
| Generation minus consumption | Independent | 2,379 | 1,450 | 60.46% | 88.19% | 94.31% | 10,089 |
| Generation minus consumption | Joint | 2,530 | 1,489 | 44.17% | 69.26% | 76.76% | 6,828 |
| Wind plus solar | Independent | 1,774 | 1,068 | 53.66% | 79.63% | 88.66% | 6,661 |
| Wind plus solar | Joint | 1,803 | 1,081 | 53.61% | 79.07% | 86.90% | 6,540 |

The 95% paired circular bootstrap intervals for joint minus independent WIS were −20.9 to +15.5 for total generation, −18.3 to +105.5 for the gap and +6.2 to +20.0 for wind plus solar (5,000 samples of seven-day blocks). Only the wind and solar difference excluded zero, favoring independence. The order-0.5 variogram score averaged across the 28 generation pairs was 125.63 joint versus 124.86 independent. Lower is better.

## What was compared

The frozen calendar Ridge archive contains separate source forecasts and a direct total. It has no eight-source independent scenario ensemble. The runner reproduces all archived P10, P50 and P90 predictions using the stored medians and offsets reconstructed from the original training and calibration data. The other quantiles come from the same error samples. Fits end before April 28. Calibration covers April 28 through May 25. Evaluation labels are used only for scoring.

Each joint scenario adds a single calibration day's aligned errors across nuclear, gas, coal, oil, wind, solar, hydro, bioenergy and consumption. A scenario retains the same day for all 24 leads. The independent comparator randomly permutes the day separately for each series, preserving each source's empirical distribution and hourly sequence. It uses 128 balanced blocks of 28 paths per origin, a seeded approximation to the full product. The variogram comparison uses exact pairwise expectations.

Both ensembles floor negative generation and demand at zero. The by-source file compares the original marginals with the floored ones. Any changes there come from clipping. Dependence affects aggregate quantiles even when the underlying marginal distributions match. The direct total remains separate. These empirical scenarios use only 28 historical days and do not enforce installed capacity limits.

## Reproduction

Run `python -m src.benchmarks.probabilistic_joint` from the repository root with the frozen v3 archive present. Run `python -m pytest -q tests/test_probabilistic_joint.py` for focused checks. Only `reports/probabilistic_joint/` receives outputs. The joint array axes are delivery hour, calibration day and series. CSVs include hourly forecasts, overall, daily and by-lead scores, marginal comparisons, error correlations and variogram scores. The manifest records hashes, sampling settings and uncertainty estimates.
