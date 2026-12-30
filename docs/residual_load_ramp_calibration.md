# Lead-specific calibration of one-hour residual load ramps

On the 90-day v3 replay, the revised intervals covered 1,738 of 2,160 ramps, up from 1,615. All 2,160 medians stayed identical. Weighted interval score (WIS) improved on 63 of 90 days.

| Forecast | Coverage | Mean width | WIS | MAE | Direction accuracy |
|---|---:|---:|---:|---:|---:|
| Calibrated reconciled | 80.46% | 2,341 | 484 | 749 | 82.1% |
| Original reconciled | 74.77% | 2,403 | 502 | 749 | 82.1% |
| Direct | 74.86% | 2,512 | 540 | 822 | 81.6% |
| Paired bottom-up | 73.66% | 2,571 | 551 | 832 | 81.0% |
| Independent bottom-up | 77.31% | 2,631 | 546 | 833 | 81.2% |

Ramp errors and widths are in MWh per hour. Mean absolute deviation from 80% across 24 leads fell from 11.53 to 1.67 percentage points. Coverage ranged from 76.67% to 84.44%. Lead 3 improved from 52.22% to 80%. Lead 21 improved from 52.22% to 76.67%. Eight leads remained below 80%. Each lead has only 90 observations.

## Replay protocol

The first two days use the original bounds. At each subsequent midnight UTC, each lead updates two cumulative offsets using the interval issued two days earlier. Each tail adds 0.1 times its miss indicator minus 0.01. Each bound moves outward by its offset plus half the sum of both offsets, in units of the original interval width. Negative adjustments narrow the interval. Each side retains at least 5% of the original full width. Only Q10 and Q90 change. The original joint paths and probability of a rise remain separate from this marginal interval adjustment.

This retrospective comparison uses May 26 through August 23, 2026. The online method uses delayed outcomes within the evaluation window. The original methods use frozen calibration. Several feedback rates and rules were explored on these same dates. An unseen period is needed to evaluate generalization.

Run `python -m src.benchmarks.residual_ramp_calibration` with the original ramp predictions and corrected v3 snapshot present. Only `reports/residual_load_ramp_calibration/` receives outputs. The manifest records input hashes and settings. CSVs contain forecasts and overall, daily and lead-specific scores. Run `python -m pytest -q tests/test_residual_ramp_calibration.py` for timing, lead isolation and interval checks.
