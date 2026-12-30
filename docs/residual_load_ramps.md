# One-hour residual load ramp forecasts

On the frozen v3 benchmark from May 26 through August 23, 2026, reconciled paths gave the lowest ramp errors. Relative to direct LightGBM, mean absolute error fell 8.8% and weighted interval score (WIS) fell 7.0%. The 80% interval covered 1,615 of 2,160 changes. Coverage was weakest at leads 3 and 21, at 52.2% each.

| Method | MAE | RMSE | WIS | Direction accuracy | 80% coverage | Mean width |
|---|---:|---:|---:|---:|---:|---:|
| Reconciled | 749 | 1,049 | 502 | 82.1% | 74.8% | 2,403 |
| Direct | 822 | 1,124 | 540 | 81.6% | 74.9% | 2,512 |
| Independent bottom-up | 833 | 1,139 | 546 | 81.2% | 77.3% | 2,631 |
| Paired bottom-up | 832 | 1,143 | 551 | 81.0% | 73.7% | 2,571 |

A ramp is the signed change in hourly residual energy from the preceding hour, in MWh per hour. This measures a change between hourly averages. It cannot resolve subhourly peaks. Direction accuracy compares the sign of the forecast median with the sign of the observed change. The Brier score evaluates the predicted probability of a strictly positive change.

## Comparison

The runner verifies all archived reconciled paths against the original calculation. Within each 24-hour trajectory, it subtracts adjacent values before computing Q10, Q50, Q90 and the probability of a rise. The midnight delivery uses the prior 23 UTC observation, assumed available at issuance. Later leads use only forecast values from that same origin. Excluding midnight leaves the ranking by WIS unchanged.

The reference forecasts use the saved LightGBM centers and April 28 through May 25 calibration errors. Direct and paired forecasts use 28 daily paths each. The independent alternative takes all 21,952 combinations of component days, holding each component's day fixed across leads. Differencing the centers and error paths separately gives the same ramps while using less memory.

Reconciliation beat direct on daily WIS on 82 of 90 days. The paired 95% bootstrap interval for reconciled minus direct WIS was −43.5 to −31.9. Against paired bottom-up it was −67.3 to −33.5 and against independent bottom-up it was −60.4 to −30.5. These estimates use 5,000 circular seven-day block samples on the established benchmark. No ramp calibration used test outcomes. All four methods fell short of 80% coverage.

## Reproduction

Run `python -m src.benchmarks.residual_ramps` with the frozen v3 data, original residual load experiment and reconciliation outputs available. Run `python -m pytest -q tests/test_residual_ramps.py` for focused checks.

Only `reports/residual_load_ramps/` receives outputs. The predictions CSV contains hourly probabilities, quantiles and scores. Other files provide overall, daily and by-lead metrics, input hashes and bootstrap comparisons. The array `reconciled_ramps.npy` has 90 UTC origins, 24 leads and 28 scenarios in the source archive's calibration-day order.
