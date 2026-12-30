# Probabilistic residual load reconciliation

On the frozen v3 benchmark from May 26 through August 23, 2026, reconciliation improved weighted interval score (WIS) over both bottom-up methods. Direct LightGBM retained the lowest median absolute forecast error averaged over 2,160 delivery hours.

| Method | WIS | MAE | RMSE | Bias | 80% coverage | Mean width |
|---|---:|---:|---:|---:|---:|---:|
| Reconciled | 1,262 | 1,980 | 2,641 | −316 | 81.81% | 6,766 |
| Direct | 1,269 | 1,965 | 2,630 | −270 | 80.51% | 6,810 |
| Paired bottom-up | 1,372 | 2,184 | 2,865 | −504 | 80.60% | 6,929 |
| Independent bottom-up | 1,389 | 2,133 | 2,804 | −319 | 86.34% | 8,351 |

Scores and energy quantities use MWh. Bias is Q50 minus actual. Reconciliation won on WIS on 45 of 90 days against direct, 71 against paired and 76 against independent. With 5,000 paired circular seven-day bootstrap draws, 95% intervals for reconciled minus reference WIS were −39 to +24, −159 to −63 and −174 to −81 respectively. The small advantage over direct remains uncertain. This benchmark has been inspected previously.

## Method

The experiment reuses the saved LightGBM centers. Each forecast day receives 28 equally weighted scenarios. Each adds one complete April 28 through May 25 calibration day's errors across all four series and all 24 leads. This keeps observed dependence in the input draws. Only calibration errors determine the weights.

For each hour and scenario, minimize the sum of squared forecast changes divided by the corresponding lead and series error variance, floored at 1 MWh². A scalar multiplier enforces residual load = consumption − wind − solar. Consumption, wind and solar must be nonnegative. Residual load can be negative. Solar is fixed at zero from 21 through 02 UTC as a conservative mainland France nighttime assumption. The experiment does not enforce plant capacities or ramp limits.

The raw draws averaged 1,407 MWh of absolute imbalance. All 60,480 projected hourly scenarios balance to floating-point precision. Each scenario is coherent, as is the mean. Marginal quantiles need not add up. Compute residual quantiles from the balanced scenarios directly.

## Reproduction

Run `python -m src.benchmarks.residual_reconciliation` from the repository root with the v3 snapshot and residual load experiment outputs available. The runner verifies the original forecasts before scoring. It writes only to `reports/residual_load_reconciliation/`. The directory contains a manifest with hashes and bootstrap results, scores overall and by lead and day, predictions and `scenarios.npz`. Its values array uses delivery hour, calibration day and series axes. Follow the same calibration day across leads to recover a daily path.

Run `python -m pytest -q tests/test_residual_reconciliation.py` for the solver comparison, calibration boundary and pairing checks.
