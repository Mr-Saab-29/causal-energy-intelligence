# Probabilistic residual load on the corrected v3 benchmark

The direct LightGBM forecast had the lowest weighted interval score (WIS) and mean absolute error of the median forecast. Its nominal 80% interval covered 80.5% of outcomes overall, but only 57.8% at lead 4. Keep this model as the reference for further experiments. Check calibration by lead and season before considering operational use.

## Fixed comparison

The target is French hourly consumption minus wind minus solar in MWh. Missing components invalidate the label. The runner verifies the v3 hashes, source aggregation evidence, frozen values and daily origins before fitting. All dates below use UTC.

| Stage | Inclusive dates | Role |
| --- | --- | --- |
| Fit | 2023-01-22 to 2026-04-27 | 28,464 rows shared by four LightGBM regressors |
| Calibrate | 2026-04-28 to 2026-05-25 | 28 complete daily error blocks, no refit |
| Evaluate | 2026-05-26 to 2026-08-23 | 90 midnight origins, 24 leads each, 2,160 common labels |

Lead 1 is the hour starting at issuance. Each model sees the same 29 calendar and history features from the v3 baseline code. They use Paris calendar variables, previous-day and previous-week lags, and summaries from the preceding seven days for the target and its components. Forward filling is limited to 24 hours within history. Later origins can use earlier days' observations, assuming immediate publication. The runner never updates model parameters or error distributions from the evaluation period. No future weather or remote forecast API is used.

The direct model predicts residual load. Three separate models predict consumption, wind and solar. All four use the v3 LightGBM point-model settings, including 600 trees and seed 42. Each method adds empirical lead-specific quantiles of held-out errors (actual minus prediction) to its forecast center.

For the paired method, each of the 28 scenarios adds a complete 24-hour triplet of component errors to the corresponding component forecasts. Subtracting wind and solar within each scenario preserves observed dependence. The implementation applies the linear subtraction to the errors first, which gives identical results. The independent control uses the same component predictions and all 21,952 combinations of calibration days per lead. Its wider distribution illustrates the effect of removing dependence. The 24-hour and 168-hour seasonal baselines also use held-out offsets, so their medians can differ from raw lag forecasts.

## Results

All scores except coverage are in MWh. WIS combines median error with the width of the central 80% interval and penalties for misses. Lower is better. MAE, RMSE and signed bias use Q50. Positive bias means overprediction.

| Method | WIS | MAE | RMSE | Bias | Coverage | Mean width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1,269 | 1,965 | 2,630 | −270 | 80.5% | 6,810 |
| Paired bottom-up | 1,372 | 2,184 | 2,865 | −504 | 80.6% | 6,929 |
| Independent bottom-up | 1,389 | 2,133 | 2,804 | −319 | 86.3% | 8,351 |
| Previous day, calibrated | 2,022 | 3,132 | 4,121 | −953 | 83.8% | 11,299 |
| Previous week, calibrated | 2,429 | 3,758 | 4,670 | −428 | 81.7% | 13,371 |

Direct forecasting reduced WIS by 7.5% relative to paired bottom-up and won on 59 of 90 days. Pairing narrowed the independent interval by 17.0% and improved WIS by 1.2%, though it increased median MAE by 51 MWh. The paired interval covered only 63.3% at lead 17. Overall coverage hides differences between leads.

A paired circular bootstrap of daily WIS differences used 5,000 draws of seven-day blocks, truncated to 90 days per draw. Paired bottom-up minus direct averaged +103 MWh (95% bootstrap interval +26 to +182). Paired minus independent averaged −17 MWh (−34 to −0.2). The latter advantage is small and close to zero. These intervals describe variation across evaluation days conditional on the fitted models and calibration sample. They exclude refitting uncertainty.

Only 28 calibration observations inform each lead's tails. The benchmark was previously inspected and covers late spring and summer. It cannot establish winter peak performance or verify historical publication delays. Reserve fresh data for confirmation and tune any changes using earlier chronological folds.

## Reproduce

From the repository root with the cached v3 snapshot and energy rebuild in place, run these commands.

```bash
python -m src.benchmarks.residual_load
python -m pytest -q tests/test_residual_load.py
```

The runner writes only to `reports/residual_load_experiment/`. Reruns replace this experiment's outputs. The directory is ignored by Git. It contains overall, daily and by-lead scores, per-hour predictions with pinball losses, pre-calibration forecast centers, calibration errors shaped 28 × 24 × 3, and a manifest with model settings, versions, input hashes and bootstrap results. The component order is consumption, wind, solar. No production models, recommendations, database tables, schedules or frozen benchmark artifacts are updated.
