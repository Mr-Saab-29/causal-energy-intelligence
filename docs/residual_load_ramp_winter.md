# Frozen ramp calibration on winter 2020–21

**Leading experimental candidate: calibrated reconciled ramp forecast.** Use this model as the reference for future ramp experiments. It achieved the lowest weighted interval score on both the [90-day development replay](residual_load_ramp_calibration.md) and this winter. Keep it isolated from production while winter coverage remains below target.

The online adjustment covered 1,693 of 2,160 one-hour ramps, 35 short of the 80% target. It preserved every median forecast and reduced weighted interval score (WIS) by 4.1% against the original reconciled forecast. Mean width increased by 22.4%.

| Method | Coverage | WIS | MAE | Direction accuracy | Mean width |
|---|---:|---:|---:|---:|---:|
| Calibrated reconciled | 78.38% | 451 | 706 | 91.39% | 2,203 |
| Reconciled | 68.89% | 470 | 706 | 91.39% | 1,800 |
| Direct | 72.41% | 531 | 822 | 90.00% | 2,279 |
| Paired bottom-up | 68.56% | 495 | 752 | 90.60% | 1,918 |
| Independent bottom-up | 71.76% | 492 | 752 | 90.56% | 2,006 |

Ramp errors and widths are in MWh per hour. Eight of 24 leads reached 80% coverage. Leads 2 and 1 had the lowest coverage at 72.22% and 73.33%. December reached 76.61%, January 76.88% and February 81.99%.

Across 5,000 paired circular seven-day block samples, the 95% interval for overall coverage was 75.65% to 81.02%. The observed shortfall does not establish systematic undercoverage. The WIS change against uncalibrated reconciliation ranged from −32.1 to −8.4. Against direct, the MAE change ranged from −138.6 to −91.1.

## Protocol

This winter predates the original ramp model training and was unused for ramp calibration development. The runner checks the archived hashes of the load, reconciliation, ramp and calibration implementations. It refits the four LightGBM models on 15,480 eligible hours from history starting January 15, 2019, before November 3, 2020. The next 28 days provide paired scenario errors. All December through February hours are complete. Four missing labels were confined to training history.

At each UTC midnight the first ramp uses the prior observed hour, assuming it was available. All other changes stay within each daily path. The frozen online rule starts with zero offsets and updates only through two days before issuance. No winter tuning was performed. The comparison measures online adaptation against fixed intervals.

The primary replay preserves signed half-hourly solar readings from the cached ODRE archive. Repeating the entire fit with negative solar floored at zero yielded 78.10% coverage, MAE of 706.5 and WIS of 448.7. The conclusion was unchanged.

Run `python -m src.benchmarks.residual_ramp_winter` with the historical archive and original benchmark manifests available. Only `reports/residual_load_ramp_winter/` receives outputs. The two sets of CSVs contain forecasts, daily, lead and overall scores. The manifest includes input hashes and uncertainty intervals. This winter has now been evaluated and cannot independently validate subsequent tuning.
