# Unseen winter replay, December 2021 through February 2022

The adjusted model reduced overall MAE by 7.2%. Its 80% interval covered 1,667 of 2,160 hours, 61 short of target. Evening peak underprediction grew. Keep this specification experimental.

| Metric | Six-hour LightGBM | Adjusted |
|---|---:|---:|
| Overall MAE (MWh) | 3,300 | 3,063 |
| Weighted interval score | 2,138 | 1,970 |
| Q10–Q90 coverage | 71.16% | 77.18% |
| Mean interval width (MWh) | 8,600 | 9,453 |
| Highest 216 hours MAE (MWh) | 2,252 | 2,481 |
| Evening peak MAE (MWh) | 2,594 | 2,795 |
| Evening peak bias (MWh) | −1,276 | −1,931 |

The 56 evening peaks fell on 27 days at 18–23 UTC among the highest 216 observed hours. The Ridge blend alone pushed bias to −3,097 MWh. The temperature adjustment recovered part of that loss. Adaptive widths raised overall coverage from 73.61% to 77.18% without changing medians. Coverage reached 80.36% on evening peaks but just 67.56% on the other 484 evening hours.

Across 5,000 paired circular seven-day bootstrap samples, the 95% interval for overall MAE change was −310 to −164 MWh. For evening peaks, bias change was −868 to −134 MWh and MAE change was −228 to +540 MWh. Peak membership stayed fixed. The coverage interval of 71.76% to 83.10% includes 80%, so one winter cannot establish persistent undercoverage.

## Protocol

This is a historical backtest of a frozen procedure. The winter predates all v3 data. Both models were refit using earlier observations only. The saved evening manifest and code hash lock the blend, cold adjustment and feedback rule. No candidate selection ran. Width updates use outcomes through two days before issuance.

The archive starts in January 2019. Conflicting clock-change records and negative solar readings in 2019–20 led us to start on January 15, 2021 before scoring, matching the first development winter's training length. The existing v3 aggregator integrates national [ODRE readings](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) into hourly MWh. Weather averages cover the 12 regional locations from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api). Historical inputs assume prior-hour observations were available at midnight. This replay cannot verify publication delays.

LightGBM used 6,792 training rows through November 1. One missing pre-winter hour affected eligibility. Calibration used 28 complete days from November 2 through 30, skipping November 7. All 90 winter days had complete labels.

Run `python -m src.benchmarks.residual_unseen` with the existing v3 and evening artifacts. Public inputs, hashes, forecasts, group scores and uncertainty estimates stay in `reports/residual_load_unseen/`. This winter is now evaluated and cannot independently validate subsequent tuning.
