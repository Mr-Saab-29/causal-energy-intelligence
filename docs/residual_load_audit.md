# France residual load forecasting audit

**Proceed with an isolated v3 experiment. Hold production integration.** The corrected benchmark supports a direct model and a bottom-up comparison over all 2,160 delivery hours. The legacy feature file and national database contain mixed energy scales. The current price pipeline also assigns a different meaning to the forecast field.

## 1. Definition and dependencies

For an hourly UTC interval, residual load in MWh is consumption minus wind minus solar. All three observations must be present. Zero is a valid observation.

- `src/features/price_features.py` stores `residual_demand_mwh` and constructs lag 24, lag 168 and their difference from component lags. It substitutes zero for missing wind and solar. `db/modeling_features.sql` declares these fields. The connected database did not resolve the table `modeling_price_features` on its search path.
- `src/models/baseline_price.py` uses the lag columns in price features and rebuilds missing columns from components. I found no direct use of the contemporaneous residual as a model target, and no existing dedicated residual model, checkpoint or Make target.
- Both `baseline_price.add_supply_demand_forecasts` and `future_recommendations.py` set `forecast_residual_demand_mwh` to consumption minus **total production**. This duplicates the supply-demand gap with its sign reversed. Changing the field in place would change price model inputs. Use a separate `residual_load_mwh` target and retrain any consumers before migrating.

## 2. Source quality

National France data only. Times below are UTC and include both endpoints. Missing counts include absent timestamps after reindexing. All three series have the same missing counts. Each source had zero duplicate hourly timestamps and explicit UTC offsets.

| Source | First hour | Last hour | Rows | Absent hours | Present but incomplete | Strict residuals |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Corrected v3 rebuild | 2023-01-15 00 | 2026-08-23 23 | 31,608 | 0 | 3 | 31,605 |
| Local modeling features | 2023-01-15 00 | 2026-11-23 16 | 33,755 | 54 | 0 | 33,755 |
| Supabase national mix, read-only snapshot | 2023-01-01 00 | 2026-12-22 23 | 34,842 | 6 | 18 | 34,824 |

The last complete database hour was December 22 at 05 UTC. The final 18 rows were incomplete at extraction. The local residual matched the strict formula on every present row. However, **28,815 of 31,579 overlapping local values were exactly half the corrected value** within 0.001 MWh. Only 1,302 matched, and 1,462 differed in other ways. The database had 28,839 half-scale values across 31,603 comparable hours. Do not double the entire history. Rebuild from source intervals and compare revisions by date. The legacy 24h and 168h lag values agreed where strict history existed, but 78 and 198 populated values respectively lacked an observable corresponding hour in the file, including its left boundary.

I verified the rebuilt file and cached input hashes, then independently integrated the three fields against hourly provenance. Two half-hour MW readings each contribute 0.5 hours. Four quarter-hour readings each contribute 0.25 hours. The check matched 30,307 consolidated or definitive hours and 1,298 real-time hours. Solar had 10,049 reported zero hours, wind and consumption had none. Missing records remained null. This confirms reported zeros, not physical meter accuracy.

The three missing v3 labels occur at 00 UTC on October 29, 2023, October 27, 2024 and October 26, 2025, all fall-back dates. Those months each have 743/744 complete hours. All other months have full coverage within the sampled span. The frozen evaluation and preceding 90 days are complete. Monthly files use only the observed date range at partial month boundaries.

## 3. Forecast artifacts

The legacy CSVs under `reports/predictions` share `timestamp_utc, window, target, target_column, model, actual_mwh, predicted_mwh`. The timestamps have no explicit offset. The files lack origin, lead, Q10, Q50 and Q90 columns. Predictions and actuals are non-null with no duplicate window/model/target/hour keys. There are missing hours inside the windows.

| File prefix | Rows | Targets | Delivery coverage |
| --- | ---: | --- | --- |
| consumption | 23,016 | Consumption | Jan 1 to Jun 30, 2026 |
| production | 207,144 | Total and eight sources | Same as consumption |
| supply_demand | 49,776 | Consumption and total production | Feb 11 18 to Aug 10 17, 2026 |
| production_sources | 199,104 | Eight sources | Same as supply_demand |

Sources are nuclear, gas, coal, oil, wind, solar, hydro and bioenergy. Each legacy family contains 24-hour naive, Ridge, random forest, histogram gradient boosting, LightGBM and XGBoost. Consumption, wind and solar share delivery keys within each paired family. The older Q2 window has 1,676 hours, with 506 internal gaps and the final two hours missing. The newer third validation block has 550/720 and its test has 2,158/2,160. Matching delivery keys cannot prove matching issuance times.

The v3 experiment archive adds `origin`, `lead_hour`, `variant`, `prediction`, `actual` and marginal quantile columns. I checked all 43 model/variant combinations in the combined file for the three components. Each has 90 midnight UTC origins, leads 1 through 24 and 6,480 unique component rows. Lead 1 delivers at the origin. All labels match corrected data. Local probabilistic exports repeat some of these predictions and were checked separately, then excluded from scoring. Quantile LightGBM, Ridge with residual calibration, calibrated naive methods and t0-alpha supply ordered marginal triplets. Plain LightGBM, Ridge and naive forecasts supply points only. No synchronized joint trajectories were found.

## 4. Time boundaries and leakage

- `src/models/train_forecast.py` dispatches the legacy training routines. `predict.py` is a placeholder for price and carbon. Actual operational inference lives in `future_recommendations.py`.
- `baseline_price.build_walk_forward_windows` uses three consecutive 30-day validation periods before the latest 90 days. Each training period ends one hour before its evaluation period. The saved newer windows start Feb 11, Mar 13, Apr 12 and May 12 at 18 UTC, ending Aug 10 at 17 UTC. The older artifacts use monthly January to March windows and a Q2 test. Neither reconstructs the frozen split.
- The legacy pipeline computes one-hour lags and rolling statistics shifted by one row over the full hourly series. For lead 2 onward they can include actuals after the fixed information cutoff. Lag 24 and lag 168 are safe for this 24-hour horizon only if the historical readings were published by issuance. Feature preparation forward-fills lag sources up to 24 hours. Operational inference fills base gaps from the previous day and then forward-fills without a limit. Keep imputed inputs separate from labels.
- `quantile_forecast.add_expanding_quantiles` admits earlier evaluation outcomes, including earlier hours within a forecast day. Model summaries average all windows and saved offsets use the selected model's prediction history including test rows. These artifacts cannot certify a frozen test. The benchmark code contains no fitted residual-load reconciliation step.
- For v3, training labels run Jan 22, 2023 through May 25, 2026 at 23 UTC. The test spans May 26 through Aug 23, 2026. All 90 origins are eligible at 7, 30 and 90 days. Local `origin_features` uses seven days even for the calendar_30d variant. `t0.slices` forward-fills history only, up to 24 hours. Calendar values are known ahead. Observed weather is history only. No complete archived as-issued weather forecast panel was verified.
- I checked saved fit and calibration end dates against the cutoff. Local residual calibration uses Apr 28 through May 25, with fitting ending Apr 27 and no refit. Quantile LightGBM fits directly before the cutoff. The simple bottom-up identity learns no weights. Historical publication times and external t0 pretraining overlap remain unverified. Previously viewed test scores are exploratory. Use earlier rolling folds for tuning and reserve another untouched period for confirmation.

## 5. Residual load patterns

Across 31,605 complete hours the mean is 41.28 GWh and the median is 39.13 GWh. The 5th and 95th percentiles are 27.39 and 62.51 GWh. No negative values or observations beyond three interquartile ranges from the quartiles were found. The minimum was 14.77 GWh on Aug 6, 2023 at 14 UTC. The maximum was 86.70 GWh on Jan 6, 2026 at 08 UTC.

- The bottom 1% averaged 39.73 GWh consumption, 9.07 wind and 8.57 solar. The top 1% averaged 79.59, 3.09 and 1.10 GWh respectively. Consumption correlates 0.230 with wind and 0.033 with solar. Wind and solar correlate −0.225.
- In Paris time, hourly means range from 36.45 GWh at 04 to 46.87 at 20. Tuesday averages 42.98 and Sunday 37.21. January averages 58.10 and August 33.41. Summer residual load rises from 30.66 at 16 to 40.04 at 20, while winter rises from 51.10 at 14 to 60.53 at 19.
- Across 31,601 adjacent pairs the largest rise was 8.965 GWh in one hour, ending Feb 26, 2023 at 18 UTC. The largest fall was 7.332 GWh, ending Apr 1, 2025 at 09 UTC. The 1st and 99th percentiles were −4.117 and +5.954 GWh. No ramps bridge gaps.
- Autocorrelations at lags 1, 24 and 168 are 0.978, 0.871 and 0.739. On the longest uninterrupted block of 8,735 hours, ADF with 24 lags rejects a unit root (−8.45, p < 0.001). KPSS with 168 lags rejects level stationarity (2.65, p < 0.01). Model seasonal structure explicitly and reassess the residuals. The summer-only test mean of 34.19 GWh limits conclusions about winter peaks.

## 6. Fixed benchmark results

Errors are forecast minus actual, in MWh per delivery hour. The calendar reference uses the same component model for all three terms. The direct Ridge is an in-memory feasibility check with standardized features and alpha 1.

| Method | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: |
| Previous day | 2,929 | 3,919 | +52 |
| Previous week | 3,669 | 4,592 | +141 |
| Direct Ridge | 2,502 | 3,261 | +1,320 |
| Bottom-up Ridge | 2,361 | 3,113 | −876 |
| Bottom-up LightGBM | 2,112 | 2,830 | +417 |
| Bottom-up quantile LightGBM, component medians | 2,083 | 2,764 | +697 |
| Bottom-up t0-alpha | 2,013 | 2,915 | +770 |

t0-alpha had the lowest MAE. Quantile LightGBM had the lowest RMSE. The difference does not establish significance. The component median combination is a point forecast and has no guarantee of being the residual median.

For t0-alpha the consumption/wind, consumption/solar and wind/solar error correlations are −0.260, +0.203 and −0.238. For quantile LightGBM they are −0.066, +0.181 and −0.266. Avoid subtracting marginal quantiles. Preserve entire 24-by-3 out-of-sample error blocks, add them to the matching model's component predictions, subtract wind and solar within each scenario, then take empirical quantiles by lead. Never estimate the dependence structure on test errors.

I tested this approach with the 24-hour naive forecast and 28 pre-test daily blocks. The nominal 80% interval covered 83.84% of the test with mean width 11,299 MWh. This small calibration sample is specific to the naive model. Learned models need their own pre-test error blocks and coverage checks by season and lead.

## 7. Integration and reproduction

Use `src/benchmarks/baselines.py` for direct features and training examples, `t0.slices` for origin cutoffs and `src/models/quantile_forecast.py` for scoring. Keep the v3 snapshot immutable. Use a separate versioned config and output directory for subsequent experiments. The older `config/benchmark_t0.json` still names v1. Production saves selected joblib files and prunes matching suffixes. Benchmark manifests track preprocessing, target, cutoff and hashes. Avoid production save functions for experiments.

The audit made no database writes or schema changes. Dagster's `clean_hour_forecast_artifacts` runs `make train-all-gated`. The daily GitHub workflow publishes recommendations through the operational Make targets. Neither calls this script. No dashboard fields changed. A future optional dashboard series should include origin, delivery UTC, lead, units, method, point, ordered quantiles, freshness and model version. Keep it separate from price and carbon ranking inputs until approved.

Run from the repository root with the local v3 snapshot, raw cache and prediction CSVs available. The analysis additionally requires statsmodels and matplotlib. The probe uses the repository's training dependencies.

```bash
python -m scripts.audit_residual_load
python -m scripts.audit_residual_load --probe
```

Add `--cloud` to the first command for a read-only comparison using the local .env database URL. Outputs are local under `reports/residual_load_audit/`. See `strict.csv`, monthly and gap files, `profiles.png`, `legacy.csv`, `alignment.csv`, `scores.csv`, error matrices and `paired_daily_intervals.csv`. The probe prints its results without saving weights.

On the 8 GiB Apple M2, the audit including cloud reads took 8.8 seconds and peaked at 507 MiB resident memory. The separate Ridge fit and evaluation took 5.9 seconds and peaked at 231 MiB for 29,136 training examples and 11 features. Changing all labels from the first test origin onward left that origin's features unchanged. These measurements exclude raw downloads, remote inference and broad tuning. The existing benchmark, validity, ODRE aggregation, quantile and dynamic-window suites passed 37 tests.
