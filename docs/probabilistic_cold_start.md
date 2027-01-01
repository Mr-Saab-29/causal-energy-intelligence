# Cold-start adaptive conformal calibration

Run `.venv/bin/python -m src.benchmarks.probabilistic_cold_start` from the repository root with the archived forecasts and local [ODRE data](historical_validation_sources.md) available. All inputs are local, including corrected v3 and the signed winter observations. No Supabase access or production jobs are involved. These are retrospective comparisons on previously examined windows.

## How day one works

The original adaptive conformal method (ACI) returns the empirical intervals for 29 days. This experiment fits earlier copies of the LightGBM load models and Ridge generation models before two separate blocks of eligible UTC days. The first 28 days supply scenario errors. The next 29 days supply out-of-sample forecasts for each method. These dates can overlap the archived model's calibration period. The earlier models never train on the outcomes they score.

On day one, only the first 28 historical scores are available. Yesterday's scores enter on day two. The existing per-lead replay retains its two-day delay, 28-day window, 0.02 update rate and nested 50%, 80% and 90% intervals. Historical scores roll out by day 30, but adaptive feedback persists. This requires adequate pre-period data. The experiment stops if it cannot build that history.

## Results

Each row covers 696 startup hours and 2,160 full-period hours. Load and ramp use reconciled scenarios. Generation and the generation-minus-demand gap use joint scenarios. Arrows compare original ACI with seeded ACI. Empirical forecasts match original ACI during startup. Lower weighted interval score (WIS) rewards narrower intervals while penalizing misses. Median forecasts and MAE were identical within every comparison.

| UTC start | Target | Startup 80% coverage | Startup WIS | Full 80% coverage | Full WIS |
|---|---|---:|---:|---:|---:|
| 2014-12-01 | Gap | 61.8 → 83.2% | 1131.6 → 1090.8 | 75.1 → 81.4% | 1092.1 → 1078.9 |
| 2014-12-01 | Generation | 74.7 → 80.5% | 1158.7 → 1189.3 | 80.1 → 81.6% | 1080.5 → 1092.7 |
| 2017-12-01 | Load | 67.0 → 82.6% | 2168.4 → 2128.0 | 76.2 → 80.5% | 2287.0 → 2280.5 |
| 2017-12-01 | Ramp | 64.4 → 82.3% | 554.5 → 531.9 | 74.7 → 79.9% | 535.0 → 529.0 |
| 2026-05-26 | Gap | 73.6 → 79.5% | 1370.6 → 1361.4 | 79.0 → 81.2% | 1443.0 → 1443.0 |
| 2026-05-26 | Generation | 81.9 → 82.8% | 1270.4 → 1298.1 | 81.3 → 81.0% | 1299.3 → 1306.7 |
| 2026-05-26 | Load | 78.0 → 84.1% | 1271.4 → 1301.1 | 80.6 → 81.4% | 1171.2 → 1182.6 |
| 2026-05-26 | Ramp | 75.1 → 81.9% | 488.4 → 496.2 | 79.6 → 81.2% | 458.2 → 461.0 |

Winter load, ramp and gap improved on both startup coverage error and WIS. Winter gap interval width increased by 64%, from 4,264 to 6,983 MWh. Generation WIS worsened in both windows. Across all 26 method and window combinations, seeded ACI beat original ACI on WIS in 13 during startup, 5 during days 30–90 and 13 over the full period. Test a day-30 return to original ACI on fresh data before adopting this method broadly.

Under `reports/probabilistic_cold_start/`, `summary.csv` compares all three calibrators by period, including coverage and width at each level. `predictions.csv` contains hourly results, `history.csv` holds earlier forecasts and observations, and `manifest.json` records input hashes and dates.
