# Hybrid cold-start adaptive conformal calibration

Run `.venv/bin/python -m src.benchmarks.probabilistic_hybrid` after the [cold-start replay](probabilistic_cold_start.md). The experiment reads its archived hourly predictions and writes only to `reports/probabilistic_hybrid/`. The source windows use [local ODRE records](historical_validation_sources.md). This is a retrospective comparison on previously examined windows.

## Handoff

The hybrid combines two separately maintained ACI forecasts. It uses the seeded quantiles for days 1 and 2. Each newly available day reduces their weight by 1/28, with the remaining weight on standard ACI. Day 16 uses equal weights. From day 30 onward every quantile matches standard ACI exactly. The two-day delay applies throughout.

Standard ACI issues empirical intervals during startup. The seeded forecast already replaces historical scores with recent scores, so tapering also pulls the forecast toward uncalibrated intervals. This can reduce coverage. The combination has no separate coverage guarantee.

## Results

Among 26 combinations of model, target and evaluation window, the hybrid moved startup coverage closer to 80% in 24 cases against standard ACI and 12 against seeded ACI. It narrowed intervals in 22 cases against seeded ACI and 3 against standard ACI. It improved weighted interval score (WIS) in 20 cases against seeded ACI and 12 against standard ACI. All median forecasts and mean absolute errors stayed unchanged.

For winter load and ramp, keep seeded ACI as the candidate when coverage matters most. For the supply-demand gap, the hybrid reached 80% over both full windows to one decimal place. Validate the choice on fresh data before deployment.

The tables show **80% coverage / mean interval width / WIS** for reconciled load and ramps and joint generation and gap forecasts. Lower WIS is better. Width and WIS use each target's original units. The summary CSV also covers the 50% and 90% intervals, other methods and days 30 to 90.

### First 29 days

| Start | Target | Empirical | Standard ACI | Seeded ACI | Hybrid |
|---|---|---|---|---|---|
| 2014-12-01 | gap | 61.8% / 4264 / 1131.6 | 61.8% / 4264 / 1131.6 | 83.2% / 6983 / 1090.8 | 77.2% / 5785 / 1061.5 |
| 2014-12-01 | generation | 74.7% / 5023 / 1158.7 | 74.7% / 5023 / 1158.7 | 80.5% / 5965 / 1189.3 | 79.3% / 5695 / 1174.1 |
| 2017-12-01 | load | 67.0% / 8036 / 2168.4 | 67.0% / 8036 / 2168.4 | 82.6% / 11413 / 2128.0 | 74.4% / 10048 / 2177.1 |
| 2017-12-01 | ramp | 64.4% / 2165 / 554.5 | 64.4% / 2165 / 554.5 | 82.3% / 3139 / 531.9 | 74.9% / 2700 / 531.7 |
| 2026-05-26 | gap | 73.6% / 6808 / 1370.6 | 73.6% / 6808 / 1370.6 | 79.5% / 7666 / 1361.4 | 76.6% / 7258 / 1361.6 |
| 2026-05-26 | generation | 81.9% / 7696 / 1270.4 | 81.9% / 7696 / 1270.4 | 82.8% / 8289 / 1298.1 | 82.5% / 8000 / 1282.3 |
| 2026-05-26 | load | 78.0% / 6765 / 1271.4 | 78.0% / 6765 / 1271.4 | 84.1% / 8062 / 1301.1 | 81.8% / 7556 / 1286.0 |
| 2026-05-26 | ramp | 75.1% / 2404 / 488.4 | 75.1% / 2404 / 488.4 | 81.9% / 3099 / 496.2 | 79.2% / 2780 / 487.8 |

### Full 90 days

| Start | Target | Empirical | Standard ACI | Seeded ACI | Hybrid |
|---|---|---|---|---|---|
| 2014-12-01 | gap | 62.5% / 4250 / 1129.0 | 75.1% / 5628 / 1092.1 | 81.4% / 6374 / 1078.9 | 80.0% / 6118 / 1069.6 |
| 2014-12-01 | generation | 73.8% / 5059 / 1085.2 | 80.1% / 5958 / 1080.5 | 81.6% / 6229 / 1092.7 | 81.6% / 6174 / 1085.4 |
| 2017-12-01 | load | 63.5% / 8034 / 2367.1 | 76.2% / 11767 / 2287.0 | 80.5% / 12712 / 2280.5 | 78.6% / 12416 / 2289.8 |
| 2017-12-01 | ramp | 66.1% / 2167 / 545.8 | 74.7% / 2718 / 535.0 | 79.9% / 3004 / 529.0 | 78.1% / 2891 / 527.7 |
| 2026-05-26 | gap | 69.3% / 6828 / 1488.9 | 79.0% / 7785 / 1443.0 | 81.2% / 8035 / 1443.0 | 80.0% / 7930 / 1440.1 |
| 2026-05-26 | generation | 83.4% / 7729 / 1297.9 | 81.3% / 7221 / 1299.3 | 81.0% / 7270 / 1306.7 | 81.5% / 7319 / 1303.2 |
| 2026-05-26 | load | 81.8% / 6766 / 1159.4 | 80.6% / 6544 / 1171.2 | 81.4% / 6844 / 1182.6 | 81.8% / 6799 / 1175.9 |
| 2026-05-26 | ramp | 74.8% / 2403 / 461.7 | 79.6% / 2576 / 458.2 | 81.2% / 2780 / 461.0 | 80.9% / 2697 / 458.0 |
