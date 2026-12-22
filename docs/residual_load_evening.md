# Winter evening residual load

Run `python -m src.benchmarks.residual_evening` with the corrected v3 data and saved peak experiment. The script reads the six-hour LightGBM forecasts and writes only to `reports/residual_load_evening/`. The manifest records input hashes and settings. The CSVs include the selection grid, hourly predictions, group scores and lead scores.

## Winter replay

Each pair compares the saved six-hour model with the adjusted model. Bias is Q50 minus actual. Evening peaks are the hours from 18 through 23 UTC among each winter’s highest 216 observed loads. This classification is used only for scoring and development selection.

| Winter | Evening peaks | Evening peak bias (MWh) | Evening peak MAE (MWh) | Overall MAE (MWh) | Q10–Q90 coverage |
|---|---:|---:|---:|---:|---:|
| 2023–24 | 72 | −1,976 → −1,636 | 4,132 → 3,920 | 3,275 → 3,248 | 83.2% → 82.1% |
| 2024–25 | 79 | −980 → −735 | 2,239 → 2,143 | 3,100 → 3,007 | 84.8% → 83.1% |
| 2025–26 | 77 | −2,925 → −1,913 | 4,107 → 3,887 | 3,394 → 3,311 | 77.8% → 80.3% |

In 2025–26 the weighted interval score improved from 2,182 to 2,130 while mean width grew from 10,173 to 10,476 MWh. On the other 463 evening hours, mean overprediction rose from 1,787 to 1,853 MWh even as MAE fell from 4,593 to 4,554 MWh. Across all 216 peak hours MAE improved slightly in the two latest winters but rose from 3,006 to 3,198 MWh in 2023–24.

## Method and limitations

A standardized Ridge model predicts 24 hours together using calendar terms, prior daily profiles and trailing load, generation and weather observations available through 23 UTC. This assumes prompt observation availability. Training ends before the original calibration window. Ridge contributes 25% of Q50 during the first 18 leads and 40% thereafter. Evening forecasts also add 300 MWh per degree the previous day's mean temperature falls below 8 °C, capped at 3,500 MWh, then subtract 300 MWh.

The first two winters determined the evening weight and subtraction. Candidates had to improve signed evening peak bias without raising overall or ordinary evening MAE in either winter. Among those, the lowest mean evening peak MAE won. The latest winter informed exploratory design, including temperature adjustments, so these results need confirmation on an unseen winter.

The original fixed pooling supplies the asymmetric interval widths. Each winter starts with two unscaled days. Each subsequent day adds 0.1 times the difference between 80% and observed coverage two days earlier to the previous scale, bounded to 0.7–1.4. This leaves Q50 unchanged and targets average coverage without guaranteeing it for every lead or winter.
