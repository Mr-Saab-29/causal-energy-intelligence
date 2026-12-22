# Revising the winter Ridge blend

The revised forecast reduced mean evening peak underprediction by 38% across 284 peak hours. Overall MAE fell 0.6% across 8,664 hours. The main calibration gain was consistency between winters. Pooled coverage was already 80.67% and moved to 80.62%.

Each pair compares the previous adaptive blend with the revised forecast. Errors are in MWh. Bias is Q50 minus actual. Evening peaks are 18–23 UTC among each winter's highest 216 observed hours. The peak labels are used only for evaluation.

| Winter | Evening peak bias | Evening peak MAE | Overall MAE | Q10–Q90 coverage | Weighted interval score |
|---|---:|---:|---:|---:|---:|
| 2021–22 | −1,931 → −1,026 | 2,795 → 2,360 | 3,063 → 3,042 | 77.18% → 80.09% | 1,970 → 1,956 |
| 2023–24 | −1,636 → −1,049 | 3,920 → 3,904 | 3,248 → 3,246 | 82.10% → 80.91% | 2,086 → 2,103 |
| 2024–25 | −735 → −166 | 2,143 → 2,081 | 3,007 → 2,965 | 83.10% → 80.83% | 1,992 → 1,942 |
| 2025–26 | −1,913 → −1,559 | 3,887 → 3,796 | 3,311 → 3,300 | 80.28% → 80.65% | 2,130 → 2,144 |

## What changed

The replay recovers the Ridge contribution from the archived blend and six-hour forecasts. It retains the cold adjustment and fixed pooling. Ridge receives 35% weight through lead 18. During the evening it receives 70% when above LightGBM, 20% when below on weekdays and 40% when below on weekends.

A separate calendar correction subtracts 3,000 MWh on December 25 and January 1 UTC. Without it, the revised weights alone yielded overall MAE of 3,030, 3,281, 2,986 and 3,310 MWh respectively. The calendar correction accounts for the small improvement in 2023–24 and hurt accuracy in 2021–22.

The first two days use a common mean interval width of 11,000 MWh while retaining relative lead widths and asymmetry. Each subsequent update adds 0.4 times the coverage gap from two days earlier to the previous scale, bounded to 0.3–2.0. The gap combines 90% daily and 10% six-hour group feedback. Median forecasts are unchanged by this step.

## Limits and reproduction

Mean width rose 2.9%. Pooled weighted interval score fell from 2,045 to 2,036, but worsened in two winters. Non-peak evening MAE increased in three winters. All four winters informed parameter choices, including the previously unseen 2021–22 replay. These comparisons cannot establish performance on another winter.

Run `python -m src.benchmarks.residual_blend` with the evening and historical replay CSVs present. Only `reports/residual_load_blend/` receives outputs. The manifest records input and code hashes. The CSVs provide hourly forecasts, grouped scores and lead metrics.
