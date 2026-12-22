# Frozen Ridge blend validation, winter 2019–20

The revised blend covered 1,755 of 2,184 hours (80.36%). Evening peak MAE fell 18% against the previous blend. Overall MAE rose 1% but stayed 4.5% below the six-hour LightGBM baseline.

| Metric | Six-hour LightGBM | Previous blend | Revised blend |
|---|---:|---:|---:|
| Evening peak bias (MWh) | −1,065 | −1,774 | −972 |
| Evening peak MAE (MWh) | 1,942 | 2,254 | 1,849 |
| Other evening MAE (MWh) | 4,111 | 3,824 | 3,974 |
| Overall MAE (MWh) | 2,939 | 2,779 | 2,807 |
| Weighted interval score | 1,844 | 1,731 | 1,762 |
| Overall Q10–Q90 coverage | 77.29% | 79.76% | 80.36% |
| Mean interval width (MWh) | 8,803 | 8,723 | 8,853 |

The 58 evening peaks occurred on 21 days. They were the hours from 18 through 23 UTC among the 216 highest observed loads. All three methods covered 57 of these 58 hours. Revised coverage for the other 488 evening hours was 76.02%.

Across 5,000 paired circular seven-day bootstrap samples with peak membership fixed, the 95% interval for the evening peak MAE change versus the previous blend was −640 to +190 MWh. The signed bias change was +566 to +911 MWh. The evidence is stronger for reduced underprediction than for a repeatable MAE gain. Overall coverage ranged from 76.28% to 84.16% in the bootstrap interval.

## Protocol

This winter predates all model development windows. The replay verifies the archived input hashes and the frozen blend and evening code. Training history begins January 15, 2019 and ends November 1. LightGBM uses 6,768 training hours. Calibration uses 28 eligible November days, excluding November 3. No tuning used the December 1 through February 29 test period. As in development, midnight forecasts assume prior observations are available and width updates use outcomes through two days earlier.

The cached national ODRE data contain negative solar readings that the production validator rejects. This isolated replay averages the two half-hour MW readings for each component to obtain hourly MWh. It retains signed solar readings and discards conflicting instants. Two historical labels were missing before evaluation. No test labels were filled or omitted. Weather uses the same 12 regional Open-Meteo locations. Repeating training and scoring with solar floored at zero gave 80.36% coverage and evening peak MAE of 1,786 versus 2,168 MWh for the previous blend.

Run `python -m src.benchmarks.residual_blend_validation` with the cached historical archive, existing evening manifest and v3 configuration. Predictions, metrics and input hashes for both runs stay in `reports/residual_load_blend_validation/`. This winter has now been evaluated and should not serve as an independent test for further tuning.
