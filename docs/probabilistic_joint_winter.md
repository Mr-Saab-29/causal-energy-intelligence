# Frozen generation and supply-demand calibration in winter 2014–15

Adaptive conformal inference (ACI) moved all six joint coverage estimates closer to their nominal levels after warm-up. It preserved every median. The largest change was the 80% supply-demand gap interval, which widened from 4,244 to 6,277 MWh. Generation width rose from 5,077 to 6,402 MWh.

## Matched evaluation

Each pair shows the empirical forecast followed by ACI for December 30, 2014 through February 28, 2015. The 61 days contain 1,464 hourly observations per method. Lower weighted interval score (WIS) is better. MAE is in MWh.

| Forecast | 50% coverage | 80% coverage | 90% coverage | WIS | MAE |
|---|---:|---:|---:|---:|---:|
| Joint generation | 33.27% → 49.93% | 73.43% → 82.72% | 84.63% → 92.76% | 1,050.2 → 1,043.3 | 1,875 |
| Independent generation | 40.57% → 50.07% | 74.25% → 81.97% | 86.48% → 92.08% | 1,023.7 → 1,035.2 | 1,850 |
| Direct generation | 37.43% → 51.09% | 70.49% → 83.95% | 83.54% → 93.31% | 1,079.2 → 1,079.6 | 1,886 |
| Joint gap | 35.66% → 51.30% | 62.77% → 81.42% | 69.74% → 90.78% | 1,127.8 → 1,073.4 | 1,834 |
| Independent gap | 59.90% → 51.43% | 87.36% → 81.49% | 94.40% → 91.26% | 1,096.8 → 1,071.0 | 1,835 |

The independent forecasts had lower WIS than the joint forecasts after calibration. Across 5,000 paired circular seven-day block samples, 95% intervals for the joint ACI minus empirical WIS change were −28.1 to +13.7 for generation and −153.2 to +39.1 for the gap. This winter alone does not establish a repeatable score improvement.

## Protocol

This winter predates the earlier development windows. The replay verifies the frozen implementations and refits the same standardized Ridge models (alpha 1) on 24,168 eligible hours per series before November 3, 2014. Six incomplete historical hours preceded calibration. The following 28 November days provide empirical errors. The model uses midnight UTC forecasts and assumes prior-hour observations are available. The gap equals the sum of the eight generation sources minus consumption.

The first 28 December days supply conformal scores. December 29 allows for the two-day feedback delay. The frozen rolling rule uses gain 0.02 and separate updates by lead and band. Including the 29 empirical warm-up days, 90-day joint 80% coverage rose from 73.84% to 80.14% for generation and from 62.45% to 75.09% for the gap.

The [ODRE archive](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) supplies two half-hour MW readings per hourly MWh observation. The primary replay retains negative readings. Flooring negative generation at zero before aggregation and refitting yielded 82.72% and 81.35% joint 80% coverage after warm-up. The forecast scenarios retain the original nonnegative component constraints in both runs.

Run `python -m src.benchmarks.probabilistic_joint_winter` from the repository root with the frozen benchmark manifests and v3 inputs present. The first run downloads public records. Only `reports/probabilistic_joint_winter/` receives outputs. The manifest records hashes and dates. Signed and floored files include predictions, matched and full-period scores, lead and daily metrics, and paired comparisons. Run `python -m pytest -q tests/test_probabilistic_joint_winter.py` for focused checks.
