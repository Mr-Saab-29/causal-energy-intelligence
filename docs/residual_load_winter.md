# Winter validation of direct residual load forecasts

**Use fixed pooling as the next experimental reference.** In the held-out winter it brought overall coverage close to 80% with essentially unchanged median forecast accuracy. Rolling pooling tracked the coverage target more closely across individual leads but produced wider intervals and higher median errors. Neither method has established a reliable improvement in weighted interval score (WIS).

## Design

The experiment reads the corrected v3 history through the original source and hash checks. It trains a fresh direct LightGBM model for each winter using the original 29 features and hyperparameters. Using the saved summer fit would expose earlier winters to their own labels. Each forecast starts at midnight UTC and covers 24 hourly intervals. Historical features assume recent readings were available by issuance. Actual publication times could not be verified.

| Winter | Use | Last fitting day UTC | Fitting hours | Test hours |
| --- | --- | --- | ---: | ---: |
| 2023–24 | Development | 2023-11-01 | 6,792 | 2,184 |
| 2024–25 | Development | 2024-11-01 | 15,528 | 2,160 |
| 2025–26 | Holdout | 2025-11-01 | 24,240 | 2,160 |

Each winter includes every hour from December 1 through the last day of February. The leap day is included. Each fit ends before the last 28 complete calibration days in November. The historical clock-change gaps made November 5, 2023 and November 3, 2024 ineligible because their seven-day histories began with missing values. Both development folds start calibration a day earlier. No winter labels were filled or dropped.

The original method adds each lead's empirical 10th, 50th and 90th percentiles of actual minus center errors from November. The new methods pool errors from up to two neighboring leads on either side, with no wrap between leads 1 and 24. They use empirical residual percentiles 7, 50 and 93 to estimate the nominal Q10, Q50 and Q90. This widening corrects for observed undercoverage and offers no distribution-free coverage guarantee.

The rolling search used only the two development winters. It compared 14, 21 and 27 days of residuals, radii of 0, 1, 2 and 4 leads, and tail adjustments of 0, 1.5 and 3 percentage points. Among the 36 candidates it minimized mean absolute lead coverage error within 5% of the lowest development WIS, weighting winters equally. The selected rolling method uses 14 eligible days and excludes the immediately preceding UTC day to allow for reporting. It updates offsets from earlier settled winter outcomes, never the current day or future. The fixed pooling comparison applies the same radius and tail adjustment to the original 28 days without using winter labels for calibration. All methods use identical fitted centers within a winter.

## Results

The lead gap is the average across 24 leads of the absolute difference between observed and nominal 80% coverage, in percentage points. MAE measures the median forecast. WIS rewards narrow intervals and penalizes misses. Lower scores are better. Width, WIS and MAE are in MWh.

| Winter | Calibration | Coverage | Lead gap | Mean width | WIS | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2023–24 | Original | 63.0% | 17.0 | 9,912 | 2,859 | 4,452 |
| | Fixed pooling | 72.9% | 7.5 | 11,775 | 2,741 | 4,462 |
| | Rolling pooling | 80.2% | 1.8 | 13,180 | 2,527 | 3,958 |
| 2024–25 | Original | 78.3% | 9.0 | 10,765 | 2,209 | 3,497 |
| | Fixed pooling | 86.9% | 7.2 | 13,426 | 2,231 | 3,472 |
| | Rolling pooling | 80.7% | 2.8 | 11,921 | 2,223 | 3,448 |
| 2025–26 | Original | 69.3% | 11.3 | 9,441 | 2,306 | 3,582 |
| | Fixed pooling | 80.7% | 4.5 | 11,724 | 2,272 | 3,581 |
| | Rolling pooling | 82.3% | 2.7 | 12,607 | 2,349 | 3,703 |

In the holdout, lead 1 improved from 46.7% to 74.4% with fixed pooling and 84.4% with rolling pooling. Fixed pooling still ranged from 72.2% at lead 24 to 90.0% at lead 6. With only 90 outcomes per lead, single-lead differences are noisy. On the 216 highest observed residual-load hours, fixed pooling covered 83.3% versus 73.6% originally, though it still underpredicted by 2,151 MWh on average. This peak subset is a retrospective diagnostic.

The 95% paired circular bootstrap intervals for holdout WIS changes versus original were −74.6 to +4.3 MWh for fixed pooling and −42.6 to +138.6 for rolling pooling. Both include zero. The bootstrap uses 5,000 resamples of matched seven-day blocks, conditional on the fitted models. The fixed pooling recommendation follows inspection of this one holdout. Confirm on a new winter before operational use.

## Reproduction and isolation

Run `python -m src.benchmarks.residual_winter` from the repository root with the cached corrected v3 inputs present. Run `python -m pytest -q tests/test_residual_winter.py` for the targeted checks.

The runner writes only to `reports/residual_load_winter/`. It generates scores, by-lead diagnostics, peak-decile scores, the development search, hourly forecasts and a manifest. No fitted models are saved. The original residual-load experiment, v3 benchmark and energy rebuild retained identical file hashes before and after the run. Production recommendations, workflows and the database were untouched.
