# Section 2.4. Regime-dependent uncertainty

Regime pooling lowered multi-interval weighted interval score (WIS) for residual load across all four models in both periods. Ramp WIS fell in winter and rose in summer across all four models. Keep adaptive conformal inference (ACI) as the ramp reference. The winter load result warrants independent validation.

## Matched comparison

Each pair shows ACI followed by regime pooling for reconciled forecasts. Lower WIS is better. Each period has 1,464 evaluation hours following 29 warm-up days. The methods have identical medians and MAE.

| Period and target | 50% coverage | 80% coverage | 90% coverage | WIS | MAE |
|---|---:|---:|---:|---:|---:|
| Summer load | 52.12 → 52.60% | 81.76 → 81.63% | 90.92 → 90.92% | 1,124 → 1,116 | 1,923 |
| Winter load | 53.07 → 53.14% | 80.60 → 79.30% | 89.82 → 87.84% | 2,343 → 2,278 | 4,019 |
| Summer ramp | 51.57 → 51.37% | 81.69 → 80.87% | 91.67 → 91.39% | 444 → 447 | 729 |
| Winter ramp | 49.52 → 47.75% | 79.64 → 78.21% | 90.16 → 88.80% | 526 → 522 | 902 |

Load uses MWh and ramps use MWh per hour. Both periods were already examined in Section 2.2. The comparison is retrospective. The dates are June 24 through August 23, 2026 and December 30, 2017 through February 28, 2018. Among the four reconciled comparisons, only winter load had a paired 95% bootstrap interval for WIS change excluding zero (−129.4 to −4.4, 5,000 circular seven-day block samples). These intervals are exploratory and unadjusted for multiple comparisons.

### Winter reconciled 80% coverage

| Forecast regime | Hours | Load ACI → regime | Ramp ACI → regime |
|---|---:|---:|---:|
| Large ramp | 180 | 76.7 → 77.2% | 76.1 → 73.9% |
| High residual load | 83 | 78.3 → 78.3% | 65.1 → 65.1% |
| High wind and solar share | 329 | 66.3 → 73.6% | 79.9 → 78.7% |
| Unusual demand | 163 | 93.3 → 90.2% | 88.3 → 84.7% |
| Normal | 709 | 85.6 → 80.1% | 80.1 → 79.1% |

## Method

The first 28 days of forecasts set fixed thresholds separately for each season. The first matching row in the regime table wins. The first three rules use the 90th percentile of absolute reconciled median ramp, reconciled median load and forecast wind plus solar divided by forecast consumption, respectively. Unusual demand covers the top and bottom deciles of forecast consumption. Winter component centers come from replaying the pre-winter fit. All four models share these forecast-only labels.

The candidate retains the original lead-specific ACI feedback state. It pools empirical quantile conformity scores across matching hours from the latest 28 eligible days through day d−2. Scores are divided by the empirical 80% width and rescaled at issuance. Each band uses its lead's ACI rank and expands as needed to maintain nesting. The pooled interval receives weight n/(n+56), where n counts matching hours. Fewer than 28 hours or seven distinct days triggers an exact ACI fallback. The rule and weights are experimental. Correlated observations and pooling preclude claiming conditional coverage guarantees.

Run `python -m src.benchmarks.probabilistic_regimes` with the previous archives available. The runner verifies the frozen implementations and reproduces saved ACI quantiles before comparison. Only `reports/probabilistic_regimes/` receives outputs. The predictions file includes regime labels, weights and evaluation flags. Other files provide overall, regime, lead and daily scores, paired WIS comparisons, thresholds and hashes. Run `python -m pytest -q tests/test_probabilistic_regimes.py` for focused checks.
