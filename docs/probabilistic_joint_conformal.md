# Adaptive conformal intervals for generation and the supply-demand gap

The largest benefit was for the joint supply-demand gap. Its 80% interval widened from 6,838 to 8,250 MWh and coverage improved by 14.35 percentage points. For joint generation, the 80% interval narrowed from 7,745 to 6,995 MWh and coverage moved closer to target. Its 90% coverage moved slightly further from target.

## Matched evaluation

Each pair shows the archived empirical baseline followed by adaptive conformal inference (ACI). The evaluation covers June 24 through August 23, 2026, or 1,464 hourly observations per method. Lower multi-interval weighted interval score (WIS) is better. MAE in MWh is identical before and after calibration.

| Forecast | 50% coverage | 80% coverage | 90% coverage | WIS | MAE |
|---|---:|---:|---:|---:|---:|
| Joint generation | 58.40% → 51.37% | 84.08% → 81.01% | 90.10% → 91.19% | 1,311.0 → 1,313.1 | 2,200 |
| Independent generation | 63.18% → 51.64% | 88.46% → 81.22% | 93.24% → 91.33% | 1,311.6 → 1,305.5 | 2,102 |
| Direct generation | 51.84% → 50.68% | 75.89% → 80.67% | 85.11% → 89.82% | 1,232.8 → 1,250.6 | 1,977 |
| Joint gap | 43.17% → 52.39% | 67.21% → 81.56% | 75.00% → 91.73% | 1,545.1 → 1,477.4 | 2,581 |
| Independent gap | 59.36% → 52.19% | 86.82% → 81.97% | 93.44% → 91.94% | 1,496.0 → 1,466.3 | 2,436 |

For the joint gap, the WIS change was −67.7 with a 95% paired bootstrap interval of −135.5 to −6.5. For joint generation it was +2.0 with an interval of −23.6 to +24.3. These exploratory intervals use 5,000 circular seven-day block samples on the previously inspected benchmark. They compare each method against its own empirical baseline.

## Scope and reproduction

The gap equals total generation minus consumption. Calibrate each aggregate separately using the frozen Section 2.2 rule. These are marginal intervals. The joint scenario paths and their physical identities remain untouched. Each lead and band uses 28 days of scores through two days before issuance, with gain 0.02. The first 29 days use empirical bounds. Across all 90 days, joint 80% coverage moved from 83.38% to 81.30% for generation and from 69.26% to 78.98% for the gap.

Run `python -m src.benchmarks.probabilistic_joint_conformal` with the archived Section 2.5 forecasts, Section 2 manifests and v3 data. Run `python -m pytest -q tests/test_probabilistic_joint_conformal.py` for focused checks. Only `reports/probabilistic_joint_conformal/` receives outputs. The runner verifies archived scores before writing predictions, matched and full-period summaries, daily and by-lead metrics, paired comparisons and a manifest.
