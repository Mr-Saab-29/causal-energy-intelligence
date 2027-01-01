# Historical validation data sources and preprocessing

**Supabase was used only for the optional read-only data audit.** The residual load and probabilistic forecasting experiments in Sections 1 and 2 used French national electricity records downloaded from ODRE. This includes the corrected v3 benchmark. A winter result from 2014–15 does not imply that the production database has records for those years.

All dates below are inclusive and in UTC. A full date covers 00:00 through 23:00 for hourly data. The tables distinguish the dates in each download from the subset a model actually used.

## Supabase and local comparison data

The [audit script](../scripts/audit_residual_load.py) reads Supabase only with `--cloud`. It opens a read-only connection and selects `timestamp_utc`, `consumption_mwh`, `wind_mwh` and `solar_mwh` from `hourly_electricity_mix` for `region='FR'` and `scope='national'`.

| Audited input | Recorded span | Rows | Role |
|---|---|---:|---|
| Supabase snapshot | 2023-01-01 00:00 to 2026-12-22 23:00 | 34,842 | Comparison only. Six hours absent and 18 incomplete. Last complete hour was December 22 at 05:00. |
| Local modeling features | 2023-01-15 00:00 to 2026-11-23 16:00 | 33,755 | Legacy energy scale comparison. Local weather contributed to v3 through the recovery file. |
| Corrected v3 source | 2023-01-15 to 2026-08-23 | 31,608 | Local ODRE rebuild with 31,605 complete residual load labels. |

These are historical snapshot counts. They do not establish the current limits of the live database. The [audit report](residual_load_audit.md) documents mixed energy scales in legacy data. Do not double the old values or use the database to fill gaps in the frozen runs. The validation runners write local reports and do not backfill Supabase.

## External archives

The runners use the [ODRE national historical dataset](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) (`eco2mix-national-cons-def`). The earlier winters use its [JSON export endpoint](https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/json) with an inclusive start and exclusive end filter on `date_heure`. The corrected v3 rebuild also uses [ODRE national real-time data](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/) (`eco2mix-national-tr`).

Paths below are relative to `reports/`. Raw row counts include timestamps without usable readings. They are not hourly observation counts.

| Local electricity archive | Download span | Raw rows | Contents and use |
|---|---|---:|---|
| `probabilistic_joint_winter/energy.json` | 2012-01-15 to 2015-02-28 | 109,536 | Demand and eight generation sources for 2014–15. |
| `probabilistic_winter/energy.json` | 2017-01-15 to 2019-02-28 | 74,400 | Demand, wind and solar. Only data through 2018-02-28 enter the 2017–18 replay. |
| `residual_load_unseen/energy.json` | 2019-01-15 to 2022-02-28 | 109,536 | Demand, wind and solar. Shared by three winter experiments with different cutoffs below. |
| `benchmarks/t0_2026_05_26_to_08_23_v3_energy_rebuild/raw/` | 2023-01-15 to 2026-08-23 | 1,375 daily input files | Historical and real-time responses used to rebuild the energy targets. Some dates needed both datasets. |

### Weather

- For 2019–20 and 2021–22 the [archive runner](../src/benchmarks/residual_unseen.py) downloads hourly observations from the [Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) for 2019-01-15 through 2022-02-28. It caches one JSON file per [representative city](../src/data/france_regions.py) in `reports/residual_load_unseen/`. It aligns the 12 cities in UTC and takes unweighted means of temperature at 2 m (°C), wind speed at 10 m (m/s) and shortwave radiation (W/m²). Each replay uses only its own history window.
- The [v3 rebuild](../src/benchmarks/rebuild_energy.py) inherits weather from `reports/benchmarks/t0_recovery_v2/observed_source.csv`. The [recovery code](../src/benchmarks/recover.py) retained weather in `data/processed/modeling_price_features.csv` and filled missing cells from complete 12-region means in `data/processed/weather_observations.csv`. The rebuild discarded the earlier energy columns. Peak and evening models use lagged weather. The original direct winter and calendar-only summer models use energy history and calendar features.
- The 2014–15, 2017–18 and 2020–21 fits use no weather inputs. The 2020–21 runner shares the electricity cache with the weather experiments.

## Winter experiment register

History is the available input span through the fitting boundary. Seven-day features and incomplete days reduce the number of eligible fitting rows. The calibration column refers to the 28 days of forecast errors used to build the initial intervals. A skipped day in that column does not remove a test day.

| Experiment | History available for fitting | Initial calibration | Winter replay | Source |
|---|---|---|---|---|
| [Joint generation and gap ACI](probabilistic_joint_winter.md) | 2012-01-15 to 2014-11-02 | 2014-11-03 to 11-30 | 2014-12-01 to 2015-02-28 | ODRE, eight sources and demand |
| [Load and ramp ACI](probabilistic_winter.md) | 2017-01-15 to 2017-11-01 | 2017-11-02 to 11-30, skip 11-05 | 2017-12-01 to 2018-02-28 | ODRE, three series |
| [Reweighted Ridge blend](residual_load_blend_validation.md) | 2019-01-15 to 2019-11-01 | 2019-11-02 to 11-30, skip 11-03 | 2019-12-01 to 2020-02-29 | ODRE and Open-Meteo |
| [Lead-specific ramp calibration](residual_load_ramp_winter.md) | 2019-01-15 to 2020-11-02 | 2020-11-03 to 11-30 | 2020-12-01 to 2021-02-28 | ODRE, three series |
| [Original evening adjustment](residual_load_unseen.md) | 2021-01-15 to 2021-11-01 | 2021-11-02 to 11-30, skip 11-07 | 2021-12-01 to 2022-02-28 | ODRE and Open-Meteo |
| [Direct winter development](residual_load_winter.md) | 2023-01-15 to 2023-11-01 | 2023-11-02 to 11-30, skip 11-05 | 2023-12-01 to 2024-02-29 | Corrected v3 |
| [Direct winter development](residual_load_winter.md) | 2023-01-15 to 2024-11-01 | 2024-11-02 to 11-30, skip 11-03 | 2024-12-01 to 2025-02-28 | Corrected v3 |
| [Original direct winter holdout](residual_load_winter.md) | 2023-01-15 to 2025-11-01 | 2025-11-03 to 11-30 | 2025-12-01 to 2026-02-28 | Corrected v3 |

Each replay contains 2,160 delivery hours, or 2,184 when February has 29 days. All winter evaluation labels were complete. In 2025, the last eligible fitting day was November 1 even though calibration began November 3.

The [peak](residual_load_peaks.md) and [evening](residual_load_evening.md) experiments reused the three v3 winter windows. The [reweighted blend](residual_load_blend.md) added the 2021–22 replay to those three. The [regime experiment](probabilistic_regimes.md) reused the signed 2017–18 forecasts and summer 2026 forecasts. Those comparisons are retrospective. A winter can be unseen for one frozen model and later become development data. The runners for earlier winters read v3 configuration or check its hashes, but obtain their historical labels from the external archives.

## Summer benchmark and adaptive evaluation

The [fixed v3 experiment](residual_load_experiment.md) uses energy history beginning 2023-01-15. Its first eligible fitting day is 2023-01-22. The Section 1 LightGBM and Section 2 joint Ridge fits end on 2026-04-27. Empirical calibration runs from 2026-04-28 through 2026-05-25. All 90 days from 2026-05-26 through 2026-08-23 contribute 2,160 hourly outcomes.

- [Reconciliation](residual_load_reconciliation.md), [ramp prediction](residual_load_ramps.md), [ramp calibration](residual_load_ramp_calibration.md) and [multilevel intervals](probabilistic_intervals.md) use the saved v3 centers, residuals or scenario paths. The ramp adjustment starts after two days. It does not use the 29-day ACI warm-up.
- [Joint generation](probabilistic_joint.md) uses the archived calendar Ridge forecasts in `experiments_v1/probabilistic_v1/local/ridge_residual-calendar_30d.csv` under the v3 snapshot. The independent ensemble is reconstructed by shuffling calibration days separately for each series.
- [Adaptive conformal inference (ACI)](probabilistic_conformal.md) and [joint ACI](probabilistic_joint_conformal.md) set aside the first 28 replay days for conformal scores and one further day for delayed feedback. The matched summer comparison runs from 2026-06-24 to 2026-08-23. Winter ACI comparisons run from 2014-12-30 to 2015-02-28 and 2017-12-30 to 2018-02-28. Each contains 1,464 hours. Full replay results include 29 days of unchanged empirical intervals. Updates use observations through day d−2. Regime thresholds use forecasts from the first 28 days.

## Preprocessing and information boundaries

1. **Time and energy.** Parse offset-aware timestamps in UTC. In the historical exports, empty quarter-hour rows carry no actual generation. Integrate both half-hour MW readings with a 0.5-hour weight each. In the real-time feed, require all four quarter-hour MW readings at 0.25 hours each. Preserve measured zeros. Do not sum MW readings without duration weights.
2. **Duplicates and missing values.** The [signed three-series reader](../src/benchmarks/residual_blend_validation.py) and [eight-source reader](../src/benchmarks/probabilistic_joint_winter.py) collapse identical rows and exclude conflicting instants. Missing halves invalidate the affected hourly field. The [standard ODRE adapter](../src/data/sources/odre.py) rejects conflicting duplicates. The 2021–22 replay starts in January 2021 to avoid older conflicting and negative records. The v3 rebuild takes a complete historical mix first and falls back to a complete real-time mix for the entire hour. Its provenance file records 30,307 historical hours, 1,298 real-time hours and three gaps at 00:00 UTC on 2023-10-29, 2024-10-27 and 2025-10-26.
3. **Signed readings.** The 2014–15 primary run preserves reported negative readings, including coal and solar. The sensitivity run floors negative generation at zero before hourly aggregation and refits. The 2017–18, 2019–20 and 2020–21 runs repeat this check for solar only. This choice concerns historical observations. The separate scenario constraints keep forecast consumption and generation nonnegative.
4. **Definitions.** Residual load equals consumption minus wind minus solar. An hourly ramp is the change from the preceding hour. Midnight forecasts use the preceding observed hour as the starting value. Total generation sums nuclear, gas, coal, oil, wind, solar, hydro and bioenergy. The supply-demand gap is generation minus consumption. No exchanges or pumped storage enter this sum.
5. **Timing.** Origins are midnight UTC with 24 hourly leads. Calendar features use Paris local time. Lags and rolling features use earlier observations only. The seven-day context permits forward filling for up to 24 hours within the history window. Missing labels are never forward-filled. Earlier labels may inform delayed calibration. No source establishes that every historical observation was published by the assumed issuance time. These are historical replays using revised observations, not a reconstruction of live data availability.

## Reproducing and verifying the inputs

The local `reports/` archives are Git-ignored. A checkout alone does not include them. Preserve the cached files with their manifests before rerunning a download, since providers may revise records. A matching SHA-256 verifies the local file against its recorded version. It cannot certify original publication time.

| Input | Evidence relative to `reports/` |
|---|---|
| Supabase audit | `residual_load_audit/cloud_monthly.csv` and `cloud_gaps.csv` summarize the earlier read-only extraction. |
| Earlier ODRE and Open-Meteo files | `residual_load_unseen/manifest.json` records energy and 12 city hashes. [Download code](../src/benchmarks/residual_unseen.py). |
| Other ODRE exports | `probabilistic_winter/manifest.json` and `probabilistic_joint_winter/manifest.json` contain the URL and energy hash. [Three-series query](../src/benchmarks/probabilistic_winter.py) and [eight-source query](../src/benchmarks/probabilistic_joint_winter.py). |
| Corrected v3 | `benchmarks/t0_2026_05_26_to_08_23_v3_energy_rebuild/rebuild.json` lists upstream hashes, retrieval times and the weather file hash. `hourly_provenance.csv` identifies the dataset selected per hour. |
| Individual runs | Follow the linked experiment reports for commands. Check each local experiment's `manifest.json` for recorded hashes, settings or dates. The [2020–21 runner](../src/benchmarks/residual_ramp_winter.py) and [2019–20 runner](../src/benchmarks/residual_blend_validation.py) depend on the shared 2019–22 cache. |

To verify the 2014–15 download locally, run `shasum -a 256 reports/probabilistic_joint_winter/energy.json` from the repository root and compare the result with `energy_sha256` in the adjacent manifest.
