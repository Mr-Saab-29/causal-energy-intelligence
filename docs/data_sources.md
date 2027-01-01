# Data Sources

See [Historical validation data sources and preprocessing](historical_validation_sources.md) for the residual load and probabilistic experiments. The Supabase snapshot was a read-only audit comparison. The forecast evaluations used external ODRE records, including the corrected v3 rebuild.

## Electricity Production and Consumption

- Provider: ODRE / Opendatasoft éCO2mix.
- Historical national dataset: `eco2mix-national-cons-def`.
- Historical regional dataset: `eco2mix-regional-cons-def`.
- Real-time national dataset: `eco2mix-national-tr`.
- Real-time regional dataset: `eco2mix-regional-tr`.
- Historical consolidated and definitive readings represent 30 minutes at the reported MW level. Real-time readings represent 15 minutes.
- To obtain hourly MWh, sum two half-hour readings multiplied by 0.5 hours or four quarter-hour readings multiplied by 0.25 hours. Require a complete hour for each field. See the [ODRE adapter](../src/data/sources/odre.py).

## Weather

- Provider: Open-Meteo Historical Weather API.
- Native unit: hourly weather observations.
- Canonical table: `weather_observations`.
- Regional strategy: one representative city per ODRE region.
- Location mapping: `src/data/france_regions.py`.

Representative cities:

| Region | City |
| --- | --- |
| Auvergne-Rhône-Alpes | Lyon |
| Bourgogne-Franche-Comté | Dijon |
| Bretagne | Rennes |
| Centre-Val de Loire | Orléans |
| Grand Est | Strasbourg |
| Hauts-de-France | Lille |
| Île-de-France | Paris |
| Normandie | Rouen |
| Nouvelle-Aquitaine | Bordeaux |
| Occitanie | Toulouse |
| Pays de la Loire | Nantes |
| Provence-Alpes-Côte d'Azur | Marseille |

## Electricity Prices

- Default provider: Energy-Charts API.
- Market: day-ahead prices.
- France bidding zone: `FR`.
- Canonical unit: EUR/MWh.
- Endpoint: `https://api.energy-charts.info/price?bzn=FR&start=YYYY-MM-DD&end=YYYY-MM-DD`.
- Auth: no API token required.
- Fallback provider: ENTSO-E Transparency Platform.
- Alternative source options are documented in `docs/price_source_options.md`.

## Backfill Window

- Start date: `2023-01-01`.
- End date: `2026-06-30`.
- Electricity date window: 7 days.
- Weather date window: 31 days.
- Price date window: 365 days.

## ENTSO-E Causal Grid Inputs

- Scope: France and its direct connected bidding zones.
- Inputs: physical flows, scheduled exchanges, day-ahead transfer capacity, load and renewable
  forecasts, generation outages, balancing activation, and imbalance data.
- Operational snapshots preserve retrieval time; historical final-version rows are explicitly
  labeled and cannot support strict point-in-time claims.
- Contract and commands: `docs/entsoe_causal_data.md`.

## Implementation Files

- Contracts: `src/data/contracts.py`.
- Date-window planning: `src/data/date_windows.py`.
- Source constants: `src/data/source_config.py`.
- France backfill plan: `src/data/pipelines/france_backfill.py`.
- Weather city mapping: `src/data/france_regions.py`.
- ODRE adapter: `src/data/sources/odre.py`.
- Open-Meteo adapter: `src/data/sources/open_meteo.py`.
- Energy-Charts adapter: `src/data/sources/energy_charts.py`.
- ENTSO-E adapter: `src/data/sources/entsoe.py`.
- ENTSO-E causal-grid adapter: `src/data/sources/entsoe_causal.py`.
- ENTSO-E causal-grid ingestion: `src/data/entsoe_causal_ingest.py`.
- Supabase schema: `db/schema.sql`.
