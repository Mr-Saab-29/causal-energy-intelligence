"""Recover failed causal datasets independently on the daily and recovery runners."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import bindparam, create_engine, text

from src.data.source_config import FRANCE_DIRECT_ENTSOE_NEIGHBORS

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "reports/metrics"
ESTIMATORS = "causal_estimators"
INPUTS = ("causal_snapshot", "neighbor_emissions", "pre_treatment", "grid_history")
HOUR = timedelta(hours=1)

# Require actual measurements. The compactor can emit zero net flows even
# when neither direction was available, and several vintages may overlap.
COMPLETE = {
    "neighbor_emissions": """
        select timestamp_utc from causal_neighbor_hourly_emissions
        where timestamp_utc >= :start and timestamp_utc < :end
          and bidding_zone in :zones and source_interval_count > 0
        group by timestamp_utc having count(distinct bidding_zone) = :zone_count
    """,
    "pre_treatment": """
        select timestamp_utc from causal_pre_treatment_hourly_covariates
        where timestamp_utc >= :start and timestamp_utc < :end
          and weather_temperature_forecast_c_24h is not null
          and gas_price_usd_mmbtu_lag_2m is not null and coal_price_usd_mt_lag_2m is not null
          and eua_auction_price_eur_tco2 is not null and hydro_storage_mwh_lag_1w is not null
    """,
    "grid_history": """
        select timestamp_utc from causal_france_hourly_features
        where timestamp_utc >= :start and timestamp_utc < :end
          and load_forecast_mw is not null and solar_forecast_mw is not null
          and wind_onshore_forecast_mw is not null and balancing_interval_count > 0
        intersect
        select timestamp_utc from causal_cross_border_hourly_features
        where timestamp_utc >= :start and timestamp_utc < :end
          and neighbor_bidding_zone in :zones
          and (physical_import_mw is not null or physical_export_mw is not null)
          and (scheduled_import_mw is not null or scheduled_export_mw is not null)
        group by timestamp_utc having count(distinct neighbor_bidding_zone) = :zone_count
    """,
    "causal_snapshot": """
        select timestamp_utc from causal_france_hourly_features
        where timestamp_utc >= :start and timestamp_utc < :end
          and vintage_quality = 'operational_snapshot' and compacted_at_utc <= timestamp_utc
          and load_forecast_mw is not null and solar_forecast_mw is not null
          and wind_onshore_forecast_mw is not null
    """,
}


def window(dataset, now):
    hour = now.replace(minute=0, second=0, microsecond=0)
    if dataset == "causal_snapshot":
        return hour + HOUR, hour + 7 * HOUR
    end = hour.replace(hour=0) if dataset == "pre_treatment" else hour - 24 * HOUR
    return end - timedelta(days=7), end


def gaps(engine, dataset, start, end):
    query = text(COMPLETE[dataset])
    if ":zones" in COMPLETE[dataset]:
        query = query.bindparams(bindparam("zones", expanding=True))
    zones = FRANCE_DIRECT_ENTSOE_NEIGHBORS
    with engine.connect() as conn:
        present = set(
            conn.execute(
                query, {"start": start, "end": end, "zones": zones, "zone_count": len(zones)}
            ).scalars()
        )
    return sorted({start + i * HOUR for i in range((end - start) // HOUR)} - present)


def refresh(engine, dataset, now):
    import pandas as pd

    from src.data.neighbor_emissions import ingest_neighbor_emissions
    from src.data.pre_treatment_covariates import ingest_pre_treatment_covariates

    start, end = window(dataset, now)
    missing = gaps(engine, dataset, start, end)
    print(f"{dataset}: {len(missing)} missing hours before refresh", flush=True)
    record(engine, dataset, "running", now, len(missing))
    token = os.environ["ENTSOE_API_TOKEN"]
    if dataset == "neighbor_emissions":
        ingest_neighbor_emissions(
            token, engine, start, end, historical_backfill=True, allow_partial=True
        )
    elif dataset == "pre_treatment":
        ingest_pre_treatment_covariates(token, engine, end - timedelta(days=31), end)
    elif dataset == "causal_snapshot":
        refresh_grid(
            engine,
            token,
            pd.Timestamp(start),
            pd.Timestamp(start).normalize() + pd.Timedelta(days=2),
            historical=False,
        )
    elif missing:
        refresh_grid(
            engine,
            token,
            pd.Timestamp(missing[0]),
            pd.Timestamp(missing[-1] + HOUR),
            historical=True,
        )
    return len(gaps(engine, dataset, start, end))


def filter_hours(sql, predicate):
    select, conflict = sql.split("\non conflict", 1)
    return f"{select}\nwhere {predicate}\non conflict{conflict}"


def refresh_grid(engine, token, start, end, *, historical):
    """Stage in transaction-local tables so repairs cannot overwrite live raw vintages."""
    from src.data import load
    from src.data.causal_archive_compact import (
        CROSS_BORDER_COMPACTION_SQL,
        FRANCE_COMPACTION_SQL,
    )
    from src.data.causal_operational_snapshot import (
        OPERATIONAL_CROSS_BORDER_SQL,
        first_snapshot_sql,
    )
    from src.data.sources.entsoe_causal import fetch_entsoe_causal_data

    data = fetch_entsoe_causal_data(token, start, end, historical_backfill=historical)
    vintage = "historical_final" if historical else "operational_snapshot"
    params = {"start": start.to_pydatetime(), "end": end.to_pydatetime(), "vintage": vintage}
    with engine.begin() as conn:
        for table, columns, records in (
            ("cross_border_observations", load.CROSS_BORDER_COLUMNS, data.cross_border),
            ("grid_forecasts", load.GRID_FORECAST_COLUMNS, data.forecasts),
            ("generation_outages", load.GENERATION_OUTAGE_COLUMNS, data.outages),
            ("balancing_observations", load.BALANCING_COLUMNS, data.balancing),
        ):
            conn.execute(
                text(
                    f"create temp table {table} (like public.{table} including defaults including indexes) on commit drop"
                )
            )
            if records:
                statement = text(load.build_upsert_sql(table, columns))
                for i in range(0, len(records), 1000):
                    conn.execute(
                        statement,
                        [load._observation_to_row(r, columns) for r in records[i : i + 1000]],
                    )
        # Filter before INSERT. Otherwise generate_series produces empty
        # France rows, and a partial response can replace a complete hour.
        france = (
            FRANCE_COMPACTION_SQL
            if historical
            else first_snapshot_sql(FRANCE_COMPACTION_SQL, "timestamp_utc, vintage_quality")
        )
        france = filter_hours(
            france,
            """
            forecast.load_forecast_mw is not null and forecast.solar_forecast_mw is not null
            and forecast.wind_onshore_forecast_mw is not null
            and ((:vintage = 'historical_final' and balancing.balancing_interval_count > 0)
              or (:vintage = 'operational_snapshot' and hours.timestamp_utc >= now()))
        """,
        )
        cross = CROSS_BORDER_COMPACTION_SQL if historical else OPERATIONAL_CROSS_BORDER_SQL
        cross = filter_hours(
            cross,
            """
            (scheduled_import_mw is not null or scheduled_export_mw is not null)
            and (:vintage = 'operational_snapshot'
                 or physical_import_mw is not null or physical_export_mw is not null)
        """,
        )
        conn.execute(text(cross), params)
        conn.execute(text(france), params)
    if not historical:
        METRICS.mkdir(parents=True, exist_ok=True)
        (METRICS / "causal_operational_snapshot.json").write_text(
            json.dumps(
                {
                    "status": "warn" if data.warnings else "ok",
                    "warnings": data.warnings,
                    "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(),
                    "vintage_quality": vintage,
                    "forecast_rows": len(data.forecasts),
                },
                indent=2,
            )
        )


def estimate():
    from src.causal import dml, feature_mart, marginal_response

    if feature_mart.main([]) or marginal_response.main([]) or dml.main([]):
        raise RuntimeError("estimator build failed")
    return all(
        json.loads((METRICS / file).read_text())[key]
        for file, key in (
            ("causal_identified_estimator.json", "identified_estimator_ready"),
            ("causal_dml_estimator.json", "dml_estimator_ready"),
        )
    )


def retry_at(since, now):
    for hours in (2, 6, 24):
        due = since + hours * HOUR
        if due > now:
            return due
    return now + 6 * HOUR


def read_health(engine):
    with engine.connect() as conn:
        return {
            r.dataset: dict(r._mapping)
            for r in conn.execute(text("select * from public.ingestion_health"))
        }


def record(engine, dataset, status, now, missing=None, validated=False):
    previous = read_health(engine).get(dataset, {})
    if missing is None and status in ("recovering", "alert"):
        missing = previous.get("missing_hours")
    since = None
    due = None
    if status in ("recovering", "running", "alert"):
        since = previous.get("failed_since") or now
        due = retry_at(since, now)
        if now - since >= 24 * HOUR:
            status = "alert"
    last_success = now if status in ("healthy", "blocked") else previous.get("last_success_at")
    with engine.begin() as conn:
        conn.execute(
            text("""
            insert into public.ingestion_health
                (dataset,status,missing_hours,failed_since,next_retry_at,last_success_at,
                 last_validated_at,checked_at)
            values (:dataset,:status,:missing,:since,:due,:success,:validated,:now)
            on conflict (dataset) do update set
                status=excluded.status, missing_hours=excluded.missing_hours,
                failed_since=excluded.failed_since, next_retry_at=excluded.next_retry_at,
                last_success_at=excluded.last_success_at, last_validated_at=excluded.last_validated_at,
                checked_at=excluded.checked_at
        """),
            {
                "dataset": dataset,
                "status": status,
                "missing": missing,
                "since": since,
                "due": due,
                "success": last_success,
                "now": now,
                "validated": now if validated else previous.get("last_validated_at"),
            },
        )


def due_tasks(health, now):
    return [
        name
        for name in (*INPUTS, ESTIMATORS)
        if (due := health.get(name, {}).get("next_retry_at")) and due <= now
    ]


def permanent(error):
    from sqlalchemy.exc import ProgrammingError

    status = getattr(getattr(error, "response", None), "status_code", None)
    return (
        isinstance(error, (ProgrammingError, KeyError, ImportError))
        or status in (401, 403)
        or any(
            marker in str(error).lower()
            for marker in (
                "http 401",
                "http 403",
                "missing tables",
                "schema",
                "migration",
                "password authentication failed",
                "permission denied",
                "api_token is required",
            )
        )
    )


class TaskDeadline(Exception):
    """Interrupt HTTP clients without being caught as a retryable socket error."""


def timeout_handler(*_):
    raise TaskDeadline("causal task exceeded its time budget")


def run(engine, tasks):
    deadline = time.monotonic() + 30 * 60
    for name in (*INPUTS, ESTIMATORS):
        if name == ESTIMATORS:
            health = read_health(engine)
            if any(health.get(key, {}).get("status") != "healthy" for key in INPUTS):
                record(engine, name, "waiting", datetime.now(UTC))
                break
        elif name not in tasks:
            continue
        now = datetime.now(UTC)
        if name == ESTIMATORS:
            record(engine, name, "running", now)
        missing = None
        validated = False
        try:
            # A historical repair queries both directions on six borders,
            # plus forecasts and balancing, even for one missing hour.
            limit = 900 if name == "grid_history" else 600
            signal.alarm(max(1, min(limit, int(deadline - time.monotonic()))))
            if name == ESTIMATORS:
                validated = estimate()
                status = "healthy" if validated else "blocked"
            else:
                missing = refresh(engine, name, now)
                status = "recovering" if missing else "healthy"
        except Exception as error:  # noqa: BLE001 - isolate independent dataset failures
            status = "alert" if permanent(error) else "recovering"
            # Network exceptions can contain the ENTSO-E token or database URL.
            reason = type(error).__name__
            if isinstance(error, RuntimeError) and str(error).startswith("ENTSO-E query "):
                reason = str(error)
            print(f"::warning::{name} failed ({reason})")
        finally:
            signal.alarm(0)
        record(engine, name, status, datetime.now(UTC), missing, validated)


def output(key, value):
    print(f"{key}={value}")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print(f"{key}={value}", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    with engine.begin() as conn:
        if not conn.scalar(text("select to_regclass('public.ingestion_health')")):
            if args.check:
                output("due", "false")
                return
            for sql in (ROOT / "db/ingestion_health.sql").read_text().split(";"):
                if sql.strip():
                    conn.execute(text(sql))
    tasks = (
        due_tasks(read_health(engine), datetime.now(UTC)) if args.recover or args.check else INPUTS
    )
    if args.check:
        output("due", str(bool(tasks)).lower())
        return
    if not tasks:
        return
    signal.signal(signal.SIGALRM, timeout_handler)
    run(engine, tasks)
    health = read_health(engine)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "causal_ingestion_health.json").write_text(
        json.dumps(health, indent=2, default=lambda t: t.isoformat())
    )
    for name, row in health.items():
        print(
            f"{name}: {row['status']}, missing hours={row['missing_hours']}, next retry={row['next_retry_at']}"
        )
    alerts = [key for key, row in health.items() if row["status"] == "alert"]
    output("failures", ",".join(alerts))
    output("validated", str(health[ESTIMATORS]["status"] == "healthy").lower())


if __name__ == "__main__":
    main()
