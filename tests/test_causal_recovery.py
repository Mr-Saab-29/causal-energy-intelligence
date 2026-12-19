from datetime import UTC, datetime, timedelta

import pytest

from src.data import causal_recovery as recovery
from src.data.causal_recovery import ESTIMATORS, HOUR, INPUTS

NOW = datetime(2026, 12, 19, 13, 30, tzinfo=UTC)


def test_repair_window_excludes_unsettled_hours():
    start, end = recovery.window("neighbor_emissions", NOW)
    assert end == datetime(2026, 12, 18, 13, tzinfo=UTC)
    assert end - start == timedelta(days=7)
    assert recovery.window("grid_history", NOW) == (start, end)
    assert recovery.window("pre_treatment", NOW)[1] == datetime(2026, 12, 19, tzinfo=UTC)
    assert recovery.window("causal_snapshot", NOW)[0] > NOW


def test_recovery_schedule_does_not_reset_after_each_failure():
    for age, due in [(0, 2), (2, 6), (7, 24), (25, 31)]:
        assert recovery.retry_at(NOW, NOW + age * HOUR) == NOW + due * HOUR
    health = {
        "grid_history": {"next_retry_at": NOW},
        "neighbor_emissions": {"next_retry_at": NOW + HOUR},
        "pre_treatment": {"next_retry_at": None},
    }
    assert recovery.due_tasks(health, NOW) == ["grid_history"]


@pytest.mark.parametrize("error", ["HTTP 401", "HTTP 403", "migration is incomplete"])
def test_configuration_errors_escalate_immediately(error):
    assert recovery.permanent(RuntimeError(error))
    assert not recovery.permanent(RuntimeError("HTTP 599"))


def test_pending_input_defers_estimation_and_success_retries_only_that_input(monkeypatch):
    state = {}
    calls = []

    def store(engine, name, status, now, missing=None, validated=False):
        state[name] = {"status": status, "missing": missing, "validated": validated}

    def refresh(engine, name, now):
        calls.append(name)
        return int(name == "grid_history" and calls.count(name) == 1)

    monkeypatch.setattr(recovery, "record", store)
    monkeypatch.setattr(recovery, "read_health", lambda engine: state)
    monkeypatch.setattr(recovery, "refresh", refresh)
    monkeypatch.setattr(recovery, "estimate", lambda: calls.append(ESTIMATORS) or True)
    recovery.run(None, INPUTS)
    assert state["grid_history"]["missing"] == 1
    assert state[ESTIMATORS]["status"] == "waiting"
    assert calls == list(INPUTS)
    recovery.run(None, ["grid_history"])
    assert calls == [*INPUTS, "grid_history", ESTIMATORS]
    assert state[ESTIMATORS]["validated"]
    monkeypatch.setattr(recovery, "estimate", lambda: False)
    recovery.run(None, [ESTIMATORS])
    assert state[ESTIMATORS]["status"] == "blocked"
    assert not state[ESTIMATORS]["validated"]


def test_postgres_recovery_preserves_validated_outputs_and_first_snapshot(tmp_path, monkeypatch):
    """Run against disposable PostgreSQL when pgserver is installed."""
    import pandas as pd
    from sqlalchemy import create_engine, text

    from src.data.sources import entsoe_causal as source

    pgserver = pytest.importorskip("pgserver")
    monkeypatch.setattr(recovery, "METRICS", tmp_path / "metrics")
    start = pd.Timestamp.now(tz="UTC").ceil("h") + HOUR
    end = start + HOUR

    def fake_fetch(token, start, end, historical_backfill):
        vintage = "historical_final" if historical_backfill else "operational_snapshot"
        values = pd.Series([float(token)], index=pd.DatetimeIndex([start]))
        forecasts = [
            row
            for kind in ("load", "wind_onshore", "solar")
            for row in source.normalize_forecast_frame(values, "FR", start - HOUR, vintage, kind)
        ]
        cross = [
            row
            for zone in recovery.FRANCE_DIRECT_ENTSOE_NEIGHBORS
            for metric in ("physical_flow", "scheduled_exchange")
            for row in source.normalize_cross_border_series(
                values, zone, "FR", metric, start - HOUR, vintage
            )
        ]
        balancing = source.normalize_balancing_frame(
            values, "FR", "imbalance_volume", "MWh", start - HOUR, vintage
        )
        return source.EntsoeCausalData(
            cross, forecasts, [], balancing if historical_backfill else []
        )

    monkeypatch.setattr(source, "fetch_entsoe_causal_data", fake_fetch)
    with pgserver.get_server(tmp_path / "pgdata") as server:
        engine = create_engine(server.get_uri().replace("postgresql:", "postgresql+psycopg:"))
        with engine.begin() as conn:
            for name in ("causal_grid_data", "causal_grid_compact", "ingestion_health"):
                schema = (recovery.ROOT / "db" / f"{name}.sql").read_text()
                conn.exec_driver_sql(schema.split("create or replace view")[0])
        for value in ("10", "20"):
            recovery.refresh_grid(engine, value, start, end, historical=False)
        assert not recovery.gaps(engine, "causal_snapshot", start, end)
        assert recovery.gaps(engine, "grid_history", start, end) == [start]
        recovery.refresh_grid(engine, "30", start, end, historical=True)
        assert not recovery.gaps(engine, "grid_history", start, end)
        with engine.connect() as conn:
            rows = conn.execute(
                text("select vintage_quality, load_forecast_mw from causal_france_hourly_features")
            )
            assert dict(rows.all()) == {"historical_final": 30, "operational_snapshot": 10}
        recovery.record(engine, ESTIMATORS, "healthy", NOW, validated=True)
        recovery.record(engine, ESTIMATORS, "waiting", NOW + HOUR)
        recovery.record(engine, "grid_history", "recovering", NOW, missing=1)
        recovery.record(engine, "grid_history", "recovering", NOW + 24 * HOUR)
        state = recovery.read_health(engine)
        assert state[ESTIMATORS]["last_validated_at"] == NOW
        assert state["grid_history"]["status"] == "alert"
        assert state["grid_history"]["missing_hours"] == 1
        engine.dispose()
