"""Build static dashboard data from clean-hour recommendation artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline_health import (
    CLOUD_SOURCE_CONFIGS,
    DEFAULT_OUTPUT_PATH,
    build_pipeline_health,
)
from src.causal.recommendations import (
    build_causal_adjusted_recommendations,
    build_causal_adjusted_scenario_recommendations,
)
from src.causal.product_gate import evaluate_product_gate
from src.optimization.workload_shift import (
    CONFIDENCE_CALIBRATION_PATH,
    SCENARIO_CONFIDENCE_CALIBRATION_PATH,
    add_recommendation_confidence,
    apply_confidence_calibration,
    build_scenario_rerankings,
    build_top_workload_recommendations,
    load_confidence_calibration,
)

OUTPUT_PATH = ROOT / "frontend/public/data/dashboard.json"
PRODUCTION_MODEL_LABEL = "Production Model V1"


def main(argv: list[str] | None = None) -> None:
    """Write the dashboard JSON payload used by the frontend."""
    parser = argparse.ArgumentParser(description="Build static dashboard data.")
    parser.add_argument(
        "--pipeline-health-mode",
        choices=("local", "cloud"),
        default="local",
    )
    args = parser.parse_args(argv)
    generated_at_utc = pd.Timestamp.now(tz="UTC")
    champion = read_json(ROOT / "reports/metrics/champion_model_selection.json")
    decision_metrics = read_json(ROOT / "reports/metrics/workload_decision_metrics.json")
    ranking_metrics = read_json(ROOT / "reports/metrics/ranking_specific_metrics.json")
    scenario_metrics = read_json(ROOT / "reports/metrics/scenario_reranking_metrics.json")
    policy_backtest = read_json(ROOT / "reports/metrics/recommendation_policy_backtest.json")
    scenario_champions = read_json(ROOT / "reports/metrics/scenario_champion_selection.json")
    marginal_shift_metrics = read_json(ROOT / "reports/metrics/marginal_ranking_shift_metrics.json")
    operational_audit_readiness = read_json(
        ROOT / "reports/metrics/operational_audit_readiness.json"
    )
    neighbor_emissions_readiness = read_json(
        ROOT / "reports/metrics/neighbor_emissions_readiness.json"
    )
    outcome_audit_metrics = read_json(ROOT / "reports/metrics/recommendation_outcome_audit.json")
    forecast_monitoring_path = ROOT / "reports/metrics/forecast_monitoring.json"
    forecast_monitoring = read_json(forecast_monitoring_path)
    recommendation_drift = read_json(ROOT / "reports/metrics/future_recommendation_drift_metrics.json")
    causal_diagnostics = read_json(ROOT / "reports/metrics/causal_diagnostics.json")
    causal_structural = read_json(ROOT / "reports/metrics/causal_structural_validation.json")
    causal_monitoring = read_json(ROOT / "reports/metrics/causal_performance_monitoring.json")
    causal_product_gate = read_json(ROOT / "reports/metrics/causal_product_gate.json")
    if not causal_product_gate:
        causal_product_gate = evaluate_product_gate(
            causal_diagnostics,
            causal_structural,
            causal_monitoring,
            marginal_shift_metrics,
        )
    synthetic_demo_summary = read_json(
        ROOT / "reports/demo/metrics/synthetic_demo_summary.json"
    )
    synthetic_ground_truth = read_json(
        ROOT / "reports/demo/metrics/synthetic_ground_truth.json"
    )
    synthetic_constrained = read_json(
        ROOT / "reports/demo/metrics/causal_identified_estimator.json"
    )
    synthetic_dml = read_json(ROOT / "reports/demo/metrics/causal_dml_estimator.json")
    synthetic_heterogeneity = read_csv(
        ROOT / "reports/demo/causal/dml_heterogeneous_effects.csv"
    )
    forecast_monitoring_stale = is_forecast_monitoring_stale(forecast_monitoring_path)
    pipeline_health = build_pipeline_health(
        DEFAULT_OUTPUT_PATH,
        source_configs=CLOUD_SOURCE_CONFIGS
        if args.pipeline_health_mode == "cloud"
        else None,
        mode=args.pipeline_health_mode,
    )
    recommendations = read_csv(
        ROOT / "reports/recommendations/champion_workload_recommendations.csv"
    )
    future_recommendations = read_csv(
        ROOT / "reports/recommendations/future_champion_workload_recommendations.csv"
    )
    future_rankings = read_csv(
        ROOT / "reports/rankings/future_workload_decision_rankings.csv"
    )
    future_causal_recommendations = read_csv(
        ROOT / "reports/recommendations/future_causal_adjusted_workload_recommendations.csv"
    )
    future_causal_scenario_recommendations = read_csv(
        ROOT / "reports/scenarios/future_causal_adjusted_workload_scenario_recommendations.csv"
    )
    future_marginal_rankings = read_csv(
        ROOT / "reports/rankings/future_marginal_workload_decision_rankings.csv"
    )
    outcome_audit = read_csv(
        ROOT / "reports/monitoring/recommendation_outcome_audit.csv"
    )
    active_future_recommendations = build_active_future_recommendations(
        future_recommendations,
        future_rankings,
        now=generated_at_utc,
    )
    active_recommendations = (
        active_future_recommendations
        if not active_future_recommendations.empty
        else pd.DataFrame()
    )
    scenario_recommendations = read_csv(
        ROOT / "reports/scenarios/workload_scenario_recommendations.csv"
    )
    future_scenario_recommendations = read_csv(
        ROOT / "reports/scenarios/future_workload_scenario_recommendations.csv"
    )
    active_future_scenario_recommendations = build_active_future_scenario_recommendations(
        future_scenario_recommendations,
        future_rankings,
        now=generated_at_utc,
    )
    active_scenario_recommendations = (
        active_future_scenario_recommendations
        if not active_future_scenario_recommendations.empty
        else pd.DataFrame()
    )

    active_scenario_recommendations = enrich_scenario_recommendations(
        active_scenario_recommendations,
        active_recommendations,
    )
    active_recommendations = add_current_reference_comparison(
        active_recommendations,
        future_rankings,
        now=generated_at_utc,
    )
    active_scenario_recommendations = add_current_reference_comparison(
        active_scenario_recommendations,
        future_rankings,
        now=generated_at_utc,
    )
    active_recommendations = normalize_recommendation_fields(active_recommendations)
    active_scenario_recommendations = normalize_recommendation_fields(
        active_scenario_recommendations
    )
    active_future_causal_recommendations = build_active_future_causal_recommendations(
        future_causal_recommendations,
        future_marginal_rankings,
        now=generated_at_utc,
    )
    active_future_causal_recommendations = add_current_reference_comparison(
        active_future_causal_recommendations,
        future_marginal_rankings,
        now=generated_at_utc,
    )
    active_causal_recommendations = normalize_recommendation_fields(
        active_future_causal_recommendations
    )
    active_causal_recommendations = apply_causal_product_safety(
        active_causal_recommendations,
        causal_product_gate,
    )
    active_future_causal_scenario_recommendations = (
        build_active_future_causal_scenario_recommendations(
            future_causal_scenario_recommendations,
            future_marginal_rankings,
            now=generated_at_utc,
        )
    )
    active_future_causal_scenario_recommendations = add_current_reference_comparison(
        active_future_causal_scenario_recommendations,
        future_marginal_rankings,
        now=generated_at_utc,
    )
    active_causal_scenario_recommendations = normalize_recommendation_fields(
        active_future_causal_scenario_recommendations
    )
    active_causal_scenario_recommendations = apply_causal_product_safety(
        active_causal_scenario_recommendations,
        causal_product_gate,
    )
    recommendation_rows = prepare_records(active_recommendations)
    scenario_rows = prepare_records(active_scenario_recommendations)
    causal_rows = prepare_records(active_causal_recommendations)
    causal_scenario_rows = prepare_records(active_causal_scenario_recommendations)
    outcome_rows = prepare_records(prepare_outcome_audit_rows(outcome_audit))
    filter_dates = sorted(
        set(safe_unique(active_recommendations, "decision_group"))
        | set(safe_unique(active_scenario_recommendations, "decision_group"))
        | set(safe_unique(active_causal_recommendations, "decision_group"))
        | set(safe_unique(active_causal_scenario_recommendations, "decision_group"))
    )
    outcome_dates = sorted(safe_unique(outcome_audit, "decision_group"), reverse=True)
    scenario_filters = sorted(
        set(safe_unique(active_scenario_recommendations, "scenario"))
        | set(safe_unique(active_causal_scenario_recommendations, "scenario"))
    )
    payload = {
        "generated_at_utc": generated_at_utc.isoformat(),
        "current_reference": {
            "generated_at_utc": generated_at_utc.isoformat(),
            "reference_hour_utc": generated_at_utc.floor("h").isoformat(),
            "description": (
                "Savings compare each recommendation with the earliest active "
                "workload start available when the dashboard data was built."
            ),
        },
        "generated_from": {
            "champion_model_selection": "reports/metrics/champion_model_selection.json",
            "recommendations": (
                "reports/recommendations/future_champion_workload_recommendations.csv"
                if not active_future_recommendations.empty
                else "reports/recommendations/champion_workload_recommendations.csv"
            ),
            "scenario_recommendations": "reports/scenarios/workload_scenario_recommendations.csv",
            "future_scenario_recommendations": (
                "reports/scenarios/future_workload_scenario_recommendations.csv"
                if not active_future_scenario_recommendations.empty
                else None
            ),
            "recommendation_drift": "reports/metrics/future_recommendation_drift_metrics.json",
            "policy_backtest": "reports/metrics/recommendation_policy_backtest.json",
            "scenario_champion_selection": "reports/metrics/scenario_champion_selection.json",
            "marginal_ranking_shift_metrics": (
                "reports/metrics/marginal_ranking_shift_metrics.json"
                if marginal_shift_metrics
                else None
            ),
            "causal_product_gate": "reports/metrics/causal_product_gate.json",
            "causal_performance_monitoring": (
                "reports/metrics/causal_performance_monitoring.json"
                if causal_monitoring
                else None
            ),
            "operational_audit_readiness": (
                "reports/metrics/operational_audit_readiness.json"
                if operational_audit_readiness
                else None
            ),
            "causal_adjusted_recommendations": (
                "reports/recommendations/future_causal_adjusted_workload_recommendations.csv"
                if not future_causal_recommendations.empty
                else None
            ),
            "causal_adjusted_scenario_recommendations": (
                "reports/scenarios/future_causal_adjusted_workload_scenario_recommendations.csv"
                if not future_causal_scenario_recommendations.empty
                else None
            ),
            "recommendation_outcome_audit": (
                "reports/monitoring/recommendation_outcome_audit.csv"
                if not outcome_audit.empty
                else None
            ),
            "synthetic_causal_demo": (
                "reports/demo/metrics/synthetic_demo_summary.json"
                if synthetic_demo_summary
                else None
            ),
        },
        "champion": {
            "model": champion.get("champion_model"),
            "display_model_name": PRODUCTION_MODEL_LABEL,
            "weights": champion.get("weights", {}),
            "selection_rule": champion.get("selection_rule"),
            "models": champion.get("models", []),
        },
        "summary": {
            "pipeline_health": summarize_pipeline_health(pipeline_health),
            "forecast_monitoring": summarize_forecast_monitoring(
                forecast_monitoring,
                stale=forecast_monitoring_stale,
            ),
            "decision_metrics": decision_metrics.get("summary", []),
            "ranking_metrics": ranking_metrics.get("summary", []),
            "scenario_metrics": scenario_metrics.get("summary", []),
            "policy_backtest": policy_backtest,
            "scenario_champions": scenario_champions.get("champions", []),
            "marginal_ranking_shift": summarize_marginal_shift_metrics(
                marginal_shift_metrics
            ),
            "causal_product_gate": causal_product_gate,
            "causal_performance_monitoring": causal_monitoring,
            "operational_audit_readiness": summarize_operational_audit_readiness(
                operational_audit_readiness
            ),
            "causal_ingestion_health": read_json(ROOT / "reports/metrics/causal_ingestion_health.json"),
            "neighbor_emissions_readiness": neighbor_emissions_readiness,
            "recommendation_outcome_audit": summarize_outcome_audit_metrics(
                outcome_audit_metrics
            ),
            "date_count": int(active_recommendations["decision_group"].nunique())
            if not active_recommendations.empty
            else 0,
            "recommendation_count": int(len(active_recommendations)),
            "future_recommendation_file_rows": int(len(future_recommendations)),
            "active_future_recommendation_count": int(len(active_future_recommendations)),
            "future_scenario_file_rows": int(len(future_scenario_recommendations)),
            "active_future_scenario_count": int(len(active_future_scenario_recommendations)),
            "active_future_causal_count": int(len(active_causal_recommendations)),
            "active_future_causal_scenario_count": int(
                len(active_causal_scenario_recommendations)
            ),
            "stale_future_recommendations": bool(
                not future_recommendations.empty and active_future_recommendations.empty
            ),
            "stale_future_scenarios": bool(
                not future_scenario_recommendations.empty
                and active_future_scenario_recommendations.empty
            ),
            "average_confidence_score": safe_float(
                active_recommendations["confidence_score"].mean()
            )
            if "confidence_score" in active_recommendations
            else None,
            "high_confidence_share": safe_float(
                (active_recommendations["confidence_level"] == "high").mean()
            )
            if "confidence_level" in active_recommendations
            else None,
            "high_uncertainty_share": safe_float(
                active_recommendations["decision_uncertainty_score"].gt(0.85).mean()
            )
            if "decision_uncertainty_score" in active_recommendations
            else None,
        },
        "pipeline_health": pipeline_health,
        "forecast_monitoring": {
            **forecast_monitoring,
            "stale": forecast_monitoring_stale,
        },
        "recommendation_drift": recommendation_drift,
        "marginal_ranking_shift": marginal_shift_metrics,
        "causal_product_gate": causal_product_gate,
        "causal_performance_monitoring": causal_monitoring,
        "operational_audit_readiness": operational_audit_readiness,
        "neighbor_emissions_readiness": neighbor_emissions_readiness,
        "recommendation_outcome_audit": outcome_audit_metrics,
        "filters": {
            "dates": filter_dates,
            "outcome_dates": outcome_dates,
            "scenarios": scenario_filters,
        },
        "recommendations": recommendation_rows,
        "scenario_recommendations": scenario_rows,
        "causal_recommendations": causal_rows,
        "causal_scenario_recommendations": causal_scenario_rows,
        "recommendation_outcomes": outcome_rows,
        "synthetic_evidence": summarize_synthetic_evidence(
            synthetic_demo_summary,
            synthetic_ground_truth,
            synthetic_constrained,
            synthetic_dml,
            synthetic_heterogeneity,
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(sanitize_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_PATH}")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file if it exists, otherwise return an empty frame."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def summarize_synthetic_evidence(
    summary: dict[str, Any],
    truth: dict[str, Any],
    constrained: dict[str, Any],
    dml: dict[str, Any],
    heterogeneity: pd.DataFrame,
) -> dict[str, Any]:
    """Build a compact, unmistakably simulated dashboard evidence contract."""
    available = bool(
        summary.get("status") == "ok"
        and constrained.get("status") == "synthetic_demo"
        and dml.get("status") == "synthetic_demo"
    )
    if not available:
        return {
            "available": False,
            "data_origin": "synthetic",
            "production_eligible": False,
        }
    constrained_by_horizon = {
        int(row["horizon_hours"]): row for row in constrained.get("horizons", [])
    }
    dml_by_horizon = {
        int(row["horizon_hours"]): row for row in dml.get("horizons", [])
    }
    horizons = []
    for horizon in sorted(set(constrained_by_horizon) | set(dml_by_horizon)):
        simple = constrained_by_horizon.get(horizon, {})
        flexible = dml_by_horizon.get(horizon, {})
        comparison = flexible.get("comparison", {})
        horizons.append(
            {
                "horizon_hours": horizon,
                "true_marginal_response_kgco2e_per_mwh": safe_float(
                    truth.get("true_mean_marginal_response_kgco2e_per_mwh")
                ),
                "constrained_marginal_response_kgco2e_per_mwh": safe_float(
                    simple.get("point_estimates", {}).get(
                        "mean_marginal_response_kgco2e_per_mwh"
                    )
                ),
                "dml_marginal_response_kgco2e_per_mwh": safe_float(
                    flexible.get("point_estimates", {}).get(
                        "orthogonal_mean_marginal_response_kgco2e_per_mwh"
                    )
                ),
                "comparison_status": comparison.get("status"),
                "recommended_action": comparison.get("recommended_action"),
                "effect_correlation": safe_float(comparison.get("effect_correlation")),
                "sign_disagreement_share": safe_float(
                    comparison.get("sign_disagreement_share")
                ),
            }
        )
    return {
        "available": True,
        "data_origin": "synthetic",
        "production_eligible": False,
        "disclosure": (
            "Simulated portfolio results for product and methodology demonstration. "
            "They are not verified operational impact or production causal evidence."
        ),
        "scope": truth.get("synthetic_scope"),
        "completed_decisions": int(truth.get("completed_decisions", 0)),
        "distinct_decision_days": int(truth.get("distinct_decision_days", 0)),
        "recommendation_adherence_share": safe_float(
            truth.get("recommendation_adherence_share")
        ),
        "mean_actual_energy_mwh": safe_float(truth.get("mean_actual_energy_mwh")),
        "horizons": horizons,
        "heterogeneity": prepare_records(heterogeneity),
    }


def filter_future_recommendations(
    frame: pd.DataFrame,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Keep only operational recommendation rows at or after the current UTC hour."""
    if frame.empty or "timestamp_utc" not in frame:
        return frame.iloc[0:0].copy()
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    current_hour = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    return frame.loc[timestamps >= current_hour].copy()


def build_active_future_recommendations(
    recommendations: pd.DataFrame,
    rankings: pd.DataFrame,
    now: pd.Timestamp | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return active top-N recommendations, refilling from future rankings when needed."""
    active = filter_future_recommendations(recommendations, now=now)
    if has_top_n_per_group(active, ["window", "model", "decision_group"], top_n):
        return active
    active_rankings = filter_future_recommendations(rankings, now=now)
    if active_rankings.empty:
        return active
    rebuilt = build_top_workload_recommendations(active_rankings, top_n=top_n)
    rebuilt = add_recommendation_confidence(rebuilt, active_rankings, top_n=top_n)
    return apply_confidence_calibration(
        rebuilt,
        load_confidence_calibration(CONFIDENCE_CALIBRATION_PATH),
    )


def build_active_future_scenario_recommendations(
    scenario_recommendations: pd.DataFrame,
    rankings: pd.DataFrame,
    now: pd.Timestamp | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return active scenario top-N rows, refilling from future rankings when needed."""
    active = filter_future_recommendations(scenario_recommendations, now=now)
    if has_top_n_per_group(active, ["scenario", "window", "model", "decision_group"], top_n):
        return active
    active_rankings = filter_future_recommendations(rankings, now=now)
    if active_rankings.empty:
        return active
    rebuilt, _ = build_scenario_rerankings(active_rankings, top_n=top_n)
    return apply_confidence_calibration(
        rebuilt,
        load_confidence_calibration(SCENARIO_CONFIDENCE_CALIBRATION_PATH),
    )


def build_active_future_causal_recommendations(
    recommendations: pd.DataFrame,
    marginal_rankings: pd.DataFrame,
    now: pd.Timestamp | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return active causal-adjusted top-N rows, preserving marginal proxy context."""
    active = filter_future_recommendations(recommendations, now=now)
    if has_top_n_per_group(active, ["window", "model", "decision_group"], top_n):
        return active
    active_rankings = filter_future_recommendations(marginal_rankings, now=now)
    if active_rankings.empty:
        return active
    return build_causal_adjusted_recommendations(active_rankings, top_n=top_n)


def build_active_future_causal_scenario_recommendations(
    scenario_recommendations: pd.DataFrame,
    marginal_rankings: pd.DataFrame,
    now: pd.Timestamp | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return active causal scenario top-N rows, refilling from marginal rankings when needed."""
    active = filter_future_recommendations(scenario_recommendations, now=now)
    if has_top_n_per_group(active, ["scenario", "window", "model", "decision_group"], top_n):
        return active
    active_rankings = filter_future_recommendations(marginal_rankings, now=now)
    if active_rankings.empty:
        return active
    rebuilt, _ = build_causal_adjusted_scenario_recommendations(active_rankings, top_n=top_n)
    return rebuilt


def add_current_reference_comparison(
    recommendations: pd.DataFrame,
    rankings: pd.DataFrame,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Add savings against the earliest active candidate at dashboard build time."""
    if recommendations.empty or rankings.empty:
        return recommendations
    group_columns = ["window", "model", "decision_group"]
    required_recommendation_columns = group_columns + [
        "predicted_avg_carbon_intensity_g_co2e_per_kwh",
        "predicted_avg_price_eur_mwh",
    ]
    required_ranking_columns = group_columns + [
        "timestamp_utc",
        "predicted_avg_carbon_intensity_g_co2e_per_kwh",
        "predicted_avg_price_eur_mwh",
    ]
    if not all(column in recommendations for column in required_recommendation_columns):
        return recommendations
    if not all(column in rankings for column in required_ranking_columns):
        return recommendations

    active_rankings = filter_future_recommendations(rankings, now=now)
    if active_rankings.empty:
        return recommendations
    reference = active_rankings.copy()
    reference["_timestamp"] = pd.to_datetime(
        reference["timestamp_utc"],
        utc=True,
        errors="coerce",
    )
    reference = (
        reference.dropna(subset=["_timestamp"])
        .sort_values(group_columns + ["_timestamp"])
        .groupby(group_columns, dropna=False)
        .head(1)
    )
    if reference.empty:
        return recommendations

    reference_columns = group_columns + [
        "timestamp_utc",
        "predicted_avg_carbon_intensity_g_co2e_per_kwh",
        "predicted_avg_price_eur_mwh",
    ]
    if "predicted_carbon_interval_half_width_g_co2e_per_kwh" in reference:
        reference_columns.append(
            "predicted_carbon_interval_half_width_g_co2e_per_kwh"
        )
    reference = reference[reference_columns].rename(
        columns={
            "timestamp_utc": "current_reference_start_utc",
            "predicted_avg_carbon_intensity_g_co2e_per_kwh": (
                "current_reference_carbon_intensity_g_co2e_per_kwh"
            ),
            "predicted_avg_price_eur_mwh": "current_reference_price_eur_mwh",
            "predicted_carbon_interval_half_width_g_co2e_per_kwh": (
                "current_reference_carbon_interval_half_width_g_co2e_per_kwh"
            ),
        }
    )
    output = recommendations.merge(reference, on=group_columns, how="left")
    output["carbon_savings_vs_current_reference_g_co2e_per_kwh"] = (
        output["current_reference_carbon_intensity_g_co2e_per_kwh"]
        - output["predicted_avg_carbon_intensity_g_co2e_per_kwh"]
    )
    output["cost_savings_vs_current_reference_eur_mwh"] = (
        output["current_reference_price_eur_mwh"] - output["predicted_avg_price_eur_mwh"]
    )
    output["avoided_emissions_point_kgco2e_per_mwh"] = output[
        "carbon_savings_vs_current_reference_g_co2e_per_kwh"
    ]
    candidate_width = pd.to_numeric(
        output.get("predicted_carbon_interval_half_width_g_co2e_per_kwh"),
        errors="coerce",
    )
    reference_width = pd.to_numeric(
        output.get("current_reference_carbon_interval_half_width_g_co2e_per_kwh"),
        errors="coerce",
    )
    if isinstance(candidate_width, pd.Series) and isinstance(reference_width, pd.Series):
        combined_width = candidate_width + reference_width
        output["avoided_emissions_ci80_lower_kgco2e_per_mwh"] = (
            output["avoided_emissions_point_kgco2e_per_mwh"] - combined_width
        )
        output["avoided_emissions_ci80_upper_kgco2e_per_mwh"] = (
            output["avoided_emissions_point_kgco2e_per_mwh"] + combined_width
        )
        output["avoided_emissions_interval_basis"] = (
            "conservative_difference_of_forecast_80pct_intervals"
        )
    return output


def has_top_n_per_group(frame: pd.DataFrame, group_columns: list[str], top_n: int) -> bool:
    """Return whether every visible group has at least top-N rows."""
    if frame.empty or not all(column in frame for column in group_columns):
        return False
    return bool((frame.groupby(group_columns, dropna=False).size() >= top_n).all())


def safe_unique(frame: pd.DataFrame, column: str) -> list[Any]:
    """Return sorted unique non-null values when a column exists."""
    if frame.empty or column not in frame:
        return []
    return sorted(frame[column].dropna().unique().tolist())


def prepare_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a frame to JSON records with stable null handling."""
    if frame.empty:
        return []
    cleaned = frame.replace({pd.NA: None})
    cleaned = cleaned.where(pd.notna(cleaned), None)
    return sanitize_json_value(cleaned.to_dict(orient="records"))


def prepare_outcome_audit_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the compact settled outcome rows needed by the dashboard."""
    if frame.empty:
        return frame
    columns = [
        "decision_group",
        "forecast_generated_at_utc",
        "window",
        "model",
        "recommendation_rank",
        "recommendation_status",
        "recommendation_basis",
        "timestamp_utc",
        "workload_end_utc",
        "duration_hours",
        "predicted_avg_price_eur_mwh",
        "predicted_avg_price_q10_eur_mwh",
        "predicted_avg_price_q50_eur_mwh",
        "predicted_avg_price_q90_eur_mwh",
        "actual_price_eur_mwh_observed",
        "price_error",
        "predicted_avg_carbon_intensity_g_co2e_per_kwh",
        "predicted_avg_carbon_intensity_q10_g_co2e_per_kwh",
        "predicted_avg_carbon_intensity_q50_g_co2e_per_kwh",
        "predicted_avg_carbon_intensity_q90_g_co2e_per_kwh",
        "actual_carbon_intensity_g_co2e_per_kwh_observed",
        "carbon_intensity_error",
        "predicted_consumption_mwh",
        "actual_consumption_mwh_observed",
        "consumption_error",
        "predicted_total_production_mwh",
        "actual_total_production_mwh_observed",
        "total_production_error",
        "actual_decision_rank_observed",
        "combined_regret_observed",
        "carbon_regret_g_co2e_per_kwh_observed",
        "is_actual_best_observed",
        "confidence_score",
        "confidence_level",
    ]
    available = [column for column in columns if column in frame]
    output = frame[available].copy()
    if "forecast_generated_at_utc" in output:
        output["forecast_generated_at_utc"] = output["forecast_generated_at_utc"].astype(str)
    return output


def sanitize_json_value(value: Any) -> Any:
    """Return a value that can be emitted as strict JSON."""
    if isinstance(value, dict):
        return {str(key): sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return sanitize_json_value(value.item())
        except (TypeError, ValueError):
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def enrich_scenario_recommendations(
    scenario_frame: pd.DataFrame,
    recommendation_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Add shared recommendation context to scenario reranking rows."""
    if scenario_frame.empty or recommendation_frame.empty:
        return scenario_frame
    join_columns = ["decision_group", "timestamp_utc"]
    if not all(column in scenario_frame for column in join_columns):
        return scenario_frame
    if not all(column in recommendation_frame for column in join_columns):
        return scenario_frame

    context_columns = [
        "candidate_count",
        "confidence_score",
        "confidence_level",
        "heuristic_confidence_score",
        "heuristic_confidence_level",
        "empirical_top_n_hit_rate",
        "expected_carbon_regret_g_co2e_per_kwh",
        "expected_cost_regret_eur_mwh",
    ]
    available_context_columns = [
        column
        for column in context_columns
        if column in recommendation_frame and column not in scenario_frame
    ]
    if not available_context_columns:
        return scenario_frame

    context = recommendation_frame[join_columns + available_context_columns].drop_duplicates(
        subset=join_columns
    )
    return scenario_frame.merge(context, on=join_columns, how="left")


def normalize_recommendation_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill optional recommendation fields expected by the dashboard."""
    if frame.empty:
        return frame
    output = frame.copy()
    if "recommendation_status" not in output:
        output["recommendation_status"] = "recommended"
    output["recommendation_status"] = output["recommendation_status"].fillna("recommended")
    if "suppressed_by_uncertainty_guard" not in output:
        output["suppressed_by_uncertainty_guard"] = False
    output["suppressed_by_uncertainty_guard"] = output[
        "suppressed_by_uncertainty_guard"
    ].fillna(False)
    if "decision_uncertainty_score" not in output:
        output["decision_uncertainty_score"] = None
    rank_group_columns = [
        column
        for column in ["scenario", "window", "model", "decision_group"]
        if column in output
    ]
    if "recommendation_rank" in output and rank_group_columns:
        output = output.sort_values(
            rank_group_columns + ["recommendation_rank", "timestamp_utc"],
            na_position="last",
        ).copy()
        output["recommendation_rank"] = (
            output.groupby(rank_group_columns, dropna=False).cumcount() + 1
        )
    return output


def apply_causal_product_safety(
    frame: pd.DataFrame,
    gate: dict[str, Any],
) -> pd.DataFrame:
    """Suppress unsafe causal rows and attach their current evidence tier."""
    if frame.empty:
        return frame
    if not gate.get("recommendations_allowed", False):
        return frame.iloc[0:0].copy()
    output = frame.copy()
    safe = pd.Series(True, index=output.index)
    if "suppressed_by_uncertainty_guard" in output:
        safe &= ~output["suppressed_by_uncertainty_guard"].fillna(False).astype(bool)
    if "is_low_uncertainty_candidate" in output:
        safe &= output["is_low_uncertainty_candidate"].fillna(False).astype(bool)
    if "recommendation_status" in output:
        safe &= output["recommendation_status"].ne("no_low_risk_recommendation_available")
    output = output.loc[safe].copy()
    output["causal_evidence_tier"] = gate.get("evidence_tier", "marginal_proxy_mvp")
    output["causal_evidence_label"] = gate.get("basis_label", "Causal-adjusted MVP")
    output["causal_claim_promoted"] = bool(gate.get("promoted", False))
    return normalize_recommendation_fields(output)


def safe_float(value: float) -> float | None:
    """Return a rounded JSON-safe float."""
    if pd.isna(value):
        return None
    return round(float(value), 4)


def summarize_pipeline_health(report: dict[str, Any]) -> dict[str, Any]:
    """Return the compact health summary shown in the dashboard."""
    sources = report.get("sources")
    sources = sources if isinstance(sources, dict) else {}
    latest_timestamps = [
        source.get("max_timestamp_utc")
        for source in sources.values()
        if isinstance(source, dict) and source.get("max_timestamp_utc")
    ]
    critical_issues = [
        f"{source_name}:{issue}"
        for source_name, source in sources.items()
        if isinstance(source, dict)
        for issue in source.get("critical_issues", [])
    ]
    for section_name in ("dashboard", "future_exogenous"):
        section = report.get(section_name)
        if isinstance(section, dict):
            critical_issues.extend(
                f"{section_name}:{issue}"
                for issue in section.get("critical_issues", [])
            )
    return {
        "mode": report.get("mode", "local"),
        "status": report.get("status"),
        "generated_at_utc": report.get("generated_at_utc"),
        "critical_issue_count": report.get("critical_issue_count", 0),
        "critical_issues": critical_issues,
        "warning_count": report.get("warning_count", 0),
        "latest_data_timestamp_utc": max(latest_timestamps) if latest_timestamps else None,
    }


def summarize_forecast_monitoring(report: dict[str, Any], stale: bool = False) -> dict[str, Any]:
    """Return compact monitoring fields for dashboard status."""
    operational = report.get("operational_settled")
    operational = operational if isinstance(operational, dict) else {}
    generation = report.get("source_prediction_drift")
    generation = generation if isinstance(generation, dict) else {}
    return {
        "status": "stale" if stale else report.get("status", "unknown"),
        "generated_at_utc": report.get("generated_at_utc"),
        "retraining_recommended": bool(report.get("retraining_recommended", False)) and not stale,
        "stale": stale,
        "reason_count": len(report.get("reasons") or []),
        "warning_count": len(report.get("warnings") or []),
        "latest_actual_timestamp_utc": report.get("latest_actual_timestamp_utc"),
        "champion_model": report.get("champion_model"),
        "quantile_quality": {
            "price_coverage_80": safe_float(operational.get("price_interval_coverage_80")),
            "price_mean_width_80": safe_float(
                operational.get("price_mean_interval_width_80")
            ),
            "price_mean_pinball_loss": safe_float(
                operational.get("price_mean_pinball_loss")
            ),
            "carbon_coverage_80": safe_float(
                operational.get("carbon_intensity_interval_coverage_80")
            ),
            "carbon_mean_width_80": safe_float(
                operational.get("carbon_intensity_mean_interval_width_80")
            ),
            "carbon_mean_pinball_loss": safe_float(
                operational.get("carbon_intensity_mean_pinball_loss")
            ),
            "generation_coverage_80": safe_float(
                generation.get("generation_interval_coverage_80")
            ),
            "generation_mean_width_80": safe_float(
                generation.get("generation_mean_interval_width_80")
            ),
            "generation_mean_pinball_loss": safe_float(
                generation.get("generation_mean_pinball_loss")
            ),
        },
    }


def summarize_marginal_shift_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Return compact causal-adjusted MVP metrics for the dashboard."""
    future = report.get("future", report) if isinstance(report, dict) else {}
    future = future if isinstance(future, dict) else {}
    aggregate = future.get("aggregate")
    aggregate = aggregate if isinstance(aggregate, dict) else {}
    quality_guard = future.get("quality_guard")
    quality_guard = quality_guard if isinstance(quality_guard, dict) else {}
    return {
        "method": future.get("method"),
        "quality_status": quality_guard.get("status", "unknown"),
        "warnings": quality_guard.get("warnings", []),
        "top_1_change_share": safe_float(aggregate.get("top_1_change_share")),
        "mean_top_5_overlap_share": safe_float(aggregate.get("mean_top_5_overlap_share")),
        "mean_absolute_rank_shift": safe_float(aggregate.get("mean_absolute_rank_shift")),
        "mean_causal_adjustment_coverage": safe_float(
            aggregate.get("mean_causal_adjustment_coverage")
        ),
        "mean_top_1_regret_delta": safe_float(aggregate.get("mean_top_1_regret_delta")),
    }


def summarize_operational_audit_readiness(report: dict[str, Any]) -> dict[str, Any]:
    """Return compact current-month audit readiness details."""
    return {
        "status": report.get("status", "unknown"),
        "latest_actual_timestamp_utc": report.get("latest_actual_timestamp_utc"),
        "current_month_actual_rows": int(report.get("current_month_actual_rows", 0) or 0),
        "current_month_recommendation_rows": int(
            report.get("current_month_recommendation_rows", 0) or 0
        ),
        "settled_current_month_recommendation_rows": int(
            report.get("settled_current_month_recommendation_rows", 0) or 0
        ),
        "reasons": report.get("reasons", []),
        "warnings": report.get("warnings", []),
        "checks": report.get("checks", {}),
    }


def summarize_outcome_audit_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Return compact settled recommendation audit metrics for the dashboard."""
    return {
        "available": bool(report.get("available", False)),
        "reason": report.get("reason"),
        "rows": int(report.get("rows", 0) or 0),
        "decision_groups": int(report.get("decision_groups", 0) or 0),
        "latest_actual_timestamp_utc": report.get("latest_actual_timestamp_utc"),
        "top_1_hit_rate": safe_float(report.get("top_1_hit_rate")),
        "top_5_hit_rate": safe_float(report.get("top_5_hit_rate")),
        "mean_actual_rank_of_top_1": safe_float(report.get("mean_actual_rank_of_top_1")),
        "mean_combined_regret": safe_float(report.get("mean_combined_regret")),
        "mean_carbon_regret_g_co2e_per_kwh": safe_float(
            report.get("mean_carbon_regret_g_co2e_per_kwh")
        ),
        "price_mae_eur_mwh": safe_float(report.get("price_mae_eur_mwh")),
        "carbon_intensity_mae_g_co2e_per_kwh": safe_float(
            report.get("carbon_intensity_mae_g_co2e_per_kwh")
        ),
        "consumption_mae_mwh": safe_float(report.get("consumption_mae_mwh")),
        "total_production_mae_mwh": safe_float(report.get("total_production_mae_mwh")),
    }


def is_forecast_monitoring_stale(path: Path) -> bool:
    """Return whether monitoring output is older than model-quality inputs."""
    if not path.exists():
        return False
    watched_paths = [
        ROOT / "reports/metrics/champion_model_selection.json",
        ROOT / "reports/metrics/ranking_specific_metrics.json",
        ROOT / "reports/metrics/carbon_forecast_metrics.json",
        ROOT / "reports/rankings/workload_decision_rankings.csv",
    ]
    monitor_mtime = path.stat().st_mtime
    return any(
        watched_path.exists() and watched_path.stat().st_mtime > monitor_mtime
        for watched_path in watched_paths
    )


if __name__ == "__main__":
    main()
