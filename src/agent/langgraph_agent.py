"""LangGraph pipeline connecting hourly data ingestion, Forecast Agent, Alert Agent,
conditional Alert-Triggered Weather Report Agent, Drift Detection, and Retraining.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional, TypedDict
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv()

from inference_pipeline.inference import run_inference
from drift_detection.drift_detection import main as run_drift_detection
from feature_pipeline.feature_pipeline import KARACHI_TZ, run_ingestion
from alert_report_agents.alert_agent import run_alert_agent
from alert_report_agents.weather_report_agent import update_report_with_alerts

logger = logging.getLogger("agent_graph")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

MAX_DATA_STALENESS_HOURS = 3


class WeatherAgentState(TypedDict, total=False):
    ingestion_ok: bool
    ingested_timestamp: Optional[str]
    ingestion_error: Optional[str]

    forecast_ok: bool
    forecast_time: Optional[str]
    predictions: Optional[dict[str, float]]
    forecast_error: Optional[str]

    alerts: Optional[list[dict]]
    alert_ok: bool
    alert_error: Optional[str]

    weather_report: Optional[str]
    report_source: Optional[str]
    report_ok: bool
    report_error: Optional[str]

    drift_ok: bool
    drift_summary: Optional[dict[str, bool | int]]
    drift_error: Optional[str]
    retraining_ok: bool
    retraining_error: Optional[str]


def ingestion_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.info("[Node: ingest] Starting hourly data ingestion...")
    try:
        features_df = run_ingestion()

        if features_df is None or features_df.empty or "timestamp" not in features_df.columns:
            raise ValueError("Ingestion returned an empty DataFrame or missing 'timestamp' column")

        ingested_ts = pd.to_datetime(features_df["timestamp"].iloc[-1])
        tz_khi = KARACHI_TZ if KARACHI_TZ is not None else ZoneInfo("Asia/Karachi")
        ts_khi = (
            ingested_ts.tz_localize(tz_khi)
            if ingested_ts.tzinfo is None
            else ingested_ts.tz_convert(tz_khi)
        )
        now_khi = pd.Timestamp.now(tz=tz_khi)
        age_hours = (now_khi - ts_khi).total_seconds() / 3600.0

        if age_hours > MAX_DATA_STALENESS_HOURS:
            msg = (
                f"Ingested timestamp {ts_khi} is stale ({age_hours:.1f}h old > "
                f"{MAX_DATA_STALENESS_HOURS}h limit)"
            )
            logger.error("[Node: ingest] Guard triggered: %s", msg)
            return {
                "ingestion_ok": False,
                "ingested_timestamp": str(ts_khi),
                "ingestion_error": msg,
            }

        logger.info("[Node: ingest] Completed successfully for %s.", ts_khi)
        return {
            "ingestion_ok": True,
            "ingested_timestamp": str(ts_khi),
            "ingestion_error": None,
        }
    except Exception as exc:
        logger.exception("[Node: ingest] Failed: %s", exc)
        return {"ingestion_ok": False, "ingestion_error": str(exc)}


def route_after_ingestion(state: WeatherAgentState) -> str:
    if state.get("ingestion_ok"):
        return "forecast"
    logger.warning("[Guard] Skipping Forecast node because ingestion failed: %s", state.get("ingestion_error"))
    return END


def forecast_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.info("[Node: forecast] Starting 24-hour-ahead forecast...")
    try:
        predictions, forecast_time = run_inference()

        if not predictions or any(v is None or not pd.notna(v) for v in predictions.values()):
            raise ValueError(f"Invalid or NaN predictions produced: {predictions}")

        logger.info(
            "[Node: forecast] Completed for target time %s: %s",
            forecast_time,
            {k: round(v, 4) for k, v in predictions.items()},
        )
        return {
            "forecast_ok": True,
            "forecast_time": str(forecast_time),
            "predictions": predictions,
            "forecast_error": None,
        }
    except Exception as exc:
        logger.exception("[Node: forecast] Failed: %s", exc)
        return {"forecast_ok": False, "forecast_error": str(exc)}


def route_after_forecast(state: WeatherAgentState) -> str:
    if state.get("forecast_ok"):
        return "alert"
    logger.warning("[Guard] Skipping Alert node because inference failed")
    return END


def alert_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.info("[Node: alert] Running Alert Agent...")
    try:
        alerts = run_alert_agent(state.get("predictions") or {})
        logger.info("[Node: alert] Completed with %d active alert(s).", len(alerts))
        return {"alerts": alerts, "alert_ok": True, "alert_error": None}
    except Exception as exc:
        logger.exception("[Node: alert] Failed: %s", exc)
        return {"alert_ok": False, "alert_error": str(exc)}


def route_after_alert(state: WeatherAgentState) -> str:
    """Route to Weather Report Agent when alerts are active (to check for new/changed hazards)
    or when alerts just cleared (to publish an all-clear update).
    """
    if not state.get("alert_ok"):
        logger.warning("[Router] Alert node failed; skipping report update and proceeding to drift.")
        return "drift"

    alerts = state.get("alerts") or []
    if len(alerts) > 0:
        logger.info("[Router] %d alert(s) active -> checking Weather Report Agent for state change.", len(alerts))
        return "report"

    # Check if previous saved report had active alerts (Unhealthy -> Healthy transition)
    from alert_report_agents.weather_report_agent import _fetch_latest_saved_report
    prior = _fetch_latest_saved_report()
    if prior and int(prior.get("alert_count") or 0) > 0:
        logger.info("[Router] Alerts cleared (Unhealthy -> Healthy) -> routing to Weather Report Agent.")
        return "report"

    logger.info("[Router] 0 alerts active and prior state healthy -> skipping Weather Report Agent.")
    return "drift"



def report_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.info("[Node: report] Running Alert-Triggered Weather Report Agent...")
    try:
        report, source = update_report_with_alerts(
            state.get("predictions") or {},
            state.get("alerts") or [],
        )
        logger.info("[Node: report] Completed alert-integrated report via '%s'.", source)
        return {
            "weather_report": report,
            "report_source": source,
            "report_ok": True,
            "report_error": None,
        }
    except Exception as exc:
        logger.exception("[Node: report] Failed: %s", exc)
        return {"report_ok": False, "report_error": str(exc)}


def drift_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.info("[Node: drift] Checking drift after forecast for %s...", state.get("forecast_time"))
    try:
        summary = run_drift_detection()
        logger.info("[Node: drift] Completed: %s", summary)
        return {"drift_ok": True, "drift_summary": summary, "drift_error": None}
    except Exception as exc:
        logger.exception("[Node: drift] Failed: %s", exc)
        return {"drift_ok": False, "drift_error": str(exc)}


def retraining_node(state: WeatherAgentState) -> WeatherAgentState:
    logger.warning("[Node: retrain] Drift detected (%s); starting model training...", state.get("drift_summary"))
    try:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "src" / "model_training" / "train_models.py")],
            cwd=REPO_ROOT,
            check=True,
        )
        logger.info("[Node: retrain] Model retraining completed successfully.")
        return {"retraining_ok": True, "retraining_error": None}
    except Exception as exc:
        logger.exception("[Node: retrain] Failed: %s", exc)
        return {"retraining_ok": False, "retraining_error": str(exc)}


def route_after_drift(state: WeatherAgentState) -> str:
    summary = state.get("drift_summary") or {}
    if state.get("drift_ok") and summary.get("drift_detected"):
        return "retrain"
    logger.info("[Guard] No retraining required (drift_detected=%s).", summary.get("drift_detected"))
    return END


def build_graph():
    workflow = StateGraph(WeatherAgentState)

    workflow.add_node("ingest", ingestion_node)
    workflow.add_node("forecast", forecast_node)
    workflow.add_node("alert", alert_node)
    workflow.add_node("report", report_node)
    workflow.add_node("drift", drift_node)
    workflow.add_node("retrain", retraining_node)

    workflow.set_entry_point("ingest")
    workflow.add_conditional_edges("ingest", route_after_ingestion, {"forecast": "forecast", END: END})
    workflow.add_conditional_edges("forecast", route_after_forecast, {"alert": "alert", END: END})
    workflow.add_conditional_edges("alert", route_after_alert, {"report": "report", "drift": "drift"})
    workflow.add_edge("report", "drift")
    workflow.add_conditional_edges("drift", route_after_drift, {"retrain": "retrain", END: END})
    workflow.add_edge("retrain", END)

    return workflow.compile()


def run_pipeline() -> WeatherAgentState:
    app = build_graph()
    final_state = app.invoke({"report_ok": True})

    drift_summary = final_state.get("drift_summary") or {}
    retraining_failed = drift_summary.get("drift_detected") and not final_state.get("retraining_ok")
    if (
        not final_state.get("ingestion_ok")
        or not final_state.get("forecast_ok")
        or not final_state.get("alert_ok")
        or not final_state.get("report_ok")
        or (final_state.get("forecast_ok") and not final_state.get("drift_ok"))
        or retraining_failed
    ):
        raise RuntimeError(
            f"Pipeline finished with errors — "
            f"ingestion_error={final_state.get('ingestion_error')}, "
            f"forecast_error={final_state.get('forecast_error')}, "
            f"alert_error={final_state.get('alert_error')}, "
            f"report_error={final_state.get('report_error')}, "
            f"drift_error={final_state.get('drift_error')}, "
            f"retraining_error={final_state.get('retraining_error')}"
        )
    return final_state


if __name__ == "__main__":
    run_pipeline()
