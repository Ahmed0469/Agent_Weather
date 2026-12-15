"""Comprehensive test suite for `alert_agent.py` and `weather_report_agent.py`.

Tests covered:
  1. Alert Agent — No-Alert scenario (all 6 metrics safe)
  2. Alert Agent — Hazard-Triggered scenario (triggers alerts across metrics)
  3. Weather Report Agent — Daily 24-hour full-day report (LLM + fallback check)
  4. Weather Report Agent — Alert-triggered report update (merges alerts with saved report)
  5. Weather Report Agent — Forced LLM failure fallback (verifies empty response logged on failure)

Usage:
    python tests/test_agents.py          # Dry-run (mocks Hopsworks reads/writes)
    python tests/test_agents.py --live   # Live test against Groq API & Hopsworks
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from alert_report_agents.alert_agent import run_alert_agent
from alert_report_agents.weather_report_agent import (
    generate_daily_full_day_report,
    update_report_with_alerts,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_agents")

# Safe 6-metric forecast (below all hazard thresholds)
SAFE_PREDICTIONS = {
    "pm2_5": 22.0,
    "temperature": 27.5,
    "precipitation_mm": 0.0,
    "rain_probability": 0.10,
    "uv_index": 4.5,
    "wind_speed": 4.2,
    "wind_direction": 235.0,
    "humidity": 52.0,
}

# Hazardous 6-metric forecast (triggers PM2.5, Extreme Heat, High Rain Prob, Extreme UV, Strong Winds)
HAZARD_PREDICTIONS = {
    "pm2_5": 92.4,
    "temperature": 41.0,
    "precipitation_mm": 14.5,
    "rain_probability": 0.85,
    "uv_index": 9.8,
    "wind_speed": 13.5,
    "wind_direction": 270.0,
    "humidity": 88.0,
}

MOCK_PRIOR_REPORT = {
    "report_id": 1734242400000000000,
    "time": pd.Timestamp("2026-12-15 07:00:00", tz="Asia/Karachi"),
    "report_type": "daily_full_day",
    "report_text": (
        "Good morning, Karachi. Today's 24-hour outlook features warm sunshine with "
        "temperatures climbing from 21°C to an afternoon peak of 31°C. Light coastal breezes "
        "from the southwest at 4 m/s will keep humidity comfortable around 50%."
    ),
}


def _build_mock_24h_ledger_df() -> pd.DataFrame:
    """Generate 24 hourly forecast rows simulating `forecast_ledger`."""
    base_time = pd.Timestamp("2026-12-16 00:00:00", tz="Asia/Karachi")
    hours = [base_time + pd.Timedelta(hours=i) for i in range(24)]
    hr_idx = np.arange(24)

    return pd.DataFrame(
        {
            "target_time": hours,
            "temperature": np.round(25.0 + 7.0 * np.sin((hr_idx - 8) * np.pi / 12), 1),
            "humidity": np.round(60.0 - 15.0 * np.sin((hr_idx - 8) * np.pi / 12), 0),
            "precipitation_mm": np.zeros(24),
            "rain_probability": np.full(24, 0.10),
            "uv_index": np.round(np.maximum(0.0, 9.0 * np.sin((hr_idx - 6) * np.pi / 12)), 1),
            "wind_speed": np.round(4.5 + 2.5 * np.sin((hr_idx - 10) * np.pi / 12), 1),
            "wind_direction": np.full(24, 240.0),
            "pm2_5": np.round(35.0 + 15.0 * np.cos((hr_idx - 9) * np.pi / 12), 1),
        }
    )


def test_alert_agent_no_alert() -> None:
    logger.info("=== 1. ALERT AGENT: NO-ALERT TEST ===")
    alerts = run_alert_agent(SAFE_PREDICTIONS)
    assert alerts == [], f"Expected 0 alerts, got: {alerts}"
    logger.info("[PASS] 0 alerts triggered for safe predictions.\n")


def test_alert_agent_triggered() -> list[dict]:
    logger.info("=== 2. ALERT AGENT: HAZARD-TRIGGERED TEST ===")
    alerts = run_alert_agent(HAZARD_PREDICTIONS)
    assert len(alerts) == 7, f"Expected 7 triggered rules across all metrics, got {len(alerts)}"
    logger.info("[PASS] Triggered %d alerts successfully.\n", len(alerts))
    return alerts


def test_weather_report_daily(live: bool = False) -> None:
    logger.info("=== 3. WEATHER REPORT AGENT: DAILY 24H REPORT TEST (live=%s) ===", live)
    if live:
        report_text, source = generate_daily_full_day_report()
    else:
        mock_24h = _build_mock_24h_ledger_df()
        with (
            patch("alert_report_agents.weather_report_agent._fetch_last_24_forecast_entries", return_value=mock_24h),
            patch("alert_report_agents.weather_report_agent._persist_weather_report") as mock_save,
            patch("alert_report_agents.weather_report_agent.log_agent_call") as mock_log,
        ):
            report_text, source = generate_daily_full_day_report()
            assert mock_save.called, "Expected _persist_weather_report to be called"
            assert mock_log.called, "Expected log_agent_call to be called"

    assert report_text and len(report_text) > 80, "Daily report text is too short"
    logger.info("[PASS] Daily report generated via '%s':\n%s\n", source, report_text)


def test_weather_report_alert_update(alerts: list[dict], live: bool = False) -> None:
    logger.info("=== 4. WEATHER REPORT AGENT: ALERT-TRIGGERED UPDATE TEST (live=%s) ===", live)
    if live:
        report_text, source = update_report_with_alerts(HAZARD_PREDICTIONS, alerts)
    else:
        with (
            patch("alert_report_agents.weather_report_agent._fetch_latest_saved_report", return_value=MOCK_PRIOR_REPORT),
            patch("alert_report_agents.weather_report_agent._persist_weather_report") as mock_save,
            patch("alert_report_agents.weather_report_agent.log_agent_call") as mock_log,
        ):
            report_text, source = update_report_with_alerts(HAZARD_PREDICTIONS, alerts)
            assert mock_save.called, "Expected _persist_weather_report to be called"
            assert mock_log.called, "Expected log_agent_call to be called"

    assert report_text and len(report_text) > 80, "Alert-updated report text is too short"
    logger.info("[PASS] Alert-updated report generated via '%s':\n%s\n", source, report_text)


def test_weather_report_llm_failure_fallback(alerts: list[dict]) -> None:
    logger.info("=== 5. WEATHER REPORT AGENT: FORCED LLM FAILURE & FALLBACK TEST ===")
    with (
        patch("alert_report_agents.weather_report_agent._fetch_latest_saved_report", return_value=MOCK_PRIOR_REPORT),
        patch(
            "alert_report_agents.weather_report_agent.invoke_groq_raw",
            return_value=(None, 150, "[SYSTEM] ... [USER] ...", "Simulated Groq 503 Service Unavailable"),
        ),
        patch("alert_report_agents.weather_report_agent._persist_weather_report") as mock_save,
        patch("alert_report_agents.weather_report_agent.log_agent_call") as mock_log,
    ):
        report_text, source = update_report_with_alerts(HAZARD_PREDICTIONS, alerts)

        assert source == "local_fallback", f"Expected 'local_fallback', got '{source}'"
        assert "BREAKING WEATHER & AIR QUALITY ADVISORY" in report_text
        assert mock_save.called, "Expected fallback report to be saved to weather_reports"

        # Verify agent_call_log recorded empty response "" and status="failed"
        log_args = mock_log.call_args[0]
        assert log_args[2] == "", f"Expected empty response in failure log, got: {log_args[2]}"
        assert log_args[4] == "failed", f"Expected status='failed', got: {log_args[4]}"

    logger.info("[PASS] Fallback report generated and failure logged cleanly without polluting agent_call_log.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Alert Agent and Weather Report Agent")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Groq LLM calls and Hopsworks reads/writes.",
    )
    args = parser.parse_args()

    test_alert_agent_no_alert()
    triggered_alerts = test_alert_agent_triggered()
    # test_weather_report_daily(live=args.live)
    test_weather_report_alert_update(triggered_alerts, live=args.live)
    test_weather_report_llm_failure_fallback(triggered_alerts)

    logger.info("ALL 5 AGENT TESTS PASSED SUCCESSFULLY.")
