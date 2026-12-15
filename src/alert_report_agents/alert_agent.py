"""Dedicated Alert Agent: pure deterministic rule engine evaluating 6-metric hazard
thresholds and returning structured alert records to the LangGraph state.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("alert_agent")

HAZARD_RULES = [
    {
        "metric": "pm2_5",
        "label": "Unhealthy Air Quality (PM2.5)",
        "unit": "µg/m³",
        "op": ">=",
        "threshold": 55.5,
        "severity": "HIGH",
        "description": "Elevated fine particulate pollution (PM2.5) reaching unhealthy levels (US AQI > 150)",
    },
    {
        "metric": "temperature",
        "label": "Extreme Heat",
        "unit": "°C",
        "op": ">=",
        "threshold": 38.0,
        "severity": "HIGH",
        "description": "Intense daytime heat pushing temperatures into dangerous territory",
    },
    {
        "metric": "temperature",
        "label": "Cold Wave",
        "unit": "°C",
        "op": "<=",
        "threshold": 10.0,
        "severity": "MODERATE",
        "description": "Unusually chilly temperatures dipping across Karachi",
    },
    {
        "metric": "precipitation_mm",
        "label": "Heavy Rainfall",
        "unit": "mm",
        "op": ">=",
        "threshold": 10.0,
        "severity": "HIGH",
        "description": "Heavy downpours capable of triggering localized street waterlogging",
    },
    {
        "metric": "rain_probability",
        "label": "High Rain Probability",
        "unit": "%",
        "op": ">=",
        "threshold": 0.70,
        "severity": "MODERATE",
        "description": "Strong likelihood of passing showers across the city",
    },
    {
        "metric": "uv_index",
        "label": "Extreme UV Radiation",
        "unit": "UVI",
        "op": ">=",
        "threshold": 8.0,
        "severity": "HIGH",
        "description": "Very high to extreme solar ultraviolet radiation",
    },
    {
        "metric": "wind_speed",
        "label": "Strong Gusty Winds",
        "unit": "m/s",
        "op": ">=",
        "threshold": 11.0,
        "severity": "MODERATE",
        "description": "Brisk, gusty winds stirring up airborne dust and loose debris",
    },
    {
        "metric": "humidity",
        "label": "Oppressive High Humidity",
        "unit": "%",
        "op": ">=",
        "threshold": 85.0,
        "severity": "MODERATE",
        "description": "Heavy, moisture-laden air reducing natural cooling",
    },
]


def run_alert_agent(predictions: dict[str, float]) -> list[dict[str, Any]]:
    """Evaluate fixed hazard rules across all 6 metrics and return triggered alerts."""
    logger.info("[Alert Agent] Starting rule evaluation on predictions: %s", predictions)
    if not predictions:
        logger.warning("[Alert Agent] Empty predictions dictionary received; skipping.")
        return []

    triggered: list[dict[str, Any]] = []
    for rule in HAZARD_RULES:
        metric = rule["metric"]
        if metric not in predictions or predictions[metric] is None:
            logger.debug("[Alert Agent] Metric '%s' missing from predictions; skipping rule.", metric)
            continue

        val = float(predictions[metric])
        thresh = float(rule["threshold"])
        is_hit = (val >= thresh) if rule["op"] == ">=" else (val <= thresh)

        if metric == "rain_probability":
            forecast_disp = f"{val * 100:.0f}%"
            thresh_disp = f"{thresh * 100:.0f}%"
        else:
            forecast_disp = f"{val:.1f} {rule['unit']}"
            thresh_disp = f"{thresh:.1f} {rule['unit']}"

        if is_hit:
            logger.warning(
                "[Alert Agent] HAZARD TRIGGERED -> %s (%s): forecast=%s %s threshold=%s",
                rule["label"],
                rule["severity"],
                forecast_disp,
                rule["op"],
                thresh_disp,
            )
            triggered.append(
                {
                    "metric": metric,
                    "label": rule["label"],
                    "severity": rule["severity"],
                    "description": rule["description"],
                    "forecast_value": round(val, 4),
                    "threshold_value": thresh,
                    "forecast_display": forecast_disp,
                    "threshold_display": thresh_disp,
                }
            )
        else:
            logger.debug(
                "[Alert Agent] Safe -> %s: forecast=%s (threshold %s %s)",
                rule["label"],
                forecast_disp,
                rule["op"],
                thresh_disp,
            )

    if not triggered:
        logger.info("[Alert Agent] All metrics within safe thresholds; 0 alerts triggered.")
        return []

    logger.info(
        "[Alert Agent] Returning %d triggered alert(s):\n%s",
        len(triggered),
        json.dumps(triggered, indent=2),
    )
    return triggered
