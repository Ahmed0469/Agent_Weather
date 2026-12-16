"""Dedicated Alert Agent: pure deterministic rule engine evaluating 6-metric hazard
thresholds and returning structured alert records (with pre-written advisories for
the general public, sensitive groups, and outdoor workers) to the LangGraph state.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("alert_agent")

# Ordered from highest severity to lowest per metric so only the highest
# breached tier triggers for metrics with multi-tier thresholds (pm2_5, wind_speed).
HAZARD_RULES = [
    {
        "metric": "pm2_5",
        "label": "Unhealthy Air Quality (PM2.5)",
        "unit": "µg/m³",
        "op": ">=",
        "threshold": 55.5,
        "severity": "HIGH",
        "description": "Elevated fine particulate pollution (PM2.5) reaching unhealthy levels (US AQI > 150)",
        "advisories": {
            "general_public": "Avoid prolonged outdoor exertion, keep doors and windows closed, and wear an N95/KN95 mask near heavy traffic corridors.",
            "sensitive_groups": "Children, older adults, and individuals with asthma or heart/lung conditions should remain indoors and keep rescue inhalers accessible.",
            "outdoor_workers": "Wear fitted N95 respirators during shifts, rotate high-exertion tasks, and take regular indoor recovery breaks.",
        },
    },
    {
        "metric": "pm2_5",
        "label": "Unhealthy Air Quality for Sensitive Groups (PM2.5)",
        "unit": "µg/m³",
        "op": ">=",
        "threshold": 35.5,
        "severity": "MODERATE",
        "description": "Moderate-to-elevated fine particulate pollution (PM2.5) affecting sensitive groups (US AQI 101–150)",
        "advisories": {
            "general_public": "Limit prolonged vigorous outdoor workouts near congested roads and monitor air quality updates.",
            "sensitive_groups": "People with respiratory or cardiovascular conditions, children, and seniors should reduce prolonged outdoor activity.",
            "outdoor_workers": "Use protective masks in dusty or high-traffic zones and pace strenuous outdoor labor.",
        },
    },
    {
        "metric": "temperature",
        "label": "Extreme Heat",
        "unit": "°C",
        "op": ">=",
        "threshold": 38.0,
        "severity": "HIGH",
        "description": "Intense daytime heat pushing temperatures into dangerous territory",
        "advisories": {
            "general_public": "Stay hydrated, avoid direct sun between 11:00 AM and 4:00 PM, and wear lightweight, loose cotton clothing.",
            "sensitive_groups": "Infants, elderly residents, and people with chronic illnesses should stay in cool, ventilated spaces and watch for heat exhaustion.",
            "outdoor_workers": "Enforce mandatory shaded rest breaks every 30–45 minutes, drink electrolyte fluids frequently, and avoid solo peak-sun work.",
        },
    },
    {
        "metric": "temperature",
        "label": "Cold Wave",
        "unit": "°C",
        "op": "<=",
        "threshold": 10.0,
        "severity": "MODERATE",
        "description": "Unusually chilly temperatures dipping across Karachi",
        "advisories": {
            "general_public": "Dress in warm layers during late night and early morning hours, especially when riding motorcycles.",
            "sensitive_groups": "Elderly individuals, infants, and those with respiratory or joint conditions should stay warmly insulated indoors overnight.",
            "outdoor_workers": "Wear wind-resistant warm layers and gloves during early-morning and night shifts.",
        },
    },
    {
        "metric": "precipitation_mm",
        "label": "Heavy Rainfall",
        "unit": "mm",
        "op": ">=",
        "threshold": 10.0,
        "severity": "HIGH",
        "description": "Heavy downpours capable of triggering localized street waterlogging",
        "advisories": {
            "general_public": "Avoid unnecessary travel through low-lying underpasses, stay clear of downed power lines, and allow extra commute time.",
            "sensitive_groups": "Remain indoors during active downpours and ensure emergency medications and backup lighting are ready.",
            "outdoor_workers": "Suspend open-air electrical, scaffolding, and roadside operations until heavy rain and waterlogging subside.",
        },
    },
    {
        "metric": "rain_probability",
        "label": "High Rain Probability",
        "unit": "%",
        "op": ">=",
        "threshold": 0.70,
        "severity": "MODERATE",
        "description": "Strong likelihood of passing showers across the city",
        "advisories": {
            "general_public": "Carry rain gear, expect slick roads, and drive cautiously with increased braking distance.",
            "sensitive_groups": "Plan essential errands ahead of shower windows to avoid wet, slippery walkways.",
            "outdoor_workers": "Keep waterproof gear on hand and secure moisture-sensitive equipment and materials.",
        },
    },
    {
        "metric": "uv_index",
        "label": "Very High UV Radiation",
        "unit": "UVI",
        "op": ">=",
        "threshold": 8.0,
        "severity": "HIGH",
        "description": "Very high to extreme solar ultraviolet radiation across daytime hours",
        "advisories": {
            "general_public": "Apply broad-spectrum SPF 30+ sunscreen, wear UV-blocking sunglasses, and seek shade during midday hours.",
            "sensitive_groups": "Children and sun-sensitive individuals should avoid direct midday sunlight and wear wide-brimmed hats.",
            "outdoor_workers": "Wear long-sleeved UV-protective clothing, broad-brimmed hard-hat brims, and UV sunglasses throughout midday shifts.",
        },
    },
    {
        "metric": "wind_speed",
        "label": "Severe Squall / Gale Winds",
        "unit": "m/s",
        "op": ">=",
        "threshold": 17.0,
        "severity": "HIGH",
        "description": "Damaging squall-force winds capable of uprooting signage and triggering severe dust storms",
        "advisories": {
            "general_public": "Stay indoors away from large windows, avoid parking under trees or billboards, and secure loose rooftop items.",
            "sensitive_groups": "Remain inside with windows sealed against blowing dust and keep respiratory medications close.",
            "outdoor_workers": "Halt crane, height, and coastal/marine operations immediately until wind speeds drop below hazardous thresholds.",
        },
    },
    {
        "metric": "wind_speed",
        "label": "Strong Gusty Winds",
        "unit": "m/s",
        "op": ">=",
        "threshold": 11.0,
        "severity": "MODERATE",
        "description": "Brisk, gusty winds stirring up airborne dust and loose debris",
        "advisories": {
            "general_public": "Secure loose balcony or rooftop objects and exercise caution on two-wheelers along coastal roads.",
            "sensitive_groups": "Limit outdoor exposure in dusty corridors and protect eyes and airways from windblown particles.",
            "outdoor_workers": "Wear protective eyewear and dust masks, and anchor lightweight scaffolding and loose materials.",
        },
    },
    {
        "metric": "humidity",
        "label": "Oppressive Coastal Humidity",
        "unit": "%",
        "op": ">=",
        "threshold": 90.0,
        "severity": "MODERATE",
        "description": "Heavy, saturated coastal air reducing natural cooling and visibility",
        "advisories": {
            "general_public": "Stay hydrated, use fans or dehumidified ventilation indoors, and watch for reduced coastal visibility.",
            "sensitive_groups": "Individuals with asthma, COPD, or heat sensitivity should remain in well-ventilated indoor environments.",
            "outdoor_workers": "Pace heavy physical work, increase water intake, and take frequent cooling breaks as sweat evaporation slows.",
        },
    },
]


def aggregate_group_advisories(alerts: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Collect deduplicated advisories across all triggered alerts for the 3 target groups."""
    grouped: dict[str, list[str]] = {
        "general_public": [],
        "sensitive_groups": [],
        "outdoor_workers": [],
    }
    for alert in alerts:
        adv = alert.get("advisories") or {}
        label = alert.get("label", "")
        for group_key in grouped:
            text = str(adv.get(group_key, "")).strip()
            if text:
                entry = f"[{label}] {text}" if label else text
                if entry not in grouped[group_key]:
                    grouped[group_key].append(entry)
    return grouped


def run_alert_agent(predictions: dict[str, float]) -> list[dict[str, Any]]:
    """Evaluate fixed hazard rules across all 6 metrics and return triggered alerts."""
    logger.info("[Alert Agent] Starting rule evaluation on predictions: %s", predictions)
    if not predictions:
        logger.warning("[Alert Agent] Empty predictions dictionary received; skipping.")
        return []

    triggered: list[dict[str, Any]] = []
    triggered_metrics: set[str] = set()

    for rule in HAZARD_RULES:
        metric = rule["metric"]
        if metric not in predictions or predictions[metric] is None:
            logger.debug("[Alert Agent] Metric '%s' missing from predictions; skipping rule.", metric)
            continue

        if metric in triggered_metrics:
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
            triggered_metrics.add(metric)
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
                    "advisories": dict(rule["advisories"]),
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
