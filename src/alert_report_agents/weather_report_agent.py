"""Dedicated Weather Report Agent:
1. Daily mode (`--daily`): Reads the latest 24 hourly entries from `forecast_ledger`
   to synthesize a full-day 24-hour broadcast report via Groq LLM (or natural local fallback)
   and saves it to `weather_reports` floored to the hour.
2. Alert-triggered mode: Fetches the last saved report from `weather_reports`, blends it
   with newly triggered alerts via Groq LLM (or natural local fallback), and persists the
   updated bulletin to `weather_reports` floored to the hour.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from alert_report_agents.agent_utils import (
    KARACHI_TZ,
    PRECOMBINE_KEY,
    get_cached_hudi_fg,
    get_feature_store,
    invoke_groq_raw,
    log_agent_call,
)
from feature_pipeline.feature_pipeline import _insert_batch_with_retry, prepare_hudi_upsert
from alert_report_agents.alert_agent import aggregate_group_advisories

logger = logging.getLogger("weather_report_agent")

FORECAST_LEDGER_FG = "forecast_ledger"
FORECAST_LEDGER_VERSION = 1
WEATHER_REPORTS_FG = "weather_reports"
WEATHER_REPORTS_VERSION = 1

WEATHER_REPORTS_SCHEMA = {
    "report_id": "bigint",
    "time": "timestamp",
    "report_type": "string",
    "alert_count": "bigint",
    "alerts_json": "string",
    "report_text": "string",
    "report_source": "string",
    "day_summary_json": "string",
    PRECOMBINE_KEY: "bigint",
}

_UNSET = object()
_PRIOR_REPORT_CACHE: Any = _UNSET

def _wind_deg_to_compass(deg: float) -> str:
    if pd.isna(deg):
        return "variable"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((float(deg) + 11.25) // 22.5) % 16
    return dirs[idx]


def _fetch_last_24_forecast_entries() -> pd.DataFrame:
    """Fetch the newest 24 hourly forecast rows from `forecast_ledger` (pivoted by target hour)."""
    fs = get_feature_store()
    if fs is None:
        raise RuntimeError("Hopsworks Feature Store unavailable; cannot read forecast_ledger.")

    logger.info("[Report Agent] Reading '%s' (v%d) from Hopsworks...", FORECAST_LEDGER_FG, FORECAST_LEDGER_VERSION)
    fg = fs.get_feature_group(name=FORECAST_LEDGER_FG, version=FORECAST_LEDGER_VERSION)
    df = fg.read()
    if df is None or df.empty:
        raise RuntimeError("forecast_ledger is empty; no 24-hour predictions available.")

    # Identify timestamp column ('target_time' or 'time')
    time_col = "target_time" if "target_time" in df.columns else "time"
    df[time_col] = pd.to_datetime(df[time_col], utc=True).dt.tz_convert(KARACHI_TZ)

    # Handle long format (time, metric, forecast) vs wide format (one row per timestamp)
    if "metric" in df.columns and "forecast" in df.columns:
        # Keep latest run per target timestamp & metric
        if "ingest_time_ns" in df.columns:
            df = df.sort_values("ingest_time_ns").drop_duplicates(subset=[time_col, "metric"], keep="last")
        else:
            df = df.drop_duplicates(subset=[time_col, "metric"], keep="last")

        wide = df.pivot(index=time_col, columns="metric", values="forecast").reset_index()
    else:
        wide = df.sort_values(time_col).drop_duplicates(subset=[time_col], keep="last")

    wide = wide.sort_values(time_col).tail(24).reset_index(drop=True)
    wide = wide.rename(columns={time_col: "target_time"})
    logger.info(
        "[Report Agent] Loaded %d hourly forecast entries spanning %s -> %s.",
        len(wide),
        wide["target_time"].min(),
        wide["target_time"].max(),
    )
    return wide


def _summarize_24h_dataframe(df_24h: pd.DataFrame) -> dict[str, Any]:
    """Compute full-day statistics and hourly timeline from the 24 forecast rows."""
    def _stats(col: str) -> dict[str, Any]:
        if col not in df_24h.columns or df_24h[col].dropna().empty:
            return {"min": None, "max": None, "avg": None, "peak_hour": "N/A"}
        series = df_24h[col].astype(float)
        peak_idx = series.idxmax()
        peak_hr = pd.Timestamp(df_24h.loc[peak_idx, "target_time"]).strftime("%I:%M %p")
        return {
            "min": round(float(series.min()), 1),
            "max": round(float(series.max()), 1),
            "avg": round(float(series.mean()), 1),
            "peak_hour": peak_hr,
        }

    hourly_timeline = []
    for _, row in df_24h.iterrows():
        hr_str = pd.Timestamp(row["target_time"]).strftime("%Y-%m-%d %H:%M")
        hourly_timeline.append(
            {
                "hour": hr_str,
                "temp_c": round(float(row.get("temperature", float("nan"))), 1),
                "humidity_pct": round(float(row.get("humidity", float("nan"))), 0),
                "precip_mm": round(float(row.get("precipitation_mm", 0.0)), 1),
                "rain_prob_pct": round(float(row.get("rain_probability", 0.0)) * 100.0, 0),
                "uv_index": round(float(row.get("uv_index", 0.0)), 1),
                "wind_ms": round(float(row.get("wind_speed", 0.0)), 1),
                "wind_dir": _wind_deg_to_compass(row.get("wind_direction", float("nan"))),
                "pm2_5": round(float(row.get("pm2_5", float("nan"))), 1),
            }
        )

    total_precip = round(float(df_24h["precipitation_mm"].sum()), 1) if "precipitation_mm" in df_24h.columns else 0.0
    avg_wind_deg = float(df_24h["wind_direction"].mean()) if "wind_direction" in df_24h.columns else float("nan")

    return {
        "window_start": pd.Timestamp(df_24h["target_time"].min()).strftime("%Y-%m-%d %I:%M %p PKT"),
        "window_end": pd.Timestamp(df_24h["target_time"].max()).strftime("%Y-%m-%d %I:%M %p PKT"),
        "temperature_c": _stats("temperature"),
        "humidity_pct": _stats("humidity"),
        "precipitation_mm_total": total_precip,
        "rain_probability_pct": {
            "max": round(float(df_24h["rain_probability"].max()) * 100.0, 0)
            if "rain_probability" in df_24h.columns
            else 0.0
        },
        "uv_index": _stats("uv_index"),
        "wind_speed_ms": _stats("wind_speed"),
        "prevailing_wind_dir": _wind_deg_to_compass(avg_wind_deg),
        "pm2_5": _stats("pm2_5"),
        "hourly_timeline": hourly_timeline,
    }

def _format_advisory_sections(alerts: list[dict[str, Any]]) -> str:
    grouped = aggregate_group_advisories(alerts)
    group_titles = [
        ("general_public", "General Public"),
        ("sensitive_groups", "Sensitive Groups"),
        ("outdoor_workers", "Outdoor Workers"),
    ]
    lines = []
    for key, title in group_titles:
        items = grouped.get(key) or []
        if items:
            lines.append(f"- {title}: {' '.join(items)}")
    return "\n".join(lines)

def _local_full_day_broadcast(summary: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    """Natural broadcast-meteorologist fallback covering the complete 24-hour cycle."""
    t = summary["temperature_c"]
    h = summary["humidity_pct"]
    uv = summary["uv_index"]
    w = summary["wind_speed_ms"]
    aqi = summary["pm2_5"]
    rain_max = summary["rain_probability_pct"]["max"]
    precip_tot = summary["precipitation_mm_total"]

    rain_sentence = (
        f"Rain chances peak at {rain_max:.0f}% with roughly {precip_tot:.1f} mm of cumulative rainfall expected across the 24-hour window."
        if rain_max >= 30 or precip_tot >= 1.0
        else f"Dry conditions will dominate the day, with rain probabilities staying low (peaking near {rain_max:.0f}%) and minimal accumulation ({precip_tot:.1f} mm)."
    )

    p1 = (
        f"Good day, Karachi. Looking across the full 24-hour outlook from {summary['window_start']} through "
        f"{summary['window_end']}, temperatures will climb from a low of {t['min']}°C to an afternoon high near "
        f"{t['max']}°C around {t['peak_hour']}, paired with relative humidity averaging {h['avg']}% (ranging from "
        f"{h['min']}% to {h['max']}%). {rain_sentence}"
    )

    p2 = (
        f"Daytime solar radiation will push the UV Index to a peak of {uv['max']} near {uv['peak_hour']}, while "
        f"{summary['prevailing_wind_dir']} winds average {w['avg']} m/s with gusts reaching {w['max']} m/s. "
        f"On the air-quality front, fine particulate (PM2.5) levels will average {aqi['avg']} µg/m³ and peak around "
        f"{aqi['max']} µg/m³ near {aqi['peak_hour']}."
    )

    if alerts:
        alert_details = "; ".join(
            f"{a['label']} at {a['forecast_display']} ({a['description']})" for a in alerts
        )
        advisory_block = _format_advisory_sections(alerts)
        p3 = (
            f"\n\nWeather & Air Quality Alert Update: Active advisories are in effect for {alert_details}.\n"
            f"{advisory_block}"
        )
        return f"{p1}\n\n{p2}{p3}"

    return f"{p1}\n\n{p2}"


def _fetch_latest_saved_report(use_cache: bool = True) -> dict[str, Any] | None:
    """Retrieve the most recent weather report stored in Hopsworks `weather_reports`."""
    global _PRIOR_REPORT_CACHE
    if use_cache and _PRIOR_REPORT_CACHE is not _UNSET:
        logger.debug("[Report Agent] Returning cached prior report for current run.")
        return _PRIOR_REPORT_CACHE

    fs = get_feature_store()
    if fs is None:
        logger.warning("[Report Agent] Hopsworks unavailable; cannot fetch prior report.")
        return None

    try:
        fg = fs.get_feature_group(name=WEATHER_REPORTS_FG, version=WEATHER_REPORTS_VERSION)
        df = fg.read()
        if df is None or df.empty:
            logger.info("[Report Agent] No existing reports found in '%s'.", WEATHER_REPORTS_FG)
            _PRIOR_REPORT_CACHE = None
            return None

        sort_col = "ingest_time_ns" if "ingest_time_ns" in df.columns else "time"
        latest_row = df.sort_values(sort_col).iloc[-1].to_dict()
        logger.info(
            "[Report Agent] Retrieved latest saved report (report_id=%s, time=%s, type=%s).",
            latest_row.get("report_id"),
            latest_row.get("time"),
            latest_row.get("report_type"),
        )
        _PRIOR_REPORT_CACHE = latest_row
        return latest_row
    except Exception as exc:
        logger.warning("[Report Agent] Could not read prior report from '%s': %s", WEATHER_REPORTS_FG, exc)
        return None


def _persist_weather_report(
    report_type: str,
    alerts: list[dict[str, Any]],
    report_text: str,
    report_source: str,
    day_summary: dict[str, Any],
) -> None:
    """Persist the generated weather report to Hopsworks `weather_reports` floored to the hour."""
    now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
    floored_hour = now_pkt.floor("h")
    report_id = int(now_pkt.timestamp() * 1_000_000_000)

    compact_alerts_json = json.dumps(alerts, separators=(",", ":"))
    if len(compact_alerts_json) > 4000:
        trimmed = [{k: v for k, v in a.items() if k != "description"} for a in alerts]
        compact_alerts_json = json.dumps(trimmed, separators=(",", ":"))[:4000]

    entry = {
        "report_id": report_id,
        "time": floored_hour,
        "report_type": report_type,
        "alert_count": int(len(alerts)),
        "alerts_json": compact_alerts_json,
        "report_text": report_text[:4000],
        "report_source": report_source,
        "day_summary_json": json.dumps({k: v for k, v in day_summary.items() if k != "hourly_timeline"})[:3000],
    }

    logger.info(
        "[Report Agent] Saving %s report (source=%s, floored_time=%s) to '%s'...",
        report_type,
        report_source,
        floored_hour,
        WEATHER_REPORTS_FG,
    )

    try:
        fg = get_cached_hudi_fg(
            name=WEATHER_REPORTS_FG,
            version=WEATHER_REPORTS_VERSION,
            schema=WEATHER_REPORTS_SCHEMA,
            primary_key=["report_id"],
            event_time="time",
            description="Full-day 24h weather reports and alert-updated bulletins",
        )
        if fg is None:
            logger.warning("[Report Agent] Hopsworks unavailable; skipping weather_reports save.")
            return

        prepared = prepare_hudi_upsert(
            pd.DataFrame([entry]),
            ["time"],
            precombine_key=PRECOMBINE_KEY,
        )
        _insert_batch_with_retry(fg, prepared, max_retries=1, retry_delay_seconds=15)
        global _PRIOR_REPORT_CACHE
        _PRIOR_REPORT_CACHE = entry
        logger.info("[Report Agent] Successfully saved report_id=%d to '%s'.", report_id, WEATHER_REPORTS_FG)
    except Exception as exc:
        logger.exception("[Report Agent] Failed to save weather report to Hopsworks: %s", exc)


# --------------------------------------------------------------------------- #
# Mode 1: Daily Full-Day Report (Triggered by GitHub Actions Cron)
# --------------------------------------------------------------------------- #
def generate_daily_full_day_report(alerts: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Fetch the last 24 forecast_ledger entries and write a complete 24h weather report."""
    logger.info("[Report Agent: Daily] Starting full-day 24-hour weather report generation...")
    alerts = alerts or []
    df_24h = _fetch_last_24_forecast_entries()
    day_summary = _summarize_24h_dataframe(df_24h)

    system_prompt = (
        "You are Karachi's chief broadcast meteorologist writing the daily 24-hour weather and air-quality "
        "news bulletin. Using the 24-hour forecast statistics and hourly progression provided, write a cohesive, "
        "engaging 2-to-3 paragraph broadcast report covering temperature swings, humidity, precipitation/rain probability, "
        "UV index peak, wind speed/direction, and PM2.5 air quality across morning, afternoon, evening, and overnight hours."
    )
    user_prompt = (
        f"Full 24-Hour Forecast Summary & Hourly Progression for Karachi:\n"
        f"{json.dumps(day_summary, indent=2)}\n"
        f"Active Hazard Alerts:\n{json.dumps(alerts, indent=2) if alerts else 'None'}"
    )

    llm_report, latency_ms, combined_prompt, call_err = invoke_groq_raw(
        "weather_report_agent", system_prompt, user_prompt, max_tokens=800
    )

    if llm_report:
        log_agent_call("weather_report_agent", combined_prompt, llm_report, latency_ms, "success", "None")
        report_text = llm_report
        source = "groq_llm"
        logger.info("[Report Agent: Daily] Generated full-day report via Groq LLM.")
    else:
        log_agent_call("weather_report_agent", combined_prompt, "", latency_ms, "failed", call_err)
        report_text = _local_full_day_broadcast(day_summary, alerts)
        source = "local_fallback"
        logger.warning("[Report Agent: Daily] Groq failed (%s); generated local full-day broadcast.", call_err)

    _persist_weather_report("daily_full_day", alerts, report_text, source, day_summary)
    return report_text, source


# --------------------------------------------------------------------------- #
# Mode 2: Alert-Triggered Report Update (Triggered by LangGraph on Alerts)
# --------------------------------------------------------------------------- #
def _local_merge_report_with_alerts(prior_report_text: str, alerts: list[dict[str, Any]]) -> str:
    """Natural local broadcast fallback that weaves pre-written 3-group advisories into the saved daily report."""
    now_str = pd.Timestamp.now(tz=KARACHI_TZ).strftime("%I:%M %p PKT")
    alert_details = "; ".join(
        f"{a['label']} ({a['forecast_display']} — {a['description']})" for a in alerts
    )
    advisory_block = _format_advisory_sections(alerts)

    return (
        f"BREAKING WEATHER & AIR QUALITY ADVISORY (Updated {now_str}): "
        f"Forecasters have issued an active alert for Karachi due to {alert_details}.\n"
        f"{advisory_block}\n\n"
        f"Earlier Full-Day Outlook Context:\n{prior_report_text}"
    )



def _alert_signature(alerts: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    """Build a canonical signature of active alerts (metric, label, severity)
    so minor float fluctuations (e.g., PM2.5 102.8 -> 103.1) do not trigger
    duplicate reports when the hazard state has not changed.
    """
    return {
        (
            str(a.get("metric", "")),
            str(a.get("label", "")),
            str(a.get("severity", "")),
        )
        for a in alerts
    }


def _parse_prior_alerts(prior_record: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract the list of alerts stored in the latest `weather_reports` row."""
    if not prior_record:
        return []
    raw_json = prior_record.get("alerts_json")
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def update_report_with_alerts(
    predictions: dict[str, float],
    alerts: list[dict[str, Any]],
) -> tuple[str, str]:
    """Fetch the last saved report from Hopsworks and rewrite it ONLY if the
    alert state changed (new hazard, changed severity/metric, or recovery).
    """
    prior_record = _fetch_latest_saved_report()
    prior_text = prior_record.get("report_text", "") if prior_record else ""
    prior_alerts = _parse_prior_alerts(prior_record)

    current_sig = _alert_signature(alerts)
    prior_sig = _alert_signature(prior_alerts)

    # Case 1: Identical alert state already persisted in Hopsworks -> skip
    if current_sig == prior_sig and prior_text.strip():
        logger.info(
            "[Report Agent: Alert-Update] Alert state unchanged (%s); "
            "skipping duplicate LLM call and Hopsworks write.",
            sorted(current_sig),
        )
        return prior_text, "unchanged_skipped"

    # Case 2: Unhealthy -> Healthy transition (prior report had alerts, now 0 alerts)
    if not alerts and prior_alerts:
        logger.info(
            "[Report Agent: Recovery] Hazards cleared (%s -> healthy); "
            "generating all-clear weather bulletin.",
            sorted(prior_sig),
        )
        return generate_daily_full_day_report(alerts=[])

    if not alerts:
        logger.info("[Report Agent: Alert-Update] No active alerts and prior state was healthy; skipping.")
        return prior_text, "skipped"

    logger.info(
        "[Report Agent: Alert-Update] Alert state changed (%s -> %s); updating report...",
        sorted(prior_sig) if prior_sig else "healthy",
        sorted(current_sig),
    )

    # Build baseline full-day context if no prior report exists in Hopsworks yet
    if not prior_text.strip():
        logger.warning("[Report Agent: Alert-Update] No prior report found; synthesizing 24h baseline first.")
        try:
            df_24h = _fetch_last_24_forecast_entries()
            day_summary = _summarize_24h_dataframe(df_24h)
            prior_text = _local_full_day_broadcast(day_summary, [])
        except Exception as exc:
            logger.warning("[Report Agent: Alert-Update] Could not build 24h baseline (%s); using snapshot.", exc)
            day_summary = {"snapshot_predictions": predictions}
            prior_text = f"Current 24-hour forecast snapshot for Karachi: {json.dumps(predictions)}."
    else:
        day_summary = {"prior_report_id": prior_record.get("report_id")}

    system_prompt = (
    "You are Karachi's chief broadcast meteorologist issuing an urgent weather bulletin update. "
    "You are given the previously published weather report, active hazard alerts, and pre-written safety "
    "advisories from the Alert Agent for the General Public, Sensitive Groups, and Outdoor Workers. "
    "Rewrite the broadcast report into a cohesive 2-to-3 paragraph news bulletin that preserves the full-day "
    "weather context while accurately merging the Alert Agent's guidance for all three groups."
    )

    user_prompt = (
        f"Previous Saved Weather Report:\n{prior_text}\n\n"
        f"Current Active Hazard Alerts:\n{json.dumps(alerts, indent=2)}\n\n"
        f"Pre-Written Group Advisories to Merge:\n{_format_advisory_sections(alerts)}"
    )

    llm_report, latency_ms, combined_prompt, call_err = invoke_groq_raw(
        "weather_report_agent", system_prompt, user_prompt, max_tokens=800
    )

    if llm_report:
        log_agent_call("weather_report_agent", combined_prompt, llm_report, latency_ms, "success", "")
        report_text = llm_report
        source = "groq_llm"
        logger.info("[Report Agent: Alert-Update] Generated alert-integrated report via Groq LLM.")
    else:
        log_agent_call("weather_report_agent", combined_prompt, "", latency_ms, "failed", call_err)
        report_text = _local_merge_report_with_alerts(prior_text, alerts)
        source = "local_fallback"
        logger.warning("[Report Agent: Alert-Update] Groq failed (%s); generated local alert-merged bulletin.", call_err)

    _persist_weather_report("alert_updated", alerts, report_text, source, day_summary)
    return report_text, source


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Weather Report Agent CLI")
    parser.add_argument(
        "--daily",
        action="store_true",
        help="Run the daily full-day 24h weather report from forecast_ledger (for GitHub Actions).",
    )
    args = parser.parse_args()

    if args.daily:
        text, src = generate_daily_full_day_report()
        logger.info("=== DAILY REPORT (%s) ===\n%s", src, text)
