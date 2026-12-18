"""Dedicated Weather Report Agent:
1. Daily mode (`--daily`): Reads the latest 24 hourly entries from `forecast_ledger`, derives any
   hazard alerts from those same forecasts, and writes a news-style 24-hour bulletin via Groq
   (validated, with retry) or a deterministic local fallback. Saved to `weather_reports`.
2. Alert-triggered mode: when the alert state changes, rebuilds the bulletin from the FRESH
   forecast_ledger summary plus the new alerts (never from the previous bulletin text, which
   caused nested / drifting reports) and persists it to `weather_reports`.

Every LLM attempt is logged to `agent_call_log`; truncated, invalid or failed attempts are logged
as status="failed" with the reason so they show up in the failure log.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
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
from alert_report_agents.alert_agent import run_alert_agent
from feature_pipeline.feature_pipeline import (
    _insert_batch_with_retry,
    pm25_to_aqi,
    prepare_hudi_upsert,
)

logger = logging.getLogger("weather_report_agent")

AGENT_NAME = "weather_report_agent"
FORECAST_LEDGER_FG = "forecast_ledger"
FORECAST_LEDGER_VERSION = 1
WEATHER_REPORTS_FG = "weather_reports"
WEATHER_REPORTS_VERSION = 1

# LLM budget: gpt-oss reasoning tokens count against max_tokens, so leave generous headroom.
LLM_MAX_TOKENS = 2000
LLM_RETRY_TOKEN_FACTOR = 1.75
LLM_MAX_ATTEMPTS = 2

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

_COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
_ALERT_COLUMNS = ("temperature", "humidity", "precipitation_mm", "rain_probability",
                          "uv_index", "wind_speed", "pm2_5")


# --------------------------------------------------------------------------- #
# Small numeric helpers
# --------------------------------------------------------------------------- #
def _wind_deg_to_compass(deg: float) -> str:
    if deg is None or pd.isna(deg):
        return "variable"
    idx = int((float(deg) + 11.25) // 22.5) % 16
    return _COMPASS[idx]


def _circular_mean_deg(values: Any) -> float:
    """Vector-average wind directions (an arithmetic mean of 350 and 10 degrees would give 180)."""
    rads = [math.radians(float(v)) for v in values if pd.notna(v)]
    if not rads:
        return float("nan")
    s, c = sum(math.sin(r) for r in rads), sum(math.cos(r) for r in rads)
    if abs(s) < 1e-9 and abs(c) < 1e-9:
        return float("nan")
    return math.degrees(math.atan2(s, c)) % 360.0


def _r(x: Any, nd: int = 1) -> float | int | None:
    """NaN-safe rounding (returns int when nd == 0)."""
    try:
        if x is None or pd.isna(x):
            return None
        return int(round(float(x))) if nd == 0 else round(float(x), nd)
    except (TypeError, ValueError):
        return None


def _pct(x: Any) -> int | None:
    return None if x is None or pd.isna(x) else int(round(float(x) * 100.0))


def _aqi(pm: Any) -> dict[str, Any]:
    if pm is None or pd.isna(pm):
        return {"aqi": None, "category": "N/A"}
    return pm25_to_aqi(float(pm))


def _fmt_hour(ts: Any) -> str:
    return pd.Timestamp(ts).strftime("%I:%M %p")


# --------------------------------------------------------------------------- #
# Forecast ledger -> 24h summary
# --------------------------------------------------------------------------- #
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

    time_col = "target_time" if "target_time" in df.columns else "time"
    df[time_col] = pd.to_datetime(df[time_col], utc=True).dt.tz_convert(KARACHI_TZ)

    if "metric" in df.columns and "forecast" in df.columns:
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
        len(wide), wide["target_time"].min(), wide["target_time"].max(),
    )
    return wide


def _part_name(hour: int) -> str:
    return "overnight" if hour < 6 else "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"


def _build_day_parts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Chronological overnight/morning/afternoon/evening buckets so the LLM can narrate the day
    without guessing times (the window crosses midnight)."""
    work = df.copy()
    ts = pd.to_datetime(work["target_time"])
    work["_key"] = ts.dt.strftime("%a %d %b") + " " + ts.dt.hour.map(_part_name)
    parts: list[dict[str, Any]] = []
    for _, g in work.groupby("_key", sort=False):
        g_ts = pd.to_datetime(g["target_time"])
        pm_avg = g["pm2_5"].mean() if "pm2_5" in g.columns else float("nan")
        wind_dir = _circular_mean_deg(g["wind_direction"]) if "wind_direction" in g.columns else float("nan")

        def col(name: str, fn: str) -> Any:
            return getattr(g[name], fn)() if name in g.columns else float("nan")

        rp = col("rain_probability", "max")
        parts.append(
            {
                "period": g["_key"].iloc[0],
                "hours": f"{_fmt_hour(g_ts.min())} to {_fmt_hour(g_ts.max())}",
                "temp_c": [_r(col("temperature", "min")), _r(col("temperature", "max"))],
                "humidity_avg_pct": _r(col("humidity", "mean"), 0),
                "rain_prob_max_pct": _pct(rp),
                "precip_mm_total": _r(col("precipitation_mm", "sum")),
                "uv_max": _r(col("uv_index", "max")),
                "wind_avg_ms": _r(col("wind_speed", "mean")),
                "wind_dir": _wind_deg_to_compass(wind_dir),
                "pm2_5_avg": _r(pm_avg),
                "air_quality": _aqi(pm_avg)["category"],
            }
        )
    return parts


def _summarize_24h_dataframe(df_24h: pd.DataFrame) -> dict[str, Any]:
    """Full-day statistics, US EPA AQI mappings, day-part narrative buckets and hourly timeline."""

    def _stats(col: str) -> dict[str, Any]:
        if col not in df_24h.columns or df_24h[col].dropna().empty:
            return {"min": None, "max": None, "avg": None, "min_hour": "N/A", "peak_hour": "N/A"}
        series = df_24h[col].astype(float)
        return {
            "min": _r(series.min()),
            "max": _r(series.max()),
            "avg": _r(series.mean()),
            "min_hour": _fmt_hour(df_24h.loc[series.idxmin(), "target_time"]),
            "peak_hour": _fmt_hour(df_24h.loc[series.idxmax(), "target_time"]),
        }

    hourly_timeline = []
    for _, row in df_24h.iterrows():
        pm25_val = row.get("pm2_5", float("nan"))
        aqi_info = _aqi(pm25_val)
        hourly_timeline.append(
            {
                "hour": pd.Timestamp(row["target_time"]).strftime("%Y-%m-%d %H:%M"),
                "temp_c": _r(row.get("temperature")),
                "humidity_pct": _r(row.get("humidity"), 0),
                "precip_mm": _r(row.get("precipitation_mm", 0.0)),
                "rain_prob_pct": _pct(row.get("rain_probability", 0.0)),
                "uv_index": _r(row.get("uv_index", 0.0)),
                "wind_ms": _r(row.get("wind_speed", 0.0)),
                "wind_dir": _wind_deg_to_compass(row.get("wind_direction", float("nan"))),
                "pm2_5": _r(pm25_val),
                "us_aqi": aqi_info["aqi"],
                "aqi_category": aqi_info["category"],
            }
        )

    pm25_stats = _stats("pm2_5")
    if pm25_stats["max"] is not None:
        peak, best = _aqi(pm25_stats["max"]), _aqi(pm25_stats["min"])
        avg = _aqi(pm25_stats["avg"])
        pm25_stats.update(
            peak_us_aqi=peak["aqi"], peak_aqi_category=peak["category"],
            best_us_aqi=best["aqi"], best_aqi_category=best["category"],
            avg_us_aqi=avg["aqi"], avg_aqi_category=avg["category"],
        )
        first, last = df_24h.iloc[0], df_24h.iloc[-1]
        pm25_stats["start"] = {"hour": _fmt_hour(first["target_time"]), "pm2_5": _r(first.get("pm2_5")),
                               "us_aqi": _aqi(first.get("pm2_5"))["aqi"]}
        pm25_stats["end"] = {"hour": _fmt_hour(last["target_time"]), "pm2_5": _r(last.get("pm2_5")),
                             "us_aqi": _aqi(last.get("pm2_5"))["aqi"]}
    else:
        pm25_stats.update(peak_us_aqi=None, peak_aqi_category="N/A")

    total_precip = _r(df_24h["precipitation_mm"].sum()) if "precipitation_mm" in df_24h.columns else 0.0
    avg_wind_deg = (
        _circular_mean_deg(df_24h["wind_direction"]) if "wind_direction" in df_24h.columns else float("nan")
    )
    start_ts, end_ts = pd.Timestamp(df_24h["target_time"].min()), pd.Timestamp(df_24h["target_time"].max())

    return {
        "issued_at": pd.Timestamp.now(tz=KARACHI_TZ).strftime("%a %d %b %Y %I:%M %p PKT"),
        "window_start": start_ts.strftime("%Y-%m-%d %I:%M %p PKT"),
        "window_end": end_ts.strftime("%Y-%m-%d %I:%M %p PKT"),
        "temperature_c": _stats("temperature"),
        "humidity_pct": _stats("humidity"),
        "precipitation_mm_total": total_precip,
        "rain_probability_pct": {
            "max": _pct(df_24h["rain_probability"].max()) if "rain_probability" in df_24h.columns else 0
        },
        "uv_index": _stats("uv_index"),
        "wind_speed_ms": _stats("wind_speed"),
        "prevailing_wind_dir": _wind_deg_to_compass(avg_wind_deg),
        "pm2_5_and_aqi": pm25_stats,
        "day_parts": _build_day_parts(df_24h),
        "hourly_timeline": hourly_timeline,
    }


def _derive_alerts_from_ledger(df_24h: pd.DataFrame) -> list[dict[str, Any]]:
    """Run the deterministic Alert Agent rules on the 24h extremes, so the daily report can never
    claim 'all clear' while the forecast itself breaches a threshold."""
    extremes = {
        c: float(df_24h[c].max())
        for c in _ALERT_COLUMNS
        if c in df_24h.columns and df_24h[c].notna().any()
    }
    alerts = run_alert_agent(extremes)
    if "temperature" not in {a["metric"] for a in alerts} and "temperature" in df_24h.columns:
        alerts.extend(run_alert_agent({"temperature": float(df_24h["temperature"].min())}))  # cold wave
    return alerts


# --------------------------------------------------------------------------- #
# Advisory formatting + local (non-LLM) fallbacks
# --------------------------------------------------------------------------- #
_GROUP_TITLES = [
    ("general_public", "General public"),
    ("sensitive_groups", "Sensitive groups"),
    ("outdoor_workers", "Outdoor workers"),
]


def _format_advisory_sections(alerts: list[dict[str, Any]]) -> str:
    """One line per audience, deduplicated across alerts, no bracketed rule labels."""
    lines = []
    for key, title in _GROUP_TITLES:
        items: list[str] = []
        for a in alerts:
            txt = str((a.get("advisories") or {}).get(key, "")).strip()
            if txt and txt not in items:
                items.append(txt)
        if items:
            lines.append(f"{title}: {' '.join(items)}")
    return "\n".join(lines)


def _alert_detail(a: dict[str, Any]) -> str:
    return (
        f"{a['label']} ({str(a.get('severity', '')).lower()} severity, forecast {a['forecast_display']} "
        f"against a threshold of {a['threshold_display']})"
    )


def _local_full_day_broadcast(summary: dict[str, Any], alerts: list[dict[str, Any]], update: bool = False) -> str:
    """Deterministic broadcast-style fallback; always complete sentences, no Markdown."""
    t, h, uv, w = summary["temperature_c"], summary["humidity_pct"], summary["uv_index"], summary["wind_speed_ms"]
    aqi = summary["pm2_5_and_aqi"]
    rain_max = summary["rain_probability_pct"]["max"] or 0
    precip_tot = summary["precipitation_mm_total"] or 0.0

    rain_sentence = (
        f"Rain chances peak at {rain_max:.0f}% with roughly {precip_tot:.1f} mm of rainfall expected across the window."
        if rain_max >= 30 or precip_tot >= 1.0
        else f"Dry conditions will dominate, with rain probability peaking near {rain_max:.0f}% and about {precip_tot:.1f} mm of rain."
    )
    lead = "Good day, Karachi. " if not (update and alerts) else ""
    p_outlook = (
        f"{lead}Across the 24-hour outlook from {summary['window_start']} through {summary['window_end']}, "
        f"temperatures will range from a low of {t['min']}°C at {t['min_hour']} to a high near {t['max']}°C at "
        f"{t['peak_hour']}, while relative humidity will run between {h['min']}% and {h['max']}%. {rain_sentence}"
    )
    p_air = (
        f"The UV Index will peak at {uv['max']} around {uv['peak_hour']}, and {summary['prevailing_wind_dir']} winds "
        f"will blow at {w['min']} to {w['max']} m/s. For air quality, PM2.5 will average {aqi['avg']} µg/m³ and peak "
        f"near {aqi['max']} µg/m³ at {aqi['peak_hour']}, which corresponds to a US AQI of {aqi.get('peak_us_aqi')} "
        f"({aqi.get('peak_aqi_category')})."
    )
    if not alerts:
        return f"{p_outlook}\n\n{p_air} All six forecast metrics are expected to stay within normal thresholds."

    p_alert = (
        ("Weather alert update for Karachi: " if update else "Active alerts: ")
        + "; ".join(_alert_detail(a) for a in alerts)
        + "."
    )
    p_advice = "Safety guidance:\n" + _format_advisory_sections(alerts)
    if update:
        return f"{p_alert}\n\n{p_outlook}\n\n{p_air}\n\n{p_advice}"
    return f"{p_outlook}\n\n{p_air}\n\n{p_alert}\n{p_advice}"


def _local_snapshot_alert_bulletin(predictions: dict[str, float], alerts: list[dict[str, Any]]) -> str:
    """Fallback when neither the LLM nor the forecast ledger is available."""
    now_str = pd.Timestamp.now(tz=KARACHI_TZ).strftime("%I:%M %p PKT")
    return (
        f"Weather alert update for Karachi, issued {now_str}: "
        + "; ".join(_alert_detail(a) for a in alerts)
        + ".\n\nSafety guidance:\n"
        + _format_advisory_sections(alerts)
    )


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
_CORE_RULES = (
    "You are Karachi's chief broadcast meteorologist writing a news-style, forward-looking weather and "
    "air-quality bulletin for the public.\n"
    "FACT RULES:\n"
    "1. Use ONLY figures and clock times that appear in the supplied data. Never invent, estimate or recompute "
    "numbers; round for readability only. Use the data's 'min_hour'/'peak_hour' fields and 'start'/'end' air-quality "
    "entries for times, and the 'day_parts' periods for the narrative.\n"
    "2. Every value is a FORECAST for the window shown. Use future tense (will, is expected, should). Never say "
    "'recorded', 'measured', 'observed' or 'over the past 24 hours'.\n"
    "3. Name air quality exactly as supplied: the PM2.5 value in µg/m³ with its US AQI number and category.\n"
    "COVERAGE (each at least once): temperature low, high and hour of the high; relative humidity range; rain total "
    "in mm and peak rain probability %; UV index peak and hour; wind speed range in m/s and prevailing compass "
    "direction; PM2.5 with US AQI value and category at its worst hour, and whether it improves or worsens "
    "through the day.\n"
    "STYLE: plain broadcast prose, paragraphs separated by one blank line. No Markdown, bullets, headings, "
    "emojis or tables. Use normal spaces and hyphens, and units like °C, %, mm, m/s, µg/m³. Do not repeat the same "
    "figure twice. Every sentence must be complete - finish your final sentence and stay within the word range.\n"
)

_AUDIENCE_RULE = (
    "Give separate guidance for the three audiences, each starting with its exact label: 'General public:', "
    "'Sensitive groups:' and 'Outdoor workers:'. Base it on the supplied advisories (reword lightly, keep every "
    "safety action) and do not add medical claims that are not in them.\n"
)


def _build_system_prompt(mode: str, has_alerts: bool) -> str:
    if mode == "update":
        structure = (
            "TASK: an urgent alert-update bulletin that replaces the earlier report. 260-340 words, 3 paragraphs.\n"
            "P1: open with 'Weather alert update for Karachi:' then the most severe triggered alert(s) first - name, "
            "severity, forecast value versus threshold, and why it matters (use the alert description).\n"
            "P2: the full-day outlook in brief covering every metric in COVERAGE. If the outlook and an alert ever "
            "differ, the alert's figures take precedence.\n"
            "P3: " + _AUDIENCE_RULE
        )
    elif has_alerts:
        structure = (
            "TASK: the daily 24-hour forecast bulletin with active hazard alerts. 260-340 words, 3 paragraphs.\n"
            "P1: a headline-style lead naming the dominant story, then temperature, humidity and rain.\n"
            "P2: UV, wind and air quality with the trend through the day.\n"
            "P3: state each triggered alert with its severity and forecast value versus threshold, then "
            + _AUDIENCE_RULE
        )
    else:
        structure = (
            "TASK: the daily 24-hour forecast bulletin. 180-250 words, 2 paragraphs.\n"
            "P1: a headline-style lead, then temperature, humidity and rain.\n"
            "P2: UV, wind and air quality with the trend through the day, ending by saying that all six metrics "
            "stay within normal thresholds. Do not invent warnings or advisories.\n"
        )
    return _CORE_RULES + structure


def _build_user_prompt(summary: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    llm_summary = {k: v for k, v in summary.items() if k != "hourly_timeline"}
    parts = [
        "FORECAST DATA (24-hour-ahead model predictions for Karachi, compact JSON):",
        json.dumps(llm_summary, separators=(",", ":"), default=str),
        "",
    ]
    if alerts:
        slim = [
            {k: a.get(k) for k in ("label", "severity", "description", "forecast_display", "threshold_display")}
            for a in alerts
        ]
        parts += [
            "ACTIVE HAZARD ALERTS (Alert Agent output):",
            json.dumps(slim, separators=(",", ":")),
            "",
            "PRE-WRITTEN ADVISORIES BY AUDIENCE:",
            _format_advisory_sections(alerts),
        ]
    else:
        parts.append("ACTIVE HAZARD ALERTS: none - all six metrics are within safe thresholds.")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# LLM output cleaning + validation
# --------------------------------------------------------------------------- #
_UNICODE_FIXES = str.maketrans(
    {"\u202f": " ", "\u00a0": " ", "\u2009": " ", "\u2011": "-", "\u2010": "-", "\u2212": "-",
     "\u200b": "", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
)
_PAST_PHRASES = ("over the past", "recorded a peak", "monitor recorded", "was recorded", "were recorded",
                 "was observed", "were observed", "last 24 hours")


def _clean_report_text(raw: str) -> str:
    """Strip leaked reasoning/Markdown and normalise exotic whitespace the model likes to emit."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I)
    text = text.translate(_UNICODE_FIXES)
    text = re.sub(r"[*`]+", "", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _mentions(text: str, value: float) -> bool:
    cands = {f"{value:.1f}", f"{value:.0f}", str(int(value)), f"{value:.1f}".rstrip("0").rstrip(".")}
    return any(c in text for c in cands)


def _required_figures(summary: dict[str, Any], alerts: list[dict[str, Any]]) -> list[tuple[str, float]]:
    if alerts:
        return [
            (a["label"], float(a["forecast_value"]) * (100.0 if a["metric"] == "rain_probability" else 1.0))
            for a in alerts if a.get("forecast_value") is not None
        ]
    figs: list[tuple[str, float]] = []
    t_max = (summary.get("temperature_c") or {}).get("max")
    pm_max = (summary.get("pm2_5_and_aqi") or {}).get("max")
    if t_max is not None:
        figs.append(("peak temperature", float(t_max)))
    if pm_max is not None:
        figs.append(("peak PM2.5", float(pm_max)))
    return figs


def _validate_report_text(text: str, alerts: list[dict[str, Any]], summary: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty list == publishable)."""
    problems: list[str] = []
    lower = text.lower()
    words = len(text.split())
    if words < 120:
        problems.append(f"too short ({words} words; need a complete bulletin)")
    if len(text) > 3800:
        problems.append("too long (over 3800 characters)")
    if not text or text[-1] not in ".!?":
        problems.append(f"does not end with a complete sentence (ends with {text[-30:]!r})")
    found_past = [p for p in _PAST_PHRASES if p in lower]
    if found_past:
        problems.append(f"uses past-tense/observation wording {found_past}")
    if alerts:
        missing = [g for g in ("general public", "sensitive groups", "outdoor workers") if g not in lower]
        if missing:
            problems.append(f"missing audience guidance for {missing}")
    for name, value in _required_figures(summary, alerts):
        if not _mentions(text, value):
            problems.append(f"missing key figure for {name} ({value:g})")
    return problems


def _generate_llm_report(
    mode: str, summary: dict[str, Any], alerts: list[dict[str, Any]]
) -> tuple[str | None, str]:
    """Call Groq with validation. Retries once with a bigger token budget on truncation, or with
    corrective feedback on validation failure. Every attempt is logged to `agent_call_log`."""
    system_prompt = _build_system_prompt(mode, bool(alerts))
    base_user = _build_user_prompt(summary, alerts)
    user_prompt, max_tokens, last_err = base_user, LLM_MAX_TOKENS, ""

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        raw, latency_ms, combined, err = invoke_groq_raw(AGENT_NAME, system_prompt, user_prompt, max_tokens=max_tokens)
        if raw is None:
            log_agent_call(AGENT_NAME, combined, "", latency_ms, "failed", err)
            last_err = err
            if err.startswith("TRUNCATED") and attempt < LLM_MAX_ATTEMPTS:
                max_tokens = int(max_tokens * LLM_RETRY_TOKEN_FACTOR)
                logger.warning("[Report Agent] Truncated output; retrying with max_tokens=%d.", max_tokens)
                continue
            break  # hard API failure (transient errors were already retried in invoke_groq_raw)

        text = _clean_report_text(raw)
        problems = _validate_report_text(text, alerts, summary)
        if not problems:
            log_agent_call(AGENT_NAME, combined, raw, latency_ms, "success", "")
            return text, ""

        last_err = "validation failed: " + "; ".join(problems)
        log_agent_call(AGENT_NAME, combined, raw, latency_ms, "failed", last_err)
        logger.warning("[Report Agent] Attempt %d rejected: %s", attempt, last_err)
        user_prompt = (
            base_user
            + "\n\nREVISION REQUIRED - your previous draft was rejected for: "
            + "; ".join(problems)
            + ". Rewrite the complete bulletin from scratch, fixing every issue."
        )
    return None, last_err


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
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
            latest_row.get("report_id"), latest_row.get("time"), latest_row.get("report_type"),
        )
        _PRIOR_REPORT_CACHE = latest_row
        return latest_row
    except Exception as exc:
        logger.warning("[Report Agent] Could not read prior report from '%s': %s", WEATHER_REPORTS_FG, exc)
        return None


def _compact_alerts_json(alerts: list[dict[str, Any]]) -> str:
    """Always-valid JSON (<=4000 chars). Hard-slicing JSON produced unparsable text, which made the
    dedup signature empty and re-triggered an LLM call every hour."""
    full = json.dumps(alerts, separators=(",", ":"))
    if len(full) <= 4000:
        return full
    keep = ("metric", "label", "severity", "forecast_value", "threshold_value", "forecast_display", "threshold_display")
    return json.dumps([{k: a.get(k) for k in keep} for a in alerts], separators=(",", ":"))[:4000]


def _persist_weather_report(
    report_type: str,
    alerts: list[dict[str, Any]],
    report_text: str,
    report_source: str,
    day_summary: dict[str, Any],
) -> None:
    """Persist the generated weather report to Hopsworks `weather_reports` floored to the hour."""
    global _PRIOR_REPORT_CACHE
    now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
    floored_hour = now_pkt.floor("h")
    report_id = int(now_pkt.timestamp() * 1_000_000_000)

    stored_summary = {k: v for k, v in day_summary.items() if k not in ("hourly_timeline", "day_parts")}
    entry = {
        "report_id": report_id,
        "time": floored_hour,
        "report_type": report_type,
        "alert_count": int(len(alerts)),
        "alerts_json": _compact_alerts_json(alerts),
        "report_text": report_text[:4000],
        "report_source": report_source,
        "day_summary_json": json.dumps(stored_summary, separators=(",", ":"), default=str)[:3000],
    }

    logger.info("[Report Agent] Saving %s report (source=%s, floored_time=%s) to '%s'...",
                report_type, report_source, floored_hour, WEATHER_REPORTS_FG)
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

        prepared = prepare_hudi_upsert(pd.DataFrame([entry]), ["time"], precombine_key=PRECOMBINE_KEY)
        _insert_batch_with_retry(fg, prepared, max_retries=1, retry_delay_seconds=15)
        _PRIOR_REPORT_CACHE = entry
        logger.info("[Report Agent] Successfully saved report_id=%d to '%s'.", report_id, WEATHER_REPORTS_FG)
    except Exception as exc:
        logger.exception("[Report Agent] Failed to save weather report to Hopsworks: %s", exc)


# --------------------------------------------------------------------------- #
# Mode 1: Daily Full-Day Report (Triggered by GitHub Actions Cron)
# --------------------------------------------------------------------------- #
def generate_daily_full_day_report(alerts: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Write the complete 24h bulletin from `forecast_ledger`.

    alerts=None  -> derive hazards from the same 24h forecast (default; what the cron job uses).
    alerts=[...] -> use exactly the alerts passed in (an explicit [] means 'all clear').
    """
    logger.info("[Report Agent: Daily] Starting full-day 24-hour weather report generation...")
    df_24h = _fetch_last_24_forecast_entries()
    day_summary = _summarize_24h_dataframe(df_24h)
    if alerts is None:
        alerts = _derive_alerts_from_ledger(df_24h)
        logger.info("[Report Agent: Daily] Derived %d alert(s) from the 24h forecast.", len(alerts))

    report_text, call_err = _generate_llm_report("daily", day_summary, alerts)
    if report_text:
        source = "groq_llm"
        logger.info("[Report Agent: Daily] Generated full-day report via Groq LLM.")
    else:
        report_text = _local_full_day_broadcast(day_summary, alerts)
        source = "local_fallback"
        logger.warning("[Report Agent: Daily] LLM unusable (%s); generated local full-day broadcast.", call_err)

    _persist_weather_report("daily_full_day", alerts, report_text, source, day_summary)
    return report_text, source


# --------------------------------------------------------------------------- #
# Mode 2: Alert-Triggered Report Update (Triggered by LangGraph on Alerts)
# --------------------------------------------------------------------------- #
def _alert_signature(alerts: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    """Canonical (metric, label, severity) signature so float jitter (PM2.5 102.8 -> 103.1) does not
    trigger duplicate reports when the hazard state has not changed."""
    return {(str(a.get("metric", "")), str(a.get("label", "")), str(a.get("severity", ""))) for a in alerts}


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
    """Rewrite the bulletin ONLY if the alert state changed (new hazard, changed severity/metric,
    or recovery). The new bulletin is built from the fresh forecast summary + current alerts."""
    prior_record = _fetch_latest_saved_report()
    prior_text = prior_record.get("report_text", "") if prior_record else ""
    prior_alerts = _parse_prior_alerts(prior_record)

    current_sig, prior_sig = _alert_signature(alerts), _alert_signature(prior_alerts)

    if current_sig == prior_sig and prior_text.strip():
        logger.info("[Report Agent: Alert-Update] Alert state unchanged (%s); skipping duplicate LLM call and write.",
                    sorted(current_sig))
        return prior_text, "unchanged_skipped"

    if not alerts and prior_alerts:
        logger.info("[Report Agent: Recovery] Hazards cleared (%s -> healthy); generating all-clear bulletin.",
                    sorted(prior_sig))
        return generate_daily_full_day_report(alerts=[])

    if not alerts:
        logger.info("[Report Agent: Alert-Update] No active alerts and prior state was healthy; skipping.")
        return prior_text, "skipped"

    logger.info("[Report Agent: Alert-Update] Alert state changed (%s -> %s); updating report...",
                sorted(prior_sig) if prior_sig else "healthy", sorted(current_sig))

    try:
        day_summary = _summarize_24h_dataframe(_fetch_last_24_forecast_entries())
    except Exception as exc:
        logger.warning("[Report Agent: Alert-Update] Could not build 24h summary (%s); using snapshot.", exc)
        day_summary = {"snapshot_predictions": predictions}

    report_text, call_err = _generate_llm_report("update", day_summary, alerts)
    if report_text:
        source = "groq_llm"
        logger.info("[Report Agent: Alert-Update] Generated alert-integrated report via Groq LLM.")
    else:
        report_text = (
            _local_full_day_broadcast(day_summary, alerts, update=True)
            if "temperature_c" in day_summary
            else _local_snapshot_alert_bulletin(predictions, alerts)
        )
        source = "local_fallback"
        logger.warning("[Report Agent: Alert-Update] LLM unusable (%s); generated local alert bulletin.", call_err)

    _persist_weather_report("alert_updated", alerts, report_text, source, day_summary)
    return report_text, source


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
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
