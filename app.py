"""AgentWeather — Interactive Streamlit Dashboard
Styled after modern dark-mode meteorological intelligence UI (#0B0B0D / #18181B / #BBD7EC).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv()

from alert_report_agents.alert_agent import HAZARD_RULES, run_alert_agent
from feature_pipeline.feature_pipeline import (
    KARACHI_TZ,
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    hopsworks_timestamps_to_karachi_naive,
    pm25_to_aqi,
)
from inference_pipeline.inference import MODEL_NAMES

# --------------------------------------------------------------------------- #
# Page Config & Reference UI Theme CSS (#0B0B0D / #18181B / #BBD7EC)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="AgentWeather · Karachi, Pakistan",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        font-family: "Source Sans", "Segoe UI", system-ui, sans-serif;
        background-color: #0B0B0D !important;
        color: #F4F4F6 !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stToolbar"] {
        color: #F4F4F6;
    }
    h1, h2, h3, h4, h5, h6, p, label, [data-testid="stMarkdownContainer"] {
        font-family: "Source Sans", "Segoe UI", system-ui, sans-serif;
    }
    .js-plotly-plot text {
        font-family: "Source Sans", "Segoe UI", system-ui, sans-serif !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #F4F4F6;
        letter-spacing: -0.02em;
    }
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1480px;
    }
    [data-testid="stDataFrame"] {
        background: #18181B;
        border: 1px solid #2B2B33;
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stBaseButton-secondary"] {
        color: #F4F4F6;
        background: #18181B;
        border: 1px solid #303038;
        border-radius: 12px;
    }
    [data-testid="stBaseButton-secondary"]:hover {
        color: #F4F4F6;
        border-color: #BBD7EC;
        background: #202027;
    }
    [data-baseweb="select"] > div {
        color: #F4F4F6;
        background: #18181B;
        border-color: #303038;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
        color: #A1A1AA;
    }

    /* Top Header Bar */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #141417;
        border: 1px solid #242429;
        border-radius: 18px;
        padding: 0.85rem 1.4rem;
        margin-bottom: 1.1rem;
    }
    .city-pill {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.05rem;
        font-weight: 600;
        color: #F4F4F6;
    }
    .status-pill {
        background: #1E1E24;
        border: 1px solid #2E2E36;
        color: #BBD7EC;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Ice-Blue Primary Card (Matches Reference "Friday 16°" Card) */
    .ice-card {
        background: linear-gradient(145deg, #C6E0F5 0%, #BBD7EC 100%);
        color: #0F172A;
        border-radius: 24px;
        padding: 1.35rem 1.5rem;
        height: 100%;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .ice-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.9rem;
        font-weight: 600;
        color: #1E293B;
        border-bottom: 1px solid rgba(15, 23, 42, 0.12);
        padding-bottom: 0.65rem;
        margin-bottom: 0.85rem;
    }
    .ice-temp {
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1.05;
        color: #0B0F19;
        letter-spacing: -0.03em;
    }
    .ice-meta-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px 12px;
        margin-top: 0.95rem;
        font-size: 0.82rem;
        color: #1E293B;
    }

    /* Dark Bento Metric Cards (Matches Reference #18181B Tiles) */
    .bento-card {
        background: #18181B;
        border: 1px solid #26262B;
        border-radius: 22px;
        padding: 1.2rem 1.3rem;
        height: 100%;
        transition: border-color 0.2s ease;
    }
    .bento-card:hover {
        border-color: #3A3A44;
    }
    .bento-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #A1A1AA;
        margin-bottom: 0.55rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .dual-stat-row {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin-top: 0.35rem;
    }
    .dual-stat-box {
        background: #111114;
        border: 1px solid #232329;
        border-radius: 14px;
        padding: 0.7rem 0.8rem;
    }
    .dual-stat-label {
        font-size: 0.74rem;
        color: #8E8E98;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .dual-stat-val {
        font-size: 1.38rem;
        font-weight: 700;
        color: #F4F4F6;
        margin-top: 2px;
    }
    .bento-big-val {
        font-size: 2.05rem;
        font-weight: 700;
        color: #F4F4F6;
        margin: 0.2rem 0;
    }
    .bento-sub {
        font-size: 0.82rem;
        color: #9CA3AF;
    }

    /* Editorial Newspaper Broadcast Report UI */
    .editorial-paper {
        background: #141417;
        border: 1px solid #27272E;
        border-radius: 24px;
        padding: 1.8rem 2.1rem;
        margin-top: 0.5rem;
        box-shadow: 0 12px 32px rgba(0,0,0,0.4);
    }
    .editorial-masthead {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #2B2B33;
        padding-bottom: 0.9rem;
        margin-bottom: 1.15rem;
        flex-wrap: wrap;
        gap: 10px;
    }
    .editorial-kicker {
        background: #BBD7EC;
        color: #0B0F19;
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 4px 11px;
        border-radius: 999px;
    }
    .editorial-headline {
        font-family: "Source Sans", "Segoe UI", system-ui, sans-serif;
        font-size: 1.65rem;
        font-weight: 600;
        color: #F8FAFC;
        line-height: 1.25;
        margin-bottom: 0.9rem;
    }
    .editorial-body {
        font-family: "Source Sans", "Segoe UI", system-ui, sans-serif;
        font-size: 1.02rem;
        line-height: 1.78;
        color: #D4D4D8;
    }
    .editorial-body p {
        margin-bottom: 1rem;
    }
    .editorial-footer {
        margin-top: 1.2rem;
        padding-top: 0.8rem;
        border-top: 1px dashed #2A2A32;
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: #8E8E98;
    }

        /* Clickable Attention Callout Button Above Alert Tab */
    [data-testid="stElementContainer"]:has(button[data-testid="stBaseButton-primary"]),
    div[data-testid="stButton"]:has(button[data-testid="stBaseButton-primary"]),
    div[data-testid="stButton"]:has(button[kind="primary"]) {
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        margin: 0.45rem auto 0.35rem auto !important;
    }
    button[data-testid="stBaseButton-primary"],
    button[kind="primary"] {
        background: rgba(239, 68, 68, 0.16) !important;
        border: 1px solid rgba(239, 68, 68, 0.6) !important;
        color: #FCA5A5 !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        padding: 0.42rem 1.15rem !important;
        border-radius: 999px !important;
        box-shadow: 0 4px 16px rgba(239, 68, 68, 0.22) !important;
        transition: all 0.2s ease !important;
        width: auto !important;
        min-height: unset !important;
        margin: 0 auto !important;
    }
    button[data-testid="stBaseButton-primary"]:hover,
    button[kind="primary"]:hover {
        background: rgba(239, 68, 68, 0.28) !important;
        border-color: #EF4444 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    button[data-testid="stBaseButton-primary"] p,
    button[kind="primary"] p {
        color: inherit !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }
    @media (max-width: 640px) {
        button[data-testid="stBaseButton-primary"],
        button[kind="primary"] {
            font-size: 0.78rem !important;
            padding: 0.38rem 0.85rem !important;
        }
    }
        /* Responsive Drift KPI Grid (Prevents text truncation across devices) */
    .drift-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 12px;
        margin-bottom: 1.1rem;
    }
    .drift-kpi-card {
        background: #18181B;
        border: 1px solid #26262B;
        border-radius: 16px;
        padding: 14px 16px;
        min-width: 0;
    }
    .drift-kpi-label {
        font-size: 0.8rem;
        color: #A1A1AA;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .drift-kpi-val {
        font-size: clamp(1.15rem, 2vw, 1.55rem);
        font-weight: 700;
        color: #F4F4F6;
        line-height: 1.25;
        word-break: break-word;
    }
    .drift-kpi-sub {
        display: inline-block;
        margin-top: 6px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #BBD7EC;
        background: #23232A;
        border: 1px solid #30303A;
        padding: 2px 9px;
        border-radius: 999px;
    }

        /* Clickable Attention Callout Button Above Alert Tab */
    div[data-testid="stButton"]:has(button[kind="primary"]) {
        display: flex;
        justify-content: center;
        margin: 0.55rem 0 0.35rem 0;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: rgba(239, 68, 68, 0.16) !important;
        border: 1px solid rgba(239, 68, 68, 0.6) !important;
        color: #FCA5A5 !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        padding: 0.42rem 1.1rem !important;
        border-radius: 999px !important;
        box-shadow: 0 4px 16px rgba(239, 68, 68, 0.22) !important;
        transition: all 0.2s ease !important;
        width: auto !important;
        min-height: unset !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: rgba(239, 68, 68, 0.28) !important;
        border-color: #EF4444 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    @media (max-width: 640px) {
        div[data-testid="stButton"] > button[kind="primary"] {
            font-size: 0.78rem !important;
            padding: 0.38rem 0.85rem !important;
        }
    }

    /* Responsive Breakpoints (Tablet & Mobile) */

    @media (max-width: 900px) {
        .block-container {
            padding-top: 2.6rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .topbar {
            flex-wrap: wrap;
            gap: 10px;
            padding: 0.8rem 1rem;
        }
        .editorial-paper {
            padding: 1.35rem 1.25rem;
        }
        .editorial-headline {
            font-size: 1.35rem;
        }
    }
    @media (max-width: 560px) {
        .block-container {
            padding-top: 2.4rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
        }
        .city-pill {
            font-size: 0.95rem;
        }
        .dual-stat-row {
            grid-template-columns: 1fr;
        }
        .dual-stat-val {
            font-size: 1.2rem;
        }
        .bento-card {
            padding: 1rem;
            border-radius: 18px;
        }
        [data-testid="stRadio"] > div[role="radiogroup"] > label {
            padding: 6px 11px;
            font-size: 0.82rem;
        }
    }

    /* Startup Data Loading Modal Overlay */
    .aw-loader-backdrop {
        position: fixed;
        inset: 0;
        z-index: 999999;
        background: rgba(11, 11, 13, 0.82);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 20px;
    }
    .aw-loader-card {
        width: 100%;
        max-width: 460px;
        background: linear-gradient(145deg, #18181D 0%, #111114 100%);
        border: 1px solid #2C2C35;
        border-radius: 24px;
        padding: 28px 30px;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
        color: #F4F4F6;
    }
    .aw-loader-top {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 18px;
    }
    .aw-loader-icon {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        background: rgba(187, 215, 236, 0.14);
        border: 1px solid rgba(187, 215, 236, 0.35);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
    }
    .aw-loader-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .aw-loader-sub {
        font-size: 0.84rem;
        color: #A1A1AA;
        margin-top: 2px;
    }
    .aw-bar-track {
        width: 100%;
        height: 10px;
        background: #23232A;
        border-radius: 999px;
        overflow: hidden;
        margin: 14px 0 10px 0;
        border: 1px solid #2E2E38;
    }
    .aw-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #7DD3FC 0%, #BBD7EC 100%);
        border-radius: 999px;
        transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .aw-loader-foot {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        color: #A1A1AA;
        font-variant-numeric: tabular-nums;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Helpers & Hopsworks Cached Loaders
# --------------------------------------------------------------------------- #
def _deg_to_compass(deg: float) -> str:
    if pd.isna(deg):
        return "N/A"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((float(deg) + 11.25) // 22.5) % 16]

def _weather_icon(rain_prob_pct: float, hum_val: float, hour_24: int) -> str:
    if rain_prob_pct >= 50:
        return "🌧️"
    is_night = hour_24 < 6 or hour_24 >= 19
    if hum_val > 72:
        return "☁️" if is_night else "⛅"
    return "🌙" if is_night else "🌤️"

def render_hourly_carousel(hourly_df: pd.DataFrame):
    records = []
    for _, row in hourly_df.iterrows():
        dt = pd.Timestamp(row["time"])
        pm25 = float(row.get("pm2_5", np.nan))
        aqi = pm25_to_aqi(pm25)
        rain_pct = float(row.get("rain_probability", 0.0)) * 100.0
        hum = float(row.get("humidity", 0.0))
        records.append(
            {
                "date_day": dt.strftime("%a, %b %d"),
                "time_str": dt.strftime("%I:%M %p"),
                "temp": f"{float(row.get('temperature', 0.0)):.1f}°",
                "icon": _weather_icon(rain_pct, hum, dt.hour),
                "aqi": f"{aqi['aqi']} ({aqi['category']})",
                "pm25": f"{pm25:.1f} µg/m³" if pd.notna(pm25) else "N/A",
                "wind": f"{float(row.get('wind_speed', 0.0)):.1f} m/s {_deg_to_compass(float(row.get('wind_direction', 0.0)))}",
                "humidity": f"{hum:.0f}%",
                "rain": f"{float(row.get('precipitation_mm', 0.0)):.2f} mm",
                "rain_prob": f"{rain_pct:.0f}%",
            }
        )

    data_json = json.dumps(records)
    carousel_html = f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700;800&display=swap');
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: "Source Sans 3", "Source Sans", "Segoe UI", system-ui, sans-serif;
        color: #F4F4F6;
        overflow: hidden;
      }}
      .carousel-shell {{
        display: flex;
        flex-direction: column;
        gap: 10px;
      }}
      .carousel-nav {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
      }}
      .nav-btn {{
        background: #BBD7EC;
        color: #0B0F19;
        border: 1.5px solid #D8ECFA;
        border-radius: 12px;
        padding: 9px 18px;
        font-family: inherit;
        font-size: 13.5px;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 4px 14px rgba(187, 215, 236, 0.18);
        transition: all 0.2s ease;
      }}
      .nav-btn:hover:not(:disabled) {{
        background: #D5E8F7;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(187, 215, 236, 0.28);
      }}
      .nav-btn:disabled {{
        background: #18181B;
        color: #52525B;
        border-color: #26262B;
        box-shadow: none;
        opacity: 0.55;
        cursor: not-allowed;
      }}
      .nav-pill {{
        flex: 1;
        text-align: center;
        padding: 7px 12px;
        background: #141417;
        border: 1px solid #26262B;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        color: #BBD7EC;
        font-variant-numeric: tabular-nums;
      }}
      .carousel-stage {{
        display: grid;
        grid-template-columns: 0.92fr 1.28fr 0.92fr;
        gap: 12px;
        align-items: stretch;
        min-height: 242px;
        touch-action: pan-y;
      }}
      @media (max-width: 820px) {{
        .carousel-stage {{
          grid-template-columns: 1fr;
        }}
        .side-slot {{
          display: none;
        }}
        .ice-card {{
          padding: 18px;
        }}
      }}
      @media (max-width: 520px) {{
        .carousel-nav {{
          gap: 6px;
        }}
        .nav-pill {{
          font-size: 11px;
          padding: 7px 6px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .nav-btn {{
          padding: 7px 10px;
          font-size: 12px;
          white-space: nowrap;
        }}
        .ice-card {{
          padding: 15px 16px;
          border-radius: 20px;
        }}
        .ice-header {{
          font-size: 13px;
          padding-bottom: 8px;
          margin-bottom: 10px;
        }}
        .ice-temp {{
          font-size: 38px;
        }}
        .ice-icon {{
          font-size: 34px;
        }}
        .ice-grid {{
          font-size: 12px;
          margin-top: 10px;
          gap: 5px 8px;
        }}
      }}
      .card-slot {{
        transition: transform 0.36s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.32s ease;
      }}
      .slide-next {{
        animation: slideFromRight 0.34s cubic-bezier(0.22, 1, 0.36, 1);
      }}
      .slide-prev {{
        animation: slideFromLeft 0.34s cubic-bezier(0.22, 1, 0.36, 1);
      }}
      @keyframes slideFromRight {{
        0% {{ opacity: 0.35; transform: translateX(28px) scale(0.97); }}
        100% {{ opacity: 1; transform: translateX(0) scale(1); }}
      }}
      @keyframes slideFromLeft {{
        0% {{ opacity: 0.35; transform: translateX(-28px) scale(0.97); }}
        100% {{ opacity: 1; transform: translateX(0) scale(1); }}
      }}
      .ice-card {{
        background: linear-gradient(145deg, #C6E0F5 0%, #BBD7EC 100%);
        color: #0F172A;
        border-radius: 24px;
        padding: 20px 22px;
        height: 100%;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.4);
      }}
      .ice-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 14px;
        font-weight: 600;
        color: #1E293B;
        border-bottom: 1px solid rgba(15, 23, 42, 0.12);
        padding-bottom: 10px;
        margin-bottom: 12px;
      }}
      .ice-mid {{
        display: flex;
        justify-content: space-between;
        align-items: center;
      }}
      .ice-temp {{
        font-size: 48px;
        font-weight: 800;
        line-height: 1.05;
        color: #0B0F19;
        letter-spacing: -0.03em;
      }}
      .ice-icon {{
        font-size: 40px;
      }}
      .ice-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px 12px;
        margin-top: 14px;
        font-size: 13px;
        color: #1E293B;
      }}
      .dark-card {{
        background: linear-gradient(145deg, #16161A 0%, #0E0E11 100%);
        color: #F4F4F6;
        border: 1px solid #26262B;
        border-radius: 22px;
        padding: 18px 18px;
        height: 100%;
        cursor: pointer;
        opacity: 0.9;
        transition: border-color 0.2s ease, opacity 0.2s ease, transform 0.2s ease;
      }}
      .dark-card:hover {{
        border-color: #3A3A44;
        opacity: 1;
        transform: translateY(-2px);
      }}
      .dark-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 13px;
        font-weight: 600;
        color: #A1A1AA;
        border-bottom: 1px solid #26262B;
        padding-bottom: 9px;
        margin-bottom: 11px;
      }}
      .dark-temp {{
        font-size: 36px;
        font-weight: 800;
        line-height: 1.05;
        color: #F4F4F6;
        letter-spacing: -0.03em;
      }}
      .dark-icon {{
        font-size: 32px;
      }}
      .dark-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 5px 10px;
        margin-top: 12px;
        font-size: 12px;
        color: #A1A1AA;
      }}
      .dark-grid b {{
        color: #E4E4E7;
      }}
      .empty-slot {{
        height: 100%;
      }}
    </style>

    <div class="carousel-shell">
      <div class="carousel-nav">
        <button id="prevBtn" class="nav-btn">◀ Prev Hour</button>
        <div id="navPill" class="nav-pill"></div>
        <button id="nextBtn" class="nav-btn">Next Hour ▶</button>
      </div>
      <div id="stage" class="carousel-stage">
        <div id="slotPrev" class="card-slot side-slot"></div>
        <div id="slotMain" class="card-slot"></div>
        <div id="slotNext" class="card-slot side-slot"></div>
      </div>
    </div>

    <script>
      const items = {data_json};
      let idx = 0;

      function cardHTML(item, isMain) {{
        if (!item) return '<div class="empty-slot"></div>';
        if (isMain) {{
          return `
            <div class="ice-card">
              <div class="ice-header">
                <span>${{item.date_day}}</span>
                <span>${{item.time_str}}</span>
              </div>
              <div class="ice-mid">
                <div class="ice-temp">${{item.temp}}</div>
                <div class="ice-icon">${{item.icon}}</div>
              </div>
              <div class="ice-grid">
                <div>AQI: <b>${{item.aqi}}</b></div>
                <div>PM2.5: <b>${{item.pm25}}</b></div>
                <div>Wind: <b>${{item.wind}}</b></div>
                <div>Humidity: <b>${{item.humidity}}</b></div>
                <div>Rain: <b>${{item.rain}}</b></div>
                <div>Rain Prob: <b>${{item.rain_prob}}</b></div>
              </div>
            </div>
          `;
        }}
        return `
          <div class="dark-card">
            <div class="dark-header">
              <span>${{item.date_day}}</span>
              <span>${{item.time_str}}</span>
            </div>
            <div class="ice-mid">
              <div class="dark-temp">${{item.temp}}</div>
              <div class="dark-icon">${{item.icon}}</div>
            </div>
            <div class="dark-grid">
              <div>AQI: <b>${{item.aqi}}</b></div>
              <div>PM2.5: <b>${{item.pm25}}</b></div>
              <div>Wind: <b>${{item.wind}}</b></div>
              <div>Humidity: <b>${{item.humidity}}</b></div>
              <div>Rain: <b>${{item.rain}}</b></div>
              <div>Rain Prob: <b>${{item.rain_prob}}</b></div>
            </div>
          </div>
        `;
      }}

      function triggerAnim(dir) {{
        const slots = [document.getElementById('slotPrev'), document.getElementById('slotMain'), document.getElementById('slotNext')];
        slots.forEach(el => {{
          el.classList.remove('slide-next', 'slide-prev');
          void el.offsetWidth;
          if (dir === 'next') el.classList.add('slide-next');
          if (dir === 'prev') el.classList.add('slide-prev');
        }});
      }}

      function render(dir = null) {{
        const prevItem = idx > 0 ? items[idx - 1] : null;
        const mainItem = items[idx];
        const nextItem = idx < items.length - 1 ? items[idx + 1] : null;

        const slotPrev = document.getElementById('slotPrev');
        const slotMain = document.getElementById('slotMain');
        const slotNext = document.getElementById('slotNext');

        slotPrev.innerHTML = cardHTML(prevItem, false);
        slotMain.innerHTML = cardHTML(mainItem, true);
        slotNext.innerHTML = cardHTML(nextItem, false);

        slotPrev.onclick = prevItem ? () => step(-1) : null;
        slotNext.onclick = nextItem ? () => step(1) : null;

        document.getElementById('navPill').innerText =
          `Hour ${{idx + 1}} of ${{items.length}} · ${{mainItem.date_day}} · ${{mainItem.time_str}}`;
        document.getElementById('prevBtn').disabled = (idx <= 0);
        document.getElementById('nextBtn').disabled = (idx >= items.length - 1);

        if (dir) triggerAnim(dir);
      }}

      function step(delta) {{
        const nextIdx = Math.max(0, Math.min(items.length - 1, idx + delta));
        if (nextIdx === idx) return;
        idx = nextIdx;
        render(delta > 0 ? 'next' : 'prev');
      }}

      document.getElementById('prevBtn').addEventListener('click', () => step(-1));
      document.getElementById('nextBtn').addEventListener('click', () => step(1));
      document.addEventListener('keydown', (e) => {{
        if (e.key === 'ArrowLeft') step(-1);
        if (e.key === 'ArrowRight') step(1);
      }});

      // Touch swipe support for mobile/tablet
      let touchStartX = null;
      const stageEl = document.getElementById('stage');
      stageEl.addEventListener('touchstart', (e) => {{
        touchStartX = e.changedTouches[0].screenX;
      }}, {{ passive: true }});
      stageEl.addEventListener('touchend', (e) => {{
        if (touchStartX === null) return;
        const dx = e.changedTouches[0].screenX - touchStartX;
        if (Math.abs(dx) > 40) step(dx < 0 ? 1 : -1);
        touchStartX = null;
      }}, {{ passive: true }});

      render();
    </script>
    """
    components.html(carousel_html, height=305)

def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if not val and hasattr(st, "secrets") and key in st.secrets:
        val = str(st.secrets[key])
    return (val or default).strip().strip('"').strip("'")

@st.cache_resource(show_spinner=False)
def connect_hopsworks():
    import hopsworks

    api_key = _get_secret("HOPSWORKS_API_KEY")
    project_name = _get_secret("HOPSWORKS_PROJECT")
    host = _get_secret("HOPSWORKS_HOST")
    if not api_key or not project_name:
        return None
    return hopsworks.login(host=host or None, project=project_name, api_key_value=api_key)

def _safe_read_fg(
    fs,
    name: str,
    version: int = 1,
    time_col: str | None = None,
    lookback_hours: int | None = None,
) -> pd.DataFrame:
    try:
        fg = fs.get_feature_group(name=name, version=version)
        if time_col and lookback_hours is not None:
            cutoff_utc = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=lookback_hours)
            try:
                df = fg.filter(fg[time_col] >= cutoff_utc).read(dataframe_type="pandas")
                if df is not None:
                    return df
            except Exception:
                pass
        df = fg.read(dataframe_type="pandas")
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _load_fg_cached(
    name: str,
    version: int = 1,
    time_col: str | None = None,
    lookback_hours: int | None = None,
) -> pd.DataFrame:
    project = connect_hopsworks()
    if project is None:
        return pd.DataFrame()
    fs = project.get_feature_store()
    return _safe_read_fg(
        fs,
        name=name,
        version=version,
        time_col=time_col,
        lookback_hours=lookback_hours,
    )

@st.cache_data(ttl=300, show_spinner=False)
def _load_models_meta_cached() -> pd.DataFrame:
    project = connect_hopsworks()
    if project is None:
        return pd.DataFrame()
    mr = project.get_model_registry()
    models_meta = []
    for metric, model_name in MODEL_NAMES.items():
        direction = "max" if metric == "rain_probability" else "min"
        try:
            m = mr.get_best_model(model_name, "validation_score", direction)
            metrics = getattr(m, "training_metrics", None) or getattr(m, "metrics", None) or {}
            models_meta.append(
                {
                    "Metric": metric,
                    "Model": model_name,
                    "Version": getattr(m, "version", "N/A"),
                    "Validation Score": round(float(metrics.get("validation_score", np.nan)), 4),
                    "Objective": "ROC-AUC (higher better)" if metric == "rain_probability" else "RMSE / Circular MAE (lower better)",
                }
            )
        except Exception:
            models_meta.append(
                {"Metric": metric, "Model": model_name, "Version": "N/A", "Validation Score": np.nan, "Objective": "N/A"}
            )
    return pd.DataFrame(models_meta)

def _render_loading_popup(placeholder, pct: int, step_label: str):
    placeholder.markdown(
        f"""
        <div class="aw-loader-backdrop">
          <div class="aw-loader-card">
            <div class="aw-loader-top">
              <div class="aw-loader-icon">🛰️</div>
              <div>
                <div class="aw-loader-title">Syncing AgentWeather Telemetry</div>
                <div class="aw-loader-sub">Loading all Hopsworks datasets once for this session</div>
              </div>
            </div>
            <div class="aw-bar-track">
              <div class="aw-bar-fill" style="width: {pct}%;"></div>
            </div>
            <div class="aw-loader-foot">
              <span>{step_label}</span>
              <span style="color:#BBD7EC; font-weight:700;">{pct}%</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def load_all_dashboard_data_once() -> dict[str, Any]:
    if "dashboard_data" in st.session_state:
        return st.session_state["dashboard_data"]

    popup = st.empty()
    _render_loading_popup(popup, 10, "Connecting to Hopsworks Feature Store...")
    project = connect_hopsworks()
    if project is None:
        popup.empty()
        return {"connected": False}

    now_naive_pkt = pd.Timestamp.now(tz=KARACHI_TZ).tz_localize(None)

    _render_loading_popup(popup, 25, "Loading last 30 days of weather & pollutant observations...")
    features_df = _load_fg_cached(
        WEATHER_FEATURE_GROUP_NAME,
        WEATHER_FEATURE_GROUP_VERSION,
        time_col="timestamp",
        lookback_hours=30 * 24,  # 30 days for Tab 4 EDA & SHAP
    ).copy()
    if not features_df.empty and "timestamp" in features_df.columns:
        features_df["timestamp"] = hopsworks_timestamps_to_karachi_naive(features_df["timestamp"])
        features_df = (
            features_df[features_df["timestamp"] >= now_naive_pkt - pd.Timedelta(days=30)]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    _render_loading_popup(popup, 45, "Loading 48-hour forecast ledger window...")
    ledger_df = _load_fg_cached(
        "forecast_ledger",
        1,
        time_col="time",
        lookback_hours=48,  # 48h buffer ensures full 24h upcoming horizon is always present
    ).copy()
    if not ledger_df.empty and "time" in ledger_df.columns:
        ledger_df["time"] = hopsworks_timestamps_to_karachi_naive(ledger_df["time"])
        ledger_df = ledger_df[ledger_df["time"] >= now_naive_pkt - pd.Timedelta(hours=48)]
        if "ingest_time_ns" in ledger_df.columns:
            ledger_df = ledger_df.sort_values("ingest_time_ns").drop_duplicates(subset=["time"], keep="last")
        ledger_df = ledger_df.sort_values("time").reset_index(drop=True)

    _render_loading_popup(popup, 62, "Loading recent meteorological news bulletins...")
    reports_df = _load_fg_cached(
        "weather_reports",
        1,
        time_col="time",
        lookback_hours=7 * 24,  # 7 days ensures latest daily_full_day & alert reports are always found
    ).copy()
    if not reports_df.empty and "time" in reports_df.columns:
        reports_df["time"] = hopsworks_timestamps_to_karachi_naive(reports_df["time"])
        reports_df = reports_df[reports_df["time"] >= now_naive_pkt - pd.Timedelta(days=7)]
        sort_col = "ingest_time_ns" if "ingest_time_ns" in reports_df.columns else "time"
        reports_df = reports_df.sort_values(sort_col).reset_index(drop=True)

    _render_loading_popup(popup, 78, "Loading 7-day LLM audit logs & drift history...")
    calls_df = _load_fg_cached(
        "agent_call_log",
        1,
        time_col="time",
        lookback_hours=7 * 24,  # 7 days of LLM telemetry
    ).copy()
    if not calls_df.empty and "time" in calls_df.columns:
        calls_df["time"] = hopsworks_timestamps_to_karachi_naive(calls_df["time"])
        calls_df = (
            calls_df[calls_df["time"] >= now_naive_pkt - pd.Timedelta(days=7)]
            .sort_values("time", ascending=False)
            .reset_index(drop=True)
        )

    drift_df = _load_fg_cached(
        "drift_log",
        1,
        time_col="time",
        lookback_hours=30 * 24,  # 30 days so Retrain Status accurately tracks last retrain date
    ).copy()
    if not drift_df.empty and "time" in drift_df.columns:
        drift_df["time"] = hopsworks_timestamps_to_karachi_naive(drift_df["time"])
        drift_df = (
            drift_df[drift_df["time"] >= now_naive_pkt - pd.Timedelta(days=30)]
            .sort_values("time", ascending=False)
            .reset_index(drop=True)
        )

    _render_loading_popup(popup, 92, "Fetching registered model metrics...")
    models_meta_df = _load_models_meta_cached().copy()

    _render_loading_popup(popup, 100, "Dashboard ready!")
    bundle = {
        "connected": True,
        "features": features_df,
        "ledger": ledger_df,
        "reports": reports_df,
        "calls": calls_df,
        "drift": drift_df,
        "models_meta": models_meta_df,
    }
    st.session_state["dashboard_data"] = bundle
    popup.empty()
    return bundle

@st.cache_resource(show_spinner=False)
def _load_model_bundle_cached(metric: str):
    project = connect_hopsworks()
    if project is None:
        return None
    name = MODEL_NAMES[metric]
    direction = "max" if metric == "rain_probability" else "min"
    mr = project.get_model_registry()
    model_ref = mr.get_best_model(name, "validation_score", direction)
    return joblib.load(Path(model_ref.download()) / "model.pkl")

@st.cache_data(ttl=300, show_spinner=False)
def compute_shap_for_metric(metric: str, _features_sample: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    if _features_sample is None or _features_sample.empty:
        return None, "No feature data available for SHAP."
    try:
        bundle = _load_model_bundle_cached(metric)
        if not bundle:
            return None, "Could not connect to Hopsworks Model Registry."
        model_obj = bundle["model"]
        scaler = bundle.get("scaler") or (model_obj if isinstance(model_obj, dict) else {})

        feature_cols = list(scaler.get("feature_cols", []))
        if not feature_cols:
            return None, f"Model '{MODEL_NAMES[metric]}' has no saved feature_cols metadata."

        aligned = _features_sample.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
        X_raw = aligned.to_numpy(dtype=float)
        if X_raw.shape[0] < 3:
            return None, "Not enough feature rows to compute SHAP."

        col_meds = np.nanmedian(X_raw, axis=0)
        col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)

        raw_impute = scaler.get("impute_med", col_meds)
        impute_med = np.asarray(raw_impute, dtype=float)
        if impute_med.shape != (len(feature_cols),):
            impute_med = col_meds
        impute_med = np.where(np.isfinite(impute_med), impute_med, col_meds)

        x_mean = np.asarray(scaler.get("x_mean", np.zeros(len(feature_cols))), dtype=float)
        if x_mean.shape != (len(feature_cols),):
            x_mean = np.zeros(len(feature_cols))
        x_mean = np.where(np.isfinite(x_mean), x_mean, 0.0)

        x_std = np.asarray(scaler.get("x_std", np.ones(len(feature_cols))), dtype=float)
        if x_std.shape != (len(feature_cols),):
            x_std = np.ones(len(feature_cols))
        x_std = np.where((~np.isfinite(x_std)) | (x_std == 0.0), 1.0, x_std)

        X_imp = np.where(np.isfinite(X_raw), X_raw, np.broadcast_to(impute_med, X_raw.shape))
        X_std = np.nan_to_num((X_imp - x_mean) / x_std, nan=0.0, posinf=0.0, neginf=0.0)

        def _predict_fn(X_in: np.ndarray) -> np.ndarray:
            X_in = np.asarray(X_in, dtype=float)
            if isinstance(model_obj, dict) and model_obj.get("model_type") == "sarimax":
                from model_training.metrics.base_metric import forecast_sarimax
                raw_back = X_in * x_std + x_mean
                return np.asarray([forecast_sarimax(model_obj, row.reshape(1, -1))[0] for row in raw_back], dtype=float)
            if isinstance(model_obj, dict) and "sin" in model_obj and "cos" in model_obj:
                return np.asarray(model_obj["sin"].predict(X_in), dtype=float).reshape(-1)
            if isinstance(model_obj, dict) and "poly" in model_obj and "model" in model_obj:
                raw_back = X_in * x_std + x_mean
                X_poly = model_obj["poly"].transform(raw_back)
                px_mean = np.asarray(model_obj["poly_x_mean"], dtype=float)
                px_std = np.asarray(model_obj["poly_x_std"], dtype=float)
                px_std = np.where(px_std == 0.0, 1.0, px_std)
                return np.asarray(model_obj["model"].predict((X_poly - px_mean) / px_std), dtype=float).reshape(-1)

            input_shape = getattr(model_obj, "input_shape", None)
            if isinstance(input_shape, tuple) and len(input_shape) == 3:
                lookback = int(input_shape[1])
                X_3d = np.repeat(X_in[:, None, :], lookback, axis=1)
                return np.asarray(model_obj.predict(X_3d, verbose=0), dtype=float).reshape(-1)

            if metric == "rain_probability" and hasattr(model_obj, "predict_proba"):
                return np.asarray(model_obj.predict_proba(X_in)[:, 1], dtype=float).reshape(-1)
            return np.asarray(model_obj.predict(X_in), dtype=float).reshape(-1)

        n_bg = min(12, max(2, len(X_std) // 3))
        try:
            bg = shap.kmeans(X_std, n_bg)
        except Exception:
            bg = X_std[-n_bg:]

        explainer = shap.KernelExplainer(_predict_fn, bg)
        sample_eval = X_std[-min(20, len(X_std)):]
        shap_vals = explainer.shap_values(sample_eval, nsamples=60)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]

        sv_arr = np.asarray(shap_vals, dtype=float)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 0]
        elif sv_arr.ndim == 1:
            sv_arr = sv_arr.reshape(1, -1)

        mean_abs_shap = np.abs(sv_arr).mean(axis=0).reshape(-1)
        if len(mean_abs_shap) != len(feature_cols):
            return None, f"SHAP output shape mismatch for '{MODEL_NAMES[metric]}'."

        df_imp = pd.DataFrame({"Feature": feature_cols, "Mean |SHAP|": mean_abs_shap}).sort_values(
            "Mean |SHAP|", ascending=True
        )
        return df_imp, None
    except Exception as exc:
        return None, f"Could not compute SHAP for '{MODEL_NAMES.get(metric, metric)}': {exc}" 

# --------------------------------------------------------------------------- #
# Live Countdown Widget (:20 Hourly & 07:50 AM PKT Daily)
# --------------------------------------------------------------------------- #
def render_live_countdown_banner(last_hourly_str: str, last_daily_str: str):
    html = f"""
    <style>
      @import url('https://googleapis.com');
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
      .timer-wrap {{
        font-family: 'Source Sans 3', 'Source Sans', 'Segoe UI', system-ui, sans-serif;
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }}
      .timer-card {{
        background: #18181B;
        border: 1px solid #26262B;
        border-radius: 18px;
        padding: 13px 18px;
        color: #F4F4F6;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        min-width: 0;
        transition: border-color 0.3s ease;
      }}
      .timer-card.running {{
        border-color: rgba(251, 191, 36, 0.55);
      }}
      .timer-title {{
        font-size: 11.5px;
        color: #E4E4E7;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 700;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .timer-digits {{
        font-family: 'Source Sans 3', 'Source Sans', 'Segoe UI', system-ui, sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 21px;
        font-weight: 800;
        color: #BBD7EC;
        margin: 2px 0;
        white-space: nowrap;
      }}
      .timer-card.running .timer-digits {{
        color: #FCD34D;
      }}
      .timer-sub {{
        font-size: 11.5px;
        color: #9CA3AF;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .timer-ico {{
        background: #232329;
        padding: 9px 11px;
        border-radius: 12px;
        font-size: 18px;
        flex-shrink: 0;
      }}
      @media (max-width: 640px) {{
        .timer-wrap {{ gap: 8px; }}
        .timer-card {{ padding: 10px 11px; border-radius: 14px; }}
        .timer-title {{ font-size: 9.5px; }}
        .timer-digits {{ font-size: 16px; }}
        .timer-sub {{ font-size: 10px; }}
        .timer-ico {{ display: none; }}
      }}
    </style>
    <div class="timer-wrap">
      <div id="hourly-card" class="timer-card">
        <div style="min-width:0; flex:1;">
          <div class="timer-title">⚡ Hourly LangGraph Pipeline (:20 Trigger · ~20m Runtime)</div>
          <div id="hourly-timer" class="timer-digits">--h --m --s</div>
          <div id="hourly-sub" class="timer-sub">Last sync: <span style="color:#E4E4E7;">{last_hourly_str}</span></div>
        </div>
        <div class="timer-ico">🛰️</div>
      </div>
      <div id="daily-card" class="timer-card">
        <div style="min-width:0; flex:1;">
          <div class="timer-title">🗓️ Daily Training & Report (07:50 AM PKT · ~20m Runtime)</div>
          <div id="daily-timer" class="timer-digits">--h --m --s</div>
          <div id="daily-sub" class="timer-sub">Last report: <span style="color:#E4E4E7;">{last_daily_str}</span></div>
        </div>
        <div class="timer-ico">🧠</div>
      </div>
    </div>
    <script>
      function fmt(ms) {{
        const s = Math.max(0, Math.floor(ms / 1000));
        const hrs = String(Math.floor(s / 3600)).padStart(2, '0');
        const mins = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
        const secs = String(s % 60).padStart(2, '0');
        return `${{hrs}}h ${{mins}}m ${{secs}}s`;
      }}

      function updateTimers() {{
        const now = new Date();
        const utcMs = now.getTime() + (now.getTimezoneOffset() * 60000);
        const pktNow = new Date(utcMs + (5 * 3600000));
        const minNow = pktNow.getMinutes();

        // 1. Hourly Pipeline: Triggers at :20, finishes upload around :40
        const hCard = document.getElementById('hourly-card');
        const hDigits = document.getElementById('hourly-timer');
        const hSub = document.getElementById('hourly-sub');

        if (minNow >= 20 && minNow < 40) {{
          const finishHourly = new Date(pktNow);
          finishHourly.setMinutes(40, 0, 0);
          hCard.classList.add('running');
          hDigits.innerText = `Running · Ready in ${{fmt(finishHourly - pktNow)}}`;
          hSub.innerHTML = `<span style="color:#FCD34D;">GitHub Actions executing & uploading to Hopsworks (:20 → :40)</span>`;
        }} else {{
          const nextHourly = new Date(pktNow);
          nextHourly.setMinutes(20, 0, 0);
          if (pktNow >= nextHourly) nextHourly.setHours(nextHourly.getHours() + 1);
          hCard.classList.remove('running');
          hDigits.innerText = fmt(nextHourly - pktNow);
          hSub.innerHTML = `Triggers at :20, uploads by :40 · Last: <span style="color:#E4E4E7;">{last_hourly_str}</span>`;
        }}

        // 2. Daily Pipeline: Triggers at 07:50 AM PKT, finishes upload around 08:10 AM PKT
        const dCard = document.getElementById('daily-card');
        const dDigits = document.getElementById('daily-timer');
        const dSub = document.getElementById('daily-sub');

        const startDailyToday = new Date(pktNow);
        startDailyToday.setHours(7, 50, 0, 0);
        const endDailyToday = new Date(pktNow);
        endDailyToday.setHours(8, 10, 0, 0);

        if (pktNow >= startDailyToday && pktNow < endDailyToday) {{
          dCard.classList.add('running');
          dDigits.innerText = `Running · Ready in ${{fmt(endDailyToday - pktNow)}}`;
          dSub.innerHTML = `<span style="color:#FCD34D;">Training models & publishing bulletin (07:50 → 08:10 AM PKT)</span>`;
        }} else {{
          const nextDaily = new Date(startDailyToday);
          if (pktNow >= endDailyToday) nextDaily.setDate(nextDaily.getDate() + 1);
          dCard.classList.remove('running');
          dDigits.innerText = fmt(nextDaily - pktNow);
          dSub.innerHTML = `Triggers 07:50 AM, ready ~08:10 AM · Last: <span style="color:#E4E4E7;">{last_daily_str}</span>`;
        }}
      }}
      updateTimers();
      setInterval(updateTimers, 1000);
    </script>
    """
    components.html(html, height=112)



# --------------------------------------------------------------------------- #
# Interactive Node-Graph Renderer for System Modules Tab
# --------------------------------------------------------------------------- #
def render_node_graph_ui(
    latest_feat, latest_fc, active_alerts: list[dict], latest_rep, latest_drift, models_count: int
):
    ingest_sub = (
        f"Last: {pd.Timestamp(latest_feat['timestamp']).strftime('%I:%M %p')} · PM2.5 {latest_feat['pm2_5']:.0f}"
        if latest_feat is not None
        else "Awaiting run"
    )
    fc_sub = (
        f"Target: {pd.Timestamp(latest_fc['time']).strftime('%b %d %I:%M %p')}"
        if latest_fc is not None
        else "Awaiting run"
    )
    alert_sub = (
        f"{len(active_alerts)} Hazard(s) Triggered"
        if active_alerts
        else "0 Hazards · All Clear"
    )
    alert_color = "#F59E0B" if active_alerts else "#10B981"

    rep_sub = (
        f"{latest_rep.get('report_type')} ({latest_rep.get('report_source')})"
        if latest_rep is not None
        else "Daily 7:50 AM / On Alert"
    )
    drift_triggered = latest_drift is not None and str(latest_drift.get("trigger_retrain")) == "True"
    drift_sub = (
        f"Groups: {latest_drift.get('feature_drift_count', 0)} · Models: {latest_drift.get('model_drift_count', 0)}"
        if latest_drift is not None
        else "Monitoring 45 metrics"
    )
    drift_color = "#EF4444" if drift_triggered else "#10B981"
    retrain_sub = "Triggered by Drift!" if drift_triggered else f"Idle · {models_count} Active Models"

    graph_html = f"""
    <div style="font-family:'Source Sans', 'Segoe UI', system-ui, sans-serif; background:#141417; border:1px solid #26262B; border-radius:24px; padding:24px; color:#F4F4F6; overflow-x:auto; -webkit-overflow-scrolling:touch;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:18px;">
        <div>
          <span style="font-size:16px; font-weight:700; color:#F8FAFC;">LangGraph State Machine & Pipeline Topology</span>
          <div style="font-size:12px; color:#8E8E98;">Solid arrows = mandatory hourly flow · Dashed arrows = conditional state-triggered branches</div>
        </div>
        <div style="display:flex; gap:14px; font-size:12px;">
          <span><span style="color:#10B981;">●</span> Healthy / Active</span>
          <span><span style="color:#F59E0B;">●</span> Conditional Branch</span>
        </div>
      </div>

      <svg viewBox="0 0 1200 330" width="100%" style="min-width:940px; height:auto; display:block;">
        <defs>
          <marker id="arrow-solid" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
            <path d="M0,0 L0,6 L9,3 z" fill="#BBD7EC" />
          </marker>
          <marker id="arrow-dash" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
            <path d="M0,0 L0,6 L9,3 z" fill="#F59E0B" />
          </marker>
        </defs>

        <!-- Main Horizontal Edges -->
        <line x1="205" y1="90" x2="250" y2="90" stroke="#BBD7EC" stroke-width="2.5" marker-end="url(#arrow-solid)" />
        <line x1="450" y1="90" x2="495" y2="90" stroke="#BBD7EC" stroke-width="2.5" marker-end="url(#arrow-solid)" />
        <line x1="695" y1="90" x2="740" y2="90" stroke="#BBD7EC" stroke-width="2.5" marker-end="url(#arrow-solid)" />

        <!-- Conditional Edge: Alert -> Weather Report (Down-Right) -->
        <path d="M 595 145 L 595 245 L 642 245" fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-dasharray="6,5" marker-end="url(#arrow-dash)" />
        <text x="470" y="205" fill="#F59E0B" font-size="11" font-weight="600">If Alert State Changed</text>

        <!-- Weather Report -> Drift -->
        <path d="M 860 245 L 892 245 L 892 150" fill="none" stroke="#BBD7EC" stroke-width="2" stroke-dasharray="4,4" marker-end="url(#arrow-solid)" />

        <!-- Conditional Edge: Drift -> Retraining -->
        <line x1="940" y1="90" x2="1015" y2="90" stroke="#F59E0B" stroke-width="2.2" stroke-dasharray="6,5" marker-end="url(#arrow-dash)" />
        <text x="978" y="75" text-anchor="middle" fill="#F59E0B" font-size="11" font-weight="600">If Drift</text>

        <!-- NODE 1: INGESTION -->
        <g transform="translate(10, 35)">
          <rect width="195" height="110" rx="18" fill="#18181B" stroke="#38BDF8" stroke-width="1.8"/>
          <circle cx="175" cy="20" r="5" fill="#10B981"/>
          <text x="16" y="28" fill="#BBD7EC" font-size="11" font-weight="700">NODE 1 · :20 HOURLY</text>
          <text x="16" y="52" fill="#F4F4F6" font-size="15" font-weight="700">Feature Ingestion</text>
          <text x="16" y="73" fill="#9CA3AF" font-size="11">Open-Meteo + OpenAQ</text>
          <text x="16" y="94" fill="#38BDF8" font-size="11" font-weight="600">{ingest_sub}</text>
        </g>

        <!-- NODE 2: FORECAST -->
        <g transform="translate(255, 35)">
          <rect width="195" height="110" rx="18" fill="#18181B" stroke="#38BDF8" stroke-width="1.8"/>
          <circle cx="175" cy="20" r="5" fill="#10B981"/>
          <text x="16" y="28" fill="#BBD7EC" font-size="11" font-weight="700">NODE 2 · INFERENCE</text>
          <text x="16" y="52" fill="#F4F4F6" font-size="15" font-weight="700">Forecast Agent</text>
          <text x="16" y="73" fill="#9CA3AF" font-size="11">8 Models · 24h Horizon</text>
          <text x="16" y="94" fill="#38BDF8" font-size="11" font-weight="600">{fc_sub}</text>
        </g>

        <!-- NODE 3: ALERT -->
        <g transform="translate(500, 35)">
          <rect width="195" height="110" rx="18" fill="#18181B" stroke="{alert_color}" stroke-width="1.8"/>
          <circle cx="175" cy="20" r="5" fill="{alert_color}"/>
          <text x="16" y="28" fill="#BBD7EC" font-size="11" font-weight="700">NODE 3 · RULE ENGINE</text>
          <text x="16" y="52" fill="#F4F4F6" font-size="15" font-weight="700">Alert Agent</text>
          <text x="16" y="73" fill="#9CA3AF" font-size="11">6-Metric Hazard Rules</text>
          <text x="16" y="94" fill="{alert_color}" font-size="11" font-weight="600">{alert_sub}</text>
        </g>

        <!-- NODE 4: WEATHER REPORT (Conditional / Daily) -->
        <g transform="translate(648, 190)">
          <rect width="212" height="114" rx="18" fill="#BBD7EC" stroke="#E0F2FE" stroke-width="2"/>
          <text x="16" y="28" fill="#1E293B" font-size="11" font-weight="800">NODE 4 · GROQ + FALLBACK</text>
          <text x="16" y="53" fill="#0B0F19" font-size="15" font-weight="800">Weather Report Agent</text>
          <text x="16" y="75" fill="#334155" font-size="11" font-weight="500">24h Bulletin & Alert Merge</text>
          <text x="16" y="97" fill="#0F172A" font-size="11" font-weight="700">{rep_sub}</text>
        </g>

        <!-- NODE 5: DRIFT DETECTION -->
        <g transform="translate(745, 35)">
          <rect width="195" height="110" rx="18" fill="#18181B" stroke="{drift_color}" stroke-width="1.8"/>
          <circle cx="175" cy="20" r="5" fill="{drift_color}"/>
          <text x="16" y="28" fill="#BBD7EC" font-size="11" font-weight="700">NODE 5 · MONITOR</text>
          <text x="16" y="52" fill="#F4F4F6" font-size="15" font-weight="700">Drift Agent</text>
          <text x="16" y="73" fill="#9CA3AF" font-size="11">Data Shift + Model RMSE</text>
          <text x="16" y="94" fill="{drift_color}" font-size="11" font-weight="600">{drift_sub}</text>
        </g>

        <!-- NODE 6: RETRAINING -->
        <g transform="translate(1020, 35)">
          <rect width="165" height="110" rx="18" fill="#18181B" stroke="#A78BFA" stroke-width="1.8"/>
          <text x="14" y="28" fill="#C4B5FD" font-size="10" font-weight="700">NODE 6 · 07:50 AM</text>
          <text x="14" y="52" fill="#F4F4F6" font-size="14" font-weight="700">Model Training</text>
          <text x="14" y="73" fill="#9CA3AF" font-size="11">Champion/Challenger</text>
          <text x="14" y="94" fill="#C4B5FD" font-size="10" font-weight="600">{retrain_sub}</text>
        </g>
      </svg>
    </div>
    """
    components.html(graph_html, height=445)

# --------------------------------------------------------------------------- #
# Load Hopsworks Data & Top Header
# --------------------------------------------------------------------------- #
data = load_all_dashboard_data_once()

now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
col_head1, col_head2 = st.columns([5, 1])
with col_head1:
    st.markdown(
        f"""
        <div class="topbar">
          <div class="city-pill">
            <span style="background:#232329; padding:7px 10px; border-radius:12px;">📍</span>
            <span>Karachi, Pakistan</span>
            <span style="color:#A1A1AA; font-weight:400; font-size:0.9rem;">· 24.86°N, 67.00°E</span>
          </div>
          <div style="display:flex; align-items:center; gap:12px;">
            <span class="status-pill">● Hopsworks Live Sync</span>
            <span style="color:#A1A1AA; font-size:0.88rem;">{now_pkt.strftime('%a, %d %b · %I:%M %p PKT')}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_head2:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("dashboard_data", None)
        st.rerun()

if not data.get("connected"):
    st.error("Hopsworks credentials (`HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`) are not set.")
    st.stop()

features_df: pd.DataFrame = data["features"]
ledger_df: pd.DataFrame = data["ledger"]
reports_df: pd.DataFrame = data["reports"]
calls_df: pd.DataFrame = data["calls"]
drift_df: pd.DataFrame = data["drift"]
models_meta_df: pd.DataFrame = data["models_meta"]

last_hourly_str = (
    pd.Timestamp(features_df["timestamp"].iloc[-1]).strftime("%b %d, %I:%M %p PKT")
    if not features_df.empty
    else "No runs yet"
)
daily_reports = (
    reports_df[reports_df["report_type"] == "daily_full_day"]
    if not reports_df.empty and "report_type" in reports_df.columns
    else reports_df
)
last_daily_str = (
    pd.Timestamp(daily_reports["time"].iloc[-1]).strftime("%b %d, %I:%M %p PKT")
    if not daily_reports.empty
    else "Pending 07:50 AM run"
)

render_live_countdown_banner(last_hourly_str, last_daily_str)

global_fc_dict = {}
if not ledger_df.empty:
    _latest_fc_row = ledger_df.iloc[-1]
    global_fc_dict = {
        m: float(_latest_fc_row[m])
        for m in MODEL_NAMES
        if m in _latest_fc_row and pd.notna(_latest_fc_row[m])
    }
global_active_alerts = run_alert_agent(global_fc_dict) if global_fc_dict else []
n_alerts = len(global_active_alerts)

# --------------------------------------------------------------------------- #
# Navigation Tabs
# --------------------------------------------------------------------------- #
alert_tab_label = (
    f"🚨 Agent Activity & Thresholds · {n_alerts} Active Alert{'s' if n_alerts != 1 else ''}"
    if n_alerts > 0
    else "🚨 Agent Activity & Thresholds"
)

NAV_TABS = [
    "🌦️ Today's 24h Overview & Report",
    "🕸️ System Modules Graph",
    alert_tab_label,
    "📊 EDA & SHAP Explainability",
    "📉 Drift & Model Health",
]

# Keep active_nav_tab valid if alert count changes between reruns
if st.session_state.get("active_nav_tab") not in NAV_TABS:
    if str(st.session_state.get("active_nav_tab", "")).startswith("🚨 Agent Activity & Thresholds"):
        st.session_state["active_nav_tab"] = alert_tab_label
    else:
        st.session_state["active_nav_tab"] = NAV_TABS[0]

# Show clickable alert pill when alerts exist and user isn't already on that tab
if n_alerts > 0 and st.session_state.get("active_nav_tab") != alert_tab_label:
    alert_word = "Alert" if n_alerts == 1 else "Alerts"
    if st.button(
        f"🔴 {n_alerts} Active {alert_word} Triggered — Open Agent Activity & Thresholds Tab or Click Here →",
        type="primary",
        key="jump_to_alerts_btn",
    ):
        st.session_state["active_nav_tab"] = alert_tab_label
        st.rerun()

active_tab = st.radio(
    "Navigation",
    options=NAV_TABS,
    horizontal=True,
    label_visibility="collapsed",
    key="active_nav_tab",
)
# =========================================================================== #
# TAB 1: REFERENCE-STYLE BENTO DASHBOARD & EDITORIAL REPORT
# =========================================================================== #
if active_tab == NAV_TABS[0]:
    if ledger_df.empty:
        st.warning("No 24-hour predictions found in `forecast_ledger` yet.")
    else:
        # Fetch all 24 hours together from next hour up to the 24th hour from current PKT hour
        now_naive = now_pkt.tz_localize(None)
        current_hour_dt = now_naive.floor("h")
        end_24h_dt = current_hour_dt + pd.Timedelta(hours=24)

        hourly_24_df = (
            ledger_df[(ledger_df["time"] > current_hour_dt) & (ledger_df["time"] <= end_24h_dt)]
            .sort_values("time")
            .head(24)
            .reset_index(drop=True)
        )

        if len(hourly_24_df) < 24:
            expected_hours = pd.date_range(
                start=current_hour_dt + pd.Timedelta(hours=1),
                end=end_24h_dt,
                freq="1h",
            )
            present_hours = pd.DatetimeIndex(
                pd.to_datetime(hourly_24_df["time"]).dt.floor("h")
            )
            missing_hours = expected_hours.difference(present_hours)
            missing_str = ", ".join(
                ts.strftime("%b %d, %I:%M %p PKT") for ts in missing_hours
            )

            # Pipeline triggers at :20 and takes ~20 mins to upload (completes at :40)
            trigger_pkt = now_pkt.replace(minute=20, second=0, microsecond=0)
            ready_pkt = now_pkt.replace(minute=40, second=0, microsecond=0)
            if now_pkt >= ready_pkt:
                trigger_pkt += pd.Timedelta(hours=1)
                ready_pkt += pd.Timedelta(hours=1)

            trigger_epoch_ms = int(trigger_pkt.timestamp() * 1000)
            ready_epoch_ms = int(ready_pkt.timestamp() * 1000)
            ready_time_label = ready_pkt.strftime("%I:%M %p PKT")

            missing_banner_html = f"""
            <style>
              * {{ box-sizing: border-box; }}
              body {{
                margin: 0;
                padding: 0;
                background: transparent;
                font-family: "Source Sans", "Segoe UI", system-ui, sans-serif;
              }}
              .missing-alert {{
                background: rgba(56, 189, 248, 0.12);
                border: 1px solid rgba(187, 215, 236, 0.35);
                border-radius: 14px;
                padding: 13px 16px;
                color: #E0F2FE;
                font-size: 14px;
                line-height: 1.55;
              }}
              .missing-alert b {{
                color: #FFFFFF;
              }}
              .timer-highlight {{
                color: #BBD7EC;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
              }}
              .running-badge {{
                color: #FCD34D;
                font-weight: 700;
              }}
              .refresh-ready {{
                color: #6EE7B7;
                font-weight: 700;
              }}
            </style>
            <div class="missing-alert">
              <div>
                ℹ️ Missing <b>{missing_str}</b> data — the GitHub Actions pipeline triggers at the <b>20th minute</b> of each hour and takes <b>~20 mins</b> to finish uploading to Hopsworks (ready around <b>{ready_time_label}</b>).
              </div>
              <div id="missing-status-line" style="margin-top: 4px;">
                Missing data will be populated in <span id="missing-countdown" class="timer-highlight">--m --s</span>
              </div>
            </div>
            <script>
              const triggerMs = {trigger_epoch_ms};
              const readyMs = {ready_epoch_ms};
              const statusLine = document.getElementById("missing-status-line");

              function formatMinSec(ms) {{
                const totalSecs = Math.max(0, Math.floor(ms / 1000));
                const mins = Math.floor(totalSecs / 60);
                const secs = String(totalSecs % 60).padStart(2, "0");
                return `${{mins}}m ${{secs}}s`;
              }}

              function tickMissingTimer() {{
                const nowMs = Date.now();
                if (nowMs >= readyMs) {{
                  statusLine.innerHTML = '<span class="refresh-ready">✅ Click the Refresh Data button to populate full data</span>';
                  return;
                }}
                if (nowMs >= triggerMs) {{
                  statusLine.innerHTML = `<span class="running-badge">⚙️ Pipeline currently running & uploading to Hopsworks</span> · Missing data will be populated in <span class="timer-highlight">${{formatMinSec(readyMs - nowMs)}}</span>`;
                }} else {{
                  statusLine.innerHTML = `⏳ Starts at :20 (in ${{formatMinSec(triggerMs - nowMs)}}) · Missing data will be populated in <span class="timer-highlight">${{formatMinSec(readyMs - nowMs)}}</span>`;
                }}
              }}

              tickMissingTimer();
              setInterval(tickMissingTimer, 1000);
            </script>
            """
            components.html(missing_banner_html, height=84)

        latest_fc = hourly_24_df.iloc[-1]
        pm25_val = float(latest_fc.get("pm2_5", np.nan))
        aqi_info = pm25_to_aqi(pm25_val)

        temp_val = float(latest_fc.get("temperature", 0.0))
        hum_val = float(latest_fc.get("humidity", 0.0))
        precip_val = float(latest_fc.get("precipitation_mm", 0.0))
        rain_prob_pct = float(latest_fc.get("rain_probability", 0.0)) * 100.0
        uv_val = float(latest_fc.get("uv_index", 0.0))
        wind_spd = float(latest_fc.get("wind_speed", 0.0))
        wind_deg = float(latest_fc.get("wind_direction", 0.0))
        wind_compass = _deg_to_compass(wind_deg)

        # Top Row: Smooth Sliding 24h Carousel (Black Prev | Ice-Blue Main | Black Next) + Rain Curve
        col_carousel, col_rain = st.columns([3.35, 1.35], gap="medium")

        with col_carousel:
            render_hourly_carousel(hourly_24_df)

        with col_rain:
            st.markdown('<div class="bento-title">Chance Of Rain & Precip</div>', unsafe_allow_html=True)
            rain_24 = hourly_24_df.copy()
            fig_rain = go.Figure()
            fig_rain.add_trace(
                go.Bar(
                    x=rain_24["time"].dt.strftime("%I%p"),
                    y=rain_24["rain_probability"] * 100.0,
                    marker_color="rgba(187, 215, 236, 0.22)",
                    width=0.22,
                    name="Prob %",
                )
            )
            fig_rain.add_trace(
                go.Scatter(
                    x=rain_24["time"].dt.strftime("%I%p"),
                    y=rain_24["rain_probability"] * 100.0,
                    mode="lines+markers",
                    line=dict(color="#BBD7EC", width=3, shape="spline"),
                    marker=dict(size=6, color="#BBD7EC"),
                    name="Curve",
                )
            )
            fig_rain.update_layout(
                paper_bgcolor="#18181B",
                plot_bgcolor="#18181B",
                height=168,
                margin=dict(l=8, r=8, t=8, b=8),
                showlegend=False,
                yaxis=dict(range=[0, 105], showgrid=True, gridcolor="#25252B", ticksuffix="%", tickfont=dict(size=10, color="#8E8E98")),
                xaxis=dict(showgrid=False, tickfont=dict(size=10, color="#8E8E98")),
            )
            st.plotly_chart(fig_rain, use_container_width=True)

        # Second Row: "24-Hour Forecast Overview" Bento Cards (All 6 Metrics Including Temperature)
        st.markdown("<h4 style='margin: 1rem 0 0.6rem 0; color:#F4F4F6;'>24-Hour Forecast Overview</h4>", unsafe_allow_html=True)

        temp_series = pd.to_numeric(hourly_24_df.get("temperature", pd.Series([temp_val])), errors="coerce").dropna()
        temp_min = float(temp_series.min()) if not temp_series.empty else temp_val
        temp_max = float(temp_series.max()) if not temp_series.empty else temp_val
        temp_avg = float(temp_series.mean()) if not temp_series.empty else temp_val
        time_labels_24 = hourly_24_df["time"].dt.strftime("%I %p").tolist()

        r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")
        with r1_c1:
            fig_t = go.Figure(
                go.Scatter(
                    x=time_labels_24,
                    y=pd.to_numeric(hourly_24_df["temperature"], errors="coerce").tolist(),
                    mode="lines+markers",
                    line=dict(color="#BBD7EC", width=2.5, shape="spline"),
                    marker=dict(size=4, color="#BBD7EC"),
                    fill="tozeroy",
                    fillcolor="rgba(187, 215, 236, 0.14)",
                    hovertemplate="%{x}: %{y:.1f}°C<extra></extra>",
                )
            )
            fig_t.update_layout(
                title=dict(text="24h Temperature Curve (°C)", font=dict(size=12, color="#A1A1AA"), x=0.02, y=0.95),
                paper_bgcolor="#18181B",
                plot_bgcolor="#18181B",
                height=145,
                margin=dict(l=34, r=10, t=28, b=26),
                xaxis=dict(showgrid=False, nticks=5, tickfont=dict(size=10, color="#8E8E98")),
                yaxis=dict(showgrid=True, gridcolor="#25252B", ticksuffix="°", tickfont=dict(size=10, color="#8E8E98")),
            )
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-title"><span>Temperature (24h)</span><span>🌡️</span></div>
                  <div class="dual-stat-row">
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">24h Target / Avg</div>
                      <div class="dual-stat-val">{temp_val:.1f}°C <span style="font-size:0.82rem;color:#9CA3AF;">({temp_avg:.1f}°)</span></div>
                    </div>
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">24h Low / High</div>
                      <div class="dual-stat-val">{temp_min:.1f}° <span style="font-size:0.9rem;color:#BBD7EC;">/ {temp_max:.1f}°</span></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_t, use_container_width=True)

        b1, b2 = r1_c2, r1_c3
        b3, b4 = st.columns(2, gap="medium")

        # Card 1: Wind Speed AND Wind Direction equally prominent + Labeled 24h Trend
        with b1:
            wind_hist = pd.to_numeric(hourly_24_df["wind_speed"], errors="coerce").tolist()
            fig_w = go.Figure(
                go.Bar(
                    x=time_labels_24,
                    y=wind_hist,
                    marker_color="#BBD7EC",
                    width=0.5,
                    hovertemplate="%{x}: %{y:.2f} m/s<extra></extra>",
                )
            )
            fig_w.update_layout(
                title=dict(text="24h Wind Speed Trend (m/s)", font=dict(size=12, color="#A1A1AA"), x=0.02, y=0.95),
                paper_bgcolor="#18181B",
                plot_bgcolor="#18181B",
                height=145,
                margin=dict(l=34, r=10, t=28, b=26),
                xaxis=dict(showgrid=False, nticks=5, tickfont=dict(size=10, color="#8E8E98")),
                yaxis=dict(showgrid=True, gridcolor="#25252B", tickfont=dict(size=10, color="#8E8E98")),
            )
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-title"><span>Wind Status</span><span>🌬️</span></div>
                  <div class="dual-stat-row">
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">Wind Speed</div>
                      <div class="dual-stat-val">{wind_spd:.2f} <span style="font-size:0.85rem;color:#9CA3AF;">m/s</span></div>
                    </div>
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">Direction</div>
                      <div class="dual-stat-val">{wind_deg:.0f}° <span style="font-size:0.85rem;color:#BBD7EC;">{wind_compass}</span></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_w, use_container_width=True)

        # Card 2: Precipitation (mm) AND Rain Probability (%) equally prominent
        with b2:
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-title"><span>Precipitation & Rain</span><span>🌧️</span></div>
                  <div class="dual-stat-row">
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">Precipitation</div>
                      <div class="dual-stat-val">{precip_val:.2f} <span style="font-size:0.85rem;color:#9CA3AF;">mm</span></div>
                    </div>
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">Rain Probability</div>
                      <div class="dual-stat-val">{rain_prob_pct:.1f}<span style="font-size:0.95rem;color:#BBD7EC;">%</span></div>
                    </div>
                  </div>
                  <div class="bento-sub" style="margin-top:14px;">
                    {"High chance of wet roads — carry rain gear." if rain_prob_pct >= 50 else "Low rainfall accumulation expected over next 24h."}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Card 3: UV Index Semi-Circular Gauge (Matches Reference UV Gauge)
        with b3:
            fig_uv = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=uv_val,
                    number={"suffix": " UV", "font": {"size": 24, "color": "#F4F4F6"}},
                    gauge={
                        "axis": {"range": [0, 12], "tickwidth": 1, "tickcolor": "#A1A1AA", "tickfont": {"size": 10, "color": "#A1A1AA"}},
                        "bar": {"color": "#BBD7EC", "thickness": 0.28},
                        "bgcolor": "#26262B",
                        "borderwidth": 0,
                    },
                )
            )
            fig_uv.update_layout(
                paper_bgcolor="#18181B",
                font={"color": "#F4F4F6"},
                height=165,
                margin=dict(l=18, r=18, t=24, b=8),
            )
            st.markdown('<div class="bento-title" style="padding:0 6px;">UV Index</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_uv, use_container_width=True)

        # Card 4: Humidity & Air Quality (AQI + PM2.5)
        with b4:
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="bento-title"><span>Humidity & Air Quality</span><span>😷</span></div>
                  <div class="dual-stat-row">
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">Humidity</div>
                      <div class="dual-stat-val">{hum_val:.0f}<span style="font-size:0.95rem;color:#BBD7EC;">%</span></div>
                    </div>
                    <div class="dual-stat-box">
                      <div class="dual-stat-label">US AQI ({aqi_info['category']})</div>
                      <div class="dual-stat-val">{aqi_info['aqi']} <span style="font-size:0.78rem;color:#9CA3AF;">({pm25_val:.0f}µg)</span></div>
                    </div>
                  </div>
                  <div class="bento-sub" style="margin-top:14px;">
                    {"Elevated PM2.5 particulates — sensitive groups limit outdoor time." if pm25_val >= 55.5 else "Air quality within acceptable levels for outdoor activity."}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Editorial Newspaper-Style Weather Report Section
        st.markdown("<h4 style='margin: 1.3rem 0 0.4rem 0; color:#F4F4F6;'>📰 Karachi Meteorological News Bulletin</h4>", unsafe_allow_html=True)
        if reports_df.empty:
            st.info("No broadcast report published yet. Trigger `--daily` or wait for the next scheduled run.")
        else:
            from alert_report_agents.alert_agent import aggregate_group_advisories
            import re
            import textwrap

            latest_rep = reports_df.iloc[-1]
            rep_time = pd.Timestamp(latest_rep["time"]).strftime("%A, %B %d, %Y · %I:%M %p PKT")
            rep_type = str(latest_rep.get("report_type", "daily_full_day")).replace("_", " ").upper()
            rep_src = str(latest_rep.get("report_source", "groq_llm"))
            clean_text = str(latest_rep.get("report_text", "")).replace("**", "")
            alert_cnt = int(latest_rep.get("alert_count", 0))

            # Remove duplicated inline group advisory paragraph when rendering structured advisory cards
            raw_paragraphs = [
                p.strip()
                for p in clean_text.split("\n\n")
                if p.strip() and not (alert_cnt > 0 and p.strip().startswith("General public:"))
            ]
            paragraphs_html = "".join(f"<p>{p}</p>" for p in raw_paragraphs)

            headline_text = (
                "Urgent Air Quality & Weather Advisory Issued for Karachi"
                if alert_cnt > 0
                else "Karachi 24-Hour Weather & Air Quality Outlook"
            )

            advisory_cards_html = ""
            if alert_cnt > 0:
                try:
                    rep_alerts = json.loads(str(latest_rep.get("alerts_json", "[]")))
                except Exception:
                    rep_alerts = global_active_alerts

                grouped = aggregate_group_advisories(rep_alerts)
                gp_txt = re.sub(r"^\[.*?\]\s*", "", " ".join(grouped.get("general_public") or ["Follow standard precautions."]))
                sg_txt = re.sub(r"^\[.*?\]\s*", "", " ".join(grouped.get("sensitive_groups") or ["Limit prolonged outdoor exposure."]))
                ow_txt = re.sub(r"^\[.*?\]\s*", "", " ".join(grouped.get("outdoor_workers") or ["Take frequent rest breaks and use protective gear."]))

                advisory_cards_html = textwrap.dedent(f"""
                <div style="margin-top:1.1rem; padding:1rem 1.1rem; background:rgba(239, 68, 68, 0.08); border:1px solid rgba(239, 68, 68, 0.35); border-radius:16px;">
                  <div style="font-size:0.78rem; font-weight:800; text-transform:uppercase; letter-spacing:0.06em; color:#FCA5A5; margin-bottom:0.65rem;">
                    🚨 Actionable Public Health & Safety Advisories
                  </div>
                  <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; font-size:0.86rem; line-height:1.5; color:#E4E4E7;">
                    <div style="background:#18181B; border:1px solid #2A2A32; border-radius:12px; padding:0.75rem 0.85rem;">
                      <div style="font-weight:700; color:#BBD7EC; margin-bottom:4px;">👥 General Public</div>
                      <div>{gp_txt}</div>
                    </div>
                    <div style="background:#18181B; border:1px solid #2A2A32; border-radius:12px; padding:0.75rem 0.85rem;">
                      <div style="font-weight:700; color:#FCD34D; margin-bottom:4px;">🫁 Sensitive Groups</div>
                      <div>{sg_txt}</div>
                    </div>
                    <div style="background:#18181B; border:1px solid #2A2A32; border-radius:12px; padding:0.75rem 0.85rem;">
                      <div style="font-weight:700; color:#FCA5A5; margin-bottom:4px;">🦺 Outdoor Workers</div>
                      <div>{ow_txt}</div>
                    </div>
                  </div>
                </div>
                """).strip()

            bulletin_html = "\n".join(
                line.lstrip()
                for line in f"""
                <div class="editorial-paper">
                  <div class="editorial-masthead">
                    <div>
                      <span class="editorial-kicker">{rep_type}</span>
                      <span style="margin-left:10px; color:#A1A1AA; font-size:0.85rem;">Karachi Weather Desk</span>
                    </div>
                    <div style="color:#BBD7EC; font-size:0.85rem; font-weight:600;">Issued {rep_time}</div>
                  </div>
                  <div class="editorial-headline">{headline_text}</div>
                  <div class="editorial-body">{paragraphs_html}</div>
                  {advisory_cards_html}
                  <div class="editorial-footer">
                    <span>Generated by Weather Report Agent ({rep_src})</span>
                    <span>Active Alerts Included: {alert_cnt}</span>
                  </div>
                </div>
                """.splitlines()
                if line.strip()
            )

            st.markdown(bulletin_html, unsafe_allow_html=True)

# =========================================================================== #
# TAB 2: INTERACTIVE NODE-GRAPH ARCHITECTURE & MODULE PERFORMANCE
# =========================================================================== #
elif active_tab == NAV_TABS[1]:
    st.subheader("🕸️ Agentic Pipeline Graph & Module Performance")
    st.caption("Visual execution topology showing how each LangGraph node connects, what it did on its last run, and how its models perform.")

    latest_feat = features_df.iloc[-1] if not features_df.empty else None
    latest_fc = ledger_df.iloc[-1] if not ledger_df.empty else None
    latest_rep = reports_df.iloc[-1] if not reports_df.empty else None
    latest_drift = drift_df.iloc[0] if not drift_df.empty else None

    active_alerts_now = []
    if latest_fc is not None:
        fc_dict = {m: float(latest_fc[m]) for m in MODEL_NAMES if m in latest_fc and pd.notna(latest_fc[m])}
        active_alerts_now = run_alert_agent(fc_dict)

    render_node_graph_ui(
        latest_feat, latest_fc, active_alerts_now, latest_rep, latest_drift, len(models_meta_df)
    )

    st.markdown("<h4 style='margin: 1.2rem 0 0.6rem 0;'>🏆 Registered Model Performance (Hopsworks Model Registry)</h4>", unsafe_allow_html=True)
    st.dataframe(models_meta_df, use_container_width=True, hide_index=True)

# =========================================================================== #
# TAB 3: AGENT ACTIVITY, LIVE THRESHOLD COMPARISON & FAILURE LOG
# =========================================================================== #
elif active_tab == NAV_TABS[2]:
    col_a, col_b = st.columns([1.15, 1.15], gap="large")

    with col_a:
        st.subheader("🚨 Live Hazard Threshold Evaluation")
        fc_dict = {}
        if not ledger_df.empty:
            latest_fc = ledger_df.iloc[-1]
            fc_dict = {m: float(latest_fc[m]) for m in MODEL_NAMES if m in latest_fc and pd.notna(latest_fc[m])}

        alerts = run_alert_agent(fc_dict) if fc_dict else []
        active_labels = {a["label"] for a in alerts}
        active_metrics = {a["metric"] for a in alerts}

        if alerts:
            for a in alerts:
                adv = a.get("advisories") or {}
                st.error(
                    f"**{a['label']} ({a['severity']})** — Forecast: **{a['forecast_display']}** "
                    f"(Threshold: {a['threshold_display']})\n\n"
                    f"{a['description']}\n\n"
                    f"- **General Public:** {adv.get('general_public', 'Follow standard precautions.')}\n"
                    f"- **Sensitive Groups:** {adv.get('sensitive_groups', 'Limit prolonged outdoor exposure.')}\n"
                    f"- **Outdoor Workers:** {adv.get('outdoor_workers', 'Take frequent rest breaks and use protective gear.')}"
                )
        else:
            st.success("All 6 weather and air-quality metrics are within safe thresholds.")

        st.markdown("**All Configured Thresholds vs. Latest 24h Forecast**")
        threshold_rows = []
        for rule in HAZARD_RULES:
            m = rule["metric"]
            thresh = float(rule["threshold"])
            op = rule["op"]
            unit = rule["unit"]
            recent_val = fc_dict.get(m)

            if recent_val is not None and pd.notna(recent_val):
                is_breached = (recent_val >= thresh) if op == ">=" else (recent_val <= thresh)
                if m == "rain_probability":
                    recent_disp = f"{recent_val * 100:.1f}%"
                    thresh_disp = f"{op} {thresh * 100:.0f}%"
                else:
                    recent_disp = f"{recent_val:.2f} {unit}"
                    thresh_disp = f"{op} {thresh:.1f} {unit}"

                if rule["label"] in active_labels:
                    status_disp = f"🚨 TRIGGERED ({rule['severity']})"
                elif is_breached and m in active_metrics:
                    status_disp = "⬆️ Escalated to Higher Tier"
                else:
                    status_disp = "✅ SAFE (Passed)"
            else:
                recent_disp = "N/A"
                thresh_disp = f"{op} {thresh:.1f} {unit}"
                status_disp = "⏳ Pending Forecast"

            threshold_rows.append(
                {
                    "Hazard Rule": rule["label"],
                    "Metric": m,
                    "Threshold": thresh_disp,
                    "Recent Forecast Value": recent_disp,
                    "Status": status_disp,
                }
            )

        st.dataframe(pd.DataFrame(threshold_rows), use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("🤖 LLM Agent Call Log & Failures")
        if calls_df.empty:
            st.info("No LLM calls recorded in `agent_call_log` yet.")
        else:
            total_calls = len(calls_df)
            failed_df = calls_df[calls_df["status"].str.lower() != "success"]
            avg_latency = calls_df["latency_ms"].mean()

            m1, m2, m3 = st.columns(3)
            m1.metric("Total LLM Calls", total_calls)
            m2.metric("Failed Calls (Fallback)", len(failed_df))
            m3.metric("Avg Latency", f"{avg_latency:.0f} ms")

            if not failed_df.empty:
                st.warning(f"⚠️ {len(failed_df)} failed LLM call(s) recorded:")
                st.dataframe(
                    failed_df[["time", "agent_name", "model_name", "latency_ms", "status", "error_message"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("0 failed LLM calls — 100% Groq API success rate.")

            with st.expander("View Full LLM Audit Log (Prompts & Responses)", expanded=True):
                st.dataframe(
                    calls_df[["time", "agent_name", "status", "latency_ms", "prompt", "response", "error_message"]],
                    use_container_width=True,
                    hide_index=True,
                )

# =========================================================================== #
# TAB 4: EDA & SHAP MODEL EXPLAINABILITY
# =========================================================================== #
elif active_tab == NAV_TABS[3]:
    st.subheader("📊 Exploratory Data Analysis (Historical & Live Observations)")
    if features_df.empty:
        st.info("No feature records available for EDA.")
    else:
        recent_eda = features_df.tail(30 * 24).copy()
        candidate_eda = ["temp_c", "pm2_5", "aqi", "humidity_pct", "uv_index", "wind_speed_ms", "precip_mm"]
        avail_eda = [c for c in candidate_eda if c in recent_eda.columns]
        if not avail_eda:
            avail_eda = [c for c in recent_eda.select_dtypes(include=[np.number]).columns if c != "timestamp"]

        eda_c1, eda_c2 = st.columns(2, gap="large")
        with eda_c1:
            if not avail_eda or "timestamp" not in recent_eda.columns:
                st.info("No numeric time-series columns available for EDA.")
            else:
                eda_metric = st.selectbox(
                    "Inspect 30-day hourly trend:",
                    options=avail_eda,
                    key="eda_metric_select",
                )
                plot_df = recent_eda[["timestamp", eda_metric]].copy()
                plot_df[eda_metric] = pd.to_numeric(plot_df[eda_metric], errors="coerce")
                plot_df = plot_df.dropna(subset=["timestamp", eda_metric])
                if plot_df.empty:
                    st.warning(f"No valid numeric values for `{eda_metric}`.")
                else:
                    fig_ts = px.area(
                        plot_df,
                        x="timestamp",
                        y=eda_metric,
                        title=f"30-Day Hourly Trend: {eda_metric}",
                        template="plotly_dark",
                        color_discrete_sequence=["#BBD7EC"],
                    )
                    fig_ts.update_layout(paper_bgcolor="#18181B", plot_bgcolor="#18181B", height=320, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_ts, use_container_width=True)

        with eda_c2:
            corr_cols = ["temp_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_ms", "pm2_5", "aqi"]
            avail_corr = [c for c in corr_cols if c in recent_eda.columns]
            if len(avail_corr) < 2:
                st.info("Not enough numeric columns for a correlation matrix.")
            else:
                corr_df = recent_eda[avail_corr].apply(pd.to_numeric, errors="coerce").corr()
                fig_corr = px.imshow(
                    corr_df,
                    text_auto=".2f",
                    color_continuous_scale="Blues",
                    title="Feature Correlation Matrix",
                    template="plotly_dark",
                )
                fig_corr.update_layout(paper_bgcolor="#18181B", plot_bgcolor="#18181B", height=350, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_corr, use_container_width=True)

    st.divider()
    st.subheader("🧠 SHAP Model Explainability")
    shap_metric = st.selectbox(
        "Choose registered model to explain with SHAP:",
        options=list(MODEL_NAMES.keys()),
        key="shap_metric_select",
    )
    if not features_df.empty:
        with st.spinner(f"Computing SHAP explanations for {MODEL_NAMES[shap_metric]}..."):
            imp_df, shap_err = compute_shap_for_metric(shap_metric, features_df.tail(120).copy())
        if shap_err:
            st.warning(shap_err)
        elif imp_df is not None and not imp_df.empty:
            fig_shap = px.bar(
                imp_df,
                x="Mean |SHAP|",
                y="Feature",
                orientation="h",
                title=f"Top Feature Drivers for '{MODEL_NAMES[shap_metric]}'",
                template="plotly_dark",
                color_discrete_sequence=["#BBD7EC"],
            )
            fig_shap.update_layout(
                paper_bgcolor="#18181B",
                plot_bgcolor="#18181B",
                height=max(320, len(imp_df) * 26),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

# =========================================================================== #
# TAB 5: DRIFT & MODEL HEALTH
# =========================================================================== #
elif active_tab == NAV_TABS[4]:
    st.subheader("📉 Data Drift & Model Performance Drift")
    if drift_df.empty:
        st.info("No drift detection runs logged in drift_log yet.")
    else:
        latest_run = drift_df.iloc[0]

        def _is_truthy(val: Any) -> bool:
            return str(val).strip().lower() in {"true", "1", "yes"}

        latest_triggered = _is_truthy(latest_run.get("trigger_retrain", False))
        in_cooldown = _is_truthy(latest_run.get("in_cooldown", False))

        # Check historical runs for the most recent triggered retrain
        past_triggers = drift_df[drift_df["trigger_retrain"].apply(_is_truthy)]
        if latest_triggered:
            retrain_display = "Yes (Current Run)"
            retrain_delta = "Active Trigger"
        elif not past_triggers.empty:
            last_trig_ts = pd.Timestamp(past_triggers.iloc[0]["time"]).strftime("%b %d · %I:%M %p")
            retrain_display = f"Last: {last_trig_ts}"
            retrain_delta = "In 24h Cooldown" if in_cooldown else "No on latest run"
        else:
            retrain_display = "Never Triggered"
            retrain_delta = None

        last_check_str = pd.Timestamp(latest_run["time"]).strftime("%b %d · %I:%M %p")
        feat_drift_cnt = int(latest_run.get("feature_drift_count", 0))
        model_drift_cnt = int(latest_run.get("model_drift_count", 0))
        sub_badge_html = f'<div class="drift-kpi-sub">{retrain_delta}</div>' if retrain_delta else ""

        st.markdown(
            f"""
            <div class="drift-kpi-grid">
              <div class="drift-kpi-card">
                <div class="drift-kpi-label">Last Drift Check</div>
                <div class="drift-kpi-val">{last_check_str}</div>
              </div>
              <div class="drift-kpi-card">
                <div class="drift-kpi-label">Drifted Feature Groups</div>
                <div class="drift-kpi-val">{feat_drift_cnt}</div>
              </div>
              <div class="drift-kpi-card">
                <div class="drift-kpi-label">Drifted Models</div>
                <div class="drift-kpi-val">{model_drift_cnt}</div>
              </div>
              <div class="drift-kpi-card">
                <div class="drift-kpi-label">Retrain Status</div>
                <div class="drift-kpi-val">{retrain_display}</div>
                {sub_badge_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        try:
            parsed_results = pd.DataFrame(json.loads(latest_run["results"]))
        except Exception:
            parsed_results = pd.DataFrame()

        if not parsed_results.empty:
            col_d1, col_d2 = st.columns(2, gap="large")
            with col_d1:
                st.markdown("Feature Mean-Shift vs Threshold (1.5)")
                f_shift = parsed_results[parsed_results["drift_type"] == "feature_shift"].sort_values("score", ascending=True)
                if not f_shift.empty:
                    fig_fs = px.bar(
                        f_shift,
                        x="score",
                        y="metric",
                        orientation="h",
                        color="drifted",
                        color_discrete_map={True: "#EF4444", False: "#BBD7EC"},
                        template="plotly_dark",
                    )
                    fig_fs.add_vline(x=1.5, line_dash="dash", line_color="#F59E0B", annotation_text="Threshold (1.5)")
                    fig_fs.update_layout(paper_bgcolor="#18181B", plot_bgcolor="#18181B", height=360, margin=dict(l=10, r=10, t=20, b=10))
                    st.plotly_chart(fig_fs, use_container_width=True)
            with col_d2:
                st.markdown("Model Performance Drift (Recent Error vs Validation Threshold)")
                m_drift = parsed_results[parsed_results["drift_type"].str.startswith("model_")]
                if not m_drift.empty:
                    st.dataframe(
                        m_drift[["metric", "drift_type", "score", "threshold", "drifted", "action_taken"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Not enough matured 24h forecast pairs yet (requires >= 12 aligned hours).")

        st.markdown("<h4 style='margin: 1.2rem 0 0.6rem 0;'>📜 Historical Drift Run Log</h4>", unsafe_allow_html=True)
        st.dataframe(
            drift_df[["time", "run_id", "feature_drift_count", "model_drift_count", "trigger_retrain", "in_cooldown"]],
            use_container_width=True,
            hide_index=True,
        )