"""
Training pipeline for the Agent-Weather forecasting system.

Steps
-----
1. Fetch the engineered feature dataset from the Hopsworks Feature Store
   (falls back to the locally saved weather_historical_features.csv).
2. Build 24-hour-ahead targets for every metric by shifting the source column
   -24 rows, then drop the final 24 rows (they have no target yet).
3. For each metric, instantiate its dedicated model class with the full
   dataset. Each class keeps only the features documented for that metric
   (common cyclical/temporal features + metric-specific features), performs a
   time-based 80/20 train/validation split (no shuffling), trains the
   available model families (statistical SARIMAX, classical ML Ridge /
   Random Forest, deep-learning LSTM), compares them against a naive t-24h
   baseline, and registers the best non-naive model when it improves on the
   current registered model.

Metrics predicted
-----------------
  AQI, temperature, precipitation (mm regressor), rain probability
  (Random Forest classifier), humidity, UV index, wind speed, wind direction
  (wind_dir_sin / wind_dir_cos -> atan2).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
TRAINING_DIR = Path(__file__).resolve().parent
for p in (str(TRAINING_DIR), str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_training.metrics.aqi import PM25Model
from model_training.metrics.base_metric import FORECAST_HORIZON_HOURS
from model_training.metrics.humidity import HumidityModel
from model_training.metrics.precipitation import PrecipitationMMModel, RainProbabilityModel
from model_training.metrics.temperature import TemperatureModel
from model_training.metrics.uv_index import UVIndexModel
from model_training.metrics.wind import WindDirectionModel, WindSpeedModel
from drift_detection.drift_detection import register_drift_baseline
from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    hopsworks_timestamps_to_karachi_naive,
)

load_dotenv()

FEATURE_GROUP_NAME = WEATHER_FEATURE_GROUP_NAME
FEATURE_GROUP_VERSION = WEATHER_FEATURE_GROUP_VERSION
CSV_FALLBACK = REPO_ROOT / "weather_historical_features.csv"

# One entry per metric: (display name, model class, target column).
METRICS = [
    ("Temperature", TemperatureModel, "target_temp_c"),
    ("Humidity", HumidityModel, "target_humidity_pct"),
    ("Precipitation (mm)", PrecipitationMMModel, "target_precip_mm"),
    ("Rain probability", RainProbabilityModel, "target_rain_binary"),
    ("UV index", UVIndexModel, "target_uv_index"),
    ("Wind speed", WindSpeedModel, "target_wind_speed_ms"),
    ("Wind direction", WindDirectionModel, "target_wind_dir_sin"),
    ("PM2.5", PM25Model, "target_pm2_5"),
]

# Source column used to build each target via shift(-FORECAST_HORIZON).
SOURCE_FOR_TARGET = {
    "target_temp_c": "temp_c",
    "target_humidity_pct": "humidity_pct",
    "target_precip_mm": "precip_mm",
    "target_uv_index": "uv_index",
    "target_wind_speed_ms": "wind_speed_ms",
    "target_wind_dir_sin": "wind_dir_sin",
    "target_wind_dir_cos": "wind_dir_cos",
    "target_pm2_5": "pm2_5",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_models")

def load_from_hopsworks() -> pd.DataFrame | None:
    """Read the engineered feature dataset from the Hopsworks Feature Store."""
    try:
        import hopsworks  # type: ignore
    except ImportError:
        logger.warning("hopsworks not installed — cannot read Feature Store")
        return None

    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST")
    if not api_key or not project_name:
        logger.warning("HOPSWORKS_API_KEY / HOPSWORKS_PROJECT not set — skipping Hopsworks")
        return None

    try:
        project = hopsworks.login(host=host, project=project_name, api_key_value=api_key)
        fs = project.get_feature_store()
        fg = fs.get_feature_group(name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION)
        df = fg.read()
        if df is not None and not df.empty and "timestamp" in df.columns:
            df = df.copy()
            df["timestamp"] = hopsworks_timestamps_to_karachi_naive(df["timestamp"])
        logger.info("Loaded %d rows from Hopsworks feature group '%s'", len(df), FEATURE_GROUP_NAME)
        return df
    except Exception as exc:
        logger.warning("Hopsworks read failed: %s — falling back to local CSV", exc)
        return None


def load_dataset() -> pd.DataFrame:
    df = load_from_hopsworks()
    if df is None or df.empty:
        logger.info("Reading local fallback dataset %s", CSV_FALLBACK)
        df = pd.read_csv(CSV_FALLBACK)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Enforce a strict hourly grid so shift(-24) == exactly 24 hours and
    # rolling windows are regularly spaced. Missing hours become NaN rows
    # (handled by imputation downstream); duplicates are collapsed to first.
    df = df.set_index("timestamp")
    df = df.resample("h").first()
    df = df.reset_index()
    return df

def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build 24-hour-ahead targets by shifting each source column -24 rows, and
    add the binary rain-in-next-24h classifier target. Then drop the final 24
    rows (no target yet) so no row is trained/validated without a target.

    Leakage rule: targets come *only* from the shifted columns; no 24h-ahead
    value ever appears in the features.
    """
    df = df.copy()
    h = FORECAST_HORIZON_HOURS
    for target_col, source_col in SOURCE_FOR_TARGET.items():
        if source_col in df.columns:
            df[target_col] = df[source_col].shift(-h)
        else:
            logger.warning("source column '%s' missing — target '%s' not built", source_col, target_col)

    # Classifier target: any rain in the next 24 hourly observations.
    if "precip_mm" in df.columns:
        future_precip = df["precip_mm"].shift(-1).iloc[::-1]
        future_window = future_precip.rolling(window=h, min_periods=1)
        future_max = future_window.max().iloc[::-1]
        future_count = future_window.count().iloc[::-1]
        rain_target = (future_max > 0).astype("Int64")
        # A partial window is unknown, not a no-rain example.
        rain_target.loc[future_count < h] = pd.NA
        df["target_rain_binary"] = rain_target

    before = len(df)
    df = df.iloc[:-h].reset_index(drop=True)
    logger.info("Built targets (horizon=%dh); dropped %d of %d rows without a target", h, before - len(df), before)
    return df

def _summarise(results_by_metric: dict) -> None:
    logger.info("================ TRAINING SUMMARY ================")
    for name, results in results_by_metric.items():
        if not results:
            logger.info("  %-22s | no results", name)
            continue
        naive = next((r for r in results if r.model_name.startswith("naive")), None)
        is_clf = any(r.accuracy is not None for r in results)
        non_naive = [r for r in results if not r.model_name.startswith("naive")]
        if is_clf:
            best = max(
                [r for r in non_naive if r.primary_score() is not None],
                key=lambda r: r.primary_score(),
                default=None,
            )
        else:
            best = min(
                [r for r in non_naive if r.rmse is not None],
                key=lambda r: r.rmse,
                default=None,
            )
        line = f"  {name:<22s}"
        if naive:
            if naive.accuracy is not None:
                line += f" | naive acc={naive.accuracy:.4f}"
            else:
                line += f" | naive RMSE={naive.rmse:.4f}"
        if best:
            if best.accuracy is not None:
                roc = (
                    f"{best.roc_auc:.4f}"
                    if best.roc_auc is not None and pd.notna(best.roc_auc)
                    else "nan"
                )
                line += (
                    f" | best={best.model_name:<14s} acc={best.accuracy:.4f}"
                    f" roc_auc={roc}"
                )
            else:
                line += f" | best={best.model_name:<14s} RMSE={best.rmse:.4f} MAE={best.mae if best.mae is not None else float('nan'):.4f} R²={best.r2 if best.r2 is not None else float('nan'):.4f}"
        elif naive:
            line += " | no non-naive model available"
        logger.info(line)
    logger.info("==================================================")


def main() -> None:
    logger.info("Starting training pipeline")
    df = load_dataset()
    logger.info(
        "Dataset: %d rows, %d columns (%s to %s)",
        len(df), len(df.columns), df["timestamp"].min(), df["timestamp"].max(),
    )

    drift_baseline_df = df.copy()
    df = add_targets(df)

    results_by_metric: dict = {}
    for name, cls, _target in METRICS:
        logger.info("----- %s -----", name)
        try:
            model = cls(df)  # full dataset passed to the class; it selects its own features
            results = model.run()
            results_by_metric[name] = results
        except Exception as exc:
            logger.exception("Failed to train %s: %s", name, exc)
            results_by_metric[name] = []

    _summarise(results_by_metric)
    register_drift_baseline(drift_baseline_df)
    logger.info("Training pipeline complete")


if __name__ == "__main__":
    main()

