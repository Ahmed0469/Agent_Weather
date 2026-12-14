"""Generate and store 24-hour-ahead weather forecasts from Hopsworks."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from hopsworks_common import project
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

load_dotenv()

from model_training.metrics.base_metric import (
    FORECAST_HORIZON_HOURS,
    forecast_sarimax,
)
from model_training.metrics.wind import decode_wind_direction
from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    get_or_create_hudi_feature_group,
    hopsworks_timestamps_to_karachi_naive,
    prepare_hudi_upsert,
    _insert_batch_with_retry,
)

logger = logging.getLogger("inference")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

FEATURE_GROUP_NAME = WEATHER_FEATURE_GROUP_NAME
FEATURE_GROUP_VERSION = WEATHER_FEATURE_GROUP_VERSION
FORECAST_LEDGER_NAME = "forecast_ledger"
FORECAST_LEDGER_VERSION = 1
FORECAST_LEDGER_PRECOMBINE_KEY = "ingest_time_ns"

MODEL_NAMES = {
    "temperature": "temperature_model",
    "humidity": "humidity_model",
    "precipitation_mm": "precipitation_mm_model",
    "rain_probability": "rain_probability_model",
    "uv_index": "uv_index_model",
    "wind_speed": "wind_speed_model",
    "wind_direction": "wind_direction_model",
    "pm2_5": "pm2_5_model",
}
CLASSIFIER_METRICS = {"rain_probability"}


def _hopsworks_project():
    """Log in to the configured Hopsworks project or raise a clear error."""
    try:
        import hopsworks  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Hopsworks is required to run inference") from exc

    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST")
    if not api_key or not project_name:
        raise RuntimeError(
            "HOPSWORKS_API_KEY and HOPSWORKS_PROJECT must be configured"
        )
    return hopsworks.login(
        host=host, project=project_name, api_key_value=api_key
    )


def fetch_best_model_bundle(metric: str, project : project.Project):
    """Download the best registered model and its saved scaler state."""
    name = MODEL_NAMES[metric]
    higher_is_better = metric in CLASSIFIER_METRICS
    registry = project.get_model_registry()
    model_ref = registry.get_best_model(
        name, "validation_score", "max" if higher_is_better else "min"
    )
    bundle_path = Path(model_ref.download()) / "model.pkl"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Downloaded model bundle for {metric!r} is missing: {bundle_path}"
        )

    bundle = joblib.load(bundle_path)
    logger.info(
        "Fetched %s model '%s' (version %s) from Hopsworks",
        metric,
        name,
        getattr(model_ref, "version", "?"),
    )
    return bundle["model"], bundle.get("scaler")

def _get_required_lookback(bundles: dict[str, tuple[object, dict | None]]) -> int:
    """Return the maximum lookback window required across all loaded models."""
    max_lookback = 1
    for model_obj, _ in bundles.values():
        input_shape = getattr(model_obj, "input_shape", None)
        if isinstance(input_shape, tuple) and len(input_shape) == 3 and input_shape[1]:
            max_lookback = max(max_lookback, int(input_shape[1]))
    return max_lookback

def fetch_latest_features(project, lookback_hours: int = 24) -> pd.DataFrame:
    """Read the feature group sorted chronologically."""
    feature_store = project.get_feature_store()
    feature_group = feature_store.get_feature_group(
        name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION
    )
    # Add a 6-hour buffer in case of minor ingestion delays
    cutoff = pd.Timestamp.now(tz=ZoneInfo("Asia/Karachi")) - pd.Timedelta(
        hours=lookback_hours + 6
    )
    features = feature_group.filter(feature_group.timestamp >= cutoff).read(
        dataframe_type="pandas"
    )
    if features is None or features.empty:
        raise RuntimeError(
            f"Hopsworks feature group {FEATURE_GROUP_NAME!r} is empty"
        )
    if "timestamp" not in features.columns:
        raise ValueError(
            f"Hopsworks feature group {FEATURE_GROUP_NAME!r} has no 'timestamp' column"
        )

    features = features.copy()
    features["timestamp"] = hopsworks_timestamps_to_karachi_naive(
        features["timestamp"]
    )
    features = features.sort_values("timestamp", kind="stable").reset_index(drop=True)
    
    # Slice strictly to the required lookback window
    recent_features = features.iloc[-lookback_hours:].reset_index(drop=True)
    if len(recent_features) < lookback_hours:
        logger.warning(
            "Requested %d lookback rows, but only %d rows were available in window.",
            lookback_hours,
            len(recent_features),
        )

    logger.info(
        "Fetched %d recent rows from '%s' (%s to %s)",
        len(recent_features),
        FEATURE_GROUP_NAME,
        recent_features["timestamp"].iloc[0],
        recent_features["timestamp"].iloc[-1],
    )
    return recent_features



def _standardise_row(raw: np.ndarray, scaler: dict) -> np.ndarray:
    """Impute and standardise one row with the training-time scaler values."""
    impute_med = np.asarray(scaler["impute_med"], dtype=float)
    x_mean = np.asarray(scaler["x_mean"], dtype=float)
    x_std = np.asarray(scaler["x_std"], dtype=float)
    x_std = np.where(x_std == 0.0, 1.0, x_std)
    raw = np.where(np.isfinite(raw), raw, np.broadcast_to(impute_med, raw.shape))
    return (raw - x_mean) / x_std


def predict_metric(
    metric: str, model_obj, scaler: dict | None, features_df: pd.DataFrame
) -> float:
    """Predict one metric from only the features recorded with its model."""
    if scaler is None and isinstance(model_obj, dict) and "feature_cols" in model_obj:
        scaler = model_obj
    if scaler is None:
        raise ValueError(f"[{metric}] model has no saved scaler state")

    latest_row = features_df.iloc[-1]
    feature_cols = list(scaler["feature_cols"])
    missing = [column for column in feature_cols if column not in features_df.columns]
    if missing:
        raise ValueError(f"[{metric}] feature data missing columns: {missing}")

    predict_delta = bool(
        scaler.get("predict_delta")
        or (isinstance(model_obj, dict) and model_obj.get("predict_delta"))
    )
    source_col = (
        scaler.get("source_col")
        or (isinstance(model_obj, dict) and model_obj.get("source_col"))
        or "temp_c"
    )
    if predict_delta and source_col not in latest_row.index:
        raise ValueError(
            f"[{metric}] delta prediction requires source column '{source_col}' in latest_row"
        )

    raw = np.asarray([latest_row[column] for column in feature_cols], dtype=float)
    raw = raw.reshape(1, -1)

    if isinstance(model_obj, dict) and model_obj.get("model_type") == "sarimax":
        baseline = np.array([latest_row[source_col]], dtype=float) if predict_delta else None
        return float(forecast_sarimax(model_obj, raw, baseline=baseline)[0])

    if isinstance(model_obj, dict) and "sin" in model_obj and "cos" in model_obj:
        X_std = _standardise_row(raw, scaler)
        sin_pred = float(model_obj["sin"].predict(X_std)[0])
        cos_pred = float(model_obj["cos"].predict(X_std)[0])
        pred = float(
            decode_wind_direction(np.array([sin_pred]), np.array([cos_pred]))[0]
        )
    elif isinstance(model_obj, dict) and "poly" in model_obj and "model" in model_obj:
        raw_imp = np.where(
            np.isfinite(raw),
            raw,
            np.broadcast_to(np.asarray(scaler["impute_med"], dtype=float), raw.shape),
        )
        X_poly = model_obj["poly"].transform(raw_imp)
        px_mean = np.asarray(model_obj["poly_x_mean"], dtype=float)
        px_std = np.asarray(model_obj["poly_x_std"], dtype=float)
        px_std = np.where(px_std == 0.0, 1.0, px_std)
        X_poly_std = (X_poly - px_mean) / px_std
        pred = float(model_obj["model"].predict(X_poly_std)[0])
    else:
        # Check if model expects a 3D sequence (e.g., Keras LSTM: (None, lookback, n_features))
        input_shape = getattr(model_obj, "input_shape", None)
        if isinstance(input_shape, tuple) and len(input_shape) == 3:
            lookback = int(input_shape[1])
            window_df = features_df.iloc[-lookback:]
            raw_seq = window_df[feature_cols].astype(float).to_numpy()
            X_seq_std = _standardise_row(raw_seq, scaler)
            if len(X_seq_std) < lookback:
                pad = np.zeros((lookback - len(X_seq_std), X_seq_std.shape[1]), dtype=float)
                X_seq_std = np.vstack([pad, X_seq_std])
            X_in = X_seq_std.reshape(1, lookback, -1)
        else:
            X_in = _standardise_row(raw, scaler)

        if metric in CLASSIFIER_METRICS and hasattr(model_obj, "predict_proba"):
            probabilities = np.asarray(model_obj.predict_proba(X_in))
            classes = list(getattr(model_obj, "classes_", [0, 1]))
            pred = float(probabilities[0, classes.index(1)])
        elif hasattr(model_obj, "predict"):
            pred = float(np.asarray(model_obj.predict(X_in)).reshape(-1)[0])
        else:
            raise ValueError(f"[{metric}] unrecognised model bundle: {type(model_obj)}")

    if predict_delta:
        baseline_val = float(latest_row[source_col])
        if not np.isfinite(baseline_val):
            raise ValueError(
                f"[{metric}] baseline column '{source_col}' is NaN/inf in latest_row"
            )
        pred += baseline_val

    return pred




def ensure_forecast_ledger(project):
    """Get or create the forecast feature group with a timestamp key."""
    schema = {
        "time": "timestamp",
        **{metric: "double" for metric in MODEL_NAMES},
        FORECAST_LEDGER_PRECOMBINE_KEY: "bigint",
    }
    return get_or_create_hudi_feature_group(
        project.get_feature_store(),
        name=FORECAST_LEDGER_NAME,
        version=FORECAST_LEDGER_VERSION,
        schema=schema,
        primary_key=["time"],
        precombine_key=FORECAST_LEDGER_PRECOMBINE_KEY,
        event_time="time",
        description="24-hour-ahead predictions for all weather metrics",
    )


def write_forecast_ledger(
    feature_group, forecast_time: pd.Timestamp, predictions: dict[str, float]
) -> None:
    """Upsert one complete set of metric predictions into the ledger."""
    missing = set(MODEL_NAMES) - predictions.keys()
    if missing:
        raise ValueError(f"Forecast ledger row is missing metrics: {sorted(missing)}")

    row = {"time": forecast_time, **predictions}
    prepared = prepare_hudi_upsert(
        pd.DataFrame([row]),
        ["time"],
        precombine_key=FORECAST_LEDGER_PRECOMBINE_KEY,
    )
    ok = _insert_batch_with_retry(feature_group, prepared)
    if ok:
        logger.info(
            "Wrote forecast ledger row for %s: %s",
            forecast_time,
            {metric: round(value, 4) for metric, value in predictions.items()},
        )
    else:
        logger.warning(
            "Forecast ledger upsert failed after retries; row not persisted to Hopsworks."
        )


def run_inference() -> tuple[dict[str, float], pd.Timestamp]:
    project = _hopsworks_project()

    # 1. Fetch best models first to detect whether any LSTM requires a multi-hour window
    bundles = {
        metric: fetch_best_model_bundle(metric, project)
        for metric in MODEL_NAMES
    }
    required_lookback = _get_required_lookback(bundles)
    logger.info("Required feature lookback window: %d hour(s)", required_lookback)

    # 2. Fetch only the exact number of recent hours required
    features_df = fetch_latest_features(project, lookback_hours=required_lookback)
    data_time = pd.Timestamp(features_df["timestamp"].iloc[-1])
    forecast_time = data_time + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
    logger.info("Latest data time %s; forecasting for %s", data_time, forecast_time)

    # 3. Predict every metric (LSTM uses all `lookback` rows; tabular models use `.iloc[-1]`)
    predictions = {}
    for metric, (model_obj, scaler) in bundles.items():
        predictions[metric] = predict_metric(metric, model_obj, scaler, features_df)
        logger.info("[%s] -> %.4f", metric, predictions[metric])

    ledger = ensure_forecast_ledger(project)
    write_forecast_ledger(ledger, forecast_time, predictions)
    return predictions, forecast_time



if __name__ == "__main__":
    run_inference()
