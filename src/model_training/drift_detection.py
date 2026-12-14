"""Detect feature and model-performance drift using Hopsworks data."""

from __future__ import annotations

import logging
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from zoneinfo import ZoneInfo

KARACHI_TZ = ZoneInfo("Asia/Karachi")

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from model_training.registry import _hopsworks_project
from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    get_or_create_hudi_feature_group,
    hopsworks_timestamps_to_karachi_naive,
    prepare_hudi_upsert,
)

logger = logging.getLogger("drift_detection")

FEATURE_GROUP_NAME = WEATHER_FEATURE_GROUP_NAME
FEATURE_GROUP_VERSION = WEATHER_FEATURE_GROUP_VERSION
FORECAST_GROUP_NAME = "forecast_ledger"
FORECAST_GROUP_VERSION = 1
DRIFT_LOG_GROUP_NAME = "drift_log"
DRIFT_LOG_GROUP_VERSION = 1
DRIFT_LOG_PRECOMBINE_KEY = "ingest_time_ns"
BASELINE_MODEL_NAME = "drift_baseline"
BASELINE_FILENAME = "drift_baseline.pkl"
LOCAL_MODEL_DIR = Path("models")
WINDOW_HOURS = 24
PSI_THRESHOLD = 0.2
KS_P_VALUE_THRESHOLD = 0.05
MODEL_ERROR_INCREASE_THRESHOLD = 0.2
MODEL_BRIER_INCREASE_THRESHOLD = 0.05
MODEL_BRIER_FALLBACK_THRESHOLD = 0.1
MIN_MODEL_EVALUATION_ROWS = 12

MONITORED_FEATURES = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "rain_prob_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
    "pm2_5",
    "pollution_dispersion_idx",
    "temp_humidity_index",
]

MODEL_METRICS = {
    "temperature": ("temperature_model", "temp_c", "rmse"),
    "humidity": ("humidity_model", "humidity_pct", "rmse"),
    "precipitation_mm": ("precipitation_mm_model", "precip_mm", "rmse"),
    "rain_probability": ("rain_probability_model", "target_rain_binary", "brier"),
    "uv_index": ("uv_index_model", "uv_index", "rmse"),
    "wind_speed": ("wind_speed_model", "wind_speed_ms", "rmse"),
    "wind_direction": ("wind_direction_model", "wind_dir_deg", "circular_mae"),
    "pm2_5": ("pm2_5_model", "pm2_5", "rmse"),
}


def _karachi_timestamps(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize(KARACHI_TZ)
    return timestamps.dt.tz_convert(KARACHI_TZ)


def _hopsworks_karachi_timestamps(values: pd.Series) -> pd.Series:
    return hopsworks_timestamps_to_karachi_naive(values).dt.tz_localize(KARACHI_TZ)


def build_drift_baseline(features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Keep recent seasonal distributions for the 10 core weather & AQI features."""
    seasonal_features = features.tail(45 * 24)  # Last 45 days (~1,080 rows)
    baseline: dict[str, np.ndarray] = {}

    for column in MONITORED_FEATURES:
        if column not in seasonal_features.columns:
            logger.warning("Expected feature '%s' missing from training data", column)
            continue
        values = pd.to_numeric(seasonal_features[column], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size >= 24:
            baseline[column] = values

    if not baseline:
        raise ValueError("None of MONITORED_FEATURES have enough finite values for baseline")
    return baseline



def _finite_values(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return numeric[np.isfinite(numeric)]


def _population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    if reference.min() == reference.max():
        value = float(reference[0])
        margin = max(abs(value) * 1e-6, 1e-6)
        edges = np.array([-np.inf, value - margin, value + margin, np.inf])
    else:
        # 4 quantile bins (5 edges) suited for n=24 hourly samples
        quantiles = np.quantile(reference, np.linspace(0, 1, 5))
        edges = np.unique(np.concatenate(([-np.inf], quantiles[1:-1], [np.inf])))

    reference_counts = np.histogram(reference, bins=edges)[0].astype(float)
    current_counts = np.histogram(current, bins=edges)[0].astype(float)
    smoothing = 1e-3  # Prevents log(0) explosion on small 24-row windows
    reference_pct = (reference_counts + smoothing) / (
        reference_counts.sum() + smoothing * len(reference_counts)
    )
    current_pct = (current_counts + smoothing) / (
        current_counts.sum() + smoothing * len(current_counts)
    )
    return float(np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct)))


def compare_drift(
    baseline: dict[str, np.ndarray],
    current: pd.DataFrame,
) -> pd.DataFrame:
    """Return PSI and two-sample KS results for each comparable feature."""
    results = []
    for column, reference in baseline.items():
        if column not in current.columns:
            logger.warning("Current feature '%s' is missing; skipping drift check", column)
            continue
        reference_values = np.asarray(reference, dtype=float)
        reference_values = reference_values[np.isfinite(reference_values)]
        current_values = _finite_values(current[column])
        if reference_values.size == 0 or current_values.size == 0:
            logger.warning("Feature '%s' has no finite values in one period; skipping", column)
            continue

        psi = _population_stability_index(reference_values, current_values)
        ks_statistic, ks_p_value = ks_2samp(reference_values, current_values)
        drifted = psi > PSI_THRESHOLD or ks_p_value < KS_P_VALUE_THRESHOLD
        results.append(
            {
                "feature": column,
                "psi": psi,
                "ks_statistic": float(ks_statistic),
                "ks_p_value": float(ks_p_value),
                "drifted": bool(drifted),
            }
        )

    if not results:
        raise ValueError("No baseline features could be compared against the current data")
    return pd.DataFrame(results).sort_values("psi", ascending=False).reset_index(drop=True)


def register_drift_baseline(features: pd.DataFrame) -> None:
    """Persist the training-data distribution as a versioned Hopsworks model."""
    baseline = build_drift_baseline(features)
    project = _hopsworks_project()
    if project is not None:
        try:
            registry = project.get_model_registry()
            try:
                model_ref = registry.sklearn.create_model(
                    name=BASELINE_MODEL_NAME,
                    metrics={"baseline_created_at": time.time()},
                )
            except Exception:
                model_ref = registry.create_model(
                    name=BASELINE_MODEL_NAME,
                    metrics={"baseline_created_at": time.time()},
                )
            with tempfile.TemporaryDirectory() as temp_dir:
                joblib.dump(baseline, Path(temp_dir) / BASELINE_FILENAME, compress=3)
                model_ref.save(temp_dir)
            logger.info(
                "Registered drift baseline in Hopsworks (%d features, %d rows)",
                len(baseline),
                len(features),
            )
            return
        except Exception as exc:
            logger.warning("Hopsworks drift-baseline registration failed: %s", exc)

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, LOCAL_MODEL_DIR / BASELINE_FILENAME, compress=3)
    logger.info("Saved drift baseline locally (%d features)", len(baseline))

def _load_recent_features(project) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_group = project.get_feature_store().get_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
    )
    # Keep an extra 24 hours to calculate mature rain-probability labels.
    now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
    query_cutoff = now_pkt - pd.Timedelta(hours=WINDOW_HOURS * 2 + 6)

    try:
        features = feature_group.filter(
            feature_group.timestamp >= query_cutoff
        ).read(dataframe_type="pandas")
    except Exception as exc:
        logger.warning(
            "Query-level timestamp filter failed (%s); falling back to full read",
            exc,
        )
        features = feature_group.read(dataframe_type="pandas")

    if features is None or features.empty:
        raise RuntimeError(f"Hopsworks feature group {FEATURE_GROUP_NAME!r} returned no recent rows")
    if "timestamp" not in features.columns:
        raise ValueError(f"Hopsworks feature group {FEATURE_GROUP_NAME!r} has no 'timestamp' column")

    features = features.copy()
    features["timestamp"] = hopsworks_timestamps_to_karachi_naive(
        features["timestamp"]
    )
    features = features.sort_values("timestamp", kind="stable")

    cutoff = features["timestamp"].max() - pd.Timedelta(hours=WINDOW_HOURS)
    recent = features.loc[features["timestamp"] > cutoff]
    if recent.empty:
        raise RuntimeError("No feature rows found in the most recent 24-hour window")

    logger.info(
        "Using %d Hopsworks rows from %s through %s (PKT)",
        len(recent),
        recent["timestamp"].min(),
        features["timestamp"].max(),
    )
    return features, recent


def _load_recent_forecasts(
    project, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    try:
        feature_group = project.get_feature_store().get_feature_group(
            name=FORECAST_GROUP_NAME,
            version=FORECAST_GROUP_VERSION,
        )
    except Exception as exc:
        logger.warning(
            "Forecast ledger is unavailable (%s); skipping model-performance drift",
            exc,
        )
        return pd.DataFrame()
    try:
        forecasts = feature_group.filter(feature_group.time >= start).read(
            dataframe_type="pandas"
        )
    except Exception as exc:
        logger.warning(
            "Forecast-ledger timestamp filter failed (%s); falling back to full read",
            exc,
        )
        forecasts = feature_group.read(dataframe_type="pandas")

    if forecasts is None or forecasts.empty:
        logger.warning("Forecast ledger has no rows; skipping model-performance drift")
        return pd.DataFrame()
    if "time" not in forecasts.columns:
        raise ValueError(f"Hopsworks forecast group {FORECAST_GROUP_NAME!r} has no 'time' column")

    forecasts = forecasts.copy()
    forecasts["time"] = _hopsworks_karachi_timestamps(forecasts["time"])
    forecasts = forecasts.loc[
        forecasts["time"].between(start, end, inclusive="both")
    ].sort_values("time", kind="stable")
    if forecasts.empty:
        logger.warning(
            "Forecast ledger has no predictions aligned with observed window %s to %s",
            start,
            end,
        )
    return forecasts

RETRAIN_COOLDOWN_HOURS = 6  # Minimum hours between drift-triggered retraining runs


def _in_retrain_cooldown(project) -> bool:
    """Return True if a drift-triggered retrain was already initiated within the cooldown window."""
    try:
        log_group = project.get_feature_store().get_feature_group(
            name=DRIFT_LOG_GROUP_NAME,
            version=DRIFT_LOG_GROUP_VERSION,
        )
    except Exception:
        # drift_log does not exist yet on the very first run
        return False

    now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
    cutoff = now_pkt - pd.Timedelta(hours=RETRAIN_COOLDOWN_HOURS)
    try:
        logs = log_group.filter(
            log_group.time >= cutoff.tz_localize(None)
        ).read(dataframe_type="pandas")
    except Exception:
        try:
            logs = log_group.read(dataframe_type="pandas")
        except Exception as exc:
            logger.warning("Could not read '%s' for cooldown check: %s", DRIFT_LOG_GROUP_NAME, exc)
            return False

    if logs is None or logs.empty or "time" not in logs.columns or "action_taken" not in logs.columns:
        return False

    logs = logs.copy()
    logs["time"] = _hopsworks_karachi_timestamps(logs["time"])
    recent_retrains = logs.loc[
        (logs["time"] >= cutoff) & (logs["action_taken"] == "retrain")
    ]
    if not recent_retrains.empty:
        last_trigger = recent_retrains["time"].max()
        logger.info(
            "Retrain cooldown active (last retrain triggered at %s PKT; cooldown=%dh)",
            last_trigger,
            RETRAIN_COOLDOWN_HOURS,
        )
        return True
    return False


def compare_model_performance(
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    validation_scores: dict[str, float],
) -> pd.DataFrame:
    """Compare matured forecast performance to each model's validation score."""
    if forecasts.empty:
        return pd.DataFrame()
    if "time" not in forecasts.columns or "timestamp" not in observations.columns:
        raise ValueError("Forecasts need 'time' and observations need 'timestamp' columns")

    forecasts = forecasts.copy()
    observations = observations.copy().sort_values("timestamp", kind="stable")
    forecasts["time"] = _hopsworks_karachi_timestamps(forecasts["time"])
    observations["timestamp"] = _karachi_timestamps(observations["timestamp"])

    if "precip_mm" in observations.columns:
        # Resampling prevents missing timestamps from making a 24-row window span >24 hours.
        precipitation = pd.Series(
            pd.to_numeric(observations["precip_mm"], errors="coerce").to_numpy(),
            index=observations["timestamp"],
        ).resample("h").asfreq()
        rain_max = precipitation.rolling(
            window=WINDOW_HOURS, min_periods=WINDOW_HOURS
        ).max()
        rain_labels = rain_max.gt(0).where(rain_max.notna()).astype(float)
        observations["target_rain_binary"] = rain_labels.reindex(
            observations["timestamp"]
        ).to_numpy()

    actual_columns = {specification[1] for specification in MODEL_METRICS.values()}
    observations = observations[
        ["timestamp", *[column for column in actual_columns if column in observations.columns]]
    ].rename(columns={column: f"actual_{column}" for column in actual_columns})
    # Inference stores time=data_time+24h, so ledger time is the target timestamp.
    joined = forecasts.merge(
        observations,
        left_on="time",
        right_on="timestamp",
        how="inner",
    )
    results = []
    for metric, (model_name, actual_column, score_kind) in MODEL_METRICS.items():
        actual_column = f"actual_{actual_column}"
        if metric not in joined.columns or actual_column not in joined.columns:
            logger.warning(
                "[%s] forecast or actual column is missing; skipping performance drift",
                metric,
            )
            continue
        brier_key = f"{model_name}_brier"
        if score_kind != "brier" and model_name not in validation_scores:
            logger.warning("[%s] registered validation score is unavailable", metric)
            continue

        predictions = pd.to_numeric(joined[metric], errors="coerce").to_numpy(dtype=float)
        actuals = pd.to_numeric(joined[actual_column], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(predictions) & np.isfinite(actuals)
        predictions, actuals = predictions[valid], actuals[valid]
        if predictions.size < MIN_MODEL_EVALUATION_ROWS:
            logger.warning(
                "[%s] only %d aligned rows; need at least %d to assess performance drift",
                metric,
                predictions.size,
                MIN_MODEL_EVALUATION_ROWS,
            )
            continue

        if score_kind == "brier":
            recent_score = float(np.mean(np.square(predictions - actuals)))
            validation_score = validation_scores.get(brier_key, float("nan"))
            threshold = (
                validation_score + MODEL_BRIER_INCREASE_THRESHOLD
                if np.isfinite(validation_score)
                else MODEL_BRIER_FALLBACK_THRESHOLD
            )
            drifted = recent_score > threshold
        elif score_kind == "circular_mae":
            errors = np.abs((predictions - actuals + 180.0) % 360.0 - 180.0)
            recent_score = float(errors.mean())
            validation_score = validation_scores[model_name]
            threshold = validation_score * (1.0 + MODEL_ERROR_INCREASE_THRESHOLD)
            drifted = recent_score > threshold
        else:
            recent_score = float(np.sqrt(np.mean(np.square(predictions - actuals))))
            validation_score = validation_scores[model_name]
            threshold = validation_score * (1.0 + MODEL_ERROR_INCREASE_THRESHOLD)
            drifted = recent_score > threshold

        results.append(
            {
                "metric": metric,
                "score_type": score_kind,
                "validation_score": validation_score,
                "recent_score": recent_score,
                "threshold": threshold,
                "rows": int(predictions.size),
                "drifted": bool(drifted),
            }
        )
    return pd.DataFrame(results)


def _load_validation_scores(project) -> dict[str, float]:
    registry = project.get_model_registry()
    scores = {}
    for metric in MODEL_METRICS:
        model_name = MODEL_METRICS[metric][0]
        direction = "max" if metric == "rain_probability" else "min"
        try:
            model = registry.get_best_model(model_name, "validation_score", direction)
        except Exception as exc:
            logger.warning("[%s] could not fetch registered model score: %s", metric, exc)
            continue
        if model is None:
            logger.warning("[%s] no registered model available for evaluation", metric)
            continue
        metrics = (
            getattr(model, "training_metrics", None)
            or getattr(model, "metrics", None)
            or {}
        )
        score_key = (
            "validation_brier_score"
            if metric == "rain_probability"
            else "validation_score"
        )
        try:
            score = float(metrics[score_key])
        except (KeyError, TypeError, ValueError):
            if metric == "rain_probability":
                logger.warning(
                    "[%s] no validation Brier score; using the absolute threshold %.2f",
                    metric,
                    MODEL_BRIER_FALLBACK_THRESHOLD,
                )
            else:
                logger.warning("[%s] model has no numeric validation_score", metric)
            continue
        if np.isfinite(score):
            scores[
                f"{model_name}_brier" if metric == "rain_probability" else model_name
            ] = score
    return scores


def _persist_drift_log(
    project,
    feature_results: pd.DataFrame,
    model_results: pd.DataFrame,
    in_cooldown: bool = False,
) -> None:
    def _resolve_action(is_drifted: bool) -> str:
        if not is_drifted:
            return "monitor"
        return "cooldown_skip" if in_cooldown else "retrain"

    run_time = pd.Timestamp.now(tz=KARACHI_TZ)
    entries = []
    for row in feature_results.itertuples(index=False):
        for drift_type, score, threshold, drifted in (
            ("feature_psi", row.psi, PSI_THRESHOLD, row.psi > PSI_THRESHOLD),
            ("feature_ks", row.ks_p_value, KS_P_VALUE_THRESHOLD, row.ks_p_value < KS_P_VALUE_THRESHOLD),
        ):
            entries.append(
                {
                    "time": run_time,
                    "metric": row.feature,
                    "drift_type": drift_type,
                    "score": float(score),
                    "threshold": float(threshold),
                    "action_taken": _resolve_action(drifted),
                }
            )
    for row in model_results.itertuples(index=False):
        entries.append(
            {
                "time": run_time,
                "metric": row.metric,
                "drift_type": f"model_{row.score_type}",
                "score": float(row.recent_score),
                "threshold": float(row.threshold),
                "action_taken": _resolve_action(row.drifted),
            }
        )


    schema = {
        "time": "timestamp",
        "metric": "string",
        "drift_type": "string",
        "score": "double",
        "threshold": "double",
        "action_taken": "string",
        DRIFT_LOG_PRECOMBINE_KEY: "bigint",
    }
    log_group = get_or_create_hudi_feature_group(
        project.get_feature_store(),
        name=DRIFT_LOG_GROUP_NAME,
        version=DRIFT_LOG_GROUP_VERSION,
        schema=schema,
        primary_key=["time", "metric", "drift_type"],
        precombine_key=DRIFT_LOG_PRECOMBINE_KEY,
        event_time="time",
        description="Feature and model performance drift results",
    )
    prepared_entries = prepare_hudi_upsert(
        pd.DataFrame(entries),
        ["time"],
        precombine_key=DRIFT_LOG_PRECOMBINE_KEY,
    )
    log_group.insert(prepared_entries, operation="upsert", wait=True)
    logger.info("Persisted %d drift results to Hopsworks '%s'", len(entries), DRIFT_LOG_GROUP_NAME)


def main() -> dict[str, bool | int]:
    project = _hopsworks_project()
    if project is None:
        raise RuntimeError("Hopsworks credentials and client are required for drift detection")

    registry = project.get_model_registry()
    baseline_model = registry.get_best_model(
        BASELINE_MODEL_NAME, "baseline_created_at", "max"
    )
    if baseline_model is None:
        raise RuntimeError(
            "No Hopsworks drift baseline is registered; run model training first"
        )
    baseline_path = Path(baseline_model.download()) / BASELINE_FILENAME
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Downloaded drift baseline is missing: {baseline_path}")
    baseline = joblib.load(baseline_path)

    observations, recent = _load_recent_features(project)
    results = compare_drift(baseline, recent.drop(columns="timestamp"))
    logger.info(
        "Drift thresholds: PSI > %.2f or KS p-value < %.2f",
        PSI_THRESHOLD,
        KS_P_VALUE_THRESHOLD,
    )
    for row in results.itertuples(index=False):
        logger.log(
            logging.WARNING if row.drifted else logging.INFO,
            "%s drift %s: PSI=%.4f, KS statistic=%.4f, p-value=%.4g",
            "DETECTED" if row.drifted else "not detected",
            row.feature,
            row.psi,
            row.ks_statistic,
            row.ks_p_value,
        )

    forecasts = _load_recent_forecasts(
        project,
        recent["timestamp"].min(),
        recent["timestamp"].max(),
    )
    model_results = pd.DataFrame()
    if not forecasts.empty:
        validation_scores = _load_validation_scores(project)
        model_results = compare_model_performance(
            forecasts,
            observations,
            validation_scores,
        )
        logger.info(
            "Model drift thresholds: regression error > %.0f%% over validation; "
            "rain Brier threshold is validation + %.2f (fallback %.2f); minimum matched rows=%d",
            MODEL_ERROR_INCREASE_THRESHOLD * 100,
            MODEL_BRIER_INCREASE_THRESHOLD,
            MODEL_BRIER_FALLBACK_THRESHOLD,
            MIN_MODEL_EVALUATION_ROWS,
        )
        for row in model_results.itertuples(index=False):
            logger.log(
                logging.WARNING if row.drifted else logging.INFO,
                "Model drift %s for %s: %s %.4f (threshold %.4f, %d rows)",
                "DETECTED" if row.drifted else "not detected",
                row.metric,
                row.score_type,
                row.recent_score,
                row.threshold,
                row.rows,
            )

    feature_drift_count = int(results["drifted"].sum())
    model_drift_count = int(model_results["drifted"].sum()) if not model_results.empty else 0
    raw_drift_detected = feature_drift_count > 0 or model_drift_count > 0

    in_cooldown = _in_retrain_cooldown(project) if raw_drift_detected else False
    trigger_retrain = raw_drift_detected and not in_cooldown

    _persist_drift_log(project, results, model_results, in_cooldown=in_cooldown)

    summary: dict[str, bool | int] = {
        "drift_detected": trigger_retrain,
        "raw_drift_detected": raw_drift_detected,
        "in_cooldown": in_cooldown,
        "feature_drift_count": feature_drift_count,
        "model_drift_count": model_drift_count,
    }
    logger.info("Drift summary: %s", summary)

    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
