"""Detect feature and model-performance drift using Hopsworks data."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import time
from pathlib import Path
import os
import requests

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
    _insert_batch_with_retry,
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
DRIFT_WINDOW_HOURS = 168      # 7 days — live window for feature-drift comparison
FORECAST_HORIZON_HOURS = 24   # rain-label horizon: "rain in the next 24 hours"
PSI_THRESHOLD = 0.2
# KS p-value rule dropped: correlated hourly rows make KS p-values far too small
# Standardized mean-shift feature drift (PSI is informational only)
SHIFT_THRESHOLD = 1.5
MIN_DRIFTED_GROUPS = 2        # at least 2 feature groups must shift to count
RETRAIN_COOLDOWN_HOURS = 24   # Minimum hours between drift-triggered retraining runs
FEATURE_GROUPS = {
    "temperature": ["temp_c", "temp_humidity_index", "humidity_pct"],
    "air_quality": ["pm2_5", "pollution_dispersion_idx"],
    "wind":        ["wind_speed_ms", "wind_dir_sin", "wind_dir_cos"],
    "rain":        ["precip_mm", "rain_prob_pct"],
    "uv":          ["uv_index"],
}
MODEL_ERROR_INCREASE_THRESHOLD = 0.2  # kept for circular_mae (wind direction)
MODEL_RMSE_MULTIPLIER = 1.5       # recent_rmse > 1.5 × max(val_rmse, 0.05·std)
MODEL_RMSE_FLOOR_FACTOR = 0.05    # 0.05 × std of actuals as a scale-aware floor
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
    "wind_dir_sin",
    "wind_dir_cos",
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
    seasonal_features = features.sort_values("timestamp").tail(45 * 24)  # Last 45 days (~1,080 rows)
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


def _population_stability_index(reference: np.ndarray, current: np.ndarray, column: str | None = None) -> float:
    # Rain features have heavily zero-inflated distributions: quartiles collapse
    # to a single bin, making PSI blind to wet-vs-dry shifts. Use fixed edges.
    if column == "precip_mm":
        edges = np.array([-np.inf, 0.0, 0.1, 1.0, np.inf])
    elif column == "rain_prob_pct":
        edges = np.array([-np.inf, 0.0, 1.0, 10.0, 50.0, np.inf])
    elif reference.min() == reference.max():
        value = float(reference[0])
        margin = max(abs(value) * 1e-6, 1e-6)
        edges = np.array([-np.inf, value - margin, value + margin, np.inf])
    else:
        # 4 quantile bins (5 edges) suited for longer windows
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


def mean_shift(reference: np.ndarray, current: np.ndarray) -> float:
    """Standardized mean shift: |live_mean - baseline_mean| / baseline_std."""
    return abs(float(np.mean(current)) - float(np.mean(reference))) / (float(np.std(reference)) + 1e-9)


def count_drifted_groups(results_df: pd.DataFrame) -> int:
    """Count feature groups where ANY present feature has shift_drifted == True."""
    drifted = 0
    for _group_name, features in FEATURE_GROUPS.items():
        group_rows = results_df[results_df["feature"].isin(features)]
        present_drifted = group_rows[
            group_rows["shift_drifted"].fillna(False).astype(bool)
        ]
        if not present_drifted.empty:
            drifted += 1
    return int(drifted)


def compare_drift(
    baseline: dict[str, np.ndarray],
    current: pd.DataFrame,
) -> pd.DataFrame:
    """Return PSI, KS, and standardized mean-shift results for each comparable feature.

    PSI and KS are informational only (dashboard).  The retrain decision uses
    ``shift`` (standardized mean shift) grouped by ``FEATURE_GROUPS``.
    """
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

        psi = _population_stability_index(reference_values, current_values, column=column)
        ks_statistic, ks_p_value = ks_2samp(reference_values, current_values)
        shift = mean_shift(reference_values, current_values)
        shift_drifted = shift > SHIFT_THRESHOLD
        # Drift is PSI-based only for logging; mean-shift drives retraining.
        drifted = psi > PSI_THRESHOLD
        results.append(
            {
                "feature": column,
                "psi": psi,
                "ks_statistic": float(ks_statistic),
                "ks_p_value": float(ks_p_value),
                "shift": float(shift),
                "shift_drifted": bool(shift_drifted),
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
    query_cutoff = now_pkt - pd.Timedelta(hours=DRIFT_WINDOW_HOURS + FORECAST_HORIZON_HOURS + 6)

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

    cutoff = features["timestamp"].max() - pd.Timedelta(hours=DRIFT_WINDOW_HOURS)
    recent = features.loc[features["timestamp"] > cutoff]
    if recent.empty:
        raise RuntimeError(
            f"No feature rows found in the most recent {DRIFT_WINDOW_HOURS}-hour window"
        )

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
    # Align the filter window to the same timezone as the forecasts time column
    # (forecasts["time"] is tz-aware Asia/Karachi; start/end from feature data are tz-naive)
    if start.tzinfo is None:
        start = start.tz_localize(KARACHI_TZ)
    if end.tzinfo is None:
        end = end.tz_localize(KARACHI_TZ)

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
        logs = log_group.read(dataframe_type="pandas")
    except Exception as exc:
        logger.warning("Could not read '%s' for cooldown check: %s", DRIFT_LOG_GROUP_NAME, exc)
        return False

    if logs is None or logs.empty or "time" not in logs.columns or "results" not in logs.columns:
        return False

    logs = logs.copy()
    logs["time"] = _hopsworks_karachi_timestamps(logs["time"])
    recent = logs[logs["time"] >= cutoff]
    if recent.empty:
        return False

    # Each row's "results" column is a JSON array of metric objects;
    # check if any run in the window contains a "retrain" action.
    for _, row in recent.iterrows():
        try:
            entries = json.loads(row["results"])
            if any(e.get("action_taken") == "retrain" for e in entries):
                logger.info(
                    "Retrain cooldown active (retrain found in drift log run at %s PKT; cooldown=%dh)",
                    row["time"],
                    RETRAIN_COOLDOWN_HOURS,
                )
                return True
        except (json.JSONDecodeError, TypeError):
            continue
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

    if "precip_roll_sum_24h" in observations.columns:
        roll_sum = pd.to_numeric(observations["precip_roll_sum_24h"], errors="coerce")
        observations["target_rain_binary"] = roll_sum.gt(0).where(roll_sum.notna()).astype(float)
    elif "precip_mm" in observations.columns:
        precipitation = (
            pd.Series(
                pd.to_numeric(observations["precip_mm"], errors="coerce").to_numpy(),
                index=observations["timestamp"],
            )
            .resample("h")
            .asfreq()
            .ffill(limit=2)
        )
        rain_max = precipitation.rolling(
            window=FORECAST_HORIZON_HOURS, min_periods=FORECAST_HORIZON_HOURS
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
            std_of_actuals = float(np.std(actuals))
            threshold = MODEL_RMSE_MULTIPLIER * max(
                validation_score, MODEL_RMSE_FLOOR_FACTOR * std_of_actuals
            )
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
    trigger_retrain: bool = False,
    drifted_groups: int = 0,
) -> None:
    run_time = pd.Timestamp.now(tz=KARACHI_TZ)
    run_id = int(run_time.timestamp() * 1_000_000_000)  # nanoseconds, unique per run

    def _resolve_action(is_drifted: bool) -> str:
        if not is_drifted:
            return "monitor"
        if in_cooldown:
            return "cooldown_skip"
        return "retrain" if trigger_retrain else "monitor"

    results = []
    # feature_shift rows: score = standardized mean shift, drives retrain decision.
    for row in feature_results.itertuples(index=False):
        score = float(getattr(row, "shift", 0.0))
        drifted = bool(getattr(row, "shift_drifted", False))
        results.append(
            {
                "metric": row.feature,
                "drift_type": "feature_shift",
                "score": score,
                "threshold": float(SHIFT_THRESHOLD),
                "action_taken": "monitor",  # informational; group-level decision below
                "drifted": drifted,
            }
        )
    # feature_psi rows: informational only, never "retrain".
    for row in feature_results.itertuples(index=False):
        score = float(row.psi)
        drifted = bool(row.drifted)
        results.append(
            {
                "metric": row.feature,
                "drift_type": "feature_psi",
                "score": score,
                "threshold": float(PSI_THRESHOLD),
                "action_taken": "monitor",
                "drifted": drifted,
            }
        )
    # feature_ks rows: informational only.
    for row in feature_results.itertuples(index=False):
        score = float(row.ks_statistic)
        results.append(
            {
                "metric": row.feature,
                "drift_type": "feature_ks",
                "score": score,
                "threshold": float(PSI_THRESHOLD),
                "action_taken": "monitor",
                "drifted": False,
            }
        )
    # Group-level rows: one per feature group, action_taken drives retrain.
    feature_drifted_count = int(drifted_groups)
    for _group_name, features in FEATURE_GROUPS.items():
        group_rows = feature_results[
            feature_results["feature"].isin(features)
        ]
        group_drifted = bool(
            group_rows["shift_drifted"].fillna(False).astype(bool).any()
            if not group_rows.empty
            else False
        )
        results.append(
            {
                "metric": _group_name,
                "drift_type": "feature_group_shift",
                "score": float(1.0 if group_drifted else 0.0),
                "threshold": float(MIN_DRIFTED_GROUPS),
                "action_taken": _resolve_action(
                    group_drifted and trigger_retrain
                ),
                "drifted": group_drifted,
            }
        )
    for row in model_results.itertuples(index=False):
        results.append(
            {
                "metric": row.metric,
                "drift_type": f"model_{row.score_type}",
                "score": float(row.recent_score),
                "threshold": float(row.threshold),
                "action_taken": _resolve_action(row.drifted),
                "drifted": bool(row.drifted),
            }
        )

    entry = {
        "time": run_time,
        "run_id": run_id,
        "feature_drift_count": feature_drifted_count,
        "model_drift_count": int(model_results["drifted"].sum()) if not model_results.empty else 0,
        "trigger_retrain": str(bool(trigger_retrain)),
        "in_cooldown": str(bool(in_cooldown)),
        "results": json.dumps(results),
    }

    schema = {
        "time": "timestamp",
        "run_id": "bigint",
        "feature_drift_count": "bigint",
        "model_drift_count": "bigint",
        "trigger_retrain": "string",
        "in_cooldown": "string",
        "results": "string",
        DRIFT_LOG_PRECOMBINE_KEY:'bigint'
    }
    log_group = get_or_create_hudi_feature_group(
        project.get_feature_store(),
        name=DRIFT_LOG_GROUP_NAME,
        version=DRIFT_LOG_GROUP_VERSION,
        schema=schema,
        primary_key=["run_id"],
        precombine_key=DRIFT_LOG_PRECOMBINE_KEY,
        event_time="time",
        description="Feature and model performance drift results (single JSON row per run)",
    )
    prepared_entries = prepare_hudi_upsert(
        pd.DataFrame([entry]),
        ["time"],
        precombine_key=DRIFT_LOG_PRECOMBINE_KEY,
    )
    ok = _insert_batch_with_retry(log_group, prepared_entries)
    if ok:
        logger.info(
            "Persisted drift results (%d metrics) to Hopsworks '%s' as single run row %d",
            len(results),
            DRIFT_LOG_GROUP_NAME,
            run_id,
        )
    else:
        logger.warning("Drift log upsert failed after retries; results not persisted to Hopsworks.")


def _persistence_met(project, drifted_groups: int) -> bool:
    """Return True if the group-drift condition held in the current run and in both
    the ~24h-ago and ~48h-ago drift-log runs (tolerance +/- 2h).

    Reads drift_log once, finds the run whose time is closest to each lag target,
    and recomputes the group condition from logged feature_group_shift rows.
    Cold start / missing history / outage => not met (logged as INFO, no crash).
    """
    try:
        log_group = project.get_feature_store().get_feature_group(
            name=DRIFT_LOG_GROUP_NAME,
            version=DRIFT_LOG_GROUP_VERSION,
        )
    except Exception:
        logger.info("Persistence not met: drift_log feature group does not exist yet")
        return False
    try:
        logs = log_group.read(dataframe_type="pandas")
    except Exception as exc:
        logger.warning("Could not read drift log for persistence check: %s", exc)
        return False
    if logs is None or logs.empty or "time" not in logs.columns or "results" not in logs.columns:
        logger.info("Persistence not met: drift_log is empty or missing required columns")
        return False

    logs = logs.copy()
    logs["time"] = _hopsworks_karachi_timestamps(logs["time"])

    now = pd.Timestamp.now(tz=KARACHI_TZ)
    current_ok = drifted_groups >= MIN_DRIFTED_GROUPS

    def _group_condition_met(at_time: pd.Timestamp) -> bool:
        tolerance = pd.Timedelta(hours=2)
        window_start = at_time - tolerance
        window_end = at_time + tolerance
        candidates = logs[(logs["time"] >= window_start) & (logs["time"] <= window_end)]
        if candidates.empty:
            logger.info(
                "Persistence not met: no drift_log run within +/-2h of %s PKT", at_time
            )
            return False
        # Pick the run closest to the target time.
        nearest = candidates.iloc[(candidates["time"] - at_time).abs().argsort()[:1]]
        try:
            entries = json.loads(nearest.iloc[0]["results"])
        except (json.JSONDecodeError, TypeError, IndexError):
            logger.info(
                "Persistence not met: could not parse results for run near %s PKT", at_time
            )
            return False
        group_drifts = [
            e
            for e in entries
            if e.get("drift_type") == "feature_group_shift" and e.get("drifted", False)
        ]
        return int(len(group_drifts)) >= MIN_DRIFTED_GROUPS

    lag_24h = now - pd.Timedelta(hours=24)
    lag_48h = now - pd.Timedelta(hours=48)
    met_24h = _group_condition_met(lag_24h)
    met_48h = _group_condition_met(lag_48h)

    if current_ok and met_24h and met_48h:
        logger.info(
            "Persistence met: current run has %d drifted groups; ~24h and ~48h runs also met condition",
            drifted_groups,
        )
        return True
    reasons = []
    if not current_ok:
        reasons.append(f"current run has {drifted_groups} drifted groups (need {MIN_DRIFTED_GROUPS})")
    if not met_24h:
        reasons.append("~24h-ago run did not meet condition")
    if not met_48h:
        reasons.append("~48h-ago run did not meet condition")
    logger.info("Persistence not met: %s", "; ".join(reasons))
    return False


def _save_drift_state(feature_drift_count: int) -> None:
    """No-op: drift state is read from Hopsworks drift log, not a local file."""
    pass

def alert_team_via_github_issue(
    summary: dict[str, bool | int],
    feature_results: pd.DataFrame,
    model_results: pd.DataFrame,
) -> None:
    """Open a GitHub Issue when drift triggers retraining (uses built-in GITHUB_TOKEN)."""
    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")  # Automatically set in GitHub Actions (e.g. "Ahmed0469/Agent_Weather")
    if not token or not repo:
        logger.info("Skipping GitHub Issue alert (GITHUB_TOKEN or GITHUB_REPOSITORY not set).")
        return

    owner = repo.split("/")[0].strip() if "/" in repo else ""
    mention_user = (os.getenv("GITHUB_ALERT_MENTION") or owner).lstrip("@").strip()

    now_str = pd.Timestamp.now(tz=KARACHI_TZ).strftime("%Y-%m-%d %H:%M PKT")
    drifted_features = feature_results.loc[
        feature_results["shift_drifted"], ["feature", "shift"]
    ]
    drifted_models = (
        model_results.loc[model_results["drifted"], ["metric", "score_type", "recent_score", "threshold"]]
        if not model_results.empty
        else pd.DataFrame()
    )

    lines = [
        f"### Drift Alert & Retraining Triggered ({now_str})",
        "",
    ]
    if mention_user:
        lines.extend([f"**Attention:** @{mention_user}", ""])

    lines.extend([
        f"- **Drifted Feature Groups:** {summary['feature_drift_count']} (Persistence met: `{summary['persistence_met']}`)",
        f"- **Drifted Models:** {summary['model_drift_count']}",
        "- **Action Taken:** Retraining pipeline triggered automatically.",
        "",
    ])

    if not drifted_features.empty:
        lines.append("#### Shifted Features (`shift > 1.5`)")
        for row in drifted_features.itertuples(index=False):
            lines.append(f"- `{row.feature}`: shift = `{row.shift:.4f}`")
        lines.append("")

    if not drifted_models.empty:
        lines.append("#### Degraded Models")
        for row in drifted_models.itertuples(index=False):
            lines.append(
                f"- `{row.metric}` ({row.score_type}): `{row.recent_score:.4f}` > threshold `{row.threshold:.4f}`"
            )
        lines.append("")

    payload: dict[str, object] = {
        "title": f"[Drift Alert] Model retraining triggered ({now_str})",
        "body": "\n".join(lines),
        "labels": ["drift-alert", "automated"],
    }
    if mention_user:
        payload["assignees"] = [mention_user]

    try:
        resp = requests.post(
            f"https://api.github.com/repos/{repo}/issues",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        issue_url = resp.json().get("html_url", "")
        logger.info("Opened team drift alert GitHub Issue: %s", issue_url)
    except Exception as exc:
        logger.warning("Failed to open GitHub Issue for drift alert: %s", exc)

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
        "Drift thresholds: PSI > %.2f (informational); mean-shift > %.2f drives retrain decision",
        PSI_THRESHOLD,
        SHIFT_THRESHOLD,
    )
    for row in results.itertuples(index=False):
        logger.log(
            logging.WARNING if row.shift_drifted else logging.INFO,
            "%s drift %s: PSI=%.4f, shift=%.4f (threshold %.2f), KS statistic=%.4f, p-value=%.4g",
            "DETECTED" if row.shift_drifted else "not detected",
            row.feature,
            row.psi,
            row.shift,
            SHIFT_THRESHOLD,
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
            "Model drift thresholds: RMSE > 1.5x max(val_rmse, 0.05*std); "
            "rain Brier threshold is validation + %.2f (fallback %.2f); minimum matched rows=%d",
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

    drifted_groups = count_drifted_groups(results)
    model_drift_count = int(model_results["drifted"].sum()) if not model_results.empty else 0

    # Feature drift requires >= MIN_DRIFTED_GROUPS in current run AND persistence
    # (same condition met ~24h ago and ~48h ago).  PSI alone never triggers retrain.
    persistence_met = _persistence_met(project, drifted_groups)
    feature_drift_triggered = (
        drifted_groups >= MIN_DRIFTED_GROUPS and persistence_met
    )
    raw_drift_detected = feature_drift_triggered or model_drift_count > 0

    in_cooldown = _in_retrain_cooldown(project) if raw_drift_detected else False
    trigger_retrain = raw_drift_detected and not in_cooldown

    _persist_drift_log(
        project,
        results,
        model_results,
        in_cooldown=in_cooldown,
        trigger_retrain=trigger_retrain,
        drifted_groups=drifted_groups,
    )
    _save_drift_state(drifted_groups)

    summary: dict[str, bool | int] = {
        "drift_detected": trigger_retrain,
        "raw_drift_detected": raw_drift_detected,
        "in_cooldown": in_cooldown,
        "feature_drift_count": drifted_groups,
        "model_drift_count": model_drift_count,
        "persistence_met": persistence_met,
    }
    logger.info("Drift summary: %s", summary)

    if trigger_retrain:
        alert_team_via_github_issue(summary, results, model_results)

    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
