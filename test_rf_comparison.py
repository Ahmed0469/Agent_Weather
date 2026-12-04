"""
Compare Random Forest variants on real Hopsworks data.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_training.metrics.base_metric import BaseMetricModel, EvalResult
from model_training.metrics.wind import WindSpeedModel
from model_training.metrics.temperature import TemperatureModel
from model_training.metrics.humidity import HumidityModel
from model_training.metrics.aqi import PM25Model
from model_training.metrics.uv_index import UVIndexModel
from model_training.metrics.precipitation import PrecipitationMMModel, RainProbabilityModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rf_comparison")


def load_and_prepare() -> pd.DataFrame:
    csv_path = REPO_ROOT / "weather_historical_features.csv"
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.set_index("timestamp").resample("h").first().reset_index()
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    h = 24
    SOURCE_FOR_TARGET = {
        "target_temp_c": "temp_c",
        "target_humidity_pct": "humidity_pct",
        "target_precip_mm": "precip_mm",
        "target_rain_binary": "precip_mm",
        "target_uv_index": "uv_index",
        "target_wind_speed_ms": "wind_speed_ms",
        "target_wind_dir_sin": "wind_dir_sin",
        "target_wind_dir_cos": "wind_dir_cos",
        "target_pm2_5": "pm2_5",
    }
    df = df.copy()
    for target_col, source_col in SOURCE_FOR_TARGET.items():
        if source_col in df.columns:
            df[target_col] = df[source_col].shift(-h)
    if "precip_mm" in df.columns:
        df["target_rain_binary"] = (df["precip_mm"].shift(-h) > 0).astype("Int64")
    df = df.iloc[:-h].reset_index(drop=True)
    return df
    return df


def train_rf_current(model: BaseMetricModel) -> tuple:
    """Current RF: n_estimators=200, max_depth=10 (matches base_metric default)."""
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)

    if model.is_classifier:
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        )
        clf.fit(Xtr, model.y_train.astype(int))
        y_pred = clf.predict(Xval)
        y_prob = None
        if len(clf.classes_) > 1:
            try:
                y_prob = clf.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        result = model.eval_classifier("rf_current", y_pred, y_prob)
    else:
        reg = RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        )
        reg.fit(Xtr, model.y_train)
        y_pred = reg.predict(Xval)
        result = model.eval_regressor("rf_current", y_pred)
    return result, reg if not model.is_classifier else clf


def train_rf_tuned(model: BaseMetricModel, n_iter: int = 30) -> tuple:
    """Tuned RF with RandomizedSearchCV hyperparameter search."""
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.model_selection import RandomizedSearchCV

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)

    param_dist = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 10, 20, 30, 50],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", None],
        "bootstrap": [True, False],
    }

    if model.is_classifier:
        param_dist["class_weight"] = ["balanced", "balanced_subsample", None]
        base = RandomForestClassifier(random_state=42)
        scoring = "roc_auc" if len(np.unique(model.y_train)) > 1 else "accuracy"
        cv = RandomizedSearchCV(
            base, param_dist, n_iter=n_iter, cv=3, scoring=scoring,
            random_state=42, n_jobs=-1, verbose=0,
        )
        cv.fit(Xtr, model.y_train.astype(int))
        model_obj = cv.best_estimator_
        logger.info(
            "[%s] RF tuned best params: %s (score=%.4f)",
            model.metric_name, cv.best_params_, cv.best_score_,
        )
        y_pred = model_obj.predict(Xval)
        y_prob = None
        if len(model_obj.classes_) > 1:
            try:
                y_prob = model_obj.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        result = model.eval_classifier("rf_tuned", y_pred, y_prob)
    else:
        base = RandomForestRegressor(random_state=42)
        cv = RandomizedSearchCV(
            base, param_dist, n_iter=n_iter, cv=3, scoring="neg_root_mean_squared_error",
            random_state=42, n_jobs=-1, verbose=0,
        )
        cv.fit(Xtr, model.y_train)
        model_obj = cv.best_estimator_
        logger.info(
            "[%s] RF tuned best params: %s (score=%.4f)",
            model.metric_name, cv.best_params_, -cv.best_score_,
        )
        y_pred = model_obj.predict(Xval)
        result = model.eval_regressor("rf_tuned", y_pred)

    result.note = f"{result.note} | params={cv.best_params_}"
    return result, model_obj


def train_extratrees(model: BaseMetricModel) -> tuple:
    """ExtraTrees (extremely randomized trees) as an alternative to RF."""
    from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)

    if model.is_classifier:
        clf = ExtraTreesClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        )
        clf.fit(Xtr, model.y_train.astype(int))
        y_pred = clf.predict(Xval)
        y_prob = None
        if len(clf.classes_) > 1:
            try:
                y_prob = clf.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        result = model.eval_classifier("extratrees", y_pred, y_prob)
    else:
        reg = ExtraTreesRegressor(
            n_estimators=200, max_depth=10, random_state=42
        )
        reg.fit(Xtr, model.y_train)
        y_pred = reg.predict(Xval)
        result = model.eval_regressor("extratrees", y_pred)
    return result, reg if not model.is_classifier else clf

def train_rf_pruned(model: BaseMetricModel, importance_threshold: float = 0.001) -> tuple:
    """Feature-pruned RF: drop near-zero importance features, retrain."""
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)

    if model.is_classifier:
        base_clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        )
        base_clf.fit(Xtr, model.y_train.astype(int))
        importances = base_clf.feature_importances_
    else:
        base_reg = RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        )
        base_reg.fit(Xtr, model.y_train)
        importances = base_reg.feature_importances_

    keep_mask = importances >= importance_threshold
    keep_indices = np.where(keep_mask)[0]
    n_kept = len(keep_indices)
    if n_kept == 0:
        keep_indices = np.arange(len(importances))
        n_kept = len(importances)

    logger.info(
        "[%s] RF pruned: kept %d/%d features (threshold=%.4f)",
        model.metric_name, n_kept, len(importances), importance_threshold,
    )

    Xtr_pruned = Xtr[:, keep_indices]
    Xval_pruned = Xval[:, keep_indices]

    if model.is_classifier:
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        )
        clf.fit(Xtr_pruned, model.y_train.astype(int))
        y_pred = clf.predict(Xval_pruned)
        y_prob = None
        if len(clf.classes_) > 1:
            try:
                y_prob = clf.predict_proba(Xval_pruned)[:, 1]
            except Exception:
                pass
        result = model.eval_classifier("rf_pruned", y_pred, y_prob)
    else:
        reg = RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        )
        reg.fit(Xtr_pruned, model.y_train)
        y_pred = reg.predict(Xval_pruned)
        result = model.eval_regressor("rf_pruned", y_pred)

    kept_names = [model.feature_cols[i] for i in keep_indices]
    result.note = f"{result.note} | kept_features={kept_names}"
    return result, keep_indices


def main():
    df = load_and_prepare()
    logger.info("Loaded %d rows from CSV", len(df))
    df = add_targets(df)
    logger.info("After targets: %d rows", len(df))

    metric_classes = [
        ("Temperature", TemperatureModel, False),
        ("Humidity", HumidityModel, False),
        ("Precipitation MM", PrecipitationMMModel, False),
        ("UV Index", UVIndexModel, False),
        ("Wind Speed", WindSpeedModel, False),
        ("PM2.5", PM25Model, False),
        ("Rain Probability", RainProbabilityModel, True),
    ]

    print("\n" + "=" * 120)
    print("RANDOM FOREST COMPARISON: Current vs Tuned vs ExtraTrees vs Pruned")
    print("=" * 120)

    for name, cls, is_clf in metric_classes:
        print(f"\n{'=' * 120}")
        print(f"METRIC: {name}")
        print(f"{'=' * 120}")

        model = cls(df)

        r_cur, _ = train_rf_current(model)
        r_tun, _ = train_rf_tuned(model, n_iter=20)
        r_ext, _ = train_extratrees(model)
        r_pru, _ = train_rf_pruned(model)

        if is_clf:
            m_cur = r_cur.accuracy
            m_tun = r_tun.accuracy
            m_ext = r_ext.accuracy
            m_pru = r_pru.accuracy
            metric_name = "ACCURACY"
            higher_is_better = True
        else:
            m_cur = r_cur.rmse
            m_tun = r_tun.rmse
            m_ext = r_ext.rmse
            m_pru = r_pru.rmse
            metric_name = "RMSE"
            higher_is_better = False

        print(f"\n  RF current        {metric_name}={m_cur:.6f}")
        print(f"  RF tuned          {metric_name}={m_tun:.6f}")
        print(f"  ExtraTrees        {metric_name}={m_ext:.6f}")
        print(f"  RF pruned         {metric_name}={m_pru:.6f}")

        results_list = [
            ("current", m_cur, r_cur),
            ("tuned", m_tun, r_tun),
            ("extratrees", m_ext, r_ext),
            ("pruned", m_pru, r_pru),
        ]
        if higher_is_better:
            best_name, best_val = max(results_list, key=lambda x: x[1])[:2]
        else:
            best_name, best_val = min(results_list, key=lambda x: x[1])[:2]
        print(f"\n  BEST: {best_name} ({metric_name}={best_val:.6f})")

        naive = model.train_naive()[0]
        if is_clf:
            print(f"  Naive baseline    ACCURACY={naive.accuracy:.6f}")
        else:
            print(f"  Naive baseline    RMSE={naive.rmse:.6f}")


if __name__ == "__main__":
    main()