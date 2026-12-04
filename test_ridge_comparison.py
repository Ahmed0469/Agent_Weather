"""
Compare Ridge variants on real Hopsworks data:
1. Fixed alpha=1.0 (old behavior)
2. RidgeCV (cross-validated alpha)
3. Ridge Poly (polynomial features + RidgeCV)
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
logger = logging.getLogger("ridge_comparison")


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


def train_ridge_fixed(model: BaseMetricModel) -> EvalResult:
    """Old behavior: Ridge with fixed alpha=1.0."""
    from sklearn.linear_model import Ridge, RidgeClassifier

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)
    Xtr_std = model._standardise(Xtr)
    Xval_std = model._standardise(Xval)

    if model.is_classifier:
        clf = RidgeClassifier(random_state=42)
        clf.fit(Xtr, model.y_train)
        y_pred = clf.predict(Xval)
        y_prob = None
        if hasattr(clf, "predict_proba"):
            try:
                y_prob = clf.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        return model.eval_classifier("ridge_fixed", y_pred, y_prob)
    reg = Ridge(alpha=1.0, random_state=42)
    reg.fit(Xtr_std, model.y_train)
    y_pred = reg.predict(Xval_std)
    return model.eval_regressor("ridge_fixed", y_pred)


def train_ridge_cv(model: BaseMetricModel) -> tuple:
    """RidgeCV with log-spaced alpha grid."""
    from sklearn.linear_model import Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)
    Xtr_std = model._standardise(Xtr)
    Xval_std = model._standardise(Xval)

    alphas = np.logspace(-5, 5, 11).tolist()

    if model.is_classifier:
        cv = RidgeClassifierCV(alphas=list(alphas), cv=5)
        cv.fit(Xtr, model.y_train)
        chosen_alpha = float(cv.alpha_)
        model_obj = cv
        y_pred = model_obj.predict(Xval)
        y_prob = None
        if hasattr(model_obj, "predict_proba"):
            try:
                y_prob = model_obj.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        result = model.eval_classifier("ridge_cv", y_pred, y_prob)
    else:
        cv = RidgeCV(alphas=list(alphas), cv=5)
        cv.fit(Xtr_std, model.y_train)
        chosen_alpha = float(cv.alpha_)
        model_obj = cv
        y_pred = model_obj.predict(Xval_std)
        result = model.eval_regressor("ridge_cv", y_pred)

    result.note = f"{result.note} | alpha={chosen_alpha:.6f}"
    return result, chosen_alpha


def train_ridge_poly(model: BaseMetricModel, degree: int = 2) -> tuple:
    """Ridge with polynomial features + CV alpha selection."""
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.preprocessing import PolynomialFeatures

    Xtr, Xval = model._impute_train_val(model.X_train, model.X_val)

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Xtr_poly = poly.fit_transform(Xtr)
    Xval_poly = poly.transform(Xval)

    # Standardise expanded features with train-only stats (dimensions differ
    # from the model's pre-fitted _standardiser).
    med = np.nanmedian(Xtr_poly, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr_clean = np.where(
        np.isfinite(Xtr_poly), Xtr_poly, np.broadcast_to(med, Xtr_poly.shape)
    )
    x_mean = Xtr_clean.mean(axis=0)
    x_std = Xtr_clean.std(axis=0)
    x_std = np.where(x_std == 0.0, 1.0, x_std)
    Xtr_std = (Xtr_poly - x_mean) / x_std
    Xval_std = (Xval_poly - x_mean) / x_std

    alphas = np.logspace(-5, 5, 11).tolist()
    cv = RidgeCV(alphas=list(alphas), cv=5)
    cv.fit(Xtr_std, model.y_train)
    chosen_alpha = float(cv.alpha_)

    y_pred = cv.predict(Xval_std)
    result = model.eval_regressor("ridge_poly", y_pred)
    result.note = (
        f"{result.note} | alpha={chosen_alpha:.6f} | "
        f"poly_deg={degree} | n_features={Xtr_poly.shape[1]}"
    )
    return result, chosen_alpha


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
    print("RIDGE MODEL COMPARISON: Fixed vs CV vs Poly (degree=2)")
    print("=" * 120)

    for name, cls, is_clf in metric_classes:
        print(f"\n{'=' * 120}")
        print(f"METRIC: {name}")
        print(f"{'=' * 120}")

        model = cls(df)

        r_fixed = train_ridge_fixed(model)
        r_cv, a_cv = train_ridge_cv(model)
        r_poly = None
        a_poly = None
        if not model.is_classifier:
            r_poly, a_poly = train_ridge_poly(model)

        if is_clf:
            m_fixed = r_fixed.accuracy
            m_cv = r_cv.accuracy
            m_poly = r_poly.accuracy if r_poly is not None else None
            metric_name = "ACCURACY"
            higher_is_better = True
        else:
            m_fixed = r_fixed.rmse
            m_cv = r_cv.rmse
            m_poly = r_poly.rmse if r_poly is not None else None
            metric_name = "RMSE"
            higher_is_better = False

        print(f"\n  Fixed alpha=1.0   {metric_name}={m_fixed:.6f}")
        print(f"  RidgeCV           {metric_name}={m_cv:.6f}   (alpha={a_cv:.6f})")
        if r_poly is not None:
            print(f"  Ridge Poly(deg=2) {metric_name}={m_poly:.6f}   (alpha={a_poly:.6f})")
        else:
            print(f"  Ridge Poly(deg=2) skipped (classifier)")

        if not model.is_classifier:
            if higher_is_better:
                cv_improved = m_cv > m_fixed
                poly_improved = m_poly > m_fixed
                cv_diff = m_cv - m_fixed
                poly_diff = m_poly - m_fixed
            else:
                cv_improved = m_cv < m_fixed
                poly_improved = m_poly < m_fixed
                cv_diff = m_fixed - m_cv
                poly_diff = m_fixed - m_poly

        cv_status = "IMPROVED" if cv_improved else ("WORSE" if cv_diff != 0 else "SAME")
        print(f"  CV change:  {cv_diff:+.6f} -> {cv_status}")
        if r_poly is not None:
            poly_status = "IMPROVED" if poly_improved else ("WORSE" if poly_diff != 0 else "SAME")
            print(f"  Poly change: {poly_diff:+.6f} -> {poly_status}")

        naive = model.train_naive()[0]
        if is_clf:
            print(f"  Naive baseline   ACCURACY={naive.accuracy:.6f}")
        else:
            print(f"  Naive baseline   RMSE={naive.rmse:.6f}")


if __name__ == "__main__":
    main()