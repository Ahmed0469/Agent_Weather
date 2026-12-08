"""
Wind forecasting models.

Wind speed:
  Regressor for wind_speed_ms 24 hours ahead.
Wind direction:
  Predicts wind_dir_sin and wind_dir_cos as TWO separate targets, then converts
  back with atan2(sin, cos). Raw degrees are never regressed because 359° and
  1° are neighbours.

Common + metric-specific features:
  wind_speed_ms, wind_speed_diff_1h/3h, wind_speed_roll_mean_6h/24h,
  wind_dir_sin/cos, temp_diff_3h, humidity_pct
"""

from __future__ import annotations

import logging

import numpy as np

from .base_metric import BaseMetricModel, EvalResult, _time_series_split

WIND_FEATURES = [
    "wind_speed_ms",
    "wind_speed_diff_1h",
    "wind_speed_diff_3h",
    "wind_speed_roll_mean_6h",
    "wind_speed_roll_mean_24h",
    "wind_dir_sin",
    "wind_dir_cos",
    "temp_diff_3h",
    "humidity_pct",
]


def decode_wind_direction(sin_vals, cos_vals):
    """Convert predicted sin/cos back to degrees in [0, 360)."""
    sin_vals = np.asarray(sin_vals, dtype=float)
    cos_vals = np.asarray(cos_vals, dtype=float)
    return (np.degrees(np.arctan2(sin_vals, cos_vals)) % 360.0)


def circ_err(pred_deg, true_deg):
    """Circular absolute error in degrees (wraps at the 360/0 boundary)."""
    return np.abs((pred_deg - true_deg + 180.0) % 360.0 - 180.0)


class WindSpeedModel(BaseMetricModel):
    TARGET_COL = "target_wind_speed_ms"
    SOURCE_COL = "wind_speed_ms"

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=WIND_FEATURES,
            metric_name="wind_speed",
            source_col=self.SOURCE_COL,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (self.train_ridge, self.train_ridge_polynomial, self.train_random_forest, self.train_random_forest_tuned, self.train_extratrees, self.train_xgboost, self.train_lstm, self.train_sarimax):
            result = trainer()
            if result is not None:
                # result is now (EvalResult, model) tuple
                results.append(result)
        return results


class WindDirectionModel(BaseMetricModel):
    """
    Wind direction: sin and cos are trained as a single pair (one model family
    for both), scored jointly on the decoded angle using circular MAE in degrees.
    Raw degrees are never regressed — 359° and 1° are neighbours.

    The registered object is a dict bundle: {"family": str, "sin": model, "cos": model}.
    """

    TARGET_SIN = "target_wind_dir_sin"
    TARGET_COS = "target_wind_dir_cos"
    SOURCE_COL = "wind_dir_deg"

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_SIN,
            feature_cols=WIND_FEATURES,
            metric_name="wind_direction",
            source_col=self.SOURCE_COL,
        )

        train_rows = self.df.iloc[self.train_row_indices]
        val_rows = self.df.iloc[self.val_row_indices]

        # Targets: 24h-ahead shifted sin/cos.
        sin_target_train = train_rows[self.TARGET_SIN].astype(float).to_numpy()
        sin_target_val = val_rows[self.TARGET_SIN].astype(float).to_numpy()
        cos_target_train = train_rows[self.TARGET_COS].astype(float).to_numpy()
        cos_target_val = val_rows[self.TARGET_COS].astype(float).to_numpy()
        # Naive inputs: current (unshifted) sin/cos features.
        sin_current_train = train_rows["wind_dir_sin"].astype(float).to_numpy()
        sin_current_val = val_rows["wind_dir_sin"].astype(float).to_numpy()
        cos_current_train = train_rows["wind_dir_cos"].astype(float).to_numpy()
        cos_current_val = val_rows["wind_dir_cos"].astype(float).to_numpy()

        self.y_sin_train = sin_target_train
        self.y_sin_val = sin_target_val
        self.y_cos_train = cos_target_train
        self.y_cos_val = cos_target_val
        # Naive inputs: current (unshifted) sin/cos features. Keep train copies
        # so we can impute NaN in the validation set using train statistics.
        self.cur_sin_train = sin_current_train
        self.cur_cos_train = cos_current_train
        self.cur_sin_val = sin_current_val
        self.cur_cos_val = cos_current_val

    def run(self) -> list[EvalResult]:
        """Train sin+cos pairs per family, score on decoded angle circular MAE."""
        from model_training.registry import register_model

        # True angle 24h ahead (decoded from shifted sin/cos targets).
        true_deg = decode_wind_direction(self.y_sin_val, self.y_cos_val)

        # Naive baseline: decode current direction (value 24h ago relative to target).
        # Impute NaN using train medians (feature NaN does not imply target NaN).
        cur_sin_med = float(np.nanmedian(self.cur_sin_train))
        cur_cos_med = float(np.nanmedian(self.cur_cos_train))
        cur_sin_clean = np.where(np.isnan(self.cur_sin_val), cur_sin_med, self.cur_sin_val)
        cur_cos_clean = np.where(np.isnan(self.cur_cos_val), cur_cos_med, self.cur_cos_val)
        naive_deg = decode_wind_direction(cur_sin_clean, cur_cos_clean)
        naive_mae = float(circ_err(naive_deg, true_deg).mean())
        naive_result = EvalResult(
            model_name="naive (t-24h)",
            rmse=naive_mae,
            higher_is_better=False,
            note=f"naive circular MAE={naive_mae:.2f}°",
        )
        results = [naive_result]

        # Impute + standardise once (train statistics only — no leakage).
        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        Xtr_std = self._standardise(Xtr)
        Xval_std = self._standardise(Xval)

        candidates: dict[str, tuple[object, object]] = {}

        # --- Ridge pair (same family for sin and cos) ---
        try:
            from sklearn.linear_model import Ridge  # type: ignore
            m_sin = Ridge(alpha=1.0, random_state=42)
            m_sin.fit(Xtr_std, self.y_sin_train)
            m_cos = Ridge(alpha=1.0, random_state=42)
            m_cos.fit(Xtr_std, self.y_cos_train)
            pred_deg = decode_wind_direction(
                m_sin.predict(Xval_std), m_cos.predict(Xval_std)
            )
            mae = float(circ_err(pred_deg, true_deg).mean())
            results.append(
                EvalResult(
                    model_name="ridge",
                    rmse=mae,
                    higher_is_better=False,
                    note=f"ridge circular MAE={mae:.2f}°",
                )
            )
            candidates["ridge"] = (m_sin, m_cos)
        except Exception as exc:
            logging.getLogger("train_models").warning("[%s] ridge pair skipped: %s", self.metric_name, exc)

        # --- Random Forest pair (same family for sin and cos) ---
        try:
            from sklearn.ensemble import RandomForestRegressor  # type: ignore
            m_sin = RandomForestRegressor(
                n_estimators=200, max_depth=None, random_state=42
            )
            m_sin.fit(Xtr, self.y_sin_train)
            m_cos = RandomForestRegressor(
                n_estimators=200, max_depth=None, random_state=42
            )
            m_cos.fit(Xtr, self.y_cos_train)
            pred_deg = decode_wind_direction(
                m_sin.predict(Xval), m_cos.predict(Xval)
            )
            mae = float(circ_err(pred_deg, true_deg).mean())
            results.append(
                EvalResult(
                    model_name="random_forest",
                    rmse=mae,
                    higher_is_better=False,
                    note=f"random_forest circular MAE={mae:.2f}°",
                )
            )
            candidates["random_forest"] = (m_sin, m_cos)
        except Exception as exc:
            logging.getLogger("train_models").warning("[%s] random_forest pair skipped: %s", self.metric_name, exc)

        # --- Random Forest Tuned pair ---
        try:
            from sklearn.ensemble import RandomForestRegressor  # type: ignore
            from sklearn.model_selection import RandomizedSearchCV  # type: ignore

            param_dist = {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [None, 10, 20, 30, 50],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", None],
                "bootstrap": [True, False],
            }

            base_sin = RandomForestRegressor(random_state=42)
            cv_sin = RandomizedSearchCV(
                base_sin, param_dist, n_iter=15, cv=_time_series_split(n_splits=3),
                scoring="neg_root_mean_squared_error",
                random_state=42, n_jobs=-1, verbose=0,
            )
            cv_sin.fit(Xtr, self.y_sin_train)
            m_sin_tuned = cv_sin.best_estimator_

            base_cos = RandomForestRegressor(random_state=42)
            cv_cos = RandomizedSearchCV(
                base_cos, param_dist, n_iter=15, cv=_time_series_split(n_splits=3),
                scoring="neg_root_mean_squared_error",
                random_state=42, n_jobs=-1, verbose=0,
            )
            cv_cos.fit(Xtr, self.y_cos_train)
            m_cos_tuned = cv_cos.best_estimator_

            pred_deg = decode_wind_direction(
                m_sin_tuned.predict(Xval), m_cos_tuned.predict(Xval)
            )
            mae = float(circ_err(pred_deg, true_deg).mean())
            results.append(
                EvalResult(
                    model_name="random_forest_tuned",
                    rmse=mae,
                    higher_is_better=False,
                    note=f"rf_tuned circular MAE={mae:.2f}° | sin_params={cv_sin.best_params_} | cos_params={cv_cos.best_params_}",
                )
            )
            candidates["random_forest_tuned"] = (m_sin_tuned, m_cos_tuned)
        except Exception as exc:
            logging.getLogger("train_models").warning("[%s] rf_tuned pair skipped: %s", self.metric_name, exc)

        # --- ExtraTrees pair ---
        try:
            from sklearn.ensemble import ExtraTreesRegressor  # type: ignore
            m_sin = ExtraTreesRegressor(
                n_estimators=200, max_depth=None, random_state=42
            )
            m_sin.fit(Xtr, self.y_sin_train)
            m_cos = ExtraTreesRegressor(
                n_estimators=200, max_depth=None, random_state=42
            )
            m_cos.fit(Xtr, self.y_cos_train)
            pred_deg = decode_wind_direction(
                m_sin.predict(Xval), m_cos.predict(Xval)
            )
            mae = float(circ_err(pred_deg, true_deg).mean())
            results.append(
                EvalResult(
                    model_name="extratrees",
                    rmse=mae,
                    higher_is_better=False,
                    note=f"extratrees circular MAE={mae:.2f}°",
                )
            )
            candidates["extratrees"] = (m_sin, m_cos)
        except Exception as exc:
            logging.getLogger("train_models").warning("[%s] extratrees pair skipped: %s", self.metric_name, exc)

        # --- XGBoost pair (same family for sin and cos) ---
        try:
            from xgboost import XGBRegressor  # type: ignore
            m_sin = XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1
            )
            m_sin.fit(Xtr, self.y_sin_train)
            m_cos = XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1
            )
            m_cos.fit(Xtr, self.y_cos_train)
            pred_deg = decode_wind_direction(
                m_sin.predict(Xval), m_cos.predict(Xval)
            )
            mae = float(circ_err(pred_deg, true_deg).mean())
            results.append(
                EvalResult(
                    model_name="xgboost",
                    rmse=mae,
                    higher_is_better=False,
                    note=f"xgboost circular MAE={mae:.2f}°",
                )
            )
            candidates["xgboost"] = (m_sin, m_cos)
        except Exception as exc:
            logging.getLogger("train_models").warning("[%s] xgboost pair skipped: %s", self.metric_name, exc)

        self._log_results(results)

        # Select best non-naive pair by circular MAE.
        non_naive = [r for r in results if not r.model_name.startswith("naive")]
        if not non_naive:
            return results

        best = min(
            non_naive, key=lambda r: r.rmse if r.rmse is not None else np.inf
        )

        if best.rmse is None or best.rmse >= naive_mae:
            logging.getLogger("train_models").info(
                "[%s] best model %s (%.2f°) not better than naive (%.2f°) — not registering",
                self.metric_name,
                best.model_name,
                best.rmse,
                naive_mae,
            )
            return results

        bundle = {
            "family": best.model_name,
            "sin": candidates[best.model_name][0],
            "cos": candidates[best.model_name][1],
            # Scaler / imputation state (train-only statistics) so inference can
            # rebuild exactly the scaled inputs the sin/cos Ridge pair saw.
            "impute_med": self._impute_med,
            "x_mean": self._x_mean,
            "x_std": self._x_std,
            "feature_cols": self.feature_cols,
        }
        register_model(
            metric_name=self.metric_name,
            model_obj=bundle,
            score=best.rmse,
            higher_is_better=False,
            model_name=f"{self.metric_name}_model",
        )
        return results
