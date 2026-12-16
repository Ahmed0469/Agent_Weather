"""
Precipitation forecasting models.

Two separate models, as required by the project brief:
  1. PrecipitationMMModel  — regressor for precipitation amount (mm) in the
     next 24h (clipped >= 0, with a Tweedie-loss XGBoost candidate for
     zero-inflated rainfall).
  2. RainProbabilityModel  — classifier for any rain during the next 24 hours
     (includes a probability-calibrated Random Forest candidate for Brier score).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np

from .base_metric import (
    FORECAST_HORIZON_HOURS,
    BaseMetricModel,
    _time_series_split,
)

logger = logging.getLogger("precipitation")

PRECIP_FEATURES = [
    "precip_mm",
    "rain_prob_pct",
    "precip_roll_sum_6h",
    "precip_roll_sum_24h",
    "humidity_pct",
    "humidity_diff_3h",
    "humidity_roll_mean_6h",
    "temp_c",
    "temp_diff_3h",
    "temp_humidity_index",
    "wind_speed_ms",
    "wind_dir_sin",
    "wind_dir_cos",
]


class PrecipitationMMModel(BaseMetricModel):
    """Regressor for precipitation amount (mm) 24 hours ahead."""

    TARGET_COL = "target_precip_mm"
    SOURCE_COL = "precip_mm"

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=PRECIP_FEATURES,
            metric_name="precipitation_mm",
            source_col=self.SOURCE_COL,
            clip_range=(0.0, None),
        )
        self._log_precip_eda()

    def _log_precip_eda(self) -> None:
        """Log the precipitation distribution (mostly-zeros check)."""
        series = self.df["precip_mm"].astype(float)
        total = len(series)
        zeros = int((series.fillna(0) == 0).sum())
        logger.info(
            "PRECIP EDA: rows=%d zero-mm=%.1f%% mean=%.3f max=%.2f",
            total,
            100.0 * zeros / max(total, 1),
            float(series.mean(skipna=True)),
            float(series.max(skipna=True)) if series.notna().any() else np.nan,
        )

    def _train_xgboost_tweedie(self):
        """XGBoost with Tweedie loss suited for zero-inflated rainfall."""
        try:
            from xgboost import XGBRegressor  # type: ignore
        except Exception as exc:
            logger.warning("[precipitation_mm] XGBoost Tweedie skipped: %s", exc)
            return None

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        y_tr = np.clip(self.y_train_fit, 0.0, None)
        model = XGBRegressor(
            objective="reg:tweedie",
            tweedie_variance_power=1.5,
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(Xtr, y_tr)
        y_pred = self._restore_target(model.predict(Xval))
        return self.eval_regressor("xgboost_tweedie", y_pred), model

    def _train_extra_models(self):
        results = []
        for trainer in (
            self.train_ridge,
            self.train_ridge_polynomial,
            self.train_random_forest,
            self.train_random_forest_tuned,
            self.train_extratrees,
            self.train_xgboost,
            self._train_xgboost_tweedie,
            self.train_lstm,
            self.train_sarimax,
        ):
            result = trainer()
            if result is not None:
                results.append(result)
        return results


class RainProbabilityModel(BaseMetricModel):
    """Classifier for 'rain in the next 24h'."""

    TARGET_COL = "target_rain_binary"
    SOURCE_COL = "precip_mm"

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=PRECIP_FEATURES,
            metric_name="rain_probability",
            is_classifier=True,
            source_col=self.SOURCE_COL,
        )
        self.y_train = self.y_train.astype(int)
        self.y_val = self.y_val.astype(int)
        self._log_rain_eda()

    def _log_rain_eda(self) -> None:
        pos = int(self.y_train.sum()) + int(self.y_val.sum())
        total = len(self.y_train) + len(self.y_val)
        logger.info(
            "RAIN EDA: train+val rows=%d positive-rain-24h=%.1f%%",
            total,
            100.0 * pos / max(total, 1),
        )

    def _train_extra_models(self):
        results = []
        for trainer in (
            lambda: self.train_random_forest(n_estimators=300, max_depth=12),
            lambda: self.train_random_forest_tuned(n_iter=20),
            self._train_calibrated_rf,
            lambda: self.train_extratrees(n_estimators=300, max_depth=12),
            lambda: self.train_xgboost(n_estimators=300, max_depth=6, learning_rate=0.1),
            self._train_logistic_regression,
            self._train_lstm_classifier,
        ):
            result = trainer()
            if result is not None:
                results.append(result)
        return results

    def _train_calibrated_rf(self) -> Optional[tuple]:
        """Sigmoid-calibrated Random Forest (without balanced class weights) for Brier score."""
        try:
            from sklearn.calibration import CalibratedClassifierCV  # type: ignore
            from sklearn.ensemble import RandomForestClassifier  # type: ignore
        except Exception as exc:
            logger.warning("[rain_probability] Calibrated RF skipped: %s", exc)
            return None

        try:
            Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
            base = RandomForestClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
            )
            model = CalibratedClassifierCV(
                estimator=base,
                method="sigmoid",
                cv=_time_series_split(n_splits=3),
            )
            model.fit(Xtr, self.y_train)
            y_pred = model.predict(Xval)
            y_prob = model.predict_proba(Xval)[:, 1]
            return self.eval_classifier("rf_calibrated", y_pred, y_prob), model
        except Exception as exc:
            logger.warning("[rain_probability] Calibrated RF failed: %s", exc)
            return None

    def _train_logistic_regression(
        self, Cs: Optional[Sequence[float]] = None
    ) -> Optional[tuple]:
        """Logistic regression with cross-validated regularisation."""
        try:
            from sklearn.linear_model import LogisticRegression, LogisticRegressionCV  # type: ignore
        except Exception as exc:
            logger.warning(
                "[rain_probability] Logistic regression skipped (scikit-learn unavailable): %s",
                exc,
            )
            return None

        if Cs is None:
            Cs = np.logspace(-5, 5, 11).tolist()

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        Xtr_std = self._standardise(Xtr)
        Xval_std = self._standardise(Xval)

        try:
            model = LogisticRegressionCV(
                Cs=list(Cs),
                cv=_time_series_split(),
                scoring="roc_auc",
                max_iter=5000,
                random_state=42,
            )
            model.fit(Xtr_std, self.y_train)
            chosen_c = float(model.C_)
            logger.info(
                "[rain_probability] LogisticRegressionCV selected C=%.6f (from %d candidates)",
                chosen_c,
                len(Cs),
            )
        except Exception as cv_exc:
            logger.warning(
                "[rain_probability] LogisticRegressionCV failed (%s) — falling back to fixed C=1.0",
                cv_exc,
            )
            model = LogisticRegression(C=1.0, max_iter=5000, random_state=42)
            model.fit(Xtr_std, self.y_train)
            chosen_c = 1.0

        y_pred = model.predict(Xval_std)
        y_prob = model.predict_proba(Xval_std)[:, 1]
        result = self.eval_classifier("logistic_regression", y_pred, y_prob)
        result.note = f"{result.note} | C={chosen_c:.6f}"
        return result, model

    def _train_lstm_classifier(
        self, epochs: int = 15, batch_size: int = 64, hidden: int = 32, lookback: int = 24
    ) -> Optional[tuple]:
        try:
            import tensorflow as tf  # type: ignore
            from tensorflow import keras  # type: ignore
        except Exception as exc:
            logger.warning(
                "[rain_probability] LSTM classifier skipped (TensorFlow unavailable): %s",
                exc,
            )
            return None
        try:
            Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
            n_features = Xtr.shape[1]
            Xtr_std = self._standardise(Xtr)
            Xval_std = self._standardise(Xval)

            def windows(X: np.ndarray, start: int) -> np.ndarray:
                pad = np.zeros((lookback - 1, n_features))
                Xp = np.vstack([pad, X])
                idx = np.arange(start, len(X))[:, None] + np.arange(lookback)[None, :]
                return Xp[idx]

            Xtr3 = windows(Xtr_std, 0)
            if lookback > 1:
                val_start = int(self.val_row_indices[0])
                ctx_start = val_start - (lookback - 1)
                ctx_std = self._standardise(
                    self.df.iloc[ctx_start:val_start][self.feature_cols]
                    .astype(float)
                    .to_numpy()
                )
                Xval3 = windows(np.vstack([ctx_std, Xval_std]), lookback - 1)[: len(Xval_std)]
            else:
                Xval3 = windows(Xval_std, 0)

            inner_start = len(Xtr3) - max(1, int(len(Xtr3) * 0.1))
            fit_end = inner_start - FORECAST_HORIZON_HOURS
            if fit_end < 1:
                raise ValueError("not enough training rows for a purged early-stopping split")
            X_fit, y_fit = Xtr3[:fit_end], self.y_train[:fit_end]
            X_inner, y_inner = Xtr3[inner_start:], self.y_train[inner_start:]

            inputs = keras.Input(shape=(lookback, n_features))
            x = keras.layers.LSTM(hidden)(inputs)
            outputs = keras.layers.Dense(1, activation="sigmoid")(x)
            model = keras.Model(inputs, outputs)
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )
            early = keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
            model.fit(
                X_fit,
                y_fit,
                validation_data=(X_inner, y_inner),
                epochs=epochs,
                batch_size=batch_size,
                shuffle=False,
                verbose=0,
                callbacks=[early],
            )
            y_pred_prob = model.predict(Xval3, verbose=0).ravel()
            y_pred = (y_pred_prob >= 0.5).astype(int)
            tf.keras.backend.clear_session()
            return self.eval_classifier("lstm", y_pred, y_pred_prob), model
        except Exception as exc:
            logger.warning("[rain_probability] LSTM classifier failed: %s", exc)
            return None