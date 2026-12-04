"""
Precipitation forecasting models.

Two separate models, as required by the project brief:
  1. PrecipitationMMModel  — regressor for precipitation amount (mm) in the
     next 24h. Precipitation is mostly zeros, so its distribution is logged
     during EDA.
  2. RainProbabilityModel  — Random Forest classifier for "rain in the next
     24h" (binary target derived from precip_mm shifted -24 > 0).

Shared features (common + metric-specific):
  precip_mm, rain_prob_pct, precip_roll_sum_6h/24h, humidity_pct,
  humidity_diff_3h, temp_c, temp_diff_3h, wind_speed_ms, wind_dir_sin/cos
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from typing import Optional, Sequence

from .base_metric import BaseMetricModel

logger = logging.getLogger("precipitation")

PRECIP_FEATURES = [
    "precip_mm",
    "rain_prob_pct",
    "precip_roll_sum_6h",
    "precip_roll_sum_24h",
    "humidity_pct",
    "humidity_diff_3h",
    "temp_c",
    "temp_diff_3h",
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
        )
        self._log_precip_eda()

    def _log_precip_eda(self) -> None:
        """Log the precipitation distribution (mostly-zeros check)."""
        series = self.df["precip_mm"].astype(float)
        total = len(series)
        zeros = int((series.fillna(0) == 0).sum())
        logger.info(
            "PRECIP EDA: rows=%d zero-mm=%.1f%% mean=%.3f max=%.2f",
            total, 100.0 * zeros / max(total, 1), float(series.mean(skipna=True)),
            float(series.max(skipna=True)) if series.notna().any() else np.nan,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (self.train_ridge, self.train_ridge_polynomial, self.train_random_forest, self.train_random_forest_tuned, self.train_extratrees, self.train_xgboost, self.train_lstm, self.train_sarimax):
            result = trainer()
            if result is not None:
                results.append(result)
        return results


class RainProbabilityModel(BaseMetricModel):
    """
    Classifier for "rain in the next 24h".

    Target: binary (precip_mm shifted -24 > 0). Built in train_models as
    target_rain_binary so no 24h-ahead value leaks into the features.
    Uses the same features as the mm regressor.
    """

    TARGET_COL = "target_rain_binary"
    SOURCE_COL = "precip_mm"  # naive baseline = whether it is raining now

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=PRECIP_FEATURES,
            metric_name="rain_probability",
            is_classifier=True,
            source_col=self.SOURCE_COL,
        )
        # Binary target stored as nullable Int64 in the dataframe; coerce here.
        self.y_train = self.y_train.astype(int)
        self.y_val = self.y_val.astype(int)
        self._log_rain_eda()

    def _log_rain_eda(self) -> None:
        pos = int(self.y_train.sum()) + int(self.y_val.sum())
        total = len(self.y_train) + len(self.y_val)
        logger.info(
            "RAIN EDA: train+val rows=%d positive-rain-24h=%.1f%%",
            total, 100.0 * pos / max(total, 1),
        )

    def _train_extra_models(self):
        results = []
        # Random Forest classifier (specified model family).
        result = self.train_random_forest(n_estimators=300, max_depth=12)
        if result is not None:
            results.append(result)
        # Random Forest with tuned hyperparameters.
        result = self.train_random_forest_tuned(n_iter=20)
        if result is not None:
            results.append(result)
        # ExtraTrees classifier.
        result = self.train_extratrees(n_estimators=300, max_depth=12)
        if result is not None:
            results.append(result)
        # XGBoost classifier.
        result = self.train_xgboost(n_estimators=300, max_depth=6, learning_rate=0.1)
        if result is not None:
            results.append(result)
        # Ridge classifier.
        result = self._train_ridge_classifier()
        if result is not None:
            results.append(result)
        # LSTM classifier.
        result = self._train_lstm_classifier()
        if result is not None:
            results.append(result)
        return results

    # ------------------------------------------------------------------ #
    # Classifier-specific trainers (Ridge + LSTM)                        #
    # ------------------------------------------------------------------ #
    def _train_ridge_classifier(
        self, alphas: Optional[Sequence[float]] = None
    ) -> Optional[tuple]:
        """Ridge classifier with cross-validated alpha selection.

        Uses RidgeClassifierCV to pick the best regularisation strength from a
        grid of alphas. Falls back to a fixed RidgeClassifier if CV fails.
        """
        try:
            from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV  # type: ignore
        except Exception as exc:
            logger.warning(
                "[rain_probability] Ridge classifier skipped (scikit-learn unavailable): %s",
                exc,
            )
            return None

        if alphas is None:
            alphas = np.logspace(-5, 5, 11).tolist()

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)

        # Try cross-validated alpha selection first.
        try:
            model = RidgeClassifierCV(alphas=list(alphas), cv=5)
            model.fit(Xtr, self.y_train)
            chosen_alpha = float(model.alpha_)
            logger.info(
                "[rain_probability] RidgeClassifierCV selected alpha=%.6f (from %d candidates)",
                chosen_alpha, len(alphas),
            )
        except Exception as cv_exc:
            logger.warning(
                "[rain_probability] RidgeClassifierCV failed (%s) — falling back to fixed RidgeClassifier",
                cv_exc,
            )
            model = RidgeClassifier(random_state=42)
            model.fit(Xtr, self.y_train)
            chosen_alpha = 1.0

        y_pred = model.predict(Xval)
        y_prob = None
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(Xval)[:, 1]
            except Exception:
                pass
        result = self.eval_classifier("ridge", y_pred, y_prob)
        result.note = f"{result.note} | alpha={chosen_alpha:.6f}"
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
            Xval3 = (
                windows(np.vstack([Xtr_std[-(lookback - 1) :], Xval_std]), lookback - 1)[
                    : len(Xval_std)
                ]
                if lookback > 1
                else windows(Xval_std, 0)
            )

            n_inner = max(1, int(len(Xtr3) * 0.1))
            X_fit, y_fit = Xtr3[:-n_inner], self.y_train[:-n_inner]
            X_inner, y_inner = Xtr3[-n_inner:], self.y_train[-n_inner:]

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
