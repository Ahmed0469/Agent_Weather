"""
Precipitation forecasting models.

Two separate models, as required by the project brief:
  1. PrecipitationMMModel  — regressor for precipitation amount (mm) in the
     next 24h. Precipitation is mostly zeros, so its distribution is logged
     during EDA.
  2. RainProbabilityModel  — classifier for any rain during the next 24 hours.

Shared features (common + metric-specific):
  precip_mm, rain_prob_pct, precip_roll_sum_6h/24h, humidity_pct,
  humidity_diff_3h, temp_c, temp_diff_3h, wind_speed_ms, wind_dir_sin/cos
"""

from __future__ import annotations

import logging

import numpy as np
from typing import Optional, Sequence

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

    Target: whether any hourly precipitation occurs in the next 24 hours.
    Built in train_models as target_rain_binary.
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
        # Logistic regression classifier (replaces RidgeClassifier, which has no
        # predict_proba and therefore no ROC-AUC — it was being compared
        # unfairly on accuracy against ROC-AUC models).
        result = self._train_logistic_regression()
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
    def _train_logistic_regression(
        self, Cs: Optional[Sequence[float]] = None
    ) -> Optional[tuple]:
        """Logistic regression with cross-validated regularisation.

        Unlike RidgeClassifier, LogisticRegression exposes ``predict_proba``,
        so ROC-AUC can be computed and the rain model is compared fairly
        against the other probabilistic classifiers. Inputs are standardised
        with train-only statistics (the scaler state is saved with the model
        at registration time).

        Uses LogisticRegressionCV to pick the best inverse-regularisation
        strength C from a grid. Falls back to a fixed C=1.0 if CV fails.
        """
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

        # Try cross-validated C selection first (ranked on ROC-AUC).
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
                chosen_c, len(Cs),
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
            # Validation windows need the last (lookback-1) rows as context, but
            # they must come from immediately *before* validation (observed
            # history right after the 24h gap). Using the pre-gap training tail
            # makes the first (lookback-1) validation windows jump across the
            # gap to history that ended up to 24h too early.
            if lookback > 1:
                val_start = int(self.val_row_indices[0])
                ctx_start = val_start - (lookback - 1)
                ctx_std = self._standardise(
                    self.df.iloc[ctx_start:val_start][self.feature_cols]
                    .astype(float)
                    .to_numpy()
                )
                Xval3 = (
                    windows(np.vstack([ctx_std, Xval_std]), lookback - 1)[
                        : len(Xval_std)
                    ]
                )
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
