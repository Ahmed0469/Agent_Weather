"""
PM2.5 forecasting model (replaces AQI).

AQI is a deterministic calculation from PM2.5 (via pm25_to_aqi()), so the model
learns PM2.5 directly instead of the derived AQI value.
Includes wind direction + 24h thermal/humidity context, >=0 physical clipping,
and a Pseudo-Huber XGBoost trainer to reduce sensitivity to extreme pollution spikes.
"""

from __future__ import annotations

import logging

from .base_metric import BaseMetricModel

logger = logging.getLogger("aqi")


class PM25Model(BaseMetricModel):
    TARGET_COL = "target_pm2_5"
    SOURCE_COL = "pm2_5"

    FEATURES = [
        "pm2_5",
        "pm2_5_diff_1h",
        "pm2_5_diff_3h",
        "pm2_5_roll_mean_6h",
        "pm2_5_roll_mean_24h",
        "pm2_5_roll_std_6h",
        "wind_speed_ms",
        "wind_speed_roll_mean_24h",
        "wind_dir_sin",
        "wind_dir_cos",
        "humidity_pct",
        "humidity_roll_mean_24h",
        "precip_roll_sum_24h",
        "pollution_dispersion_idx",
        "temp_c",
        "temp_roll_mean_24h",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="pm2_5",
            source_col=self.SOURCE_COL,
            clip_range=(0.0, None),
        )

    def _train_xgboost_huber(self):
        """XGBoost with Pseudo-Huber loss so rare PM2.5 spikes do not distort the fit."""
        try:
            from xgboost import XGBRegressor  # type: ignore
        except Exception as exc:
            logger.warning("[pm2_5] XGBoost Huber skipped (xgboost unavailable): %s", exc)
            return None

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        model = XGBRegressor(
            objective="reg:pseudohubererror",
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(Xtr, self.y_train_fit)
        y_pred = self._restore_target(model.predict(Xval))
        return self.eval_regressor("xgboost_huber", y_pred), model

    def _train_extra_models(self):
        results = []
        for trainer in (
            self.train_ridge,
            self.train_ridge_polynomial,
            self.train_random_forest,
            self.train_random_forest_tuned,
            self.train_extratrees,
            self.train_xgboost,
            self._train_xgboost_huber,
            self.train_lstm,
            self.train_sarimax,
        ):
            result = trainer()
            if result is not None:
                results.append(result)
        return results