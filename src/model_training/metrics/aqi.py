"""
PM2.5 forecasting model (replaces AQI).

AQI is a deterministic calculation from PM2.5 (via pm25_to_aqi()), so the model
learns PM2.5 directly instead of the derived AQI value.

Target: PM2.5 24 hours ahead (pm2_5 shifted -24).
Features (common + metric-specific):
  pm2_5, pm2_5_diff_1h/3h, pm2_5_roll_mean_6h/24h, pm2_5_roll_std_6h,
  wind_speed_ms, wind_speed_roll_mean_24h, humidity_pct, precip_roll_sum_24h,
  pollution_dispersion_idx, temp_c
"""

from __future__ import annotations

from .base_metric import BaseMetricModel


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
        "humidity_pct",
        "precip_roll_sum_24h",
        "pollution_dispersion_idx",
        "temp_c",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="pm2_5",
            source_col=self.SOURCE_COL,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (self.train_ridge, self.train_ridge_polynomial, self.train_random_forest, self.train_random_forest_tuned, self.train_extratrees, self.train_xgboost, self.train_lstm, self.train_sarimax):
            result = trainer()
            if result is not None:
                results.append(result)
        return results
