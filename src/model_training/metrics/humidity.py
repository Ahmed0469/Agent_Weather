"""
Humidity forecasting model.

Target: humidity 24 hours ahead (humidity_pct shifted -24).
Features (common + metric-specific):
  humidity_pct, humidity_diff_1h/3h, humidity_roll_mean_6h/24h,
  temp_c, temp_roll_mean_24h, precip_roll_sum_24h, wind_speed_ms
"""

from __future__ import annotations

from .base_metric import BaseMetricModel


class HumidityModel(BaseMetricModel):
    TARGET_COL = "target_humidity_pct"
    SOURCE_COL = "humidity_pct"

    FEATURES = [
        "humidity_pct",
        "humidity_diff_1h",
        "humidity_diff_3h",
        "humidity_roll_mean_6h",
        "humidity_roll_mean_24h",
        "temp_c",
        "temp_roll_mean_24h",
        "precip_roll_sum_24h",
        "wind_speed_ms",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="humidity",
            source_col=self.SOURCE_COL,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (self.train_ridge, self.train_ridge_polynomial, self.train_random_forest, self.train_random_forest_tuned, self.train_extratrees, self.train_xgboost, self.train_lstm, self.train_sarimax):
            result = trainer()
            if result is not None:
                results.append(result)
        return results
