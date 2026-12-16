"""
Temperature forecasting model.

Target: temperature 24 hours ahead (temp_c shifted -24).
Includes sea-breeze (wind_speed_ms, wind_dir_sin/cos) and recent rain
(precip_roll_sum_24h) alongside thermal/humidity features.
"""

from __future__ import annotations

from .base_metric import BaseMetricModel


class TemperatureModel(BaseMetricModel):
    TARGET_COL = "target_temp_c"
    SOURCE_COL = "temp_c"

    FEATURES = [
        "temp_c",
        "temp_diff_1h",
        "temp_diff_3h",
        "temp_roll_mean_6h",
        "temp_roll_mean_24h",
        "temp_roll_std_6h",
        "humidity_pct",
        "humidity_roll_mean_24h",
        "uv_index",
        "temp_humidity_index",
        "wind_speed_ms",
        "wind_dir_sin",
        "wind_dir_cos",
        "precip_roll_sum_24h",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="temperature",
            source_col=self.SOURCE_COL,
            predict_delta=True,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (
            self.train_ridge,
            self.train_ridge_polynomial,
            self.train_random_forest,
            self.train_random_forest_tuned,
            self.train_extratrees,
            self.train_xgboost,
            self.train_lstm,
            self.train_sarimax,
        ):
            result = trainer()
            if result is not None:
                results.append(result)
        return results