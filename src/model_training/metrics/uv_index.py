"""
UV Index forecasting model.

Target: UV index 24 hours ahead (uv_index shifted -24).
Features (common + metric-specific):
  uv_index, uv_diff_1h, temp_c, temp_roll_mean_24h, humidity_pct,
  precip_roll_sum_6h  (cloud/rain proxy)
"""

from __future__ import annotations

from .base_metric import BaseMetricModel


class UVIndexModel(BaseMetricModel):
    TARGET_COL = "target_uv_index"
    SOURCE_COL = "uv_index"

    FEATURES = [
        "uv_index",
        "uv_diff_1h",
        "temp_c",
        "temp_roll_mean_24h",
        "humidity_pct",
        "precip_roll_sum_6h",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="uv_index",
            source_col=self.SOURCE_COL,
        )

    def _train_extra_models(self):
        results = []
        for trainer in (self.train_ridge, self.train_ridge_polynomial, self.train_random_forest, self.train_random_forest_tuned, self.train_extratrees, self.train_xgboost, self.train_lstm, self.train_sarimax):
            result = trainer()
            if result is not None:
                results.append(result)
        return results
