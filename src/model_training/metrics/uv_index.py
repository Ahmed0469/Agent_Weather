"""
UV Index forecasting model.

Target: UV index 24 hours ahead (uv_index shifted -24).
Uses delta prediction (predict_delta=True) and >=0 physical clipping, plus
cloud/rain/aerosol attenuation features (precip_roll_sum_24h, rain_prob_pct, pm2_5).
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
        "precip_roll_sum_24h",
        "rain_prob_pct",
        "pm2_5",
    ]

    def __init__(self, df):
        super().__init__(
            df=df,
            target_col=self.TARGET_COL,
            feature_cols=self.FEATURES,
            metric_name="uv_index",
            source_col=self.SOURCE_COL,
            predict_delta=True,
            clip_range=(0.0, None),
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