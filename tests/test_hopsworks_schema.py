import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_SCHEMA,
    get_or_create_weather_feature_group,
    hopsworks_timestamps_to_karachi_naive,
    prepare_weather_features,
)


class WeatherFeatureSchemaTests(unittest.TestCase):
    def setUp(self):
        csv_path = Path(__file__).resolve().parents[1] / "weather_historical_features.csv"
        self.csv_features = pd.read_csv(csv_path, nrows=2)

    def test_prepares_csv_columns_with_the_declared_types(self):
        prepared = prepare_weather_features(self.csv_features)

        self.assertEqual(list(prepared.columns), list(WEATHER_FEATURE_SCHEMA))
        self.assertEqual(
            str(prepared["timestamp"].dtype),
            "datetime64[ms, Asia/Karachi]",
        )
        self.assertEqual(
            prepared.loc[0, "timestamp"],
            pd.Timestamp("2025-12-10 00:00:00", tz="Asia/Karachi"),
        )
        for column, feature_type in WEATHER_FEATURE_SCHEMA.items():
            if feature_type == "bigint":
                self.assertEqual(str(prepared[column].dtype), "int64")
            elif feature_type == "double":
                self.assertEqual(str(prepared[column].dtype), "float64")

    def test_converts_aware_timestamps_to_karachi_wall_time(self):
        features = self.csv_features.copy()
        features["timestamp"] = (
            pd.to_datetime(features["timestamp"]).dt.tz_localize("UTC")
        )

        prepared = prepare_weather_features(features)

        self.assertEqual(
            prepared.loc[0, "timestamp"],
            pd.Timestamp("2025-12-10 05:00:00", tz="Asia/Karachi"),
        )

    def test_rejects_missing_or_non_integer_schema_fields(self):
        with self.assertRaisesRegex(ValueError, "missing=.*temp_c"):
            prepare_weather_features(self.csv_features.drop(columns=["temp_c"]))

        features = self.csv_features.copy()
        features["aqi"] = features["aqi"].astype("float64")
        features.loc[0, "aqi"] = 1.5
        with self.assertRaisesRegex(ValueError, "must contain non-null integers"):
            prepare_weather_features(features)

    def test_rejects_numeric_epoch_timestamp_inputs(self):
        features = self.csv_features.copy()
        features["timestamp"] = pd.to_datetime(features["timestamp"]).astype("int64")

        with self.assertRaisesRegex(ValueError, "not numeric epoch values"):
            prepare_weather_features(features)

    def test_converts_hopsworks_utc_timestamps_back_to_karachi(self):
        stored_utc_naive = pd.Series(pd.to_datetime(["2025-12-09 19:00:00"]))
        stored_utc_aware = pd.Series(pd.to_datetime(["2025-12-09T19:00:00Z"]))

        expected = pd.Timestamp("2025-12-10 00:00:00")
        self.assertEqual(
            hopsworks_timestamps_to_karachi_naive(stored_utc_naive).iloc[0],
            expected,
        )
        self.assertEqual(
            hopsworks_timestamps_to_karachi_naive(stored_utc_aware).iloc[0],
            expected,
        )

    def test_hopsworks_serializes_karachi_time_as_utc(self):
        from hsfs.engine.python import Engine

        prepared = prepare_weather_features(self.csv_features.head(1))

        stored = Engine()._convert_to_default_dataframe(prepared)

        self.assertEqual(
            stored.loc[0, "timestamp"],
            pd.Timestamp("2025-12-09 19:00:00"),
        )
        self.assertEqual(str(stored["ingest_time_ns"].dtype), "int64")
        self.assertEqual(
            hopsworks_timestamps_to_karachi_naive(stored["timestamp"]).iloc[0],
            pd.Timestamp("2025-12-10 00:00:00"),
        )

    def test_checks_existing_feature_group_schema(self):
        expected = [
            SimpleNamespace(name=name, type=feature_type)
            for name, feature_type in WEATHER_FEATURE_SCHEMA.items()
        ]
        feature_store = Mock()
        feature_group = SimpleNamespace(schema=expected)
        feature_store.get_or_create_feature_group.return_value = feature_group

        self.assertIs(
            get_or_create_weather_feature_group(feature_store),
            feature_group,
        )
        self.assertEqual(
            {
                feature.name: feature.type
                for feature in feature_store.get_or_create_feature_group.call_args.kwargs[
                    "features"
                ]
            },
            WEATHER_FEATURE_SCHEMA,
        )
        self.assertEqual(
            feature_store.get_or_create_feature_group.call_args.kwargs[
                "hudi_precombine_key"
            ],
            "ingest_time_ns",
        )

        feature_group.schema[0] = SimpleNamespace(name="timestamp", type="bigint")
        with self.assertRaisesRegex(ValueError, "has schema"):
            get_or_create_weather_feature_group(feature_store)


if __name__ == "__main__":
    unittest.main()
