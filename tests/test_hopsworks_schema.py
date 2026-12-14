import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_pipeline.feature_pipeline import (
    WEATHER_HUDI_PRECOMBINE_KEY,
    WEATHER_FEATURE_SCHEMA,
    get_or_create_hudi_feature_group,
    get_or_create_weather_feature_group,
    hopsworks_timestamps_to_karachi_naive,
    prepare_hudi_upsert,
    prepare_weather_features,
)


class WeatherFeatureSchemaTests(unittest.TestCase):
    def setUp(self):
        csv_path = Path(__file__).resolve().parents[1] / "weather_historical_features.csv"
        self.csv_features = pd.read_csv(csv_path, nrows=2)

    def test_prepares_csv_columns_with_the_declared_types(self):
        prepared = prepare_weather_features(self.csv_features)
        expected_first_timestamp = pd.Timestamp(
            self.csv_features["timestamp"].iloc[0], tz="Asia/Karachi"
        )

        self.assertEqual(list(prepared.columns), list(WEATHER_FEATURE_SCHEMA))
        self.assertEqual(
            str(prepared["timestamp"].dtype),
            "datetime64[ms, Asia/Karachi]",
        )
        self.assertEqual(
            prepared.loc[0, "timestamp"],
            expected_first_timestamp,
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
            pd.Timestamp(self.csv_features["timestamp"].iloc[0], tz="UTC").tz_convert(
                "Asia/Karachi"
            ),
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
        expected_utc = (
            pd.Timestamp(self.csv_features["timestamp"].iloc[0], tz="Asia/Karachi")
            .tz_convert("UTC")
            .tz_localize(None)
        )

        self.assertEqual(
            stored.loc[0, "timestamp"],
            expected_utc,
        )
        self.assertEqual(str(stored["ingest_time_ns"].dtype), "int64")
        self.assertEqual(
            hopsworks_timestamps_to_karachi_naive(stored["timestamp"]).iloc[0],
            pd.Timestamp(self.csv_features["timestamp"].iloc[0]),
        )

    def test_generic_upsert_uses_karachi_time_and_integer_ordering(self):
        rows = pd.DataFrame(
            {
                "time": [pd.Timestamp("2026-12-14 12:00:00")],
                "value": [1.0],
            }
        )

        prepared = prepare_hudi_upsert(rows, ["time"])

        self.assertEqual(
            prepared.loc[0, "time"],
            pd.Timestamp("2026-12-14 12:00:00", tz="Asia/Karachi"),
        )
        self.assertEqual(str(prepared[WEATHER_HUDI_PRECOMBINE_KEY].dtype), "int64")
        self.assertGreater(prepared[WEATHER_HUDI_PRECOMBINE_KEY].iloc[0], 0)

    def test_forecast_ledger_upsert_uses_integer_precombine_key(self):
        from inference_pipeline.inference import (
            FORECAST_LEDGER_PRECOMBINE_KEY,
            MODEL_NAMES,
            ensure_forecast_ledger,
            write_forecast_ledger,
        )

        feature_group = SimpleNamespace(
            schema=[],
            hudi_precombine_key=FORECAST_LEDGER_PRECOMBINE_KEY,
            insert=Mock(),
        )
        feature_store = Mock()
        feature_store.get_or_create_feature_group.side_effect = lambda **kwargs: (
            SimpleNamespace(
                schema=kwargs["features"],
                hudi_precombine_key=kwargs["hudi_precombine_key"],
                insert=feature_group.insert,
            )
        )
        project = Mock()
        project.get_feature_store.return_value = feature_store

        ledger = ensure_forecast_ledger(project)
        write_forecast_ledger(
            ledger,
            pd.Timestamp("2026-12-14 12:00:00"),
            {metric: 1.0 for metric in MODEL_NAMES},
        )
        written = ledger.insert.call_args.args[0]

        self.assertEqual(
            feature_store.get_or_create_feature_group.call_args.kwargs[
                "hudi_precombine_key"
            ],
            FORECAST_LEDGER_PRECOMBINE_KEY,
        )
        self.assertEqual(str(written["time"].dtype), "datetime64[ms, Asia/Karachi]")
        self.assertEqual(str(written[FORECAST_LEDGER_PRECOMBINE_KEY].dtype), "int64")

    def test_drift_log_upsert_uses_integer_precombine_key(self):
        from drift_detection.drift_detection import (
            DRIFT_LOG_PRECOMBINE_KEY,
            _persist_drift_log,
        )

        feature_group = SimpleNamespace(
            schema=[],
            hudi_precombine_key=DRIFT_LOG_PRECOMBINE_KEY,
            insert=Mock(),
        )
        feature_store = Mock()
        feature_store.get_or_create_feature_group.side_effect = lambda **kwargs: (
            SimpleNamespace(
                schema=kwargs["features"],
                hudi_precombine_key=kwargs["hudi_precombine_key"],
                insert=feature_group.insert,
            )
        )
        project = Mock()
        project.get_feature_store.return_value = feature_store
        feature_results = pd.DataFrame(
            [{"feature": "temp_c", "psi": 0.3, "ks_p_value": 0.01}]
        )
        model_results = pd.DataFrame(
            columns=["metric", "score_type", "recent_score", "threshold", "drifted"]
        )

        _persist_drift_log(project, feature_results, model_results)
        written = feature_group.insert.call_args.args[0]

        self.assertEqual(
            feature_store.get_or_create_feature_group.call_args.kwargs[
                "hudi_precombine_key"
            ],
            DRIFT_LOG_PRECOMBINE_KEY,
        )
        self.assertEqual(str(written["time"].dtype), "datetime64[ms, Asia/Karachi]")
        self.assertEqual(str(written[DRIFT_LOG_PRECOMBINE_KEY].dtype), "int64")

    def test_generic_hudi_feature_group_checks_schema_and_precombine(self):
        feature_store = Mock()
        feature_group = SimpleNamespace(
            schema=[
                SimpleNamespace(name="time", type="timestamp"),
                SimpleNamespace(name="id", type="string"),
                SimpleNamespace(name=WEATHER_HUDI_PRECOMBINE_KEY, type="bigint"),
            ],
            hudi_precombine_key=WEATHER_HUDI_PRECOMBINE_KEY,
        )
        feature_store.get_or_create_feature_group.return_value = feature_group

        self.assertIs(
            get_or_create_hudi_feature_group(
                feature_store,
                name="test_group",
                version=1,
                schema={
                    "time": "timestamp",
                    "id": "string",
                    WEATHER_HUDI_PRECOMBINE_KEY: "bigint",
                },
                primary_key=["time", "id"],
                precombine_key=WEATHER_HUDI_PRECOMBINE_KEY,
                event_time="time",
                description="test",
            ),
            feature_group,
        )

    def test_checks_existing_feature_group_schema(self):
        expected = [
            SimpleNamespace(name=name, type=feature_type)
            for name, feature_type in WEATHER_FEATURE_SCHEMA.items()
        ]
        feature_store = Mock()
        feature_group = SimpleNamespace(
            schema=expected,
            hudi_precombine_key="ingest_time_ns",
        )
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
