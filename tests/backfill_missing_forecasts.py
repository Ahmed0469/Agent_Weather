import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_training.metrics.base_metric import FORECAST_HORIZON_HOURS
from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    hopsworks_timestamps_to_karachi_naive,
    prepare_hudi_upsert,
    _insert_batch_with_retry,
)
from inference_pipeline.inference import (  # adjust import path if inference.py is in src/inference/
    MODEL_NAMES,
    FORECAST_LEDGER_PRECOMBINE_KEY,
    _hopsworks_project,
    fetch_best_model_bundle,
    _get_required_lookback,
    predict_metric,
    ensure_forecast_ledger,
)

MISSING_TARGET_TIMES = [
    "2026-12-18 22:00:00",
    "2026-12-18 23:00:00",
    "2026-12-19 00:00:00",
    "2026-12-19 01:00:00",
    "2026-12-19 02:00:00",
    "2026-12-19 03:00:00",
    "2026-12-19 05:00:00",
    "2026-12-19 07:00:00",
    "2026-12-19 10:00:00",
]


def main():
    project = _hopsworks_project()
    fs = project.get_feature_store()

    # 1. Load models and determine required lookback
    bundles = {m: fetch_best_model_bundle(m, project) for m in MODEL_NAMES}
    lookback = _get_required_lookback(bundles)

    # 2. Read historical features covering the needed window
    fg = fs.get_feature_group(
        name=WEATHER_FEATURE_GROUP_NAME, version=WEATHER_FEATURE_GROUP_VERSION
    )
    df = fg.read(dataframe_type="pandas")
    df["timestamp"] = hopsworks_timestamps_to_karachi_naive(df["timestamp"])
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    # 3. Generate predictions for each missing target timestamp
    rows_to_insert = []
    for target_str in MISSING_TARGET_TIMES:
        target_ts = pd.Timestamp(target_str)
        data_ts = target_ts - pd.Timedelta(hours=FORECAST_HORIZON_HOURS)

        window_df = df[df["timestamp"] <= data_ts].iloc[-lookback:].reset_index(drop=True)
        if window_df.empty or window_df["timestamp"].iloc[-1] != data_ts:
            print(f"Skipping {target_ts}: input row for {data_ts} not found.")
            continue

        preds = {
            metric: predict_metric(metric, model_obj, scaler, window_df)
            for metric, (model_obj, scaler) in bundles.items()
        }
        rows_to_insert.append({"time": target_ts, **preds})
        print(f"Generated forecast for {target_ts} (from {data_ts})")

    if not rows_to_insert:
        print("Nothing to insert.")
        return

    # 4. Batch upsert all 9 rows into forecast_ledger in a single Hopsworks job
    ledger = ensure_forecast_ledger(project)
    prepared = prepare_hudi_upsert(
        pd.DataFrame(rows_to_insert),
        ["time"],
        precombine_key=FORECAST_LEDGER_PRECOMBINE_KEY,
    )
    ok = _insert_batch_with_retry(ledger, prepared)
    print(f"Backfill upsert status: {'SUCCEEDED' if ok else 'FAILED'} ({len(rows_to_insert)} rows)")


if __name__ == "__main__":
    main()
