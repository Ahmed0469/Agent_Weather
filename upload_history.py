import logging
import os
import sys
from pathlib import Path

import hopsworks
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from feature_pipeline.feature_pipeline import (
    WEATHER_FEATURE_GROUP_NAME,
    WEATHER_FEATURE_GROUP_VERSION,
    get_or_create_weather_feature_group,
    prepare_weather_features,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("upload_history")

CSV_PATH = REPO_ROOT / "weather_historical_features.csv"
BATCH_SIZE = 5000


def _clean_secret(val: str | None) -> str | None:
    if val is None:
        return None
    return val.strip().strip('"').strip("'")


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find '{CSV_PATH}'")

    logger.info("Loading historical data from %s...", CSV_PATH)
    df = prepare_weather_features(pd.read_csv(CSV_PATH))

    before_dedup = len(df)
    df = (
        df.drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    logger.info(
        "Prepared %d unique rows (dropped %d duplicates).",
        len(df),
        before_dedup - len(df),
    )

    api_key = _clean_secret(os.getenv("HOPSWORKS_API_KEY"))
    project_name = _clean_secret(os.getenv("HOPSWORKS_PROJECT"))
    host = _clean_secret(os.getenv("HOPSWORKS_HOST"))
    if not api_key or not project_name:
        raise EnvironmentError("HOPSWORKS_API_KEY and HOPSWORKS_PROJECT must be set.")

    project = hopsworks.login(
        host=host,
        project=project_name,
        api_key_value=api_key,
    )
    feature_group = get_or_create_weather_feature_group(
        project.get_feature_store(),
        feature_group_name=WEATHER_FEATURE_GROUP_NAME,
        feature_group_version=WEATHER_FEATURE_GROUP_VERSION,
    )

    total_rows = len(df)
    num_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE
    logger.info(
        "Upserting %d rows into '%s' v%d in %d batch(es)...",
        total_rows,
        WEATHER_FEATURE_GROUP_NAME,
        WEATHER_FEATURE_GROUP_VERSION,
        num_batches,
    )

    for i in range(num_batches):
        start_idx = i * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, total_rows)
        feature_group.insert(
            df.iloc[start_idx:end_idx].copy(),
            operation="upsert",
            write_options={"wait_for_job": i == num_batches - 1},
        )
        logger.info(
            "  Batch %d/%d: upserted rows %d-%d",
            i + 1,
            num_batches,
            start_idx + 1,
            end_idx,
        )

    logger.info("Historical feature upload and offline materialization complete.")


if __name__ == "__main__":
    main()
