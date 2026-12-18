import os
from datetime import datetime
from zoneinfo import ZoneInfo

import hopsworks
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
KARACHI_TZ = ZoneInfo("Asia/Karachi")


def clean_secret(val: str | None) -> str | None:
    return val.strip().strip('"').strip("'") if val else None


def to_karachi_naive(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, errors="raise")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(KARACHI_TZ).dt.tz_localize(None).dt.floor("h")


def audit_feature_group(fs, name: str, version: int, time_col: str, lookback_hours: int | None = None):
    print(f"\n{'=' * 70}")
    print(f"AUDIT: {name} (v{version})")
    print(f"{'=' * 70}")

    fg = fs.get_feature_group(name=name, version=version)

    # 1. Check Materialization Job Status
    job = getattr(fg, "materialization_job", None)
    if job is not None:
        execs = job.get_executions() or []
        print(f"Materialization Job: {job.name} (total executions: {len(execs)})")
        for ex in execs[:5]:
            print(
                f"  - Exec ID {getattr(ex, 'id', '?')}: "
                f"state={getattr(ex, 'state', '?')}, "
                f"final_status={getattr(ex, 'final_status', '?')}, "
                f"submission_time={getattr(ex, 'submission_time', '?')}"
            )
    else:
        print("Materialization Job: None attached")

    # 2. Read Offline Data
    df = fg.read(dataframe_type="pandas", read_options={"use_hive": True})
    if df is None or df.empty:
        print("STATUS: EMPTY — 0 rows found in offline feature group!")
        return

    df[time_col] = to_karachi_naive(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    # Deduplicate just in case Hudi has multiple commits visible
    unique_ts = pd.DatetimeIndex(df[time_col].drop_duplicates())
    print(f"Total rows read: {len(df)} (unique hourly timestamps: {len(unique_ts)})")
    print(f"Earliest timestamp (PKT): {unique_ts.min()}")
    print(f"Latest timestamp   (PKT): {unique_ts.max()}")

    # 3. Find Missing Hours (Full history if lookback_hours is None)
    window_end = unique_ts.max()
    window_start = (
        unique_ts.min()
        if lookback_hours is None
        else max(unique_ts.min(), window_end - pd.Timedelta(hours=lookback_hours))
    )
    expected_grid = pd.date_range(start=window_start, end=window_end, freq="1h")
    missing_ts = expected_grid.difference(unique_ts)

    print(f"\nGap Check ({window_start} -> {window_end} PKT):")
    if len(missing_ts) == 0:
        print("  OK — No missing hours in entire history!")
    else:
        print(f"  MISSING {len(missing_ts)} HOUR(S):")
        for ts in missing_ts:
            print(f"    - {ts}")

    # 4. Null / NaN check across all columns
    null_counts = df.isna().sum()
    null_cols = null_counts[null_counts > 0]
    if null_cols.empty:
        print("Null Check: OK — Zero NaN/Null values across all columns!")
    else:
        print("Null Check WARNING — Columns with missing values:")
        for col, cnt in null_cols.items():
            print(f"  - {col}: {cnt} null(s)")


def main():
    project = hopsworks.login(
        host=clean_secret(os.getenv("HOPSWORKS_HOST")),
        project=clean_secret(os.getenv("HOPSWORKS_PROJECT")),
        api_key_value=clean_secret(os.getenv("HOPSWORKS_API_KEY")),
    )
    fs = project.get_feature_store()

    now_pkt = datetime.now(KARACHI_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"Current Karachi Time: {now_pkt}")

    audit_feature_group(fs, "weather_air_quality_features", 1, "timestamp", lookback_hours=None)
    audit_feature_group(fs, "forecast_ledger", 1, "time", lookback_hours=None)



if __name__ == "__main__":
    main()
