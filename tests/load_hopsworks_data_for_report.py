import os, json, hopsworks, pandas as pd
from dotenv import load_dotenv

load_dotenv()
project = hopsworks.login(
    host=os.getenv("HOPSWORKS_HOST") or None,
    project=os.getenv("HOPSWORKS_PROJECT"),
    api_key_value=os.getenv("HOPSWORKS_API_KEY"),
)
fs = project.get_feature_store()
mr = project.get_model_registry()

# 1. Model Registry Metrics
models = [
    ("temperature_model", "min"), ("humidity_model", "min"),
    ("precipitation_mm_model", "min"), ("rain_probability_model", "max"),
    ("uv_index_model", "min"), ("wind_speed_model", "min"),
    ("wind_direction_model", "min"), ("pm2_5_model", "min"),
]
print("\n--- MODEL REGISTRY METRICS ---")
for name, direction in models:
    m = mr.get_best_model(name, "validation_score", direction)
    print(name, f"v{m.version}", m.training_metrics)

# 2. LLM Call Log Stats
calls = fs.get_feature_group("agent_call_log", 1).read()
failed = calls[calls["status"].str.lower() != "success"]
print("\n--- LLM CALL LOG ---")
print(f"Total: {len(calls)} | Failed: {len(failed)} | Failure Rate: {len(failed)/max(1,len(calls))*100:.2f}% | Avg Latency: {calls['latency_ms'].mean():.1f} ms")

# 3. Drift Log Stats
drift = fs.get_feature_group("drift_log", 1).read()
trig = drift[drift["trigger_retrain"].astype(str).str.lower().isin(["true", "1"])]
print("\n--- DRIFT LOG ---")
print(f"Total Checks: {len(drift)} | Retrains Triggered: {len(trig)} | Max Feature Shifts: {drift['feature_drift_count'].max()} | Max Model Drifts: {drift['model_drift_count'].max()}")

# 4. Weather Reports / Alert Counts
reps = fs.get_feature_group("weather_reports", 1).read()
print("\n--- REPORTS & ALERTS ---")
print(reps["report_type"].value_counts().to_dict(), "| Alert count distribution:", reps["alert_count"].value_counts().to_dict())