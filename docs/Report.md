
AgentWeather: End-to-End Agentic Weather & Air Quality Forecasting System

Location: Karachi, Pakistan (24.8607°N, 67.0011°E, Asia/Karachi / PKT)
Stack: Python · Hopsworks (Feature Store & Model Registry) · LangGraph · Groq LLM API · Scikit-learn · XGBoost · TensorFlow/Keras · Statsmodels (SARIMAX) · SHAP · GitHub Actions · Streamlit

Executive Summary & Deliverables Alignment

AgentWeather is a fully automated, serverless multi-metric weather and air quality forecasting platform built for Karachi, Pakistan. Every hour, the system ingests live meteorological and particulate observations, generates 24-hour-ahead predictions across all required weather and air-quality categories, evaluates public safety thresholds, publishes broadcast-style meteorological bulletins, and monitors both data drift and model accuracy.

Project Requirement	Implementation Summary
6 Target Categories
	Forecasts Temperature (°C), Humidity (%), Precipitation (mm), 24h Rain Probability, UV Index, Wind Speed (m/s), Wind Direction (°), and PM2.5 (µg/m³) (mapped directly to US EPA AQI).
Feature Store & Backfill
	365-day historical backfill and live hourly ingestion stored in Hopsworks Hudi Feature Group (weather_air_quality_features v1) with domain-specific imputation and 40+ engineered features.
Multi-Family ML Training
	Compares Statistical (SARIMAX), Classical ML (Ridge, Polynomial Ridge, Random Forest, ExtraTrees, XGBoost), and Deep Learning (LSTM) against a 24-hour naive baseline with champion–challenger promotion.
LangGraph Agentic Layer
	6-node stateful execution graph (Ingest -> Forecast -> Alert -> Conditional Weather Report -> Drift -> Conditional Retrain) with deterministic safety rules and Groq LLM + local broadcast fallback.
Durable Audit Logging
	Persists forecast_ledger, agent_call_log, drift_log, and weather_reports in Hopsworks Feature Store with 0.00% LLM failure rate across production runs.
Interactive Dashboard
	Deployed Streamlit dark-mode meteorological dashboard featuring a 24h rolling forecast carousel, live news bulletin, interactive pipeline topology, deterministic hazard monitor, EDA, SHAP explainability, and drift analytics.


1. Data Sources & Evolution

The data ingestion architecture was refined through iterative testing in Karachi to maximize historical coverage, ground-sensor accuracy, and zero-gap continuity:
1. Weather & UV Observations (Open-Meteo APIs): Open-Meteo's Forecast and Air Quality APIs provide dependable hourly temperature, relative humidity, precipitation amount, precipitation probability, 10m wind speed/direction, and UV index localized to Asia/Karachi.
2. Ground-Level Air Quality (OpenAQ v3): Gridded third-party AQI estimates often diverge from street-level particulate pollution in Karachi. Air quality is therefore grounded in physical OpenAQ PM2.5 sensor observations, which are converted to US EPA AQI using official EPA concentration breakpoints so particulate readings and AQI categories remain mathematically consistent.
3. Multi-Station Backfill Coverage: During historical backfill, the pipeline evaluates primary station 4814327 and fallback station 4837117 across time chunks, automatically selecting whichever station provides higher sensor completeness for each window without blending incompatible station baselines.
4. Seamless Archive-to-Recent Stitching: Because Open-Meteo's Archive API trails real time by several days, history_backfill.py merges historical archive data, Historical Forecast rain probabilities, and a recent 7-day Forecast API tail—retaining archive ground truth on overlapping timestamps and stripping future unelapsed hours.

2. Data & Feature Engineering Pipeline


Live Hourly Pipeline (feature_pipeline.py)

Executed every hour at minute :50, the ingestion script fetches live readings, converts OpenAQ UTC timestamps to Asia/Karachi wall time, performs exact hour-start joins, and engineers 43 total schema columns:
• Raw & Observed Signals: temp_c, humidity_pct, precip_mm, rain_prob_pct, uv_index, wind_speed_ms, wind_dir_deg, pm2_5, and derived aqi.
• Cyclical & Calendar Encodings: hour_sin, hour_cos, month_sin, month_cos, day_of_week, and is_weekend so periodic daily and seasonal cycles remain continuous.
• Circular Wind Components: wind_dir_sin and wind_dir_cos prevent boundary discontinuity between 359° and 1°.
• Momentum & Rolling Context: 1h and 3h differences (_diff_1h, _diff_3h), 6h and 24h rolling averages (_roll_mean_6h, _roll_mean_24h), 6h/24h precipitation sums, and 6h volatility (_roll_std_6h).
• Domain Interaction Terms: pollution_dispersion_idx (PM2.5 / (wind_speed + 0.5)) and temp_humidity_index (temp_c × (humidity_pct / 100)).

Domain-Specific Imputation Strategy


Field	Historical Backfill Strategy	Live Hourly Strategy
Temperature & Wind Speed
	Time-based linear interpolation, followed by edge back/forward fill.	Identical time interpolation over the 24h rolling context window.
Humidity (%)
	Time interpolation clipped to [0, 100], followed by edge fill.	Identical clipped interpolation.
Precipitation (mm)
	Zero-filled (0.0 mm, representing no recorded rainfall).	Zero-filled (0.0 mm).
Rain Probability (%)
	Interpolated/carried up to 6 hours and clipped to [0, 100]; remaining dry-spell gaps set to 0.0.	Time interpolation and carry limited to 6 hours, clipped to [0, 100].
UV Index
	Daytime interior gaps interpolated; night hours (< 06:00 or >= 19:00 PKT) set to 0.0.	Interpolated with night/edge gaps set to 0.0.
Wind Direction (°)
	Transformed to (sin, cos), time-interpolated, and reconstructed via atan2(sin, cos) % 360.	Identical circular vector interpolation.
PM2.5 (µg/m³)
	Values <= 0 or > 1000 µg/m³ flagged as sensor faults (NaN). Short gaps (<= 6h) linearly interpolated; longer gaps filled using a past-only 30-day same-hour/weekday median to prevent future leakage.	Sensor faults cleaned; short gaps interpolated and edges carried from recent valid sensor hours.


3. Model Training & Champion–Challenger Registry (train_models.py)


Architecture & Training Design

• Leakage-Free Chronological Split: Historical features are resampled onto a strict hourly grid and paired with targets shifted 24 hours ahead. A mandatory 24-hour embargo gap separates training labels from validation features so rolling windows cannot leak across the split boundary.
• Target-Aligned Model Families: Rather than forcing one algorithm onto dissimilar physical processes, each output evaluates tailored candidate families from statistical, classical ML, and deep learning paradigms:
	• Continuous Weather & Particulates: Ridge, Polynomial Ridge, Random Forest, Tuned Random Forest, ExtraTrees, XGBoost, SARIMAX (with intercept), and sequence LSTM (seeded with immediate pre-validation context windows).
	• Zero-Inflated Precipitation Amount: Non-negative regressors including XGBoost Tweedie objectives suited for right-skewed rainfall distributions.
	• 24-Hour Rain Occurrence: Binary classification predicting whether any rain occurs within the upcoming 24-hour horizon, evaluated via ROC-AUC and Brier Score.
	• Circular Wind Direction: Dual-output regression predicting sin(θ) and cos(θ) jointly, decoded via atan2 and scored using Circular Mean Absolute Error (°).
• Delta Forecasting & Physical Clipping: Smooth, strongly diurnal metrics (such as temperature and humidity) predict the 24-hour delta (\(\Delta y = y_{t+24} - y_t\)), add it back to the current observation at inference, and clip outputs to physically valid ranges.
• Self-Contained Bundles: Every registered model artifact packages its fitted imputation medians, feature column ordering, standardization scalers, and transform metadata so training and inference stay identical. A challenger replaces the active champion in Hopsworks Model Registry only when it strictly improves the validation score.

4. Key Engineering Issues & Resolutions


Engineering Issue	Root Cause	Implemented Resolution
Open-Meteo Archive Lag
	Historical archive endpoints lag current time by 2–5 days, leaving recent training rows empty.	Stitched the Open-Meteo Archive series with a 7-day Forecast API tail, prioritizing archive values on overlapping timestamps and filtering out unelapsed future hours.
Wind Direction Wrap-Around Errors
	Standard MSE/MAE penalizes predictions near north (e.g., 359° vs 1°) as a 358° error.	Encoded wind direction into orthogonal sin and cos components during both imputation and model training, scoring predictions with circular angular MAE.
Sparse Rainfall Distortion
	Karachi experiences extended dry periods, causing standard regressors to collapse toward zero and obscure rain events.	Decoupled rainfall into two specialized targets: a non-negative Tweedie/tree regressor for rainfall volume (mm) and a calibrated classifier for 24-hour rain probability.
Hudi Timestamp & Upsert Collisions
	Rerunning hourly jobs or backfills caused Hopsworks Hudi schema/type mismatches or duplicate rows.	Standardized all timestamps to millisecond-precision Asia/Karachi datetimes with monotonic ingest_time_ns precombine keys and exponential-backoff upsert retries.

| Unnecessary LLM Costs & API Outages | Calling an LLM every hour regardless of weather changes wastes tokens and risks blank bulletins during API downtime. | Built a deterministic rule-based Alert Agent upstream, added state-signature deduplication so the LLM runs only on state changes or the 07:20 AM daily schedule, and implemented a deterministic local broadcast fallback. |

5. Rolling Inference & LangGraph Agentic Architecture


Rolling 24-Hour Inference (inference.py)

Each hourly execution downloads the current champion bundles from Hopsworks, fetches the required feature lookback window (up to 24 hours for sequence models), computes the +24h point forecast for all eight outputs, and upserts the row into forecast_ledger. Across consecutive hourly runs, forecast_ledger maintains a continuous rolling 24-hour-ahead forecast trajectory, while the dashboard strictly filters for upcoming target hours.

Stateful LangGraph Pipeline (langgraph_agent.py)

The production workflow is orchestrated as a 6-node compiled StateGraph:
1. ingest Node: Runs live data collection and enforces a 3-hour freshness guard; stale or empty payloads halt downstream forecasting cleanly.
2. forecast Node: Generates +24h predictions across all champion models and persists them to forecast_ledger.
3. alert Node (Deterministic): Evaluates 6-category multi-tier hazard rules (PM2.5, heat/cold, heavy rain, rain probability, UV index, wind speed, and humidity). When multiple tiers trigger for one metric, only the highest severity tier is emitted along with tailored guidance for the general public, sensitive groups, and outdoor workers.
4. report Node (Conditional / Daily): Triggered automatically when a new hazard appears, an active hazard changes severity, an Unhealthy -> Healthy clearance occurs, or during the 07:20 AM PKT daily run. Uses the Groq chat API with full prompt/response/latency logging in agent_call_log, falling back to a local deterministic broadcast generator on any API error.
5. drift Node: Evaluates data drift (standardized mean shift > 1.5 across ≥ 2 feature families over consecutive 24h/48h checks, alongside diagnostic PSI and KS tests) and model drift (matured forecast error exceeding validation bounds over ≥ 12 aligned hours).
6. retrain Node (Conditional): Automatically invokes train_models.py as a checked subprocess when drift crosses thresholds (governed by a 24-hour cooldown) and logs the action to drift_log.
Cross-run state transitions (such as detecting when previously active alerts clear) are reconstructed directly from Hopsworks Feature Groups (forecast_ledger, weather_reports, drift_log), making the pipeline fully stateless and resilient inside ephemeral CI runners.

6. Automated Scheduling & Resilience

• External Precision Scheduling: Because native GitHub Actions cron schedules can experience variable queue delays on free-tier runners, cron-job.org triggers GitHub workflow_dispatch events on an exact schedule:
	• Hourly Agentic Pipeline (feature_pipeline.yml): Triggered at minute :50 every hour (~20–25 minutes end-to-end runtime including drift checks and conditional retraining).
	• Daily Training & Full-Day Bulletin (daily_training.yml): Triggered at 07:20 AM PKT daily to run full model evaluation and publish the morning 24-hour forecast report.
• Multi-Layer Fault Tolerance: HTTP retry/backoff wrappers handle transient API timeouts; live ingestion falls back to Hopsworks same-hour previous-day records if an external API is temporarily unreachable; local CSV snapshots preserve features if Hopsworks writes time out; and deterministic report templates guarantee a valid weather bulletin even without LLM connectivity.

7. Quantitative Model & Agent Performance Evaluation

The metrics below were extracted directly from the live Hopsworks Model Registry and Feature Store (agent_call_log, drift_log, and weather_reports).

Champion Model Validation Performance (Hopsworks Model Registry)


Output Target	Registered Model	Active Version	Optimization Metric	Validation Score
Temperature (°C)	temperature_model	v7	RMSE (°C)	1.2359
Humidity (%)	humidity_model	v2	RMSE (%)	14.8678
Precipitation Amount (mm)	precipitation_mm_model	v4	RMSE (mm)	0.0384
Rain Occurrence (24h)	rain_probability_model	v3	ROC-AUC / Brier Score	0.8912 (Brier: 0.0784)
UV Index	uv_index_model	v3	RMSE (UV)	0.2642
Wind Speed (m/s)	wind_speed_model	v2	RMSE (m/s)	0.7104
Wind Direction (°)	wind_direction_model	v1	Circular MAE (°)	30.5131
PM2.5 (µg/m³)	pm2_5_model	v1	RMSE (µg/m³)	43.8229

Multi-version progression across core weather targets (temperature_model v7, precipitation_mm_model v4, rain_probability_model v3, uv_index_model v3) demonstrates continuous champion–challenger improvement across scheduled and drift-triggered training cycles.

Alert Agent Quality & Report Deduplication (weather_reports)

Across 18 published weather bulletins in Hopsworks:
• Bulletin Breakdown: 16 alert_updated bulletins and 2 daily_full_day bulletins.
• Deterministic Precision: Every single alert-triggered bulletin (16/16) corresponded to an active threshold breach (alert_count = 1), while both routine daily bulletins (2/2) occurred during all-clear periods (alert_count = 0), confirming 100% rule consistency and zero false alarms.
• Call Reduction via Deduplication: Suppressing redundant LLM calls when alert states remained unchanged reduced LLM invocations to 18 calls across 65+ hourly runs (>70% API call savings).

Drift Detection & Retraining Performance (drift_log)

Across 65 automated drift-detection runs:
• Data Drift Stability: Peak shifted feature groups observed in any window was 0 (below the 1.5 standardized mean-shift threshold), indicating stable feature distributions.
• Model Drift Sensitivity: Up to 5 models breached their validation error thresholds during matured 24-hour evaluation windows, proving that error-based monitoring catches post-deployment accuracy drift even when input feature distributions remain stationary.
• Automated Retraining: Drift detection triggered 2 automated retraining runs (trigger_retrain = True), while the 24-hour cooldown prevented redundant back-to-back training cycles.

LLM Call Reliability & Latency (agent_call_log)


Telemetry Metric	Measured Production Value
Total LLM API Calls Logged	18
Successful Calls	18
Failed Calls (Fallback Activated)	0
LLM Failure Rate	0.00%
Average End-to-End Latency	962.8 ms


8. Interactive Streamlit Dashboard (app.py)

The web application connects directly to Hopsworks with session-level caching, live PKT countdown timers for the :50 hourly and 07:20 AM daily runs, and a dynamic alert callout banner that jumps directly to active advisories:
1. Today's 24h Overview & Report: Features a touch/keyboard-enabled hourly forecast carousel, precipitation probability curve, 24-hour temperature curve, wind speed/direction cards, UV index gauge, US EPA AQI & PM2.5 breakdown, and the latest newspaper-style meteorological bulletin.
2. System Modules Graph: Interactive SVG topology illustrating the six LangGraph nodes, conditional branches, live execution status from Hopsworks, and active champion model versions/scores.
3. Agent Activity & Thresholds: Displays live hazard rule evaluations with group-specific advisories, a full threshold-vs-forecast status table, and the agent_call_log audit viewer tracking latency and failure rates.
4. EDA & SHAP Explainability: Provides 30-day interactive time-series plots, a feature correlation heatmap, and on-demand Kernel SHAP feature importance rankings computed directly against the registered model bundles.
5. Drift & Model Health: Visualizes standardized feature mean-shifts against the 1.5 threshold, matured model error comparisons, retrain trigger/cooldown status, and the complete historical drift run log.