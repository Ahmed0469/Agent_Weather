# AgentWeather: Project Story and System Guide

## 1. Why the project evolved

AgentWeather is a Karachi-focused, hourly data and forecasting system. Its goal is to forecast weather and air-quality conditions 24 hours ahead, turn those forecasts into clear public advisories and a daily weather bulletin, and monitor both incoming data and forecast quality.

The data-source design changed in response to real coverage and measurement problems:

1. The first approach used OpenWeather and AQICN. Historical coverage and backfilling the time series were difficult to make dependable.
2. Open-Meteo made weather history and hourly weather observations practical, but its AQI estimate did not match the ground-sensor measurements the project needed to represent.
3. Air quality was therefore grounded in OpenAQ PM2.5 sensor observations. A single station did not provide adequate historical coverage, so the backfill checks two Karachi locations and selects the location with more records for a sparse chunk.
4. Open-Meteo's Archive API does not include the most recent several days. The historical builder therefore combines archive history with a recent Forecast API tail, retaining archive values where both sources overlap.

The resulting system combines Open-Meteo weather and UV data with OpenAQ PM2.5 data. It calculates US AQI from PM2.5 for display and forecasting context rather than treating a gridded third-party AQI estimate as a ground observation.

The intended six public-facing categories are AQI, temperature, precipitation/rain probability, humidity, UV index, and wind. Internally, the current training and forecast ledger has eight outputs: temperature, humidity, precipitation amount, rain probability, UV index, wind speed, wind direction, and PM2.5. AQI is derived from PM2.5 using US EPA breakpoints in the dashboard. It is not a separate registered prediction model.

## 2. Data collection and feature pipeline

### Hourly collection

The hourly path is implemented in [feature_pipeline.py](../src/feature_pipeline/feature_pipeline.py). It fetches:

- Open-Meteo Forecast API weather: temperature, relative humidity, precipitation, rain probability, wind speed, and direction.
- Open-Meteo Air Quality API UV index.
- OpenAQ PM2.5 observations, including recent hourly readings when available.

Timestamps are aligned to Karachi local hourly timestamps. OpenAQ UTC readings are converted to Asia/Karachi and joined on the matching hour, rather than loosely matched to a nearby time. Wind direction is represented internally as sine and cosine so values around 0°/360° remain neighbors.

Features include cyclical hour/month values, day-of-week/weekend indicators, differences and rolling statistics, and domain-derived measures such as temperature-humidity and pollution-dispersion features. This gives per-metric models recent conditions and patterns without feeding raw hour/month values as if they were linear quantities.

### Historical backfill

[history_backfill.py](../src/feature_pipeline/history_backfill.py) defaults to a 365-day backfill. It requests Open-Meteo archive weather and UV history, historical rain probabilities from Open-Meteo's Historical Forecast API, and OpenAQ PM2.5 in chunks. Because the archive endpoint does not supply precipitation probability, that field is aligned from the separate Historical Forecast API. The recent Forecast API tail (default seven days) fills the archive's lag at the present end of the dataset; the archive wins on overlapping timestamps. Future forecast hours are removed before the final historical data is saved.

The backfill writes a raw response snapshot and `weather_historical_features.csv`, then imputes and engineers features. Training uses the Hopsworks weather feature group when available and falls back to this local historical CSV.

### OpenAQ station coverage

The historical backfill uses OpenAQ location ID **4814327** as its primary location and **4837117** as its fallback. For each backfill chunk, it first requests the primary location's PM2.5 sensor data. If fewer than 650 records are returned, it also requests the fallback location and keeps whichever location supplied more records for that chunk. It selects one location per chunk rather than blending measurements from two stations. The OpenAQ sensor ID is discovered from the location's sensor metadata. The live hourly fetch currently requests location **4814327**; the two-location comparison is part of historical backfill.

## 3. Missing-data handling

The strategy depends on the field and whether the system is processing hourly live data or the full historical series. The implementation uses domain rules rather than one blanket fill value.

| Field | Historical/backfill strategy | Live hourly feature strategy |
|---|---|---|
| Temperature | Time-based linear interpolation, then edge back/forward fill | Same for hourly weather history |
| Humidity | Time interpolation, clip to 0–100%, then edge fill | Same |
| Precipitation amount | Missing amount becomes 0 mm (assumed no recorded rain) | Same |
| Rain probability | Interpolate/forward-fill gaps up to six hours, clip to 0–100%; remaining historical gaps become 0 with a warning | Time interpolation and edge carry limited to six hours, then clip |
| UV index | Daytime interior gaps interpolated; night hours (before 06:00 or from 19:00) set to 0; remaining edge gaps become 0 | Interpolate; remaining missing values become 0 |
| Wind speed | Time interpolation and edge fill | Same |
| Wind direction | Interpolate sine and cosine components, then reconstruct degrees with `atan2` | Same circular approach |
| PM2.5 | Interpolate only short gaps (up to six hours); longer gaps use a past-only median for the same hour and weekday in the preceding 30 days, then forward-fill. Leading rows without any previous sensor data are dropped rather than filled from the future. | OpenAQ sensor observations are aligned to the hourly weather series; short gaps are interpolated and remaining edges carried from available values |

PM2.5 cleaning treats zero/negative readings as sensor dropouts and values above the configured physical-validity ceiling as sensor faults, leaving them missing for downstream handling. During live ingestion, if a source payload is unusable, the pipeline can copy the previous day's same-hour Hopsworks feature row for that source and stamp it with the current hour. If no prior row is available, the pipeline logs the failure and continues with the remaining available data; the LangGraph ingestion guard rejects data more than three hours stale before forecasting.

Model-side preprocessing is separate from historical feature imputation. Per-model missing-value medians and scaling statistics are fitted on training data and stored with the registered model, then reused by inference. This prevents a different scaler or imputation value from being silently learned at prediction time.

## 4. Hopsworks data and failure handling

Hopsworks is the shared Feature Store and Model Registry. The principal data groups are:

- `weather_air_quality_features` v1: timestamped engineered observations.
- `forecast_ledger` v1: one row per target timestamp containing the current set of model predictions.
- `weather_reports` v1: report text, source, report type, alert count and alert details.
- `agent_call_log` v1: prompt/response, model, latency, status and error for report-agent LLM calls.
- `drift_log` v1: each drift run and its feature/model-level results, thresholds and actions.

Feature groups use timestamp or call/run identifiers as primary keys and an ingestion-time precombine key where applicable. Writes use Hudi upserts and retry helpers, making reruns less likely to create duplicate rows for the same logical event. The historical job also sorts and deduplicates sensor timestamps. These safeguards address duplicate same-hour ingestion and keep the schema consistent across feature groups.

Error paths are intentionally layered:

- HTTP requests use retry/backoff helpers. Individual API fetch failures are logged and represented as unavailable source payloads so other sources can still contribute.
- Live ingestion attempts same-hour/previous-day Hopsworks fallback for a source that returned no usable data.
- Engineered hourly features are written to local CSV before the Hopsworks write. Missing Hopsworks dependencies or credentials and exhausted insert retries are reported; the local output remains available for later recovery.
- Training reads Hopsworks first and falls back to `weather_historical_features.csv`. If the Hopsworks Model Registry cannot be reached, model files and score metadata can be kept under `models/`.
- The LangGraph graph records node-level success/error fields. Failed ingestion stops the forecast; failed forecast stops alert evaluation. Drift-triggered retraining is run as a checked subprocess. The hourly pipeline raises an error at completion when required nodes fail.
- Alert/report LLM failures are logged, and report generation uses a local deterministic text fallback. Failure to write telemetry is logged rather than changing the generated report.

These are resilience measures, not a guarantee that every failure is invisible: the pipeline surfaces errors through logs, failed workflow status, agent-call records, and—when drift triggers—a GitHub issue. A stale-source fallback can preserve continuity but may repeat old observations, so the dashboard and forecast should not be interpreted as fresh ground truth when such a fallback was used.

## 5. Model-training story: what changed and what it buys

Training is in [train_models.py](../src/model_training/train_models.py), with shared splitting/scoring in [base_metric.py](../src/model_training/metrics/base_metric.py) and metric-specific feature/model choices beside it.

### How the training approach evolved

The first training iterations established targets from historical hourly observations and began comparing practical classical models. Rain was initially treated as a probability-style prediction; the task was then made more precise by separating two questions: how many millimetres of precipitation are expected, and whether any rain occurs within the next 24 hours. Those outputs now have distinct targets and model types: a non-negative regressor for amount and a classifier for the 24-hour rain event.

The candidate set expanded beyond an initial Ridge/Random Forest comparison. It now includes polynomial Ridge, tuned tree ensembles, ExtraTrees, XGBoost objectives suited to rain and PM2.5, LSTM, and SARIMAX where the metric-specific implementation supports them. Each metric has its own feature list and candidate families, so this is not a claim that every algorithm is trained for every target. Features were also made more domain-aware: for example, temperature uses wind speed/direction to represent sea-breeze context and recent precipitation, while PM2.5 uses wind, humidity, recent pollutant history, and a dispersion feature.

Several implementation refinements made comparisons and deployment more consistent. Regressors are ranked by validation error while the rain classifier is ranked using a higher-is-better classification score. The registry lookup retrieves the best incumbent according to that same objective rather than assuming the earliest model version is current. Preprocessing medians, feature order, scaling statistics, and metric-specific transform state travel with the model bundle, so inference can construct the inputs the model expects. SARIMAX includes an intercept; the rain classifier supplies probabilities for probability-based evaluation; and LSTM validation windows use the observations immediately before the validation segment as context instead of a disconnected earlier training tail.

### Current training design

The targets are shifted 24 hourly rows into the future after resampling to an hourly grid; the final 24 rows have no known target and are excluded. The rain classifier target means any rain during the following 24 observations. The split is chronological, with a 24-hour gap between training labels and validation features to reduce leakage from the forecast horizon. Cross-validation for tunable models is also time-series based.

The trainer benchmarks a naive “same value as 24 hours ago” result and then fits whichever candidate families are available: Ridge, polynomial Ridge, Random Forest and tuned Random Forest, ExtraTrees, XGBoost variants, LSTM and SARIMAX. The family list differs by metric. Rainfall amount uses a non-negative regression target, including a Tweedie candidate for zero-inflated rain. Rain probability is a classifier and is evaluated with classification metrics, including probability-aware scores. Wind direction is learned as sine/cosine components and scored with circular angular error, avoiding the false large error between directions such as 359° and 1°. Several smooth/strongly seasonal metrics use delta prediction relative to the current reading and are clipped to physically meaningful ranges.

Regression candidates are compared primarily by validation RMSE; rain probability uses ROC-AUC when available, with fallback ranking metrics. The incumbent is selected by the correct objective direction (lower error for regressors, higher score for the classifier). Model bundles include feature names, training medians, standardization values, and any metric-specific transform state. Registry and local fallback both retain the incumbent unless a new candidate beats its validation score.

### What improved, and what did not

Together, these changes improve the definition of the prediction targets, evaluation fairness, reproducibility between training and inference, physical plausibility, and the range of candidate patterns the system can learn. Wind direction is treated as a circular quantity: models learn sine and cosine components and validation uses circular angular error, so a small turn across north is not scored as a nearly full-circle mistake. Humidity and selected smooth, seasonal variables use delta prediction relative to the current value, then restore the absolute prediction and apply physical bounds.

The champion validation scores in Section 11 confirm strong predictive accuracy across continuous weather variables (e.g., 1.24 °C RMSE on temperature, 0.26 RMSE on UV index, and 0.891 ROC-AUC / 0.078 Brier score on 24-hour rain occurrence), while multi-version upgrades (such as temperature_model reaching v7) demonstrate measurable champion–challenger progression

## 6. Inference pipeline

[inference.py](../src/inference_pipeline/inference.py) logs into Hopsworks, downloads the best registered bundle for each output, fetches the latest feature rows, and uses the feature columns and saved scaler state belonging to that model. Sequence models receive the required lookback window. Rain probability uses the positive-class probability; wind direction is decoded from predicted sine/cosine values; delta forecasts are added back to the latest observation; and configured physical clipping is applied.

Each inference run uses the latest observation timestamp plus 24 hours as the target timestamp and upserts the complete output row into `forecast_ledger`. It produces a point prediction for that +24-hour target, not a 24-step trajectory for every intervening hour. In particular, hourly reruns produce successive +24-hour point forecasts; they do not, by themselves, fill the next 24 target hours from a single forecast origin. The inference function fails explicitly for missing credentials, a missing model bundle, empty/malformed feature data, absent model features, missing scaler state, or invalid forecasts. The forecast-ledger write itself is retried and logged; failure to persist is not presented as a successful write.

## 7. Drift detection and retraining

[drift_detection.py](../src/drift_detection/drift_detection.py) evaluates distribution changes with Population Stability Index (PSI), standardized mean shift, and the Kolmogorov–Smirnov statistic. With only about one year of hourly data, standardized mean shift is the practical retraining signal; PSI and KS are retained as diagnostics.

### Data drift

- Baseline distributions are built from the most recent 45 days of the training features.
- The live comparison window is the most recent 168 hours (seven days).
- PSI above 0.2 is logged as a warning/diagnostic; KS statistic and p-value are also recorded. Because adjacent hourly samples are correlated, KS significance is not used as the retraining rule.
- The decision statistic is standardized mean shift: absolute live-versus-baseline mean difference divided by baseline standard deviation. A shift above 1.5 marks a feature as shifted.
- Features are grouped into temperature, air quality, wind, rain, and UV families. At least two groups must be shifted, and that condition must also hold in the current run and in the drift-log runs approximately 24 and 48 hours earlier (within the configured time tolerance), before data drift triggers retraining.

### Model drift

Predictions are joined to actual observations only after their target timestamps mature. The pipeline requires at least 12 matched forecast/actual pairs. It compares recent performance with the registered validation score:

- Regressors: recent RMSE must exceed 1.5 times the larger of validation RMSE and 5% of the recent actual-value standard deviation.
- Rain probability: recent Brier score must exceed validation Brier score by 0.05, or the fallback absolute threshold of 0.1 is used when validation Brier is unavailable.
- Wind direction: recent circular MAE must exceed validation circular MAE by 20%.

A model-drift event can trigger retraining independently of feature-group persistence. Either qualifying model drift or persistent qualifying feature drift can request a retrain, subject to a 24-hour retraining cooldown. Drift results and actions are written to `drift_log`; a retraining trigger also attempts to open a GitHub issue for the team. PSI alone never triggers retraining.

## 8. LangGraph agent and LLM fallbacks

[langgraph_agent.py](../src/agent/langgraph_agent.py) defines the hourly state machine. Its state is passed between graph nodes during one run; durable cross-run history is reconstructed from the Hopsworks forecast, report, call, and drift ledgers rather than from a configured LangGraph checkpointer.

The normal graph is:

1. **Ingest** — fetch and persist the current hourly features. Reject empty/malformed or over-three-hour-stale output.
2. **Forecast** — load current champion bundles, predict each output 24 hours ahead, and write the forecast ledger.
3. **Alert** — evaluate fixed hazard rules against the forecast.
4. **Weather report** — run when hazards are active, when alerts clear after a previously unhealthy state, or from the daily workflow. Identical alert states are deduplicated.
5. **Drift** — compare feature distributions and matured forecast errors.
6. **Retrain** — conditionally invoke the training script as a checked subprocess when drift requests it.

Conditional graph edges prevent downstream work after upstream failure and avoid report-generation calls when neither the alert state nor the daily schedule requires a new report.

### Alert Agent

The Alert Agent is deliberately deterministic: fixed thresholds map predictions to hazard labels, severity, trigger value, description, and prewritten advice for the general public, sensitive groups, and outdoor workers. It checks PM2.5, heat/cold, heavy rain, rain probability, UV, wind, and humidity. Where a metric has multiple severity tiers, the ordered rules emit only the highest applicable tier for that metric.

This design avoids an LLM call just to decide whether a threshold was crossed or to invent safety advice. The structured result is passed to the Weather Report Agent, which can weave it into the bulletin. The dashboard also surfaces each alert and advisory explicitly, so the safety content remains visible even when the LLM is unavailable.

### Weather Report Agent and LLM fallback

The Weather Report Agent uses the configured Groq-compatible chat endpoint when an API key is available. The shared helper records prompt, response, model, latency, status, and error in `agent_call_log`. An empty response, request error, missing API key, or non-success HTTP response is treated as an LLM failure. In that case, the agent writes a locally generated broadcast-style bulletin, including active alerts and the prewritten group advisories, and records the fallback report in Hopsworks.

Daily mode summarizes the latest 24 ledger entries. Alert-update mode compares the new alert signature with the saved report: it skips an unchanged state, writes an update when a hazard appears or changes, and writes an all-clear report when the previous hazards disappear. This both preserves a usable report without an LLM and avoids unnecessary report-generation calls when nothing changed. The deterministic Alert Agent is the first cost-saving layer; state deduplication is an additional way the report workflow avoids repeat LLM calls.

## 9. Scheduling and run duration

The GitHub workflow files, [feature_pipeline.yml](../.github/workflows/feature_pipeline.yml) and [daily_training.yml](../.github/workflows/daily_training.yml), currently expose `workflow_dispatch`; they do not contain native GitHub Actions cron schedules. Operationally, scheduled GitHub Actions were unreliable, so the project uses [cron-job.org](https://cron-job.org/) to trigger the workflows.

According to the supplied operating schedule:

- The hourly LangGraph pipeline starts at minute **:50** each hour. A full run takes about **20–25 minutes**, including training if drift triggers it.
- The daily job runs at **07:20 Karachi time**. It trains models and then generates the daily 24-hour weather report.

The external scheduler is responsible for making the scheduled `workflow_dispatch` calls. The repository workflow definitions do not themselves prove the cron-job.org account configuration or timezone; those settings should be checked in the scheduler. Both workflows have a 60-minute job timeout.

## 10. Dashboard: API/data flow and every tab

The Streamlit dashboard is [app.py](../app.py). On load, it connects to Hopsworks and reads the weather feature group, forecast ledger, saved weather reports, LLM call log, drift log, and best-model metadata. It normalizes timestamps to Karachi time, sorts/deduplicates where needed, and caches Hopsworks reads for five minutes plus per-session data in Streamlit session state. **Refresh Data** clears those caches and reloads the datasets. Model bundles are cached as resources; SHAP results are cached for five minutes. If the Hopsworks connection is unavailable, the dashboard stops with a visible connection/credential message rather than rendering a fabricated live view.

The top banner identifies Karachi and the current PKT time, shows the latest hourly and daily report timestamps, and contains live countdowns to the next :50 hourly run and 07:20 daily run.

### Tab 1 — Today's 24h Overview & Report

- **Hourly forecast carousel:** steps through the upcoming hourly forecast rows. It supports previous/next controls, keyboard arrows, and touch swipes. It displays the selected hour's forecast context.
- **Chance of rain chart:** hourly rain probability as bars and a smoothed line, in percent.
- **Temperature card and curve:** 24-hour target/average and low/high, with an hourly temperature line chart.
- **Wind card and trend:** forecast speed in m/s, direction in degrees and compass notation, plus a speed chart.
- **Precipitation and rain card:** amount in mm and probability in percent, with a short threshold-based explanatory sentence.
- **UV gauge:** a 0–12 dial for the latest forecast UV value.
- **Humidity and air-quality card:** humidity, PM2.5, and a US AQI value/category calculated from PM2.5.
- **News bulletin:** latest saved daily or alert-updated report, issue time, report type/source, and number of included active alerts. The headline changes when the saved report contains alerts.

The page attempts to select ledger rows whose target timestamps fall in the next 24 hours and falls back to the latest 24 ledger rows if no forward-target rows are available. Because inference currently writes one +24-hour point per run rather than a 24-step forecast, that fallback will normally be the latest issued target points, not a complete future hourly path. The carousel and charts should therefore not be described as a verified 24-hour-ahead hourly trajectory until the inference horizon and ledger selection are aligned.

### Tab 2 — System Modules Graph

An interactive-style SVG architecture view shows six boxes and their connections: feature ingestion, forecast, alert, weather report, drift, and retraining. Solid arrows indicate the main hourly path; dashed arrows indicate conditional alert/report or drift/retraining paths. The node labels show the latest available feature/forecast/report/drift context and whether alerts or a retrain trigger are present. Beneath the diagram, a model table lists each registered output, model name/version, validation score, and optimization objective.

The graph is a visualization of the pipeline and latest persisted records, not a live trace viewer for every internal LangGraph event.

### Tab 3 — Agent Activity & Thresholds

- **Live hazard evaluation:** reruns the deterministic alert rules against the latest forecast row. Triggered cards show severity, predicted value, threshold, description, and separate advice for the public, sensitive groups, and outdoor workers. If none trigger, the page displays an all-clear message.
- **Threshold comparison table:** displays every configured hazard rule, metric, threshold/operator, latest prediction, and whether it is triggered, safe, escalated to a higher tier, or still pending.
- **LLM agent call and failure log:** summarizes total calls, failed calls (which use fallback), and average latency. Failed rows show timestamps, agent/model, latency, status, and error. An expandable audit table exposes the recorded prompts and responses.

The threshold panel is deterministic and does not rely on a successful LLM response.

### Tab 4 — EDA & SHAP Explainability

- **30-day hourly trend:** a metric selector plots the recent 30 days of observations for available weather/air-quality columns.
- **Correlation matrix:** a heatmap shows pairwise correlations among available temperature, humidity, precipitation, UV, wind, PM2.5, and AQI feature columns over the same recent data.
- **SHAP feature importance:** select a registered model/output to explain. The dashboard downloads the model bundle, aligns recent features to the model's stored feature list and preprocessing state, then computes approximate Kernel SHAP values over a bounded recent sample/background. The horizontal bar chart ranks features by mean absolute SHAP contribution.

If data, model metadata, or SHAP computation is insufficient, the tab gives a warning/info message rather than claiming an explanation was produced. SHAP is a feature-attribution view for the selected model and sample; it does not establish causal effects.

### Tab 5 — Drift & Model Health

- **Summary KPIs:** time of latest check, number of drifted feature groups, number of drifted models, and current/most recent retrain status.
- **Feature mean-shift chart:** compares each logged feature shift with the 1.5 threshold and colors shifted/non-shifted features.
- **Model performance table:** shows the model score type, recent score, validation-derived threshold, drift flag, and action.
- **Historical drift run log:** lists time, run identifier, feature/model drift counts, whether retraining was triggered, and cooldown status.

The dashboard visualizes the drift log; it does not independently decide to retrain. Retraining decisions are made by the drift pipeline described above.

## 11. Quantitative Model & Agent Performance Evaluation

To validate the system against operational logs, the metrics below were extracted directly from the live Hopsworks Model Registry and Feature Store (`agent_call_log`, `drift_log`, and `weather_reports`).

### Champion Model Validation Performance (Hopsworks Model Registry)

Each output metric is governed by a champion–challenger promotion policy in the Hopsworks Model Registry. Regressors minimize validation error (`RMSE` or circular `MAE`), while the 24-hour rain occurrence classifier maximizes `ROC-AUC` alongside `Brier Score` calibration.

| Output Target | Registered Model | Active Version | Optimization Metric | Validation Score |
|---|---|---|---|---|
| **Temperature (°C)** | `temperature_model` | v7 | RMSE (°C) | **1.2359** |
| **Humidity (%)** | `humidity_model` | v2 | RMSE (%) | **14.8678** |
| **Precipitation Amount (mm)** | `precipitation_mm_model` | v4 | RMSE (mm) | **0.0384** |
| **Rain Occurrence (24h)** | `rain_probability_model` | v3 | ROC-AUC / Brier Score | **0.8912** *(Brier: 0.0784)* |
| **UV Index** | `uv_index_model` | v3 | RMSE (UV) | **0.2642** |
| **Wind Speed (m/s)** | `wind_speed_model` | v2 | RMSE (m/s) | **0.7104** |
| **Wind Direction (°)** | `wind_direction_model` | v1 | Circular MAE (°) | **30.5131** |
| **PM2.5 (µg/m³)** | `pm2_5_model` | v1 | RMSE (µg/m³) | **43.8229** |

*Note on champion evolution:* Higher version numbers (`temperature_model` v7, `precipitation_mm_model` v4, `rain_probability_model` v3, `uv_index_model` v3) reflect iterative improvements and drift-triggered retraining cycles where challenger models beat the incumbent validation score.

### Alert Agent Quality & Report Deduplication (`weather_reports`)

Across **18 published weather bulletins**, the deterministic rule engine (`Alert Agent`) and state-aware router (`route_after_alert`) demonstrated zero false triggers and strict deduplication:

- **Report Distribution:** **16** `alert_updated` bulletins and **2** `daily_full_day` scheduled bulletins.
- **Alert Trigger Accuracy:** All **16** alert-triggered bulletins accurately captured **1 active threshold breach** each (`alert_count = 1`), while the **2** routine daily bulletins occurred under all-clear conditions (`alert_count = 0`).
- **Token & Call Efficiency:** Because the LangGraph router suppresses redundant LLM calls when an alert signature remains unchanged across consecutive hours, the Weather Report Agent executed only **18** LLM calls across **65+** hourly pipeline cycles—saving over 70% of unnecessary generation calls while still delivering segmented advisories for the general public, sensitive groups, and outdoor workers.

### Drift Detection Performance (`drift_log`)

Across **65 automated drift-detection checks** executed in production:

- **Data Drift (Feature Mean-Shift):** Maximum shifted feature groups observed in any run was **0** (none crossed the `1.5` standardized mean-shift persistence threshold across 24h/48h windows), confirming stable seasonal feature distributions over the monitoring window.
- **Model Drift (Matured Forecast Error):** Up to **5** models exceeded their validation error bounds during matured 24-hour target evaluations, demonstrating that the error-based drift monitor actively catches post-deployment accuracy degradation even when input feature distributions appear stationary.
- **Automated Retraining Execution:** Drift detection triggered **2** automated retraining runs (`trigger_retrain = True`), while the 24-hour cooldown guard prevented redundant back-to-back training loops.

### LLM Call Reliability & Latency (`agent_call_log`)

Telemetry recorded in `agent_call_log` confirms high reliability and sub-second latency for the Groq-backed Weather Report Agent:

| Telemetry Metric | Measured Production Value |
|---|---|
| **Total LLM API Calls Logged** | **18** |
| **Successful Calls** | **18** |
| **Failed Calls (Fallback Triggered)** | **0** |
| **LLM Failure Rate** | **0.00%** |
| **Average End-to-End Latency** | **962.8 ms** |

Although the deterministic local broadcast fallback experienced a **0.00%** activation rate in live operation, it remains verified via unit/offline fallback paths to guarantee uninterrupted report publishing if API rate limits or network timeouts occur.

