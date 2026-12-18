import logging
import os
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from drift_detection.drift_detection import alert_team_via_github_issue  # adjust import if drift_detection.py is in a different subfolder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Set these two env vars in your terminal before running (or temporarily here)
os.environ.setdefault("GITHUB_REPOSITORY", "Ahmed0469/Agent_Weather")
if not os.getenv("GITHUB_TOKEN"):
    raise RuntimeError("Set GITHUB_TOKEN in your terminal first: $env:GITHUB_TOKEN='ghp_...'")

mock_summary = {
    "drift_detected": True,
    "raw_drift_detected": True,
    "in_cooldown": False,
    "feature_drift_count": 2,
    "model_drift_count": 1,
    "persistence_met": True,
}

mock_feature_results = pd.DataFrame([
    {"feature": "pm2_5", "shift": 2.15, "shift_drifted": True},
    {"feature": "temp_c", "shift": 1.72, "shift_drifted": True},
    {"feature": "humidity_pct", "shift": 0.45, "shift_drifted": False},
])

mock_model_results = pd.DataFrame([
    {
        "metric": "temperature",
        "score_type": "rmse",
        "recent_score": 2.45,
        "threshold": 1.85,
        "drifted": True,
    }
])

alert_team_via_github_issue(mock_summary, mock_feature_results, mock_model_results)
