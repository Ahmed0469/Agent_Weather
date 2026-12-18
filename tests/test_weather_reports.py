import logging
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dotenv import load_dotenv
load_dotenv()

import alert_report_agents.weather_report_agent as wra
from alert_report_agents.alert_agent import run_alert_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_weather_reports")


def _validate_report(label: str, text: str, expect_alerts: bool) -> None:
    print(f"\n{'=' * 75}")
    print(f"TEST OUTPUT: {label}")
    print(f"{'=' * 75}")
    print(text)
    print(f"{'-' * 75}")

    # Automated quality assertions
    assert text and len(text.strip()) > 120, f"[{label}] Report is empty or too short!"
    assert "**" not in text and "##" not in text, f"[{label}] Raw Markdown symbols found!"
    assert text.strip()[-1] in ".!?", f"[{label}] Report appears truncated at the end: {text[-40:]!r}"
    assert not any(ch in text for ch in ("\u202f", "\u00a0", "\u2011")), f"[{label}] Exotic whitespace/hyphen characters found!"
    assert "pm2.5" in text.lower() or "air quality" in text.lower() or "aqi" in text.lower(), \
        f"[{label}] Air quality / AQI metric not covered!"

    lower = text.lower()
    past_phrases = ["over the past", "recorded a peak", "monitor recorded", "was recorded", "were recorded"]
    found_past = [p for p in past_phrases if p in lower]
    assert not found_past, f"[{label}] Past-tense hallucination detected: {found_past}"

    if expect_alerts:
        for group in ("general public", "sensitive groups", "outdoor workers"):
            assert group in lower, f"[{label}] Missing required audience guidance: '{group}'"

    print(f"[PASS] {label}: No truncation, no raw Markdown, future-tense verified"
          + (", all 3 advisory groups present!" if expect_alerts else "!"))


def main() -> None:
    saved_records: list[dict] = []

    def fake_persist(report_type, alerts, report_text, report_source, day_summary):
        entry = {
            "report_id": 999999,
            "time": "2026-12-19 02:00:00",
            "report_type": report_type,
            "alert_count": len(alerts),
            "alerts_json": __import__("json").dumps(alerts),
            "report_text": report_text,
            "report_source": report_source,
        }
        saved_records.append(entry)
        wra._PRIOR_REPORT_CACHE = entry
        logger.info("[DRY-RUN] Captured %s report (source=%s, chars=%d)", report_type, report_source, len(report_text))

    def fake_log_call(agent_name, prompt, response, latency_ms, status, error_msg):
        logger.info("[DRY-RUN] Logged LLM call: status=%s, latency=%.0fms", status, latency_ms)

    with patch.object(wra, "_persist_weather_report", side_effect=fake_persist), \
         patch.object(wra, "log_agent_call", side_effect=fake_log_call):

        # 1. Test Mode 1: Daily Full-Day Report (real 24h forecast_ledger; hazards derived from it)
        wra._PRIOR_REPORT_CACHE = wra._UNSET
        daily_text, daily_src = wra.generate_daily_full_day_report()  # alerts derived from the forecast itself
        print(f"Daily Report Source: {daily_src}")
        daily_alerts = __import__("json").loads(saved_records[-1]["alerts_json"])
        _validate_report(
            f"1. Daily Full-Day Report ({'with %d alert(s)' % len(daily_alerts) if daily_alerts else 'All-Clear'})",
            daily_text,
            expect_alerts=bool(daily_alerts),
        )

        # 2. Test Mode 2: Alert-Triggered Update (simulating PM2.5 + Heat breach)
        mock_predictions = {
            "temperature": 38.5,
            "humidity": 42.0,
            "precipitation_mm": 0.0,
            "rain_probability": 0.05,
            "uv_index": 7.2,
            "wind_speed": 2.4,
            "wind_direction": 65.0,
            "pm2_5": 112.4,
        }
        triggered_alerts = run_alert_agent(mock_predictions)
        assert len(triggered_alerts) >= 1, "Expected mock_predictions to trigger at least 1 alert!"

        updated_text, updated_src = wra.update_report_with_alerts(mock_predictions, triggered_alerts)
        print(f"Alert-Updated Report Source: {updated_src}")
        _validate_report("2. Alert-Updated Report (Hazard Triggered)", updated_text, expect_alerts=True)

        # 3. Test Deduplication: Same alert signature should be skipped without calling Groq
        _, dedup_src = wra.update_report_with_alerts(mock_predictions, triggered_alerts)
        assert dedup_src == "unchanged_skipped", f"Expected 'unchanged_skipped', got {dedup_src!r}"
        print("[PASS] 3. Deduplication check: Identical alert state cleanly skipped!")

        # 4. LLM hard failure -> deterministic fallback must still satisfy every quality rule
        wra._PRIOR_REPORT_CACHE = None  # no prior report -> alert update is not deduplicated
        with patch.object(wra, "invoke_groq_raw", return_value=(None, 5, "prompt", "HTTP 503")):
            fb_text, fb_src = wra.update_report_with_alerts(mock_predictions, triggered_alerts)
        assert fb_src == "local_fallback", f"Expected 'local_fallback', got {fb_src!r}"
        _validate_report("4. Fallback Alert Report (Groq down)", fb_text, expect_alerts=True)

        # 5. Truncated LLM output -> exactly one retry with a bigger budget, then fallback
        wra._PRIOR_REPORT_CACHE = wra._UNSET
        with patch.object(wra, "invoke_groq_raw", return_value=(None, 5, "prompt", "TRUNCATED: finish_reason=length")) as m:
            _, trunc_src = wra.generate_daily_full_day_report()
        assert m.call_count == wra.LLM_MAX_ATTEMPTS, f"Expected {wra.LLM_MAX_ATTEMPTS} attempts, got {m.call_count}"
        assert trunc_src == "local_fallback"
        print("[PASS] 5. Truncation retry + fallback behave correctly!")


if __name__ == "__main__":
    main()