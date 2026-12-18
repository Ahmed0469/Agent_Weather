"""Shared Hopsworks caching, Groq LLM execution, and `agent_call_log` persistence."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

load_dotenv()

from model_training.registry import _hopsworks_project
from feature_pipeline.feature_pipeline import (
    get_or_create_hudi_feature_group,
    prepare_hudi_upsert,
    _insert_batch_with_retry,
)

logger = logging.getLogger("agent_utils")

KARACHI_TZ = ZoneInfo("Asia/Karachi")
GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TIMEOUT_SECONDS = 25
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")  # gpt-oss: low|medium|high
GROQ_MAX_RETRIES = 2
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}

AGENT_CALL_LOG_FG = "agent_call_log"
AGENT_CALL_LOG_VERSION = 1
PRECOMBINE_KEY = "ingest_time_ns"

_FS_CACHE: Any | None = None
_FG_CACHE: dict[tuple[str, int], Any] = {}


def get_feature_store() -> Any | None:
    """Return a cached Hopsworks Feature Store handle."""
    global _FS_CACHE
    if _FS_CACHE is not None:
        return _FS_CACHE

    logger.info("[Hopsworks] Connecting to project and initializing Feature Store...")
    project = _hopsworks_project()
    if project is None:
        logger.error("[Hopsworks] Project connection returned None.")
        return None

    _FS_CACHE = project.get_feature_store()
    logger.info("[Hopsworks] Feature Store connected and cached.")
    return _FS_CACHE


def get_cached_hudi_fg(
    name: str,
    version: int,
    schema: dict[str, str],
    primary_key: list[str],
    event_time: str,
    description: str,
) -> Any | None:
    """Return a cached Hudi Feature Group handle, creating it if needed."""
    cache_key = (name, version)
    if cache_key in _FG_CACHE:
        return _FG_CACHE[cache_key]

    fs = get_feature_store()
    if fs is None:
        return None

    logger.info("[Hopsworks] Fetching/creating Hudi Feature Group '%s' (v%d)...", name, version)
    fg = get_or_create_hudi_feature_group(
        fs,
        name=name,
        version=version,
        schema=schema,
        primary_key=primary_key,
        precombine_key=PRECOMBINE_KEY,
        event_time=event_time,
        description=description,
    )
    _FG_CACHE[cache_key] = fg
    logger.info("[Hopsworks] Feature Group '%s' (v%d) ready and cached.", name, version)
    return fg


def log_agent_call(
    agent_name: str,
    prompt: str,
    response_text: str,
    latency_ms: int,
    status: str,
    error_message: str = "",
) -> None:
    """Persist every LLM invocation (success or failure) to Hopsworks `agent_call_log`."""
    now_pkt = pd.Timestamp.now(tz=KARACHI_TZ)
    call_id = int(now_pkt.timestamp() * 1_000_000_000)

    logger.info(
        "[Telemetry] Logging LLM call for '%s' -> status=%s, latency=%dms, error='%s'",
        agent_name,
        status,
        latency_ms,
        error_message[:120],
    )

    entry = {
        "call_id": call_id,
        "time": now_pkt,
        "agent_name": agent_name,
        "model_name": GROQ_MODEL,
        "prompt": prompt[:4000],
        "response": response_text[:4000],
        "latency_ms": int(latency_ms),
        "status": status,
        "error_message": error_message[:1000],
    }

    schema = {
        "call_id": "bigint",
        "time": "timestamp",
        "agent_name": "string",
        "model_name": "string",
        "prompt": "string",
        "response": "string",
        "latency_ms": "bigint",
        "status": "string",
        "error_message": "string",
        PRECOMBINE_KEY: "bigint",
    }

    try:
        fg = get_cached_hudi_fg(
            name=AGENT_CALL_LOG_FG,
            version=AGENT_CALL_LOG_VERSION,
            schema=schema,
            primary_key=["call_id"],
            event_time="time",
            description="LLM prompt, response, latency, and status log for Alert & Report agents",
        )
        if fg is None:
            logger.warning("[Telemetry] Hopsworks unavailable; skipping agent_call_log write.")
            return

        prepared = prepare_hudi_upsert(
            pd.DataFrame([entry]),
            ["time"],
            precombine_key=PRECOMBINE_KEY,
        )
        _insert_batch_with_retry(fg, prepared, max_retries=1, retry_delay_seconds=15)
        logger.info("[Telemetry] Successfully persisted call_id=%d to '%s'.", call_id, AGENT_CALL_LOG_FG)
    except Exception as exc:
        logger.exception("[Telemetry] Failed to persist agent_call_log row: %s", exc)


def _retry_delay(response: requests.Response, attempt: int) -> float:
    """Honour Retry-After when present, else exponential backoff (capped at 8s)."""
    try:
        return min(float(response.headers.get("retry-after", 2 ** attempt)), 8.0)
    except (TypeError, ValueError):
        return float(min(2 ** attempt, 8))


def invoke_groq_raw(
    agent_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2000,
) -> tuple[str | None, int, str, str]:
    """Execute a Groq request and return (raw_text, latency_ms, combined_prompt, error_msg).

    Safeguards:
    - gpt-oss models are reasoning models: reasoning tokens count against `max_tokens`, which is
      what truncated reports mid-sentence. We request low reasoning effort, hide the reasoning
      text, and budget enough tokens for it.
    - `finish_reason == "length"` is treated as a FAILED call (error starts with "TRUNCATED")
      so callers can retry with a bigger budget or fall back instead of saving a cut-off report.
    - Transient failures (429/5xx/timeouts) are retried with backoff before giving up.
    """
    api_key = os.getenv("GROQ_API_KEY")
    combined_prompt = f"[SYSTEM] {system_prompt}\n[USER] {user_prompt}"

    if not api_key:
        logger.error("[%s] GROQ_API_KEY missing in environment.", agent_name)
        return None, 0, combined_prompt, "GROQ_API_KEY is not configured"

    payload: dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.35,
        "max_tokens": max_tokens,
    }
    if "gpt-oss" in GROQ_MODEL.lower():
        payload["reasoning_effort"] = GROQ_REASONING_EFFORT
        payload["include_reasoning"] = False

    logger.info("[%s] Sending request to Groq (model=%s, max_tokens=%d)...", agent_name, GROQ_MODEL, max_tokens)
    start_time = time.perf_counter()
    last_error = "unknown error"

    for attempt in range(GROQ_MAX_RETRIES + 1):
        try:
            response = requests.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=GROQ_TIMEOUT_SECONDS,
            )
            if response.status_code in _TRANSIENT_STATUS and attempt < GROQ_MAX_RETRIES:
                delay = _retry_delay(response, attempt)
                last_error = f"HTTP {response.status_code}"
                logger.warning("[%s] Groq HTTP %d; retry %d/%d in %.1fs.", agent_name,
                               response.status_code, attempt + 1, GROQ_MAX_RETRIES, delay)
                time.sleep(delay)
                continue

            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            content = (choice["message"].get("content") or "").strip()

            if choice.get("finish_reason") == "length":
                usage = data.get("usage") or {}
                msg = (
                    f"TRUNCATED: finish_reason=length at max_tokens={max_tokens} "
                    f"(completion_tokens={usage.get('completion_tokens')})"
                )
                logger.warning("[%s] %s", agent_name, msg)
                return None, latency_ms, combined_prompt, msg
            if not content:
                raise ValueError("Groq returned an empty response")

            logger.info("[%s] Groq responded in %dms (%d chars).", agent_name, latency_ms, len(content))
            return content, latency_ms, combined_prompt, ""
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = str(exc)
            if attempt < 1:  # one retry only for timeouts/connection resets
                time.sleep(2)
                continue
            break
        except requests.HTTPError as exc:
            body = exc.response.text[:200] if exc.response is not None else ""
            last_error = f"{exc} {body}".strip()
            break
        except Exception as exc:
            last_error = str(exc)
            break

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    logger.warning("[%s] Groq request failed after %dms: %s", agent_name, latency_ms, last_error)
    return None, latency_ms, combined_prompt, last_error