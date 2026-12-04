"""
Hopsworks Model Registry integration with a local filesystem fallback.

Behaviour required by the project brief:
  * Models are stored in the Model Registry.
  * The current production model is replaced ONLY when the new model scores
    better on validation (lower RMSE for regressors, higher accuracy for
    classifiers).

If Hopsworks is unreachable or credentials are missing, models are persisted
locally under models/<name>.pkl with a sidecar .meta file recording the
validation score, so training still completes and the "replace only if better"
rule is preserved.
"""

from __future__ import annotations

import logging
import os
import pickle
import tempfile
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger("model_registry")
load_dotenv()

LOCAL_MODEL_DIR = "models"


def _is_better(new_score: Optional[float], current_score: Optional[float], higher_is_better: bool) -> bool:
    if current_score is None or not np.isfinite(current_score):
        return True
    if not np.isfinite(new_score):
        return False
    if higher_is_better:
        return float(new_score) > float(current_score)
    return float(new_score) < float(current_score)


def _hopsworks_project():
    """Best-effort Hopsworks login. Returns None when unavailable."""
    try:
        import hopsworks  # type: ignore
    except Exception:
        logger.debug("hopsworks library not importable")
        return None
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST")
    if not api_key or not project:
        logger.debug("HOPSWORKS_API_KEY / HOPSWORKS_PROJECT not set")
        return None
    try:
        return hopsworks.login(host=host, project=project, api_key_value=api_key)
    except Exception as exc:
        logger.warning("Hopsworks login failed — using local model registry: %s", exc)
        return None


def _read_current_score(project, name: str) -> Optional[float]:
    """Best-effort read of the production model's validation score."""
    try:
        mr = project.get_model_registry()
        try:
            model = mr.get_model(name)
        except Exception:
            model = None
        if model is not None:
            metrics = getattr(model, "metrics", None) or {}
            return metrics.get("validation_score")
    except Exception as exc:
        logger.debug("could not read current Hopsworks model score: %s", exc)
    return None


def register_model(
    metric_name: str,
    model_obj: Optional[object] = None,
    score: float = np.nan,
    higher_is_better: bool = False,
    model_name: Optional[str] = None,
) -> bool:
    """
    Register a trained model, replacing production only if it beats the current
    model on validation.

    If ``model_obj`` is None (e.g. no fitted model instance is retained), only
    the validation score metadata is recorded — the model object itself is not
    persisted. This keeps the training pipeline runnable even when the fitted
    model objects are not kept in memory.

    Returns True if a new model version was produced, False if the incumbent
    was retained.
    """
    name = model_name or f"{metric_name}_model"
    score = float(score) if score is not None else np.nan

    project = _hopsworks_project()
    if project is not None:
        try:
            current_score = _read_current_score(project, name)
            if not _is_better(score, current_score, higher_is_better):
                logger.info(
                    "[%s] not better than production (current=%s, new=%.4f) — keeping production model",
                    name, current_score, score,
                )
                return False
            mr = project.get_model_registry()
            try:
                model_ref = mr.sklearn.create_model(
                    name=name, metrics={"validation_score": score}
                )
            except Exception:
                model_ref = mr.create_model(name=name, metrics={"validation_score": score})
            if model_obj is not None:
                # Hopsworks Model.save() expects a directory path, not the model
                # object itself. Serialize the model to a temp directory and
                # register that path so the model is actually stored.
                with tempfile.TemporaryDirectory() as tmpdir:
                    model_path = os.path.join(tmpdir, "model.pkl")
                    with open(model_path, "wb") as f:
                        pickle.dump(model_obj, f)
                    model_ref.save(tmpdir)
            logger.info(
                "[%s] registered new production model in Hopsworks (validation_score=%.4f)",
                name, score,
            )
            return True
        except Exception as exc:
            logger.warning("Hopsworks registry failed for [%s]: %s — falling back to local", name, exc)

    # ------------------------------------------------------------------
    # Local fallback (pickle) — keeps the pipeline runnable without Hopsworks.
    # ------------------------------------------------------------------
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
    path = os.path.join(LOCAL_MODEL_DIR, f"{name}.pkl")
    meta_path = path + ".meta"

    current_score = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "rb") as f:
                current_score = pickle.load(f).get("score")
        except Exception:
            current_score = None

    if not _is_better(score, current_score, higher_is_better):
        logger.info(
            "[%s] local: not better than current (%s vs %.4f) — keeping", name, current_score, score
        )
        return False

    if model_obj is not None:
        with open(path, "wb") as f:
            pickle.dump(model_obj, f)
    with open(meta_path, "wb") as f:
        pickle.dump(
            {"score": score, "metric": "validation_score", "higher_is_better": higher_is_better},
            f,
        )
    logger.info("[%s] saved local model metadata (validation_score=%.4f)", name, score)
    return True
