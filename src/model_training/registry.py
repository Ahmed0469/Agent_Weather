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
import tempfile
from typing import Optional

import joblib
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


def _read_current_score(
    project, name: str, higher_is_better: bool = False
) -> Optional[float]:
    """Best-effort read of the production model's validation score.

    Uses ``get_best_model`` so the incumbent is the best registered version
    (by validation_score), not just version 1. Direction is "min" for
    regressors (lower RMSE is better) and "max" for classifiers (higher
    ROC-AUC is better, e.g. rain).
    """
    try:
        mr = project.get_model_registry()
        try:
            model = mr.get_best_model(
                name, "validation_score", "max" if higher_is_better else "min"
            )
        except Exception:
            model = None
        if model is not None:
            metrics = (
                getattr(model, "training_metrics", None)
                or getattr(model, "metrics", None)
                or {}
            )
            return metrics.get("validation_score")
    except Exception as exc:
        logger.debug("could not read current Hopsworks model score: %s", exc)
    return None


def register_model(
    metric_name: str,
    model_obj: Optional[object] = None,
    score: Optional[float] = np.nan,
    higher_is_better: bool = False,
    model_name: Optional[str] = None,
    scaler_state: Optional[dict] = None,
    extra_metrics: Optional[dict[str, float]] = None,
) -> bool:
    """
    Register a trained model, replacing production only if it beats the current
    model on validation.

    If ``model_obj`` is None (e.g. no fitted model instance is retained), only
    the validation score metadata is recorded — the model object itself is not
    persisted. This keeps the training pipeline runnable even when the fitted
    model objects are not kept in memory.

    ``scaler_state`` (imputation medians, standardisation mean/std, feature
    columns) is persisted alongside the model so inference can rebuild exactly
    the scaled inputs the model was trained on.

    Returns True if a new model version was produced, False if the incumbent
    was retained.
    """
    name = model_name or f"{metric_name}_model"
    score = float(score) if score is not None else np.nan
    metrics = {"validation_score": score, **(extra_metrics or {})}

    project = _hopsworks_project()
    if project is not None:
        try:
            current_score = _read_current_score(project, name, higher_is_better)
            if not _is_better(score, current_score, higher_is_better):
                logger.info(
                    "[%s] not better than production (current=%s, new=%.4f) — keeping production model",
                    name, current_score, score,
                )
                return False
            mr = project.get_model_registry()
            try:
                model_ref = mr.sklearn.create_model(
                    name=name, metrics=metrics
                )
            except Exception:
                model_ref = mr.create_model(name=name, metrics=metrics)
            if model_obj is not None:
                # Hopsworks Model.save() expects a directory path, not the model
                # object itself. Serialize the model to a temp directory and
                # register that path so the model is actually stored. Persist
                # the scaler / imputation state together with the model so
                # inference can rebuild exactly the scaled training inputs.
                with tempfile.TemporaryDirectory() as tmpdir:
                    model_path = os.path.join(tmpdir, "model.pkl")
                    joblib.dump(
                        {"model": model_obj, "scaler": scaler_state},
                        model_path,
                        compress=3,
                    )
                    model_ref.save(tmpdir)
            logger.info(
                "[%s] registered new production model in Hopsworks (validation_score=%.4f)",
                name, score,
            )
            return True
        except Exception as exc:
            logger.warning("Hopsworks registry failed for [%s]: %s — falling back to local", name, exc)

    # ------------------------------------------------------------------
    # Local fallback (joblib) — keeps the pipeline runnable without Hopsworks.
    # ------------------------------------------------------------------
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
    path = os.path.join(LOCAL_MODEL_DIR, f"{name}.pkl")
    meta_path = path + ".meta"

    current_score = None
    if os.path.exists(meta_path):
        try:
            current_score = joblib.load(meta_path).get("score")
        except Exception:
            current_score = None

    if not _is_better(score, current_score, higher_is_better):
        logger.info(
            "[%s] local: not better than current (%s vs %.4f) — keeping", name, current_score, score
        )
        return False

    if model_obj is not None:
        joblib.dump(
            {"model": model_obj, "scaler": scaler_state}, path, compress=3
        )
    joblib.dump(
        {
            "score": score,
            "metric": "validation_score",
            "higher_is_better": higher_is_better,
            "scaler": scaler_state,
            **(extra_metrics or {}),
        },
        meta_path,
        compress=3,
    )
    logger.info("[%s] saved local model metadata (validation_score=%.4f)", name, score)
    return True
