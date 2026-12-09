"""
Base class for per-metric weather forecasting models.

Provides the shared machinery every metric model needs:
  * the common cyclical/temporal feature set used by ALL models
  * a time-based (no-shuffle) split with a 24-hour target-horizon gap
  * targets built with a 24-hour-ahead shift; the last 24 rows (no target yet)
    are dropped from training
  * a naive baseline: the value observed 24h ago (== current observation)
  * regression evaluation (RMSE, MAE, R²) and classification evaluation
    (ROC-AUC, F1, Brier, accuracy), each compared against the naive baseline
  * optional model trainers for scikit-learn (Ridge, Random Forest),
    TensorFlow/Keras (LSTM) and statsmodels (SARIMAX). Each is guarded so a
    missing optional library is skipped with a warning rather than a crash.

Every concrete metric class inherits from BaseMetricModel, receives the full
dataset (as prepared by train_models) in its constructor, and declares only the
features relevant to that metric.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger("base_metric")

# Features common to ALL models.
COMMON_FEATURES = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]

# Raw columns that must never be fed to ML / LSTM models: their cyclical
# equivalents (sin/cos) replace them.
FORBIDDEN_RAW_FEATURES = {"hour", "month", "wind_dir_deg"}

FORECAST_HORIZON_HOURS = 24


def _time_series_split(n_splits: int = 5):
    from sklearn.model_selection import TimeSeriesSplit  # type: ignore

    return TimeSeriesSplit(n_splits=n_splits, gap=FORECAST_HORIZON_HOURS)


def forecast_sarimax(
    bundle: dict, X: np.ndarray, baseline: Optional[np.ndarray] = None
) -> np.ndarray:
    """Forecast from a registered SARIMAX bundle using raw feature values."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2 or X.shape[1] != len(bundle["feature_cols"]):
        raise ValueError("X must have one column for each SARIMAX feature")
    if not len(X):
        return np.empty(0, dtype=float)

    X_imp = np.where(np.isfinite(X), X, np.broadcast_to(bundle["impute_med"], X.shape))
    X_std = (X_imp - bundle["x_mean"]) / bundle["x_std"]
    preds = np.asarray(
        bundle["results"].forecast(steps=len(X_std), exog=X_std),
        dtype=float,
    )

    if bundle.get("predict_delta"):
        if baseline is not None:
            preds = preds + np.asarray(baseline, dtype=float)
        else:
            source_col = bundle.get("source_col")
            if not source_col or source_col not in bundle["feature_cols"]:
                raise ValueError(
                    f"SARIMAX delta forecast requires '{source_col}' in feature_cols or passed via baseline"
                )
            col_idx = bundle["feature_cols"].index(source_col)
            preds = preds + X_imp[:, col_idx]

    return preds



@dataclass
class EvalResult:
    model_name: str
    accuracy: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None
    roc_auc: Optional[float] = None
    f1: Optional[float] = None
    brier_score: Optional[float] = None
    higher_is_better: bool = False
    note: str = ""

    def primary_score(self) -> Optional[float]:
        """Score used to pick the best model.

        Classifiers: ROC-AUC (handles imbalance), then F1.
        Regressors: RMSE (lower is better)."""
        for v in (self.roc_auc, self.f1):
            if v is not None and not pd.isna(v):
                return v
        if self.accuracy is not None:
            return self.accuracy
        return self.rmse


class BaseMetricModel:
    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: Sequence[str],
        metric_name: str,
        is_classifier: bool = False,
        source_col: Optional[str] = None,
        train_frac: float = 0.8,
        predict_delta: bool = False,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.metric_name = metric_name
        self.target_col = target_col
        self.is_classifier = is_classifier
        self.source_col = source_col or target_col
        self.train_frac = train_frac
        self.predict_delta = predict_delta and not is_classifier

        if target_col not in self.df.columns:
            raise ValueError(f"[{metric_name}] target column '{target_col}' not in dataset")
        if self.predict_delta and self.source_col not in self.df.columns:
            raise ValueError(f"[{metric_name}] source column '{self.source_col}' required for delta prediction")
        
        self.feature_cols = self._build_feature_cols(list(feature_cols))
        self._split()

        # Standardisation statistics (train only) used by linear / DL models.
        self._fit_standardiser()

    # ------------------------------------------------------------------ #
    # Feature selection
    # ------------------------------------------------------------------ #
    def _build_feature_cols(self, feature_cols: Sequence[str]) -> list[str]:
        merged = list(COMMON_FEATURES) + [c for c in feature_cols if c not in COMMON_FEATURES]
        out: list[str] = []
        seen: set[str] = set()
        for c in merged:
            if c in seen or c in FORBIDDEN_RAW_FEATURES:
                continue
            seen.add(c)
            if c in self.df.columns:
                out.append(c)
            else:
                logger.warning("[%s] feature '%s' missing from dataset — skipped", self.metric_name, c)
        if not out:
            raise ValueError(f"[{self.metric_name}] no valid features remain after filtering")
        return out

    # ------------------------------------------------------------------ #
    # Train / validation split (time-based, no shuffling)
    # ------------------------------------------------------------------ #
    def _split(self) -> None:
        if not self.df[self.target_col].notna().any():
            raise ValueError(f"[{self.metric_name}] no rows with a valid target")

        n_rows = len(self.df)
        split_at = int(math.floor(n_rows * self.train_frac))
        # Training labels must be observed before the first validation feature.
        val_start = split_at + FORECAST_HORIZON_HOURS
        row_indices = np.arange(n_rows)
        valid_target = self.df[self.target_col].notna().to_numpy()
        self.train_row_indices = np.flatnonzero(valid_target & (row_indices < split_at))
        self.val_row_indices = np.flatnonzero(valid_target & (row_indices >= val_start))
        if not len(self.train_row_indices) or not len(self.val_row_indices):
            raise ValueError(
                f"[{self.metric_name}] insufficient rows for a train/validation split "
                f"with a {FORECAST_HORIZON_HOURS}-hour target gap"
            )

        self.X_train = self.df.iloc[self.train_row_indices][self.feature_cols].astype(float).to_numpy()
        self.X_val = self.df.iloc[self.val_row_indices][self.feature_cols].astype(float).to_numpy()
        self.y_train = self.df.iloc[self.train_row_indices][self.target_col].astype(float).to_numpy()
        self.y_val = self.df.iloc[self.val_row_indices][self.target_col].astype(float).to_numpy()
        self.naive_train = self.df.iloc[self.train_row_indices][self.source_col].astype(float).to_numpy()
        self.naive_val = self.df.iloc[self.val_row_indices][self.source_col].astype(float).to_numpy()
        self.y_train_fit = (
            self.y_train - self.naive_train if self.predict_delta else self.y_train
        )
        self.n_train, self.n_val = len(self.train_row_indices), len(self.val_row_indices)

        logger.info(
            "[%s] time-based split train=%d val=%d features=%s",
            self.metric_name, self.n_train, self.n_val, self.feature_cols,
        )

    def _restore_target(self, y_pred: np.ndarray, baseline: Optional[np.ndarray] = None) -> np.ndarray:
        """Convert delta predictions back to absolute scale if predict_delta is enabled."""
        if not self.predict_delta:
            return y_pred
        base = self.naive_val if baseline is None else baseline
        return y_pred + base

    def _fit_standardiser(self) -> None:
        # Impute NaN first using train-only statistics (median per column),
        # otherwise rolling-std/diff NaNs poison the mean/std and crash
        # linear / DL models downstream.
        med = np.nanmedian(self.X_train, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self._impute_med = med
        X_train_clean = np.where(
            np.isfinite(self.X_train), self.X_train, np.broadcast_to(med, self.X_train.shape)
        )
        self._x_mean = X_train_clean.mean(axis=0)
        self._x_std = X_train_clean.std(axis=0)
        self._x_std = np.where(self._x_std == 0.0, 1.0, self._x_std)

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, np.broadcast_to(getattr(self, "_impute_med", 0.0), X.shape))
        return (X - self._x_mean) / self._x_std

    # ------------------------------------------------------------------ #
    # Feature imputation safety (train statistics only — no leakage)
    # ------------------------------------------------------------------ #
    def _impute_train_val(self, X_train: np.ndarray, X_val: np.ndarray):
        med = np.nanmedian(X_train, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_train = np.where(np.isfinite(X_train), X_train, np.broadcast_to(med, X_train.shape))
        X_val = np.where(np.isfinite(X_val), X_val, np.broadcast_to(med, X_val.shape))
        return X_train, X_val
    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    @staticmethod
    def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            return {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
        yt, yp = y_true[mask], y_pred[mask]
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else np.nan
        return {"rmse": rmse, "mae": mae, "r2": r2}

    def naive_scores(self, naive: Optional[np.ndarray] = None) -> dict:
        nv = self.naive_val if naive is None else np.asarray(naive, dtype=float)
        return self.regression_scores(self.y_val, nv)

    def eval_regressor(
        self,
        name: str,
        y_pred: np.ndarray,
        naive: Optional[np.ndarray] = None,
    ) -> EvalResult:
        m = self.regression_scores(self.y_val, y_pred)
        n = self.naive_scores(naive)
        imp = ((n["rmse"] - m["rmse"]) / n["rmse"] * 100.0) if n["rmse"] else np.nan
        return EvalResult(
            model_name=name,
            rmse=m["rmse"],
            mae=m["mae"],
            r2=m["r2"],
            higher_is_better=False,
            note=(
                f"naive RMSE={n['rmse']:.4f}, MAE={n['mae']:.4f}, R²={n['r2']:.4f} | "
                f"RMSE change vs naive={imp:.2f}%"
            ),
        )

    def eval_classifier(
        self,
        name: str,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> EvalResult:
        y_true = self.y_val.astype(int)
        accuracy = float(np.mean(y_pred == y_true))
        roc_auc = np.nan
        f1 = np.nan
        brier = np.nan
        if y_prob is not None and np.unique(y_true).size > 1:
            try:
                from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss  # type: ignore

                roc_auc = float(roc_auc_score(y_true, y_prob))
                f1 = float(f1_score(y_true, y_pred, zero_division=0))
                brier = float(brier_score_loss(y_true, y_prob))
            except Exception:
                pass
        # Naive: "is it raining now?" (source_col > 0) -> predict rain in 24h.
        naive_pred = (self.naive_val > 0).astype(int)
        naive_prob = (self.naive_val > 0).astype(float)
        naive_acc = float(np.mean(naive_pred == y_true))
        naive_auc = np.nan
        if np.unique(y_true).size > 1:
            try:
                from sklearn.metrics import roc_auc_score  # type: ignore

                naive_auc = float(roc_auc_score(y_true, naive_prob))
            except Exception:
                pass
        return EvalResult(
            model_name=name,
            accuracy=accuracy,
            roc_auc=roc_auc,
            f1=f1,
            brier_score=brier,
            higher_is_better=True,
            note=(
                f"naive acc={naive_acc:.4f}, naive roc_auc="
                f"{naive_auc:.4f}"
            ),
        )

    # ------------------------------------------------------------------ #
    # Model trainers (each returns EvalResult or None if its lib is missing)
    # ------------------------------------------------------------------ #
    def train_naive(self) -> tuple[EvalResult, None]:
        """Baseline: the value observed 24h ago (== current observation).

        For classifiers: "is it raining now?" (source_col > 0).
        """
        if self.is_classifier:
            naive_pred = (self.naive_val > 0).astype(int)
            naive_prob = (self.naive_val > 0).astype(float)
            return self.eval_classifier("naive", naive_pred, naive_prob), None
        return self.eval_regressor("naive (t-24h)", self.naive_val), None
    def train_ridge(
        self, alphas: Optional[Sequence[float]] = None
    ) -> Optional[tuple[EvalResult, object]]:
        """Ridge regression with cross-validated alpha selection.

        Uses RidgeCV to pick the best regularisation strength from a grid of
        alphas (default: 0.001 … 1000). Falls back to a fixed alpha=1.0 Ridge
        if cross-validation fails for any reason.
        """
        try:
            from sklearn.linear_model import Ridge, RidgeCV  # type: ignore
            from sklearn.model_selection import TimeSeriesSplit  # type: ignore
        except Exception as exc:
            logger.warning("[%s] Ridge skipped (scikit-learn unavailable): %s", self.metric_name, exc)
            return None

        if alphas is None:
            alphas = np.logspace(-5, 5, 11).tolist()

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        Xtr_std = self._standardise(Xtr)
        Xval_std = self._standardise(Xval)

        # Try cross-validated alpha selection first.
        try:
            model = RidgeCV(
                alphas=list(alphas),
                cv=TimeSeriesSplit(n_splits=5, gap=FORECAST_HORIZON_HOURS),
            )
            model.fit(Xtr_std, self.y_train_fit)
            chosen_alpha = float(model.alpha_)
            logger.info(
                "[%s] RidgeCV selected alpha=%.6f (from %d candidates)",
                self.metric_name, chosen_alpha, len(alphas),
            )
        except Exception as cv_exc:
            logger.warning(
                "[%s] RidgeCV failed (%s) — falling back to fixed alpha=1.0",
                self.metric_name, cv_exc,
            )
            model = Ridge(alpha=1.0, random_state=42)
            model.fit(Xtr_std, self.y_train_fit)
            chosen_alpha = 1.0

        y_pred = self._restore_target(model.predict(Xval_std))
        result = self.eval_regressor("ridge", y_pred)
        # Annotate the note with the chosen alpha for traceability.
        result.note = f"{result.note} | alpha={chosen_alpha:.6f}"
        return result, model

    def train_ridge_polynomial(
        self, degree: int = 2, alphas: Optional[Sequence[float]] = None
    ) -> Optional[tuple[EvalResult, object]]:
        """Ridge regression with polynomial features + CV alpha selection.

        Expands the input features with polynomial terms (degree=2 by default)
        so the linear Ridge model can capture non-linear relationships, while
        L2 regularisation keeps the expanded feature set from overfitting.

        Returns a (EvalResult, (poly_transformer, ridge_model)) tuple so the
        caller can re-apply the same polynomial transform at inference time.
        """
        try:
            from sklearn.linear_model import Ridge, RidgeCV  # type: ignore
            from sklearn.model_selection import TimeSeriesSplit  # type: ignore
            from sklearn.preprocessing import PolynomialFeatures  # type: ignore
        except Exception as exc:
            logger.warning(
                "[%s] Ridge polynomial skipped (scikit-learn unavailable): %s",
                self.metric_name, exc,
            )
            return None

        if alphas is None:
            alphas = np.logspace(-5, 5, 11).tolist()

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)

        # Expand features with polynomial terms.
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        Xtr_poly = poly.fit_transform(Xtr)
        Xval_poly = poly.transform(Xval)

        # Standardise the expanded features using train-only statistics
        # (separate from the model's _standardiser which was fitted on
        # the original, non-expanded features).
        med = np.nanmedian(Xtr_poly, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_clean = np.where(
            np.isfinite(Xtr_poly), Xtr_poly, np.broadcast_to(med, Xtr_poly.shape)
        )
        x_mean = Xtr_clean.mean(axis=0)
        x_std = Xtr_clean.std(axis=0)
        x_std = np.where(x_std == 0.0, 1.0, x_std)
        Xtr_std = (Xtr_poly - x_mean) / x_std
        Xval_std = (Xval_poly - x_mean) / x_std

        try:
            model = RidgeCV(
                alphas=list(alphas),
                cv=TimeSeriesSplit(n_splits=5, gap=FORECAST_HORIZON_HOURS),
            )
            model.fit(Xtr_std, self.y_train_fit)
            chosen_alpha = float(model.alpha_)
            logger.info(
                "[%s] RidgePoly(deg=%d)CV selected alpha=%.6f (from %d candidates, %d features)",
                self.metric_name, degree, chosen_alpha, len(alphas), Xtr_poly.shape[1],
            )
        except Exception as cv_exc:
            logger.warning(
                "[%s] RidgePoly CV failed (%s) — falling back to fixed alpha=1.0",
                self.metric_name, cv_exc,
            )
            model = Ridge(alpha=1.0, random_state=42)
            model.fit(Xtr_std, self.y_train_fit)
            chosen_alpha = 1.0

        y_pred = self._restore_target(model.predict(Xval_std))
        result = self.eval_regressor("ridge_poly", y_pred)
        result.note = f"{result.note} | alpha={chosen_alpha:.6f} | poly_deg={degree} | n_features={Xtr_poly.shape[1]}"
        # Return the polynomial transformer, the fitted ridge model, and the
        # standardisation statistics of the expanded features so inference can
        # rebuild the exact polynomial + scaled pipeline.
        return result, {
            "poly": poly,
            "model": model,
            "poly_x_mean": x_mean,
            "poly_x_std": x_std,
        }

    def train_random_forest(
        self, n_estimators: int = 200, max_depth: Optional[int] = 10
    ) -> Optional[tuple[EvalResult, object]]:
        try:
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier  # type: ignore
        except Exception as exc:
            logger.warning(
                "[%s] Random Forest skipped (scikit-learn unavailable): %s", self.metric_name, exc
            )
            return None
        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        if self.is_classifier:
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                class_weight="balanced",
            )
            model.fit(Xtr, self.y_train.astype(int))
            y_pred = model.predict(Xval)
            y_prob = None
            if len(model.classes_) > 1:
                y_prob = model.predict_proba(Xval)[:, 1]
            return self.eval_classifier("random_forest", y_pred, y_prob), model
        model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(Xtr, self.y_train_fit)
        y_pred = self._restore_target(model.predict(Xval))
        return self.eval_regressor("random_forest", y_pred), model

    def train_random_forest_tuned(
        self, n_iter: int = 30, cv_folds: int = 3
    ) -> Optional[tuple[EvalResult, object]]:
        """Random Forest with RandomizedSearchCV hyperparameter tuning.

        Searches over n_estimators, max_depth, min_samples_split,
        min_samples_leaf, max_features, bootstrap (and class_weight for
        classifiers) to find the best configuration for this metric.

        Falls back to the default RandomForestRegressor/Classifier if the
        search fails for any reason.
        """
        try:
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier  # type: ignore
            from sklearn.model_selection import RandomizedSearchCV  # type: ignore
        except Exception as exc:
            logger.warning(
                "[%s] RF tuned skipped (scikit-learn unavailable): %s", self.metric_name, exc
            )
            return None

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        cv = _time_series_split(n_splits=max(2, cv_folds))

        param_dist = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [None, 10, 20, 30, 50],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "max_features": ["sqrt", "log2", None],
            "bootstrap": [True, False],
        }

        try:
            if self.is_classifier:
                param_dist["class_weight"] = ["balanced", "balanced_subsample", None]
                base = RandomForestClassifier(random_state=42)
                y_train = self.y_train.astype(int)
                unique_classes = np.unique(y_train)
                scoring = "roc_auc" if unique_classes.size > 1 else "accuracy"
                cv = RandomizedSearchCV(
                    base, param_dist, n_iter=n_iter, cv=cv, scoring=scoring,
                    random_state=42, n_jobs=-1, verbose=0,
                )
                cv.fit(Xtr, y_train)
                model_obj = cv.best_estimator_
                logger.info(
                    "[%s] RF tuned best params: %s (score=%.4f)",
                    self.metric_name, cv.best_params_, cv.best_score_,
                )
                y_pred = model_obj.predict(Xval)
                y_prob = None
                if len(model_obj.classes_) > 1:
                    try:
                        y_prob = model_obj.predict_proba(Xval)[:, 1]
                    except Exception:
                        pass
                result = self.eval_classifier("random_forest_tuned", y_pred, y_prob)
            else:
                base = RandomForestRegressor(random_state=42)
                cv = RandomizedSearchCV(
                    base, param_dist, n_iter=n_iter, cv=cv,
                    scoring="neg_root_mean_squared_error",
                    random_state=42, n_jobs=-1, verbose=0,
                )
                cv.fit(Xtr, self.y_train_fit)
                model_obj = cv.best_estimator_
                logger.info(
                    "[%s] RF tuned best params: %s (score=%.4f)",
                    self.metric_name, cv.best_params_, -cv.best_score_,
                )
                y_pred = model_obj.predict(Xval)
                result = self.eval_regressor("random_forest_tuned", y_pred)

            result.note = f"{result.note} | params={cv.best_params_}"
            return result, model_obj

        except Exception as exc:
            logger.warning(
                "[%s] RF tuned search failed (%s) — falling back to default RF",
                self.metric_name, exc,
            )
            return self.train_random_forest()

    def train_extratrees(
        self, n_estimators: int = 200, max_depth: Optional[int] = 10
    ) -> Optional[tuple[EvalResult, object]]:
        """ExtraTrees (extremely randomized trees) as an alternative to RF.

        ExtraTrees often generalizes better than Random Forest because it
        splits on random thresholds rather than the best threshold, which
        reduces variance and can help on small/noisy datasets.
        """
        try:
            from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier  # type: ignore
        except Exception as exc:
            logger.warning(
                "[%s] ExtraTrees skipped (scikit-learn unavailable): %s", self.metric_name, exc
            )
            return None

        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        if self.is_classifier:
            model = ExtraTreesClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                class_weight="balanced",
            )
            model.fit(Xtr, self.y_train.astype(int))
            y_pred = model.predict(Xval)
            y_prob = None
            if len(model.classes_) > 1:
                y_prob = model.predict_proba(Xval)[:, 1]
            return self.eval_classifier("extratrees", y_pred, y_prob), model
        model = ExtraTreesRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(Xtr, self.y_train_fit)
        y_pred = self._restore_target(model.predict(Xval))
        return self.eval_regressor("extratrees", y_pred), model

    def train_lstm(
        self, epochs: int = 15, batch_size: int = 64, hidden: int = 32, lookback: int = 24
    ) -> Optional[tuple[EvalResult, object]]:
        try:
            import tensorflow as tf  # type: ignore
            from tensorflow import keras  # type: ignore
        except Exception as exc:
            logger.warning("[%s] LSTM skipped (TensorFlow unavailable): %s", self.metric_name, exc)
            return None
        try:
            Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
            n_features = Xtr.shape[1]
            Xtr_s, Xval_s = self._standardise(Xtr), self._standardise(Xval)

            y_mean = float(np.mean(self.y_train_fit))
            y_std = float(np.std(self.y_train_fit))
            y_std = y_std if y_std > 0 else 1.0
            y_train_s = (self.y_train_fit - y_mean) / y_std

            def windows(X: np.ndarray, start: int) -> np.ndarray:
                """Sequence i = rows [i-lookback+1 .. i], zero-padded at the very start."""
                pad = np.zeros((lookback - 1, n_features))
                Xp = np.vstack([pad, X])
                idx = np.arange(start, len(X))[:, None] + np.arange(lookback)[None, :]
                return Xp[idx]

            Xtr3 = windows(Xtr_s, 0)
            # Validation windows need the last (lookback-1) rows as context, but
            # they must come from immediately *before* validation (the observed
            # history right after the 24h gap). Using the pre-gap training tail
            # makes the first (lookback-1) validation windows jump across the
            # gap to history that ended up to 24h too early.
            if lookback > 1:
                val_start = int(self.val_row_indices[0])
                ctx_start = val_start - (lookback - 1)
                ctx_std = self._standardise(
                    self.df.iloc[ctx_start:val_start][self.feature_cols]
                    .astype(float)
                    .to_numpy()
                )
                Xval3 = windows(np.vstack([ctx_std, Xval_s]), lookback - 1)[: len(Xval_s)]
            else:
                Xval3 = windows(Xval_s, 0)

            # Inner chronological split of TRAIN for early stopping (keeps the
            # real validation set untouched).
            inner_start = len(Xtr3) - max(1, int(len(Xtr3) * 0.15))
            fit_end = inner_start - FORECAST_HORIZON_HOURS
            if fit_end < 1:
                raise ValueError("not enough training rows for a purged early-stopping split")
            X_fit, y_fit = Xtr3[:fit_end], y_train_s[:fit_end]
            X_inner, y_inner = Xtr3[inner_start:], y_train_s[inner_start:]

            inputs = keras.Input(shape=(lookback, n_features))
            x = keras.layers.LSTM(hidden)(inputs)
            outputs = keras.layers.Dense(1)(x)
            model = keras.Model(inputs, outputs)
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
            early = keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
            model.fit(
                X_fit,
                y_fit,
                validation_data=(X_inner, y_inner),
                epochs=epochs,
                batch_size=batch_size,
                shuffle=False,
                verbose=0,
                callbacks=[early],
            )
            y_pred = model.predict(Xval3, verbose=0).ravel() * y_std + y_mean
            y_pred = self._restore_target(y_pred)
            inference_output = keras.layers.Rescaling(scale=y_std, offset=y_mean)(model.output)
            inference_model = keras.Model(model.input, inference_output)
            tf.keras.backend.clear_session()
            return self.eval_regressor("lstm", y_pred), inference_model
        except Exception as exc:
            logger.warning("[%s] LSTM failed: %s", self.metric_name, exc)
            return None

    def train_xgboost(
        self, n_estimators: int = 200, max_depth: Optional[int] = 6, learning_rate: float = 0.1
    ) -> Optional[tuple[EvalResult, object]]:
        """XGBoost regressor or classifier depending on self.is_classifier."""
        try:
            from xgboost import XGBRegressor, XGBClassifier  # type: ignore
        except Exception as exc:
            logger.warning(
                "[%s] XGBoost skipped (xgboost unavailable): %s", self.metric_name, exc
            )
            return None
        Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
        if self.is_classifier:
            model = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=42,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                n_jobs=-1,
            )
            model.fit(Xtr, self.y_train.astype(int))
            y_pred = model.predict(Xval)
            y_prob = None
            if hasattr(model, "predict_proba"):
                try:
                    y_prob = model.predict_proba(Xval)[:, 1]
                except Exception:
                    pass
            return self.eval_classifier("xgboost", y_pred, y_prob), model
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=-1,
        )
        model.fit(Xtr, self.y_train_fit)
        y_pred = self._restore_target(model.predict(Xval))
        return self.eval_regressor("xgboost", y_pred), model

    def train_sarimax(
        self, order=(0, 0, 0), seasonal_order=(0, 0, 0, 24), step: int = 24
    ) -> Optional[tuple[EvalResult, dict]]:
        """Fit regression-only SARIMAX; shifted targets make ARMA lags unavailable."""
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX  # type: ignore
        except Exception as exc:
            logger.warning("[%s] SARIMAX skipped (statsmodels unavailable): %s", self.metric_name, exc)
            return None
        try:
            # Lagged target values are future observations when y is shifted by 24h.
            if any(order) or any(seasonal_order[:3]):
                raise ValueError(
                    "autoregressive, differencing, and moving-average terms cannot be "
                    "used with targets shifted 24 hours ahead"
                )
            Xtr, Xval = self._impute_train_val(self.X_train, self.X_val)
            Xtr_s, Xval_s = self._standardise(Xtr), self._standardise(Xval)
            model = SARIMAX(
                self.y_train_fit,
                exog=Xtr_s,
                order=order,
                seasonal_order=seasonal_order,
                trend="c",  # intercept / base value; without it SARIMAX is forced through zero
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=100)

            # Use delta actuals when updating the rolling state if predict_delta is active
            y_val_fit = (
                self.y_val - self.naive_val if self.predict_delta else self.y_val
            )

            # Rolling forecast: predict `step` hours, then feed the actuals back
            # into the state (no refit) so the forecast never drifts from one
            # fixed state across the whole validation block.
            preds = []
            for i in range(0, len(y_val_fit), step):
                xb, yb = Xval_s[i:i + step], y_val_fit[i:i + step]
                preds.append(np.asarray(res.forecast(steps=len(yb), exog=xb), dtype=float))
                res = res.append(yb, exog=xb, refit=False)
            y_pred = self._restore_target(np.concatenate(preds))

            model_bundle = {
                "model_type": "sarimax",
                "results": res,
                "x_mean": self._x_mean,
                "x_std": self._x_std,
                "impute_med": self._impute_med,
                "feature_cols": self.feature_cols,
                "predict_delta": self.predict_delta,
                "source_col": self.source_col,
            }
            return self.eval_regressor("sarimax", y_pred), model_bundle
        except Exception as exc:
            logger.warning("[%s] SARIMAX fit failed: %s", self.metric_name, exc)
            return None

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def run(self) -> list[EvalResult]:
        """Train the naive baseline plus every available model family,
        log results, and register the best model if it beats the baseline."""
        naive_result = self.train_naive()
        model_objs: dict[str, Optional[object]] = {}

        if isinstance(naive_result, list):
            results: list[EvalResult] = []
            for r in naive_result:
                if isinstance(r, tuple):
                    results.append(r[0])
                    if r[1] is not None:
                        model_objs[r[0].model_name] = r[1]
                else:
                    results.append(r)
        else:
            # train_naive now returns (EvalResult, None)
            results = [naive_result[0]]

        extra = self._train_extra_models()
        for r in extra:
            if isinstance(r, tuple):
                results.append(r[0])
                if r[1] is not None:
                    model_objs[r[0].model_name] = r[1]
            else:
                results.append(r)

        self._log_results(results)
        best = self._select_best(results)
        if best is not None:
            self._register_best(results, best, model_objs.get(best.model_name))
        return results

    def _train_extra_models(self) -> list[EvalResult]:
        """Subclasses override to select the model families for that metric."""
        return []

    def _select_best(self, results: list[EvalResult]) -> Optional[EvalResult]:
        non_naive = [r for r in results if not r.model_name.startswith("naive")]
        if not non_naive:
            return None
        if self.is_classifier:
            return max(
                non_naive,
                key=lambda r: r.primary_score() if r.primary_score() is not None else -np.inf,
            )
        return min(
            non_naive, key=lambda r: r.primary_score() if r.primary_score() is not None else np.inf
        )

    def _register_best(
        self, results: list[EvalResult], best: EvalResult, model_obj: Optional[object] = None
    ) -> None:
        from model_training.registry import register_model

        naive = next((r for r in results if r.model_name.startswith("naive")), None)
        if self.is_classifier:
            b_s, n_s = best.primary_score(), (naive.primary_score() if naive else None)
            better = naive is None or n_s is None or pd.isna(n_s) or (
                b_s is not None and not pd.isna(b_s) and b_s > n_s
            )
        else:
            better = naive is None or (
                (best.rmse if best.rmse is not None else np.inf)
                < (naive.rmse if naive.rmse is not None else np.inf)
            )
        if not better:
            logger.info(
                "[%s] best model %s not better than naive — not registering",
                self.metric_name,
                best.model_name,
            )
            return
        # Persist the training-time imputation + standardisation state with the
        # model so inference can rebuild exactly the scaled inputs the model
        # was trained on (impute_med / x_mean / x_std are train-only stats).
        scaler_state = {
            "impute_med": self._impute_med,
            "x_mean": self._x_mean,
            "x_std": self._x_std,
            "feature_cols": self.feature_cols,
            "predict_delta": self.predict_delta,
            "source_col": self.source_col,
        }
        extra_metrics = {}
        if (
            self.is_classifier
            and best.brier_score is not None
            and np.isfinite(best.brier_score)
        ):
            extra_metrics["validation_brier_score"] = float(best.brier_score)
        register_model(
            metric_name=self.metric_name,
            model_obj=model_obj,
            score=(best.primary_score() if self.is_classifier else best.rmse),
            higher_is_better=self.is_classifier,
            model_name=f"{self.metric_name}_model",
            scaler_state=scaler_state,
            extra_metrics=extra_metrics,
        )

    def _log_results(self, results: list[EvalResult]) -> None:
        logger.info("=== %s evaluation (validation) ===", self.metric_name.upper())
        for r in results:
            if r.accuracy is not None:
                logger.info(
                    "  %-18s acc=%.4f roc_auc=%s f1=%s brier=%s %s",
                    r.model_name,
                    r.accuracy,
                    (f"{r.roc_auc:.4f}" if pd.notna(r.roc_auc) else "nan"),
                    (f"{r.f1:.4f}" if pd.notna(r.f1) else "nan"),
                    (f"{r.brier_score:.4f}" if pd.notna(r.brier_score) else "nan"),
                    r.note,
                )
            else:
                logger.info(
                    "  %-18s rmse=%s mae=%s r2=%s %s",
                    r.model_name,
                    (f"{r.rmse:.4f}" if pd.notna(r.rmse) else "nan"),
                    (f"{r.mae:.4f}" if pd.notna(r.mae) else "nan"),
                    (f"{r.r2:.4f}" if pd.notna(r.r2) else "nan"),
                    r.note,
                )