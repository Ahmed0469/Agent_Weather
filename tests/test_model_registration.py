import sys
from types import ModuleType
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_training.metrics.base_metric import BaseMetricModel, EvalResult
from model_training.metrics.wind import WindDirectionModel


class RegisterBestModelTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(BaseMetricModel)
        self.model.metric_name = "weather"
        self.model.is_classifier = False
        self.model.predict_delta = False
        self.model.source_col = "temperature"
        self.model.feature_cols = ["hour_sin"]
        self.model._impute_med = []
        self.model._x_mean = []
        self.model._x_std = []

    @patch("model_training.registry.register_model")
    def test_registers_best_regressor_even_when_naive_scores_better(self, register_model):
        best = EvalResult(model_name="ridge", rmse=2.0)
        naive = EvalResult(model_name="naive (t-24h)", rmse=1.0)

        self.assertIs(self.model._select_best([naive, best]), best)
        self.model._register_best(best, model_obj="fitted-model")

        self.assertEqual(register_model.call_args.kwargs["score"], 2.0)
        self.assertEqual(register_model.call_args.kwargs["model_obj"], "fitted-model")

    @patch("model_training.registry.register_model")
    def test_registers_best_classifier_even_when_naive_scores_better(self, register_model):
        self.model.is_classifier = True
        best = EvalResult(model_name="forest", accuracy=0.6, roc_auc=0.6)
        naive = EvalResult(model_name="naive (t-24h)", accuracy=0.9, roc_auc=0.9)

        self.assertIs(self.model._select_best([naive, best]), best)
        self.model._register_best(best, model_obj="fitted-model")

        self.assertEqual(register_model.call_args.kwargs["score"], 0.6)
        self.assertTrue(register_model.call_args.kwargs["higher_is_better"])

    @patch("model_training.registry.register_model")
    def test_registers_wind_model_even_when_naive_scores_better(self, register_model):
        class ConstantRegressor:
            def __init__(self, *args, **kwargs):
                self.params = args, kwargs

            def fit(self, X, y):
                if len(X) != len(y):
                    raise ValueError("features and targets must have equal lengths")
                return self

            def predict(self, X):
                return np.zeros(len(X))

        class Search:
            def __init__(self, estimator, *args, **kwargs):
                self.best_estimator_ = estimator
                self.best_params_ = {}
                self.params = args, kwargs

            def fit(self, X, y):
                if len(X) != len(y):
                    raise ValueError("features and targets must have equal lengths")
                return self

        sklearn = ModuleType("sklearn")
        sklearn.__path__ = []
        linear_model = ModuleType("sklearn.linear_model")
        linear_model.Ridge = ConstantRegressor
        ensemble = ModuleType("sklearn.ensemble")
        ensemble.RandomForestRegressor = ConstantRegressor
        ensemble.ExtraTreesRegressor = ConstantRegressor
        model_selection = ModuleType("sklearn.model_selection")
        model_selection.RandomizedSearchCV = Search
        xgboost = ModuleType("xgboost")
        xgboost.XGBRegressor = ConstantRegressor
        modules = {
            "sklearn": sklearn,
            "sklearn.linear_model": linear_model,
            "sklearn.ensemble": ensemble,
            "sklearn.model_selection": model_selection,
            "xgboost": xgboost,
        }

        model = object.__new__(WindDirectionModel)
        model.metric_name = "wind_direction"
        model.y_sin_train = model.y_sin_val = np.ones(2)
        model.y_cos_train = model.y_cos_val = np.zeros(2)
        model.cur_sin_train = model.cur_sin_val = np.ones(2)
        model.cur_cos_train = model.cur_cos_val = np.zeros(2)
        model.X_train = model.X_val = np.zeros((2, 1))
        model._impute_train_val = lambda train, val: (train, val)
        model._standardise = lambda values: values
        model._impute_med = model._x_mean = model._x_std = np.zeros(1)
        model.feature_cols = ["feature"]

        with patch.dict(sys.modules, modules), patch(
            "model_training.metrics.wind._time_series_split", return_value=[]
        ):
            model.run()

        self.assertEqual(register_model.call_args.kwargs["score"], 90.0)


if __name__ == "__main__":
    unittest.main()
