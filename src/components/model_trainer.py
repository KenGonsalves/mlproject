import os
import sys
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_models, save_object


@dataclass
class ModelTrainerConfig:
    """Path where the best trained regression model is saved."""

    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    """Tunes candidate regressors, selects the best model, and persists it."""

    def __init__(self, config: ModelTrainerConfig | None = None) -> None:
        self.model_trainer_config = config or ModelTrainerConfig()

    def initiate_model_trainer(self, train_array: np.ndarray, test_array: np.ndarray) -> float:
        """Train and tune models, save the top model if R2 >= 0.6, and return its test R2."""
        try:
            logging.info("Splitting transformed train and test arrays into features and targets")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            models: Dict[str, Any] = {
                "Linear Regression": LinearRegression(),
                "Ridge": Ridge(),
                "Lasso": Lasso(max_iter=5000),
                "ElasticNet": ElasticNet(max_iter=5000),
                "SVR": SVR(),
                "Random Forest": RandomForestRegressor(random_state=42),
                "XGBRegressor": XGBRegressor(random_state=42),
                "CatBoost": CatBoostRegressor(verbose=False, random_state=42),
                "AdaBoost": AdaBoostRegressor(random_state=42),
            }

            params: Dict[str, Dict[str, Any]] = {
                "Linear Regression": {},
                "Ridge": {"alpha": np.logspace(-2, 2, 15)},
                "Lasso": {"alpha": np.logspace(-3, 1, 12)},
                "ElasticNet": {
                    "alpha": [0.001, 0.01, 0.05, 0.1, 0.5],
                    "l1_ratio": [0.2, 0.5, 0.8],
                },
                "SVR": {
                    "kernel": ["linear", "rbf"],
                    "C": [0.5, 1.0, 5.0, 10.0],
                    "epsilon": [0.1, 0.5, 1.0],
                },
                "Random Forest": {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [6, 8, 12, None],
                    "min_samples_leaf": [1, 2, 4],
                },
                "XGBRegressor": {
                    "n_estimators": [100, 200, 300],
                    "learning_rate": [0.03, 0.05, 0.1],
                    "max_depth": [2, 3, 4],
                    "subsample": [0.8, 1.0],
                    "reg_lambda": [1.0, 5.0],
                },
                "CatBoost": {
                    "iterations": [150, 250, 400],
                    "learning_rate": [0.03, 0.05, 0.1],
                    "depth": [4, 6],
                    "l2_leaf_reg": [3, 5, 10],
                },
                "AdaBoost": {
                    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
                    "n_estimators": [32, 64, 128, 256],
                },
            }

            model_report, fitted_models = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=params,
            )

            best_model_name = max(model_report, key=model_report.get)
            best_model_score = model_report[best_model_name]
            best_model = fitted_models[best_model_name]

            if best_model_score < 0.6:
                raise CustomException(ValueError(f"No best model found (top R2={best_model_score:.4f})"), sys)

            logging.info("Best model selected: %s with test R2=%.4f", best_model_name, best_model_score)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            predicted = best_model.predict(X_test)
            return float(r2_score(y_test, predicted))
        except Exception as e:
            raise CustomException(e, sys) from e
