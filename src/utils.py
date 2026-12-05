import os
import sys
from typing import Any, Dict, Tuple

import dill
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, obj: Any) -> None:
    """Serialize a Python object to disk using dill."""
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys) from e


def load_object(file_path: str) -> Any:
    """Load a serialized Python object from disk using dill."""
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys) from e


def evaluate_models(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    models: Dict[str, Any],
    params: Dict[str, Dict[str, Any]],
    cv: int = 5,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Tune and evaluate candidate models; return test R2 scores and fitted best estimators."""
    try:
        report: Dict[str, float] = {}
        fitted_models: Dict[str, Any] = {}

        for model_name, model in models.items():
            param_grid = params.get(model_name, {})
            if param_grid:
                n_combos = 1
                for values in param_grid.values():
                    n_combos *= len(values)
                if n_combos <= 15:
                    search = GridSearchCV(model, param_grid, cv=cv, scoring="r2", n_jobs=-1)
                else:
                    search = RandomizedSearchCV(
                        model,
                        param_grid,
                        n_iter=12,
                        cv=cv,
                        scoring="r2",
                        random_state=42,
                        n_jobs=-1,
                    )
                search.fit(X_train, y_train)
                best_model = search.best_estimator_
                logging.info("Tuned %s with best params: %s", model_name, search.best_params_)
            else:
                model.fit(X_train, y_train)
                best_model = model

            y_test_pred = best_model.predict(X_test)
            test_r2 = float(r2_score(y_test, y_test_pred))
            report[model_name] = test_r2
            fitted_models[model_name] = best_model

        return report, fitted_models
    except Exception as e:
        raise CustomException(e, sys) from e
