import os
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest

from app import app as flask_app
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """Load the source Student Performance dataset."""
    return pd.read_csv(os.path.join("notebook", "data", "stud.csv"))


@pytest.fixture(scope="session")
def built_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Run ingestion, transformation, and training once inside an isolated temp directory."""
    art_dir: Path = tmp_path_factory.mktemp("artifacts")

    ingestion_cfg = DataIngestionConfig(
        train_data_path=str(art_dir / "train.csv"),
        test_data_path=str(art_dir / "test.csv"),
        raw_data_path=str(art_dir / "data.csv"),
    )
    train_path, test_path = DataIngestion(config=ingestion_cfg).initiate_data_ingestion()

    transform_cfg = DataTransformationConfig(
        preprocessor_obj_file_path=str(art_dir / "preprocessor.pkl")
    )
    train_arr, test_arr, preprocessor_path = DataTransformation(
        config=transform_cfg
    ).initiate_data_transformation(train_path, test_path)

    trainer_cfg = ModelTrainerConfig(trained_model_file_path=str(art_dir / "model.pkl"))
    test_r2 = ModelTrainer(config=trainer_cfg).initiate_model_trainer(train_arr, test_arr)

    return {
        "dir": art_dir,
        "raw_path": str(art_dir / "data.csv"),
        "train_path": train_path,
        "test_path": test_path,
        "preprocessor_path": preprocessor_path,
        "model_path": str(art_dir / "model.pkl"),
        "train_arr": train_arr,
        "test_arr": test_arr,
        "test_r2": test_r2,
    }


@pytest.fixture()
def client(built_artifacts: Dict[str, Any], tmp_path: Path):
    """Provide a Flask test client wired to isolated session artifacts and temp SQLite DB."""
    flask_app.config["TESTING"] = True
    flask_app.config["MODEL_PATH"] = built_artifacts["model_path"]
    flask_app.config["PREPROCESSOR_PATH"] = built_artifacts["preprocessor_path"]
    flask_app.config["DATABASE_PATH"] = str(tmp_path / "predictions.db")
    with flask_app.test_client() as test_client:
        yield test_client
