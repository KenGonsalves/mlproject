import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


class TrainPipeline:
    """Orchestrates data ingestion, transformation, and model training."""

    def run(self) -> float:
        """Execute the full training pipeline and return the best test R2 score."""
        try:
            logging.info("Starting training pipeline")
            train_data_path, test_data_path = DataIngestion().initiate_data_ingestion()
            train_arr, test_arr, _ = DataTransformation().initiate_data_transformation(
                train_data_path, test_data_path
            )
            r2 = ModelTrainer().initiate_model_trainer(train_arr, test_arr)
            logging.info("Training pipeline finished with test R2=%.4f", r2)
            return r2
        except Exception as e:
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    score = TrainPipeline().run()
    print(f"Training complete. Best test R2 score: {score:.4f}")
