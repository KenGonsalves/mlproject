import os
import sys
from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    """File paths for raw, train, and test datasets."""

    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    raw_data_path: str = os.path.join("artifacts", "data.csv")
    source_data_path: str = os.path.join("notebook", "data", "stud.csv")


class DataIngestion:
    """Ingests the source dataset and splits it into train and test CSV files."""

    def __init__(self, config: DataIngestionConfig | None = None) -> None:
        self.ingestion_config = config or DataIngestionConfig()

    def initiate_data_ingestion(self) -> Tuple[str, str]:
        """Read source CSV, write raw/train/test splits, and return train/test paths."""
        logging.info("Entered data ingestion component")
        try:
            df = pd.read_csv(self.ingestion_config.source_data_path)
            logging.info("Loaded dataset from %s with shape %s", self.ingestion_config.source_data_path, df.shape)

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Splitting dataset into train and test sets")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info("Data ingestion completed")
            return self.ingestion_config.train_data_path, self.ingestion_config.test_data_path
        except Exception as e:
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(
        train_data, test_data
    )
    print(
        f"Ingestion & transformation complete: train={train_arr.shape}, test={test_arr.shape}, preprocessor={preprocessor_path}"
    )
