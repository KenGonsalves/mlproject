import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

TARGET_COLUMN = "math_score"

NUMERICAL_COLUMNS: List[str] = [
    "reading_score",
    "writing_score",
    "reading_writing_avg",
    "reading_writing_diff",
]

CATEGORICAL_COLUMNS: List[str] = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
]


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create reading/writing aggregate and difference features."""
    df = frame.copy()
    df["reading_writing_avg"] = (df["reading_score"] + df["writing_score"]) / 2.0
    df["reading_writing_diff"] = df["reading_score"] - df["writing_score"]
    return df


@dataclass
class DataTransformationConfig:
    """Path where the fitted preprocessing pipeline is saved."""

    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    """Builds and applies the leak-free preprocessing and feature pipeline."""

    def __init__(self, config: DataTransformationConfig | None = None) -> None:
        self.data_transformation_config = config or DataTransformationConfig()

    def get_data_transformer_object(self) -> Pipeline:
        """Construct the full feature engineering and column transformation pipeline."""
        try:
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )

            column_transformer = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, NUMERICAL_COLUMNS),
                    ("cat_pipeline", cat_pipeline, CATEGORICAL_COLUMNS),
                ]
            )

            return Pipeline(
                steps=[
                    ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
                    ("column_transformer", column_transformer),
                ]
            )
        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Fit preprocessor on train split, transform train/test splits, and save artifact."""
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train (%s) and test (%s) data", train_df.shape, test_df.shape)

            preprocessing_obj = self.get_data_transformer_object()

            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN])
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN])
            target_feature_test_df = test_df[TARGET_COLUMN]

            logging.info("Fitting preprocessing object on training data only")
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, np.asarray(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.asarray(target_feature_test_df)]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj,
            )
            logging.info("Saved preprocessing object to %s", self.data_transformation_config.preprocessor_obj_file_path)

            return train_arr, test_arr, self.data_transformation_config.preprocessor_obj_file_path
        except Exception as e:
            raise CustomException(e, sys) from e
