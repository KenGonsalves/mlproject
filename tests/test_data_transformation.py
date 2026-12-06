from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.components.data_transformation import (
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    add_engineered_features,
)
from src.utils import load_object


def test_add_engineered_features_exact_formula_and_edges() -> None:
    df = pd.DataFrame(
        {
            "reading_score": [0, 100, 50, 72],
            "writing_score": [100, 0, 50, 80],
        }
    )
    out = add_engineered_features(df)

    assert np.allclose(out["reading_writing_avg"], [50.0, 50.0, 50.0, 76.0])
    # reading_writing_diff = reading_score - writing_score
    assert np.allclose(out["reading_writing_diff"], [-100.0, 100.0, 0.0, -8.0])


def test_transformation_arrays_and_saved_preprocessor(built_artifacts: Dict[str, Any]) -> None:
    train_arr = built_artifacts["train_arr"]
    test_arr = built_artifacts["test_arr"]
    preprocessor_path = Path(built_artifacts["preprocessor_path"])

    assert train_arr.shape[0] == 800
    assert test_arr.shape[0] == 200
    assert train_arr.shape[1] == test_arr.shape[1]

    assert not np.isnan(train_arr).any()
    assert not np.isinf(train_arr).any()
    assert not np.isnan(test_arr).any()
    assert not np.isinf(test_arr).any()

    # Target math_score sits in the final column.
    test_df = pd.read_csv(built_artifacts["test_path"])
    assert np.allclose(test_arr[:, -1], test_df["math_score"].to_numpy())

    assert preprocessor_path.is_file()
    preprocessor = load_object(str(preprocessor_path))
    feature_names = list(preprocessor.named_steps["column_transformer"].get_feature_names_out())
    for col in NUMERICAL_COLUMNS:
        assert f"num_pipeline__{col}" in feature_names


def test_unseen_categories_produce_zero_onehot_block(built_artifacts: Dict[str, Any]) -> None:
    preprocessor = load_object(built_artifacts["preprocessor_path"])
    known_row = pd.DataFrame(
        [
            {
                "gender": "female",
                "race_ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": 72,
                "writing_score": 74,
            }
        ]
    )
    unseen_row = known_row.copy()
    unseen_row.loc[0, "race_ethnicity"] = "group Z"
    unseen_row.loc[0, "parental_level_of_education"] = "postdoc"

    known_out = preprocessor.transform(known_row)
    unseen_out = preprocessor.transform(unseen_row)

    assert unseen_out.shape == known_out.shape
    assert not np.isnan(unseen_out).any()

    # Locate the one-hot block for race_ethnicity and parental_level_of_education and verify all zeros.
    col_tf = preprocessor.named_steps["column_transformer"]
    feature_names = list(col_tf.get_feature_names_out())
    ohe = col_tf.named_transformers_["cat_pipeline"].named_steps["one_hot_encoder"]
    cat_sizes = [len(cats) for cats in ohe.categories_]

    num_count = len(NUMERICAL_COLUMNS)

    offsets = {}
    cursor = num_count
    for name, size in zip(CATEGORICAL_COLUMNS, cat_sizes):
        offsets[name] = (cursor, cursor + size)
        cursor += size

    assert len(feature_names) == cursor
    r_start, r_end = offsets["race_ethnicity"]
    e_start, e_end = offsets["parental_level_of_education"]
    assert np.allclose(unseen_out[0, r_start:r_end], 0.0)
    assert np.allclose(unseen_out[0, e_start:e_end], 0.0)
