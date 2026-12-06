from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.exception import CustomException
from src.pipeline.predict_pipeline import CustomData, PredictPipeline


def test_custom_data_dataframe_schema() -> None:
    record = CustomData(
        gender="female",
        race_ethnicity="group B",
        parental_level_of_education="bachelor's degree",
        lunch="standard",
        test_preparation_course="none",
        reading_score=72,
        writing_score=74,
    )
    df = record.get_data_as_data_frame()

    assert df.shape == (1, 7)
    expected_cols = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
    ]
    assert list(df.columns) == expected_cols
    assert pd.api.types.is_numeric_dtype(df["reading_score"])
    assert pd.api.types.is_numeric_dtype(df["writing_score"])


def test_predict_pipeline_end_to_end_on_test_rows(built_artifacts: Dict[str, Any]) -> None:
    test_df = pd.read_csv(built_artifacts["test_path"]).sample(n=10, random_state=42)
    features = test_df.drop(columns=["math_score"])

    pipeline = PredictPipeline(
        model_path=built_artifacts["model_path"],
        preprocessor_path=built_artifacts["preprocessor_path"],
    )
    preds = pipeline.predict(features)

    assert len(preds) == 10
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= -10.0) & (preds <= 110.0))

    clipped = np.clip(preds, 0.0, 100.0)
    assert np.all((clipped >= 0.0) & (clipped <= 100.0))


@pytest.mark.parametrize(
    ("reading", "writing"),
    [(0, 0), (100, 100), (0, 100), (100, 0)],
)
def test_predict_pipeline_extreme_valid_scores(
    built_artifacts: Dict[str, Any], reading: int, writing: int
) -> None:
    record = CustomData(
        gender="male",
        race_ethnicity="group C",
        parental_level_of_education="some college",
        lunch="standard",
        test_preparation_course="completed",
        reading_score=reading,
        writing_score=writing,
    )
    pipeline = PredictPipeline(
        model_path=built_artifacts["model_path"],
        preprocessor_path=built_artifacts["preprocessor_path"],
    )
    pred = pipeline.predict(record.get_data_as_data_frame())
    assert np.isfinite(pred[0])


def test_predict_pipeline_monotonic_sanity_and_unseen_category(
    built_artifacts: Dict[str, Any],
) -> None:
    pipeline = PredictPipeline(
        model_path=built_artifacts["model_path"],
        preprocessor_path=built_artifacts["preprocessor_path"],
    )

    low = CustomData(
        gender="female",
        race_ethnicity="group B",
        parental_level_of_education="high school",
        lunch="standard",
        test_preparation_course="none",
        reading_score=0,
        writing_score=0,
    ).get_data_as_data_frame()
    high = CustomData(
        gender="female",
        race_ethnicity="group B",
        parental_level_of_education="high school",
        lunch="standard",
        test_preparation_course="none",
        reading_score=100,
        writing_score=100,
    ).get_data_as_data_frame()
    assert float(pipeline.predict(high)[0]) > float(pipeline.predict(low)[0])

    unseen = CustomData(
        gender="female",
        race_ethnicity="group Z",
        parental_level_of_education="postdoc",
        lunch="standard",
        test_preparation_course="none",
        reading_score=75,
        writing_score=75,
    ).get_data_as_data_frame()
    unseen_pred = pipeline.predict(unseen)
    assert np.isfinite(unseen_pred[0])


def test_predict_pipeline_missing_artifacts_raises_custom_exception(tmp_path: Path) -> None:
    pipeline = PredictPipeline(
        model_path=str(tmp_path / "missing_model.pkl"),
        preprocessor_path=str(tmp_path / "missing_preprocessor.pkl"),
    )
    sample = CustomData(
        gender="female",
        race_ethnicity="group B",
        parental_level_of_education="bachelor's degree",
        lunch="standard",
        test_preparation_course="none",
        reading_score=72,
        writing_score=74,
    ).get_data_as_data_frame()

    with pytest.raises(CustomException):
        pipeline.predict(sample)
