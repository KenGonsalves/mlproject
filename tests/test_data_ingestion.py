import hashlib
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.components.data_ingestion import DataIngestion, DataIngestionConfig


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_ingestion_creates_expected_files_and_splits(
    built_artifacts: Dict[str, Any], raw_df: pd.DataFrame
) -> None:
    raw_path = Path(built_artifacts["raw_path"])
    train_path = Path(built_artifacts["train_path"])
    test_path = Path(built_artifacts["test_path"])

    assert raw_path.exists()
    assert train_path.exists()
    assert test_path.exists()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert len(train_df) == 800
    assert len(test_df) == 200
    assert len(train_df) + len(test_df) == len(raw_df)

    assert list(train_df.columns) == list(raw_df.columns)
    assert list(test_df.columns) == list(raw_df.columns)
    assert "math_score" in train_df.columns
    assert not train_df.isnull().any().any()
    assert not test_df.isnull().any().any()

    # Combined split rows must match the source dataset as a multiset (no duplication/leakage).
    combined_sorted = (
        pd.concat([train_df, test_df], ignore_index=True)
        .sort_values(by=list(raw_df.columns))
        .reset_index(drop=True)
    )
    raw_sorted = raw_df.sort_values(by=list(raw_df.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_sorted, raw_sorted)


def test_ingestion_is_deterministic(tmp_path: Path) -> None:
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    cfg1 = DataIngestionConfig(
        train_data_path=str(run1_dir / "train.csv"),
        test_data_path=str(run1_dir / "test.csv"),
        raw_data_path=str(run1_dir / "data.csv"),
    )
    cfg2 = DataIngestionConfig(
        train_data_path=str(run2_dir / "train.csv"),
        test_data_path=str(run2_dir / "test.csv"),
        raw_data_path=str(run2_dir / "data.csv"),
    )

    train1, test1 = DataIngestion(config=cfg1).initiate_data_ingestion()
    train2, test2 = DataIngestion(config=cfg2).initiate_data_ingestion()

    assert Path(train1).is_file() and Path(test1).is_file()
    assert _sha256(train1) == _sha256(train2)
    assert _sha256(test1) == _sha256(test2)
