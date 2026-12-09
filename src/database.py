import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Dict, List, Optional

import openpyxl
from openpyxl.styles import Font, PatternFill

from src.exception import CustomException
from src.logger import logging

DEFAULT_DB_PATH = os.path.join("artifacts", "predictions.db")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    gender TEXT NOT NULL,
    race_ethnicity TEXT NOT NULL,
    parental_level_of_education TEXT NOT NULL,
    lunch TEXT NOT NULL,
    test_preparation_course TEXT NOT NULL,
    reading_score REAL NOT NULL,
    writing_score REAL NOT NULL,
    raw_prediction REAL NOT NULL,
    predicted_math_score REAL NOT NULL
);
"""


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initialize the SQLite database and create the predictions table if missing."""
    try:
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with closing(_connect(db_path)) as conn:
            conn.execute(_CREATE_TABLE_SQL)
            conn.commit()
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def insert_prediction(
    db_path: str,
    features: Dict[str, Any],
    raw_prediction: float,
    predicted_math_score: float,
) -> Dict[str, Any]:
    """Persist a prediction record and return the stored dictionary."""
    try:
        init_db(db_path)
        created_at = datetime.now(timezone.utc).isoformat()
        with closing(_connect(db_path)) as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    created_at,
                    gender,
                    race_ethnicity,
                    parental_level_of_education,
                    lunch,
                    test_preparation_course,
                    reading_score,
                    writing_score,
                    raw_prediction,
                    predicted_math_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    str(features["gender"]),
                    str(features["race_ethnicity"]),
                    str(features["parental_level_of_education"]),
                    str(features["lunch"]),
                    str(features["test_preparation_course"]),
                    float(features["reading_score"]),
                    float(features["writing_score"]),
                    float(raw_prediction),
                    float(predicted_math_score),
                ),
            )
            conn.commit()
            record_id = int(cursor.lastrowid)
        logging.info("Saved prediction id=%d to %s", record_id, db_path)
        return {
            "id": record_id,
            "created_at": created_at,
            "gender": str(features["gender"]),
            "race_ethnicity": str(features["race_ethnicity"]),
            "parental_level_of_education": str(features["parental_level_of_education"]),
            "lunch": str(features["lunch"]),
            "test_preparation_course": str(features["test_preparation_course"]),
            "reading_score": float(features["reading_score"]),
            "writing_score": float(features["writing_score"]),
            "raw_prediction": float(raw_prediction),
            "predicted_math_score": float(predicted_math_score),
        }
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def list_predictions(db_path: str = DEFAULT_DB_PATH, limit: int = 20) -> List[Dict[str, Any]]:
    """Return stored predictions from SQLite in ascending ID order."""
    try:
        init_db(db_path)
        with closing(_connect(db_path)) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, gender, race_ethnicity, parental_level_of_education,
                       lunch, test_preparation_course, reading_score, writing_score,
                       raw_prediction, predicted_math_score
                FROM predictions
                ORDER BY id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def get_prediction_by_id(
    db_path: str, prediction_id: int
) -> Optional[Dict[str, Any]]:
    """Fetch a single stored prediction by primary key, or None if absent."""
    try:
        init_db(db_path)
        with closing(_connect(db_path)) as conn:
            row = conn.execute(
                """
                SELECT id, created_at, gender, race_ethnicity, parental_level_of_education,
                       lunch, test_preparation_course, reading_score, writing_score,
                       raw_prediction, predicted_math_score
                FROM predictions
                WHERE id = ?
                """,
                (prediction_id,),
            ).fetchone()
        return dict(row) if row is not None else None
    except Exception as exc:
        raise CustomException(exc, sys) from exc


def build_predictions_excel_bytes(db_path: str = DEFAULT_DB_PATH, limit: int = 1000) -> bytes:
    """Export stored predictions as a formatted Excel (.xlsx) workbook in memory."""
    try:
        rows = list_predictions(db_path=db_path, limit=limit)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Predictions"

        headers = [
            "ID",
            "Created At (UTC)",
            "Gender",
            "Race/Ethnicity",
            "Parental Education",
            "Lunch",
            "Test Prep",
            "Reading Score",
            "Writing Score",
            "Raw Prediction",
            "Predicted Math Score",
        ]
        keys = [
            "id",
            "created_at",
            "gender",
            "race_ethnicity",
            "parental_level_of_education",
            "lunch",
            "test_preparation_course",
            "reading_score",
            "writing_score",
            "raw_prediction",
            "predicted_math_score",
        ]

        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="212529", end_color="212529", fill_type="solid")
        ws.append(headers)
        for cell in ws[1]:
            cell.font = header_font
            cell.fill = header_fill

        for row in rows:
            ws.append([row[k] for k in keys])

        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = max(max_len + 4, 12)

        buf = BytesIO()
        wb.save(buf)
        return buf.getvalue()
    except Exception as exc:
        raise CustomException(exc, sys) from exc
