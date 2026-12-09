from io import BytesIO
from pathlib import Path
from typing import Any, Dict

import numpy as np
import openpyxl
import pytest

from src.database import get_prediction_by_id, init_db, insert_prediction, list_predictions
from src.pipeline.predict_pipeline import PredictPipeline

VALID_JSON: Dict[str, Any] = {
    "gender": "female",
    "race_ethnicity": "group B",
    "parental_level_of_education": "bachelor's degree",
    "lunch": "standard",
    "test_preparation_course": "none",
    "reading_score": 72,
    "writing_score": 74,
}


def test_database_round_trip(tmp_path: Path) -> None:
    db_path = str(tmp_path / "nested" / "predictions.db")
    init_db(db_path)

    saved = insert_prediction(
        db_path=db_path,
        features=VALID_JSON,
        raw_prediction=65.64,
        predicted_math_score=65.6,
    )
    assert saved["id"] == 1
    assert saved["predicted_math_score"] == 65.6

    rows = list_predictions(db_path=db_path, limit=10)
    assert len(rows) == 1
    assert rows[0]["gender"] == "female"

    insert_prediction(
        db_path=db_path,
        features=VALID_JSON,
        raw_prediction=66.0,
        predicted_math_score=66.0,
    )
    ordered = list_predictions(db_path=db_path, limit=10)
    assert [row["id"] for row in ordered] == [1, 2]

    fetched = get_prediction_by_id(db_path=db_path, prediction_id=1)
    assert fetched is not None
    assert fetched["reading_score"] == 72.0
    assert get_prediction_by_id(db_path=db_path, prediction_id=999) is None


def test_predictions_html_page_displays_saved_rows(client) -> None:
    empty_resp = client.get("/predictions")
    assert empty_resp.status_code == 200
    assert b"No predictions saved yet." in empty_resp.data

    client.post("/api/predict", json=VALID_JSON)
    filled_resp = client.get("/predictions")
    assert filled_resp.status_code == 200
    assert b"bachelor&#39;s degree" in filled_resp.data or b"bachelor's degree" in filled_resp.data


def test_api_health(client) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_api_predict_persists_and_retrieves(client) -> None:
    post_resp = client.post("/api/predict", json=VALID_JSON)
    assert post_resp.status_code == 201
    created = post_resp.get_json()
    assert created["id"] == 1
    assert 0.0 <= created["predicted_math_score"] <= 100.0
    assert created["gender"] == "female"

    list_resp = client.get("/api/predictions")
    assert list_resp.status_code == 200
    listed = list_resp.get_json()
    assert listed["count"] == 1
    assert listed["predictions"][0]["id"] == 1

    get_resp = client.get("/api/predictions/1")
    assert get_resp.status_code == 200
    assert get_resp.get_json()["id"] == 1

    missing_resp = client.get("/api/predictions/999")
    assert missing_resp.status_code == 404


def test_form_post_also_persists_to_database(client) -> None:
    payload = {k: str(v) for k, v in VALID_JSON.items()}
    resp = client.post("/predictdata", data=payload)
    assert resp.status_code == 200
    assert b"Recent Predictions" in resp.data

    list_resp = client.get("/api/predictions")
    assert list_resp.status_code == 200
    assert list_resp.get_json()["count"] == 1


@pytest.mark.parametrize(
    "bad_body",
    [
        None,
        {},
        {k: v for k, v in VALID_JSON.items() if k != "gender"},
        {**VALID_JSON, "reading_score": "bad"},
        {**VALID_JSON, "reading_score": 150},
        {**VALID_JSON, "writing_score": True},
        {**VALID_JSON, "race_ethnicity": "group Z"},
    ],
)
def test_api_predict_invalid_json_returns_400(client, bad_body: Any) -> None:
    if bad_body is None:
        resp = client.post("/api/predict", data="not-json", content_type="text/plain")
    else:
        resp = client.post("/api/predict", json=bad_body)
    assert resp.status_code == 400
    assert "error" in resp.get_json()


@pytest.mark.parametrize("bad_limit", ["abc", "0", "-5", "101"])
def test_api_predictions_invalid_limit_returns_400(client, bad_limit: str) -> None:
    resp = client.get(f"/api/predictions?limit={bad_limit}")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_api_predict_pipeline_failure_returns_500_without_traceback(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(self, features):
        raise RuntimeError("secret/internal/path error")

    monkeypatch.setattr(PredictPipeline, "predict", _boom)
    resp = client.post("/api/predict", json=VALID_JSON)
    assert resp.status_code == 500
    body = resp.get_json()
    assert body == {"error": "Unable to generate a prediction right now."}


def test_api_predict_clips_extreme_stubbed_score(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(PredictPipeline, "predict", lambda self, df: np.array([104.7]))
    resp = client.post("/api/predict", json=VALID_JSON)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["raw_prediction"] == pytest.approx(104.7)
    assert data["predicted_math_score"] == 100.0


def test_api_export_predictions_excel(client) -> None:
    client.post("/api/predict", json=VALID_JSON)
    resp = client.get("/api/predictions/export")
    assert resp.status_code == 200
    assert (
        resp.mimetype == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    wb = openpyxl.load_workbook(BytesIO(resp.data))
    ws = wb["Predictions"]
    rows = list(ws.iter_rows(values_only=True))
    assert len(rows) == 2
    assert rows[0][0] == "ID"
    assert rows[1][0] == 1
    assert rows[1][2] == "female"
