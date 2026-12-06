import re
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from app import ALL_FIELDS, ALLOWED_CATEGORIES
from src.pipeline.predict_pipeline import PredictPipeline

VALID_PAYLOAD: Dict[str, str] = {
    "gender": "female",
    "race_ethnicity": "group B",
    "parental_level_of_education": "bachelor's degree",
    "lunch": "standard",
    "test_preparation_course": "none",
    "reading_score": "72",
    "writing_score": "74",
}


def test_allowed_categories_match_training_data(raw_df: pd.DataFrame) -> None:
    for col, allowed in ALLOWED_CATEGORIES.items():
        assert sorted(allowed) == sorted(raw_df[col].unique().tolist())


def test_index_route(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"/predictdata" in resp.data


def test_predictdata_get_contains_all_fields(client) -> None:
    resp = client.get("/predictdata")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    for field in ALL_FIELDS:
        assert f'name="{field}"' in html


def test_predictdata_valid_post_stubbed(client, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PredictPipeline, "predict", lambda self, df: np.array([68.42]))
    resp = client.post("/predictdata", data=VALID_PAYLOAD)
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Predicted math score:" in html
    assert "68.4" in html


def test_predictdata_valid_post_real_artifacts(client) -> None:
    resp = client.post("/predictdata", data=VALID_PAYLOAD)
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    match = re.search(r"Predicted math score:</strong>\s*([0-9]+(?:\.[0-9]+)?)", html)
    assert match is not None
    score = float(match.group(1))
    assert 0.0 <= score <= 100.0


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {k: v for k, v in VALID_PAYLOAD.items() if k != "gender"},
        {**VALID_PAYLOAD, "reading_score": "abc"},
        {**VALID_PAYLOAD, "reading_score": "-1"},
        {**VALID_PAYLOAD, "reading_score": "150"},
        {**VALID_PAYLOAD, "writing_score": "nan"},
        {**VALID_PAYLOAD, "writing_score": "inf"},
        {**VALID_PAYLOAD, "race_ethnicity": "group Z"},
    ],
)
def test_predictdata_invalid_inputs_return_400_and_preserve_form(
    client, bad_payload: Dict[str, str]
) -> None:
    resp = client.post("/predictdata", data=bad_payload)
    assert resp.status_code == 400
    html = resp.data.decode("utf-8")
    assert "alert-danger" in html
    if "reading_score" in bad_payload:
        assert f'value="{bad_payload["reading_score"]}"' in html


def test_unknown_route_404_and_wrong_method_405(client) -> None:
    assert client.get("/does-not-exist").status_code == 404
    assert client.put("/predictdata").status_code == 405


def test_predict_pipeline_failure_returns_graceful_500(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(self, features):
        raise RuntimeError("sensitive/internal/path failure")

    monkeypatch.setattr(PredictPipeline, "predict", _boom)
    resp = client.post("/predictdata", data=VALID_PAYLOAD)
    assert resp.status_code == 500
    html = resp.data.decode("utf-8")
    assert "Unable to generate a prediction right now." in html
    assert "Traceback" not in html
    assert "sensitive/internal/path" not in html
