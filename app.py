import math
import os
import sys
from io import BytesIO
from typing import Any, Dict, Mapping, Tuple

from flask import Flask, jsonify, render_template, request, send_file

from src.database import (
    DEFAULT_DB_PATH,
    build_predictions_excel_bytes,
    get_prediction_by_id,
    insert_prediction,
    list_predictions,
)
from src.exception import CustomException
from src.logger import logging
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

ALLOWED_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "gender": ("female", "male"),
    "race_ethnicity": ("group A", "group B", "group C", "group D", "group E"),
    "parental_level_of_education": (
        "associate's degree",
        "bachelor's degree",
        "high school",
        "master's degree",
        "some college",
        "some high school",
    ),
    "lunch": ("free/reduced", "standard"),
    "test_preparation_course": ("completed", "none"),
}

SCORE_FIELDS: Tuple[str, ...] = ("reading_score", "writing_score")
ALL_FIELDS: Tuple[str, ...] = tuple(ALLOWED_CATEGORIES.keys()) + SCORE_FIELDS

app = Flask(__name__)


def _get_db_path() -> str:
    """Resolve the active SQLite database path from app config or environment."""
    return str(app.config.get("DATABASE_PATH") or os.environ.get("DATABASE_PATH") or DEFAULT_DB_PATH)


def _parse_score(raw_value: Any, field_name: str) -> float:
    """Parse and validate a finite score within [0, 100]."""
    if raw_value is None or raw_value == "" or isinstance(raw_value, bool):
        raise ValueError(f"Missing required field: {field_name}.")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc
    if not math.isfinite(value) or value < 0.0 or value > 100.0:
        raise ValueError(f"{field_name} must be a finite number between 0 and 100.")
    return value


def _validate_payload(payload: Mapping[str, Any]) -> Tuple[CustomData | None, Dict[str, str], str | None]:
    """Validate form or JSON fields and build CustomData on success."""
    form_data: Dict[str, str] = {}
    for field in ALL_FIELDS:
        raw = payload.get(field)
        form_data[field] = "" if raw is None else str(raw).strip()

    for field, allowed_values in ALLOWED_CATEGORIES.items():
        val = form_data[field]
        if not val:
            return None, form_data, f"Missing required field: {field}."
        if val not in allowed_values:
            return None, form_data, f"Invalid choice for {field}."

    try:
        reading_score = _parse_score(payload.get("reading_score"), "reading_score")
        writing_score = _parse_score(payload.get("writing_score"), "writing_score")
    except ValueError as exc:
        return None, form_data, str(exc)

    custom_data = CustomData(
        gender=form_data["gender"],
        race_ethnicity=form_data["race_ethnicity"],
        parental_level_of_education=form_data["parental_level_of_education"],
        lunch=form_data["lunch"],
        test_preparation_course=form_data["test_preparation_course"],
        reading_score=reading_score,  # type: ignore[arg-type]
        writing_score=writing_score,  # type: ignore[arg-type]
    )
    return custom_data, form_data, None


def _run_and_persist_prediction(custom_data: CustomData) -> Dict[str, Any]:
    """Run PredictPipeline lazily and persist the prediction in SQLite."""
    pred_df = custom_data.get_data_as_data_frame()
    # Load artifacts lazily inside the request so importing app never fails if artifacts are absent.
    pipeline = PredictPipeline(
        model_path=app.config.get("MODEL_PATH", os.path.join("artifacts", "model.pkl")),
        preprocessor_path=app.config.get(
            "PREPROCESSOR_PATH", os.path.join("artifacts", "preprocessor.pkl")
        ),
    )
    raw_pred = float(pipeline.predict(pred_df)[0])
    # Linear SVR can extrapolate slightly outside [0, 100] on extreme score combinations;
    # clip predictions to valid exam score bounds before storing and displaying.
    clipped_pred = round(max(0.0, min(100.0, raw_pred)), 1)
    return insert_prediction(
        db_path=_get_db_path(),
        features={
            "gender": custom_data.gender,
            "race_ethnicity": custom_data.race_ethnicity,
            "parental_level_of_education": custom_data.parental_level_of_education,
            "lunch": custom_data.lunch,
            "test_preparation_course": custom_data.test_preparation_course,
            "reading_score": custom_data.reading_score,
            "writing_score": custom_data.writing_score,
        },
        raw_prediction=raw_pred,
        predicted_math_score=clipped_pred,
    )


def _safe_recent_predictions(limit: int = 5) -> list[Dict[str, Any]]:
    """Fetch recent predictions for UI display without failing if DB is empty/unavailable."""
    try:
        return list_predictions(db_path=_get_db_path(), limit=limit)
    except Exception:
        return []


@app.route("/", methods=["GET"])
def index():
    """Render the landing page linking to the prediction form."""
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    """Render the prediction form on GET and validate/score/persist submissions on POST."""
    if request.method == "GET":
        return render_template(
            "home.html",
            categories=ALLOWED_CATEGORIES,
            form_data={},
            results=None,
            error=None,
            recent_predictions=_safe_recent_predictions(),
        )

    custom_data, form_data, validation_error = _validate_payload(request.form)
    if validation_error is not None or custom_data is None:
        return (
            render_template(
                "home.html",
                categories=ALLOWED_CATEGORIES,
                form_data=form_data,
                results=None,
                error=validation_error,
                recent_predictions=_safe_recent_predictions(),
            ),
            400,
        )

    try:
        stored = _run_and_persist_prediction(custom_data)
        results = f"{stored['predicted_math_score']:.1f}"
        return render_template(
            "home.html",
            categories=ALLOWED_CATEGORIES,
            form_data=form_data,
            results=results,
            error=None,
            recent_predictions=_safe_recent_predictions(),
        )
    except Exception as exc:
        custom_exc = CustomException(exc, sys)
        logging.error("Prediction request failed: %s", custom_exc)
        return (
            render_template(
                "home.html",
                categories=ALLOWED_CATEGORIES,
                form_data=form_data,
                results=None,
                error="Unable to generate a prediction right now. Please try again later.",
                recent_predictions=_safe_recent_predictions(),
            ),
            500,
        )


@app.route("/predictions", methods=["GET"])
def predictions_page():
    """Render an HTML table of stored predictions from the SQLite database."""
    limit = 100
    return render_template(
        "predictions.html",
        predictions=_safe_recent_predictions(limit=limit),
        limit=limit,
    )


@app.route("/api/health", methods=["GET"])
def api_health():
    """Health check endpoint returning JSON status."""
    return jsonify({"status": "ok"}), 200


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint that validates input, predicts math_score, and logs to SQLite."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    custom_data, _, validation_error = _validate_payload(payload)
    if validation_error is not None or custom_data is None:
        return jsonify({"error": validation_error}), 400

    try:
        stored = _run_and_persist_prediction(custom_data)
        return jsonify(stored), 201
    except Exception as exc:
        custom_exc = CustomException(exc, sys)
        logging.error("API prediction request failed: %s", custom_exc)
        return jsonify({"error": "Unable to generate a prediction right now."}), 500


@app.route("/api/predictions", methods=["GET"])
def api_list_predictions():
    """Return recent stored predictions from the SQLite database."""
    raw_limit = request.args.get("limit", "20")
    try:
        limit = int(raw_limit)
    except ValueError:
        return jsonify({"error": "limit must be an integer between 1 and 100."}), 400
    if limit < 1 or limit > 100:
        return jsonify({"error": "limit must be an integer between 1 and 100."}), 400

    try:
        rows = list_predictions(db_path=_get_db_path(), limit=limit)
        return jsonify({"count": len(rows), "predictions": rows}), 200
    except Exception as exc:
        custom_exc = CustomException(exc, sys)
        logging.error("Failed to fetch predictions: %s", custom_exc)
        return jsonify({"error": "Unable to fetch predictions right now."}), 500


@app.route("/api/predictions/export", methods=["GET"])
def api_export_predictions_excel():
    """Download stored predictions as an Excel (.xlsx) spreadsheet."""
    try:
        xlsx_bytes = build_predictions_excel_bytes(db_path=_get_db_path())
        return send_file(
            BytesIO(xlsx_bytes),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name="predictions.xlsx",
        )
    except Exception as exc:
        custom_exc = CustomException(exc, sys)
        logging.error("Failed to export predictions Excel: %s", custom_exc)
        return jsonify({"error": "Unable to export predictions right now."}), 500


@app.route("/api/predictions/<int:prediction_id>", methods=["GET"])
def api_get_prediction(prediction_id: int):
    """Return a single stored prediction by ID."""
    try:
        record = get_prediction_by_id(db_path=_get_db_path(), prediction_id=prediction_id)
        if record is None:
            return jsonify({"error": "Prediction not found."}), 404
        return jsonify(record), 200
    except Exception as exc:
        custom_exc = CustomException(exc, sys)
        logging.error("Failed to fetch prediction id=%s: %s", prediction_id, custom_exc)
        return jsonify({"error": "Unable to fetch prediction right now."}), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
