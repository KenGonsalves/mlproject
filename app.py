import math
import os
import sys
from typing import Dict, Tuple

from flask import Flask, render_template, request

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


def _parse_score(raw_value: str, field_name: str) -> float:
    """Parse and validate a finite score within [0, 100]."""
    if not raw_value:
        raise ValueError(f"Missing required field: {field_name}.")
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc
    if not math.isfinite(value) or value < 0.0 or value > 100.0:
        raise ValueError(f"{field_name} must be a finite number between 0 and 100.")
    return value


def _validate_form(form: Dict[str, str]) -> Tuple[CustomData | None, Dict[str, str], str | None]:
    """Validate submitted form fields and build CustomData on success."""
    form_data: Dict[str, str] = {field: form.get(field, "").strip() for field in ALL_FIELDS}

    for field, allowed_values in ALLOWED_CATEGORIES.items():
        val = form_data[field]
        if not val:
            return None, form_data, f"Missing required field: {field}."
        if val not in allowed_values:
            return None, form_data, f"Invalid choice for {field}."

    try:
        reading_score = _parse_score(form_data["reading_score"], "reading_score")
        writing_score = _parse_score(form_data["writing_score"], "writing_score")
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


@app.route("/", methods=["GET"])
def index():
    """Render the landing page linking to the prediction form."""
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    """Render the prediction form on GET and validate/score submissions on POST."""
    if request.method == "GET":
        return render_template(
            "home.html",
            categories=ALLOWED_CATEGORIES,
            form_data={},
            results=None,
            error=None,
        )

    custom_data, form_data, validation_error = _validate_form(request.form)
    if validation_error is not None or custom_data is None:
        return (
            render_template(
                "home.html",
                categories=ALLOWED_CATEGORIES,
                form_data=form_data,
                results=None,
                error=validation_error,
            ),
            400,
        )

    try:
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
        # clip predictions to valid exam score bounds before displaying.
        clipped_pred = max(0.0, min(100.0, raw_pred))
        results = f"{clipped_pred:.1f}"
        return render_template(
            "home.html",
            categories=ALLOWED_CATEGORIES,
            form_data=form_data,
            results=results,
            error=None,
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
            ),
            500,
        )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
