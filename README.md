# Student Exam Performance Indicator

[![CI](https://github.com/KenGonsalves/mlproject/actions/workflows/ci.yml/badge.svg)](https://github.com/KenGonsalves/mlproject/actions/workflows/ci.yml)

End-to-end machine learning web application and modular training pipeline that predicts a student's mathematics exam score (`math_score`) from demographic background, test preparation status, and reading and writing scores.

## Project Structure

```text
mlproject/
├── app.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── setup.py
├── artifacts/
│   └── .gitkeep
├── notebook/
│   ├── 1 . EDA STUDENT PERFORMANCE .ipynb
│   ├── 2. MODEL TRAINING.ipynb
│   └── data/
│       └── stud.csv
├── src/
│   ├── database.py
│   ├── exception.py
│   ├── logger.py
│   ├── utils.py
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   └── pipeline/
│       ├── predict_pipeline.py
│       └── train_pipeline.py
├── templates/
│   ├── base.html
│   ├── home.html
│   └── index.html
└── tests/
    ├── conftest.py
    ├── test_api_db.py
    ├── test_app.py
    ├── test_data_ingestion.py
    ├── test_data_transformation.py
    └── test_predict_pipeline.py
```

## Setup

Built and verified with **Python 3.14.2**.

```zsh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

For development (tests and linting):

```zsh
pip install -r requirements-dev.txt
```

## Train the Pipeline

Run the full modular pipeline (ingestion -> transformation -> tuning -> model export to `artifacts/`):

```zsh
python -m src.pipeline.train_pipeline
```

You can also run ingestion + transformation standalone:

```zsh
python src/components/data_ingestion.py
```

## Run the Web App

Start the Flask server (make sure `artifacts/model.pkl` and `artifacts/preprocessor.pkl` exist first by running `python -m src.pipeline.train_pipeline`):

```zsh
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) (or `/predictdata` directly).

| Form Field | Type / Widget | Allowed Values / Range |
|---|---|---|
| `gender` | `<select>` | `female`, `male` |
| `race_ethnicity` | `<select>` | `group A`, `group B`, `group C`, `group D`, `group E` |
| `parental_level_of_education` | `<select>` | `associate's degree`, `bachelor's degree`, `high school`, `master's degree`, `some college`, `some high school` |
| `lunch` | `<select>` | `free/reduced`, `standard` |
| `test_preparation_course` | `<select>` | `completed`, `none` |
| `reading_score` | `<input type="number">` | Finite number in `[0, 100]` |
| `writing_score` | `<input type="number">` | Finite number in `[0, 100]` |

### JSON API & SQLite Persistence

Predictions from both `/predictdata` and `/api/predict` are stored in SQLite (`artifacts/predictions.db` by default, override via `DATABASE_PATH`).

- `GET /api/health` — returns `{"status": "ok"}`
- `POST /api/predict` — scores a JSON payload with the 7 input fields, saves the record, and returns HTTP `201` JSON
- `GET /api/predictions?limit=20` — lists recent stored predictions (`1 <= limit <= 100`)
- `GET /api/predictions/<id>` — fetches one stored prediction by ID (`404` if missing)

## Predict from Python

```python
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

sample = CustomData(
    gender="female",
    race_ethnicity="group B",
    parental_level_of_education="bachelor's degree",
    lunch="standard",
    test_preparation_course="none",
    reading_score=72,
    writing_score=74,
)
df = sample.get_data_as_data_frame()
predicted_math_score = PredictPipeline().predict(df)[0]
print(f"Predicted math score: {predicted_math_score:.1f}")
```

## Tests & Linting

Run the full test suite with coverage:

```zsh
pytest -q --cov=src --cov=app
```

Run a quick subset (excluding full pipeline tests if desired) or lint:

```zsh
pytest -q tests/test_app.py
ruff check .
```

## Model Results

Evaluated on the `800 / 200` train/test split (`random_state=42`) of `notebook/data/stud.csv` (1,000 rows, 8 original columns) using 5-fold CV hyperparameter search (`GridSearchCV` / `RandomizedSearchCV`, `scoring="r2"`):

| Model | Test $R^2$ | Test RMSE | Test MAE | Best Tuned Parameters |
|---|---:|---:|---:|---|
| **SVR** | **0.8828** | **5.3415** | **4.2041** | `{'kernel': 'linear', 'C': 5.0, 'epsilon': 1.0}` |
| Lasso | 0.8807 | 5.3873 | 4.2080 | `{'alpha': 0.0123}` |
| ElasticNet | 0.8806 | 5.3901 | 4.2104 | `{'alpha': 0.01, 'l1_ratio': 0.8}` |
| Linear Regression | 0.8804 | 5.3940 | 4.2148 | `{}` |
| Ridge | 0.8804 | 5.3944 | 4.2146 | `{'alpha': 1.9307}` |
| CatBoost | 0.8694 | 5.6371 | 4.3517 | `{'iterations': 250, 'depth': 4, 'learning_rate': 0.05, 'l2_leaf_reg': 5}` |
| XGBRegressor | 0.8620 | 5.7942 | 4.3550 | `{'n_estimators': 300, 'max_depth': 2, 'learning_rate': 0.03, 'subsample': 0.8, 'reg_lambda': 5.0}` |
| AdaBoost | 0.8498 | 6.0453 | 4.7479 | `{'n_estimators': 128, 'learning_rate': 1.0}` |
| Random Forest | 0.8475 | 6.0908 | 4.7043 | `{'n_estimators': 200, 'max_depth': 8, 'min_samples_leaf': 2}` |

- **Selected model:** `SVR(kernel='linear', C=5.0, epsilon=1.0)` (`Test R2 = 0.8828`, `RMSE = 5.3415`, `MAE = 4.2041`).
- **Features:**
  - Categorical (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler(with_mean=False)`): `gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`, `test_preparation_course`.
  - Numerical (`SimpleImputer(strategy="median")` + `StandardScaler()`): `reading_score`, `writing_score`, `reading_writing_avg` (`(reading_score + writing_score) / 2.0`), and `reading_writing_diff` (`reading_score - writing_score`).
- **Split & seed:** 80% train (`800` rows) / 20% test (`200` rows) with `random_state=42`.
- **Limitations:** Trained on a small, synthetic/benchmark 1,000-row dataset (`stud.csv`). Predictions are illustrative only and clipped to `[0, 100]` at display time because linear SVR can extrapolate slightly beyond exam bounds on extreme inputs.

## Artifacts Policy

Generated files in `artifacts/` (`data.csv`, `train.csv`, `test.csv`, `preprocessor.pkl`, `model.pkl`) are **ignored in Git** (only `artifacts/.gitkeep` is tracked), while the raw dataset (`notebook/data/stud.csv`) remains tracked in the repository.

- **Why:** Derived CSVs are 100% deterministic (`random_state=42`) and reproducible via `python -m src.pipeline.train_pipeline`, and `dill` pickles depend on exact `scikit-learn`/`Python` versions. Keeping them out of Git avoids binary diffs and version skew; container builds regenerate `artifacts/` directly against the pinned dependencies.

## Docker & Live Demo

Build and run locally with Docker (artifacts are trained inside the image at build time):

```zsh
docker build -t student-performance-indicator .
docker run -p 5000:5000 student-performance-indicator
```

### Deployment

- **Primary (Render):** Configured via [render.yaml](render.yaml) as a Docker web service with `healthCheckPath: /` and dynamic `$PORT` binding (`gunicorn -w 2 -b 0.0.0.0:${PORT:-5000} app:app`). Free-tier instances spin down after inactivity (cold starts) and use an ephemeral filesystem, which is why model artifacts are baked into the Docker image at build time.
- **Alternative (Hugging Face Spaces):** Create a Docker Space with front matter `sdk: docker` and `app_port: 7860`, and set Space environment variable `PORT=7860`.
