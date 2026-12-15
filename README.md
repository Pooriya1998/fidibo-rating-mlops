# Fidibo Rating MLOps

[![CI](https://github.com/Pooriya1998/fidibo-rating-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Pooriya1998/fidibo-rating-mlops/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)

A reproducible machine learning pipeline for predicting book ratings, featuring a self-contained model bundle, environment compatibility checks, and batch inference.

## Overview

Fidibo Rating MLOps is a machine learning project that predicts ratings for newly published books in a digital bookstore.

The project addresses a common model deployment problem: preprocessing logic and the trained model are often stored separately, making inference dependent on external preprocessing files and potentially inconsistent environments.

This project solves that problem by packaging the complete scikit-learn preprocessing and prediction pipeline together with training metadata into a single serialized artifact.

The project was developed as part of the MLOps training program at [Quera](https://quera.org/) and successfully passed its automated evaluation.

## Key Features

- End-to-end scikit-learn preprocessing and modeling pipeline.
- Single-file model artifact containing both the fitted pipeline and training metadata.
- Training metadata with timestamps, library versions, model parameters, and validation metrics.
- scikit-learn version compatibility checks before loading a model.
- Batch inference on previously unseen books.
- Support for previously unseen categorical values.
- Reproducible training using a configurable random seed.
- Explicit process exit codes for automated execution and error handling.

## Architecture

```mermaid
flowchart TD
    A["Training Dataset<br/>books_train.csv"] --> B["Train / Validation Split"]
    B --> C["Preprocessing Pipeline"]
    C --> D["Gradient Boosting Regressor"]
    D --> E["Validation Evaluation"]
    E --> F["Model Metadata"]
    D --> G["Fitted Pipeline"]
    F --> H["Model Bundle"]
    G --> H
    H --> I["rating_bundle.joblib"]
    I --> J["Environment Compatibility Check"]
    K["New Books Dataset<br/>new_books.csv"] --> L["Batch Prediction"]
    J --> L
    L --> M["predictions.csv"]
```

## Project Structure

```text
fidibo-rating-mlops/
│
├── data/
│   ├── books_train.csv
│   └── new_books.csv
│
├── legacy/
│   └── export_model.py
│
├── models/
│   └── .gitkeep
│
├── src/
│   └── fidibo_rating/
│       ├── __init__.py
│       ├── bundle.py
│       ├── train.py
│       └── predict.py
│
├── requirements.txt
└── README.md
```

## Dataset

The project uses two CSV datasets supplied with the Quera exercise.

| File | Description |
|---|---|
| `books_train.csv` | 2,400 books with their average reader ratings |
| `new_books.csv` | 40 new books without existing ratings |

### Input Features

The model uses seven features divided into two categories.

**Numerical Features**

- `page_count`
- `price_toman`
- `publish_year`
- `author_prev_rating`

**Categorical Features**

- `category`
- `publisher`
- `format`

**Target Variable:** `rating`

The `book_id` column is used to identify books in the prediction output and is not included in model training.

## Machine Learning Pipeline

The preprocessing stage uses a `ColumnTransformer` with separate pipelines for numerical and categorical features.

### Numerical Preprocessing

1. Missing values are replaced using the median.
2. Features are standardized using `StandardScaler`.

### Categorical Preprocessing

1. Missing values are replaced using the most frequent value.
2. Categorical features are transformed using `OneHotEncoder` with `handle_unknown="ignore"`.

This configuration allows the model to process previously unseen publishers and categories without failing during inference.

### Model

The project uses `GradientBoostingRegressor` with the following hyperparameters:

| Parameter | Value |
|---|---:|
| `n_estimators` | 300 |
| `learning_rate` | 0.05 |
| `max_depth` | 3 |
| `subsample` | 0.9 |
| `random_state` | 42 (default training seed) |

## Model Training and Evaluation

The training dataset is split into training and validation subsets using an 80/20 ratio.

The preprocessing pipeline is fitted only on the training subset to prevent data leakage.

Predictions are clipped to the valid rating range of 1 to 5 before evaluation.

### Validation Results

The following metrics were obtained during the local training run with seed 42.

| Metric | Result |
|---|---:|
| RMSE | 0.2876898 |
| MAE | 0.2298391 |

These values represent validation performance on the local training dataset, not the hidden evaluation dataset.

## Model Bundle

Instead of storing preprocessing and the model separately, the project saves them together in a single Joblib artifact.

```python
bundle = {
    "pipeline": fitted_pipeline,
    "metadata": metadata
}
```

The metadata contains:

- `created_at`
- `python_version`
- `sklearn_version`
- `numpy_version`
- `pandas_version`
- `features`
- `target`
- `params`
- `metrics`

This makes the artifact self-contained and provides information about the environment and configuration used during training.

## Environment Compatibility

Before using a saved model, the application checks the installed scikit-learn version against the version recorded in the bundle metadata.

The compatibility rule compares the major and minor version components:

- Different patch versions are accepted.
- Different major or minor versions are rejected.

An `IncompatibleEnvironmentError` is raised when the versions are incompatible.

## Installation

The project was tested with Python 3.12.7.

Clone the repository:

```bash
git clone https://github.com/Pooriya1998/fidibo-rating-mlops.git
cd fidibo-rating-mlops
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The Python package dependencies are pinned in `requirements.txt` to support a consistent environment.

## Training

Set the Python module search path.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = "src"
```

**Linux / macOS**

```bash
export PYTHONPATH=src
```

Run the training pipeline:

```bash
python -m fidibo_rating.train \
    --data data/books_train.csv \
    --out models/rating_bundle.joblib \
    --seed 42
```

The training process:

1. Loads the training dataset.
2. Splits the data into training and validation subsets.
3. Builds and fits the preprocessing and modeling pipeline.
4. Evaluates validation predictions using RMSE and MAE.
5. Generates training metadata.
6. Saves the fitted pipeline and metadata into one Joblib bundle.

The generated artifact is:

```text
models/rating_bundle.joblib
```

## Batch Prediction

Run batch inference using the saved bundle:

```bash
python -m fidibo_rating.predict \
    --bundle models/rating_bundle.joblib \
    --input data/new_books.csv \
    --output predictions.csv
```

The prediction pipeline:

1. Loads the model bundle.
2. Checks environment compatibility.
3. Validates all required input columns.
4. Generates predictions for the input batch.
5. Clips predictions to the range of 1 to 5.
6. Rounds predictions to two decimal places.
7. Writes the output CSV.

The output directory is created automatically when necessary, but only after the bundle and input have passed validation.

### Prediction Output

The output CSV contains exactly two columns:

| Column | Description |
|---|---|
| `book_id` | Original book identifier |
| `predicted_rating` | Predicted rating between 1 and 5 |

## Exit Codes

The prediction CLI uses explicit exit codes for automated execution.

| Exit Code | Description |
|---:|---|
| `0` | Prediction completed successfully |
| `2` | One or more required input columns are missing |
| `3` | The model bundle is incompatible with the current scikit-learn environment |

Error messages are written to `stderr`.

When validation fails, no output file or output directory is created.

## Reproducibility

Reproducibility is an important part of the project.

The implementation uses a configurable `random_state` for both data splitting and model training.

The following scenarios were successfully tested:

- Two independent training runs with the same seed produce identical predictions.
- Validation metrics remain identical across repeated runs.
- Saving and loading a fitted model bundle preserves predictions exactly.
- The model can process previously unseen categorical values.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- Joblib
- Git

## Acknowledgements

This project was completed as part of the MLOps training program at [Quera](https://quera.org/).

The exercise provided an opportunity to practice model packaging, metadata management, environment compatibility validation, batch inference, and reproducibility.

---

**Author:** Pouria Rahimzadeh

**GitHub:** [Pooriya1998](https://github.com/Pooriya1998)