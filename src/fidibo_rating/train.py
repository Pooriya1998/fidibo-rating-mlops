"""Train the book-rating pipeline and save it as one bundle.

    python -m fidibo_rating.train --data data/books_train.csv --out models/rating_bundle.joblib --seed 42
"""
from __future__ import annotations

import argparse
import json
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .bundle import build_metadata, save_bundle


NUMERIC = ["page_count", "price_toman", "publish_year", "author_prev_rating"]
CATEGORICAL = ["category", "publisher", "format"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "rating"
PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.9}
VALIDATION_SHARE = 0.2


def build_pipeline(seed: int) -> Pipeline:

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC),
            ("categorical", categorical_pipeline, CATEGORICAL),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    **PARAMS,
                    random_state=seed
                ),
            ),
        ]
    )

    return pipeline


def train(data_path: str, out_path: str, seed: int) -> dict:
    """Fit on 80% of the rows, measure RMSE and MAE on the other 20%, save the bundle,
    return its metadata."""

    # 1. Load training data
    books = pd.read_csv(data_path)

    # 2. Separate features and target
    X = books[FEATURES]
    y = books[TARGET]

    # 3. Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SHARE,
        random_state=seed
    )

    # 4. Build and train the pipeline
    pipeline = build_pipeline(seed)
    pipeline.fit(X_train, y_train)

    # 5. Predict on validation data
    validation_predictions = pipeline.predict(X_val)

    # 6. Clip predictions to the valid rating range
    validation_predictions = np.clip(
        validation_predictions,
        1,
        5
    )

    # 7. Calculate evaluation metrics
    metrics = {
        "rmse": float(np.sqrt(
            mean_squared_error(y_val, validation_predictions)
        )),
        "mae": float(
            mean_absolute_error(y_val, validation_predictions)
        )
    }

    # 8. Build training metadata
    params = {
        **PARAMS,
        "random_state": seed
    }

    metadata = build_metadata(
        features=FEATURES,
        target=TARGET,
        params=params,
        metrics=metrics
    )

    # 9. Save the complete model bundle
    save_bundle(
        pipeline=pipeline,
        metadata=metadata,
        path=out_path
    )

    # 10. Return metadata
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the book-rating bundle.")
    parser.add_argument("--data", required=True, help="CSV of books with their rating")
    parser.add_argument("--out", required=True, help="path of the bundle to write")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    metadata = train(args.data, args.out, args.seed)
    print(json.dumps(metadata["metrics"]))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
