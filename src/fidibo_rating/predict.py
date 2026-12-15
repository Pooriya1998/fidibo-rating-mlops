"""Batch rating prediction from a bundle.

    python -m fidibo_rating.predict --bundle models/rating_bundle.joblib --input data/new_books.csv --output predictions.csv

Exit codes: 0 done, 2 the input lacks a required column, 3 the bundle was built in an
incompatible environment. On 2 and 3 nothing is written.
"""
from __future__ import annotations

import argparse
import sys
import numpy as np
from pathlib import Path
from .bundle import IncompatibleEnvironmentError, load_bundle

import pandas as pd


def predict_ratings(
    pipeline,
    books: pd.DataFrame,
    features: list[str]
) -> pd.DataFrame:
    """book_id and predicted_rating (clipped to 1..5, rounded to 2 decimals)
    for every row of books, in the input order."""

    # 1. Select the required features
    X = books[features]

    # 2. Generate predictions
    predictions = pipeline.predict(X)

    # 3. Keep predictions within the valid rating range
    predictions = np.clip(predictions, 1, 5)

    # 4. Round predictions to two decimal places
    predictions = np.round(predictions, 2)

    # 5. Build the final output DataFrame
    result = pd.DataFrame({
        "book_id": books["book_id"].to_numpy(),
        "predicted_rating": predictions,
    })

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict book ratings for a CSV batch."
    )

    parser.add_argument(
        "--bundle",
        required=True,
        help="bundle written by fidibo_rating.train"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CSV of books"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="where to write book_id,predicted_rating"
    )

    args = parser.parse_args(argv)

    # 1. Load the model bundle and check environment compatibility
    try:
        bundle = load_bundle(args.bundle)

    except IncompatibleEnvironmentError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    # 2. Load input data
    books = pd.read_csv(args.input)

    # 3. Get required feature columns from metadata
    features = bundle["metadata"]["features"]

    required_columns = ["book_id", *features]

    # 4. Check for missing columns
    missing_columns = [
        column
        for column in required_columns
        if column not in books.columns
    ]

    if missing_columns:
        print(
            "Missing required columns: "
            + ", ".join(missing_columns),
            file=sys.stderr
        )

        return 2

    # 5. Generate predictions
    predictions = predict_ratings(
        pipeline=bundle["pipeline"],
        books=books,
        features=features
    )

    # 6. Create the output directory only after all validations succeed.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 7. Save predictions.
    predictions.to_csv(
        output_path,
        index=False
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
