# Dataset files

This directory contains the two CSV files supplied with the Quera MLOps exercise starter project:

- `books_train.csv` — 2,400 book records with metadata and the target column `rating`.
- `new_books.csv` — 40 new book records without a `rating` value, used for batch inference.

The training data columns are:

`book_id`, `category`, `publisher`, `format`, `page_count`, `price_toman`, `publish_year`, `author_prev_rating`, `rating`.

The inference data contains the same book metadata columns except for the target `rating`.

`book_id` is preserved in prediction output but is not used as a model feature. The model uses the remaining seven metadata columns.

These files are included to make the educational project reproducible from a fresh clone. They are the exercise-provided sample data, not a claim of ownership over the underlying dataset.
