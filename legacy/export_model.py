"""How the rating model is exported today. Kept for reference; do not reuse.

Two pickles that must travel together, preprocessing that lives outside them,
no seed and nothing that says how, when or with what they were built.
"""
import pickle

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

books = pd.read_csv("data/books_train.csv")
numeric = books[["page_count", "price_toman", "publish_year", "author_prev_rating"]].fillna(0)
scaler = StandardScaler().fit(numeric)
X = pd.concat([pd.DataFrame(scaler.transform(numeric), columns=numeric.columns),
               pd.get_dummies(books[["category", "publisher", "format"]])], axis=1)
model = GradientBoostingRegressor(n_estimators=300).fit(X, books["rating"])

with open("scaler.pkl", "wb") as fh:
    pickle.dump(scaler, fh)
with open("model.pkl", "wb") as fh:
    pickle.dump(model, fh)
print("exported scaler.pkl and model.pkl")
