"""Train-only preprocessing and comparable unseen-host evaluation."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

NUMERIC = [
    "accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights",
    "number_of_reviews", "reviews_per_month", "availability_365", "latitude",
    "longitude", "dist_copacabana", "dist_cristo", "dist_centro", "dist_beach",
]
CATEGORICAL = ["neighbourhood"]


def host_split(frame):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(frame, groups=frame["host_id"]))
    return frame.iloc[train], frame.iloc[test]


def median_predictions(train, test):
    medians = train.groupby("neighbourhood")["preco_brl"].median()
    return test["neighbourhood"].map(medians).fillna(train["preco_brl"].median())


def fit_model(train):
    preprocess = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("neighbourhood", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    estimator = TransformedTargetRegressor(
        regressor=XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05, random_state=42,
            n_jobs=2, tree_method="hist",
        ),
        func=np.log1p, inverse_func=np.expm1,
    )
    return make_pipeline(preprocess, estimator).fit(train, train["preco_brl"])
