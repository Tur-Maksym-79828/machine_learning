"""Leakage-free preprocessing: every statistic is learned on the training rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import CATEGORICAL, NUMERIC

LOWER_Q, UPPER_Q = 0.01, 0.99


class MissingToNaN(BaseEstimator, TransformerMixin):
    """The null policy: '?' means missing. Also turns categoricals into text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for column in CATEGORICAL:
            values = X[column].astype(object)
            X[column] = values.where(values != "?", np.nan)
        return X


class Clip(BaseEstimator, TransformerMixin):
    """Clip numeric columns to the 1st/99th percentile of the training data.

    The bounds are actual data values (nearest rank), so integer columns stay
    integers.
    """

    def fit(self, X, y=None):
        self.bounds_ = {c: tuple(np.quantile(X[c], [LOWER_Q, UPPER_Q],
                                             method="nearest"))
                        for c in NUMERIC}
        return self

    def transform(self, X):
        X = X.copy()
        for column, (low, high) in self.bounds_.items():
            clipped = X[column].clip(low, high)
            if (clipped == clipped.round()).all():
                clipped = clipped.astype("int64")
            X[column] = clipped
        return X


class Derive(BaseEstimator, TransformerMixin):
    """capital_net and hours_per_age (age is at least 17, so age - 16 >= 1)."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.enabled:
            X["capital_net"] = X["capital-gain"] - X["capital-loss"]
            X["hours_per_age"] = X["hours-per-week"] / (X["age"] - 16)
        return X


def build_cleaner(derive=True):
    """Impute (median / mode), clip, derive: returns a readable DataFrame."""
    imputer = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC),
         ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL)],
        verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("missing", MissingToNaN()), ("impute", imputer),
                     ("clip", Clip()), ("derive", Derive(derive))])


def build_preprocessor(derive=True):
    """Cleaner followed by scaling and one-hot encoding (model-ready matrix)."""
    encoder = ColumnTransformer([
        ("num", StandardScaler(), make_column_selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_exclude=np.number))])
    return Pipeline([("clean", build_cleaner(derive)), ("encode", encoder)])
