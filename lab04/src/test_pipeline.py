"""Leakage and reproducibility checks for the Lab 4 pipeline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import pipeline
from preprocess import build_preprocessor
from schema import FEATURES, NUMERIC, TARGET


@pytest.fixture(scope="module")
def split():
    df = pipeline.ingest()
    train, test = train_test_split(df, test_size=0.3, stratify=df[TARGET],
                                   random_state=42)
    return train, test


def test_clip_bounds_come_from_train_only(split):
    train, test = split
    train = train[~train.duplicated()]
    fitted = build_preprocessor().fit(train[FEATURES])
    bounds = fitted.named_steps["clean"].named_steps["clip"].bounds_
    for column in NUMERIC:
        expected = np.quantile(train[column], [0.01, 0.99], method="nearest")
        assert bounds[column] == tuple(expected)


def test_transforming_test_does_not_change_the_fit(split):
    train, test = split
    fitted = build_preprocessor().fit(train[FEATURES])
    clip = fitted.named_steps["clean"].named_steps["clip"]
    before = dict(clip.bounds_)
    fitted.transform(test[FEATURES])
    assert clip.bounds_ == before


def test_test_set_keeps_its_duplicates(split):
    _, test = split
    assert len(test) == 14653
    assert test.duplicated().sum() > 0


def test_unseen_category_in_test_does_not_fail(split):
    train, test = split
    fitted = build_preprocessor().fit(train[FEATURES])
    odd = test[FEATURES].head(3).astype(object)
    odd["race"] = "Martian"
    assert fitted.transform(odd).shape[0] == 3


def test_processed_hash_is_reproducible():
    first = pipeline.run()["hashes"]["combined_sha256"]
    second = pipeline.run()["hashes"]["combined_sha256"]
    assert first == second
