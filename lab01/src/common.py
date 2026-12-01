"""Shared data split, models and seeds for Lab 1."""
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
}


def set_seeds():
    # torch is deliberately not imported here: it is unused in this lab and
    # importing it would inflate the process memory that we measure.
    random.seed(SEED)
    np.random.seed(SEED)


def load_split():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
