"""Download UCI Adult once and cache it under data/openml."""
import json
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import _openml, fetch_openml

SEED = 42
LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / "results"
DATA_HOME = ROOT / "data" / "openml"
FALLBACK_PREFIX = "https://openml.org/"


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)


def _fetch():
    return fetch_openml(name="adult", version=2, as_frame=True,
                        data_home=str(DATA_HOME))


def load_raw():
    """Return the raw Adult frame exactly as OpenML provides it.

    scikit-learn 1.5.0 asks api.openml.org, which at the time of writing
    answers with an HTML 404 page. The same API is served by openml.org, so on
    a failed first attempt the prefix is switched to that host.
    """
    try:
        return _fetch().frame
    except (json.JSONDecodeError, OSError):
        original = _openml._OPENML_PREFIX
        _openml._OPENML_PREFIX = FALLBACK_PREFIX
        try:
            return _fetch().frame
        finally:
            _openml._OPENML_PREFIX = original
