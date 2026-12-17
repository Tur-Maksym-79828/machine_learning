import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from app import create_app  # noqa: E402
from preprocessing import normalize  # noqa: E402


@pytest.fixture(scope="session")
def info():
    return json.loads((LAB / "model" / "model_info.json").read_text())


@pytest.fixture(scope="session")
def test_images():
    """The fixed 1000 test images: raw uint8 pixels and labels."""
    data = np.load(LAB / "tests" / "fixtures" / "test_1000.npz")
    return data["images"], data["labels"]


@pytest.fixture
def valid_image(info, test_images):
    mean, std = info["normalization"]["mean"], info["normalization"]["std"]
    return normalize(test_images[0][0], mean, std).tolist()


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "requests.jsonl"


@pytest.fixture
def client(log_path):
    # the context manager runs the startup code, which loads the model
    with TestClient(create_app(log_path=log_path)) as client:
        yield client
