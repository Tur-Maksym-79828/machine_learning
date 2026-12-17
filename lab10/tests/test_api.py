import numpy as np
import pytest

from classifier import Classifier
from monitoring import read_log


def test_health(client):
    reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["status"] == "ok" and reply.json()["model_loaded"] is True


def test_predict_returns_ten_probabilities(client, valid_image):
    reply = client.post("/predict", json={"image": valid_image})
    assert reply.status_code == 200
    body = reply.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert body["predicted_class"] == int(np.argmax(body["probabilities"]))
    assert body["confidence"] == pytest.approx(max(body["probabilities"]))
    assert body["label"]


def test_model_is_loaded_once_not_per_request(client, valid_image):
    classifier = client.app.state.classifier
    loads = Classifier.loads
    for _ in range(3):
        client.post("/predict", json={"image": valid_image})
    assert Classifier.loads == loads
    assert client.app.state.classifier is classifier


def test_wrong_shape_gives_a_clear_400(client):
    reply = client.post("/predict", json={"image": np.zeros((27, 28)).tolist()})
    assert reply.status_code == 400
    assert "28x28" in reply.json()["detail"]


def test_out_of_range_values_give_a_clear_400(client):
    reply = client.post("/predict", json={"image": np.full((28, 28), 128).tolist()})
    assert reply.status_code == 400
    assert "normalised" in reply.json()["detail"]


def test_strings_give_a_400(client):
    reply = client.post("/predict", json={"image": [["x"] * 28] * 28})
    assert reply.status_code == 400


def test_missing_field_gives_a_400(client):
    reply = client.post("/predict", json={})
    assert reply.status_code == 400
    assert "image" in reply.json()["detail"]


def test_not_json_gives_a_400(client):
    reply = client.post("/predict", content="not json",
                        headers={"content-type": "application/json"})
    assert reply.status_code == 400


def test_every_request_is_logged(client, valid_image, log_path):
    client.post("/predict", json={"image": valid_image})
    client.post("/predict", json={"image": [[0.0]]})
    ok, rejected = read_log(log_path)
    assert ok["status"] == 200
    assert set(ok) >= {"time", "input_hash", "prediction", "confidence",
                       "latency_ms", "input_mean"}
    assert len(ok["input_hash"]) == 16 and 0 <= ok["confidence"] <= 1
    assert rejected["status"] == 400 and "error" in rejected


def test_same_input_gives_same_hash_and_prediction(client, valid_image, log_path):
    for _ in range(2):
        client.post("/predict", json={"image": valid_image})
    first, second = read_log(log_path)
    assert first["input_hash"] == second["input_hash"]
    assert first["prediction"] == second["prediction"]
