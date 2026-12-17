"""Accuracy on the fixed 1000 test images must not fall below the threshold.

Threshold: Lab 8 test accuracy of the model minus 0.02 (lab10/model/model_info.json).
Set MIN_ACCURACY to override it, for example to see the test fail in CI.
"""
import os

import numpy as np

from classifier import Classifier
from preprocessing import normalize


def test_accuracy_on_the_fixed_1000_images(info, test_images):
    threshold = float(os.environ.get("MIN_ACCURACY") or info["min_accuracy"])
    images, labels = test_images
    assert len(images) == 1000
    classifier = Classifier()
    x = normalize(images, classifier.mean, classifier.std)[:, None]
    predictions = classifier.predict(x).argmax(1)
    accuracy = float(np.mean(predictions == labels))
    assert accuracy >= threshold, (
        f"accuracy {accuracy:.4f} on 1000 test images is below {threshold:.4f}")


def test_the_model_file_is_the_one_that_was_evaluated(info):
    import hashlib
    from classifier import MODEL_DIR
    digest = hashlib.sha256((MODEL_DIR / "baseline.onnx").read_bytes()).hexdigest()
    assert digest == info["onnx_sha256"]
