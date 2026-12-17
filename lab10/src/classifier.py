"""The model: loaded once, then used for every request."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class Classifier:
    loads = 0                      # how many times a model was loaded (tested)

    def __init__(self, model_dir=MODEL_DIR, threads=1):
        model_dir = Path(model_dir)
        self.info = json.loads((model_dir / "model_info.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_dir / "baseline.onnx"), options,
            providers=["CPUExecutionProvider"])
        Classifier.loads += 1

    @property
    def mean(self):
        return self.info["normalization"]["mean"]

    @property
    def std(self):
        return self.info["normalization"]["std"]

    def predict(self, x):
        """Class probabilities, shape (batch, 10), for normalised float32 input."""
        logits = self.session.run(None, {"image": x})[0]
        return softmax(logits)
