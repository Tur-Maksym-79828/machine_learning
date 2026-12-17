"""Select the final model artifact and the fixed data used by tests and monitoring.

    python lab10/src/export_model.py

Reads the project baseline of Lab 8 (project/models/baseline.pt, metrics.json)
and writes lab10/model/ and lab10/tests/fixtures/. Needs PyTorch; the service
and the tests do not.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(ROOT / "project" / "src"))
from data_pipeline import run, transform  # noqa: E402

MODEL_DIR = LAB / "model"
FIXTURES = LAB / "tests" / "fixtures"
REFERENCE_SIZE = 10_000
TOLERANCE_BELOW_LAB8 = 0.02


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    saved = torch.load(ROOT / "project" / "models" / "baseline.pt",
                       weights_only=False)
    metrics = json.loads((ROOT / "project" / "metrics.json").read_text())
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    model.eval()

    onnx_path = MODEL_DIR / "baseline.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(onnx_path),
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17)

    splits, stats, _ = run()
    lab8_accuracy = metrics["test_accuracy"]
    info = {
        "model": "project baseline CNN (Lab 3 architecture), float32, ONNX opset 17",
        "source": "project/models/baseline.pt",
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "input": "28x28 grayscale, float32, normalised with the training mean "
                 "and standard deviation",
        "output": "10 class probabilities",
        "normalization": stats,
        "classes": saved["classes"],
        "lab8_test_accuracy": lab8_accuracy,
        "min_accuracy": round(lab8_accuracy - TOLERANCE_BELOW_LAB8, 4),
    }
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8")

    # fixed 1000 test images (the first 1000 of the official test set), raw pixels
    images, labels = splits["test"]
    np.savez_compressed(FIXTURES / "test_1000.npz",
                        images=images[:1000].numpy(), labels=labels[:1000].numpy())

    # training reference for drift detection: mean of each normalised training image
    train_images = transform(splits["train"][0], stats)
    means = train_images.flatten(1).mean(1).numpy().astype(np.float32)
    rng = np.random.default_rng(42)
    np.save(MODEL_DIR / "drift_reference.npy",
            rng.choice(means, REFERENCE_SIZE, replace=False))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
