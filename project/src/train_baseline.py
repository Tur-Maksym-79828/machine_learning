"""Train the float32 project baseline and write models/baseline.pt, metrics.json.

    python project/src/train_baseline.py
"""
import json
import platform
import random
import time

import mlflow
import numpy as np
import torch
from torch import nn

from data_pipeline import (PROJECT, ROOT, data_hash, load_config, run,
                           transform)

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot"]
MODEL_PATH = PROJECT / "models" / "baseline.pt"


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model():
    """The CNN of Lab 3."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


@torch.inference_mode()
def predict(model, X):
    model.eval()
    return torch.cat([model(batch) for batch in X.split(1000)]).argmax(1)


@torch.inference_mode()
def latency_ms(model, image, runs):
    model.eval()
    model(image)                                              # warm-up
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        model(image)
        times.append(time.perf_counter() - started)
    return 1000 * float(np.median(times))


def main():
    config = load_config()
    set_seeds(config["seed"])
    splits, stats, _ = run()
    X = {part: transform(images, stats) for part, (images, _) in splits.items()}
    y = {part: labels for part, (_, labels) in splits.items()}

    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    generator = torch.Generator().manual_seed(config["seed"])
    mlflow.set_tracking_uri((ROOT / "data" / "mlflow").as_uri())
    mlflow.set_experiment(config["mlflow_experiment"])
    with mlflow.start_run(run_name="baseline_float32"):
        mlflow.log_params(config)
        started = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            total = 0.0
            order = torch.randperm(len(y["train"]), generator=generator)
            for index in order.split(config["batch_size"]):
                loss = nn.functional.cross_entropy(model(X["train"][index]),
                                                   y["train"][index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(index)
            val = (predict(model, X["val"]) == y["val"]).float().mean().item()
            mlflow.log_metrics({"train_loss": total / len(order),
                                "val_accuracy": val}, step=epoch)
            print(f"epoch {epoch} loss {total / len(order):.4f} val {val:.4f}")
        seconds = time.perf_counter() - started

        MODEL_PATH.parent.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "normalization": stats,
                    "classes": CLASSES}, MODEL_PATH)

        correct = predict(model, X["test"]) == y["test"]
        metrics = {
            "model": "Lab 3 CNN, float32",
            "test_accuracy": round(correct.float().mean().item(), 4),
            "val_accuracy": round(val, 4),
            "per_class_test_accuracy": {
                name: round(correct[y["test"] == c].float().mean().item(), 4)
                for c, name in enumerate(CLASSES)},
            "parameters": sum(p.numel() for p in model.parameters()),
            "model_file_bytes": MODEL_PATH.stat().st_size,
            "latency_ms_one_image_median": round(
                latency_ms(model, X["test"][:1], config["latency_runs"]), 3),
            "training_seconds": round(seconds, 1),
            "config": config,
            "data_sha256": data_hash(splits),
            "environment": {"python": platform.python_version(),
                            "torch": torch.__version__,
                            "processor_threads": torch.get_num_threads(),
                            "device": "cpu"}}
        (PROJECT / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        mlflow.log_metrics({"test_accuracy": metrics["test_accuracy"]})
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(PROJECT / "metrics.json"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
