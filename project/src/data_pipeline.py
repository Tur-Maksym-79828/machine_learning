"""Project data pipeline: the Lab 4 stages applied to Fashion-MNIST.

    python project/src/data_pipeline.py

Ingest, validate, split, fit the preprocessing on training images only, then
write data/project/*.pt and a configuration file with a SHA256 of the data.
"""
import hashlib
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import random_split
from torchvision import datasets

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
RESULTS = PROJECT / "results"
PROCESSED = ROOT / "data" / "project"


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def ingest():
    """Raw uint8 images and labels; downloaded to data/ if missing."""
    parts = {}
    for name, flag in (("train", True), ("test", False)):
        source = datasets.FashionMNIST(ROOT / "data", train=flag, download=True)
        parts[name] = (source.data, source.targets)
    return parts


def image_keys(images):
    return [hashlib.sha1(image.numpy().tobytes()).hexdigest() for image in images]


def validate(parts):
    """Check the schema and report data problems. Nothing is changed."""
    rows = []

    def check(name, part, violations):
        rows.append({"check": name, "part": part, "violations": int(violations)})

    expected = {"train": 60_000, "test": 10_000}
    keys = {}
    for part, (images, labels) in parts.items():
        check("image count", part, len(images) != expected[part])
        check("image shape is 28x28", part, images.shape[1:] != (28, 28))
        check("pixel type is uint8", part, images.dtype != torch.uint8)
        check("label outside 0-9", part, ((labels < 0) | (labels > 9)).sum())
        check("classes not balanced", part,
              (labels.bincount(minlength=10) != expected[part] // 10).sum())
        check("blank images", part, (images.flatten(1).amax(1) == 0).sum())
        keys[part] = image_keys(images)
        check("duplicate images", part, len(keys[part]) - len(set(keys[part])))
    check("test images also in the training set", "test",
          len(set(keys["test"]) & set(keys["train"])))
    return pd.DataFrame(rows)


def split(parts, validation_size, seed):
    images, labels = parts["train"]
    train, val = random_split(
        range(len(images)), [len(images) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(seed))
    return {"train": (images[train.indices], labels[train.indices]),
            "val": (images[val.indices], labels[val.indices]),
            "test": parts["test"]}


def fit_normalization(train_images):
    """Mean and standard deviation of the training pixels only."""
    pixels = train_images.double() / 255
    return {"mean": pixels.mean().item(), "std": pixels.std().item()}


def transform(images, stats):
    x = images.unsqueeze(1).float() / 255
    return (x - stats["mean"]) / stats["std"]


def data_hash(splits):
    digest = hashlib.sha256()
    for part in ("train", "val", "test"):
        for tensor in splits[part]:
            digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def run():
    config = load_config()
    parts = ingest()
    report = validate(parts)
    schema = report[report["check"].isin(
        ["image count", "image shape is 28x28", "pixel type is uint8",
         "label outside 0-9"])]
    if schema["violations"].sum():
        raise ValueError(f"schema violations:\n{schema}")
    splits = split(parts, config["validation_size"], config["seed"])
    stats = fit_normalization(splits["train"][0])
    return splits, stats, report


def main():
    RESULTS.mkdir(exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    splits, stats, report = run()
    for part, tensors in splits.items():
        torch.save(tensors, PROCESSED / f"{part}.pt")
    report.to_csv(RESULTS / "validation_report.csv", index=False)
    (RESULTS / "pipeline_config.yaml").write_text(yaml.safe_dump({
        "dataset": "Fashion-MNIST (torchvision.datasets.FashionMNIST)",
        "split_seed": load_config()["seed"],
        "rows": {part: len(t[1]) for part, t in splits.items()},
        "normalization_fitted_on": "training images only",
        "normalization": stats,
        "sha256": data_hash(splits)}, sort_keys=False), encoding="utf-8")
    print(report.to_string(index=False))
    print(f"sha256 {data_hash(splits)}")


if __name__ == "__main__":
    main()
