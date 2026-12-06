"""Seeds, configuration, data, model and memory sampling for Lab 6."""
import random
import threading
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, Subset, random_split
from torchvision import datasets, transforms

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / "results"
RUNS = ROOT / "data" / "lab06_runs"
MLFLOW_DIR = ROOT / "data" / "mlflow"


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path=LAB / "config.yaml", overrides=()):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = config
        for parent in parents:
            node = node[parent]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(value)
    return config


def build_model():
    """The CNN of Lab 3, its most accurate model."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 10))


def load_datasets(limit_train=None):
    """55k/5k split of the official training set (as in Lab 3) and the test set.

    Transforms run on the fly, so data loading is real work for the pipeline.
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full, test = (datasets.FashionMNIST(ROOT / "data", train=flag, download=True,
                                        transform=transform)
                  for flag in (True, False))
    train, val = random_split(full, [55_000, 5_000],
                              generator=torch.Generator().manual_seed(42))
    if limit_train:
        train = Subset(train, range(limit_train))
    return train, val, test


def train_loader(dataset, batch_size, num_workers, generator):
    """Shuffled loader whose batch order depends only on `generator`.

    The generator belongs to the sampler alone. DataLoader also draws worker
    seeds from its own generator when it first starts the workers; sharing one
    would give a resumed process a different order than an uninterrupted one.
    """
    return DataLoader(dataset, batch_size=batch_size,
                      sampler=RandomSampler(dataset, generator=generator),
                      num_workers=num_workers, generator=torch.Generator(),
                      persistent_workers=num_workers > 0)


def as_tensors(dataset):
    batches = list(DataLoader(dataset, batch_size=1000))
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


@torch.inference_mode()
def evaluate(model, X, y):
    """Return (mean cross-entropy, accuracy)."""
    model.eval()
    logits = torch.cat([model(batch) for batch in X.split(1000)])
    return (nn.functional.cross_entropy(logits, y).item(),
            (logits.argmax(1) == y).float().mean().item())


class PeakRSS:
    """Peak resident memory of this process and its DataLoader workers."""

    def __enter__(self):
        self.process = psutil.Process()
        self.peak = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        self.peak = max(self.peak, total)

    def _sample(self):
        while not self.done.wait(0.05):
            self._read()

    def __exit__(self, *exc):
        self._read()
        self.done.set()
        self.thread.join()
