"""Seeds, Fashion-MNIST tensors and the three Lab 3 architectures."""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"
BATCH = 128


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def to_tensors(dataset):
    """Apply the transforms once and keep the whole set in memory."""
    batches = list(DataLoader(dataset, batch_size=10_000))
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


def load_data():
    """Return (train 55k, validation 5k, test 10k) as (images, labels) pairs."""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train, test = (
        datasets.FashionMNIST(ROOT / "data", train=is_train, download=True,
                              transform=transform)
        for is_train in (True, False))
    X, y = to_tensors(train)
    parts = random_split(range(len(X)), [55_000, 5_000],
                         generator=torch.Generator().manual_seed(SEED))
    fit, val = (torch.tensor(part.indices) for part in parts)
    return (X[fit], y[fit]), (X[val], y[val]), to_tensors(test)


class MLP(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10))


class CNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10))


class Attention(nn.Module):
    """16 patches of 7x7, two encoder layers, mean pooling.

    There is no positional encoding because the assignment does not list one.
    """

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4,
                                           dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2,
                                             enable_nested_tensor=False)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)  # (B, 1, 4, 4, 7, 7)
        patches = patches.reshape(x.shape[0], 16, 49)
        return self.head(self.encoder(self.project(patches)).mean(dim=1))


MODELS = {"MLP": MLP, "CNN": CNN, "Attention": Attention}
