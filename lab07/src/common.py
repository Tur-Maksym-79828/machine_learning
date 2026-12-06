"""Seeds, data, models, training and size/compute helpers for Lab 7."""
import io
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import random_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab07" / "results"
MODELS = ROOT / "data" / "lab07_models"
# set LAB7_LIMIT=2000 for a quick smoke run
LIMIT = int(os.environ.get("LAB7_LIMIT", 0))
for folder in (RESULTS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data():
    """The 55k/5k/10k split of Lab 3, normalised once and kept in memory."""
    out = {}
    full, test = (datasets.FashionMNIST(ROOT / "data", train=flag, download=True)
                  for flag in (True, False))

    def tensors(source, index):
        X = source.data[index].unsqueeze(1).float().div(255)
        return (X - 0.2860) / 0.3530, source.targets[index]

    train, val = random_split(range(len(full)), [55_000, 5_000],
                              generator=torch.Generator().manual_seed(42))
    train_index = torch.tensor(train.indices)[:LIMIT or None]
    out["train"] = tensors(full, train_index)
    out["val"] = tensors(full, torch.tensor(val.indices))
    out["test"] = tensors(test, torch.arange(len(test)))
    return out


def build_cnn(channels, hidden):
    """Conv blocks (3x3, ReLU, 2x2 pool) and two linear layers."""
    layers, inputs, side = [], 1, 28
    for width in channels:
        layers += [nn.Conv2d(inputs, width, 3, padding=1), nn.ReLU(),
                   nn.MaxPool2d(2)]
        inputs, side = width, side // 2
    layers += [nn.Flatten(), nn.Linear(inputs * side * side, hidden), nn.ReLU(),
               nn.Linear(hidden, 10)]
    return nn.Sequential(*layers)


BASELINE = {"channels": [64, 128, 256], "hidden": 256}   # about 1M parameters
STUDENT = {"channels": [16, 32], "hidden": 64}           # about 100k parameters


def weight_layers(model):
    return [m for m in model if isinstance(m, (nn.Conv2d, nn.Linear))]


def train(model, data, epochs, lr, seed=42, masks=None, teacher_logits=None,
          T=4.0, alpha=0.5, label=""):
    """Adam, batch 128. Optional fixed pruning masks or distillation."""
    X, y = data["train"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(y), generator=generator).split(128):
            logits = model(X[index])
            loss = nn.functional.cross_entropy(logits, y[index])
            if teacher_logits is not None:
                # standard distillation term: KL(teacher || student)
                soft = nn.functional.kl_div(
                    nn.functional.log_softmax(logits / T, 1),
                    nn.functional.log_softmax(teacher_logits[index] / T, 1),
                    log_target=True, reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * T * T * soft
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if masks:
                apply_masks(model, masks)
            total += loss.item() * len(index)
        print(f"{label} epoch={epoch} loss={total / len(y):.4f} "
              f"val={accuracy(model, data['val']):.4f}", flush=True)
    return model


@torch.no_grad()
def apply_masks(model, masks):
    for layer, mask in zip(weight_layers(model), masks):
        layer.weight.mul_(mask)


@torch.inference_mode()
def predict(model, X):
    model.eval()
    return torch.cat([model(batch) for batch in X.split(500)])


def accuracy(model, split):
    X, y = split
    return (predict(model, X).argmax(1) == y).float().mean().item()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def nonzero_parameters(model):
    return sum(int(p.count_nonzero()) for p in model.parameters())


def macs(model):
    """Dense multiply-accumulates per image, and those with a non-zero weight."""
    dense, nonzero, side = 0, 0, 28
    for module in model:
        if isinstance(module, nn.Conv2d):
            dense += module.weight.numel() * side * side
            nonzero += int(module.weight.count_nonzero()) * side * side
        elif isinstance(module, nn.MaxPool2d):
            side //= 2
        elif isinstance(module, nn.Linear):
            dense += module.weight.numel()
            nonzero += int(module.weight.count_nonzero())
    return dense, nonzero


def serialized_bytes(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getbuffer().nbytes


def save_model(model, name, config):
    torch.save({"config": config, "state": model.state_dict()},
               MODELS / f"{name}.pt")


def load_model(name):
    saved = torch.load(MODELS / f"{name}.pt", weights_only=False)
    model = build_cnn(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.eval()
