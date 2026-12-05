"""Train 2 -> 8 (ReLU) -> 1 (sigmoid) with BCE, with the engine and with PyTorch.

Both start from the same weights and use full-batch gradient descent, so they
should follow the same path; only the speed should differ.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from common import RESULTS, SEED, median_time, set_seeds
from engine import Value, total

HIDDEN = 8
STEPS = 100
LR = 1.0
RUNS = 5


def load():
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=SEED)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)


def initial_weights():
    rng = np.random.default_rng(SEED)
    return (rng.uniform(-1, 1, (2, HIDDEN)), np.zeros(HIDDEN),
            rng.uniform(-1, 1, HIDDEN), np.zeros(1))


def train_engine(X, y):
    W1, b1, w2, b2 = initial_weights()
    W1 = [[Value(v) for v in row] for row in W1]
    b1, w2 = [Value(v) for v in b1], [Value(v) for v in w2]
    b2 = Value(b2[0])
    params = [p for row in W1 for p in row] + b1 + w2 + [b2]
    rows = X.tolist()
    losses = []

    for _ in range(STEPS):
        terms = []
        for (x0, x1), target in zip(rows, y):
            hidden = [(W1[0][j] * x0 + W1[1][j] * x1 + b1[j]).relu()
                      for j in range(HIDDEN)]
            z = total([w * h for w, h in zip(w2, hidden)]) + b2
            p = z.sigmoid()
            terms.append(-p.log() if target == 1 else -(1.0 - p).log())
        loss = total(terms) * (1.0 / len(rows))
        for param in params:
            param.grad = 0.0
        loss.backward()
        for param in params:
            param.data -= LR * param.grad
        losses.append(loss.data)

    weights = (np.array([[v.data for v in row] for row in W1]),
               np.array([v.data for v in b1]),
               np.array([v.data for v in w2]), np.array([b2.data]))
    return weights, losses


def forward_torch(weights, X):
    W1, b1, w2, b2 = weights
    return torch.sigmoid(torch.relu(X @ W1 + b1) @ w2 + b2)


def train_torch(X, y):
    weights = [torch.tensor(w, dtype=torch.float64, requires_grad=True)
               for w in initial_weights()]
    X = torch.tensor(X, dtype=torch.float64)
    y = torch.tensor(y, dtype=torch.float64)
    losses = []
    for _ in range(STEPS):
        loss = torch.nn.functional.binary_cross_entropy(
            forward_torch(weights, X), y)
        for w in weights:
            w.grad = None
        loss.backward()
        with torch.no_grad():
            for w in weights:
                w -= LR * w.grad
        losses.append(loss.item())
    return tuple(w.detach().numpy() for w in weights), losses


def accuracy(weights, X, y):
    tensors = [torch.tensor(w) for w in weights]
    p = forward_torch(tensors, torch.tensor(X, dtype=torch.float64))
    return float(((p > 0.5).numpy() == y).mean())


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load()
    rows, trained, curves = [], {}, {}

    for name, train in (("engine", train_engine), ("pytorch", train_torch)):
        seconds = median_time(lambda: train(X_train, y_train), RUNS)
        weights, losses = train(X_train, y_train)
        trained[name], curves[name] = weights, losses
        rows.append({
            "implementation": name,
            "train_time_s_median": seconds,
            "ms_per_step": seconds / STEPS * 1000,
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "train_accuracy": accuracy(weights, X_train, y_train),
            "test_accuracy": accuracy(weights, X_test, y_test),
        })
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "moons.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "moons_loss.csv", index_label="step")
    weight_diff = max(np.abs(a - b).max()
                      for a, b in zip(trained["engine"], trained["pytorch"]))
    loss_diff = np.abs(np.subtract(curves["engine"], curves["pytorch"])).max()
    pd.Series({"max_weight_diff": weight_diff, "max_loss_diff": loss_diff,
               "speed_ratio": rows[0]["train_time_s_median"]
               / rows[1]["train_time_s_median"]}).to_csv(
        RESULTS / "moons_agreement.csv", header=["value"])
    print(table.to_string(index=False))
    print(f"max weight diff {weight_diff:.2e}, max loss diff {loss_diff:.2e}")


if __name__ == "__main__":
    main()
