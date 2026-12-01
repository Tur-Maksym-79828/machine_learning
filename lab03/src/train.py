"""Train the three models for 5 epochs and record accuracy."""
import time

import pandas as pd
import torch
from torch import nn

from common import BATCH, MODELS, RESULTS, load_data, set_seeds

EPOCHS = 5
LR = 1e-3


@torch.inference_mode()
def accuracy(model, X, y):
    model.eval()
    correct = sum((model(xb).argmax(1) == yb).sum().item()
                  for xb, yb in zip(X.split(1000), y.split(1000)))
    return correct / len(y)


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    (X, y), (X_val, y_val), (X_test, y_test) = load_data()
    print(f"train={len(X)} val={len(X_val)} test={len(X_test)}")
    log, summary = [], []

    for name, build in MODELS.items():
        set_seeds()
        model = build()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.CrossEntropyLoss()
        started = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total = 0.0
            for batch in torch.randperm(len(X)).split(BATCH):
                optimizer.zero_grad()
                loss = loss_fn(model(X[batch]), y[batch])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            val = accuracy(model, X_val, y_val)
            log.append({"model": name, "epoch": epoch,
                        "train_loss": round(total / len(X), 4),
                        "val_accuracy": val})
            print(f"{name} epoch={epoch} loss={total / len(X):.4f} val={val:.4f}",
                  flush=True)
        summary.append({
            "model": name,
            "val_accuracy": val,
            "test_accuracy": accuracy(model, X_test, y_test),
            "train_time_s": round(time.perf_counter() - started, 1),
        })

    pd.DataFrame(log).to_csv(RESULTS / "training_log.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "accuracy.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
