"""Is the accumulation difference a bug or rounding? One epoch order, two dtypes.

    python lab06/src/accumulation_check.py
"""
import pandas as pd
import torch

from core import RESULTS, as_tensors, build_model, load_datasets, set_seeds
from train import train_epoch


class Batches(list):
    """In-memory batches with the `batch_size` attribute train_epoch reads."""

    def __init__(self, X, y, batch_size):
        super().__init__(zip(X.split(batch_size), y.split(batch_size)))
        self.batch_size = batch_size


def main():
    train, _, _ = load_datasets()
    X, y = as_tensors(train)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(43))
    X, y = X[order], y[order]

    rows = []
    for dtype in (torch.float32, torch.float64):
        for updates in (1, 10, 50, 215):
            n = min(updates * 256, len(y))
            weights = []
            for batch_size, steps in ((256, 1), (64, 4)):
                set_seeds()
                model = build_model().to(dtype)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                train_epoch(model, Batches(X[:n].to(dtype), y[:n], batch_size),
                            optimizer, steps, n)
                weights.append(torch.cat(
                    [p.detach().flatten() for p in model.parameters()]))
            difference = (weights[0] - weights[1]).abs()
            rows.append({"dtype": str(dtype), "updates": updates,
                         "max_abs_weight_difference": difference.max().item(),
                         "mean_abs_weight_difference": difference.mean().item()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "accumulation_check.csv", index=False)


if __name__ == "__main__":
    main()
