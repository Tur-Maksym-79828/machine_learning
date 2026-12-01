"""Plot test accuracy against parameters and against latency."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS

PANELS = [("parameters", "Parameters"),
          ("latency_b1_ms", "Latency, batch 1 (ms)"),
          ("latency_b128_ms", "Latency, batch 128 (ms)")]


def main():
    data = pd.read_csv(RESULTS / "costs.csv").merge(
        pd.read_csv(RESULTS / "accuracy.csv"), on="model")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, (column, label) in zip(axes, PANELS):
        for (_, row), marker in zip(data.iterrows(), "os^"):
            axis.scatter(row[column], row["test_accuracy"], s=80,
                         marker=marker, label=row["model"])
        axis.set_xlabel(label)
        axis.set_xlim(0, data[column].max() * 1.15)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "tradeoffs.png", dpi=150)


if __name__ == "__main__":
    main()
