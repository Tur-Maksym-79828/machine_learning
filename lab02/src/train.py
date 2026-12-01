"""Train every (width, learning rate) pair, log each epoch and plot the loss."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nn import (RESULTS, WIDTHS, accuracy, backward, forward, init_params,
                load_data, loss_of, set_seeds)

LEARNING_RATES = [0.001, 0.01, 0.1]
EPOCHS = 50
BATCH = 32


def train(width, lr, X, Y):
    set_seeds()  # same initial weights and batch order for every learning rate
    params = init_params(width)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        order = np.random.permutation(len(X))
        for start in range(0, len(X), BATCH):
            batch = order[start:start + BATCH]
            probs, cache = forward(params, X[batch])
            grads = backward(params, cache, probs, Y[batch])
            for name in params:
                params[name] -= lr * grads[name]
        losses.append(loss_of(params, X, Y))
        print(f"W={width} lr={lr} epoch={epoch:2d} loss={losses[-1]:.4f}")
    return params, losses


def main():
    RESULTS.mkdir(exist_ok=True)
    X_train, X_test, Y_train, Y_test = load_data()
    fig, axes = plt.subplots(1, len(WIDTHS), figsize=(11, 4.2), sharey=True)
    log, summary = [], []

    for axis, width in zip(axes, WIDTHS):
        for lr in LEARNING_RATES:
            params, losses = train(width, lr, X_train, Y_train)
            axis.plot(range(1, EPOCHS + 1), losses, label=f"lr = {lr}")
            log += [{"width": width, "lr": lr, "epoch": i, "train_loss": value}
                    for i, value in enumerate(losses, start=1)]
            summary.append({
                "width": width,
                "lr": lr,
                "final_train_loss": round(losses[-1], 4),
                "train_accuracy": round(accuracy(params, X_train, Y_train), 4),
                "test_accuracy": round(accuracy(params, X_test, Y_test), 4),
            })
        axis.set_title(f"Hidden width W = {width}")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[0].set_ylabel("Training cross-entropy loss")
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curves.png", dpi=150)

    pd.DataFrame(log).to_csv(RESULTS / "training_log.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "final_accuracy.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
