"""Time the forward and backward passes separately (median of 100 runs)."""
import statistics
import time

import pandas as pd

from nn import (RESULTS, WIDTHS, backward, forward, init_params, load_data,
                set_seeds)

RUNS = 100


def median_us(action):
    action()  # warm-up
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e6


def macs(width, batch):
    """Multiply-accumulate operations in the matrix products of each pass."""
    fwd = batch * (64 * width + width * width + width * 10)
    # three weight gradients plus two products that carry the error back
    bwd = fwd + batch * (width * 10 + width * width)
    return fwd, bwd


def matmuls(params, cache, probs):
    """Only the matrix products of each pass, without activations or biases."""
    X, _, h1, _, h2, _ = cache
    W1, W2, W3 = params["W1"], params["W2"], params["W3"]
    d = probs  # stands in for the error signals: same shapes, same cost

    def fwd():
        X @ W1, h1 @ W2, h2 @ W3

    def bwd():
        h2.T @ d, d @ W3.T, h1.T @ h2, h2 @ W2.T, X.T @ h1

    return fwd, bwd


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    X_train, _, Y_train, _ = load_data()
    rows = []
    for width in WIDTHS:
        for batch in (32, len(X_train)):
            params = init_params(width)
            X, Y = X_train[:batch], Y_train[:batch]
            probs, cache = forward(params, X)
            fwd_us = median_us(lambda: forward(params, X))
            bwd_us = median_us(lambda: backward(params, cache, probs, Y))
            fwd_mm, bwd_mm = matmuls(params, cache, probs)
            fwd_mm_us, bwd_mm_us = median_us(fwd_mm), median_us(bwd_mm)
            fwd_macs, bwd_macs = macs(width, batch)
            rows.append({
                "width": width,
                "batch": batch,
                "forward_us": round(fwd_us, 1),
                "backward_us": round(bwd_us, 1),
                "time_ratio": round(bwd_us / fwd_us, 2),
                "forward_matmul_us": round(fwd_mm_us, 1),
                "backward_matmul_us": round(bwd_mm_us, 1),
                "forward_macs": fwd_macs,
                "backward_macs": bwd_macs,
                "mac_ratio": round(bwd_macs / fwd_macs, 2),
            })
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "timing.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
