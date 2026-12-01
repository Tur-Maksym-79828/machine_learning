"""Check the forward pass, the untrained loss and the analytic gradients."""
import numpy as np
import pandas as pd

from nn import (RESULTS, WIDTHS, backward, forward, init_params, load_data,
                loss_of, set_seeds)

EPS = 1e-5
N_WEIGHTS = 10
THRESHOLD = 1e-6
BATCH = 32


def gradient_check(params, X, Y):
    """Compare analytic gradients with central differences at random weights.

    Weights fed by a pixel that is zero in every sample of the batch have a
    gradient of exactly zero, so checking them would test nothing; they are
    left out of the draw.
    """
    probs, cache = forward(params, X)
    grads = backward(params, cache, probs, Y)

    candidates = []
    for name in ("W1", "W2", "W3"):
        for index in np.ndindex(params[name].shape):
            if name != "W1" or X[:, index[0]].any():
                candidates.append((name, index))

    rows = []
    for pick in np.random.choice(len(candidates), N_WEIGHTS, replace=False):
        name, index = candidates[pick]
        original = params[name][index]
        params[name][index] = original + EPS
        plus = loss_of(params, X, Y)
        params[name][index] = original - EPS
        minus = loss_of(params, X, Y)
        params[name][index] = original

        analytic = grads[name][index]
        numerical = (plus - minus) / (2 * EPS)
        scale = abs(analytic) + abs(numerical)
        error = abs(analytic - numerical) / scale if scale > 0 else 0.0
        rows.append({
            "weight": f"{name}[{index[0]},{index[1]}]",
            "analytic": analytic,
            "numerical": numerical,
            "relative_error": error,
            "pass": error < THRESHOLD,
        })
    return pd.DataFrame(rows)


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    X_train, X_test, Y_train, _ = load_data()
    print(f"train={X_train.shape} test={X_test.shape}")

    summary, tables = [], []
    for width in WIDTHS:
        params = init_params(width)
        probs, _ = forward(params, X_train)
        row_error = np.abs(probs.sum(axis=1) - 1).max()
        assert probs.shape == (len(X_train), 10)
        assert row_error < 1e-6
        loss = loss_of(params, X_train, Y_train)

        table = gradient_check(params, X_train[:BATCH], Y_train[:BATCH])
        passed = int(table["pass"].sum())
        table.insert(0, "width", width)
        tables.append(table)
        summary.append({
            "width": width,
            "output_shape": str(probs.shape),
            "max_row_sum_error": row_error,
            "untrained_loss": round(loss, 4),
            "ln10": round(np.log(10), 4),
            "gradients_passed": f"{passed}/{N_WEIGHTS}",
            "max_relative_error": table["relative_error"].max(),
        })

    summary = pd.DataFrame(summary)
    details = pd.concat(tables)
    summary.to_csv(RESULTS / "sanity_checks.csv", index=False)
    details.to_csv(RESULTS / "gradient_check.csv", index=False)
    print(details.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
