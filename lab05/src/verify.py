"""Compare the engine with PyTorch autograd and with central differences.

Expression: ((a*b + c)**2).relu().sum()
"""
import numpy as np
import pandas as pd
import torch

from common import RESULTS, set_seeds
from engine import Value, total

SIZE = 5
EPS = 1e-6
LIMIT = 1e-6


def with_engine(a, b, c):
    va, vb, vc = ([Value(x) for x in array] for array in (a, b, c))
    out = total([((x * y + z) ** 2).relu() for x, y, z in zip(va, vb, vc)])
    out.backward()
    return out.data, np.array([[v.grad for v in group] for group in (va, vb, vc)])


def with_torch(a, b, c):
    ta, tb, tc = (torch.tensor(x, dtype=torch.float64, requires_grad=True)
                  for x in (a, b, c))
    out = ((ta * tb + tc) ** 2).relu().sum()
    out.backward()
    return out.item(), np.array([t.grad.numpy() for t in (ta, tb, tc)])


def numerical(a, b, c):
    def f(x):
        return float(np.maximum((x[0] * x[1] + x[2]) ** 2, 0).sum())

    x = np.array([a, b, c], dtype=np.float64)
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = EPS
        grad[index] = (f(x + step) - f(x - step)) / (2 * EPS)
    return grad


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    a, b, c = np.random.uniform(-2, 2, (3, SIZE))
    out_e, grad_e = with_engine(a, b, c)
    out_t, grad_t = with_torch(a, b, c)
    grad_n = numerical(a, b, c)

    rows = [{"input": f"{name}[{i}]", "value": (a, b, c)[k][i],
             "engine": grad_e[k, i], "pytorch": grad_t[k, i],
             "numerical": grad_n[k, i]}
            for k, name in enumerate("abc") for i in range(SIZE)]
    pd.DataFrame(rows).to_csv(RESULTS / "gradient_check.csv", index=False)

    summary = pd.Series({
        "output_engine": out_e,
        "output_pytorch": out_t,
        "max_abs_diff_engine_pytorch": np.abs(grad_e - grad_t).max(),
        "max_abs_diff_engine_numerical": np.abs(grad_e - grad_n).max(),
        "max_abs_diff_pytorch_numerical": np.abs(grad_t - grad_n).max(),
    })
    summary.to_csv(RESULTS / "verification.csv", header=["value"])
    print(pd.DataFrame(rows).to_string(index=False))
    print(summary.to_string())
    assert summary.filter(like="max_abs").max() < LIMIT
    print(f"PASS: all differences below {LIMIT}")


if __name__ == "__main__":
    main()
