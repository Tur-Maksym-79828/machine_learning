"""Achieved FLOP/s of matrix multiplication and bandwidth of element-wise add."""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

from bench_common import CPU_ORDER, REPS, RESULTS, WARMUP

THREADS = 8                       # one on every physical core
SIZES = [128, 256, 512, 1024, 2048]
ADD_ELEMENTS = [10_000, 100_000, 1_000_000, 10_000_000, 50_000_000]
PUBLISHED_GFLOPS = 307.2          # Intel APP metrics, i5-12450HX (64-bit)
# the same cores do twice as many 32-bit operations; derived, not published
FP32_GFLOPS = 2 * PUBLISHED_GFLOPS
PUBLISHED_BANDWIDTH = 76.8        # GB/s, Intel product specification


def median_time(function, inner=1):
    for _ in range(WARMUP):
        function()
    times = []
    for _ in range(REPS):
        started = time.perf_counter()
        for _ in range(inner):
            function()
        times.append((time.perf_counter() - started) / inner)
    return float(np.median(times))


def measure():
    psutil.Process().cpu_affinity(CPU_ORDER[:THREADS])
    torch.set_num_threads(THREADS)
    torch.manual_seed(42)
    rows = []
    for n in SIZES:
        a, b, out = torch.rand(n, n), torch.rand(n, n), torch.empty(n, n)
        seconds = median_time(lambda: torch.mm(a, b, out=out))
        flops, moved = 2 * n ** 3, 3 * 4 * n * n
        rows.append({"workload": f"matmul {n}x{n}", "kind": "matmul", "size": n,
                     "ms": 1000 * seconds, "working_set_mb": moved / 1e6,
                     "gflops": flops / seconds / 1e9,
                     "gb_per_s": moved / seconds / 1e9,
                     "flop_per_byte": flops / moved})
    for n in ADD_ELEMENTS:
        a, b, out = torch.rand(n), torch.rand(n), torch.empty(n)
        seconds = median_time(lambda: torch.add(a, b, out=out),
                              inner=max(1, 1_000_000 // n))
        moved = 3 * 4 * n
        rows.append({"workload": f"add {n:,}", "kind": "add", "size": n,
                     "ms": 1000 * seconds, "working_set_mb": moved / 1e6,
                     "gflops": n / seconds / 1e9,
                     "gb_per_s": moved / seconds / 1e9,
                     "flop_per_byte": n / moved})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "roofline.csv", index=False)
    print(table.to_string(index=False))
    return table


def plot(table):
    x = np.logspace(np.log10(0.05), np.log10(600), 200)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    axis.plot(x, np.minimum(FP32_GFLOPS, x * PUBLISHED_BANDWIDTH), "k-",
              label="roof: 614.4 GFLOP/s (FP32, derived), 76.8 GB/s")
    axis.axhline(PUBLISHED_GFLOPS, color="gray", ls="--",
                 label="published 307.2 GFLOPS (FP64)")
    for kind, marker in (("matmul", "o"), ("add", "s")):
        group = table[table["kind"] == kind]
        axis.scatter(group["flop_per_byte"], group["gflops"], marker=marker,
                     label=kind)
        for _, row in group.iterrows():
            axis.annotate(f"{row['size']:,}", (row["flop_per_byte"], row["gflops"]),
                          fontsize=7, xytext=(4, 0), textcoords="offset points")
    axis.set(xscale="log", yscale="log", ylim=(0.1, 1500),
             xlabel="Operational intensity (FLOP per byte)", ylabel="GFLOP/s")
    axis.grid(alpha=0.3, which="both")
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=150)


def main():
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(RESULTS / "roofline.csv"))
    else:
        plot(measure())


if __name__ == "__main__":
    main()
