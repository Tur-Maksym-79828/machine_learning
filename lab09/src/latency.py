"""Latency percentiles, cold start, batch and thread sweeps, runtime comparison."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from bench_common import REPS, RESULTS, WARMUP, child

RUNS, SWEEP_RUNS = 10, 3
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREADS = [1, 2, 4, 8, 12]
NAMES = {"torch": "PyTorch", "onnx": "ONNX Runtime"}


def run(runtime, batch=1, threads=4):
    return child("worker.py", runtime, batch, threads, WARMUP, REPS)


def single_sample():
    """10 alternating runs of each runtime at batch 1."""
    rows, cold, samples = [], [], []
    for index in range(1, RUNS + 1):
        order = ["torch", "onnx"] if index % 2 else ["onnx", "torch"]
        for runtime in order:
            result = run(runtime)
            times = np.array(result["times_ms"])
            p50, p95, p99 = np.percentile(times, [50, 95, 99])
            rows.append({"runtime": NAMES[runtime], "run": index, "p50_ms": p50,
                         "p95_ms": p95, "p99_ms": p99, "max_ms": times.max()})
            cold.append({"runtime": NAMES[runtime], "run": index,
                         "import_ms": result["import_ms"],
                         "load_ms": result["load_ms"],
                         "first_call_ms": result["warmup_ms"][0],
                         "second_call_ms": result["warmup_ms"][1],
                         "steady_p50_ms": p50})
            samples += [{"runtime": NAMES[runtime], "run": index, "ms": t}
                        for t in times]
    runs, cold = pd.DataFrame(rows), pd.DataFrame(cold)
    samples = pd.DataFrame(samples)
    runs.to_csv(RESULTS / "latency_runs.csv", index=False)
    cold.to_csv(RESULTS / "cold_start.csv", index=False)
    samples.to_csv(RESULTS / "latency_samples.csv", index=False)

    summary = runs.groupby("runtime").agg(
        p50_median=("p50_ms", "median"), p50_min=("p50_ms", "min"),
        p50_max=("p50_ms", "max"), p95_median=("p95_ms", "median"),
        p99_median=("p99_ms", "median"))
    summary.to_csv(RESULTS / "runtime_comparison.csv")
    a, b = (runs.loc[runs["runtime"] == n, "p50_ms"] for n in NAMES.values())
    test = mannwhitneyu(a, b)
    (RESULTS / "runtime_test.txt").write_text(
        f"PyTorch / ONNX Runtime ratio of median p50: {a.median() / b.median():.2f}\n"
        f"ranges overlap: {bool(a.min() <= b.max() and b.min() <= a.max())}\n"
        f"Mann-Whitney U on 10 run p50 values per runtime: U={test.statistic}, "
        f"p={test.pvalue:.2g}\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    upper = samples["ms"].quantile(0.99)
    for axis, (name, group) in zip(axes, samples.groupby("runtime", sort=False)):
        axis.hist(group["ms"].clip(upper=upper), bins=60)
        for q, style in ((50, "-"), (95, "--"), (99, ":")):
            axis.axvline(min(np.percentile(group["ms"], q), upper), color="k",
                         ls=style, label=f"p{q}")
        axis.set(title=f"{name} ({len(group)} calls)", xlabel="Latency (ms)",
                 ylabel="Calls")
        axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_histogram.png", dpi=150)


def median_p50(runtime, batch, threads):
    values = [np.median(run(runtime, batch, threads)["times_ms"])
              for _ in range(SWEEP_RUNS)]
    return {"p50_ms": float(np.median(values)), "min_ms": float(min(values)),
            "max_ms": float(max(values))}


def batch_sweep():
    rows = []
    for runtime in NAMES:
        for batch in BATCHES:
            result = median_p50(runtime, batch, 4)
            rows.append({"runtime": NAMES[runtime], "batch": batch, **result,
                         "images_per_s": 1000 * batch / result["p50_ms"]})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "throughput.csv", index=False)

    fig, axis = plt.subplots(figsize=(7, 4))
    for name, group in table.groupby("runtime", sort=False):
        axis.plot(group["batch"].astype(str), group["images_per_s"], "o-", label=name)
    axis.set(xlabel="Batch size", ylabel="Images per second")
    axis.set_ylim(0)
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput.png", dpi=150)


def thread_sweep():
    rows = []
    for batch in (1, 128):
        for threads in THREADS:
            rows.append({"batch": batch, "threads": threads,
                         **median_p50("torch", batch, threads)})
    table = pd.DataFrame(rows)
    base = table[table["threads"] == 1].set_index("batch")["p50_ms"]
    table["speedup"] = table["batch"].map(base) / table["p50_ms"]
    table["efficiency"] = table["speedup"] / table["threads"]
    table.to_csv(RESULTS / "threads.csv", index=False)

    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(THREADS, THREADS, "k--", label="ideal (linear)")
    for batch, group in table.groupby("batch"):
        axis.plot(group["threads"], group["speedup"], "o-", label=f"batch {batch}")
    axis.set(xlabel="Threads", ylabel="Speed-up over 1 thread", xticks=THREADS)
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threads.png", dpi=150)


def main():
    single_sample()
    print("single-sample done", flush=True)
    batch_sweep()
    print("batch sweep done", flush=True)
    thread_sweep()
    print("thread sweep done", flush=True)


if __name__ == "__main__":
    main()
