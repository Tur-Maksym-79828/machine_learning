"""Latency, on-disk size, sparse kernels, energy and plots for all saved models.

    python lab07/src/measure.py        (run on an otherwise idle machine)
"""
import gzip
import io
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (MODELS, RESULTS, load_data, load_model, macs,
                    nonzero_parameters, parameters, serialized_bytes,
                    set_seeds, weight_layers)

ROUNDS, ENERGY_SECONDS = 5, 20
ENERGY_MODELS = ["baseline", "global_90", "structured_50", "student_plain",
                 "student_distilled"]


def timed(function, runs):
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        function()
        times.append(time.perf_counter() - started)
    return times


@torch.inference_mode()
def latencies(models, X):
    """Interleaved rounds, so that slow phases of the laptop hit every model."""
    samples = {name: {1: [], 128: []} for name in models}
    for _ in range(ROUNDS):
        for name, model in models.items():
            for batch, runs in ((1, 20), (128, 4)):
                x = X[:batch]
                model(x)                                    # warm-up
                samples[name][batch] += timed(lambda: model(x), runs)
    return {name: {b: 1000 * pd.Series(t).median() for b, t in s.items()}
            for name, s in samples.items()}


def to_coo(tensor):
    return tensor.to_sparse()


def to_csr32(tensor):
    """CSR with 32-bit indices of the weight viewed as a matrix."""
    csr = tensor.reshape(tensor.shape[0], -1).to_sparse_csr()
    return {"shape": tensor.shape, "values": csr.values().clone(),
            "columns": csr.col_indices().to(torch.int32),
            "rows": csr.crow_indices().to(torch.int32)}


def sizes(model):
    state = model.state_dict()
    out = {"dense_bytes": serialized_bytes(state)}
    for label, convert in (("coo_bytes", to_coo), ("csr_bytes", to_csr32)):
        out[label] = serialized_bytes(
            {k: convert(v) if v.dim() > 1 else v for k, v in state.items()})
    buffer = io.BytesIO()
    torch.save(state, buffer)
    out["dense_gzip_bytes"] = len(gzip.compress(buffer.getvalue()))
    return out


@torch.inference_mode()
def sparse_kernels():
    """The largest linear layer: dense kernel against the CSR kernel."""
    rows = []
    for name in ["global_00", "layerwise_50", "layerwise_75", "layerwise_90",
                 "layerwise_95"]:
        layer = weight_layers(load_model(name))[-2]
        dense = layer.weight.detach()
        sparse = dense.to_sparse_csr()
        for batch in (1, 128):
            x = torch.randn(dense.shape[1], batch)
            samples = {"dense": [], "csr": []}
            for _ in range(ROUNDS):
                for kind, weight in (("dense", dense), ("csr", sparse)):
                    torch.mm(weight, x)
                    samples[kind] += timed(lambda: torch.mm(weight, x), 20)
            rows.append({
                "model": name, "batch": batch,
                "layer_sparsity": 1 - int(dense.count_nonzero()) / dense.numel(),
                **{f"{k}_ms": 1000 * pd.Series(v).median() for k, v in samples.items()}})
    return pd.DataFrame(rows)


@torch.inference_mode()
def energy(models, X):
    """CodeCarbon estimate (not a power meter) for single-image inference."""
    from codecarbon import OfflineEmissionsTracker
    rows = []
    x = X[:1]
    for name in ENERGY_MODELS:
        model = models[name]
        # the country only affects CO2, which is not reported
        tracker = OfflineEmissionsTracker(
            country_iso_code="USA", save_to_file=False, log_level="error",
            measure_power_secs=1)
        tracker.start()
        images, end = 0, time.perf_counter() + ENERGY_SECONDS
        while time.perf_counter() < end:
            model(x)
            images += 1
        tracker.stop()
        data = tracker.final_emissions_data
        joules = (data.cpu_energy + data.ram_energy) * 3.6e6
        rows.append({"model": name, "images": images, "duration_s": data.duration,
                     "cpu_ram_joules": joules,
                     "mean_power_w": joules / data.duration,
                     "mj_per_image": 1000 * joules / images})
    return pd.DataFrame(rows)


def plots(table):
    pruned = pd.read_csv(RESULTS / "pruning.csv")
    full = pruned.loc[pruned["model"] == "baseline", "parameters"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method, marker in (("global", "o-"), ("layerwise", "s--"),
                           ("structured", "^-")):
        group = pruned[pruned["method"] == method]
        axes[0].plot(group["target"], group["test_accuracy"], marker, label=method)
        axes[1].plot(1 - group["nonzero_parameters"] / full,
                     group["test_accuracy"], marker, label=method)
    axes[0].set_xlabel("Target (share of weights, or of filters for structured)")
    axes[1].set_xlabel("Share of parameters removed or zeroed")
    for axis in axes:
        axis.set_ylabel("Test accuracy after fine-tuning")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_vs_sparsity.png", dpi=150)

    fig, axis = plt.subplots(figsize=(7, 4))
    group = table[table["model"].str.startswith("global_")]
    x = [int(n.split("_")[1]) / 100 for n in group["model"]]
    for column in ("dense_bytes", "dense_gzip_bytes", "coo_bytes", "csr_bytes"):
        axis.plot(x, group[column] / 1e6, "o-", label=column.replace("_bytes", ""))
    axis.set(xlabel="Global sparsity", ylabel="File size (MB)")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "size_vs_sparsity.png", dpi=150)


def main():
    set_seeds()
    X = load_data()["test"][0]
    names = sorted(p.stem for p in MODELS.glob("*.pt"))
    models = {name: load_model(name) for name in names}
    times = latencies(models, X)
    rows = []
    for name, model in models.items():
        dense, nonzero = macs(model)
        rows.append({"model": name, "parameters": parameters(model),
                     "nonzero_parameters": nonzero_parameters(model),
                     "dense_macs": dense, "nonzero_macs": nonzero,
                     "latency_ms_batch1": times[name][1],
                     "latency_ms_batch128": times[name][128], **sizes(model)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "measurements.csv", index=False)
    sparse_kernels().to_csv(RESULTS / "sparse_kernel.csv", index=False)
    energy(models, X).to_csv(RESULTS / "energy.csv", index=False)
    (RESULTS / "hardware.txt").write_text(f"torch threads: {torch.get_num_threads()}\n")
    plots(table)
    print("DONE measure")


if __name__ == "__main__":
    main()
