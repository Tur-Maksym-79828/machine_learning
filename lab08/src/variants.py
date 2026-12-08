"""Dynamic and static quantization, ONNX export and the comparison of variants.

    python lab08/src/variants.py        (after lab07, on an otherwise idle machine)
"""
import json
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import psutil
import torch

from quant_common import (BACKEND, ONNX_DIR, RESULTS, SOURCES, accuracy,
                          calibration_images, dynamic_quantize, latencies,
                          load_data, load_model, parameters, serialized_bytes,
                          set_seeds, static_quantize)

TOLERANCE = 1e-4
ROUNDS = 5
# One logical processor on each performance core of the i5-12450HX. Without
# pinning, Windows moves threads between fast and efficient cores and the same
# model can measure several times slower. Adjust for another processor.
PINNED_CPUS = [0, 2, 4, 6]
ORT_SUFFIX = " (ONNX Runtime)"
QUANTIZED = {"static quant": "baseline", "pruned + quant": "pruned",
             "distilled + quant": "distilled"}


def build(name, calibration):
    """The PyTorch model of one variant."""
    if name in SOURCES:
        return load_model(SOURCES[name])
    if name == "dynamic quant":
        return dynamic_quantize(load_model(SOURCES["baseline"]))
    return static_quantize(load_model(SOURCES[QUANTIZED[name]]), calibration)


def open_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    session = ort.InferenceSession(str(path), options,
                                   providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, {"image": x.numpy()})[0]


def measure_one(name):
    """Run in a fresh process: time one variant and print the result as JSON."""
    psutil.Process().cpu_affinity(PINNED_CPUS)
    torch.set_num_threads(len(PINNED_CPUS))
    data = load_data()
    if name.endswith(ORT_SUFFIX):
        function = open_session(ONNX_DIR / f"{name.removesuffix(ORT_SUFFIX)}.onnx")
    else:
        model = build(name, calibration_images(data["train"][0]))
        function = torch.inference_mode()(model.forward)
    time.sleep(1)           # let the threads used for loading go idle
    print(json.dumps(latencies({name: function}, data["test"][0], rounds=1)[name]))


def isolated_latencies(names):
    """One process per variant and round, so thread pools cannot interfere."""
    samples = {name: [] for name in names}
    for _ in range(ROUNDS):
        for name in names:
            output = subprocess.run(
                [sys.executable, "-W", "ignore", __file__, "--measure", name],
                capture_output=True, text=True, check=True).stdout
            samples[name].append(json.loads(output.strip().splitlines()[-1]))
    return {name: pd.DataFrame(rows) for name, rows in samples.items()}


def export_onnx(model, name):
    path = ONNX_DIR / f"{name}.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(path),
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17)
    onnx.checker.check_model(onnx.load(str(path)))
    return path, open_session(path)


@torch.inference_mode()
def compare(model, run, X):
    """Largest difference between PyTorch and ONNX Runtime over all of X."""
    largest, same, total = 0.0, 0, 0
    for batch in X.split(500):
        reference, output = model(batch).numpy(), run(batch)
        largest = max(largest, float(np.abs(reference - output).max()))
        same += int((reference.argmax(1) == output.argmax(1)).sum())
        total += len(batch)
    return largest, same / total


def calibration_study(model, data):
    """The same static quantization with calibration sets that are not typical."""
    X, y = data["train"]
    random = calibration_images(X)
    background = (0 - 0.2860) / 0.3530
    sets = {
        "500 random training images": random,
        "500 images of one class (Trouser)": X[y == 1][:500],
        "random images at 25% brightness": (random - background) * 0.25 + background,
        "uniform noise in the pixel range":
            (torch.rand(500, 1, 28, 28) - 0.2860) / 0.3530}
    rows = [{"calibration": name,
             "test_accuracy": accuracy(static_quantize(model, images), data["test"])}
            for name, images in sets.items()]
    pd.DataFrame(rows).to_csv(RESULTS / "calibration.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    set_seeds()
    data = load_data()
    X_test = data["test"][0]
    calibration = calibration_images(data["train"][0])

    floats = {key: load_model(source) for key, source in SOURCES.items()}
    names = [*SOURCES, "dynamic quant", *QUANTIZED]
    models = {name: build(name, calibration) for name in names}

    onnx_rows, onnx_runs, onnx_sizes = [], {}, {}
    for name, model in floats.items():
        path, run = export_onnx(model, name)
        difference, agreement = compare(model, run, X_test)
        onnx_runs[name], onnx_sizes[name] = run, path.stat().st_size
        onnx_rows.append({"model": name, "images": len(X_test),
                          "max_abs_difference": difference,
                          "within_1e-4": difference < TOLERANCE,
                          "same_prediction_share": agreement,
                          "onnx_bytes": path.stat().st_size})

    all_names = names + [f"{name}{ORT_SUFFIX}" for name in onnx_runs]
    times = isolated_latencies(all_names)

    accuracies = {name: accuracy(model, data["test"])
                  for name, model in models.items()}
    rows = []
    for name in all_names:
        source = name.removesuffix(ORT_SUFFIX)
        onnx_variant = name != source
        rows.append({
            "variant": name,
            "runtime": "ONNX Runtime" if onnx_variant else "PyTorch",
            "test_accuracy": accuracies[source],
            "size_bytes": onnx_sizes[source] if onnx_variant
            else serialized_bytes(models[name].state_dict()),
            **{f"latency_ms_batch{b}": times[name][str(b)].median()
               for b in (1, 128)},
            **{f"batch{b}_{stat}": getattr(times[name][str(b)], stat)()
               for b in (1, 128) for stat in ("min", "max")}})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "variants.csv", index=False)
    pd.DataFrame(onnx_rows).to_csv(RESULTS / "onnx_check.csv", index=False)
    (RESULTS / "backend.txt").write_text(
        f"quantized engine: {BACKEND}\n"
        f"supported engines: {torch.backends.quantized.supported_engines}\n"
        f"latency: {len(PINNED_CPUS)} threads pinned to CPUs {PINNED_CPUS}\n"
        f"parameters: " + str({k: parameters(m) for k, m in floats.items()}) + "\n",
        encoding="utf-8")
    print(table.to_string(index=False))
    print(pd.DataFrame(onnx_rows).to_string(index=False))

    calibration_study(floats["baseline"], data)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    markers = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "*"]
    for marker, row in zip(markers, rows):
        axes[0].scatter(row["latency_ms_batch1"], row["test_accuracy"],
                        marker=marker, s=70, label=row["variant"])
        axes[1].scatter(row["size_bytes"] / 1e6, row["test_accuracy"],
                        marker=marker, s=70, label=row["variant"])
    axes[0].set(xlabel="Latency, one image (ms)", ylabel="Test accuracy")
    axes[1].set(xlabel="File size (MB, log scale)", ylabel="Test accuracy",
                xscale="log")
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_latency_size.png", dpi=150)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        measure_one(sys.argv[2])
    else:
        main()
