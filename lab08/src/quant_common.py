"""Shared helpers for Lab 8. Models and data come from Lab 7."""
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from common import (MODELS, accuracy, load_data, load_model,  # noqa: E402,F401
                    parameters, serialized_bytes, set_seeds, weight_layers)

RESULTS = ROOT / "lab08" / "results"
ONNX_DIR = ROOT / "data" / "lab08_onnx"
for folder in (RESULTS, ONNX_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# fbgemm: the x86 backend for Intel and AMD processors
BACKEND = "fbgemm"
SOURCES = {"baseline": "baseline", "pruned": "structured_50",
           "distilled": "student_distilled"}


def dynamic_quantize(model):
    """int8 weights for the linear layers; activations are scaled at run time."""
    torch.backends.quantized.engine = BACKEND
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calibration):
    """int8 weights and activations, with ranges observed on `calibration`."""
    torch.backends.quantized.engine = BACKEND
    quant = torch.ao.quantization
    layers = [copy.deepcopy(m) for m in model]
    wrapped = nn.Sequential(quant.QuantStub(), *layers, quant.DeQuantStub()).eval()
    pairs = [[str(i), str(i + 1)] for i, m in enumerate(wrapped[:-1])
             if isinstance(m, (nn.Conv2d, nn.Linear))
             and isinstance(wrapped[i + 1], nn.ReLU)]
    quant.fuse_modules(wrapped, pairs, inplace=True)
    wrapped.qconfig = quant.get_default_qconfig(BACKEND)
    quant.prepare(wrapped, inplace=True)
    with torch.inference_mode():
        for batch in calibration.split(50):
            wrapped(batch)
    quant.convert(wrapped, inplace=True)
    return wrapped


def calibration_images(X_train, n=500):
    index = torch.randperm(len(X_train),
                           generator=torch.Generator().manual_seed(42))[:n]
    return X_train[index]


def latencies(functions, X, rounds=5):
    """Median ms at batch 1 and 128 for {name: callable}, in interleaved rounds."""
    samples = {name: {1: [], 128: []} for name in functions}
    for _ in range(rounds):
        for name, function in functions.items():
            for batch, runs in ((1, 20), (128, 4)):
                x = X[:batch]
                function(x)                                   # warm-up
                for _ in range(runs):
                    started = time.perf_counter()
                    function(x)
                    samples[name][batch].append(time.perf_counter() - started)
    return {name: {batch: 1000 * pd.Series(t).median() for batch, t in s.items()}
            for name, s in samples.items()}
