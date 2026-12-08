"""One benchmark run in a fresh process. Prints one line of JSON.

    python lab09/src/worker.py RUNTIME BATCH THREADS WARMUP REPS

Libraries are imported inside, so each runtime pays only its own cold start.
"""
import json
import sys
import time

import numpy as np
import psutil

from bench_common import CHECKPOINT, CPU_ORDER, IMAGES, ONNX_MODEL, build_model


def main():
    runtime = sys.argv[1]
    batch, threads, warmup, reps = map(int, sys.argv[2:6])
    psutil.Process().cpu_affinity(CPU_ORDER[:threads])
    x = np.load(IMAGES)[:batch]

    started = time.perf_counter()
    if runtime == "torch":
        import torch
    else:
        import onnxruntime
    imported = time.perf_counter()

    if runtime == "torch":
        torch.manual_seed(42)
        torch.set_num_threads(threads)
        model = build_model()
        model.load_state_dict(
            torch.load(CHECKPOINT, weights_only=False)["state_dict"])
        model.eval()
        tensor = torch.from_numpy(x)
        context = torch.inference_mode()
        context.__enter__()

        def call():
            return model(tensor)
    else:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        session = onnxruntime.InferenceSession(
            str(ONNX_MODEL), options, providers=["CPUExecutionProvider"])

        def call():
            return session.run(None, {"image": x})
    loaded = time.perf_counter()

    def timed():
        t = time.perf_counter()
        call()
        return 1000 * (time.perf_counter() - t)

    print(json.dumps({
        "import_ms": 1000 * (imported - started),
        "load_ms": 1000 * (loaded - imported),
        "warmup_ms": [timed() for _ in range(warmup)],
        "times_ms": [timed() for _ in range(reps)]}))


if __name__ == "__main__":
    main()
