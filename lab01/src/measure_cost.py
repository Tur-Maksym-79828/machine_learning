"""Measure training time, latency, model size and peak memory for both models.

Memory is measured in a fresh process per (model, phase), so one model's
allocations cannot leak into another model's numbers.
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time

import joblib
import pandas as pd
import psutil

from common import MODELS, RESULTS, load_split, set_seeds

TRAIN_RUNS = 5
INFERENCE_RUNS = 100
MEMORY_WINDOW_S = 2.0
MB = 1024 * 1024


class PeakRSS:
    """Sample the process RSS in a background thread and keep the maximum."""

    def __enter__(self):
        self.process = psutil.Process()
        self.start = self.peak = self.process.memory_info().rss
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.done.wait(0.001):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def repeat_for(seconds, action):
    """Repeat a short action so that the sampler is sure to observe it."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        action()


def memory_worker(name, phase):
    set_seeds()
    X_train, X_test, y_train, _ = load_split()
    if phase == "train":
        with PeakRSS() as mem:
            repeat_for(MEMORY_WINDOW_S, lambda: MODELS[name]().fit(X_train, y_train))
    else:
        sample = X_test[:1]
        with PeakRSS() as mem:
            model = joblib.load(RESULTS / f"model_{name}.joblib")
            repeat_for(MEMORY_WINDOW_S, lambda: model.predict(sample))
    print(json.dumps({"start_mb": mem.start / MB, "peak_mb": mem.peak / MB}))


def measure_memory(name, phase):
    output = subprocess.run(
        [sys.executable, __file__, "--memory", name, phase],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def timed(action):
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    X_train, X_test, y_train, _ = load_split()
    sample = X_test[:1]
    rows, raw = [], {}

    for name, build in MODELS.items():
        build().fit(X_train, y_train)  # warm-up
        train_times = [timed(lambda: build().fit(X_train, y_train)) for _ in range(TRAIN_RUNS)]

        model = build().fit(X_train, y_train)
        model.predict(sample)  # warm-up
        latencies = [timed(lambda: model.predict(sample)) for _ in range(INFERENCE_RUNS)]

        path = RESULTS / f"model_{name}.joblib"
        joblib.dump(model, path)
        size = os.path.getsize(path)

        train_mem = measure_memory(name, "train")
        infer_mem = measure_memory(name, "inference")

        rows.append({
            "model": name,
            "train_time_ms_median": round(statistics.median(train_times) * 1000, 3),
            "inference_ms_median": round(statistics.median(latencies) * 1000, 4),
            "model_size_bytes": size,
            "model_size_kb": round(size / 1024, 2),
            "train_start_rss_mb": round(train_mem["start_mb"], 1),
            "train_peak_rss_mb": round(train_mem["peak_mb"], 1),
            "inference_start_rss_mb": round(infer_mem["start_mb"], 1),
            "inference_peak_rss_mb": round(infer_mem["peak_mb"], 1),
        })
        raw[name] = {
            "train_times_s": train_times,
            "inference_times_s": latencies,
        }

    # The manual asks for results/model.joblib: keep the linear model under that name.
    shutil.copyfile(RESULTS / "model_logreg.joblib", RESULTS / "model.joblib")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "system_cost.csv", index=False)
    (RESULTS / "raw_timings.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print(table.T.to_string(header=False))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--memory":
        memory_worker(sys.argv[2], sys.argv[3])
    else:
        main()
