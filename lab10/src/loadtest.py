"""Load test of the running service with Locust at 1, 10, 50 and 100 concurrent users.

    python lab10/src/loadtest.py        (laptop plugged in, other applications closed)

Each level starts a fresh server, drives it for DURATION seconds, and drops the
first WARMUP seconds. Server on logical processors 0, 2, 4; Locust on processor 6.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / "results"
WORK = ROOT / "data" / "lab10"
LEVELS = [1, 10, 50, 100]
DURATION = int(os.environ.get("LAB10_LOAD_SECONDS", 40))
WARMUP = DURATION // 4
PORT = 8000
SERVER_CPUS, LOCUST_CPUS = [0, 2, 4], [6]
MAX_LOAD_PERCENT = 15


def check_conditions():
    battery = psutil.sensors_battery()
    plugged = battery is None or battery.power_plugged
    load = psutil.cpu_percent(interval=10)
    text = (f"time: {time.strftime('%Y-%m-%d %H:%M')}\n"
            f"plugged in: {plugged}\nprocessor load before start: {load}%\n"
            f"server on CPUs {SERVER_CPUS}, Locust on CPUs {LOCUST_CPUS}, "
            f"{DURATION} s per level, first {WARMUP} s dropped\n")
    print(text, flush=True)
    if not plugged or load > MAX_LOAD_PERCENT:
        raise SystemExit("conditions of the protocol are not met")
    (RESULTS / "loadtest_conditions.txt").write_text(text, encoding="utf-8")


def wait_for_health():
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("server did not start")


def run_level(users):
    log_path = WORK / f"requests_{users}.jsonl"
    out_path = WORK / f"samples_{users}.json"
    log_path.unlink(missing_ok=True)
    env = {**os.environ, "LAB10_LOG_PATH": str(log_path), "LAB10_ORT_THREADS": "1"}
    server = subprocess.Popen(
        [sys.executable, "-W", "ignore", "-m", "uvicorn", "app:app",
         "--app-dir", str(LAB / "src"), "--port", str(PORT),
         "--log-level", "warning"], env=env)
    try:
        psutil.Process(server.pid).cpu_affinity(SERVER_CPUS)
        wait_for_health()
        locust = subprocess.Popen(
            [sys.executable, "-W", "ignore", "-m", "locust", "-f",
             str(LAB / "src" / "locustfile.py"), "--headless", "-u", str(users),
             "-r", str(users), "-t", f"{DURATION}s",
             "--host", f"http://127.0.0.1:{PORT}", "--only-summary"],
            env={**env, "LOCUST_OUT": str(out_path)},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        psutil.Process(locust.pid).cpu_affinity(LOCUST_CPUS)
        locust.wait()
    finally:
        server.terminate()
        server.wait()

    samples = np.array(json.loads(out_path.read_text()), dtype=float)
    start = samples[:, 0].min() + WARMUP
    kept = samples[samples[:, 0] >= start]
    latency, ok = kept[:, 1], kept[:, 2] == 1
    span = kept[:, 0].max() - kept[:, 0].min()
    served = [json.loads(line)["latency_ms"] for line in log_path.open()
              if json.loads(line)["status"] == 200]
    served = served[len(served) - len(kept):]           # the same window, approximately
    p50, p95, p99 = np.percentile(latency, [50, 95, 99])
    return {"users": users, "requests": len(kept), "failures": int((~ok).sum()),
            "requests_per_s": len(kept) / span, "mean_ms": latency.mean(),
            "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "max_ms": latency.max(),
            "server_handler_p50_ms": float(np.percentile(served, 50)),
            "server_handler_p99_ms": float(np.percentile(served, 99))}


def main():
    RESULTS.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if os.environ.get("LAB10_SKIP_CHECK") != "1":
        check_conditions()
    rows = []
    for users in LEVELS:
        rows.append(run_level(users))
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "loadtest.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
