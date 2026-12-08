"""Paths and settings shared by the Lab 9 scripts."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "lab09" / "src"
RESULTS = ROOT / "lab09" / "results"
WORK = ROOT / "data" / "lab09"
IMAGES = WORK / "test_images.npy"
ONNX_MODEL = WORK / "baseline.onnx"
CHECKPOINT = ROOT / "project" / "models" / "baseline.pt"

WARMUP, REPS = 10, 100
DEFAULT_CPUS = [0, 2, 4, 6]
# performance cores, efficient cores, then the second hardware threads
CPU_ORDER = [0, 2, 4, 6, 8, 9, 10, 11, 1, 3, 5, 7]


def build_model():
    from torch import nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def child(script, *args):
    """Run a script in a new process and return its last line as JSON."""
    output = subprocess.run(
        [sys.executable, "-W", "ignore", str(SRC / script), *map(str, args)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(output.strip().splitlines()[-1])
