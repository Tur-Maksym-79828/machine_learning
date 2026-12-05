"""Seeds, paths and timing helpers."""
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def median_time(action, runs, warmup=1):
    """Median duration in seconds after the warm-up calls."""
    for _ in range(warmup):
        action()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)
