"""torch.profiler breakdown of one epoch and the num_workers study."""
import statistics
import time

import pandas as pd
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function

from core import (RESULTS, build_model, load_config, load_datasets, set_seeds,
                  train_loader)

WORKERS = [0, 1, 2, 4, 8]
REPEATS = 5
PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def step(model, optimizer, x, y):
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()


def timed_pass(batches, action):
    started = time.perf_counter()
    for x, y in batches:
        action(x, y)
    return time.perf_counter() - started


def worker_study(config, train_set):
    """Epoch time (loading + training) and loading-only time per worker count."""
    rows = []
    for workers in WORKERS:
        set_seeds(config["seed"])
        generator = torch.Generator().manual_seed(config["seed"])
        loader = train_loader(train_set, config["batch_size"], workers, generator)
        model = build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        train = lambda x, y: step(model, optimizer, x, y)
        first = timed_pass(loader, train)  # warm-up, includes worker start-up
        epochs = [timed_pass(loader, train) for _ in range(REPEATS)]
        loading = [timed_pass(loader, lambda x, y: None) for _ in range(REPEATS)]
        rows.append({"num_workers": workers, "first_epoch_s": first,
                     "epoch_s_median": statistics.median(epochs),
                     "epoch_s_min": min(epochs), "epoch_s_max": max(epochs),
                     "loading_only_s_median": statistics.median(loading)})
        print(rows[-1], flush=True)
        del loader

    # compute only: the same steps on batches that are already in memory
    set_seeds(config["seed"])
    batches = list(train_loader(train_set, config["batch_size"], 0,
                                torch.Generator().manual_seed(config["seed"])))
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train = lambda x, y: step(model, optimizer, x, y)
    timed_pass(batches, train)
    compute = [timed_pass(batches, train) for _ in range(REPEATS)]
    pd.Series({"compute_only_s_median": statistics.median(compute),
               "torch_threads": torch.get_num_threads()}).to_csv(
        RESULTS / "compute_only.csv", header=["value"])
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "num_workers.csv", index=False)
    return table


def profile_epoch(config, train_set, workers):
    set_seeds(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    loader = train_loader(train_set, config["batch_size"], workers, generator)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for x, y in loader:  # warm-up epoch, not profiled
        step(model, optimizer, x, y)

    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        started = time.perf_counter()
        with record_function("data_loading"):
            iterator = iter(loader)
        while True:
            with record_function("data_loading"):
                batch = next(iterator, None)
            if batch is None:
                break
            x, y = batch
            optimizer.zero_grad()
            with record_function("forward"):
                loss = nn.functional.cross_entropy(model(x), y)
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer_step"):
                optimizer.step()
        wall = time.perf_counter() - started

    averages = {event.key: event for event in profiler.key_averages()}
    rows = [{"num_workers": workers, "phase": phase,
             "seconds": averages[phase].cpu_time_total / 1e6} for phase in PHASES]
    rows.append({"num_workers": workers, "phase": "other",
                 "seconds": wall - sum(row["seconds"] for row in rows)})
    for row in rows:
        row["share_percent"] = 100 * row["seconds"] / wall
    top = profiler.key_averages().table(sort_by="self_cpu_time_total",
                                        row_limit=15)
    (RESULTS / f"profile_ops_workers{workers}.txt").write_text(top, encoding="utf-8")
    return rows


def main():
    config = load_config()
    RESULTS.mkdir(exist_ok=True)
    train_set, _, _ = load_datasets()
    table = worker_study(config, train_set)
    best = int(table.loc[table["epoch_s_median"].idxmin(), "num_workers"])
    rows = []
    for workers in sorted({0, best}):
        rows += profile_epoch(config, train_set, workers)
    profile_table = pd.DataFrame(rows)
    profile_table.to_csv(RESULTS / "profile_breakdown.csv", index=False)
    print(profile_table.to_string(index=False))
    print(f"best num_workers: {best}")


if __name__ == "__main__":
    main()
