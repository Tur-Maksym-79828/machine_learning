"""Run all Lab 6 studies; each training run is a separate train.py process.

    python lab06/src/studies.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import torch

from core import MLFLOW_DIR, RESULTS, RUNS, load_config

SRC = Path(__file__).resolve().parent
EXPERIMENT = "lab06"


def script(name, *args):
    subprocess.run([sys.executable, "-W", "ignore", str(SRC / name), *args],
                   check=True)


def train(run_name, **overrides):
    args = [f"--set=run_name={run_name}"]
    args += [f"--set={key.replace('__', '.')}={value}"
             for key, value in overrides.items()]
    script("train.py", *args)
    path = RUNS / run_name / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


def history(run_name):
    return pd.read_csv(RUNS / run_name / "history.csv")


def save_histories(names, filename):
    pd.concat([history(n).assign(run_name=n) for n in names]).to_csv(
        RESULTS / filename, index=False)


def batch_study(workers):
    names = [f"batch{size}" for size in (32, 64, 128, 256, 512)]
    rows = [train(name, batch_size=int(name[5:]), num_workers=workers)
            for name in names]
    pd.DataFrame(rows).to_csv(RESULTS / "batch_size.csv", index=False)
    save_histories(names, "batch_size_history.csv")


def schedule_study(workers):
    rows, names = [], []
    for optimizer, lr in (("adam", 0.001), ("sgd", 0.01)):
        for scheduler in ("step", "cosine", "plateau"):
            names.append(f"{optimizer}_{scheduler}")
            rows.append(train(names[-1], epochs=10, num_workers=workers,
                              optimizer__name=optimizer, optimizer__lr=lr,
                              scheduler__name=scheduler))
    pd.DataFrame(rows).to_csv(RESULTS / "schedules.csv", index=False)
    save_histories(names, "schedules_history.csv")


def accumulation_study(workers):
    names = ["accum_batch256", "accum_batch64x4"]
    rows = [train(names[0], batch_size=256, num_workers=workers),
            train(names[1], batch_size=64, accumulation_steps=4,
                  num_workers=workers)]
    pd.DataFrame(rows).to_csv(RESULTS / "accumulation.csv", index=False)
    save_histories(names, "accumulation_history.csv")
    a, b = (torch.load(RUNS / n / "last.pt", weights_only=False)["model"]
            for n in names)
    pd.Series({
        "max_abs_weight_difference": max((a[k] - b[k]).abs().max().item() for k in a),
        "max_abs_train_loss_difference":
            (history(names[0])["train_loss"] - history(names[1])["train_loss"]).abs().max(),
    }).to_csv(RESULTS / "accumulation_difference.csv", header=["value"])


def resume_study(workers):
    """Uninterrupted 6 epochs against 3 epochs, a process exit, then 3 more.

    Adam with a cosine schedule, so that optimizer and scheduler state matter.
    """
    common = dict(epochs=6, num_workers=workers, scheduler__name="cosine")
    train("resume_reference", **common)
    shutil.rmtree(RUNS / "resume_interrupted", ignore_errors=True)
    train("resume_interrupted", interrupt_after_epoch=3, **common)
    train("resume_interrupted", resume="true", **common)
    reference, resumed = history("resume_reference"), history("resume_interrupted")
    columns = ["epoch", "lr", "train_loss", "val_loss", "val_accuracy"]
    reference[columns].merge(resumed[columns], on="epoch",
                             suffixes=("_uninterrupted", "_resumed")).to_csv(
        RESULTS / "resume.csv", index=False)
    a, b = (torch.load(RUNS / n / "last.pt", weights_only=False)["model"]
            for n in ("resume_reference", "resume_interrupted"))
    pd.Series({"max_abs_weight_difference":
               max((a[k] - b[k]).abs().max().item() for k in a)}).to_csv(
        RESULTS / "resume_difference.csv", header=["value"])


def plots():
    workers = pd.read_csv(RESULTS / "num_workers.csv")
    compute = pd.read_csv(RESULTS / "compute_only.csv", index_col=0)["value"]
    fig, axis = plt.subplots(figsize=(7, 4))
    x = workers["num_workers"].astype(str)
    axis.plot(x, workers["epoch_s_median"], "o-", label="epoch (loading + training)")
    axis.plot(x, workers["loading_only_s_median"], "s-", label="loading only")
    axis.axhline(compute["compute_only_s_median"], ls="--", color="gray",
                 label="training only (batches in memory)")
    axis.set(xlabel="num_workers", ylabel="Seconds per epoch (median of 5)")
    axis.set_ylim(0)
    axis.legend()
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "num_workers.png", dpi=150)

    batch = pd.read_csv(RESULTS / "batch_size.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, (column, label) in zip(axes, [
            ("throughput_samples_s", "Samples per second"),
            ("peak_rss_mb", "Peak memory (MB)"),
            ("test_accuracy", "Test accuracy, 5 epochs")]):
        axis.plot(batch["batch_size"].astype(str), batch[column], "o-")
        axis.set(xlabel="Batch size", title=label)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_size.png", dpi=150)

    schedules = pd.read_csv(RESULTS / "schedules_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, group in schedules.groupby("run_name", sort=False):
        for axis, column in zip(axes, ["train_loss", "val_accuracy", "lr"]):
            axis.plot(group["epoch"], group[column], label=name,
                      ls="-" if name.startswith("adam") else "--")
            axis.set(xlabel="Epoch", title=column)
            axis.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "schedules.png", dpi=150)

    resume = pd.read_csv(RESULTS / "resume.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for axis, column in zip(axes, ["train_loss", "val_accuracy"]):
        axis.plot(resume["epoch"], resume[f"{column}_uninterrupted"], "o-",
                  label="uninterrupted")
        axis.plot(resume["epoch"], resume[f"{column}_resumed"], "x--", ms=10,
                  label="resumed")
        axis.axvline(3.5, color="gray", ls=":")
        axis.set(xlabel="Epoch", title=column)
        axis.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "resume.png", dpi=150)


def export_mlflow():
    """Copy the run table out of the (uncommitted) MLflow store."""
    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
    keep = [c for c in runs.columns
            if c.startswith(("params.", "metrics.")) or c in
            ("run_id", "status", "tags.mlflow.runName")]
    runs[keep].to_csv(RESULTS / "mlflow_runs.csv", index=False)
    print(f"exported {len(runs)} MLflow runs")


def main():
    RESULTS.mkdir(exist_ok=True)
    assert load_config()["mlflow_experiment"] == EXPERIMENT
    script("print_versions.py")
    script("loading_study.py")
    table = pd.read_csv(RESULTS / "num_workers.csv")
    workers = int(table.loc[table["epoch_s_median"].idxmin(), "num_workers"])
    print(f"=== training studies with num_workers={workers}", flush=True)
    batch_study(workers)
    schedule_study(workers)
    accumulation_study(workers)
    resume_study(workers)
    plots()
    export_mlflow()
    print("ALL DONE")


if __name__ == "__main__":
    main()
