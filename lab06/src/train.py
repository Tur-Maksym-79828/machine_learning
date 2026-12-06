"""YAML-driven training with checkpoints and MLflow logging.

    python lab06/src/train.py [--config lab06/config.yaml] [--set key=value ...]
"""
import argparse
import json
import time

import mlflow
import pandas as pd
import torch
import yaml
from torch import nn

from core import (LAB, MLFLOW_DIR, RUNS, PeakRSS, as_tensors, build_model,
                  evaluate, load_config, load_datasets, set_seeds, train_loader)


def make_optimizer(config, model):
    spec = config["optimizer"]
    if spec["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=spec["lr"])
    if spec["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=spec["lr"],
                               momentum=spec["momentum"])
    raise ValueError(spec["name"])


def make_scheduler(config, optimizer):
    spec, schedulers = config["scheduler"], torch.optim.lr_scheduler
    if spec["name"] == "none":
        return None
    if spec["name"] == "step":
        return schedulers.StepLR(optimizer, spec["step_size"], spec["gamma"])
    if spec["name"] == "cosine":
        return schedulers.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    if spec["name"] == "plateau":
        return schedulers.ReduceLROnPlateau(optimizer, factor=spec["factor"],
                                            patience=spec["patience"])
    raise ValueError(spec["name"])


def train_epoch(model, loader, optimizer, accumulation, n_samples):
    """One epoch. Gradients of `accumulation` micro-batches form one update.

    Each micro-batch loss is a sum divided by the size of the whole group, so
    the update equals that of one large batch, also for a short last group.
    """
    model.train()
    group_size = loader.batch_size * accumulation
    total, seen = 0.0, 0
    optimizer.zero_grad()
    for step, (x, y) in enumerate(loader):
        if step % accumulation == 0:
            current_group = min(group_size, n_samples - seen)
        loss = nn.functional.cross_entropy(model(x), y, reduction="sum")
        (loss / current_group).backward()
        total += loss.item()
        seen += len(y)
        if (step + 1) % accumulation == 0 or seen == n_samples:
            optimizer.step()
            optimizer.zero_grad()
    return total / seen


def run(config):
    set_seeds(config["seed"])
    run_dir = RUNS / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "last.pt"

    train_set, val_set, test_set = load_datasets(config["limit_train"])
    X_val, y_val = as_tensors(val_set)
    X_test, y_test = as_tensors(test_set)
    generator = torch.Generator()
    loader = train_loader(train_set, config["batch_size"],
                          config["num_workers"], generator)
    model = build_model()
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)

    history, start_epoch, run_id, best = [], 1, None, 0.0
    if config["resume"]:
        state = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        history, run_id, best = state["history"], state["run_id"], state["best"]
        start_epoch = state["epoch"] + 1
        print(f"resumed from epoch {state['epoch']}")

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment(config["mlflow_experiment"])
    with mlflow.start_run(run_id=run_id, run_name=config["run_name"]) as active:
        if run_id is None:
            flat = pd.json_normalize(config).to_dict("records")[0]
            # keys that differ between an interrupted run and its resumption
            for key in ("resume", "interrupt_after_epoch"):
                flat.pop(key)
            mlflow.log_params(flat)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        interrupted = False
        with PeakRSS() as memory:
            for epoch in range(start_epoch, config["epochs"] + 1):
                # batch order depends only on (seed, epoch): resumable
                generator.manual_seed(config["seed"] + epoch)
                lr = optimizer.param_groups[0]["lr"]
                started = time.perf_counter()
                train_loss = train_epoch(model, loader, optimizer,
                                         config["accumulation_steps"],
                                         len(train_set))
                seconds = time.perf_counter() - started
                val_loss, val_accuracy = evaluate(model, X_val, y_val)
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                elif scheduler:
                    scheduler.step()

                row = {"epoch": epoch, "lr": lr, "train_loss": train_loss,
                       "val_loss": val_loss, "val_accuracy": val_accuracy,
                       "epoch_time_s": seconds}
                history.append(row)
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"},
                                   step=epoch)
                print(f"{config['run_name']} epoch={epoch} loss={train_loss:.4f} "
                      f"val_acc={val_accuracy:.4f} time={seconds:.1f}s", flush=True)

                if val_accuracy > best:
                    best = val_accuracy
                    torch.save(model.state_dict(), run_dir / "best.pt")
                torch.save({
                    "epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "rng": torch.get_rng_state(), "history": history,
                    "run_id": active.info.run_id, "best": best}, checkpoint_path)
                if epoch == config["interrupt_after_epoch"]:
                    interrupted = True
                    break

        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        for name in ("config.yaml", "history.csv", "last.pt", "best.pt"):
            mlflow.log_artifact(str(run_dir / name))
        if interrupted:
            print(f"interrupted after epoch {history[-1]['epoch']}")
            mlflow.set_tag("interrupted_after_epoch", history[-1]["epoch"])
            return None

        _, test_accuracy = evaluate(model, X_test, y_test)
        times = pd.Series([row["epoch_time_s"] for row in history])
        result = {
            "run_name": config["run_name"],
            "batch_size": config["batch_size"],
            "accumulation_steps": config["accumulation_steps"],
            "optimizer": config["optimizer"]["name"],
            "scheduler": config["scheduler"]["name"],
            "epochs": config["epochs"],
            "final_train_loss": history[-1]["train_loss"],
            "final_val_accuracy": history[-1]["val_accuracy"],
            "test_accuracy": test_accuracy,
            "median_epoch_time_s": times.median(),
            "throughput_samples_s": len(train_set) / times.median(),
            "peak_rss_mb": memory.peak / 1024 / 1024,
        }
        mlflow.log_metrics({"test_accuracy": test_accuracy,
                            "throughput_samples_s": result["throughput_samples_s"],
                            "peak_rss_mb": result["peak_rss_mb"]})
        (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(LAB / "config.yaml"))
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()
    run(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
