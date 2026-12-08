"""Check the conditions of the protocol, prepare the inputs and run everything.

    python lab09/src/run_all.py COUNTRY_ISO3 [--force]
"""
import subprocess
import sys
import time

import numpy as np
import psutil

from bench_common import (CHECKPOINT, IMAGES, ONNX_MODEL, RESULTS, ROOT, SRC,
                          WORK, build_model)

MAX_LOAD_PERCENT = 15


def check_conditions(force):
    battery = psutil.sensors_battery()
    plugged = battery is None or battery.power_plugged
    load = psutil.cpu_percent(interval=10)
    text = (f"time: {time.strftime('%Y-%m-%d %H:%M')}\n"
            f"plugged in: {plugged}\nprocessor load before start: {load}%\n")
    print(text, flush=True)
    if not force and (not plugged or load > MAX_LOAD_PERCENT):
        raise SystemExit("conditions of the protocol are not met")
    (RESULTS / "conditions.txt").write_text(text, encoding="utf-8")


def prepare():
    """Normalised test images and the ONNX export of the project model."""
    import torch
    sys.path.insert(0, str(ROOT / "project" / "src"))
    from data_pipeline import run, transform

    WORK.mkdir(parents=True, exist_ok=True)
    splits, stats, _ = run()
    np.save(IMAGES, transform(splits["test"][0], stats).numpy())
    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=False)["state_dict"])
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(ONNX_MODEL),
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17)


def main():
    country, force = sys.argv[1], "--force" in sys.argv
    RESULTS.mkdir(exist_ok=True)
    check_conditions(force)
    prepare()
    for script, args in (("print_versions.py", []), ("latency.py", []),
                         ("roofline.py", []), ("energy.py", [country])):
        print(f"=== {script}", flush=True)
        subprocess.run([sys.executable, "-W", "ignore", str(SRC / script), *args],
                       check=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
