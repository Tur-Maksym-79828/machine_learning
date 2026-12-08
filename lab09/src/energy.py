"""CodeCarbon estimate of one training run and one inference run.

    python lab09/src/energy.py COUNTRY_ISO3        for example POL

The country only selects the carbon intensity of the electricity grid.
"""
import sys

import numpy as np
import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker
from torch import nn

from bench_common import CHECKPOINT, IMAGES, RESULTS, ROOT, build_model

sys.path.insert(0, str(ROOT / "project" / "src"))
from data_pipeline import load_config, run, transform  # noqa: E402

INFERENCE_PASSES = 10


def tracked(country, label, function):
    tracker = OfflineEmissionsTracker(
        country_iso_code=country, save_to_file=False, log_level="error",
        measure_power_secs=1)
    tracker.start()
    work = function()
    tracker.stop()
    d = tracker.final_emissions_data
    return {"run": label, "country": country, "duration_s": d.duration,
            "cpu_wh": 1000 * d.cpu_energy, "gpu_wh": 1000 * d.gpu_energy,
            "ram_wh": 1000 * d.ram_energy, "total_wh": 1000 * d.energy_consumed,
            "co2_g": 1000 * d.emissions, "cpu_power_w": d.cpu_power,
            "gpu_power_w": d.gpu_power, "ram_power_w": d.ram_power,
            "work_items": work}


def main():
    country = sys.argv[1]
    torch.manual_seed(42)
    config = load_config()
    splits, stats, _ = run()
    X = transform(splits["train"][0], stats)
    y = splits["train"][1]

    def training():
        model = build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        generator = torch.Generator().manual_seed(config["seed"])
        for _ in range(config["epochs"]):
            for index in torch.randperm(len(y), generator=generator).split(
                    config["batch_size"]):
                loss = nn.functional.cross_entropy(model(X[index]), y[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return config["epochs"] * len(y)

    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=False)["state_dict"])
    model.eval()
    images = torch.from_numpy(np.load(IMAGES))

    def inference():
        with torch.inference_mode():
            for _ in range(INFERENCE_PASSES):
                for i in range(len(images)):
                    model(images[i:i + 1])
        return INFERENCE_PASSES * len(images)

    table = pd.DataFrame([
        tracked(country, "training (5 epochs)", training),
        tracked(country, "inference (single images)", inference)])
    table.to_csv(RESULTS / "energy.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
