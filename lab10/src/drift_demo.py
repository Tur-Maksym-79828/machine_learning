"""Simulate five days of traffic, the last three with shifted inputs.

    python lab10/src/drift_demo.py

Requests go through the real service (in-process, with a controllable clock), so
logs/requests.jsonl-style records and the alert log are produced by the same code
as in production. Outputs: lab10/results/drift_demo_*.
"""
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import create_app
from check_drift import LAB, run
from classifier import Classifier
from monitoring import ALPHA, PSI_LIMIT, retraining_trigger
from preprocessing import normalize

RESULTS = LAB / "results"
LOG, ALERTS = RESULTS / "drift_demo_requests.jsonl", RESULTS / "drift_demo_alerts.jsonl"
DAYS, DRIFT_FROM, PER_DAY = 5, 3, 300
BRIGHTNESS_SHIFT = 0.2               # added to every pixel (0-1 scale), then clipped


def shifted(raw, shift):
    return np.clip(raw.astype(np.float32) + 255 * shift, 0, 255)


def main():
    for path in (LOG, ALERTS):
        path.unlink(missing_ok=True)
    data = np.load(LAB / "tests" / "fixtures" / "test_1000.npz")
    images, labels = data["images"], data["labels"]
    classifier = Classifier()
    mean, std = classifier.mean, classifier.std

    with TestClient(create_app(log_path=LOG)) as client:
        for day in range(1, DAYS + 1):
            client.app.state.clock = lambda d=day: datetime(2026, 3, d, 12, tzinfo=timezone.utc)
            rng = np.random.default_rng(100 + day)
            for index in rng.choice(len(images), PER_DAY, replace=False):
                raw = images[index]
                if day >= DRIFT_FROM:
                    raw = shifted(raw, BRIGHTNESS_SHIFT)
                reply = client.post("/predict", json={
                    "image": normalize(raw, mean, std).tolist()})
                assert reply.status_code == 200, reply.text

    # accuracy on labelled data, with and without the shift
    def accuracy(raw):
        x = normalize(raw, mean, std)[:, None]
        return float((classifier.predict(x).argmax(1) == labels).mean())

    clean, drifted = accuracy(images), accuracy(shifted(images, BRIGHTNESS_SHIFT))
    daily, by_drift = run(LOG, ALERTS)
    by_accuracy = retraining_trigger({}, accuracy_drop=clean - drifted)

    table = pd.DataFrame(daily).T.drop(columns="reasons")
    table["reasons"] = [", ".join(r["reasons"]) for r in daily.values()]
    table.index.name = "day"
    table.to_csv(RESULTS / "drift_demo.csv")
    two_days = {d: daily[d] for d in list(daily)[:DRIFT_FROM]}      # days 1-3
    summary = (
        f"shift: every pixel +{BRIGHTNESS_SHIFT} (0-1 scale) from day {DRIFT_FROM}\n"
        f"accuracy on 1000 labelled images: {clean:.4f} without shift, "
        f"{drifted:.4f} with shift (drop {clean - drifted:.1%})\n"
        f"retraining decision after day {DRIFT_FROM} (one alert day): "
        f"{retraining_trigger(two_days)}\n"
        f"retraining decision after day {DAYS} (three alert days): {by_drift}\n"
        f"retraining decision from the accuracy drop alone: {by_accuracy}\n")
    (RESULTS / "drift_demo.txt").write_text(summary, encoding="utf-8")
    print(table.round(4).to_string())
    print(summary)

    reference = np.load(LAB / "model" / "drift_reference.npy")
    log = pd.read_json(LOG, lines=True)
    log["day"] = log["time"].astype(str).str[:10]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(-0.5, 1.2, 60)
    axes[0].hist(reference, bins, density=True, histtype="step", color="k",
                 label="training reference")
    for day, colour in (("2026-03-02", "tab:blue"), ("2026-03-03", "tab:red")):
        axes[0].hist(log.loc[log["day"] == day, "input_mean"], bins, density=True,
                     alpha=0.45, color=colour, label=day)
    axes[0].set(xlabel="Mean value of an input image", ylabel="Density")
    axes[0].legend()
    colours = ["tab:red" if a else "tab:blue" for a in table["alert"]]
    axes[1].bar([d[-2:] for d in table.index], table["psi"], color=colours)
    axes[1].axhline(PSI_LIMIT, color="k", ls="--", label=f"PSI limit {PSI_LIMIT}")
    axes[1].set(xlabel="Day of March 2026", ylabel="PSI",
                title=f"alert if PSI > {PSI_LIMIT} or KS p < {ALPHA}")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "drift_demo.png", dpi=150)


if __name__ == "__main__":
    main()
