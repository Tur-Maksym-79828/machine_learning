"""Daily drift check of the request log, alerts and the retraining decision.

    python lab10/src/check_drift.py [--log logs/requests.jsonl] [--alerts logs/alerts.jsonl]

Run once a day (for example from a scheduler). Compares the mean value of each
day's input images with the training reference (KS test and PSI).
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from monitoring import daily_drift, read_log, retraining_trigger, write_alert

LAB = Path(__file__).resolve().parents[1]


def run(log_path, alerts_path, accuracy_drop=None,
        reference_path=LAB / "model" / "drift_reference.npy"):
    reference = np.load(reference_path)
    daily = daily_drift(read_log(log_path), reference)
    now = datetime.now(timezone.utc).isoformat()
    for day, result in daily.items():
        if result["alert"]:
            write_alert(alerts_path,
                        {"time": now, "type": "drift", "day": day, **result})
    decision = retraining_trigger(daily, accuracy_drop)
    if decision["retrain"]:
        write_alert(alerts_path, {"time": now, "type": "retrain",
                                  "day": list(daily)[-1] if daily else None,
                                  **decision})
    return daily, decision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(LAB / "logs" / "requests.jsonl"))
    parser.add_argument("--alerts", default=str(LAB / "logs" / "alerts.jsonl"))
    args = parser.parse_args()
    daily, decision = run(args.log, args.alerts)
    for day, r in daily.items():
        print(f"{day}  n={r['n']:4d}  KS p={r['p_value']:.2g}  PSI={r['psi']:.3f}  "
              f"{'ALERT' if r['alert'] else 'ok'}")
    print(decision)


if __name__ == "__main__":
    main()
