"""Request log, drift detection and the retraining policy."""
import json
import logging
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ALPHA = 0.01                 # alert if the KS p-value is below this
PSI_LIMIT = 0.2              # or if the population stability index is above this
CONSECUTIVE_DAYS = 3         # retrain after this many alert days in a row
ACCURACY_DROP = 0.05         # or if accuracy falls by more than 5 points
MIN_DAILY_REQUESTS = 100     # days with fewer requests are not tested

log = logging.getLogger("monitoring")


class RequestLogger:
    """Appends one JSON line per request. Safe to call from several threads."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as file:
            file.write(line)


def read_log(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def psi(reference, recent, bins=10):
    """Population stability index, with bins at the deciles of the reference."""
    reference, recent = np.asarray(reference), np.asarray(recent)
    inner = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]

    def shares(values):
        counts = np.bincount(np.searchsorted(inner, values, side="right"),
                             minlength=bins)
        return np.clip(counts / len(values), 1e-4, None)

    expected, actual = shares(reference), shares(recent)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_check(reference, recent, alpha=ALPHA, psi_limit=PSI_LIMIT):
    """Compare recent input means with the training reference."""
    test = ks_2samp(reference, recent)
    value = psi(reference, recent)
    reasons = []
    if test.pvalue < alpha:
        reasons.append(f"KS p={test.pvalue:.2g} < {alpha}")
    if value > psi_limit:
        reasons.append(f"PSI={value:.2f} > {psi_limit}")
    return {"n": len(recent), "ks_statistic": float(test.statistic),
            "p_value": float(test.pvalue), "psi": value,
            "alert": bool(reasons), "reasons": reasons}


def daily_drift(records, reference):
    """One drift check per calendar day of the log (successful requests only)."""
    days = defaultdict(list)
    for record in records:
        if record.get("status") == 200:
            days[record["time"][:10]].append(record["input_mean"])
    return {day: drift_check(reference, values)
            for day, values in sorted(days.items())
            if len(values) >= MIN_DAILY_REQUESTS}


def retraining_trigger(daily, accuracy_drop=None):
    """Policy: drift alert on 3 consecutive days, or accuracy down by more than 5 points.

    `daily` maps day -> drift_check result, in date order. `accuracy_drop` is
    the fall in accuracy on labelled samples, when such labels are available.
    """
    streak = best = 0
    for result in daily.values():
        streak = streak + 1 if result["alert"] else 0
        best = max(best, streak)
    if best >= CONSECUTIVE_DAYS:
        return {"retrain": True,
                "reason": f"drift alert on {CONSECUTIVE_DAYS} consecutive days"}
    if accuracy_drop is not None and accuracy_drop > ACCURACY_DROP:
        return {"retrain": True,
                "reason": f"accuracy dropped by {accuracy_drop:.1%} (> {ACCURACY_DROP:.0%})"}
    return {"retrain": False, "reason": "no trigger condition met"}


def write_alert(path, record):
    """Append an alert to the alert log and to the application log."""
    log.warning("ALERT %s", record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
