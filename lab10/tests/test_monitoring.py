import numpy as np
import pytest

from monitoring import (daily_drift, drift_check, psi, retraining_trigger,
                        write_alert)


@pytest.fixture(scope="module")
def reference():
    return np.random.default_rng(0).normal(0.0, 0.1, 10_000)


def recent(shift=0.0, n=300, seed=11):
    return np.random.default_rng(seed).normal(shift, 0.1, n)


def test_false_alarm_rate_without_drift_is_about_one_percent(reference):
    alarms = sum(drift_check(reference, recent(seed=s))["alert"]
                 for s in range(1000, 1500))
    assert alarms / 500 < 0.03


def test_psi_of_the_same_distribution_is_small(reference):
    assert psi(reference, recent()) < 0.1


def test_psi_of_a_shifted_distribution_is_large(reference):
    assert psi(reference, recent(shift=0.1)) > 0.2


def test_no_alert_without_drift(reference):
    assert drift_check(reference, recent())["alert"] is False


def test_alert_on_a_shift(reference):
    result = drift_check(reference, recent(shift=0.1))
    assert result["alert"] and result["p_value"] < 0.01
    assert result["reasons"]


def _log(days):
    """A request log with one list of input means per day."""
    return [{"time": f"2026-01-{day:02d}T12:00:00+00:00", "status": 200,
             "input_mean": float(value)}
            for day, values in days.items() for value in values]


def test_daily_drift_groups_by_date_and_skips_thin_days(reference):
    days = daily_drift(_log({1: recent(), 2: recent(0.1), 3: recent(n=20)}),
                       reference)
    assert list(days) == ["2026-01-01", "2026-01-02"]
    assert days["2026-01-01"]["alert"] is False
    assert days["2026-01-02"]["alert"] is True


def test_retrain_after_three_consecutive_alert_days(reference):
    days = daily_drift(_log({1: recent(), 2: recent(0.1, seed=2),
                             3: recent(0.1, seed=3), 4: recent(0.1, seed=4)}),
                       reference)
    assert retraining_trigger(days)["retrain"] is True


def test_no_retraining_after_two_alert_days_or_a_gap(reference):
    two = daily_drift(_log({1: recent(0.1), 2: recent(0.1, seed=2)}), reference)
    gap = daily_drift(_log({1: recent(0.1), 2: recent(0.1, seed=2),
                            3: recent(seed=13), 4: recent(0.1, seed=4)}), reference)
    assert retraining_trigger(two)["retrain"] is False
    assert retraining_trigger(gap)["retrain"] is False


def test_retrain_when_accuracy_drops_more_than_five_points():
    assert retraining_trigger({}, accuracy_drop=0.06)["retrain"] is True
    assert retraining_trigger({}, accuracy_drop=0.04)["retrain"] is False


def test_alerts_are_written_to_a_file(tmp_path):
    write_alert(tmp_path / "alerts.jsonl", {"day": "2026-01-01", "alert": True})
    assert "2026-01-01" in (tmp_path / "alerts.jsonl").read_text()
