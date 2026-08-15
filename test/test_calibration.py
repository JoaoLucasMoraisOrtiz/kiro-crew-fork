"""Unit tests for CalibrationStore (Etapa 4)."""
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kiro_crew.routing.calibration import (
    CalibrationStore,
    _DEFAULT_THRESHOLDS,
    _KIRO_THRESHOLD_MAX,
    _KIRO_THRESHOLD_MIN,
    _MAX_STEP,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def _store(tmp_path: Path) -> CalibrationStore:
    return CalibrationStore(tmp_path / "calibration.json")


def _mock_collector(labels: list) -> MagicMock:
    c = MagicMock()
    c.get_model_switch_labels.return_value = labels
    return c


def _label(
    complexity: float = 0.5,
    routing_was_cheap: bool = True,
    user_chose_expensive: bool = True,
    routing_wrong: bool = True,
) -> dict:
    return {
        "prompt_hash": "abc",
        "routing_was_cheap": routing_was_cheap,
        "user_chose_expensive": user_chose_expensive,
        "routing_complexity": complexity,
        "routing_wrong": routing_wrong,
    }


# ── Defaults ───────────────────────────────────────────────────────────────


def test_default_thresholds_on_missing_file(tmp_path):
    store = _store(tmp_path)
    t = store.thresholds()
    assert t["kiro_threshold"] == _DEFAULT_THRESHOLDS["kiro_threshold"]
    assert t["medium_threshold"] == _DEFAULT_THRESHOLDS["medium_threshold"]


def test_thresholds_persist_across_instantiation(tmp_path):
    p = tmp_path / "calibration.json"
    s1 = CalibrationStore(p)
    s1.set_threshold("kiro_threshold", 0.75)

    s2 = CalibrationStore(p)
    assert s2.thresholds()["kiro_threshold"] == pytest.approx(0.75)


def test_set_threshold_saves_immediately(tmp_path):
    p = tmp_path / "cal.json"
    s = CalibrationStore(p)
    s.set_threshold("kiro_threshold", 0.70)
    raw = json.loads(p.read_text())
    assert raw["kiro_threshold"] == pytest.approx(0.70)


# ── Calibration algorithm ──────────────────────────────────────────────────


def test_calibrate_insufficient_data_returns_skip(tmp_path):
    store = _store(tmp_path)
    collector = _mock_collector([_label() for _ in range(5)])  # < 10
    result = store.calibrate(collector)
    assert result["status"] == "insufficient_data"
    assert result["labels"] == 5


def test_calibrate_no_change_on_low_error_rates(tmp_path):
    """When error rates are below the threshold, nothing changes."""
    store = _store(tmp_path)
    # All correctly routed (routing_wrong=False)
    labels = [_label(complexity=0.7, routing_wrong=False) for _ in range(20)]
    collector = _mock_collector(labels)
    initial_kiro = store.thresholds()["kiro_threshold"]
    result = store.calibrate(collector)
    assert result["status"] == "ok"
    assert store.thresholds()["kiro_threshold"] == pytest.approx(initial_kiro)


def test_calibrate_lowers_kiro_threshold_on_high_error(tmp_path):
    """High-complexity prompts mis-routed → threshold decreases."""
    store = _store(tmp_path)
    # 15 of 20 high-complexity prompts were mis-routed (75% error rate)
    labels = [_label(complexity=0.8, routing_wrong=True) for _ in range(15)]
    labels += [_label(complexity=0.8, routing_wrong=False) for _ in range(5)]
    collector = _mock_collector(labels)
    initial = store.thresholds()["kiro_threshold"]

    result = store.calibrate(collector)

    assert result["status"] == "ok"
    new = store.thresholds()["kiro_threshold"]
    assert new < initial
    assert new == pytest.approx(initial - _MAX_STEP)


def test_calibrate_raises_kiro_threshold_on_over_routing(tmp_path):
    """Low-complexity prompts over-routed → threshold increases."""
    store = _store(tmp_path)
    # 15 of 20 low-complexity prompts were sent to expensive model (over-routing)
    labels = [
        _label(
            complexity=0.2,
            routing_was_cheap=False,   # routed to expensive
            user_chose_expensive=False,  # user switched to cheap
            routing_wrong=False,         # routing_wrong uses different definition
        )
        for _ in range(15)
    ]
    labels += [_label(complexity=0.2, routing_wrong=False) for _ in range(5)]
    collector = _mock_collector(labels)
    initial = store.thresholds()["kiro_threshold"]

    result = store.calibrate(collector)

    assert result["status"] == "ok"
    new = store.thresholds()["kiro_threshold"]
    assert new > initial
    assert new == pytest.approx(initial + _MAX_STEP)


def test_calibrate_bounded_lower(tmp_path):
    """Threshold cannot go below the minimum."""
    p = tmp_path / "cal.json"
    store = CalibrationStore(p)
    # Force threshold near the minimum
    store.set_threshold("kiro_threshold", _KIRO_THRESHOLD_MIN + 0.01)

    labels = [_label(complexity=0.8, routing_wrong=True) for _ in range(20)]
    result = store.calibrate(_mock_collector(labels))

    new = store.thresholds()["kiro_threshold"]
    assert new >= _KIRO_THRESHOLD_MIN


def test_calibrate_bounded_upper(tmp_path):
    """Threshold cannot exceed the maximum."""
    p = tmp_path / "cal.json"
    store = CalibrationStore(p)
    store.set_threshold("kiro_threshold", _KIRO_THRESHOLD_MAX - 0.01)

    # Over-routing scenario
    labels = [
        _label(
            complexity=0.2,
            routing_was_cheap=False,
            user_chose_expensive=False,
            routing_wrong=False,
        )
        for _ in range(20)
    ]
    store.calibrate(_mock_collector(labels))

    new = store.thresholds()["kiro_threshold"]
    assert new <= _KIRO_THRESHOLD_MAX


def test_calibrate_version_increments(tmp_path):
    store = _store(tmp_path)
    labels = [_label() for _ in range(10)]
    store.calibrate(_mock_collector(labels))
    assert store.calibration_version() == 1
    store.calibrate(_mock_collector(labels))
    assert store.calibration_version() == 2


def test_calibrate_updates_last_calibrated(tmp_path):
    store = _store(tmp_path)
    before = time.time()
    store.calibrate(_mock_collector([_label() for _ in range(10)]))
    after = time.time()
    assert before <= store.last_calibrated() <= after


def test_calibrate_result_contains_error_rates(tmp_path):
    store = _store(tmp_path)
    labels = [_label(complexity=0.8, routing_wrong=True) for _ in range(10)]
    result = store.calibrate(_mock_collector(labels))
    assert "high_error_rate" in result
    assert "low_overrouting" in result
    assert 0.0 <= result["high_error_rate"] <= 1.0


# ── Integration: full feedback → calibration loop ─────────────────────────


def test_feedback_collector_feeds_calibrator(tmp_path):
    """Insert model_switch events then calibrate — thresholds must adjust."""
    from kiro_crew.routing.feedback_collector import FeedbackCollector, FeedbackEvent

    db_path = tmp_path / "feedback.db"
    collector = FeedbackCollector(db_path)

    # 12 prompts: high complexity, all mis-routed to cheap model
    for i in range(12):
        event = FeedbackEvent(
            event_type="model_switch",
            session_key=f"sess-{i}",
            prompt_hash=f"hash{i}",
            routing_backend="opencode",
            routing_model="litellm/gemma-4-31b",   # cheap
            routing_complexity=0.80,
            routing_domain="Code Generation",
            switched_to_backend="",
            switched_to_model="auto",               # user wanted expensive
        )
        collector.record(event)

    cal_path = tmp_path / "calibration.json"
    store = CalibrationStore(cal_path)
    initial = store.thresholds()["kiro_threshold"]

    result = store.calibrate(collector)

    assert result["status"] == "ok"
    new = store.thresholds()["kiro_threshold"]
    assert new < initial, f"Expected threshold to decrease: {initial} → {new}"
    assert result["high_error_rate"] > 0.3
