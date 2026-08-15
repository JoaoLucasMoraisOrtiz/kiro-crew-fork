"""Offline routing threshold calibration.

Adjusts routing thresholds from accumulated feedback WITHOUT online ML
retraining. The algorithm is deterministic and bounded:

  - Error rate in HIGH-complexity bucket > 30 %  →  lower kiro_threshold by 0.05
    (router is sending too many hard prompts to cheap models)

  - Over-routing in LOW-complexity bucket > 30 %  →  raise kiro_threshold by 0.05
    (router is sending too many easy prompts to expensive models)

  - Each calibration run changes thresholds by at most ±0.05, preventing
    oscillation.

  - Thresholds are bounded: kiro_threshold in [0.45, 0.85],
    medium_threshold in [0.20, 0.55].

Thresholds are persisted in JSON at ~/.kiro/crew/routing_calibration.json
and read back on instantiation, so they survive gateway restarts.

Intended to run as a weekly cron job via
src/kiro_crew/crons/routing_calibrate.py.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kiro_crew.routing.feedback_collector import FeedbackCollector

logger = logging.getLogger(__name__)

# Sensible defaults that match the routing_policy defaults
_DEFAULT_THRESHOLDS: dict = {
    "kiro_threshold": 0.65,
    "medium_threshold": 0.30,  # lowered from 0.35 to better fit heuristic score range
    "last_calibrated": 0.0,
    "calibration_version": 0,
    "total_events_seen": 0,
}

# Bounds to prevent runaway adjustment
_KIRO_THRESHOLD_MIN = 0.45
_KIRO_THRESHOLD_MAX = 0.85
_MEDIUM_THRESHOLD_MIN = 0.20
_MEDIUM_THRESHOLD_MAX = 0.55

# Maximum change per calibration cycle (dampening)
_MAX_STEP = 0.05

# Minimum fraction of mis-routed queries to trigger an adjustment
_ERROR_RATE_THRESHOLD = 0.30


class CalibrationStore:
    """Persists and serves routing thresholds with offline calibration.

    Usage::

        store = CalibrationStore()
        collector = FeedbackCollector(db_path)
        result = store.calibrate(collector)
        # result["status"] == "ok" | "insufficient_data"

    Thread-safety: JSON file reads/writes are not lock-protected because
    the calibration cron is the only writer and it runs at most weekly.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (
            Path.home() / ".kiro" / "crew" / "routing_calibration.json"
        )
        self._data: dict = self._load()

    # ── Persistence ────────────────────────────────────────────────────────

    def _load(self) -> dict:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            # Merge with defaults so new fields from future versions are present
            merged = dict(_DEFAULT_THRESHOLDS)
            merged.update(raw)
            return merged
        except (FileNotFoundError, json.JSONDecodeError):
            return dict(_DEFAULT_THRESHOLDS)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    # ── Read ───────────────────────────────────────────────────────────────

    def thresholds(self) -> dict[str, float]:
        """Return current thresholds (kiro_threshold, medium_threshold)."""
        return {
            "kiro_threshold": float(
                self._data.get("kiro_threshold", _DEFAULT_THRESHOLDS["kiro_threshold"])
            ),
            "medium_threshold": float(
                self._data.get("medium_threshold", _DEFAULT_THRESHOLDS["medium_threshold"])
            ),
        }

    def last_calibrated(self) -> float:
        """Unix timestamp of the last calibration run (0 if never)."""
        return float(self._data.get("last_calibrated", 0.0))

    def calibration_version(self) -> int:
        return int(self._data.get("calibration_version", 0))

    # ── Write ──────────────────────────────────────────────────────────────

    def set_threshold(self, key: str, value: float) -> None:
        """Manually override a threshold and persist immediately."""
        self._data[key] = float(value)
        self._save()

    # ── Calibration ────────────────────────────────────────────────────────

    def calibrate(self, feedback_collector: "FeedbackCollector") -> dict:
        """Adjust thresholds from accumulated model-switch feedback.

        Returns a dict with:
          status           — "ok" | "insufficient_data"
          labels           — number of labels used
          high_error_rate  — fraction of high-complexity prompts mis-routed
          low_overrouting  — fraction of low-complexity prompts over-routed
          kiro_threshold   — description of the change made (if any)
        """
        labels = feedback_collector.get_model_switch_labels(since_days=30)
        if len(labels) < 10:
            logger.info(
                "CalibrationStore.calibrate: only %d labels (need 10), skipping", len(labels)
            )
            return {"status": "insufficient_data", "labels": len(labels)}

        # ── Compute error rates ──────────────────────────────────────────
        high = [l for l in labels if l["routing_complexity"] > 0.6]
        low = [l for l in labels if l["routing_complexity"] < 0.4]

        # High bucket: router sent to cheap model but user wanted expensive
        high_wrong = sum(1 for l in high if l["routing_wrong"])
        high_error_rate = high_wrong / len(high) if high else 0.0

        # Low bucket: router sent to expensive model but user switched to cheap
        # (user_chose_expensive=False AND routing_was_cheap=False)
        low_overrouted = sum(
            1 for l in low
            if not l["routing_was_cheap"] and not l["user_chose_expensive"]
        )
        low_over_rate = low_overrouted / len(low) if low else 0.0

        changes: dict = {}
        current_kiro: float = self._data.get(
            "kiro_threshold", _DEFAULT_THRESHOLDS["kiro_threshold"]
        )

        # ── Adjust kiro_threshold ────────────────────────────────────────
        if high_error_rate > _ERROR_RATE_THRESHOLD:
            # Too many complex prompts going to cheap model → lower threshold
            new_kiro = max(_KIRO_THRESHOLD_MIN, current_kiro - _MAX_STEP)
            changes["kiro_threshold"] = (
                f"{current_kiro:.2f} → {new_kiro:.2f} "
                f"(high_error_rate={high_error_rate:.2%})"
            )
            self._data["kiro_threshold"] = new_kiro
            logger.info(
                "CalibrationStore: kiro_threshold %.2f → %.2f (high_error_rate=%.2f)",
                current_kiro, new_kiro, high_error_rate,
            )
        elif low_over_rate > _ERROR_RATE_THRESHOLD:
            # Too many simple prompts going to expensive model → raise threshold
            new_kiro = min(_KIRO_THRESHOLD_MAX, current_kiro + _MAX_STEP)
            changes["kiro_threshold"] = (
                f"{current_kiro:.2f} → {new_kiro:.2f} "
                f"(low_over_rate={low_over_rate:.2%})"
            )
            self._data["kiro_threshold"] = new_kiro
            logger.info(
                "CalibrationStore: kiro_threshold %.2f → %.2f (low_over_rate=%.2f)",
                current_kiro, new_kiro, low_over_rate,
            )

        # ── Persist metadata ─────────────────────────────────────────────
        self._data["last_calibrated"] = time.time()
        self._data["calibration_version"] = (
            self._data.get("calibration_version", 0) + 1
        )
        self._data["total_events_seen"] = (
            self._data.get("total_events_seen", 0) + len(labels)
        )
        self._save()

        return {
            "status": "ok",
            "labels": len(labels),
            "high_error_rate": round(high_error_rate, 4),
            "low_overrouting": round(low_over_rate, 4),
            **changes,
        }
