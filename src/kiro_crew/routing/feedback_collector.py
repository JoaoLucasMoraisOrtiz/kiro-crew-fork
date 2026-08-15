"""Passive routing feedback collection.

Stores routing quality signals in a dedicated SQLite database
(routing_feedback.db, separate from memory.db) without any UI changes.

Signal taxonomy:
  model_switch   — user manually changed model away from auto-routed choice.
                   Strongest signal: indicates router chose wrong model.
  regeneration   — user requested response regeneration.
                   Medium signal: response was unsatisfactory.
  session_end    — end-of-turn metadata (stop_reason, response_len).
                   Weak signal: max_tokens indicates truncation.

All record() calls are fail-safe — exceptions are caught and logged at DEBUG
so a DB write failure never propagates to the chat path.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS routing_feedback (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type          TEXT    NOT NULL,
    session_key         TEXT,
    prompt_hash         TEXT,
    routing_backend     TEXT,
    routing_model       TEXT,
    routing_complexity  REAL,
    routing_domain      TEXT,
    switched_to_backend TEXT,
    switched_to_model   TEXT,
    stop_reason         TEXT,
    response_len        INTEGER,
    regenerated         INTEGER DEFAULT 0,
    explicit_score      REAL    DEFAULT -1.0,
    timestamp           REAL    NOT NULL,
    extra_json          TEXT
);
CREATE INDEX IF NOT EXISTS idx_rf_prompt_hash ON routing_feedback(prompt_hash);
CREATE INDEX IF NOT EXISTS idx_rf_event_type  ON routing_feedback(event_type);
CREATE INDEX IF NOT EXISTS idx_rf_timestamp   ON routing_feedback(timestamp);
"""


@dataclass
class FeedbackEvent:
    """One routing feedback signal.

    Callers construct an event and pass it to ``FeedbackCollector.record()``.
    All fields except the four required ones default to safe sentinel values
    so callers only populate what they know.
    """
    # Required
    event_type: str        # "model_switch" | "regeneration" | "session_end" | "explicit"
    session_key: str
    prompt_hash: str
    routing_backend: str
    routing_model: str
    routing_complexity: float
    routing_domain: str    # task_type from RouterResult (e.g. "Code Generation")

    # Optional signal-specific
    switched_to_backend: str = ""
    switched_to_model: str = ""
    stop_reason: str = ""
    response_len: int = 0
    regenerated: bool = False
    explicit_score: float = -1.0   # -1 = not set

    timestamp: float = field(default_factory=time.time)

    @staticmethod
    def make_hash(prompt: str) -> str:
        """Stable 16-char SHA-256 prefix of the first 500 chars of a prompt."""
        return hashlib.sha256(prompt[:500].encode()).hexdigest()[:16]


class FeedbackCollector:
    """Stores and queries routing feedback signals.

    Thread-safety: SQLite connections are per-call (not pooled) with WAL mode
    enabled. This is safe for the low-concurrency feedback write path.
    """

    def __init__(self, db_path: Path) -> None:
        self._db = db_path
        self._db.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── Setup ──────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
                # WAL for concurrent readers without blocking writers
                conn.execute("PRAGMA journal_mode=WAL")
        except Exception:
            logger.debug("FeedbackCollector._init_db failed", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db), timeout=5)

    # ── Write ──────────────────────────────────────────────────────────────

    def record(self, event: FeedbackEvent, extra: dict | None = None) -> None:
        """Persist one feedback event. Never raises."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO routing_feedback
                    (event_type, session_key, prompt_hash,
                     routing_backend, routing_model, routing_complexity, routing_domain,
                     switched_to_backend, switched_to_model,
                     stop_reason, response_len, regenerated, explicit_score,
                     timestamp, extra_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        event.event_type,
                        event.session_key,
                        event.prompt_hash,
                        event.routing_backend,
                        event.routing_model,
                        event.routing_complexity,
                        event.routing_domain,
                        event.switched_to_backend,
                        event.switched_to_model,
                        event.stop_reason,
                        event.response_len,
                        int(event.regenerated),
                        event.explicit_score,
                        event.timestamp,
                        json.dumps(extra or {}),
                    ),
                )
        except Exception:
            logger.debug("FeedbackCollector.record failed", exc_info=True)

    # ── Read ───────────────────────────────────────────────────────────────

    def get_stats(self, since_days: int = 30) -> dict:
        """Aggregate counts and average complexity by (event_type, backend, model)."""
        since = time.time() - since_days * 86400
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT event_type, routing_backend, routing_model,
                           AVG(routing_complexity) AS avg_complexity,
                           COUNT(*)                AS cnt
                    FROM routing_feedback
                    WHERE timestamp > ?
                    GROUP BY event_type, routing_backend, routing_model
                    """,
                    (since,),
                ).fetchall()
        except Exception:
            logger.debug("FeedbackCollector.get_stats failed", exc_info=True)
            return {"total_events": 0, "by_event": []}

        keys = ("event", "backend", "model", "avg_complexity", "count")
        return {
            "total_events": sum(r[4] for r in rows),
            "by_event": [dict(zip(keys, r)) for r in rows],
        }

    def get_model_switch_labels(self, since_days: int = 30) -> list[dict]:
        """Return model-switch events as routing quality labels.

        Each label indicates whether the router chose the wrong model:
          routing_wrong = True  → router sent prompt to cheap model,
                                  but user switched to a more expensive one.
          routing_wrong = False → routing was correct or direction is unclear.

        Used by CalibrationStore.calibrate() to adjust thresholds.
        """
        since = time.time() - since_days * 86400
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT prompt_hash, routing_backend, routing_model,
                           switched_to_backend, switched_to_model, routing_complexity
                    FROM routing_feedback
                    WHERE event_type = 'model_switch' AND timestamp > ?
                    """,
                    (since,),
                ).fetchall()
        except Exception:
            logger.debug("FeedbackCollector.get_model_switch_labels failed", exc_info=True)
            return []

        return [
            {
                "prompt_hash": r[0],
                "routing_was_cheap": r[2] in ("litellm/gemma-4-31b",),
                "user_chose_expensive": r[4] not in ("litellm/gemma-4-31b",),
                "routing_complexity": r[5],
                "routing_wrong": (
                    r[2] in ("litellm/gemma-4-31b",)
                    and r[4] not in ("litellm/gemma-4-31b",)
                ),
            }
            for r in rows
        ]

    def total_events(self, since_days: int = 30) -> int:
        """Convenience accessor — total event count in the window."""
        return self.get_stats(since_days)["total_events"]
