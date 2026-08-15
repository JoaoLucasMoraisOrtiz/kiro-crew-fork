"""Unit tests for FeedbackCollector (Etapa 3)."""
import tempfile
from pathlib import Path

import pytest

from kiro_crew.routing.feedback_collector import FeedbackCollector, FeedbackEvent


# ── Helpers ────────────────────────────────────────────────────────────────


def _collector(tmp_path: Path) -> FeedbackCollector:
    return FeedbackCollector(tmp_path / "feedback.db")


def _switch_event(
    routing_model: str = "litellm/gemma-4-31b",
    switched_to_model: str = "auto",
    complexity: float = 0.2,
) -> FeedbackEvent:
    return FeedbackEvent(
        event_type="model_switch",
        session_key="sess-1",
        prompt_hash="abc123",
        routing_backend="opencode",
        routing_model=routing_model,
        routing_complexity=complexity,
        routing_domain="Other",
        switched_to_backend="",
        switched_to_model=switched_to_model,
    )


# ── Schema and init ────────────────────────────────────────────────────────


def test_db_created_on_init(tmp_path):
    db = tmp_path / "feedback.db"
    FeedbackCollector(db)
    assert db.exists()


def test_empty_stats(tmp_path):
    c = _collector(tmp_path)
    stats = c.get_stats()
    assert stats["total_events"] == 0
    assert stats["by_event"] == []


def test_empty_labels(tmp_path):
    c = _collector(tmp_path)
    assert c.get_model_switch_labels() == []


# ── Record and retrieve ────────────────────────────────────────────────────


def test_record_and_total_count(tmp_path):
    c = _collector(tmp_path)
    c.record(_switch_event())
    c.record(_switch_event())
    assert c.total_events(since_days=1) == 2


def test_model_switch_labels_routing_wrong(tmp_path):
    """gemma → user switched to expensive = routing_wrong=True."""
    c = _collector(tmp_path)
    c.record(_switch_event(routing_model="litellm/gemma-4-31b", switched_to_model="auto"))
    labels = c.get_model_switch_labels(since_days=1)
    assert len(labels) == 1
    assert labels[0]["routing_wrong"] is True
    assert labels[0]["routing_was_cheap"] is True
    assert labels[0]["user_chose_expensive"] is True


def test_model_switch_labels_routing_correct(tmp_path):
    """gemma → user kept gemma = routing_wrong=False."""
    c = _collector(tmp_path)
    c.record(
        _switch_event(
            routing_model="litellm/gemma-4-31b",
            switched_to_model="litellm/gemma-4-31b",
        )
    )
    labels = c.get_model_switch_labels(since_days=1)
    assert labels[0]["routing_wrong"] is False


def test_stats_aggregates_by_model(tmp_path):
    c = _collector(tmp_path)
    c.record(_switch_event(routing_model="litellm/gemma-4-31b"))
    c.record(_switch_event(routing_model="litellm/gemma-4-31b"))
    c.record(_switch_event(routing_model="litellm/minimax-m3"))
    stats = c.get_stats(since_days=1)
    assert stats["total_events"] == 3


def test_record_with_extra_dict(tmp_path):
    c = _collector(tmp_path)
    c.record(_switch_event(), extra={"note": "test extra"})
    assert c.total_events(since_days=1) == 1


# ── Fail-safe behaviour ────────────────────────────────────────────────────


def test_record_does_not_raise_on_bad_path():
    """A path that cannot be written never raises."""
    collector = FeedbackCollector(Path("/nonexistent_dir/db.sqlite"))
    event = _switch_event()
    collector.record(event)  # must not raise


def test_get_stats_returns_empty_on_error(tmp_path):
    c = _collector(tmp_path)
    # Corrupt the DB
    (tmp_path / "feedback.db").write_bytes(b"NOT_SQLITE")
    stats = c.get_stats()
    # Must return a valid (possibly empty) dict, not raise
    assert "total_events" in stats


# ── prompt_hash helper ────────────────────────────────────────────────────


def test_prompt_hash_stable():
    h1 = FeedbackEvent.make_hash("hello world")
    h2 = FeedbackEvent.make_hash("hello world")
    assert h1 == h2


def test_prompt_hash_different_prompts():
    h1 = FeedbackEvent.make_hash("prompt A")
    h2 = FeedbackEvent.make_hash("prompt B")
    assert h1 != h2


def test_prompt_hash_length():
    h = FeedbackEvent.make_hash("anything")
    assert len(h) == 16
