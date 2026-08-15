"""
Tests for auto_router.py — the integration glue between chat turns and routing.

Covers:
- resolve_auto_model returns (backend, model) for a real prompt
- Falls back to ("", "") when routing unavailable / errors
- Session history labels are appended correctly
- safe_only=True restricts to safe models
- Context promotion: short follow-up after complex history goes to capable model
- capability_scores are extracted from provider models
- Availability checker filters out rate-limited models
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest

from kiro_crew.routing.auto_router import (
    _append_routing_label,
    _extract_session_routing_labels,
    _extract_capability_scores,
    _extract_available_model_names,
    resolve_auto_model,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_slot(model: str = "auto", labels: list[str] | None = None) -> MagicMock:
    slot = MagicMock()
    slot.key = "test-slot-1"
    slot.model = model
    slot._routing_labels = list(labels or [])
    slot._safe_only = False
    return slot


def _make_provider(models: list[dict] | None = None) -> MagicMock:
    """Provider mock with a list of model dicts including capability_score."""
    provider = MagicMock()
    _models = models or [
        {"name": "litellm/minimax-m3",  "capability_score": 0.90, "safe": True},
        {"name": "litellm/gemma-4-31b", "capability_score": 0.30, "safe": True},
        {"name": "opencode/big-pickle", "capability_score": 0.78, "safe": False},
    ]

    class _ModelInfo:
        def __init__(self, d: dict):
            self.name = d["name"]
            self.capabilityScore = d.get("capability_score")
            self.safe = d.get("safe", False)

    provider.available_models.return_value = [_ModelInfo(m) for m in _models]
    return provider


# ---------------------------------------------------------------------------
# Session history helpers
# ---------------------------------------------------------------------------

class TestSessionHistoryHelpers:
    def test_extract_empty_when_no_labels(self):
        slot = _make_slot()
        del slot._routing_labels  # simulate no attribute
        assert _extract_session_routing_labels(slot) == []

    def test_extract_returns_last_n(self):
        slot = _make_slot(labels=["cheap", "not_cheap", "not_cheap", "not_cheap", "not_cheap", "cheap"])
        result = _extract_session_routing_labels(slot, window=3)
        assert result == ["not_cheap", "not_cheap", "cheap"]

    def test_append_creates_list_if_missing(self):
        slot = _make_slot()
        del slot._routing_labels
        _append_routing_label(slot, "not_cheap")
        assert slot._routing_labels == ["not_cheap"]

    def test_append_caps_at_20(self):
        slot = _make_slot(labels=["not_cheap"] * 20)
        _append_routing_label(slot, "cheap")
        assert len(slot._routing_labels) == 20
        assert slot._routing_labels[-1] == "cheap"


# ---------------------------------------------------------------------------
# Capability score extraction
# ---------------------------------------------------------------------------

class TestCapabilityScoreExtraction:
    def test_extracts_scores_from_modelinfo_objects(self):
        provider = _make_provider()
        scores = _extract_capability_scores(provider)
        assert scores.get("litellm/minimax-m3") == pytest.approx(0.90)
        assert scores.get("litellm/gemma-4-31b") == pytest.approx(0.30)
        assert scores.get("opencode/big-pickle") == pytest.approx(0.78)

    def test_extracts_from_dict_models(self):
        provider = MagicMock()
        provider.available_models.return_value = [
            {"model_name": "litellm/minimax-m3", "capability_score": 0.90},
        ]
        scores = _extract_capability_scores(provider)
        assert scores.get("litellm/minimax-m3") == pytest.approx(0.90)

    def test_skips_invalid_scores(self):
        provider = MagicMock()
        provider.available_models.return_value = [
            {"name": "bad-model", "capabilityScore": "not-a-float"},
        ]
        scores = _extract_capability_scores(provider)
        assert "bad-model" not in scores

    def test_returns_empty_on_provider_error(self):
        provider = MagicMock()
        provider.available_models.side_effect = Exception("network error")
        assert _extract_capability_scores(provider) == {}

    def test_extracts_available_model_names(self):
        provider = _make_provider()
        names = _extract_available_model_names(provider)
        assert "litellm/minimax-m3" in names
        assert "auto" not in names  # auto is excluded


# ---------------------------------------------------------------------------
# resolve_auto_model
# ---------------------------------------------------------------------------

class TestResolveAutoModel:
    def test_returns_model_for_complex_prompt(self):
        slot = _make_slot()
        provider = _make_provider()
        backend, model = resolve_auto_model(
            slot=slot,
            message="Implement a red-black tree with insertion and deletion in Python",
            provider=provider,
            kiro_available=False,
        )
        # Should route to a capable model
        assert model in ("litellm/minimax-m3", "opencode/big-pickle")
        assert backend == "opencode"

    def test_returns_cheap_model_for_trivial_prompt(self):
        slot = _make_slot()
        provider = _make_provider()
        backend, model = resolve_auto_model(
            slot=slot,
            message="hi",
            provider=provider,
            kiro_available=False,
        )
        # Cheap task → cheap model
        assert model in ("litellm/gemma-4-31b",)

    def test_returns_empty_on_error(self):
        """When SVMRouter itself crashes, returns ("", "") fallback."""
        slot = _make_slot()
        provider = _make_provider()
        with patch("kiro_crew.routing.auto_router.SVMRouter") as mock_svm_cls:
            mock_svm_cls.get_or_load.side_effect = RuntimeError("svm crash")
            backend, model = resolve_auto_model(
                slot=slot,
                message="some prompt",
                provider=provider,
            )
        assert (backend, model) == ("", "")

    def test_appends_routing_label(self):
        slot = _make_slot()
        provider = _make_provider()
        resolve_auto_model(
            slot=slot,
            message="Write a binary search implementation",
            provider=provider,
            kiro_available=False,
        )
        assert hasattr(slot, "_routing_labels")
        assert len(slot._routing_labels) >= 1
        assert slot._routing_labels[-1] in ("cheap", "not_cheap")

    def test_safe_only_restricts_to_safe_models(self):
        slot = _make_slot()
        slot._safe_only = True
        # Only litellm models are safe
        safe_models = [
            {"name": "litellm/minimax-m3",  "capability_score": 0.90, "safe": True},
            {"name": "litellm/gemma-4-31b", "capability_score": 0.30, "safe": True},
        ]
        provider = _make_provider(safe_models)
        backend, model = resolve_auto_model(
            slot=slot,
            message="Implement a distributed lock in Redis",
            provider=provider,
            kiro_available=False,
            safe_only=True,
        )
        assert model.startswith("litellm/")

    def test_context_promotion_routes_short_followup(self):
        """Short follow-up after 3 complex turns → routes to capable model."""
        slot = _make_slot(labels=["not_cheap", "not_cheap", "not_cheap"])
        provider = _make_provider()
        backend, model = resolve_auto_model(
            slot=slot,
            message="pode corrigir?",   # 2 tokens — short follow-up
            provider=provider,
            kiro_available=False,
        )
        # Context promotion should have elevated this to not_cheap
        assert model in ("litellm/minimax-m3", "opencode/big-pickle")

    def test_no_provider_still_works(self):
        """When provider is None, routing works with no available models."""
        slot = _make_slot()
        backend, model = resolve_auto_model(
            slot=slot,
            message="Write a REST API",
            provider=None,
            kiro_available=False,
        )
        # Should not crash — returns empty or a default
        assert isinstance(backend, str)
        assert isinstance(model, str)

    def test_rate_limited_model_is_skipped(self):
        """If best model is rate-limited, router picks the next one."""
        from kiro_crew.routing.model_availability import ModelAvailabilityChecker
        ModelAvailabilityChecker._instances.clear()
        slot = _make_slot()
        provider = _make_provider()

        # Simulate minimax-m3 rate-limited
        checker = ModelAvailabilityChecker.get_or_create("https://llm.test.com", "sk-test")
        checker.record_rate_limit("litellm/minimax-m3")

        with patch("kiro_crew.routing.auto_router.ModelAvailabilityChecker.get_or_create",
                   return_value=checker), \
             patch("kiro_crew.routing.auto_router._get_litellm_config",
                   return_value=("https://llm.test.com", "sk-test")):
            backend, model = resolve_auto_model(
                slot=slot,
                message="Implement a distributed lock",
                provider=provider,
                kiro_available=False,
            )

        # minimax-m3 is cooled down → should fall back to big-pickle
        assert model != "litellm/minimax-m3"
        ModelAvailabilityChecker._instances.clear()
