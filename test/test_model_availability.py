"""
Tests for ModelAvailabilityChecker.

Covers:
- LiteLLM health parsing (healthy / unhealthy / cooled_down extraction)
- Local 429 cooldown registration and expiry
- select_best: cheapest sufficient model, fallback, round-robin tie-break
- filter_available with mixed LiteLLM + opencode models
- Budget info parsing
- Thread safety (basic)
"""
from __future__ import annotations

import time
import threading
from unittest.mock import patch, MagicMock
import json
import pytest

from kiro_crew.routing.model_availability import (
    ModelAvailabilityChecker,
    _RATE_LIMIT_COOLDOWN_SECS,
    _DEFAULT_CAPABILITY_SCORE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_checker(litellm_url: str = "https://llm.example.com", key: str = "sk-test") -> ModelAvailabilityChecker:
    ModelAvailabilityChecker._instances.clear()
    return ModelAvailabilityChecker.get_or_create(litellm_url, key)


def _mock_health(healthy: list[str], unhealthy: list[str] | None = None, cooled: list[str] | None = None) -> dict:
    def _entry(name: str) -> dict:
        return {"model": name}
    return {
        "healthy_endpoints": [_entry(n) for n in healthy],
        "unhealthy_endpoints": [_entry(n) for n in (unhealthy or [])],
        "cooled_down_deployments": [_entry(n) for n in (cooled or [])],
        "healthy_count": len(healthy),
        "unhealthy_count": len(unhealthy or []),
    }


SCORES = {
    "litellm/minimax-m3":         0.90,
    "litellm/gemma-4-31b":        0.30,
    "opencode/big-pickle":        0.78,
    "opencode/nemotron-3-ultra":  0.75,
    "opencode/hy3-flash":         0.28,
}

ALL_MODELS = list(SCORES.keys())


# ---------------------------------------------------------------------------
# LiteLLM health integration
# ---------------------------------------------------------------------------

class TestLiteLLMHealthParsing:
    def test_healthy_model_is_available(self):
        checker = _make_checker()
        health = _mock_health(["anthropic/MiniMax-M3"])
        with patch.object(checker, "_fetch_litellm_health", return_value=None):
            checker._health_cache = None
        # Inject manually
        from kiro_crew.routing.model_availability import _LiteLLMHealthCache
        checker._health_cache = _LiteLLMHealthCache(
            healthy=frozenset(["anthropic/minimax-m3", "minimax-m3"]),
            unhealthy=frozenset(),
            cooled_down=frozenset(),
            fetched_at=time.monotonic(),
        )
        assert checker.is_available("litellm/minimax-m3") is True

    def test_unhealthy_litellm_model_is_unavailable(self):
        checker = _make_checker()
        from kiro_crew.routing.model_availability import _LiteLLMHealthCache
        checker._health_cache = _LiteLLMHealthCache(
            healthy=frozenset(),
            unhealthy=frozenset(["anthropic/minimax-m3", "minimax-m3"]),
            cooled_down=frozenset(),
            fetched_at=time.monotonic(),
        )
        assert checker.is_available("litellm/minimax-m3") is False

    def test_cooled_down_litellm_model_is_unavailable(self):
        checker = _make_checker()
        from kiro_crew.routing.model_availability import _LiteLLMHealthCache
        checker._health_cache = _LiteLLMHealthCache(
            healthy=frozenset(),
            unhealthy=frozenset(),
            cooled_down=frozenset(["minimax-m3"]),
            fetched_at=time.monotonic(),
        )
        assert checker.is_available("litellm/minimax-m3") is False

    def test_no_health_cache_assumes_available(self):
        checker = _make_checker()
        with patch.object(checker, "_fetch_litellm_health", return_value=None):
            checker._health_cache = None
            assert checker.is_available("litellm/minimax-m3") is True

    def test_opencode_models_not_checked_via_litellm_health(self):
        """opencode free-tier models bypass LiteLLM health check."""
        checker = _make_checker()
        from kiro_crew.routing.model_availability import _LiteLLMHealthCache
        # Even if health marks opencode models as unhealthy (shouldn't happen
        # but defensive), they are not checked via is_litellm_available
        checker._health_cache = _LiteLLMHealthCache(
            healthy=frozenset(),
            unhealthy=frozenset(["big-pickle"]),
            cooled_down=frozenset(),
            fetched_at=time.monotonic(),
        )
        # No local cooldown → still available
        assert checker.is_available("opencode/big-pickle") is True


# ---------------------------------------------------------------------------
# Local 429 cooldown
# ---------------------------------------------------------------------------

class TestLocalCooldown:
    def test_rate_limited_model_is_unavailable(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle")
        assert checker.is_available("opencode/big-pickle") is False

    def test_cooldown_expires(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle", cooldown_secs=0.01)
        time.sleep(0.02)
        assert checker.is_available("opencode/big-pickle") is True

    def test_cooldown_does_not_affect_other_models(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle")
        assert checker.is_available("opencode/nemotron-3-ultra") is True

    def test_filter_available_excludes_cooled_down(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle")
        result = checker.filter_available(["opencode/big-pickle", "opencode/nemotron-3-ultra"])
        assert "opencode/big-pickle" not in result
        assert "opencode/nemotron-3-ultra" in result

    def test_filter_available_empty_when_all_cooled(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle")
        checker.record_rate_limit("opencode/nemotron-3-ultra")
        result = checker.filter_available(["opencode/big-pickle", "opencode/nemotron-3-ultra"])
        assert result == []


# ---------------------------------------------------------------------------
# select_best
# ---------------------------------------------------------------------------

class TestSelectBest:
    def test_selects_cheapest_sufficient_model(self):
        """For complexity=0.55, pick cheapest model with score >= 0.55."""
        checker = _make_checker()
        # big-pickle (0.78) and nemotron (0.75) both qualify; cheapest = nemotron (0.75)
        result = checker.select_best(
            candidates=["litellm/minimax-m3", "opencode/big-pickle", "opencode/nemotron-3-ultra"],
            scores={
                "litellm/minimax-m3":         0.90,
                "opencode/big-pickle":        0.78,
                "opencode/nemotron-3-ultra":  0.75,
            },
            min_score=0.55,
        )
        # Cheapest sufficient: nemotron-3-ultra (0.75) < big-pickle (0.78) < minimax (0.90)
        assert result == "opencode/nemotron-3-ultra"

    def test_falls_back_to_best_when_none_sufficient(self):
        """When no model meets min_score, use the highest-scored available."""
        checker = _make_checker()
        result = checker.select_best(
            candidates=["litellm/gemma-4-31b", "opencode/hy3-flash"],
            scores={"litellm/gemma-4-31b": 0.30, "opencode/hy3-flash": 0.28},
            min_score=0.85,
        )
        # Neither meets 0.85 → fallback = highest = gemma (0.30)
        assert result == "litellm/gemma-4-31b"

    def test_returns_none_when_all_unavailable(self):
        checker = _make_checker()
        checker.record_rate_limit("opencode/big-pickle")
        checker.record_rate_limit("litellm/minimax-m3")
        result = checker.select_best(
            candidates=["opencode/big-pickle", "litellm/minimax-m3"],
            scores=SCORES,
            min_score=0.55,
        )
        assert result is None

    def test_skips_cooled_down_selects_next(self):
        """If the best model is rate-limited, fall back to the next sufficient one."""
        checker = _make_checker()
        checker.record_rate_limit("litellm/minimax-m3")
        result = checker.select_best(
            candidates=["litellm/minimax-m3", "opencode/big-pickle"],
            scores={"litellm/minimax-m3": 0.90, "opencode/big-pickle": 0.78},
            min_score=0.70,
        )
        assert result == "opencode/big-pickle"

    def test_round_robin_tie_break(self):
        """Among models with the same score, prefer the least-used one."""
        checker = _make_checker()
        # Simulate big-pickle selected 5 times, nemotron 1 time
        for _ in range(5):
            checker.record_selection("opencode/big-pickle")
        checker.record_selection("opencode/nemotron-3-ultra")
        # Both have score 0.75, but nemotron was used less
        result = checker.select_best(
            candidates=["opencode/big-pickle", "opencode/nemotron-3-ultra"],
            scores={"opencode/big-pickle": 0.75, "opencode/nemotron-3-ultra": 0.75},
            min_score=0.50,
        )
        assert result == "opencode/nemotron-3-ultra"

    def test_increments_selection_count(self):
        checker = _make_checker()
        checker.select_best(
            candidates=["opencode/big-pickle"],
            scores={"opencode/big-pickle": 0.78},
            min_score=0.50,
        )
        with checker._lock:
            count = checker._model_states.get("opencode/big-pickle")
        assert count is not None
        assert count.selection_count == 1


# ---------------------------------------------------------------------------
# Budget info
# ---------------------------------------------------------------------------

class TestBudgetInfo:
    def test_budget_remaining_calculated(self):
        checker = _make_checker()
        mock_response = {
            "info": {
                "spend": 3.70,
                "max_budget": 5.0,
                "budget_reset_at": "2026-09-01T00:00:00+00:00",
            }
        }

        class _FakeResponse:
            def read(self): return json.dumps(mock_response).encode()
            def __enter__(self): return self
            def __exit__(self, *a): pass

        with patch("urllib.request.urlopen", return_value=_FakeResponse()):
            info = checker.get_budget_info()

        assert abs(info["spend"] - 3.70) < 0.01
        assert abs(info["max_budget"] - 5.0) < 0.01
        assert abs(info["budget_remaining"] - 1.30) < 0.01

    def test_no_litellm_url_returns_empty(self):
        checker = ModelAvailabilityChecker(litellm_base_url="", litellm_api_key="")
        assert checker.get_budget_info() == {}

    def test_fetch_error_returns_empty(self):
        checker = _make_checker()
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=Exception("timeout")):
            assert checker.get_budget_info() == {}


# ---------------------------------------------------------------------------
# Thread safety (basic smoke test)
# ---------------------------------------------------------------------------

class TestThreadSafety:
    def test_concurrent_rate_limit_and_filter(self):
        checker = _make_checker()
        models = [f"opencode/model-{i}" for i in range(10)]
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                checker.record_rate_limit(models[idx % len(models)])
                checker.filter_available(models)
                checker.record_selection(models[idx % len(models)])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Thread errors: {errors}"
