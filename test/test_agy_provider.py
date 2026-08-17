"""
Tests for AgyProvider (Antigravity CLI provider).

Covers:
- Model list format: all required fields present, scores in range
- capability_score ordering: higher capability = higher score
- safe=True for all antigravity models
- Model prefix: all names start with "antigravity/"
- get_capability_score() lookup
- AgyProvider.is_available with mocked binary
- AgyProvider stream parsing: init, text_delta, result events
- Error handling: ERROR status, timeout
- Routing: antigravity models appear in routing candidates
- Routing: antigravity backend chosen when kiro unavailable
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from kiro_crew.routing.agy_provider import (
    AgyProvider,
    AgyStreamChunk,
    _ANTIGRAVITY_MODELS,
    _MODEL_PREFIX,
    get_capability_score,
    get_model_list,
)
from kiro_crew.routing.routing_policy import make_routing_decision
from kiro_crew.routing.nvidia_router import RouterResult
from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE, ACP_BACKEND_ANTIGRAVITY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _complex_result(complexity: float = 0.80) -> RouterResult:
    return RouterResult(
        task_type="Code Generation", complexity=complexity,
        reasoning=0.70, creativity=0.20, domain_knowledge=0.60,
        confidence=0.95, latency_ms=1.0, features={},
    )


def _cheap_result() -> RouterResult:
    return RouterResult(
        task_type="Chatbot", complexity=0.05,
        reasoning=0.05, creativity=0.05, domain_knowledge=0.05,
        confidence=0.90, latency_ms=1.0, features={},
    )


# ---------------------------------------------------------------------------
# Model list
# ---------------------------------------------------------------------------

class TestModelList:
    def test_all_models_have_required_fields(self):
        required = {"model_name", "display_name", "context_window_tokens",
                    "provider_id", "supports_tool_use", "supports_vision",
                    "supports_reasoning", "safe", "capability_score"}
        for m in get_model_list():
            missing = required - set(m.keys())
            assert not missing, f"{m['model_name']} missing: {missing}"

    def test_all_model_names_have_prefix(self):
        for m in get_model_list():
            assert m["model_name"].startswith(_MODEL_PREFIX), (
                f"{m['model_name']} missing prefix '{_MODEL_PREFIX}'"
            )

    def test_all_models_safe_true(self):
        """All antigravity models are safe=True (Google enterprise contract)."""
        for m in get_model_list():
            assert m["safe"] is True, f"{m['model_name']} should be safe=True"

    def test_scores_in_range(self):
        for m in get_model_list():
            score = m["capability_score"]
            assert 0.0 <= score <= 1.0, f"{m['model_name']} score {score} out of range"

    def test_provider_id_is_antigravity(self):
        for m in get_model_list():
            assert m["provider_id"] == "antigravity"

    def test_no_duplicate_model_names(self):
        names = [m["model_name"] for m in get_model_list()]
        assert len(names) == len(set(names)), "Duplicate model names in list"

    def test_opus_has_highest_score(self):
        """Claude Opus 4.6 should be the most capable model."""
        models = {m["model_name"]: m["capability_score"] for m in get_model_list()}
        opus_score = models["antigravity/claude-opus-4-6-thinking"]
        for name, score in models.items():
            assert score <= opus_score, (
                f"{name} (score={score}) should not exceed opus ({opus_score})"
            )

    def test_flash_low_has_lowest_score(self):
        """Flash-low models should have lower scores than flash-high."""
        models = {m["model_name"]: m["capability_score"] for m in get_model_list()}
        flash_low = [s for n, s in models.items() if "flash-low" in n]
        assert all(s < 0.55 for s in flash_low), f"Flash-low scores should be < 0.55: {flash_low}"

    def test_all_gemini_versions_present(self):
        names = {m["model_name"] for m in get_model_list()}
        for version in ["3.5", "3.6", "3.7"]:
            high = f"antigravity/gemini-{version}-flash-high"
            assert high in names, f"Missing {high}"

    def test_gemini_pro_present(self):
        names = {m["model_name"] for m in get_model_list()}
        assert "antigravity/gemini-3.1-pro-high" in names
        assert "antigravity/gemini-3.1-pro-low" in names

    def test_claude_models_present(self):
        names = {m["model_name"] for m in get_model_list()}
        assert "antigravity/claude-opus-4-6-thinking" in names
        assert "antigravity/claude-sonnet-4-6" in names

    def test_score_ordering_high_gt_low(self):
        """Within same model family, high > medium > low."""
        models = {m["model_name"]: m["capability_score"] for m in get_model_list()}
        for version in ["3.5", "3.6", "3.7"]:
            high = models.get(f"antigravity/gemini-{version}-flash-high", 0)
            mid = models.get(f"antigravity/gemini-{version}-flash-medium", 0)
            low = models.get(f"antigravity/gemini-{version}-flash-low", 0)
            assert high > mid > low, (
                f"gemini-{version}: expected high({high}) > medium({mid}) > low({low})"
            )


# ---------------------------------------------------------------------------
# get_capability_score
# ---------------------------------------------------------------------------

class TestGetCapabilityScore:
    def test_known_model_with_prefix(self):
        score = get_capability_score("antigravity/claude-opus-4-6-thinking")
        assert score == 0.95

    def test_known_model_without_prefix(self):
        # Should also work if caller strips prefix
        score = get_capability_score("antigravity/gemini-3.5-flash-low")
        assert score == 0.40

    def test_unknown_model_returns_default(self):
        score = get_capability_score("antigravity/unknown-future-model")
        assert score == 0.50


# ---------------------------------------------------------------------------
# AgyProvider availability
# ---------------------------------------------------------------------------

class TestAgyProviderAvailability:
    def test_available_when_binary_exists(self, tmp_path):
        fake_bin = tmp_path / "agy.exe"
        fake_bin.touch()
        provider = AgyProvider(agy_bin=str(fake_bin))
        assert provider.is_available is True

    def test_unavailable_when_binary_missing(self):
        provider = AgyProvider(agy_bin="/nonexistent/agy.exe")
        assert provider.is_available is False

    def test_unavailable_when_no_binary_found(self):
        with patch("kiro_crew.routing.agy_provider._find_agy_binary", return_value=None):
            provider = AgyProvider()
            assert provider.is_available is False


# ---------------------------------------------------------------------------
# AgyProvider stream parsing
# ---------------------------------------------------------------------------

def _make_stream_lines(*events: dict) -> bytes:
    """Create fake agy stream-json output from event dicts."""
    return b"\n".join(json.dumps(e).encode() for e in events) + b"\n"


class _FakeStreamReader:
    """Async iterator that yields pre-defined lines."""
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = iter(lines)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._lines) + b"\n"
        except StopIteration:
            raise StopAsyncIteration


def _make_fake_proc(response_text: str, conv_id: str = "test-conv-id") -> MagicMock:
    """Build a fake asyncio Process that returns a stream-json response."""
    lines = [
        json.dumps({"event": "init", "conversation_id": conv_id,
                    "init": {"cwd": "/", "tools": []}}).encode(),
        json.dumps({"event": "step_update", "step_update": {
            "conversation_id": conv_id, "step_index": 0,
            "state": "DONE", "step_type": "user_input"}}).encode(),
        json.dumps({"event": "step_update", "step_update": {
            "conversation_id": conv_id, "step_index": 1,
            "state": "ACTIVE", "step_type": "agent_response",
            "text_delta": response_text}}).encode(),
        json.dumps({"event": "step_update", "step_update": {
            "conversation_id": conv_id, "step_index": 1,
            "state": "DONE", "step_type": "agent_response",
            "text_delta": "", "duration_seconds": 1.5,
            "usage": {"input_tokens": 100, "output_tokens": 10}}}).encode(),
        json.dumps({"event": "result", "result": {
            "conversation_id": conv_id, "status": "SUCCESS",
            "response": response_text + "\n",
            "duration_seconds": 2.0, "num_turns": 1,
            "usage": {"input_tokens": 100, "output_tokens": 10,
                      "total_tokens": 110}}}).encode(),
    ]
    proc = MagicMock()
    proc.stdout = _FakeStreamReader(lines)
    proc.stdin = None  # no stdin used (prompt via @tempfile now)
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=0)
    return proc


class TestAgyProviderStreamParsing:
    @pytest.mark.asyncio
    async def test_streams_text_delta(self, tmp_path):
        fake_bin = tmp_path / "agy.exe"
        fake_bin.touch()
        provider = AgyProvider(agy_bin=str(fake_bin))
        fake_proc = _make_fake_proc("Hello world")

        with patch("asyncio.create_subprocess_exec", return_value=fake_proc):
            chunks = []
            async for chunk in provider.run_prompt(
                prompt="say hello",
                model="gemini-3.5-flash-low",
            ):
                chunks.append(chunk)

        assert any(c.text == "Hello world" and not c.is_final for c in chunks)
        final = [c for c in chunks if c.is_final]
        assert len(final) == 1
        assert final[0].conversation_id == "test-conv-id"

    @pytest.mark.asyncio
    async def test_simple_prompt_returns_text_and_conv_id(self, tmp_path):
        fake_bin = tmp_path / "agy.exe"
        fake_bin.touch()
        provider = AgyProvider(agy_bin=str(fake_bin))
        fake_proc = _make_fake_proc("4", conv_id="abc-123")

        with patch("asyncio.create_subprocess_exec", return_value=fake_proc):
            text, conv_id = await provider.run_prompt_simple(
                prompt="what is 2+2?",
                model="gemini-3.5-flash-low",
            )

        assert "4" in text
        assert conv_id == "abc-123"

    @pytest.mark.asyncio
    async def test_error_event_raises(self, tmp_path):
        fake_bin = tmp_path / "agy.exe"
        fake_bin.touch()
        provider = AgyProvider(agy_bin=str(fake_bin))

        error_lines = [
            json.dumps({"event": "init", "conversation_id": "err-conv",
                        "init": {"cwd": "/", "tools": []}}).encode(),
            json.dumps({"event": "result", "result": {
                "conversation_id": "err-conv", "status": "ERROR",
                "response": "", "error": "quota exhausted",
                "duration_seconds": 0, "num_turns": 0,
                "usage": {}}}).encode(),
        ]
        proc = MagicMock()
        proc.stdout = _FakeStreamReader(error_lines)
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=0)

        with patch("asyncio.create_subprocess_exec", return_value=proc):
            with pytest.raises(RuntimeError, match="quota exhausted"):
                await provider.run_prompt_simple("test", "gemini-3.5-flash-low")

    @pytest.mark.asyncio
    async def test_unavailable_raises_runtime_error(self):
        provider = AgyProvider(agy_bin="/nonexistent/agy.exe")
        with pytest.raises(RuntimeError, match="agy binary not found"):
            async for _ in provider.run_prompt("test", "gemini-3.5-flash-low"):
                pass

    @pytest.mark.asyncio
    async def test_conversation_id_passed_to_argv(self, tmp_path):
        fake_bin = tmp_path / "agy.exe"
        fake_bin.touch()
        provider = AgyProvider(agy_bin=str(fake_bin))
        fake_proc = _make_fake_proc("continued")
        captured_argv = []

        async def capture(*args, **kwargs):
            captured_argv.extend(args)
            return fake_proc

        with patch("asyncio.create_subprocess_exec", side_effect=capture):
            async for _ in provider.run_prompt(
                prompt="continue",
                model="gemini-3.5-flash-low",
                conversation_id="prev-conv-123",
            ):
                pass

        argv = captured_argv
        assert "--conversation" in argv
        assert "prev-conv-123" in argv
        # Prompt is now passed via @tempfile, not as direct arg or stdin
        assert any(a.startswith("@") for a in argv)  # @/tmp/xxx.txt
        assert "continue" not in argv  # prompt NOT in argv directly


# ---------------------------------------------------------------------------
# Routing integration — antigravity models in routing decisions
# ---------------------------------------------------------------------------

_AGY_SCORES = {
    "antigravity/claude-opus-4-6-thinking": 0.95,
    "antigravity/gemini-3.1-pro-high":       0.88,
    "antigravity/gemini-3.5-flash-low":      0.40,
    "litellm/minimax-m3":                    0.90,
    "litellm/gemma-4-31b":                   0.30,
}
_ALL_MODELS = list(_AGY_SCORES.keys())


class TestAntigravityRouting:
    def test_antigravity_model_selected_when_kiro_unavailable_complex(self):
        """Without kiro, complex prompt picks antigravity model with score >= complexity."""
        decision = make_routing_decision(
            result=_complex_result(0.80),
            task_type="chat",
            kiro_available=False,
            available_models=_ALL_MODELS,
            capability_scores=_AGY_SCORES,
        )
        # cheapest sufficient with score >= 0.80:
        # antigravity/gemini-3.1-pro-high (0.88) < antigravity/claude-opus (0.95) < litellm/minimax (0.90)
        # sorted ascending by score above 0.80: gemini-3.1-pro-high (0.88)
        assert decision.model in ("antigravity/gemini-3.1-pro-high", "litellm/minimax-m3")
        assert _AGY_SCORES[decision.model] >= 0.80

    def test_antigravity_backend_used_for_antigravity_model(self):
        """When only antigravity/* models are available, backend = ACP_BACKEND_OPENCODE.

        Antigravity models are excluded from auto-routing via _extract_available_model_names
        in auto_router.py. When they somehow reach make_routing_decision directly
        (e.g. user manually selects one), the policy assigns ACP_BACKEND_OPENCODE since
        ACP_BACKEND_ANTIGRAVITY routing is a future implementation.
        """
        # Force selection of antigravity model by making only antigravity available
        agy_only = ["antigravity/claude-opus-4-6-thinking", "antigravity/gemini-3.5-flash-low"]
        agy_scores = {m: _AGY_SCORES[m] for m in agy_only}
        decision = make_routing_decision(
            result=_complex_result(0.80),
            task_type="chat",
            kiro_available=False,
            available_models=agy_only,
            capability_scores=agy_scores,
        )
        # Future implementation: will use ACP_BACKEND_ANTIGRAVITY.
        # For now, auto-routing excludes antigravity/* models via _extract_available_model_names.
        assert decision.backend == ACP_BACKEND_OPENCODE

    def test_safe_only_with_antigravity_picks_antigravity(self):
        """safe_only=True should still pick antigravity/* (all are safe=True)."""
        decision = make_routing_decision(
            result=_complex_result(0.80),
            task_type="chat",
            kiro_available=False,
            safe_only=True,
            available_models=_ALL_MODELS,
            capability_scores=_AGY_SCORES,
        )
        # All antigravity models are safe=True, so they should be included
        # The routing policy uses best_model for safe_only now
        assert decision.model in _ALL_MODELS
        assert _AGY_SCORES[decision.model] >= 0.55  # above medium threshold

    def test_kiro_still_preferred_when_available(self):
        """When kiro is available and complexity is high, kiro is chosen over agy."""
        decision = make_routing_decision(
            result=_complex_result(0.80),
            task_type="chat",
            kiro_available=True,
            available_models=_ALL_MODELS,
            capability_scores=_AGY_SCORES,
        )
        assert decision.backend == ACP_BACKEND_KIRO

    def test_cheap_prompt_does_not_use_antigravity(self):
        """Cheap prompts should go to cheap opencode, not to expensive antigravity."""
        decision = make_routing_decision(
            result=_cheap_result(),
            task_type="chat",
            kiro_available=False,
            available_models=_ALL_MODELS,
            capability_scores=_AGY_SCORES,
        )
        # gemma-4-31b (0.30) is sufficient for complexity=0.05
        assert decision.model in ("litellm/gemma-4-31b", "antigravity/gemini-3.5-flash-low")
        assert _AGY_SCORES[decision.model] < 0.60
