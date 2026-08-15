"""
Tests for context-aware session promotion in RoutingPolicy.

These tests cover:
  - _should_promote_from_context helper (unit)
  - make_routing_decision with session_history (integration)
  - Edge cases: not enough history, prompt too long, already complex
  - Background/subagent tasks are NOT promoted
  - safe_only tasks are NOT promoted
  - context_promoted flag is correctly set on RoutingDecision
  - Simulation against real-session flip patterns (regression)
"""
from __future__ import annotations

import pytest

from kiro_crew.routing.routing_policy import (
    _CONTEXT_PROMOTE_CEILING,
    _CONTEXT_PROMOTE_TO,
    _CONTEXT_SHORT_TOKENS,
    _CONTEXT_WINDOW,
    _should_promote_from_context,
    make_routing_decision,
)
from kiro_crew.routing.nvidia_router import RouterResult
from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cheap_result(prompt: str = "ok") -> RouterResult:
    """RouterResult that looks cheap in isolation (complexity below kiro_threshold)."""
    return RouterResult(
        task_type="Chatbot",
        complexity=0.05,
        reasoning=0.05,
        creativity=0.05,
        domain_knowledge=0.05,
        confidence=0.90,
        latency_ms=1.0,
        features={},
    )


def _ambiguous_result(complexity: float = 0.20) -> RouterResult:
    """RouterResult with low-but-not-zero complexity — typical follow-up."""
    return RouterResult(
        task_type="Other",
        complexity=complexity,
        reasoning=0.10,
        creativity=0.05,
        domain_knowledge=0.10,
        confidence=0.70,
        latency_ms=1.0,
        features={},
    )


def _strong_history(n: int = _CONTEXT_WINDOW) -> list[str]:
    """n consecutive not_cheap labels."""
    return ["not_cheap"] * n


# ---------------------------------------------------------------------------
# Unit tests: _should_promote_from_context
# ---------------------------------------------------------------------------

class TestShouldPromoteFromContext:
    def test_promotes_short_prompt_after_complex_history(self):
        assert _should_promote_from_context(
            prompt="pode corrigir?",           # 2 tokens — short
            raw_complexity=0.10,
            session_history=_strong_history(),
        ) is True

    def test_no_promote_when_history_none(self):
        assert _should_promote_from_context(
            prompt="ok, pode liberar",
            raw_complexity=0.10,
            session_history=None,
        ) is False

    def test_no_promote_when_history_too_short(self):
        # Only 2 prior turns, window=3 → not enough
        assert _should_promote_from_context(
            prompt="sim",
            raw_complexity=0.05,
            session_history=["not_cheap", "not_cheap"],
        ) is False

    def test_no_promote_when_last_turn_was_cheap(self):
        # Last turn was cheap → no promotion
        history = ["not_cheap", "not_cheap", "cheap"]
        assert _should_promote_from_context(
            prompt="pode corrigir?",
            raw_complexity=0.10,
            session_history=history,
        ) is False

    def test_no_promote_when_prompt_is_long(self):
        # 16 tokens — above _CONTEXT_SHORT_TOKENS (15)
        long_prompt = "pode corrigir o erro no componente de autenticação do frontend React por favor agora mesmo"
        assert len(long_prompt.split()) >= _CONTEXT_SHORT_TOKENS
        assert _should_promote_from_context(
            prompt=long_prompt,
            raw_complexity=0.10,
            session_history=_strong_history(),
        ) is False

    def test_no_promote_when_already_medium_complexity(self):
        # complexity >= _CONTEXT_PROMOTE_CEILING → already medium, no promotion needed
        assert _should_promote_from_context(
            prompt="sim, pode ir",
            raw_complexity=_CONTEXT_PROMOTE_CEILING,
            session_history=_strong_history(),
        ) is False

    def test_no_promote_just_below_ceiling(self):
        # Just below ceiling → promotes
        assert _should_promote_from_context(
            prompt="pode ir",
            raw_complexity=_CONTEXT_PROMOTE_CEILING - 0.01,
            session_history=_strong_history(),
        ) is True

    def test_uses_only_last_window_turns(self):
        # First turn was cheap but it's outside the window → still promotes
        history = ["cheap"] + ["not_cheap"] * _CONTEXT_WINDOW
        assert _should_promote_from_context(
            prompt="ok",
            raw_complexity=0.10,
            session_history=history,
        ) is True

    def test_mixed_labels_in_window_no_promote(self):
        # One cheap in the last window → no promotion
        history = ["not_cheap"] * (_CONTEXT_WINDOW - 1) + ["cheap"]
        assert _should_promote_from_context(
            prompt="ok",
            raw_complexity=0.10,
            session_history=history,
        ) is False

    def test_3class_medium_label_counts_as_not_cheap(self):
        # "medium" and "strong" should also block cheap routing
        history = ["strong", "medium", "not_cheap"]
        assert _should_promote_from_context(
            prompt="certo",
            raw_complexity=0.05,
            session_history=history,
        ) is True


# ---------------------------------------------------------------------------
# Integration tests: make_routing_decision with session_history
# ---------------------------------------------------------------------------

_AVAIL = ["litellm/minimax-m3", "litellm/gemma-4-31b"]


class TestContextPromotionInPolicy:
    def test_short_followup_promoted_to_kiro_after_complex_session(self):
        """'pode corrigir?' after 3 complex turns → routes to kiro."""
        decision = make_routing_decision(
            result=_ambiguous_result(0.10),
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="pode corrigir?",
        )
        assert decision.backend == ACP_BACKEND_KIRO
        assert decision.context_promoted is True

    def test_context_promoted_flag_set(self):
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="sim",
        )
        assert decision.context_promoted is True

    def test_no_promotion_without_history(self):
        """Same prompt, no history → stays cheap."""
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=None,
            prompt="sim",
        )
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert decision.context_promoted is False

    def test_no_promotion_for_background_task(self):
        """Background tasks are never promoted — always cheap."""
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="background",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="sim",
        )
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert decision.context_promoted is False

    def test_no_promotion_for_subagent_task(self):
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="subagent",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="sim",
        )
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert decision.context_promoted is False

    def test_no_promotion_when_safe_only(self):
        """safe_only=True skips context promotion (kiro is already excluded)."""
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="chat",
            safe_only=True,
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="sim",
        )
        # safe_only → opencode regardless
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert decision.context_promoted is False

    def test_no_promotion_when_kiro_unavailable(self):
        """If kiro is down, promotion still runs but result goes to best opencode."""
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="chat",
            kiro_available=False,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="sim",
        )
        # kiro unavailable → falls to opencode best model
        assert decision.backend == ACP_BACKEND_OPENCODE
        # complexity was promoted but kiro not available → best_opencode
        assert decision.complexity == _CONTEXT_PROMOTE_TO

    def test_already_complex_prompt_unchanged(self):
        """A prompt already above kiro_threshold is not affected by promotion."""
        strong = RouterResult(
            task_type="Code Generation",
            complexity=0.80,
            reasoning=0.70,
            creativity=0.30,
            domain_knowledge=0.60,
            confidence=0.95,
            latency_ms=1.0,
            features={},
        )
        decision = make_routing_decision(
            result=strong,
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=_strong_history(),
            prompt="implemente o algoritmo de Dijkstra com heap binário e benchmarke",
        )
        assert decision.backend == ACP_BACKEND_KIRO
        assert decision.context_promoted is False  # promotion not needed


# ---------------------------------------------------------------------------
# Regression: real session flip patterns
# ---------------------------------------------------------------------------

class TestRealSessionFlips:
    """
    These prompts triggered the flip (cheap→not_cheap) in the real-session
    evaluation. They should route to kiro when preceded by complex turns.
    """

    COMPLEX_SESSION = ["not_cheap", "not_cheap", "not_cheap", "not_cheap"]

    @pytest.mark.parametrize("prompt,raw_complexity", [
        ("pode corrigir esses dois pontos.", 0.05),
        ("faltou falar para o claude continuar a sessão", 0.10),
        ("ok, pode liberar e ver se ele consegue fazer a tarefa com corretude.", 0.15),
        ("ele está processando, já entra em contato", 0.05),
        ("veja a nova mensagem do claude, e atualize seu plano", 0.20),
        ("faça um zip da pasta, ficou 30min rodando e não baixou.", 0.10),
        ("me de o comando para eu rodar e poder reportar o erro", 0.10),
    ])
    def test_real_followup_promoted_in_complex_session(self, prompt: str, raw_complexity: float):
        result = _ambiguous_result(raw_complexity)
        decision = make_routing_decision(
            result=result,
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=self.COMPLEX_SESSION,
            prompt=prompt,
        )
        assert decision.backend == ACP_BACKEND_KIRO, (
            f"Expected kiro for '{prompt}' (complexity={raw_complexity}), "
            f"got {decision.backend} (promoted={decision.context_promoted}, "
            f"reason={decision.reason})"
        )
        assert decision.context_promoted is True

    def test_not_promoted_in_trivial_session(self):
        """Same short prompt in a session of cheap turns → stays cheap."""
        cheap_session = ["cheap", "cheap", "cheap"]
        decision = make_routing_decision(
            result=_ambiguous_result(0.05),
            task_type="chat",
            kiro_available=True,
            available_models=_AVAIL,
            session_history=cheap_session,
            prompt="ok",
        )
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert decision.context_promoted is False



# ---------------------------------------------------------------------------
# Tier-based model selection
# ---------------------------------------------------------------------------

class TestTierBasedRouting:
    """When capability_scores is provided, routing picks cheapest sufficient model."""

    REAL_MODELS = [
        "litellm/minimax-m3",
        "litellm/gemma-4-31b",
        "opencode/big-pickle",
        "opencode/smol-pickle",
        "opencode/nemotron-3-ultra-free",
        "opencode/hy3",
        "opencode/hy3-flash",
        "opencode/eureka-7b-free",
        "opencode/qwen2.5-coder-32b-instruct",
    ]
    REAL_SCORES = {
        "litellm/minimax-m3":                 0.90,
        "litellm/gemma-4-31b":                0.30,
        "opencode/big-pickle":                0.78,
        "opencode/smol-pickle":               0.50,
        "opencode/nemotron-3-ultra-free":     0.75,
        "opencode/hy3":                       0.55,
        "opencode/hy3-flash":                 0.28,
        "opencode/eureka-7b-free":            0.22,
        "opencode/qwen2.5-coder-32b-instruct":0.70,
    }

    def test_strong_task_routes_to_capable_model(self):
        """A complex prompt routes to a model with sufficient capability score."""
        strong_result = RouterResult(
            task_type="Code Generation", complexity=0.80,
            reasoning=0.70, creativity=0.20, domain_knowledge=0.60,
            confidence=0.95, latency_ms=1.0, features={},
        )
        decision = make_routing_decision(
            result=strong_result,
            task_type="chat",
            kiro_available=False,
            available_models=self.REAL_MODELS,
            capability_scores=self.REAL_SCORES,
        )
        assert decision.backend == ACP_BACKEND_OPENCODE
        assert self.REAL_SCORES.get(decision.model, 0) >= 0.70

    def test_cheap_task_routes_to_cheapest_sufficient_model(self):
        """Complexity=0.05 → pick model with score >= 0.05 and lowest score (cheapest)."""
        cheap = RouterResult(
            task_type="Chatbot", complexity=0.05,
            reasoning=0.05, creativity=0.05, domain_knowledge=0.05,
            confidence=0.95, latency_ms=1.0, features={},
        )
        decision = make_routing_decision(
            result=cheap,
            task_type="chat",
            kiro_available=False,
            available_models=self.REAL_MODELS,
            capability_scores=self.REAL_SCORES,
        )
        # Any model with score >= 0.05; cheapest = eureka-7b (0.22) or hy3-flash (0.28)
        assert self.REAL_SCORES.get(decision.model, 1.0) < 0.50

    def test_no_scores_falls_back_to_preference_list(self):
        """When capability_scores is None, the static _OPENCODE_MODEL_PREFERENCE is used."""
        strong_result = RouterResult(
            task_type="Code Generation", complexity=0.80,
            reasoning=0.70, creativity=0.20, domain_knowledge=0.60,
            confidence=0.95, latency_ms=1.0, features={},
        )
        decision = make_routing_decision(
            result=strong_result,
            task_type="chat",
            kiro_available=False,
            available_models=self.REAL_MODELS,
            capability_scores=None,
        )
        assert decision.backend == ACP_BACKEND_OPENCODE

    def test_safe_only_with_scores_uses_safe_models(self):
        """safe_only=True restricts to safe=True models (litellm/*)."""
        safe_models = [m for m in self.REAL_MODELS if m.startswith("litellm/")]
        safe_scores = {k: v for k, v in self.REAL_SCORES.items() if k.startswith("litellm/")}
        strong_result = RouterResult(
            task_type="Code Generation", complexity=0.80,
            reasoning=0.70, creativity=0.20, domain_knowledge=0.60,
            confidence=0.95, latency_ms=1.0, features={},
        )
        decision = make_routing_decision(
            result=strong_result,
            task_type="chat",
            kiro_available=False,
            safe_only=True,
            available_models=safe_models,
            capability_scores=safe_scores,
        )
        assert decision.model.startswith("litellm/")
