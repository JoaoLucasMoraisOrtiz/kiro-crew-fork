"""Unit tests for NvidiaComplexityRouter and the feature fallback (Etapa 2).

These tests run purely on the fallback path — no real model download is needed.
The model-loading path is validated by checking that errors are swallowed and
the fallback is returned.
"""
from pathlib import Path

import pytest

from kiro_crew.routing.nvidia_router import (
    NvidiaComplexityRouter,
    RouterResult,
    _STRONG_TASK_TYPES,
    _WEAK_TASK_TYPES,
)
from kiro_crew.routing.routing_policy import (
    RoutingDecision,
    make_routing_decision,
    _DEFAULT_THRESHOLDS,
)
from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE
from kiro_crew.routing.calibration import CalibrationStore


# ── Helpers ────────────────────────────────────────────────────────────────


def _fallback_router() -> NvidiaComplexityRouter:
    """Router with no model loaded — always uses feature fallback."""
    r = NvidiaComplexityRouter.__new__(NvidiaComplexityRouter)
    r._model_dir = Path("/nonexistent")
    r._model = None
    r._tokenizer = None
    r._loaded = False
    return r


def _result(
    task_type: str = "Other",
    complexity: float = 0.5,
    reasoning: float = 0.4,
    creativity: float = 0.1,
    domain_knowledge: float = 0.3,
    confidence: float = 0.9,
) -> RouterResult:
    return RouterResult(
        task_type=task_type,
        complexity=complexity,
        reasoning=reasoning,
        creativity=creativity,
        domain_knowledge=domain_knowledge,
        confidence=confidence,
        latency_ms=5.0,
        features={},
    )


# ── Feature fallback tests ─────────────────────────────────────────────────


def test_fallback_casual_prompt_low_complexity():
    router = _fallback_router()
    r = router.route("Hi, how are you?")
    assert r.task_type == "Other"
    assert r.complexity < 0.3
    assert r.confidence == 0.0
    assert r.features.get("fallback") is True


def test_fallback_code_prompt_detected():
    router = _fallback_router()
    r = router.route("Write a Python function to sort a list of integers. def sort_list(lst): pass")
    assert r.task_type == "Code Generation"


def test_fallback_summarization_detected():
    router = _fallback_router()
    r = router.route("Summarize the following article in three sentences.")
    assert r.task_type == "Summarization"


def test_fallback_complexity_increases_with_code():
    router = _fallback_router()
    r_code = router.route("Implement a balanced BST with delete in Python. def delete(self, key): pass")
    r_casual = router.route("What is the weather today?")
    assert r_code.complexity > r_casual.complexity


def test_fallback_complexity_bounded_0_1():
    router = _fallback_router()
    very_long = " ".join(["word"] * 1000)
    r = router.route(very_long)
    assert 0.0 <= r.complexity <= 1.0


def test_fallback_math_prompt_high_complexity():
    router = _fallback_router()
    # Multi-step and analysis trigger the heuristic
    r = router.route(
        "Analise os seguintes passos step 1 step 2: derive a integral de e^x, "
        "compare o resultado com a derivada"
    )
    assert r.complexity > 0.3


def test_router_singleton_reset():
    """reset_instance() allows fresh load in tests."""
    NvidiaComplexityRouter.reset_instance()
    assert NvidiaComplexityRouter._instance is None


def test_router_load_failure_falls_back(tmp_path):
    """When the model directory is empty, router still works via fallback."""
    NvidiaComplexityRouter.reset_instance()
    router = NvidiaComplexityRouter.get_or_load(tmp_path)
    r = router.route("Hello world")
    assert isinstance(r, RouterResult)
    assert 0.0 <= r.complexity <= 1.0
    NvidiaComplexityRouter.reset_instance()


# ── RouterResult dataclass ─────────────────────────────────────────────────


def test_router_result_complexity_in_range():
    r = _result(complexity=0.133)
    assert 0.0 <= r.complexity <= 1.0


def test_strong_task_types_not_empty():
    assert "Code Generation" in _STRONG_TASK_TYPES
    assert "Closed QA" in _STRONG_TASK_TYPES


def test_weak_task_types_not_empty():
    assert "Chatbot" in _WEAK_TASK_TYPES
    assert "Other" in _WEAK_TASK_TYPES


# ── Routing policy unit tests ──────────────────────────────────────────────


def test_policy_background_always_gemma():
    """Background tasks → always gemma regardless of complexity."""
    r = _result(task_type="Code Generation", complexity=0.99)
    d = make_routing_decision(r, task_type="background")
    assert d.model == "litellm/gemma-4-31b"
    assert d.backend == ACP_BACKEND_OPENCODE


def test_policy_subagent_always_gemma():
    r = _result(task_type="Open QA", complexity=0.8)
    d = make_routing_decision(r, task_type="subagent")
    assert d.model == "litellm/gemma-4-31b"


def test_policy_safe_only_never_kiro_at_high_complexity():
    r = _result(task_type="Code Generation", complexity=0.95)
    d = make_routing_decision(r, safe_only=True, kiro_available=True)
    assert d.backend == ACP_BACKEND_OPENCODE


def test_policy_safe_only_high_complexity_uses_minimax():
    r = _result(task_type="Open QA", complexity=0.7)
    d = make_routing_decision(r, safe_only=True)
    assert d.model == "litellm/minimax-m3"


def test_policy_safe_only_low_complexity_uses_gemma():
    r = _result(task_type="Chatbot", complexity=0.1)
    d = make_routing_decision(r, safe_only=True)
    assert d.model == "litellm/gemma-4-31b"


def test_policy_code_generation_to_kiro():
    """Code Generation always goes to kiro when available."""
    r = _result(task_type="Code Generation", complexity=0.28)
    d = make_routing_decision(r, kiro_available=True, safe_only=False)
    assert d.backend == ACP_BACKEND_KIRO
    assert d.model == "auto"


def test_policy_code_generation_no_kiro_uses_minimax():
    r = _result(task_type="Code Generation", complexity=0.28)
    d = make_routing_decision(r, kiro_available=False, safe_only=False)
    assert d.backend == ACP_BACKEND_OPENCODE
    assert d.model == "litellm/minimax-m3"


def test_policy_closed_qa_to_kiro():
    r = _result(task_type="Closed QA", complexity=0.3)
    d = make_routing_decision(r, kiro_available=True)
    assert d.backend == ACP_BACKEND_KIRO


def test_policy_chatbot_low_complexity_gemma():
    r = _result(task_type="Chatbot", complexity=0.1)
    d = make_routing_decision(r)
    assert d.model == "litellm/gemma-4-31b"


def test_policy_high_complexity_non_strong_task_kiro():
    r = _result(task_type="Open QA", complexity=0.8)
    d = make_routing_decision(r, kiro_available=True)
    assert d.backend == ACP_BACKEND_KIRO


def test_policy_medium_complexity_minimax():
    r = _result(task_type="Summarization", complexity=0.5)
    d = make_routing_decision(r, kiro_available=False)
    assert d.model == "litellm/minimax-m3"


def test_policy_low_complexity_gemma():
    r = _result(task_type="Open QA", complexity=0.1)
    d = make_routing_decision(r, kiro_available=True)
    assert d.model == "litellm/gemma-4-31b"


def test_policy_respects_high_kiro_threshold():
    """When kiro_threshold is raised, high-complexity prompts still go to opencode."""
    store = CalibrationStore()
    store._data["kiro_threshold"] = 0.99
    r = _result(task_type="Open QA", complexity=0.85)
    d = make_routing_decision(r, kiro_available=True, calibration=store)
    assert d.backend == ACP_BACKEND_OPENCODE


def test_policy_respects_low_kiro_threshold():
    """When kiro_threshold is lowered, more prompts go to kiro."""
    store = CalibrationStore()
    store._data["kiro_threshold"] = 0.30
    r = _result(task_type="Open QA", complexity=0.35)
    d = make_routing_decision(r, kiro_available=True, calibration=store)
    assert d.backend == ACP_BACKEND_KIRO


def test_routing_decision_has_reason():
    r = _result(task_type="Chatbot", complexity=0.1)
    d = make_routing_decision(r)
    assert isinstance(d.reason, str) and len(d.reason) > 0


def test_routing_decision_carries_task_type():
    r = _result(task_type="Extraction", complexity=0.4)
    d = make_routing_decision(r, kiro_available=False)
    assert d.task_type == "Extraction"



# ── available_models constraint tests ─────────────────────────────────────


def test_policy_available_models_excludes_minimax():
    """When minimax-m3 is not available, medium falls back to gemma."""
    r = _result(task_type="Open QA", complexity=0.5)
    d = make_routing_decision(
        r,
        kiro_available=False,
        available_models=["litellm/gemma-4-31b"],  # only gemma available
    )
    assert d.model == "litellm/gemma-4-31b"


def test_policy_available_models_kiro_unavailable_strong_task_uses_best():
    """Code Generation + no kiro → uses best available opencode model."""
    r = _result(task_type="Code Generation", complexity=0.3)
    d = make_routing_decision(
        r,
        kiro_available=False,
        available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
    )
    assert d.backend == ACP_BACKEND_OPENCODE
    assert d.model == "litellm/minimax-m3"  # best available


def test_policy_available_models_kiro_unavailable_strong_task_only_gemma():
    """Code Generation + no kiro + only gemma → gemma (not error)."""
    r = _result(task_type="Code Generation", complexity=0.3)
    d = make_routing_decision(
        r,
        kiro_available=False,
        available_models=["litellm/gemma-4-31b"],
    )
    assert d.backend == ACP_BACKEND_OPENCODE
    assert d.model == "litellm/gemma-4-31b"


def test_policy_available_models_only_kiro_but_kiro_unavailable():
    """If no opencode models listed but kiro is also unavailable → falls back."""
    r = _result(task_type="Chatbot", complexity=0.1)
    # No models at all → uses _OPENCODE_MODEL_PREFERENCE fallback
    d = make_routing_decision(r, kiro_available=False, available_models=[])
    assert d.backend == ACP_BACKEND_OPENCODE  # must not raise


def test_policy_available_models_none_means_no_constraint():
    """available_models=None (default) → backward-compatible behavior."""
    r = _result(task_type="Open QA", complexity=0.5)
    d = make_routing_decision(r, kiro_available=False, available_models=None)
    # Should still pick minimax as the medium model without constraint
    assert d.model == "litellm/minimax-m3"


def test_policy_available_models_high_complexity_kiro_unavailable():
    """High complexity + kiro unavailable → best available opencode."""
    r = _result(task_type="Open QA", complexity=0.9)
    d = make_routing_decision(
        r,
        kiro_available=False,
        available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
    )
    # Can't go to kiro → best opencode (minimax)
    assert d.backend == ACP_BACKEND_OPENCODE
    assert d.model == "litellm/minimax-m3"


def test_policy_available_models_safe_only_only_gemma():
    """safe_only + only gemma available → gemma at any complexity."""
    r = _result(task_type="Open QA", complexity=0.8)
    d = make_routing_decision(
        r,
        safe_only=True,
        kiro_available=True,
        available_models=["litellm/gemma-4-31b"],
    )
    assert d.backend == ACP_BACKEND_OPENCODE
    assert d.model == "litellm/gemma-4-31b"


def test_policy_available_used_is_set_when_models_provided():
    """available_used field is populated when available_models is passed."""
    r = _result(task_type="Chatbot", complexity=0.1)
    d = make_routing_decision(
        r,
        kiro_available=False,
        available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
    )
    assert d.available_used is not None
    assert len(d.available_used) > 0
