"""Routing policy: maps a RouterResult to a (backend, model) decision.

The policy is a pure function with no side effects. All thresholds are
externally supplied (or defaulted) so the tests never need to patch globals.

Priority order (highest first):
  1. Background tasks → always cheap model (gemma-4-31b)
  2. safe_only=True  → never kiro-cli; pick by complexity
  3. Code Generation / Closed QA → strong model (kiro or minimax-m3)
  4. kiro available + complexity > kiro_threshold → kiro-cli
  5. complexity > medium_threshold → minimax-m3
  6. default → gemma-4-31b
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE
from kiro_crew.routing.nvidia_router import RouterResult, _STRONG_TASK_TYPES, _WEAK_TASK_TYPES

if TYPE_CHECKING:
    from kiro_crew.routing.calibration import CalibrationStore

# Default thresholds (overridden at runtime by CalibrationStore)
_DEFAULT_THRESHOLDS: dict[str, float] = {
    "kiro_threshold": 0.65,   # complexity > this → kiro-cli (Claude/Bedrock)
    "medium_threshold": 0.35, # complexity > this → minimax-m3
    # below medium_threshold → gemma-4-31b
}

# Model identifiers
_MODEL_KIRO = "auto"
_MODEL_MINIMAX = "litellm/minimax-m3"
_MODEL_GEMMA = "litellm/gemma-4-31b"


@dataclass
class RoutingDecision:
    """The output of the routing policy.

    Fields:
      backend   — ACP backend string (ACP_BACKEND_KIRO or ACP_BACKEND_OPENCODE)
      model     — model identifier to pass in session/prompt ("auto" defers to backend)
      reason    — human-readable explanation for logging/debugging
      complexity — the complexity score that drove the decision
      task_type  — the classified task type (from RouterResult)
    """
    backend: str
    model: str
    reason: str
    complexity: float
    task_type: str


def make_routing_decision(
    result: RouterResult,
    task_type: str = "chat",     # "chat" | "background" | "subagent"
    safe_only: bool = False,
    kiro_available: bool = True,
    calibration: "CalibrationStore | None" = None,
) -> RoutingDecision:
    """Translate a RouterResult into a concrete (backend, model) decision.

    This is a pure function — no I/O, no global mutation.  Pass a
    ``CalibrationStore`` to use live-calibrated thresholds; omit it to use the
    module-level defaults.

    ``task_type`` is the *orchestration* task type (chat, background, subagent),
    distinct from ``result.task_type`` which is the *prompt* task type.
    """
    thresholds = calibration.thresholds() if calibration else _DEFAULT_THRESHOLDS
    kiro_t: float = thresholds.get("kiro_threshold", _DEFAULT_THRESHOLDS["kiro_threshold"])
    medium_t: float = thresholds.get("medium_threshold", _DEFAULT_THRESHOLDS["medium_threshold"])

    c = result.complexity
    prompt_task = result.task_type

    # ── 1. Background / subagent → always cheapest ──────────────────────────
    if task_type in ("background", "subagent"):
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=_MODEL_GEMMA,
            reason=f"task_type={task_type}, complexity={c:.3f}",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 2. safe_only: never route to kiro-cli (data leaves infra) ──────────
    if safe_only:
        model = _MODEL_MINIMAX if c > medium_t else _MODEL_GEMMA
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"safe_only, complexity={c:.3f}",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 3. Strong prompt task types → force strong model ───────────────────
    #    Code Generation and Closed QA benefit greatly from Claude's code
    #    understanding even at low complexity scores.
    if prompt_task in _STRONG_TASK_TYPES:
        if kiro_available:
            return RoutingDecision(
                backend=ACP_BACKEND_KIRO,
                model=_MODEL_KIRO,
                reason=f"strong_task_type={prompt_task}",
                complexity=c,
                task_type=prompt_task,
            )
        # kiro not available but task demands strength → minimax
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=_MODEL_MINIMAX,
            reason=f"strong_task_type={prompt_task}, kiro_unavailable",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 4. High complexity → kiro (best quality + MCP tools) ───────────────
    if kiro_available and c > kiro_t:
        return RoutingDecision(
            backend=ACP_BACKEND_KIRO,
            model=_MODEL_KIRO,
            reason=f"complexity={c:.3f}>{kiro_t}",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 5. Weak task + low complexity → always cheap ───────────────────────
    if prompt_task in _WEAK_TASK_TYPES and c <= medium_t:
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=_MODEL_GEMMA,
            reason=f"weak_task={prompt_task}, complexity={c:.3f}<={medium_t}",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 6. Medium complexity → minimax ─────────────────────────────────────
    if c > medium_t:
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=_MODEL_MINIMAX,
            reason=f"medium_complexity={c:.3f}",
            complexity=c,
            task_type=prompt_task,
        )

    # ── 7. Low complexity / default → gemma ────────────────────────────────
    return RoutingDecision(
        backend=ACP_BACKEND_OPENCODE,
        model=_MODEL_GEMMA,
        reason=f"low_complexity={c:.3f}",
        complexity=c,
        task_type=prompt_task,
    )
