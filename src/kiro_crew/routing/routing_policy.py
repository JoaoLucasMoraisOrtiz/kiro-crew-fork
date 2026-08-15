"""Routing policy: maps a RouterResult to a (backend, model) decision.

The policy is a pure function with no side effects. All thresholds are
externally supplied (or defaulted) so the tests never need to patch globals.

Key invariant: routing decisions are constrained to *available* models/backends.
Pass ``available_models`` (the list from /api/models) and ``kiro_available``
(whether the kiro-cli backend is running) so the policy never emits a decision
for a resource that cannot serve a turn.

Priority order (highest first):
  1. Background tasks → always cheapest available model
  2. safe_only=True  → never kiro-cli; pick by complexity among available
  3. Code Generation / Closed QA → strongest available model
  4. kiro available + complexity > kiro_threshold → kiro-cli
  5. complexity > medium_threshold → minimax-m3 if available, else gemma
  6. default → cheapest available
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
    "medium_threshold": 0.35, # complexity > this → medium model
    # below medium_threshold → cheapest model
}

# Canonical model identifiers, in descending capability/cost order
_MODEL_KIRO = "auto"
_MODEL_MINIMAX = "litellm/minimax-m3"
_MODEL_GEMMA = "litellm/gemma-4-31b"

# Default preference order for opencode models (strongest → cheapest)
_OPENCODE_MODEL_PREFERENCE = [_MODEL_MINIMAX, _MODEL_GEMMA]


@dataclass
class RoutingDecision:
    """The output of the routing policy.

    Fields:
      backend        — ACP backend string
      model          — model identifier to pass in session/prompt
      reason         — human-readable explanation for logging/debugging
      complexity     — the complexity score that drove the decision
      task_type      — the classified task type (from RouterResult)
      available_used — subset of available_models actually considered
    """
    backend: str
    model: str
    reason: str
    complexity: float
    task_type: str
    available_used: list[str] | None = None


def make_routing_decision(
    result: RouterResult,
    task_type: str = "chat",          # "chat" | "background" | "subagent"
    safe_only: bool = False,
    kiro_available: bool = True,
    available_models: list[str] | None = None,  # model_names from /api/models
    calibration: "CalibrationStore | None" = None,
) -> RoutingDecision:
    """Translate a RouterResult into a concrete (backend, model) decision.

    ``available_models`` constrains decisions to what is actually served.
    When None, falls back to the full preference list (backward-compatible).

    If kiro_available is False, kiro-cli backend is never selected.
    If a preferred model is not in available_models, falls back to the next
    cheapest available model rather than erroring.
    """
    thresholds = calibration.thresholds() if calibration else _DEFAULT_THRESHOLDS
    kiro_t: float = thresholds.get("kiro_threshold", _DEFAULT_THRESHOLDS["kiro_threshold"])
    medium_t: float = thresholds.get("medium_threshold", _DEFAULT_THRESHOLDS["medium_threshold"])

    c = result.complexity
    prompt_task = result.task_type

    # Build an ordered list of opencode models we can actually use
    if available_models is not None:
        avail_set = set(available_models)
        # Ordered: strongest first, only keep models that are in available_models
        opencode_models = [m for m in _OPENCODE_MODEL_PREFERENCE if m in avail_set]
        # If nothing from our preferred list is available, use whatever is available
        if not opencode_models:
            opencode_models = [m for m in available_models
                               if m not in ("auto",) and m.startswith("litellm/")]
        # Last resort: use first available model of any kind
        if not opencode_models and available_models:
            opencode_models = [m for m in available_models if m != "auto"]
    else:
        opencode_models = list(_OPENCODE_MODEL_PREFERENCE)

    # Helper: best (strongest) and cheapest available opencode model
    def best_opencode(reason_suffix: str = "") -> RoutingDecision:
        model = opencode_models[0] if opencode_models else _MODEL_GEMMA
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"best_opencode{reason_suffix}, complexity={c:.3f}",
            complexity=c, task_type=prompt_task, available_used=opencode_models,
        )

    def cheap_opencode(reason_suffix: str = "") -> RoutingDecision:
        model = opencode_models[-1] if opencode_models else _MODEL_GEMMA
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"cheap_opencode{reason_suffix}, complexity={c:.3f}",
            complexity=c, task_type=prompt_task, available_used=opencode_models,
        )

    def medium_opencode(reason_suffix: str = "") -> RoutingDecision:
        # Pick the first model that is at least "medium strength"
        # (prefers minimax over gemma; if neither available, takes best)
        for pref in (_MODEL_MINIMAX,):
            if available_models is None or pref in set(available_models or []):
                return RoutingDecision(
                    backend=ACP_BACKEND_OPENCODE,
                    model=pref,
                    reason=f"medium_opencode{reason_suffix}, complexity={c:.3f}",
                    complexity=c, task_type=prompt_task, available_used=opencode_models,
                )
        return best_opencode(reason_suffix)

    # ── 1. Background / subagent → always cheapest available ────────────────
    if task_type in ("background", "subagent"):
        return cheap_opencode(f"_{task_type}")

    # ── 2. safe_only: never route to kiro-cli ──────────────────────────────
    if safe_only:
        if c > medium_t:
            return medium_opencode("_safe_only")
        return cheap_opencode("_safe_only")

    # ── 3. Strong prompt task types → force strongest available ────────────
    if prompt_task in _STRONG_TASK_TYPES:
        if kiro_available:
            return RoutingDecision(
                backend=ACP_BACKEND_KIRO,
                model=_MODEL_KIRO,
                reason=f"strong_task_type={prompt_task}",
                complexity=c, task_type=prompt_task,
            )
        # kiro not available → use best opencode model
        return best_opencode(f"_strong_task={prompt_task}_kiro_unavailable")

    # ── 4. High complexity → kiro (best quality + MCP tools) ───────────────
    if kiro_available and c > kiro_t:
        return RoutingDecision(
            backend=ACP_BACKEND_KIRO,
            model=_MODEL_KIRO,
            reason=f"complexity={c:.3f}>{kiro_t}",
            complexity=c, task_type=prompt_task,
        )

    # ── 5. Weak task + low complexity → always cheap ───────────────────────
    if prompt_task in _WEAK_TASK_TYPES and c <= medium_t:
        return cheap_opencode(f"_weak_task={prompt_task}")

    # ── 6. Medium complexity → medium model ────────────────────────────────
    if c > medium_t:
        return medium_opencode()

    # ── 7. Low complexity / default → cheapest available ───────────────────
    return cheap_opencode("_default")
