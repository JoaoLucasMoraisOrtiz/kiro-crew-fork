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

Context-aware promotion (session_history):
  When ``session_history`` is provided (a list of prior routing decisions or
  labels in the current session), a short/ambiguous current prompt is promoted
  to ``not_cheap`` if the recent conversation is predominantly complex. This
  handles follow-ups like "ok, pode corrigir" or "onde estão esses templates?"
  that look cheap in isolation but are continuations of a complex task.

  Promotion rule:
    If the current prompt is short (< _CONTEXT_SHORT_TOKENS tokens) AND its
    raw complexity score is below the promotion ceiling
    (_CONTEXT_PROMOTE_CEILING) AND the last _CONTEXT_WINDOW prior turns were
    ALL classified as not_cheap → promote complexity to _CONTEXT_PROMOTE_TO.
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
    "kiro_threshold": 0.55,   # tuned: analysis tasks score 0.55-0.65
    "medium_threshold": 0.30,
    # below medium_threshold → cheapest model
}

# Canonical model identifiers, in descending capability/cost order
_MODEL_KIRO = "auto"
_MODEL_MINIMAX = "litellm/minimax-m3"
_MODEL_GEMMA = "litellm/gemma-4-31b"

# Default preference order for opencode models (strongest → cheapest)
_OPENCODE_MODEL_PREFERENCE = [_MODEL_MINIMAX, _MODEL_GEMMA]

# ── Context-aware session promotion ─────────────────────────────────────────
# A short follow-up in an ongoing complex conversation is promoted to not_cheap.
#
# _CONTEXT_WINDOW:          how many prior turns must all be not_cheap
# _CONTEXT_SHORT_TOKENS:    threshold for "this prompt is short/ambiguous"
# _CONTEXT_PROMOTE_CEILING: only promote when current raw complexity is below this
# _CONTEXT_PROMOTE_TO:      promoted complexity value (just above kiro_threshold)
_CONTEXT_WINDOW: int = 3
_CONTEXT_SHORT_TOKENS: int = 15
_CONTEXT_PROMOTE_CEILING: float = 0.40   # don't promote if already medium+
_CONTEXT_PROMOTE_TO: float = 0.60        # above default kiro_threshold (0.55)


@dataclass
class RoutingDecision:
    """The output of the routing policy.

    Fields:
      backend          — ACP backend string
      model            — model identifier to pass in session/prompt
      reason           — human-readable explanation for logging/debugging
      complexity       — the complexity score that drove the decision
      task_type        — the classified task type (from RouterResult)
      available_used   — subset of available_models actually considered
      context_promoted — True when complexity was raised due to session history
    """
    backend: str
    model: str
    reason: str
    complexity: float
    task_type: str
    available_used: list[str] | None = None
    context_promoted: bool = False


def _should_promote_from_context(
    prompt: str,
    raw_complexity: float,
    session_history: list[str] | None,
) -> bool:
    """Return True if this prompt should be promoted to not_cheap based on
    session history.

    A prompt qualifies when ALL of:
      - session_history has at least _CONTEXT_WINDOW entries
      - all of the last _CONTEXT_WINDOW entries are "not_cheap"
      - the current prompt is short (token count < _CONTEXT_SHORT_TOKENS)
      - raw_complexity < _CONTEXT_PROMOTE_CEILING (not already medium+)

    ``session_history`` is a list of label strings, newest last, e.g.:
      ["not_cheap", "not_cheap", "cheap"]   ← last entry is most recent prior turn

    Labels accepted: "not_cheap", "cheap", "strong", "medium" (3-class).
    Any label that is not "cheap" is treated as not_cheap for this check.
    """
    if not session_history or len(session_history) < _CONTEXT_WINDOW:
        return False

    recent = session_history[-_CONTEXT_WINDOW:]
    all_complex = all(label != "cheap" for label in recent)
    if not all_complex:
        return False

    # Rough token count: split on whitespace
    token_count = len(prompt.split())
    if token_count >= _CONTEXT_SHORT_TOKENS:
        return False

    return raw_complexity < _CONTEXT_PROMOTE_CEILING


def make_routing_decision(
    result: RouterResult,
    task_type: str = "chat",
    safe_only: bool = False,
    kiro_available: bool = True,
    available_models: list[str] | None = None,
    calibration: "CalibrationStore | None" = None,
    session_history: list[str] | None = None,
    prompt: str = "",
    # Optional tier map from /api/models: {"litellm/minimax-m3": "strong", ...}
    # When provided, the policy selects the best available model by tier instead
    # of relying on the static _OPENCODE_MODEL_PREFERENCE list.
    model_tiers: dict[str, str] | None = None,
) -> RoutingDecision:
    """Translate a RouterResult into a concrete (backend, model) decision.

    ``available_models`` constrains decisions to what is actually served.
    When None, falls back to the full preference list (backward-compatible).

    If kiro_available is False, kiro-cli backend is never selected.
    If a preferred model is not in available_models, falls back to the next
    cheapest available model rather than erroring.

    ``session_history`` is a list of prior turn routing labels (newest last),
    e.g. ["not_cheap", "not_cheap", "not_cheap"]. When provided, short/ambiguous
    follow-ups in a complex session are promoted to not_cheap so they don't
    accidentally go to a cheap model mid-task.

    ``prompt`` is the raw input text; used only for context promotion (token
    count). Unused when session_history is None.
    """
    thresholds = calibration.thresholds() if calibration else _DEFAULT_THRESHOLDS
    kiro_t: float = thresholds.get("kiro_threshold", _DEFAULT_THRESHOLDS["kiro_threshold"])
    medium_t: float = thresholds.get("medium_threshold", _DEFAULT_THRESHOLDS["medium_threshold"])

    c = result.complexity
    prompt_task = result.task_type

    # ── Context-aware promotion ──────────────────────────────────────────────
    # Promote a short ambiguous follow-up in an ongoing complex conversation.
    context_promoted = False
    if (
        task_type == "chat"       # only for interactive chat, not background/subagent
        and not safe_only         # safe_only already restricts to opencode
        and _should_promote_from_context(prompt, c, session_history)
    ):
        c = _CONTEXT_PROMOTE_TO
        context_promoted = True

    # Build an ordered list of opencode models we can actually use.
    # When model_tiers is provided (from /api/models), order by tier:
    #   strong → medium → cheap (descending capability)
    # Fallback to static _OPENCODE_MODEL_PREFERENCE when no tier info.
    _TIER_ORDER = {"strong": 0, "medium": 1, "cheap": 2}
    if available_models is not None:
        avail_set = set(available_models)
        if model_tiers:
            # Sort available models by tier (strong first), exclude 'auto'
            opencode_models = sorted(
                [m for m in available_models if m != "auto"],
                key=lambda m: _TIER_ORDER.get(model_tiers.get(m, "medium"), 1),
            )
        else:
            # Fallback: static preference list filtered to available
            opencode_models = [m for m in _OPENCODE_MODEL_PREFERENCE if m in avail_set]
            if not opencode_models:
                opencode_models = [m for m in available_models
                                   if m not in ("auto",) and m.startswith("litellm/")]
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
            context_promoted=context_promoted,
        )

    def cheap_opencode(reason_suffix: str = "") -> RoutingDecision:
        model = opencode_models[-1] if opencode_models else _MODEL_GEMMA
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"cheap_opencode{reason_suffix}, complexity={c:.3f}",
            complexity=c, task_type=prompt_task, available_used=opencode_models,
            context_promoted=context_promoted,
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
                    context_promoted=context_promoted,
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
                context_promoted=context_promoted,
            )
        # kiro not available → use best opencode model
        return best_opencode(f"_strong_task={prompt_task}_kiro_unavailable")

    # ── 4. High complexity → kiro (best quality + MCP tools) ───────────────
    if kiro_available and c >= kiro_t:
        return RoutingDecision(
            backend=ACP_BACKEND_KIRO,
            model=_MODEL_KIRO,
            reason=f"complexity={c:.3f}>{kiro_t}",
            complexity=c, task_type=prompt_task,
            context_promoted=context_promoted,
        )

    # ── 5. Weak task + low complexity → always cheap ───────────────────────
    if prompt_task in _WEAK_TASK_TYPES and c <= medium_t:
        return cheap_opencode(f"_weak_task={prompt_task}")

    # ── 6. Medium complexity → medium model ────────────────────────────────
    if c > medium_t:
        return medium_opencode()

    # ── 7. Low complexity / default → cheapest available ───────────────────
    return cheap_opencode("_default")
