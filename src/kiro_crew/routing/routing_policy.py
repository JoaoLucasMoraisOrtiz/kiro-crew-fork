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
from typing import TYPE_CHECKING, Any

from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE, ACP_BACKEND_ANTIGRAVITY
from kiro_crew.routing.nvidia_router import RouterResult, _STRONG_TASK_TYPES, _WEAK_TASK_TYPES

if TYPE_CHECKING:
    from kiro_crew.routing.calibration import CalibrationStore

# Default thresholds (overridden at runtime by CalibrationStore)
_DEFAULT_THRESHOLDS: dict[str, float] = {
    "kiro_threshold": 0.55,
    "medium_threshold": 0.30,
}

# Canonical model identifiers
_MODEL_KIRO = "auto"
_MODEL_MINIMAX = "litellm/minimax-m3"
_MODEL_GEMMA = "litellm/gemma-4-31b"

# Static fallback preference order (strong → cheap) used when no capability_scores
# are provided. Listed in descending capability order.
_OPENCODE_MODEL_PREFERENCE = [_MODEL_MINIMAX, _MODEL_GEMMA]

# Default capability score for models not in the scores map
_DEFAULT_CAPABILITY_SCORE: float = 0.50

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
    # capability_scores: {model_name: float 0-1} from /api/models.
    # When provided, selects cheapest sufficient model instead of first available.
    # Replaces the old model_tiers dict.
    capability_scores: dict[str, float] | None = None,
    # Optional availability checker for LiteLLM health + 429 cooldown.
    availability: "Any | None" = None,
) -> RoutingDecision:
    """Translate a RouterResult into a concrete (backend, model) decision.

    Model selection with capability_scores:
      Picks the cheapest available model whose capability_score >= complexity.
      Falls back to the most capable available model if none meets the threshold.
      This minimises cost while guaranteeing quality.

    Rate-limit / health awareness:
      When ``availability`` (a ModelAvailabilityChecker) is provided, models
      reported unhealthy by LiteLLM /health or in local 429 cooldown are
      excluded from consideration before scoring.

    Session history promotion:
      Short ambiguous follow-ups in complex sessions are promoted to
      complexity=_CONTEXT_PROMOTE_TO so they don't accidentally go to cheap.
    """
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

    # Build an ordered list of opencode + antigravity models we can actually use.
    # When capability_scores is provided, sort by score descending (most capable first).
    # The helpers best_opencode/cheap_opencode/medium_opencode use this list.
    _scores = capability_scores or {}

    if available_models is not None:
        candidates = [m for m in available_models if m != "auto" and m != "auto-safe"]
        # Apply availability filter if checker provided
        if availability is not None:
            try:
                candidates = availability.filter_available(candidates)
            except Exception:
                pass  # Availability checker error → use all candidates
        if _scores:
            # Sort by score descending (most capable first)
            opencode_models = sorted(
                candidates,
                key=lambda m: _scores.get(m, _DEFAULT_CAPABILITY_SCORE),
                reverse=True,
            )
        else:
            # Fallback: static preference list filtered to available
            avail_set = set(candidates)
            opencode_models = [m for m in _OPENCODE_MODEL_PREFERENCE if m in avail_set]
            if not opencode_models:
                opencode_models = [m for m in candidates if m.startswith("litellm/")]
            if not opencode_models:
                opencode_models = list(candidates)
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
        # Pick the cheapest model that meets the medium complexity bar (c).
        # With capability_scores: pick lowest score >= c (cheapest sufficient).
        # Without scores: prefer minimax over gemma.
        if _scores and opencode_models:
            sufficient = [m for m in opencode_models if _scores.get(m, _DEFAULT_CAPABILITY_SCORE) >= c]
            if sufficient:
                # Cheapest sufficient = last in the descending-score sorted list
                model = sufficient[-1]
            else:
                model = opencode_models[0]  # best available fallback
        else:
            model = _MODEL_MINIMAX if (available_models is None or _MODEL_MINIMAX in set(available_models or [])) else (opencode_models[0] if opencode_models else _MODEL_GEMMA)
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"medium_opencode{reason_suffix}, complexity={c:.3f}",
            complexity=c, task_type=prompt_task, available_used=opencode_models,
            context_promoted=context_promoted,
        )

    def best_model(reason_suffix: str = "") -> RoutingDecision:
        """
        Pick the cheapest sufficient model across ALL available models
        (opencode + antigravity), selecting the one with score >= c.
        Antigravity models use ACP_BACKEND_ANTIGRAVITY; opencode use ACP_BACKEND_OPENCODE.
        Falls back to best_opencode if no scores or no antigravity models available.
        """
        if not _scores or not opencode_models:
            return best_opencode(reason_suffix)
        # Sufficient = score >= complexity threshold; cheapest-sufficient among all
        sufficient = sorted(
            [m for m in opencode_models if _scores.get(m, _DEFAULT_CAPABILITY_SCORE) >= c],
            key=lambda m: _scores.get(m, _DEFAULT_CAPABILITY_SCORE),
        )
        model = sufficient[0] if sufficient else opencode_models[0]
        # Determine backend from model prefix
        backend = ACP_BACKEND_ANTIGRAVITY if model.startswith("antigravity/") else ACP_BACKEND_OPENCODE
        return RoutingDecision(
            backend=backend,
            model=model,
            reason=f"best_model{reason_suffix}, complexity={c:.3f}",
            complexity=c, task_type=prompt_task, available_used=opencode_models,
            context_promoted=context_promoted,
        )

    # ── 1. Background / subagent → always cheapest available ────────────────
    if task_type in ("background", "subagent"):
        return cheap_opencode(f"_{task_type}")

    # ── 2. safe_only: never route to kiro-cli — but antigravity is safe ────
    if safe_only:
        if c > medium_t:
            # Use best_model which picks cheapest sufficient from safe models
            # (antigravity/* all have safe=True, so they qualify here)
            return best_model("_safe_only")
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
        # kiro not available → use best model (opencode or antigravity)
        return best_model(f"_strong_task={prompt_task}_kiro_unavailable")

    # ── 4. High complexity → kiro (best quality + MCP tools) ───────────────
    if kiro_available and c >= kiro_t:
        return RoutingDecision(
            backend=ACP_BACKEND_KIRO,
            model=_MODEL_KIRO,
            reason=f"complexity={c:.3f}>={kiro_t}",
            complexity=c, task_type=prompt_task,
            context_promoted=context_promoted,
        )
    # kiro not available but high complexity → use best_model
    if not kiro_available and c >= kiro_t:
        return best_model("_kiro_unavailable")

    # ── 5. Weak task + low complexity → always cheap ───────────────────────
    if prompt_task in _WEAK_TASK_TYPES and c <= medium_t:
        return cheap_opencode(f"_weak_task={prompt_task}")

    # ── 6. Medium complexity → medium model ────────────────────────────────
    if c > medium_t:
        return medium_opencode()

    # ── 7. Low complexity / default → cheapest available ───────────────────
    return cheap_opencode("_default")
