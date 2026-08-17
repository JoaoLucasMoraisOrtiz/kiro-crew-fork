"""
auto_router.py — glue between the chat turn and the routing pipeline.

Called from chat_runner._run_chat BEFORE get_or_create when slot.model == "auto".
Returns a (backend, model) pair that overrides the slot's auto selection.

This module is the single point where all routing components meet:
  - SVMRouter: classifies prompt complexity (not_cheap / cheap)
  - RoutingPolicy: maps complexity + context to a backend + model
  - ModelAvailabilityChecker: excludes unhealthy / rate-limited models
  - Session history: context-aware promotion for short follow-ups

Design constraints:
  - Called synchronously from the async event loop but all IO is cached/local
    (no blocking network calls per turn)
  - Must never raise — returns ("", "") on any error so the caller falls back
    to the normal auto resolution
  - The LiteLLM health poll happens at most once per 30s (cached)
  - The SVM model is loaded lazily on first call (~100ms) and cached after
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

# Guard against import errors (routing deps are optional)
_routing_available = False
try:
    from kiro_crew.routing.svm_router import SVMRouter, svm_to_router_result
    from kiro_crew.routing.routing_policy import make_routing_decision
    from kiro_crew.routing.model_availability import ModelAvailabilityChecker
    from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE
    _routing_available = True
except ImportError as _e:
    logger.debug("Routing deps unavailable: %s", _e)

if TYPE_CHECKING:
    from kiro_crew.dashboard.chat_state import ChatSlot


# ── Config (read from env / KiroCrewConfig lazily) ───────────────────────────

def _get_litellm_config() -> tuple[str, str]:
    """Return (litellm_base_url, litellm_api_key) from config or env."""
    try:
        import os
        # Try environment first (fast path)
        url = os.environ.get("LITELLM_BASE_URL", "")
        key = os.environ.get("LITELLM_API_KEY", "")
        if url and key:
            return url, key
        # Fall back to KiroCrewConfig
        from kiro_crew.config import KiroCrewConfig
        cfg = KiroCrewConfig.load()
        litellm_cfg = getattr(cfg, "litellm", None)
        if litellm_cfg:
            return getattr(litellm_cfg, "base_url", ""), getattr(litellm_cfg, "api_key", "")
    except Exception:
        pass
    return "", ""


# ── Session history helpers ────────────────────────────────────────────────────

def _extract_session_routing_labels(slot: "ChatSlot", window: int = 5) -> list[str]:
    """
    Extract the last `window` routing labels from the slot's message history.

    We look at prior assistant turns and classify them retroactively using the
    FeedbackCollector's stored labels if available, otherwise infer from the
    slot's `_routing_labels` attribute (written by us on each routed turn).

    Returns a list like ["not_cheap", "not_cheap", "cheap"] — newest last.
    """
    # First: check if slot carries explicit routing labels from prior turns
    labels: list[str] = getattr(slot, "_routing_labels", [])
    if labels:
        return labels[-window:]
    # Fallback: no labels available (first turn or labels not persisted)
    return []


def _append_routing_label(slot: "ChatSlot", label: str) -> None:
    """Append a routing label to the slot's history for future context promotion."""
    if not hasattr(slot, "_routing_labels"):
        slot._routing_labels = []  # type: ignore[attr-defined]
    slot._routing_labels.append(label)  # type: ignore[attr-defined]
    # Cap at 20 entries — we only need a short window
    if len(slot._routing_labels) > 20:
        slot._routing_labels = slot._routing_labels[-20:]  # type: ignore[attr-defined]


def record_agy_rate_limit(model_name: str, cooldown_hours: float = 5.0) -> None:
    """
    Record that an antigravity/* model returned a quota/rate-limit error.

    Called by chat_runner ONLY when the auto-router chose the model.
    Manual model selection never calls this — users can always retry
    a manually chosen model even if it's in cooldown.

    cooldown_hours: 5h matches the Antigravity "Five Hour Limit" quota window.
    """
    if not _routing_available:
        return
    try:
        litellm_url, litellm_key = _get_litellm_config()
        checker = ModelAvailabilityChecker.get_or_create(litellm_url, litellm_key)
        checker.record_rate_limit(model_name, cooldown_secs=cooldown_hours * 3600)
        logger.info("AutoRouter: recorded 429 cooldown for %s (%.0fh)", model_name, cooldown_hours)
    except Exception as e:
        logger.debug("record_agy_rate_limit failed: %s", e)


# ── Model capability scores extraction ───────────────────────────────────────

def _extract_capability_scores(provider: Any) -> dict[str, float]:
    """
    Extract capability_score from the provider's available models list.

    The provider's available_models() returns ModelInfo dicts that include
    `capability_score` (set by opencode_list_models.py). If the field is
    absent (legacy / cached rows), we skip that model — the policy will
    use _DEFAULT_CAPABILITY_SCORE for unknowns.
    """
    try:
        getter = getattr(provider, "available_models", None)
        if not callable(getter):
            return {}
        models = getter()  # Returns list of dicts or ModelInfo objects
        scores: dict[str, float] = {}
        for m in models:
            if isinstance(m, dict):
                name = m.get("model_name") or m.get("name", "")
                score = m.get("capability_score")
            else:
                name = getattr(m, "name", "")
                score = getattr(m, "capabilityScore", None) or getattr(m, "capability_score", None)
            if name and isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0:
                scores[name] = float(score)
        return scores
    except Exception as e:
        logger.debug("Could not extract capability scores: %s", e)
        return {}


def _extract_available_model_names(provider: Any) -> list[str] | None:
    """Return list of available model names from the provider, or None.

    Antigravity models (antigravity/*) are excluded from auto-routing:
    tool-call support is incomplete (future implementation).  Users can still
    select them manually from the model picker.
    """
    try:
        getter = getattr(provider, "available_models", None)
        if not callable(getter):
            return None
        models = getter()
        names = []
        for m in models:
            if isinstance(m, dict):
                name = m.get("model_name") or m.get("name", "")
            else:
                name = getattr(m, "name", "")
            # Exclude antigravity/* from auto-routing (future implementation)
            if name and name != "auto" and not name.startswith("antigravity/"):
                names.append(name)
        return names or None
    except Exception:
        return None


# ── Main entry point ──────────────────────────────────────────────────────────

def resolve_auto_model(
    slot: "ChatSlot",
    message: str,
    provider: Any,
    kiro_available: bool = True,
    safe_only: bool = False,
) -> tuple[str, str]:
    """
    Resolve the best backend + model for this turn when slot.model == "auto".

    Returns (backend, model_name) where:
      - backend is ACP_BACKEND_KIRO ("") or ACP_BACKEND_OPENCODE ("opencode")
      - model_name is the concrete model to use, or "" to let the backend decide

    Returns ("", "") on any error — the caller falls back to normal auto.

    Side effect: appends the routing label to slot._routing_labels for
    future context-aware promotion.
    """
    if not _routing_available:
        return "", ""

    try:
        # 1. Classify the prompt
        router = SVMRouter.get_or_load()
        svm_result = router.predict(message)
        router_result = svm_to_router_result(svm_result, message)

        # 2. Get available models + scores
        available_models = _extract_available_model_names(provider)
        capability_scores = _extract_capability_scores(provider)

        # 3. Get availability checker (LiteLLM health + 429 cooldowns)
        # The checker is used ONLY for auto routing — it excludes models in cooldown
        # from selection. Manual model selection bypasses this entirely.
        litellm_url, litellm_key = _get_litellm_config()
        availability = ModelAvailabilityChecker.get_or_create(litellm_url, litellm_key) if litellm_url else ModelAvailabilityChecker.get_or_create()

        # 4. Get session history for context promotion
        session_history = _extract_session_routing_labels(slot)

        # 5. Make routing decision
        decision = make_routing_decision(
            result=router_result,
            task_type="chat",
            safe_only=safe_only,
            kiro_available=kiro_available,
            available_models=available_models,
            capability_scores=capability_scores or None,
            availability=availability,
            session_history=session_history,
            prompt=message,
        )

        # 6. Record label for future context promotion
        label = "cheap" if decision.model == (available_models or [""])[0 if not available_models else -1] else "not_cheap"
        # Simpler: if complexity < medium_threshold → cheap, else not_cheap
        label = "cheap" if decision.complexity < 0.30 else "not_cheap"
        _append_routing_label(slot, label)

        logger.info(
            "AutoRouter: slot=%s prompt=%.40r -> backend=%r model=%r "
            "complexity=%.2f task=%s promoted=%s",
            slot.key, message, decision.backend, decision.model,
            decision.complexity, decision.task_type, decision.context_promoted,
        )

        return decision.backend, decision.model

    except Exception as e:
        logger.warning("AutoRouter failed, using default auto: %s", e, exc_info=True)
        return "", ""
