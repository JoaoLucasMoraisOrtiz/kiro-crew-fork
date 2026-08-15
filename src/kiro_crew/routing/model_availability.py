"""
Model availability checker for the routing pipeline.

Two distinct availability sources:

1. LiteLLM (self-hosted):
   GET /health returns healthy_endpoints + unhealthy_endpoints +
   cooled_down_deployments. We use this to know which models are
   rate-limited or erroring before we even try them.

2. opencode free tier (Zen):
   No availability API. We maintain a round-robin counter per model
   and a 429-cooldown registry — if a model returned 429, it goes
   into a per-process cooldown (default 60s) before being selected again.

Usage:
    checker = ModelAvailabilityChecker.get_or_create(litellm_url, litellm_key)
    available = checker.filter_available(["litellm/minimax-m3", "opencode/big-pickle"])
    checker.record_rate_limit("opencode/big-pickle")   # called on 429
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional
import urllib.request
import urllib.error
import json
import ssl

logger = logging.getLogger(__name__)

# Cooldown after a 429: model is skipped for this many seconds
_RATE_LIMIT_COOLDOWN_SECS: float = 60.0
# LiteLLM health cache TTL: don't hammer the endpoint
_HEALTH_CACHE_TTL_SECS: float = 30.0
# Default unknown model score (0.50 = mid-range)
_DEFAULT_CAPABILITY_SCORE: float = 0.50


@dataclass
class _ModelState:
    """Per-model runtime state for round-robin and cooldown tracking."""
    # Epoch timestamp when the cooldown expires (0 = not cooling down)
    cooldown_until: float = 0.0
    # How many times this model has been selected (for round-robin weighting)
    selection_count: int = 0


@dataclass
class _LiteLLMHealthCache:
    """Cached result of a /health call."""
    healthy: frozenset[str]       # model names that are healthy
    unhealthy: frozenset[str]     # model names with errors
    cooled_down: frozenset[str]   # model names in LiteLLM cooldown
    fetched_at: float             # time.monotonic() when fetched
    budget_spend: float = 0.0
    budget_max: float = 0.0
    budget_reset_at: str = ""


class ModelAvailabilityChecker:
    """
    Tracks model availability combining:
    - LiteLLM /health (real-time, cached 30s)
    - Per-process 429 cooldown registry
    - Round-robin balancing counter

    Thread-safe (all state behind a lock).
    """

    _instances: dict[str, "ModelAvailabilityChecker"] = {}
    _instances_lock = threading.Lock()

    def __init__(
        self,
        litellm_base_url: str = "",
        litellm_api_key: str = "",
    ) -> None:
        self._litellm_url = litellm_base_url.rstrip("/")
        self._litellm_key = litellm_api_key
        self._lock = threading.Lock()
        self._model_states: dict[str, _ModelState] = {}
        self._health_cache: Optional[_LiteLLMHealthCache] = None
        # Insecure SSL context (cert expired on our server)
        self._ssl_ctx = ssl.create_default_context()
        self._ssl_ctx.check_hostname = False
        self._ssl_ctx.verify_mode = ssl.CERT_NONE

    @classmethod
    def get_or_create(
        cls,
        litellm_base_url: str = "",
        litellm_api_key: str = "",
    ) -> "ModelAvailabilityChecker":
        key = f"{litellm_base_url}:{litellm_api_key[:8]}"
        with cls._instances_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(litellm_base_url, litellm_api_key)
            return cls._instances[key]

    # ── LiteLLM health ────────────────────────────────────────────────────

    def _fetch_litellm_health(self) -> Optional[_LiteLLMHealthCache]:
        """Fetch /health from LiteLLM. Returns None on any error."""
        if not self._litellm_url:
            return None
        try:
            req = urllib.request.Request(
                f"{self._litellm_url}/health",
                headers={"Authorization": f"Bearer {self._litellm_key}"},
            )
            with urllib.request.urlopen(req, context=self._ssl_ctx, timeout=3) as r:
                data: dict = json.loads(r.read())
        except Exception as e:
            logger.debug("LiteLLM /health fetch failed: %s", e)
            return None

        def _extract_names(lst: list) -> frozenset[str]:
            names: set[str] = set()
            for entry in lst:
                raw = entry.get("model", "")
                # LiteLLM returns "anthropic/MiniMax-M3" style; strip provider prefix
                # to match our model_id keys like "MiniMax-M3" -> normalize to lowercase
                # We match by suffix: "minimax-m3" matches "anthropic/MiniMax-M3"
                names.add(raw.lower())
                if "/" in raw:
                    names.add(raw.split("/", 1)[1].lower())
            return frozenset(names)

        return _LiteLLMHealthCache(
            healthy=_extract_names(data.get("healthy_endpoints", [])),
            unhealthy=_extract_names(data.get("unhealthy_endpoints", [])),
            cooled_down=_extract_names(data.get("cooled_down_deployments", [])),
            fetched_at=time.monotonic(),
        )

    def _get_health_cache(self) -> Optional[_LiteLLMHealthCache]:
        """Return cached health or refresh if stale."""
        now = time.monotonic()
        with self._lock:
            if (
                self._health_cache is None
                or now - self._health_cache.fetched_at > _HEALTH_CACHE_TTL_SECS
            ):
                fresh = self._fetch_litellm_health()
                if fresh is not None:
                    self._health_cache = fresh
            return self._health_cache

    def _is_litellm_available(self, model_id: str) -> bool:
        """True if LiteLLM reports this model as healthy (or if we have no health data)."""
        cache = self._get_health_cache()
        if cache is None:
            return True  # No health data → assume available
        model_lower = model_id.lower()
        # Check both full name and model_id suffix
        if model_lower in cache.unhealthy or model_lower in cache.cooled_down:
            return False
        # Also check suffix match (e.g. "minimax-m3" in "anthropic/minimax-m3")
        for bad in cache.unhealthy | cache.cooled_down:
            if bad.endswith("/" + model_lower) or model_lower.endswith("/" + bad.split("/")[-1]):
                return False
        return True

    # ── Local cooldown (429 tracking) ─────────────────────────────────────

    def record_rate_limit(self, model_name: str, cooldown_secs: float = _RATE_LIMIT_COOLDOWN_SECS) -> None:
        """Call when a model returns 429. Puts it into local cooldown."""
        with self._lock:
            state = self._model_states.setdefault(model_name, _ModelState())
            state.cooldown_until = time.monotonic() + cooldown_secs
        logger.info("ModelAvailability: %s rate-limited, cooling down %.0fs", model_name, cooldown_secs)

    def _is_cooled_down_locally(self, model_name: str) -> bool:
        with self._lock:
            state = self._model_states.get(model_name)
            if state is None:
                return False
            return time.monotonic() < state.cooldown_until

    def record_selection(self, model_name: str) -> None:
        """Record that a model was selected (for round-robin accounting)."""
        with self._lock:
            state = self._model_states.setdefault(model_name, _ModelState())
            state.selection_count += 1

    # ── Main API ──────────────────────────────────────────────────────────

    def is_available(self, model_name: str) -> bool:
        """True if this model can be used right now."""
        if self._is_cooled_down_locally(model_name):
            return False
        # For LiteLLM models, also check the health endpoint
        if model_name.startswith("litellm/"):
            model_id = model_name.split("/", 1)[1]
            if not self._is_litellm_available(model_id):
                return False
        return True

    def filter_available(self, model_names: list[str]) -> list[str]:
        """Return only models that are currently available."""
        return [m for m in model_names if self.is_available(m)]

    def select_best(
        self,
        candidates: list[str],
        scores: dict[str, float],
        min_score: float,
    ) -> Optional[str]:
        """
        Select the best available model for a given complexity level.

        Strategy:
        1. Keep only available candidates.
        2. Filter to those with capability_score >= min_score.
        3. Among those, pick the one with the LOWEST score that still qualifies
           (cheapest sufficient model).
        4. For round-robin: among tied-score candidates, prefer the one with
           the fewest recent selections.
        5. If no candidate meets min_score, fall back to the highest-scored
           available model.

        Returns None if no candidates are available at all.
        """
        available = self.filter_available(candidates)
        if not available:
            return None

        # Sort by (score ASC, selection_count ASC) — cheapest sufficient first,
        # then least-used for tie-breaking within the same score tier
        def sort_key(m: str) -> tuple[float, int]:
            with self._lock:
                count = self._model_states.get(m, _ModelState()).selection_count
            return (scores.get(m, _DEFAULT_CAPABILITY_SCORE), count)

        available_sorted = sorted(available, key=sort_key)

        # Find cheapest that meets min_score
        sufficient = [m for m in available_sorted if scores.get(m, _DEFAULT_CAPABILITY_SCORE) >= min_score]
        if sufficient:
            chosen = sufficient[0]
        else:
            # Fallback: highest-scored available (best effort)
            chosen = max(available_sorted, key=lambda m: scores.get(m, _DEFAULT_CAPABILITY_SCORE))

        self.record_selection(chosen)
        return chosen

    def get_budget_info(self) -> dict:
        """Fetch budget info from LiteLLM /key/info. Returns {} on error."""
        if not self._litellm_url:
            return {}
        try:
            req = urllib.request.Request(
                f"{self._litellm_url}/key/info",
                headers={"Authorization": f"Bearer {self._litellm_key}"},
            )
            with urllib.request.urlopen(req, context=self._ssl_ctx, timeout=3) as r:
                data = json.loads(r.read())
            info = data.get("info", {})
            return {
                "spend": info.get("spend", 0.0),
                "max_budget": info.get("max_budget"),
                "budget_reset_at": info.get("budget_reset_at", ""),
                "budget_remaining": (
                    info["max_budget"] - info["spend"]
                    if info.get("max_budget") else None
                ),
            }
        except Exception as e:
            logger.debug("LiteLLM /key/info failed: %s", e)
            return {}
