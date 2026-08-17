#!/usr/bin/env python3
"""
opencode-list-models.py
Converts `opencode models --verbose` output into the JSON format
that `kiro-cli chat --list-models --format json` produces.

KiroCrew expects:
  {"models": [{"model_name": "...", "display_name": "...", "context_window_tokens": N, ...}]}

Usage:
  python opencode-list-models.py <opencode_root>
"""
import json
import subprocess
import sys
import os
import re

OPENCODE_ROOT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\jlortiz\opencode-breaking-chains"

# Models classified as "safe" for privacy-sensitive use.
# Only models routed through your OWN infrastructure (e.g. your LiteLLM proxy)
# should be marked safe. Models routed through third-party free tiers (opencode
# Zen, etc.) are NOT safe because data may leave your control.
_SAFE_PROVIDERS = frozenset({"litellm"})

# Capability score 0.0–1.0 for each model (by model_id, the part after '/').
# Higher = more capable / expensive. Used by routing_policy to pick the cheapest
# model whose score meets the prompt complexity threshold.
#
# Scoring methodology (2026-08):
#   - Based on public benchmarks (MMLU-Pro, HumanEval, LiveCodeBench),
#     context window, tool-use fidelity, and observed real-world quality.
#   - LiteLLM (self-hosted) models are scored on general capability.
#   - opencode free-tier models are scored against the same scale.
#   - Unknown models default to 0.50 (mid-range — conservative fallback).
#
# Update this table when adding new models or when benchmarks change.
_MODEL_CAPABILITY_SCORE: dict[str, float] = {
    # ── LiteLLM / self-hosted ──────────────────────────────────────────────
    "minimax-m3":             0.90,  # MoE 456B, SOTA 2026, 1M ctx
    "deepseek-r1":            0.88,  # Reasoning model, chain-of-thought
    "deepseek-v3":            0.82,  # 685B MoE, GPT-4 class
    "deepseek-pro":           0.80,  # DeepSeek V3 Pro variant
    "minimax-m2.7-highspeed": 0.62,  # Faster M3 sibling, less capable
    "mistral-small-latest":   0.58,  # Compact, good for medium tasks
    "deepseek-flash":         0.50,  # Fast/cheap DeepSeek variant
    "gpt-5.4-nano":           0.35,  # Nano — fast, simple tasks only
    "gemma-4-31b":            0.30,  # Google Gemma 4 31B, lightweight
    "gemma-4-26b-a4b":        0.28,  # Even lighter Gemma variant
    # ── opencode free tier (Zen / Anomaly infra) ──────────────────────────
    "big-pickle":             0.78,  # opencode flagship free, ~70B class
    "nemotron-3-ultra-free":  0.75,  # NVIDIA Llama-3.3-70B equivalent
    "qwen2.5-coder-32b-instruct": 0.70,  # Strong code specialist
    "hy3":                    0.55,  # Tencent Hunyuan v3
    "smol-pickle":            0.50,  # Lighter opencode free model
    "hy3-flash":              0.28,  # Hunyuan Flash — speed over quality
    "eureka-7b-free":         0.22,  # 7B — trivial tasks only
}

# Known context windows for LiteLLM models (fallback when opencode reports 0)
_KNOWN_WINDOWS: dict[str, int] = {
    "minimax-m3": 1_000_000,
    "minimax-m2.7-highspeed": 1_000_000,
    "gemma-4-31b": 128_000,
    "deepseek-v3": 128_000,
    "deepseek-r1": 128_000,
    "mistral-small-latest": 128_000,
    "gpt-5.4-nano": 128_000,
}

# Regex for model header lines: exactly "providerID/modelID" with no spaces
_MODEL_HEADER_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._:/-]+$")


def get_context_window(model_id: str, limit_context: int) -> int:
    if limit_context and limit_context > 0:
        return limit_context
    return _KNOWN_WINDOWS.get(model_id, 200_000)


def parse_verbose_output(text: str) -> list[dict]:
    """Parse the verbose output: header line then JSON blob per model."""
    entries: list[tuple[str, str]] = []  # (provider_model, json_str)

    i = 0
    lines = text.splitlines()
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        # A model header is a bare "providerID/modelID" line
        if stripped and _MODEL_HEADER_RE.match(stripped) and "/" in stripped:
            provider_model = stripped
            # Accumulate lines until we have a complete JSON object
            json_lines: list[str] = []
            brace_depth = 0
            i += 1
            while i < len(lines):
                json_lines.append(lines[i])
                for ch in lines[i]:
                    if ch == "{":
                        brace_depth += 1
                    elif ch == "}":
                        brace_depth -= 1
                if brace_depth == 0 and json_lines:
                    # Check if we've seen at least one opening brace
                    combined = "\n".join(json_lines).strip()
                    if combined.startswith("{"):
                        break
                i += 1
            entries.append((provider_model, "\n".join(json_lines)))
        else:
            i += 1
        i += 1

    models = []
    for provider_model, json_str in entries:
        try:
            meta = json.loads(json_str.strip())
        except json.JSONDecodeError:
            meta = {}

        provider_id, _, model_id = provider_model.partition("/")
        context = get_context_window(
            model_id,
            int((meta.get("limit") or {}).get("context") or 0),
        )
        display = meta.get("name") or model_id

        models.append({
            "model_name": provider_model,
            "display_name": display,
            "context_window_tokens": context,
            "provider_id": provider_id,
            "supports_tool_use": bool((meta.get("capabilities") or {}).get("toolcall", True)),
            "supports_vision": bool(((meta.get("capabilities") or {}).get("input") or {}).get("image", False)),
            "supports_reasoning": bool((meta.get("capabilities") or {}).get("reasoning", False)),
            # True only for models routed through your own infrastructure.
            "safe": provider_id in _SAFE_PROVIDERS,
            # Capability score 0.0–1.0. Higher = more capable.
            # The routing policy picks the cheapest model with score >= complexity.
            # Unknown models default to 0.50 (mid-range — conservative).
            "capability_score": _MODEL_CAPABILITY_SCORE.get(model_id, 0.50),
        })

    return models


def main() -> None:
    env = {**os.environ}

    result = subprocess.run(
        [
            "bun", "run",
            "--cwd", f"{OPENCODE_ROOT}\\packages\\opencode",
            "--conditions=browser",
            "src/index.ts",
            "models",
            "--verbose",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=OPENCODE_ROOT,
    )

    if result.returncode != 0:
        sys.stderr.write(f"opencode models failed: {result.stderr}\n")
        sys.exit(1)

    models = parse_verbose_output(result.stdout)

    # NOTE: Antigravity CLI models (agy) are intentionally NOT included here.
    # Tool-call approval loop via MCP session slot routing is not fully implemented.
    # To re-enable, uncomment the block below once the approval loop is complete.
    #
    # try:
    #     sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    #     from kiro_crew.routing.agy_provider import get_model_list as _agy_models
    #     models.extend(_agy_models())
    # except Exception as e:
    #     sys.stderr.write(f"[warn] Could not load Antigravity models: {e}\n")

    print(json.dumps({"models": models}))


if __name__ == "__main__":
    main()
