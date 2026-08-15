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

# Capability tier for routing — ordered strong > medium > cheap.
# These inform _OPENCODE_MODEL_PREFERENCE in routing_policy.py.
#   strong: frontier-class models capable of complex reasoning, long-context analysis
#   medium: capable but cheaper; good for most coding and Q&A
#   cheap:  smallest/fastest; appropriate for trivial tasks and follow-ups
_MODEL_TIER: dict[str, str] = {
    # LiteLLM (self-hosted) — your infrastructure
    "minimax-m3":             "strong",
    "minimax-m2.7-highspeed": "medium",
    "gemma-4-31b":            "cheap",
    "deepseek-v3":            "strong",
    "deepseek-r1":            "strong",
    "mistral-small-latest":   "medium",
    "gpt-5.4-nano":           "cheap",
    # opencode free tier (Zen / Anomaly infra)
    "big-pickle":             "strong",   # opencode's flagship free model
    "nemotron-3-ultra-free":  "strong",   # NVIDIA Llama-3.3-70B equivalent
    "qwen2.5-coder-32b-instruct": "strong",
    "hy3":                    "medium",   # Tencent Hunyuan
    "smol-pickle":            "medium",   # lighter opencode free model
    "hy3-flash":              "cheap",    # Hunyuan Flash
    "eureka-7b-free":         "cheap",    # small, fast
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
            # "opencode/*" free-tier models route through Anomaly's servers.
            "safe": provider_id in _SAFE_PROVIDERS,
            # Capability tier: "strong" | "medium" | "cheap".
            # Used by routing_policy._OPENCODE_MODEL_PREFERENCE to select the
            # right model without knowing exact model IDs at routing time.
            # Unknown models default to "medium" (conservative — better to
            # over-spend slightly than to under-serve a complex task).
            "tier": _MODEL_TIER.get(model_id, "medium"),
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
    print(json.dumps({"models": models}))


if __name__ == "__main__":
    main()
