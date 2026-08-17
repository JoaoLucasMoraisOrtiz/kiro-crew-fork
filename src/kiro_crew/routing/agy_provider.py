"""
agy_provider.py — Antigravity CLI (agy) as a KiroCrew model provider.

Uses `agy --print --output-format stream-json` to invoke the agy CLI
and parse streaming JSON responses. No API reverse-engineering: this is
the official --print mode documented in `agy --help`.

Architecture:
  - AgyProvider.is_available(): checks if `agy` binary exists on PATH
  - AgyProvider.list_models(): returns ModelInfo list with capability_score/safe
  - AgyProvider.run_prompt(): spawns agy subprocess, streams response chunks
  - AgyProvider.get_capability_score(model): returns 0-1 score for routing

The provider is integrated into opencode_list_models.py so models appear
in /api/models and the auto-router can route to them by capability_score.

Session continuity:
  When run with a conversation_id, the agy CLI continues the existing
  conversation (maintains history). The caller is responsible for tracking
  conversation_id between turns.

MCP integration:
  The agy binary reads ~/.gemini/config/mcp_config.json on startup.
  KiroCrew MCP servers can be registered there so agy has access to
  spawn_run, cron_add, learn_add, etc. as native tools.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Optional

logger = logging.getLogger(__name__)

# ── Model registry ───────────────────────────────────────────────────────────

# capability_score: 0.0–1.0, higher = more capable.
# safe=True: covered by enterprise Google contract — data under legal agreement.
# safe=False would apply only to personal/free accounts without contract.
_ANTIGRAVITY_MODELS: list[dict] = [
    # Thinking models — most capable
    {
        "model_id":        "claude-opus-4-6-thinking",
        "display_name":    "Claude Opus 4.6 Thinking (Antigravity)",
        "capability_score": 0.95,
        "safe":            True,
        "context_window":  200_000,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.1-pro-high",
        "display_name":    "Gemini 3.1 Pro High (Antigravity)",
        "capability_score": 0.88,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.1-pro-low",
        "display_name":    "Gemini 3.1 Pro Low (Antigravity)",
        "capability_score": 0.82,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "claude-sonnet-4-6",
        "display_name":    "Claude Sonnet 4.6 (Antigravity)",
        "capability_score": 0.80,
        "safe":            True,
        "context_window":  200_000,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gpt-oss-120b-medium",
        "display_name":    "GPT-OSS 120B Medium (Antigravity)",
        "capability_score": 0.75,
        "safe":            True,
        "context_window":  128_000,
        "supports_tool_use": True,
        "supports_reasoning": False,
    },
    # Gemini 3.7 Flash
    {
        "model_id":        "gemini-3.7-flash-high",
        "display_name":    "Gemini 3.7 Flash High (Antigravity)",
        "capability_score": 0.72,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.7-flash-medium",
        "display_name":    "Gemini 3.7 Flash Medium (Antigravity)",
        "capability_score": 0.64,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.7-flash-low",
        "display_name":    "Gemini 3.7 Flash Low (Antigravity)",
        "capability_score": 0.50,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    # Gemini 3.6 Flash
    {
        "model_id":        "gemini-3.6-flash-high",
        "display_name":    "Gemini 3.6 Flash High (Antigravity)",
        "capability_score": 0.68,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.6-flash-medium",
        "display_name":    "Gemini 3.6 Flash Medium (Antigravity)",
        "capability_score": 0.60,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.6-flash-low",
        "display_name":    "Gemini 3.6 Flash Low (Antigravity)",
        "capability_score": 0.48,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    # Gemini 3.5 Flash
    {
        "model_id":        "gemini-3.5-flash-high",
        "display_name":    "Gemini 3.5 Flash High (Antigravity)",
        "capability_score": 0.65,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.5-flash-medium",
        "display_name":    "Gemini 3.5 Flash Medium (Antigravity)",
        "capability_score": 0.55,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
    {
        "model_id":        "gemini-3.5-flash-low",
        "display_name":    "Gemini 3.5 Flash Low (Antigravity)",
        "capability_score": 0.40,
        "safe":            True,
        "context_window":  1_048_576,
        "supports_tool_use": True,
        "supports_reasoning": True,
    },
]

# Prefix used for model names in the /api/models endpoint
_MODEL_PREFIX = "antigravity/"

# Known install paths for the agy binary (Windows-first since that's our platform)
_AGY_KNOWN_PATHS: list[str] = [
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Antigravity", "agy.exe"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Antigravity", "bin", "agy.exe"),
    os.path.expanduser("~/.local/bin/agy"),    # Linux/macOS
    os.path.expanduser("~/.local/bin/agy.exe"),
]


@dataclass
class AgyStreamChunk:
    """A single chunk from agy's stream-json output."""
    text: str
    conversation_id: str
    is_final: bool
    error: Optional[str] = None
    usage: Optional[dict] = None


def _find_agy_binary() -> Optional[str]:
    """Return the path to the agy binary, or None if not found."""
    # Check PATH first
    found = shutil.which("agy")
    if found:
        return found
    # Check known install locations
    for path in _AGY_KNOWN_PATHS:
        if path and os.path.isfile(path):
            return path
    return None


def get_model_list() -> list[dict]:
    """Return the list of Antigravity models in opencode_list_models.py format."""
    models = []
    for m in _ANTIGRAVITY_MODELS:
        models.append({
            "model_name":         _MODEL_PREFIX + m["model_id"],
            "display_name":       m["display_name"],
            "context_window_tokens": m["context_window"],
            "provider_id":        "antigravity",
            "supports_tool_use":  m["supports_tool_use"],
            "supports_vision":    False,
            "supports_reasoning": m["supports_reasoning"],
            "safe":               m["safe"],
            "capability_score":   m["capability_score"],
        })
    return models


def get_capability_score(full_model_name: str) -> float:
    """Return the capability score for an antigravity/* model name."""
    model_id = full_model_name.removeprefix(_MODEL_PREFIX)
    for m in _ANTIGRAVITY_MODELS:
        if m["model_id"] == model_id:
            return m["capability_score"]
    return 0.50


class AgyProvider:
    """
    Antigravity CLI provider — wraps `agy --print --output-format stream-json`.

    Thread-safety: each run_prompt() call spawns its own subprocess.
    Multiple concurrent calls are safe.
    """

    def __init__(self, agy_bin: Optional[str] = None) -> None:
        self._agy_bin: Optional[str] = agy_bin or _find_agy_binary()

    @property
    def is_available(self) -> bool:
        """True if the agy binary is installed and reachable."""
        return self._agy_bin is not None and os.path.isfile(self._agy_bin)

    @property
    def binary_path(self) -> Optional[str]:
        return self._agy_bin

    async def run_prompt(
        self,
        prompt: str,
        model: str,
        conversation_id: Optional[str] = None,
        timeout: float = 120.0,
        dangerously_skip_permissions: bool = True,
    ) -> AsyncIterator[AgyStreamChunk]:
        """
        Stream a prompt through the agy CLI.

        Yields AgyStreamChunk objects as the model generates text.
        The final chunk has is_final=True and includes usage stats.

        model: bare model ID like "gemini-3.5-flash-low" (without "antigravity/" prefix)
        conversation_id: pass to continue an existing conversation
        dangerously_skip_permissions: defaults to True so that agy can call
          MCP tools (kirocrew-agy-tools) for file operations. The AGENTS.md
          in the project root instructs agy to use ONLY the KiroCrew MCP tools
          for all file/shell operations, routing them through the KiroCrew
          approval system. Without this flag, agy cannot call any MCP tools.
        """
        if not self.is_available:
            raise RuntimeError(
                f"agy binary not found. Install from https://antigravity.google/cli/install.ps1 "
                f"or set AGY_BIN_PATH. Checked: {_AGY_KNOWN_PATHS}"
            )

        # Strip the provider prefix if present
        bare_model = model.removeprefix(_MODEL_PREFIX)

        # Write prompt to a temp file and use @file syntax.
        # This bypasses the Windows argv limit (WinError 206: 32KB max) while
        # also working correctly on all platforms. stdin ("-") does NOT work on
        # Windows — agy reads it but treats it as empty prompt.
        import tempfile
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        try:
            tmp_file.write(prompt)
            tmp_file.flush()
            tmp_file.close()
            prompt_arg = f"@{tmp_file.name}"
        except Exception as e:
            logger.warning("AgyProvider: failed to write temp file, falling back to direct arg: %s", e)
            prompt_arg = prompt[:32000]  # truncate to Windows argv limit as last resort

        argv = [
            self._agy_bin,
            "--print", prompt_arg,
            "--model", bare_model,
            "--output-format", "stream-json",
            "--print-timeout", f"{int(timeout)}s",
        ]
        if conversation_id:
            argv.extend(["--conversation", conversation_id])
        if dangerously_skip_permissions:
            argv.append("--dangerously-skip-permissions")

        logger.info(
            "AgyProvider: spawning agy model=%s conv=%s prompt_len=%d",
            bare_model, conversation_id or "new", len(prompt),
        )

        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,  # never use stdin — agy ignores it on Windows
            env={
                **os.environ,
                # Ensure kiro_crew is importable by the MCP server subprocesses
                # that agy launches from mcp_config.json
                "PYTHONPATH": str(Path(__file__).resolve().parent.parent.parent),
            },
        )

        conv_id: str = conversation_id or ""
        accumulated_text = ""

        try:
            async for raw_line in proc.stdout:  # type: ignore[union-attr]
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("event", "")

                if event_type == "init":
                    conv_id = event.get("conversation_id", conv_id)

                elif event_type == "step_update":
                    step = event.get("step_update", {})
                    step_type = step.get("step_type", "")
                    state = step.get("state", "")
                    text_delta = step.get("text_delta", "")

                    if step_type == "agent_response" and text_delta:
                        accumulated_text += text_delta
                        yield AgyStreamChunk(
                            text=text_delta,
                            conversation_id=conv_id,
                            is_final=False,
                        )

                elif event_type == "result":
                    result = event.get("result", {})
                    status = result.get("status", "")
                    error = result.get("error", "")

                    if status == "ERROR":
                        yield AgyStreamChunk(
                            text="",
                            conversation_id=conv_id,
                            is_final=True,
                            error=error or "agy returned ERROR status",
                        )
                    else:
                        yield AgyStreamChunk(
                            text=result.get("response", accumulated_text),
                            conversation_id=conv_id,
                            is_final=True,
                            usage=result.get("usage"),
                        )
        finally:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            # Clean up the temp prompt file
            try:
                import os as _os
                if prompt_arg.startswith("@") and _os.path.exists(prompt_arg[1:]):
                    _os.unlink(prompt_arg[1:])
            except Exception:
                pass

    async def run_prompt_simple(
        self,
        prompt: str,
        model: str,
        conversation_id: Optional[str] = None,
        timeout: float = 120.0,
    ) -> tuple[str, str]:
        """
        Non-streaming convenience method.
        Returns (response_text, conversation_id).
        """
        text_parts: list[str] = []
        final_conv_id = conversation_id or ""

        async for chunk in self.run_prompt(
            prompt=prompt,
            model=model,
            conversation_id=conversation_id,
            timeout=timeout,
        ):
            if chunk.error:
                raise RuntimeError(f"agy error: {chunk.error}")
            if chunk.conversation_id:
                final_conv_id = chunk.conversation_id
            if not chunk.is_final and chunk.text:
                text_parts.append(chunk.text)

        return "".join(text_parts), final_conv_id
