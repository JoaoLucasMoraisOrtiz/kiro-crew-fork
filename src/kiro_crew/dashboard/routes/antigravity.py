"""
antigravity.py — OpenAI-compatible HTTP adapter for the Antigravity CLI (agy).

Exposes:
  GET  /antigravity/v1/models                      — list available models
  POST /antigravity/v1/chat/completions             — streaming completions

These endpoints are consumed by the opencode provider configuration:

  "provider": {
    "antigravity": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://localhost:{PORT}/antigravity/v1",
        "apiKey": "local"
      }
    }
  }

When opencode sends a chat/completions request, this handler:
  1. Extracts the model and last user message from the OpenAI messages array
  2. Runs AgyProvider.run_prompt() to call agy --print
  3. Streams back text_delta chunks as OpenAI SSE format

Authentication: no auth required (local-only endpoint, same host as gateway).
The endpoint is bound to localhost by the gateway's server config.

Streaming format (Server-Sent Events):
  data: {"id":"...","object":"chat.completion.chunk","choices":[{"delta":{"content":"..."}}]}
  data: [DONE]
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import AsyncIterator

from aiohttp import web

logger = logging.getLogger(__name__)

# Lazy import to avoid loading agy deps at gateway startup
_agy_provider = None


def _get_provider():
    global _agy_provider
    if _agy_provider is None:
        try:
            from kiro_crew.routing.agy_provider import AgyProvider
            _agy_provider = AgyProvider()
        except ImportError as e:
            logger.warning("AgyProvider unavailable: %s", e)
    return _agy_provider


def _openai_chunk(
    completion_id: str,
    model: str,
    content: str,
    finish: bool = False,
    conversation_id: str = "",
    usage: dict | None = None,
) -> bytes:
    """Format a single OpenAI streaming chunk.

    conversation_id and usage are embedded in the finish chunk so callers
    can extract them without needing a non-standard event after [DONE].
    """
    chunk: dict = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {} if finish else {"content": content},
            "finish_reason": "stop" if finish else None,
        }],
    }
    if finish:
        # Embed metadata in the finish chunk — opencode ignores unknown top-level
        # fields, but consumers can read conversation_id to continue the session
        # and usage for token accounting.
        if conversation_id:
            chunk["_agy_conversation_id"] = conversation_id
        if usage:
            chunk["usage"] = {
                "prompt_tokens":     usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens":      usage.get("total_tokens", 0),
                # Antigravity extras (stripped from field names to avoid schema issues)
                "_thinking_tokens":    usage.get("thinking_tokens", 0),
                "_cache_read_tokens":  usage.get("cache_read_tokens", 0),
            }
    return f"data: {json.dumps(chunk)}\n\n".encode("utf-8")


def _extract_prompt(messages: list[dict]) -> str:
    """
    Extract the effective prompt from an OpenAI messages array.

    For agy, we pass the full conversation as a structured prompt since
    agy --print runs single-turn. The conversation_id parameter handles
    multi-turn continuity at the agy level.

    We convert the messages to a simple format that agy can understand:
    - system messages become a preamble
    - user/assistant turns are formatted as a dialogue
    - the last user message is the actual prompt for this turn
    """
    system_parts = []
    dialogue_parts = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            # Handle content arrays (vision, etc.) — extract text parts only
            content = " ".join(
                part.get("text", "") for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            dialogue_parts.append(f"User: {content}")
        elif role == "assistant":
            dialogue_parts.append(f"Assistant: {content}")

    # If there's only one user message (simple turn), just return it directly
    if not system_parts and len([m for m in messages if m.get("role") == "user"]) == 1:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                return content

    # Multi-turn or system prompt: build a structured prompt
    parts = []
    if system_parts:
        parts.append("[System Instructions]\n" + "\n".join(system_parts))
    if dialogue_parts:
        parts.append("[Conversation]\n" + "\n".join(dialogue_parts))
    return "\n\n".join(parts) if parts else ""


async def api_antigravity_models(request: web.Request) -> web.Response:
    """GET /antigravity/v1/models — return available Antigravity models."""
    try:
        from kiro_crew.routing.agy_provider import get_model_list
        models = get_model_list()
        openai_models = [
            {
                "id": m["model_name"],
                "object": "model",
                "created": 1700000000,
                "owned_by": "google-antigravity",
            }
            for m in models
        ]
        return web.json_response({"object": "list", "data": openai_models})
    except Exception as e:
        logger.warning("api_antigravity_models error: %s", e)
        return web.json_response({"object": "list", "data": []})


async def api_antigravity_completions(request: web.Request) -> web.StreamResponse:
    """POST /antigravity/v1/chat/completions — stream completion via agy CLI."""
    try:
        body = await request.json()
    except Exception:
        return web.Response(status=400, text="Invalid JSON")

    model_full = body.get("model", "antigravity/gemini-3.5-flash-low")
    messages = body.get("messages", [])
    stream = body.get("stream", True)
    # conversation_id for multi-turn continuity (passed in extra params)
    conv_id = body.get("conversation_id") or None

    if not messages:
        return web.Response(status=400, text="messages is required")

    # Strip the provider prefix if opencode sends "antigravity/model-name"
    model_bare = model_full.removeprefix("antigravity/")

    provider = _get_provider()
    if provider is None or not provider.is_available:
        return web.json_response(
            {
                "error": {
                    "message": "Antigravity CLI (agy) is not installed or not found. "
                               "Install from https://antigravity.google/cli/install.ps1",
                    "type": "service_unavailable",
                    "code": "agy_unavailable",
                }
            },
            status=503,
        )

    prompt = _extract_prompt(messages)
    if not prompt:
        return web.Response(status=400, text="No user message found in messages")

    completion_id = f"chatcmpl-agy-{uuid.uuid4().hex[:12]}"

    if not stream:
        # Non-streaming: collect full response
        try:
            text, new_conv_id = await provider.run_prompt_simple(
                prompt=prompt,
                model=model_bare,
                conversation_id=conv_id,
            )
            return web.json_response({
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_full,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
        except Exception as e:
            logger.warning("agy non-streaming error: %s", e)
            return web.json_response(
                {"error": {"message": str(e), "type": "api_error"}}, status=500
            )

    # Streaming SSE response
    resp = web.StreamResponse(
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
    await resp.prepare(request)

    try:
        new_conv_id = conv_id or ""
        usage: dict = {}

        async for chunk in provider.run_prompt(
            prompt=prompt,
            model=model_bare,
            conversation_id=conv_id,
        ):
            if chunk.conversation_id:
                new_conv_id = chunk.conversation_id

            if chunk.error:
                # Emit error as a content chunk so the client sees it
                err_msg = f"\n\n[Error: {chunk.error}]"
                await resp.write(_openai_chunk(completion_id, model_full, err_msg))
                # Register quota cooldown for auto-routing if this looks like a 429
                if any(kw in chunk.error.lower() for kw in ("quota", "resource_exhausted", "rate")):
                    try:
                        from kiro_crew.routing.auto_router import record_agy_rate_limit
                        record_agy_rate_limit(model_full, cooldown_hours=5.0)
                    except Exception:
                        pass
                break

            if not chunk.is_final and chunk.text:
                await resp.write(_openai_chunk(completion_id, model_full, chunk.text))
            elif chunk.is_final:
                if chunk.usage:
                    usage = chunk.usage
                # Emit finish chunk with conversation_id + usage embedded
                await resp.write(_openai_chunk(
                    completion_id, model_full, "",
                    finish=True,
                    conversation_id=new_conv_id,
                    usage=usage or None,
                ))

        # Send [DONE] — this is the final event opencode expects
        await resp.write(b"data: [DONE]\n\n")

    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.warning("agy streaming error: %s", e, exc_info=True)
        try:
            err = json.dumps({"error": str(e)})
            await resp.write(f"data: {err}\n\ndata: [DONE]\n\n".encode())
        except Exception:
            pass

    return resp


def register(app: web.Application) -> None:
    """Register the Antigravity adapter routes."""
    app.router.add_get("/antigravity/v1/models", api_antigravity_models)
    app.router.add_post("/antigravity/v1/chat/completions", api_antigravity_completions)
    # Also register with /v1/ prefix in case opencode appends it differently
    app.router.add_get("/antigravity/models", api_antigravity_models)
    app.router.add_post("/antigravity/chat/completions", api_antigravity_completions)
    logger.info("Antigravity adapter routes registered at /antigravity/v1/")
