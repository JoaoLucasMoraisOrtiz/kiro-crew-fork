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

## Multi-turn optimization

When opencode sends a conversation, it always sends the FULL messages[] array.
This adapter maintains server-side session state so it can:

1. **Same model (Gemini/agy) across turns:** send only the NEW messages since the
   last turn using `agy --conversation <id>`. The agy CLI keeps the conversation
   context server-side, and Gemini uses automatic context caching — subsequent
   turns cost near-zero tokens on the prefix.

2. **Model switch (e.g. Gemini → minimax, then back to Gemini):** when the agy
   model resumes, pass only the messages it has NOT yet seen as a catch-up
   context, then use `--conversation` for turns after that.

Session state is stored in `_AGY_SESSIONS` (in-process dict), keyed by a
session_id derived from the opencode request. The session_id is passed via
the `X-Agy-Session` header (set by the opencode provider config, or derived
from the conversation `id` field in the body).

Authentication: no auth required (local-only endpoint, same host as gateway).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from aiohttp import web

logger = logging.getLogger(__name__)

# ── Session state ────────────────────────────────────────────────────────────

@dataclass
class _AgySession:
    """Per-conversation agy session state for multi-turn optimization."""
    agy_conversation_id: str       # agy's --conversation UUID
    messages_seen: int             # number of messages from messages[] already in agy context
    model: str                     # model that owns this agy session (bare model id)
    created_at: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    # Cached summary of this session's conversation, generated when a model
    # switch is detected. Used by the new session to avoid sending full history.
    summary: str = ""

    def touch(self) -> None:
        self.last_used = time.monotonic()


# session_key → _AgySession
# session_key is derived from the opencode session / slot key passed in headers
_AGY_SESSIONS: dict[str, _AgySession] = {}

# Expire sessions idle for more than 2 hours
_SESSION_TTL_SECS: float = 7200.0


def _gc_sessions() -> None:
    """Remove expired sessions (called lazily on each request)."""
    now = time.monotonic()
    expired = [k for k, s in _AGY_SESSIONS.items() if now - s.last_used > _SESSION_TTL_SECS]
    for k in expired:
        del _AGY_SESSIONS[k]


def _session_key(request: web.Request, body: dict) -> str:
    """Derive a stable, per-conversation session key from the request.

    The key must be:
    1. Consistent across turns of the SAME conversation
    2. Different for DIFFERENT parallel conversations

    Priority:
    a) X-Agy-Session header — explicit key, set by the opencode slot config
    b) Hash of first user message content + message count fingerprint — this
       is stable within one conversation (messages only grow, never change)
       and different enough between parallel conversations that start differently.

    For parallel conversations with the same start, we use a composite of:
    - system prompt hash (stable, conversation-specific if system is unique)
    - first user message hash (differentiates conversations about different topics)
    - message count bracket (changes as the conversation grows, but the session
      is indexed by the key that was used when it was CREATED, so we look up
      existing sessions by checking all counts up to current)
    """
    # a) Explicit header (best: no ambiguity)
    key = request.headers.get("X-Agy-Session", "")
    if key:
        return key

    messages = body.get("messages", [])
    model = body.get("model", "")

    # b) Content-based fingerprint
    # Use first system message + first user message — these are stable across turns
    # of the same conversation (they never change, only new messages are appended)
    system_hash = 0
    first_user_hash = 0
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if role == "system" and not system_hash and content:
            system_hash = hash(content) & 0xFFFFFF
        elif role == "user" and not first_user_hash and content:
            first_user_hash = hash(content) & 0xFFFFFF
        if system_hash and first_user_hash:
            break

    if system_hash or first_user_hash:
        return f"agy:{system_hash:06x}:{first_user_hash:06x}:{hash(model) & 0xFFF:03x}"

    # Last resort: not stable but at least unique per request
    return ""


def _find_existing_session(sess_key: str, messages: list[dict]) -> "_AgySession | None":
    """Look up an existing session, with a sanity check.

    Verifies that the session's messages_seen is ≤ len(messages) before
    returning it. If messages_seen > len(messages), this is a collision
    (different conversation hashed to the same key) — return None so a
    fresh session is started.
    """
    if not sess_key:
        return None
    session = _AGY_SESSIONS.get(sess_key)
    if session is None:
        return None
    # Sanity: the session should have seen fewer messages than current
    # If session.messages_seen > len(messages), this is a collision with
    # a different (longer) conversation — start fresh
    if session.messages_seen > len(messages):
        logger.info(
            "AgyAdapter: session key %s collision detected (seen=%d, current=%d), resetting",
            sess_key[:8], session.messages_seen, len(messages),
        )
        del _AGY_SESSIONS[sess_key]
        return None
    return session


# ── Provider ─────────────────────────────────────────────────────────────────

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


# ── Formatting helpers ────────────────────────────────────────────────────────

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
        if conversation_id:
            chunk["_agy_conversation_id"] = conversation_id
        if usage:
            chunk["usage"] = {
                "prompt_tokens":       usage.get("input_tokens", 0),
                "completion_tokens":   usage.get("output_tokens", 0),
                "total_tokens":        usage.get("total_tokens", 0),
                "_thinking_tokens":    usage.get("thinking_tokens", 0),
                "_cache_read_tokens":  usage.get("cache_read_tokens", 0),
            }
    return f"data: {json.dumps(chunk)}\n\n".encode("utf-8")


def _content_str(content) -> str:
    """Extract plain text from a message content (str or list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content) if content else ""


def _build_catchup_prompt(messages: list[dict], start_idx: int) -> str:
    """Build a catch-up context from messages[start_idx:].

    Used when resuming an agy session after messages were sent to a different
    model — we need agy to know what happened since it last saw the conversation.
    """
    parts = []
    for msg in messages[start_idx:]:
        role = msg.get("role", "")
        content = _content_str(msg.get("content", ""))
        if not content:
            continue
        if role == "system":
            parts.append(f"[System] {content}")
        elif role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
    return "\n\n".join(parts) if parts else ""


def _build_full_prompt(messages: list[dict]) -> str:
    """Build a full prompt from all messages (first turn or no session).

    Strips KiroCrew system prompts (which contain agent instructions, memory,
    etc.) to avoid leaking them into the agy session where they could be
    re-read by agy's view_file tool via the temp file path.
    """
    system_parts = []
    dialogue_parts = []

    for msg in messages:
        role = msg.get("role", "")
        content = _content_str(msg.get("content", ""))
        if not content:
            continue
        if role == "system":
            # Strip large KiroCrew system injections (>500 chars with typical
            # agent instruction markers). Keep short system prompts that are
            # genuinely user-provided (e.g. "You are a helpful assistant").
            # KiroCrew system prompts contain [AGENT SYSTEM PROMPT] markers.
            if len(content) > 500 or "[AGENT SYSTEM PROMPT]" in content or "KIROCREW" in content:
                continue  # skip KiroCrew-injected system prompts
            system_parts.append(content)
        elif role == "user":
            dialogue_parts.append(f"User: {content}")
        elif role == "assistant":
            dialogue_parts.append(f"Assistant: {content}")

    # Simple single user message → send directly
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if not system_parts and len(user_msgs) == 1:
        return _content_str(user_msgs[0].get("content", ""))

    parts = []
    if system_parts:
        parts.append("[System Instructions]\n" + "\n".join(system_parts))
    if dialogue_parts:
        parts.append("[Conversation]\n" + "\n".join(dialogue_parts))
    return "\n\n".join(parts) if parts else ""


# Threshold: if the prompt we'd send exceeds this many estimated tokens,
# generate a summary instead of sending the raw history.
# 3000 tokens ≈ 12k chars. Below this, the overhead of summary generation
# outweighs the savings; above it, summarization is clearly worth it.
_SUMMARIZE_THRESHOLD_CHARS: int = 12_000

# Prompt used to request a summary from the model
_SUMMARIZE_PROMPT = (
    "Summarize the conversation so far in 5-8 concise sentences. "
    "Focus on: (1) the main task or goal, (2) key decisions made, "
    "(3) important facts established, (4) current state of work. "
    "Be specific and technical — include file names, function names, "
    "model names, and other concrete details. "
    "Do NOT include greetings or meta-commentary. "
    "Write in third person past tense. Start with 'The conversation covered...'"
)


def _estimate_chars(text: str) -> int:
    return len(text)


async def _generate_summary_via_agy(
    session: "_AgySession",
    provider: "Any",
    messages: list[dict],
) -> str:
    """Ask the current agy session to summarize the conversation.

    Uses the existing --conversation id so agy has full context.
    Returns the summary text, or empty string on failure.
    """
    try:
        text, _ = await provider.run_prompt_simple(
            prompt=_SUMMARIZE_PROMPT,
            model=session.model,
            conversation_id=session.agy_conversation_id,
            timeout=60.0,
        )
        return text.strip()
    except Exception as e:
        logger.warning("AgyAdapter: summary generation failed: %s", e)
        return ""


def _build_summary_prompt(summary: str, messages: list[dict], start_idx: int) -> str:
    """Build a prompt using a pre-generated summary as context.

    Format:
      [Conversation Summary]
      <summary>

      [Recent Messages]
      <messages since start_idx>

    The last user message is always included verbatim (not summarized).
    """
    parts = ["[Conversation Summary]\n" + summary]

    # Include unsummarized messages (those after start_idx) verbatim
    recent = _build_catchup_prompt(messages, start_idx)
    if recent:
        parts.append("[Recent Messages]\n" + recent)

    return "\n\n".join(parts)


def _resolve_prompt_and_conv_id(
    messages: list[dict],
    session: _AgySession | None,
    bare_model: str,
    cached_summary: str = "",
) -> tuple[str, str | None]:
    """
    Decide what prompt to send and which conversation_id to use.

    Returns (prompt, conversation_id_or_None).

    Three cases:
    1. No session (first turn): send full prompt, no conversation_id
    2. Same model, session active: send ONLY new messages since last turn
    3. Model changed (catch-up): send messages since last agy turn, no conversation_id.
       If the full history would be large AND a cached_summary is provided,
       use the summary instead of the raw history.

    cached_summary: pre-generated summary from the previous agy session.
    If provided and the prompt would exceed _SUMMARIZE_THRESHOLD_CHARS,
    the summary replaces the full history.
    """
    if session is None or not session.agy_conversation_id:
        # Case 1: first turn — no optimization possible
        full = _build_full_prompt(messages)
        return full, None

    # Case 2: same model, continuing existing agy conversation
    if session.model == bare_model:
        new_msgs = messages[session.messages_seen:]
        if not new_msgs:
            return _build_full_prompt(messages), None
        if len(new_msgs) == 1 and new_msgs[0].get("role") == "user":
            # Common case: single new user message — always send directly
            prompt = _content_str(new_msgs[0].get("content", ""))
        else:
            catchup = _build_catchup_prompt(messages, session.messages_seen)
            # Large catchup (e.g. returned after many non-agy turns) → use summary
            if cached_summary and _estimate_chars(catchup) > _SUMMARIZE_THRESHOLD_CHARS:
                prompt = _build_summary_prompt(cached_summary, messages, session.messages_seen)
            else:
                prompt = catchup
        return prompt, session.agy_conversation_id

    # Case 3: model changed — build catch-up or summarized context
    catchup = _build_catchup_prompt(messages, session.messages_seen)
    if not catchup:
        last_user = next(
            (m for m in reversed(messages) if m.get("role") == "user"), None
        )
        catchup = _content_str(last_user.get("content", "")) if last_user else _build_full_prompt(messages)
        return catchup, None

    # If we have a summary AND the full history would be large, use summary
    if cached_summary and _estimate_chars(_build_full_prompt(messages)) > _SUMMARIZE_THRESHOLD_CHARS:
        # Send summary + messages since the summary was generated (= unseen messages)
        prompt = _build_summary_prompt(cached_summary, messages, session.messages_seen)
        return prompt, None

    return catchup, None  # new agy session (no conversation_id)


# ── Route handlers ────────────────────────────────────────────────────────────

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
    """POST /antigravity/v1/chat/completions — stream completion via agy CLI.

    Multi-turn optimization: uses server-side session state to send only NEW
    messages to agy when the same model is used across consecutive turns.
    """
    _gc_sessions()  # lazy cleanup of expired sessions

    try:
        body = await request.json()
    except Exception:
        return web.Response(status=400, text="Invalid JSON")

    model_full = body.get("model", "antigravity/gemini-3.5-flash-low")
    messages = body.get("messages", [])
    stream = body.get("stream", True)

    if not messages:
        return web.Response(status=400, text="messages is required")

    # Strip the provider prefix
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

    # Resolve session state for multi-turn optimization.
    # Key = (conversation_hash, model) so each agy model has its own session.
    # When switching between two agy models, each retains its own --conversation id.
    sess_key = _session_key(request, body)
    model_sess_key = f"{sess_key}:{model_bare}" if sess_key else ""
    session = _find_existing_session(model_sess_key, messages)

    # Summarization: activate whenever the new agy session would receive a large prompt.
    # This covers:
    #   1. Switching to a DIFFERENT agy model (second model would get full history)
    #   2. Returning to the SAME agy model (catchup msgs from other providers)
    #   3. First time using agy after a long non-agy session
    #
    # Who generates the summary:
    #   a) If there's an EXISTING agy session (same or different model), that session
    #      has full context → ask it to summarize. Cost: ~1 short turn.
    #   b) If no agy session exists yet (first use of agy), we can't generate a summary
    #      for free — we send the full history. This is unavoidable for the first turn.
    #
    # The summary is stored per-conversation-key (not per model) so ANY model
    # that needs it can reuse it.

    cached_summary = ""

    # Find any existing agy session for this conversation (any model)
    # to use as the summary generator
    existing_agy_session: _AgySession | None = None
    if sess_key:
        # Look through all sessions with this conversation prefix
        for key, s in list(_AGY_SESSIONS.items()):
            if key.startswith(sess_key + ":") and s.agy_conversation_id:
                if existing_agy_session is None or s.messages_seen > existing_agy_session.messages_seen:
                    existing_agy_session = s  # pick the one that saw the most

    # Check if the incoming session needs a lot of context
    current_session_for_model = session  # session for current model (may be None)
    needs_summary = False

    if current_session_for_model is None or not current_session_for_model.agy_conversation_id:
        # New agy session: will receive a large prompt if history is long
        full_prompt_estimate = _build_full_prompt(messages)
        needs_summary = _estimate_chars(full_prompt_estimate) > _SUMMARIZE_THRESHOLD_CHARS
    else:
        # Returning to an existing agy session: catchup might be large
        catchup_estimate = _build_catchup_prompt(messages, current_session_for_model.messages_seen)
        needs_summary = _estimate_chars(catchup_estimate) > _SUMMARIZE_THRESHOLD_CHARS

    if needs_summary:
        # Use cached summary if available (from any previous session for this conversation)
        for key, s in _AGY_SESSIONS.items():
            if key.startswith(sess_key + ":") and s.summary:
                cached_summary = s.summary
                break

        # Generate fresh summary if no cache and we have an agy session to ask
        if not cached_summary and existing_agy_session is not None:
            logger.info(
                "AgyAdapter: generating summary via %s session (msgs_seen=%d, total=%d)",
                existing_agy_session.model, existing_agy_session.messages_seen, len(messages),
            )
            summary = await _generate_summary_via_agy(existing_agy_session, provider, messages)
            if summary:
                existing_agy_session.summary = summary
                cached_summary = summary
                logger.info("AgyAdapter: summary cached (%d chars)", len(summary))

    prompt, agy_conv_id = _resolve_prompt_and_conv_id(
        messages, session, model_bare, cached_summary=cached_summary
    )

    if not prompt:
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        prompt = _content_str(last_user.get("content", "")) if last_user else ""
    if not prompt:
        return web.Response(status=400, text="No user message found in messages")

    n_messages = len(messages)
    logger.info(
        "AgyAdapter: model=%s session=%s conv_id=%s msgs=%d→%s",
        model_bare, model_sess_key[:12] if model_sess_key else "none",
        agy_conv_id[:8] if agy_conv_id else "new",
        n_messages,
        "continuation" if agy_conv_id else "new_session",
    )

    completion_id = f"chatcmpl-agy-{uuid.uuid4().hex[:12]}"

    if not stream:
        try:
            text, new_conv_id = await provider.run_prompt_simple(
                prompt=prompt,
                model=model_bare,
                conversation_id=agy_conv_id,
                session_slot=request.headers.get("X-Agy-Session", ""),
            )
            # Update session (keyed by conversation+model so each agy model has its own session)
            if model_sess_key and new_conv_id:
                _AGY_SESSIONS[model_sess_key] = _AgySession(
                    agy_conversation_id=new_conv_id,
                    messages_seen=n_messages,
                    model=model_bare,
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
        new_conv_id = agy_conv_id or ""
        usage: dict = {}

        async for chunk in provider.run_prompt(
            prompt=prompt,
            model=model_bare,
            conversation_id=agy_conv_id,
            # Pass the explicit slot key (from X-Agy-Session header) so mcp_agy_tools
            # can route approval requests to the correct dashboard slot.
            session_slot=request.headers.get("X-Agy-Session", ""),
        ):
            if chunk.conversation_id:
                new_conv_id = chunk.conversation_id

            if chunk.error:
                err_msg = f"\n\n[Error: {chunk.error}]"
                await resp.write(_openai_chunk(completion_id, model_full, err_msg))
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
                await resp.write(_openai_chunk(
                    completion_id, model_full, "",
                    finish=True,
                    conversation_id=new_conv_id,
                    usage=usage or None,
                ))

        # Update session state so next turn knows where we left off
        if model_sess_key and new_conv_id:
            _AGY_SESSIONS[model_sess_key] = _AgySession(
                agy_conversation_id=new_conv_id,
                messages_seen=n_messages,
                model=model_bare,
            )
            if session and session.agy_conversation_id:
                logger.info(
                    "AgyAdapter: session updated conv=%s msgs_seen=%d->%d",
                    new_conv_id[:8], session.messages_seen, n_messages,
                )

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


# Tools that are always allowed without user approval (read-only, safe)
_ALWAYS_ALLOWED_TOOLS = frozenset({"read_file", "list_directory", "grep_files"})
# Tools that require approval in interactive mode
_APPROVAL_REQUIRED_TOOLS = frozenset({"write_file", "edit_file", "run_shell"})

# Pending approval futures: approval_id → asyncio.Future[bool]
_PENDING_APPROVALS: dict[str, asyncio.Future] = {}


async def api_agy_tool_approval(request: web.Request) -> web.Response:
    """POST /api/agy/tool-approval — request approval for an agy tool call.

    Called by mcp_agy_tools.py when the agy model wants to execute a
    write/execute operation. This handler checks the slot's approval mode
    and either auto-approves or shows the request in the dashboard.

    Request body:
      {
        "slot": "slot-key",          # KiroCrew slot key
        "tool": "write_file",        # tool name
        "description": "...",        # short description for the dashboard
        "details": "...",            # full details (diff, command, etc.)
        "source": "agy_mcp"         # identifies this as an agy request
      }

    Response: {"approved": true/false}
    """
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"approved": False, "error": "invalid JSON"}, status=400)

    tool = body.get("tool", "")
    slot_key = body.get("slot", "")
    description = body.get("description", tool)
    details = body.get("details", "")

    # Read-only tools: always approved
    if tool in _ALWAYS_ALLOWED_TOOLS:
        return web.json_response({"approved": True, "reason": "read_only"})

    # Get state and slot
    state = request.app.get("state")
    slot = state._slots.get(slot_key) if state else None

    # Auto-approve in yolo mode (global safety override)
    if state and state.is_yolo_active():
        logger.info("AgyToolApproval: auto-approved %s (yolo/safety-override active)", tool)
        return web.json_response({"approved": True, "reason": "yolo"})

    # Auto-approve in trust mode (slot-level trust)
    # Check slot._trust (not approval_mode, which is an opencode-side setting)
    if slot and getattr(slot, "_trust", False):
        logger.info("AgyToolApproval: auto-approved %s (slot trust active)", tool)
        return web.json_response({"approved": True, "reason": "trust"})

    # For trust_reads: auto-approve read tools (already covered above), deny writes
    # (read tools return early before reaching here)

    # Deny immediately if no valid slot — can't route approval to dashboard
    if not state or not slot:
        logger.warning("AgyToolApproval: denied %s — no valid slot '%s'", tool, slot_key)
        return web.json_response({"approved": False, "reason": "no_state"})

    # Interactive approval: create a future and show in dashboard via existing approval system.
    # Store in the slot's _approval_futures so the existing /api/chat/slots/{slot}/approve
    # endpoint resolves it when the user clicks Approve/Deny — no new frontend code needed.
    approval_id = f"agy-{uuid.uuid4().hex[:12]}"
    loop = asyncio.get_event_loop()
    future: asyncio.Future = loop.create_future()
    _PENDING_APPROVALS[approval_id] = future

    # Also register in slot._approval_futures so the existing approve endpoint resolves it
    if slot is not None and hasattr(slot, "_approval_futures"):
        slot._approval_futures[approval_id] = future

    # Broadcast using the existing 'approval' WS type so no frontend changes needed
    if state:
        state.broadcast_ws("approval", {
            "id": approval_id,
            "slot": slot_key,
            "tool": f"[agy] {description}",
            "tool_input": details,
            "tool_purpose": f"agy model wants to: {description}",
            "source": "agy_mcp",
            "ts": time.time(),
        })
        logger.info("AgyToolApproval: sent to dashboard, waiting for %s...", approval_id)

        # Wait up to 5 minutes for user to respond
        try:
            result = await asyncio.wait_for(future, timeout=300.0)
            # The existing approve endpoint sets the future result to "approved" string or bool
            approved = result in (True, "approved", "trust", "trust_command", "trust_base", "approved_trust_reads")
        except asyncio.TimeoutError:
            approved = False
            logger.warning("AgyToolApproval: timeout waiting for %s", approval_id)
        finally:
            _PENDING_APPROVALS.pop(approval_id, None)
            if slot is not None and hasattr(slot, "_approval_futures"):
                slot._approval_futures.pop(approval_id, None)

        return web.json_response({"approved": approved, "approval_id": approval_id})

    # No state available — deny by default
    return web.json_response({"approved": False, "reason": "no_state"})


async def api_agy_tool_approval_resolve(request: web.Request) -> web.Response:
    """POST /api/agy/tool-approval/{approval_id}/resolve — resolve a pending approval.

    Called by the dashboard frontend when the user clicks Approve or Deny.
    Body: {"approved": true/false}
    """
    approval_id = request.match_info["approval_id"]
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON"}, status=400)

    future = _PENDING_APPROVALS.get(approval_id)
    if future is None:
        return web.json_response({"error": "approval not found"}, status=404)
    if future.done():
        return web.json_response({"error": "already resolved"}, status=409)

    approved = bool(body.get("approved", False))
    future.set_result(approved)
    logger.info("AgyToolApproval: %s resolved: approved=%s", approval_id, approved)
    return web.json_response({"ok": True, "approved": approved})


def register(app: web.Application) -> None:
    """Register the Antigravity adapter routes."""
    app.router.add_get("/antigravity/v1/models", api_antigravity_models)
    app.router.add_post("/antigravity/v1/chat/completions", api_antigravity_completions)
    # Also register with /v1/ prefix in case opencode appends it differently
    app.router.add_get("/antigravity/models", api_antigravity_models)
    app.router.add_post("/antigravity/chat/completions", api_antigravity_completions)
    # Tool approval endpoint for mcp_agy_tools
    app.router.add_post("/api/agy/tool-approval", api_agy_tool_approval)
    app.router.add_post("/api/agy/tool-approval/{approval_id}/resolve", api_agy_tool_approval_resolve)
    logger.info("Antigravity adapter routes registered at /antigravity/v1/")
