"""
Tests for the Antigravity OpenAI-compatible adapter (/antigravity/v1/).

Covers:
- _build_full_prompt: single message, multi-turn, system prompt
- _resolve_prompt_and_conv_id: same model (sends new msg only), model switch (catchup)
- GET /antigravity/v1/models returns model list in OpenAI format
- POST /antigravity/v1/chat/completions streams SSE chunks
- Error: agy unavailable returns 503
- Error: no messages returns 400
- Streaming: text_delta chunks → OpenAI SSE format
- Streaming: error chunk → error content + quota cooldown registration
- Non-streaming: returns complete response
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from kiro_crew.dashboard.routes.antigravity import (
    _AgySession,
    _AGY_SESSIONS,
    _build_full_prompt,
    _build_catchup_prompt,
    _build_summary_prompt,
    _resolve_prompt_and_conv_id,
    _SUMMARIZE_THRESHOLD_CHARS,
    api_antigravity_completions,
    api_antigravity_models,
    register,
)
from kiro_crew.routing.agy_provider import AgyStreamChunk


# ---------------------------------------------------------------------------
# _build_full_prompt (pure unit tests)
# ---------------------------------------------------------------------------

class TestExtractPrompt:
    def test_single_user_message(self):
        messages = [{"role": "user", "content": "What is 2+2?"}]
        assert _build_full_prompt(messages) == "What is 2+2?"

    def test_multi_turn_includes_history(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "What is the weather?"},
        ]
        prompt = _build_full_prompt(messages)
        assert "Hello" in prompt
        assert "Hi there" in prompt
        assert "What is the weather?" in prompt

    def test_system_prompt_included(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Help me"},
        ]
        prompt = _build_full_prompt(messages)
        assert "You are a helpful assistant" in prompt

    def test_empty_messages_returns_empty(self):
        assert _build_full_prompt([]) == ""

    def test_content_array_extracts_text(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}},
        ]}]
        assert _build_full_prompt(messages) == "Describe this"

    def test_skips_empty_content(self):
        messages = [
            {"role": "user", "content": ""},
            {"role": "user", "content": "Real question"},
        ]
        prompt = _build_full_prompt(messages)
        assert isinstance(prompt, str)


# ---------------------------------------------------------------------------
# _resolve_prompt_and_conv_id — multi-turn session logic
# ---------------------------------------------------------------------------

class TestResolvePromptAndConvId:
    def test_no_session_sends_full_prompt(self):
        messages = [{"role": "user", "content": "Hello"}]
        prompt, conv_id = _resolve_prompt_and_conv_id(messages, None, "gemini-3.5-flash-low")
        assert prompt == "Hello"
        assert conv_id is None

    def test_same_model_sends_only_new_message(self):
        messages = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ]
        session = _AgySession(
            agy_conversation_id="test-conv-123",
            messages_seen=2,  # saw first 2 messages
            model="gemini-3.5-flash-low",
        )
        prompt, conv_id = _resolve_prompt_and_conv_id(messages, session, "gemini-3.5-flash-low")
        assert "second question" in prompt
        assert "first question" not in prompt  # not resent
        assert conv_id == "test-conv-123"

    def test_model_change_starts_new_session_with_catchup(self):
        messages = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ]
        session = _AgySession(
            agy_conversation_id="old-conv",
            messages_seen=2,
            model="gemini-3.5-flash-low",  # was using flash
        )
        prompt, conv_id = _resolve_prompt_and_conv_id(messages, session, "gemini-3.1-pro-high")
        assert conv_id is None  # new session
        assert "second question" in prompt

    def test_same_model_no_new_messages_falls_back_gracefully(self):
        messages = [{"role": "user", "content": "only message"}]
        session = _AgySession(
            agy_conversation_id="conv-x",
            messages_seen=5,  # more than current (edge case)
            model="gemini-3.5-flash-low",
        )
        prompt, conv_id = _resolve_prompt_and_conv_id(messages, session, "gemini-3.5-flash-low")
        assert isinstance(prompt, str)

    def test_catchup_includes_full_history_from_unseen_point(self):
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q3"},
        ]
        catchup = _build_catchup_prompt(messages, 2)
        assert "q2" in catchup
        assert "a2" in catchup
        assert "q3" in catchup
        assert "q1" not in catchup

    def test_catchup_empty_when_nothing_new(self):
        messages = [{"role": "user", "content": "q1"}]
        catchup = _build_catchup_prompt(messages, 1)
        assert catchup == ""


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _make_app() -> web.Application:
    _AGY_SESSIONS.clear()  # isolate tests
    app = web.Application()
    register(app)
    return app


def _make_fake_provider(chunks: list[AgyStreamChunk], available: bool = True):
    provider = MagicMock()
    provider.is_available = available

    async def fake_stream(*args, **kwargs):
        for chunk in chunks:
            yield chunk

    provider.run_prompt = fake_stream

    async def fake_simple(*args, **kwargs):
        text = "".join(c.text for c in chunks if not c.is_final)
        conv_id = next((c.conversation_id for c in chunks if c.conversation_id), "test-conv")
        return text, conv_id

    provider.run_prompt_simple = AsyncMock(side_effect=fake_simple)
    return provider


_SIMPLE_CHUNKS = [
    AgyStreamChunk(text="Hello ", conversation_id="conv-1", is_final=False),
    AgyStreamChunk(text="world!", conversation_id="conv-1", is_final=False),
    AgyStreamChunk(text="Hello world!\n", conversation_id="conv-1", is_final=True,
                   usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
]


# ---------------------------------------------------------------------------
# GET /antigravity/v1/models
# ---------------------------------------------------------------------------

class TestModelsEndpoint:
    @pytest.mark.asyncio
    async def test_returns_model_list(self):
        app = _make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/antigravity/v1/models")
            assert resp.status == 200
            data = await resp.json()
            assert data["object"] == "list"
            assert len(data["data"]) > 0

    @pytest.mark.asyncio
    async def test_models_have_required_fields(self):
        app = _make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/antigravity/v1/models")
            data = await resp.json()
            for model in data["data"]:
                assert "id" in model
                assert model["object"] == "model"
                assert "antigravity/" in model["id"]

    @pytest.mark.asyncio
    async def test_duplicate_path_also_works(self):
        app = _make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/antigravity/models")
            assert resp.status == 200


# ---------------------------------------------------------------------------
# POST — streaming
# ---------------------------------------------------------------------------

class TestCompletionsStreaming:
    @pytest.mark.asyncio
    async def test_streaming_returns_200(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "Say hello"}],
                        "stream": True,
                    }
                )
                assert resp.status == 200
                assert "text/event-stream" in resp.content_type

    @pytest.mark.asyncio
    async def test_streaming_emits_data_chunks(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "Say hello"}],
                        "stream": True,
                    }
                )
                body = await resp.text()
                assert "data:" in body
                assert "[DONE]" in body

    @pytest.mark.asyncio
    async def test_no_extra_data_after_done(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    }
                )
                body = await resp.text()
        lines = body.strip().split("\n")
        done_idx = next((i for i, l in enumerate(lines) if "[DONE]" in l), -1)
        after_done = [l for l in lines[done_idx + 1:] if l.strip()]
        assert after_done == [], f"Extra data after [DONE]: {after_done}"

    @pytest.mark.asyncio
    async def test_streaming_chunks_parse_as_openai(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "Say hello"}],
                        "stream": True,
                    }
                )
                body = await resp.text()
        parsed = []
        for line in body.splitlines():
            if line.startswith("data:") and "[DONE]" not in line:
                try:
                    parsed.append(json.loads(line[5:].strip()))
                except json.JSONDecodeError:
                    pass
        assert len(parsed) >= 2
        assert parsed[0]["object"] == "chat.completion.chunk"
        assert parsed[0]["choices"][0]["delta"]["content"] in ("Hello ", "world!")

    @pytest.mark.asyncio
    async def test_finish_chunk_has_conversation_id(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    }
                )
                body = await resp.text()
        chunks = [json.loads(l[5:].strip()) for l in body.splitlines()
                  if l.startswith("data:") and "[DONE]" not in l]
        finish = chunks[-1]
        assert finish["choices"][0]["finish_reason"] == "stop"
        assert "_agy_conversation_id" in finish

    @pytest.mark.asyncio
    async def test_session_updated_after_turn(self):
        """After a successful turn, session state is stored for next turn."""
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        messages = [{"role": "user", "content": "hello"}]
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                await client.post(
                    "/antigravity/v1/chat/completions",
                    headers={"X-Agy-Session": "test-session-key"},
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": messages,
                        "stream": True,
                    }
                )
        # Session is stored with model_sess_key = "test-session-key:gemini-3.5-flash-low"
        expected_key = "test-session-key:gemini-3.5-flash-low"
        assert expected_key in _AGY_SESSIONS
        sess = _AGY_SESSIONS[expected_key]
        assert sess.agy_conversation_id == "conv-1"
        assert sess.messages_seen == len(messages)
        assert sess.model == "gemini-3.5-flash-low"

    @pytest.mark.asyncio
    async def test_no_messages_returns_400(self):
        app = _make_app()
        provider = _make_fake_provider([])
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={"model": "antigravity/gemini-3.5-flash-low", "messages": []}
                )
                assert resp.status == 400

    @pytest.mark.asyncio
    async def test_agy_unavailable_returns_503(self):
        app = _make_app()
        provider = _make_fake_provider([], available=False)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                )
                assert resp.status == 503

    @pytest.mark.asyncio
    async def test_none_provider_returns_503(self):
        app = _make_app()
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=None):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                )
                assert resp.status == 503

    @pytest.mark.asyncio
    async def test_error_chunk_triggers_quota_cooldown(self):
        app = _make_app()
        error_chunks = [
            AgyStreamChunk(text="", conversation_id="conv-err", is_final=True,
                           error="quota exhausted RESOURCE_EXHAUSTED"),
        ]
        provider = _make_fake_provider(error_chunks)
        cooldown_called = []

        def mock_record(model, cooldown_hours=5.0):
            cooldown_called.append((model, cooldown_hours))

        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider), \
                 patch("kiro_crew.routing.auto_router.record_agy_rate_limit", side_effect=mock_record):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    }
                )
                await resp.text()

        assert len(cooldown_called) > 0
        assert cooldown_called[0][1] == 5.0


# ---------------------------------------------------------------------------
# POST — non-streaming
# ---------------------------------------------------------------------------

class TestCompletionsNonStreaming:
    @pytest.mark.asyncio
    async def test_non_streaming_returns_complete_response(self):
        app = _make_app()
        provider = _make_fake_provider(_SIMPLE_CHUNKS)
        async with TestClient(TestServer(app)) as client:
            with patch("kiro_crew.dashboard.routes.antigravity._get_provider", return_value=provider):
                resp = await client.post(
                    "/antigravity/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.5-flash-low",
                        "messages": [{"role": "user", "content": "Say hello"}],
                        "stream": False,
                    }
                )
                assert resp.status == 200
                data = await resp.json()
                assert data["object"] == "chat.completion"
                assert data["choices"][0]["message"]["role"] == "assistant"
                assert "Hello" in data["choices"][0]["message"]["content"]
                assert data["choices"][0]["finish_reason"] == "stop"



# ---------------------------------------------------------------------------
# Summarization logic
# ---------------------------------------------------------------------------

class TestSummarizationLogic:
    def test_no_summary_when_history_short(self):
        """Short conversations don't use summary even with session."""
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "bye"},
        ]
        session = _AgySession(
            agy_conversation_id="old-conv",
            messages_seen=2,
            model="gemini-3.5-flash-low",
        )
        # Short history → no summary, use catchup
        prompt, conv_id = _resolve_prompt_and_conv_id(
            messages, session, "gemini-3.1-pro-low",
            cached_summary="A summary that won't be used because history is short",
        )
        assert conv_id is None
        assert "bye" in prompt  # got the new message

    def test_summary_used_when_history_long(self):
        """Long conversations use the cached summary when switching model."""
        # Build a long history > _SUMMARIZE_THRESHOLD_CHARS
        long_content = "This is a very detailed technical discussion. " * 300
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": long_content},
            {"role": "assistant", "content": long_content},
            {"role": "user", "content": "Now switch to a different topic"},
        ]
        session = _AgySession(
            agy_conversation_id="long-conv",
            messages_seen=3,
            model="gemini-3.5-flash-low",
        )
        summary = "The conversation covered implementing a routing system in KiroCrew."
        prompt, conv_id = _resolve_prompt_and_conv_id(
            messages, session, "gemini-3.1-pro-low",
            cached_summary=summary,
        )
        assert conv_id is None
        assert "[Conversation Summary]" in prompt
        assert summary in prompt
        # The new message is also included
        assert "Now switch" in prompt

    def test_summary_used_for_large_catchup_returning_same_model(self):
        """When returning to same agy model after many non-agy turns, use summary for catchup."""
        from kiro_crew.dashboard.routes.antigravity import _SUMMARIZE_THRESHOLD_CHARS
        # Build a large catchup (messages since the agy session last saw things)
        large_catchup_content = "Very detailed technical discussion. " * 400
        messages = [
            {"role": "user", "content": "original first question"},
            {"role": "assistant", "content": "original first answer"},
            # ... many turns via non-agy model ...
            {"role": "user", "content": large_catchup_content},
            {"role": "assistant", "content": large_catchup_content},
            {"role": "user", "content": "now back to you flash, what do you think?"},
        ]
        session = _AgySession(
            agy_conversation_id="flash-conv",
            messages_seen=2,  # saw first 2 msgs, then non-agy took over
            model="gemini-3.5-flash-low",
        )
        summary = "The conversation covered complex routing logic in KiroCrew."

        # Large catchup → use summary instead of raw catchup
        catchup_raw = _build_catchup_prompt(messages, 2)
        assert len(catchup_raw) > _SUMMARIZE_THRESHOLD_CHARS  # precondition

        prompt, conv_id = _resolve_prompt_and_conv_id(
            messages, session, "gemini-3.5-flash-low",  # same model returning
            cached_summary=summary,
        )
        assert conv_id == "flash-conv"  # same session is continued
        assert "[Conversation Summary]" in prompt
        assert summary in prompt
        # The last new message is included in [Recent Messages]
        assert "now back to you flash" in prompt
        # The summary is there (proves we used it, not full history from msgs 0-1)
        assert "routing logic" in prompt
        """Summary is never used when staying on the same model."""
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]
        session = _AgySession(
            agy_conversation_id="conv-same",
            messages_seen=2,
            model="gemini-3.5-flash-low",
            summary="A cached summary",
        )
        prompt, conv_id = _resolve_prompt_and_conv_id(
            messages, session, "gemini-3.5-flash-low",  # same model
            cached_summary="A cached summary",
        )
        # Same model → uses --conversation, sends only new message
        assert conv_id == "conv-same"
        assert "q2" in prompt
        assert "[Conversation Summary]" not in prompt

    def test_summary_prompt_format(self):
        """Summary prompt includes both summary and recent messages."""
        from kiro_crew.dashboard.routes.antigravity import _build_summary_prompt
        messages = [
            {"role": "user", "content": "msg0"},
            {"role": "assistant", "content": "resp0"},
            {"role": "user", "content": "msg1 (new, not in summary)"},
        ]
        result = _build_summary_prompt(
            summary="The conversation covered X.",
            messages=messages,
            start_idx=2,  # summary covers msgs 0-1
        )
        assert "[Conversation Summary]" in result
        assert "The conversation covered X." in result
        assert "[Recent Messages]" in result
        assert "msg1" in result
        assert "msg0" not in result  # before start_idx

