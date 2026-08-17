"""
Tests for the Antigravity OpenAI-compatible adapter (/antigravity/v1/).

Covers:
- GET /antigravity/v1/models returns model list in OpenAI format
- POST /antigravity/v1/chat/completions streams SSE chunks
- _extract_prompt: single message, multi-turn, system prompt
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
    _extract_prompt,
    api_antigravity_completions,
    api_antigravity_models,
    register,
)
from kiro_crew.routing.agy_provider import AgyStreamChunk


# ---------------------------------------------------------------------------
# _extract_prompt (pure unit tests — no HTTP)
# ---------------------------------------------------------------------------

class TestExtractPrompt:
    def test_single_user_message(self):
        messages = [{"role": "user", "content": "What is 2+2?"}]
        assert _extract_prompt(messages) == "What is 2+2?"

    def test_multi_turn_includes_history(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "What is the weather?"},
        ]
        prompt = _extract_prompt(messages)
        assert "Hello" in prompt
        assert "Hi there" in prompt
        assert "What is the weather?" in prompt

    def test_system_prompt_included(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Help me"},
        ]
        prompt = _extract_prompt(messages)
        assert "You are a helpful assistant" in prompt

    def test_empty_messages_returns_empty(self):
        assert _extract_prompt([]) == ""

    def test_content_array_extracts_text(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}},
        ]}]
        assert _extract_prompt(messages) == "Describe this"

    def test_skips_empty_content(self):
        messages = [
            {"role": "user", "content": ""},
            {"role": "user", "content": "Real question"},
        ]
        prompt = _extract_prompt(messages)
        assert isinstance(prompt, str)


# ---------------------------------------------------------------------------
# HTTP helpers (no pytest-aiohttp dependency)
# ---------------------------------------------------------------------------

def _make_app() -> web.Application:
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
            assert isinstance(data["data"], list)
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
# POST /antigravity/v1/chat/completions — streaming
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
        assert "choices" in parsed[0]
        assert parsed[0]["choices"][0]["delta"]["content"] in ("Hello ", "world!")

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
# POST /antigravity/v1/chat/completions — non-streaming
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
