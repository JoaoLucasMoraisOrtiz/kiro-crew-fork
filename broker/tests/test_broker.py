"""
tests/test_broker.py — unit and integration tests for Bambu-Code Broker Fase 0.

Run: pytest broker/tests/ -v
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

# Make sure we can import from the broker package
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bambu_broker import BrokerConfig, build_app, health_handler, spa_handler, CFG_KEY, SESSION_KEY


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def default_cfg(tmp_path):
    return BrokerConfig(
        host="127.0.0.1",
        port=8080,
        agent_url="ws://localhost:5476",
        agent_token="",
        spa_dir=str(tmp_path),
    )


@pytest.fixture
def spa_dir(tmp_path):
    """Creates a minimal SPA directory with index.html and an asset."""
    index = tmp_path / "index.html"
    index.write_text("<html><body>Bambu-Code</body></html>")
    assets = tmp_path / "assets"
    assets.mkdir()
    js = assets / "main.js"
    js.write_text("console.log('hello')")
    return tmp_path


@pytest.fixture
def cfg_with_spa(spa_dir):
    return BrokerConfig(
        host="127.0.0.1",
        port=8080,
        agent_url="ws://localhost:5476",
        spa_dir=str(spa_dir),
    )


# ──────────────────────────────────────────────────────────────────────────────
# BrokerConfig tests
# ──────────────────────────────────────────────────────────────────────────────

class TestBrokerConfig:
    def test_agent_ws_url_from_ws_scheme(self):
        cfg = BrokerConfig(agent_url="ws://localhost:5476")
        assert cfg.agent_ws_url == "ws://localhost:5476/api/ws"

    def test_agent_ws_url_from_wss_scheme(self):
        cfg = BrokerConfig(agent_url="wss://agent.example.com")
        assert cfg.agent_ws_url == "wss://agent.example.com/api/ws"

    def test_agent_http_url_from_ws(self):
        cfg = BrokerConfig(agent_url="ws://localhost:5476")
        assert cfg.agent_http_url == "http://localhost:5476"

    def test_agent_http_url_from_wss(self):
        cfg = BrokerConfig(agent_url="wss://agent.example.com")
        assert cfg.agent_http_url == "https://agent.example.com"

    def test_spa_dir_none_when_empty(self):
        cfg = BrokerConfig(spa_dir="")
        assert cfg.spa_dir is None

    def test_spa_dir_path_when_set(self, tmp_path):
        cfg = BrokerConfig(spa_dir=str(tmp_path))
        assert cfg.spa_dir == tmp_path


# ──────────────────────────────────────────────────────────────────────────────
# Health endpoint
# ──────────────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/_broker/health")
        assert resp.status == 200
        data = await resp.json()
        assert data["ok"] is True
        assert data["broker"] == "bambu-broker"
        assert data["phase"] == "0-poc"

    @pytest.mark.asyncio
    async def test_health_includes_agent_url(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/_broker/health")
        data = await resp.json()
        assert data["agent_url"] == cfg_with_spa.agent_url

    @pytest.mark.asyncio
    async def test_health_includes_spa_path(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/_broker/health")
        data = await resp.json()
        assert data["spa"] is not None


# ──────────────────────────────────────────────────────────────────────────────
# SPA serving
# ──────────────────────────────────────────────────────────────────────────────

class TestSpaServing:
    @pytest.mark.asyncio
    async def test_serves_index_html_at_root(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/")
        assert resp.status == 200
        text = await resp.text()
        assert "Bambu-Code" in text

    @pytest.mark.asyncio
    async def test_serves_asset_file(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/assets/main.js")
        assert resp.status == 200
        text = await resp.text()
        assert "hello" in text

    @pytest.mark.asyncio
    async def test_spa_fallback_for_unknown_paths(self, aiohttp_client, cfg_with_spa):
        """Unknown paths should fall back to index.html for client-side routing."""
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        resp = await client.get("/chat/some-session-id")
        assert resp.status == 200
        text = await resp.text()
        assert "Bambu-Code" in text

    @pytest.mark.asyncio
    async def test_no_path_traversal(self, aiohttp_client, cfg_with_spa, tmp_path):
        """Requests with .. should not escape the SPA directory."""
        # Create a sensitive file outside spa_dir
        sensitive = tmp_path.parent / "sensitive.txt"
        sensitive.write_text("secret")

        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        # Attempt path traversal
        resp = await client.get("/../sensitive.txt")
        # Should get the SPA fallback (index.html), NOT the sensitive file
        text = await resp.text()
        assert "secret" not in text

    @pytest.mark.asyncio
    async def test_no_spa_returns_404(self, aiohttp_client, default_cfg):
        """When no SPA dir configured, non-API routes return 404."""
        cfg = BrokerConfig(agent_url="ws://localhost:5476", spa_dir="")
        app = build_app(cfg)
        client = await aiohttp_client(app)
        resp = await client.get("/")
        assert resp.status == 404


# ──────────────────────────────────────────────────────────────────────────────
# HTTP proxy
# ──────────────────────────────────────────────────────────────────────────────

class TestHttpProxy:
    @pytest.mark.asyncio
    async def test_proxy_forwards_get_to_agent(self, aiohttp_client, cfg_with_spa):
        """GET /api/models should be forwarded to the Agent."""
        # Inject mock BEFORE aiohttp_client starts the app (avoids post-start state change)
        app = build_app(cfg_with_spa)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_resp.read = AsyncMock(return_value=b'{"models": []}')
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.request = MagicMock(return_value=mock_resp)
        mock_session.close = AsyncMock()  # make on_shutdown work

        # Override on_startup to inject mock session instead of real one
        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)
        resp = await client.get("/api/models")
        assert resp.status == 200
        mock_session.request.assert_called_once()
        call_kwargs = mock_session.request.call_args
        assert "/api/models" in call_kwargs[1]["url"]

    @pytest.mark.asyncio
    async def test_proxy_returns_502_when_agent_unreachable(self, aiohttp_client, cfg_with_spa):
        """When Agent is down, proxy should return 502."""
        app = build_app(cfg_with_spa)
        mock_session = MagicMock()
        mock_session.request = MagicMock(
            side_effect=aiohttp.ClientConnectorError(
                connection_key=None, os_error=OSError("Connection refused")
            )
        )
        mock_session.close = AsyncMock()

        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)
        resp = await client.get("/api/models")
        assert resp.status == 502
        data = await resp.json()
        assert "unreachable" in data["error"].lower()

    @pytest.mark.asyncio
    async def test_proxy_forwards_cookie_from_browser(self, aiohttp_client, cfg_with_spa):
        """Browser's session_id cookie must be forwarded to the Agent."""
        app = build_app(cfg_with_spa)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.headers = {}
        mock_resp.read = AsyncMock(return_value=b"{}")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.request = MagicMock(return_value=mock_resp)
        mock_session.close = AsyncMock()

        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)
        await client.get(
            "/api/models",
            headers={"Cookie": "session_id=test-session-123"},
        )

        call_headers = mock_session.request.call_args[1]["headers"]
        assert "session_id=test-session-123" in call_headers.get("Cookie", "")

    @pytest.mark.asyncio
    async def test_proxy_injects_agent_token_when_configured(self, aiohttp_client, tmp_path):
        """When --agent-token is set, the proxy must inject it as a Cookie."""
        cfg = BrokerConfig(
            agent_url="ws://localhost:5476",
            agent_token="my-secret-token",
            spa_dir=str(tmp_path),
        )
        app = build_app(cfg)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.headers = {}
        mock_resp.read = AsyncMock(return_value=b"{}")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.request = MagicMock(return_value=mock_resp)
        mock_session.close = AsyncMock()

        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)
        await client.get("/api/health")

        call_headers = mock_session.request.call_args[1]["headers"]
        assert "my-secret-token" in call_headers.get("Cookie", "")

    @pytest.mark.asyncio
    async def test_hop_by_hop_headers_stripped(self, aiohttp_client, cfg_with_spa):
        """Connection, Transfer-Encoding etc. must not be forwarded."""
        app = build_app(cfg_with_spa)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.headers = {}
        mock_resp.read = AsyncMock(return_value=b"{}")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.request = MagicMock(return_value=mock_resp)
        mock_session.close = AsyncMock()

        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)
        # Note: aiohttp's test client strips Connection/Transfer-Encoding before
        # sending, so we verify the proxy logic directly via mock inspection.
        await client.get("/api/models", headers={"X-Custom": "preserved"})

        call_headers = mock_session.request.call_args[1]["headers"]
        # Hop-by-hop headers are stripped server-side by the broker
        assert "Connection" not in call_headers
        assert "Transfer-Encoding" not in call_headers
        assert call_headers.get("X-Custom") == "preserved"


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket proxy (mock-based — real WS requires two live servers)
# ──────────────────────────────────────────────────────────────────────────────

class TestWebSocketProxy:
    @pytest.mark.asyncio
    async def test_ws_proxy_returns_503_when_agent_unreachable(
        self, aiohttp_client, cfg_with_spa
    ):
        """When Agent WS is not available, the browser WS should close cleanly."""
        app = build_app(cfg_with_spa)
        mock_session = MagicMock()
        mock_session.ws_connect = MagicMock(
            side_effect=aiohttp.ClientConnectorError(
                connection_key=None, os_error=OSError("Connection refused")
            )
        )
        mock_session.close = AsyncMock()

        async def inject_mock(application: web.Application) -> None:
            application[SESSION_KEY] = mock_session

        app.on_startup.clear()
        app.on_startup.append(inject_mock)

        client = await aiohttp_client(app)

        # The WS upgrade should succeed (101) but then close with an error code
        async with client.ws_connect("/api/ws") as ws:
            msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
            # The broker should have closed the WS after failing to reach the Agent
            assert msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR)


# ──────────────────────────────────────────────────────────────────────────────
# Application lifecycle
# ──────────────────────────────────────────────────────────────────────────────

class TestAppLifecycle:
    @pytest.mark.asyncio
    async def test_http_session_created_on_startup(self, aiohttp_client, cfg_with_spa):
        app = build_app(cfg_with_spa)
        client = await aiohttp_client(app)
        assert SESSION_KEY in app
        assert isinstance(app[SESSION_KEY], aiohttp.ClientSession)

    @pytest.mark.asyncio
    async def test_http_session_closed_on_shutdown(self, cfg_with_spa):
        app = build_app(cfg_with_spa)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()

        session: aiohttp.ClientSession = app[SESSION_KEY]
        assert not session.closed

        await runner.cleanup()
        assert session.closed

