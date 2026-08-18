"""
bambu_broker.py — Fase 0 POC do Broker Bambu-Code.

Implementa um proxy WebSocket duplo mínimo:
  Browser ←→ [ws_browser] Broker [ws_agent] ←→ Agent

Também serve o SPA estático do Bambu-Code.

Uso (Fase 0 / desenvolvimento local):
    python bambu_broker.py --spa /caminho/para/website/dist --agent-url ws://localhost:5476

O Agent deve estar rodando localmente com token auth desabilitado ou com o token
informado via --agent-token.

Fase 0: sem autenticação de usuário, sem registry multi-tenant.
Um único Agent alvo, todos os browsers se conectam a ele.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import mimetypes
import os
import pathlib
import signal
import sys
from typing import Any

import aiohttp
from aiohttp import web, WSMsgType

logger = logging.getLogger("bambu_broker")

# Typed application keys (avoids string-key warnings from aiohttp 3.9+)
CFG_KEY: web.AppKey["BrokerConfig"] = web.AppKey("config")
SESSION_KEY: web.AppKey[aiohttp.ClientSession] = web.AppKey("http_session")

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

class BrokerConfig:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        agent_url: str = "ws://localhost:5476",
        agent_token: str = "",
        spa_dir: str = "",
        log_level: str = "INFO",
    ):
        self.host = host
        self.port = port
        self.agent_url = agent_url
        self.agent_token = agent_token
        self.spa_dir = pathlib.Path(spa_dir) if spa_dir else None
        self.log_level = log_level

    @property
    def agent_ws_url(self) -> str:
        """WebSocket URL for the /api/ws endpoint on the Agent."""
        base = self.agent_url.rstrip("/")
        return f"{base}/api/ws"

    @property
    def agent_http_url(self) -> str:
        """HTTP base URL for non-WS requests to the Agent."""
        if self.agent_url.startswith("ws://"):
            return "http://" + self.agent_url[5:]
        if self.agent_url.startswith("wss://"):
            return "https://" + self.agent_url[6:]
        return self.agent_url


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket proxy (the core of the Broker)
# ──────────────────────────────────────────────────────────────────────────────

async def ws_proxy_handler(request: web.Request) -> web.WebSocketResponse:
    """
    Proxy a browser WebSocket connection through to the Agent.

    Opens a connection to the Agent's /api/ws, then relays frames
    bidirectionally until either side closes.
    """
    cfg: BrokerConfig = request.app[CFG_KEY]
    session: aiohttp.ClientSession = request.app[SESSION_KEY]

    # Accept the browser connection
    ws_browser = web.WebSocketResponse(
        heartbeat=30,        # ping every 30 s to detect dead connections
        compress=False,      # let the Agent handle compression
    )
    await ws_browser.prepare(request)
    logger.info("Browser connected: %s", request.remote)

    # Build headers + URL to forward to Agent (carry the session token if configured)
    agent_headers: dict[str, str] = {}
    agent_ws_url = cfg.agent_ws_url

    # The Agent's token_auth middleware accepts token via query param.
    if cfg.agent_token:
        sep = "&" if "?" in agent_ws_url else "?"
        agent_ws_url = f"{agent_ws_url}{sep}token={cfg.agent_token}"

    try:
        async with session.ws_connect(
            agent_ws_url,
            headers=agent_headers,
            heartbeat=30,
            compress=False,
        ) as ws_agent:
            logger.info("Agent tunnel open: %s", agent_ws_url)

            # Relay in both directions concurrently
            await asyncio.gather(
                _relay(ws_browser, ws_agent, "browser→agent"),
                _relay(ws_agent, ws_browser, "agent→browser"),
                return_exceptions=True,
            )
    except aiohttp.ClientConnectorError as exc:
        logger.error("Cannot reach Agent at %s: %s", agent_ws_url, repr(exc))
        if not ws_browser.closed:
            await ws_browser.close(code=1011, message=b"Agent unreachable")
    except Exception as exc:
        logger.warning("WS proxy error: %s", exc)
        if not ws_browser.closed:
            await ws_browser.close(code=1011, message=b"Proxy error")

    logger.info("Browser disconnected: %s", request.remote)
    return ws_browser


async def _relay(
    src: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
    dst: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
    direction: str,
) -> None:
    """Forward all frames from *src* to *dst* until *src* closes."""
    try:
        async for msg in src:
            if msg.type == WSMsgType.TEXT:
                if dst.closed:
                    break
                await dst.send_str(msg.data)
            elif msg.type == WSMsgType.BINARY:
                if dst.closed:
                    break
                await dst.send_bytes(msg.data)
            elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                logger.debug("%s closed", direction)
                break
            elif msg.type == WSMsgType.ERROR:
                logger.warning("%s error: %s", direction, src.exception())
                break
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    finally:
        if not dst.closed:
            await dst.close()


# ──────────────────────────────────────────────────────────────────────────────
# HTTP proxy (REST API pass-through)
# ──────────────────────────────────────────────────────────────────────────────

_HOPBYHOP = frozenset([
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
])

async def http_proxy_handler(request: web.Request) -> web.Response:
    """
    Forward any /api/* HTTP request to the Agent and stream the response back.

    Handles regular REST calls (GET /api/models, POST /api/chat/slots, etc.)
    """
    cfg: BrokerConfig = request.app[CFG_KEY]
    session: aiohttp.ClientSession = request.app[SESSION_KEY]

    target_url = cfg.agent_http_url.rstrip("/") + request.path_qs

    # Inject token as query param if configured (Agent accepts ?token=...)
    if cfg.agent_token:
        sep = "&" if "?" in target_url else "?"
        target_url = f"{target_url}{sep}token={cfg.agent_token}"

    # Debug: log incoming request headers (minus sensitive data)
    logger.debug(
        "HTTP proxy: %s %s -> %s (browser Cookie present: %s)",
        request.method, request.path,
        target_url[:80] + "..." if len(target_url) > 80 else target_url,
        "cookie" in [k.lower() for k in request.headers.keys()],
    )

    # Build forwarded headers
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOPBYHOP
        and k.lower() not in ("host", "cookie")  # Broker's cookie jar handles auth
    }
    # Rewrite Origin and Host to match the Agent's expected origin (CSRF check).
    # The Agent's check_origin validates Origin == allowed_origins AND
    # check_host validates Host == dashboard host.
    from urllib.parse import urlparse as _urlparse
    _parsed = _urlparse(cfg.agent_http_url)
    agent_host = _parsed.netloc  # e.g. "localhost:3500"
    agent_origin = f"{_parsed.scheme}://{agent_host}"
    headers["Origin"] = agent_origin
    headers["Referer"] = agent_origin + "/"
    headers["Host"] = agent_host

    body = await request.read()

    try:
        async with session.request(
            method=request.method,
            url=target_url,
            headers=headers,
            data=body or None,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            resp_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in _HOPBYHOP
            }
            resp_body = await resp.read()
            return web.Response(
                status=resp.status,
                headers=resp_headers,
                body=resp_body,
            )
    except aiohttp.ClientConnectorError as exc:
        logger.error("HTTP proxy error for %s: %s", target_url, repr(exc))
        return web.json_response(
            {"error": "Agent unreachable", "detail": repr(exc)}, status=502
        )
    except asyncio.TimeoutError:
        logger.warning("HTTP proxy timeout for %s", target_url)
        return web.json_response(
            {"error": "Agent timeout"}, status=504
        )
    except asyncio.CancelledError:
        logger.debug("HTTP proxy cancelled for %s", target_url)
        return web.json_response(
            {"error": "Request cancelled"}, status=499
        )
    except Exception as exc:
        logger.exception("Unexpected error proxying %s", target_url)
        return web.json_response({"error": str(exc)}, status=500)


# ──────────────────────────────────────────────────────────────────────────────
# SPA static file serving
# ──────────────────────────────────────────────────────────────────────────────

async def spa_handler(request: web.Request) -> web.Response:
    """
    Serve the Bambu-Code SPA static files.

    Falls back to index.html for any path not found (client-side routing).
    """
    cfg: BrokerConfig = request.app[CFG_KEY]
    if cfg.spa_dir is None:
        return web.json_response({"error": "No SPA configured"}, status=404)

    # Sanitise path — never escape the spa_dir
    rel = request.path.lstrip("/") or "index.html"
    candidate = (cfg.spa_dir / rel).resolve()
    try:
        candidate.relative_to(cfg.spa_dir.resolve())
    except ValueError:
        return web.Response(status=403)

    if candidate.is_file():
        mime, _ = mimetypes.guess_type(str(candidate))
        return web.Response(
            body=candidate.read_bytes(),
            content_type=mime or "application/octet-stream",
        )

    # SPA fallback: serve index.html for unknown paths (React Router handles it)
    index = cfg.spa_dir / "index.html"
    if index.is_file():
        # If the agent token is configured and the request does NOT already
        # carry it in the query string, redirect to /?token=TOKEN so the SPA
        # picks it up and stores it in a cookie / localStorage.
        # The SPA's own bootstrap logic (searchParams.get("token")) handles it.
        if cfg.agent_token and "token" not in request.rel_url.query:
            # Build redirect preserving any original path/query, just adding token
            redirect_url = request.rel_url.with_query({"token": cfg.agent_token})
            raise web.HTTPFound(location=str(redirect_url))

        resp = web.Response(
            body=index.read_bytes(),
            content_type="text/html",
        )
        # Also set cookie so subsequent page loads don't redirect again
        if cfg.agent_token:
            resp.set_cookie(
                "mc_token_broker",
                cfg.agent_token,
                path="/",
                httponly=False,
                samesite="Lax",
            )
        return resp

    return web.Response(status=404)


# ──────────────────────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────────────────────

async def health_handler(request: web.Request) -> web.Response:
    cfg: BrokerConfig = request.app[CFG_KEY]
    return web.json_response({
        "ok": True,
        "broker": "bambu-broker",
        "phase": "0-poc",
        "agent_url": cfg.agent_url,
        "spa": str(cfg.spa_dir) if cfg.spa_dir else None,
    })


# ──────────────────────────────────────────────────────────────────────────────
# Application factory
# ──────────────────────────────────────────────────────────────────────────────

async def on_startup(app: web.Application) -> None:
    connector = aiohttp.TCPConnector(
        limit=100,
        limit_per_host=50,  # Allow more concurrent connections to the Agent
        enable_cleanup_closed=True,
        keepalive_timeout=30,  # Keep connections alive for reuse
    )
    # Use a real cookie jar: the link token is exchanged for a session cookie
    # on the first request, and subsequent requests use the session cookie.
    # The Agent's link tokens are single-use (nonce is revoked after first use),
    # so we MUST capture and replay the session cookie the Agent sets.
    jar = aiohttp.CookieJar(unsafe=True)  # unsafe=True allows IP addresses
    app[SESSION_KEY] = aiohttp.ClientSession(
        connector=connector,
        cookie_jar=jar,
        timeout=aiohttp.ClientTimeout(total=300, connect=10),  # Longer timeout for slow Agent responses
    )
    cfg: BrokerConfig = app[CFG_KEY]

    # Exchange the link token for a session cookie by making a GET request.
    # The Agent will validate the token, set session cookies, and revoke the
    # link token's nonce. All subsequent requests use the session cookie.
    # NOTE: /api/chat/slots is a "mixed internal path" that doesn't set cookies.
    # We use /api/models which is a regular auth-required endpoint that DOES
    # set session cookies (mc_token_* and mc_refresh_*).
    if cfg.agent_token:
        exchange_url = f"{cfg.agent_http_url.rstrip('/')}/api/models?token={cfg.agent_token}"
        try:
            # Rewrite Origin/Host headers to match Agent's expected origin
            from urllib.parse import urlparse as _urlparse
            _parsed = _urlparse(cfg.agent_http_url)
            agent_host = _parsed.netloc
            agent_origin = f"{_parsed.scheme}://{agent_host}"
            headers = {
                "Origin": agent_origin,
                "Referer": agent_origin + "/",
                "Host": agent_host,
            }
            async with app[SESSION_KEY].get(exchange_url, headers=headers) as resp:
                # The Agent sets mc_token_* and mc_refresh_* cookies on success
                cookie_count = sum(1 for _ in jar)
                logger.info(
                    "Token exchange: %s -> %s (session cookies: %d)",
                    exchange_url[:60] + "...", resp.status, cookie_count,
                )
                if resp.status != 200:
                    logger.warning("Token exchange returned %s - auth may fail", resp.status)
                elif cookie_count == 0:
                    logger.warning("No session cookies received - auth may fail")
        except Exception as exc:
            logger.warning("Token exchange failed: %s - auth may fail", exc)

    # Clear the link token from config - we now rely on session cookies
    # stored in the cookie jar. This prevents sending a revoked link token.
    cfg.agent_token = None

    logger.info(
        "Broker started — listening on http://%s:%d  agent=%s  spa=%s",
        cfg.host, cfg.port, cfg.agent_url,
        str(cfg.spa_dir) if cfg.spa_dir else "(none)",
    )


async def on_shutdown(app: web.Application) -> None:
    await app[SESSION_KEY].close()
    logger.info("Broker shut down")


def build_app(cfg: BrokerConfig) -> web.Application:
    app = web.Application()
    app[CFG_KEY] = cfg
    app[SESSION_KEY] = None  # filled in on_startup

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)

    # Routes — order matters: specific before catch-all
    app.router.add_get("/_broker/health", health_handler)
    app.router.add_get("/api/ws", ws_proxy_handler)            # main WS
    app.router.add_get("/api/ws/{tail:.*}", ws_proxy_handler)   # sub-paths
    app.router.add_route("*", "/api/{tail:.*}", http_proxy_handler)  # REST
    app.router.add_get("/{path:.*}", spa_handler)               # SPA catch-all

    return app


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bambu-Code Broker — Fase 0 POC WebSocket proxy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address (use 0.0.0.0 for external access)")
    p.add_argument("--port", type=int, default=8080,
                   help="Broker HTTP/WS port")
    p.add_argument("--agent-url", default="ws://localhost:5476",
                   help="Base URL of the Bambu-Code Agent gateway")
    p.add_argument("--agent-token", default="",
                   help="Session token to use when connecting to the Agent")
    p.add_argument("--spa", default="",
                   help="Path to the built SPA dist/ directory to serve")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quieten noisy aiohttp internals
    logging.getLogger("aiohttp").setLevel(logging.WARNING)

    cfg = BrokerConfig(
        host=args.host,
        port=args.port,
        agent_url=args.agent_url,
        agent_token=args.agent_token,
        spa_dir=args.spa,
        log_level=args.log_level,
    )

    app = build_app(cfg)

    print(f"""
+------------------------------------------------------+
|         Bambu-Code Broker -- Fase 0 POC              |
+------------------------------------------------------+
|  Dashboard: http://{cfg.host}:{cfg.port:<5}                  |
|  Agent:     {cfg.agent_url:<42}|
|  SPA:       {(str(cfg.spa_dir) if cfg.spa_dir else '(none configured)'):<42}|
+------------------------------------------------------+
""")

    web.run_app(
        app,
        host=cfg.host,
        port=cfg.port,
        print=lambda *_: None,   # suppress aiohttp's default banner
        access_log=None,          # use our own logger instead
    )


if __name__ == "__main__":
    main()

