"""Multi-backend ACP runtime pool.

Maintains one AcpRuntime per backend identifier, allowing the routing
pipeline to hold both a kiro-cli runtime and an opencode runtime
simultaneously without interference.

Thread-safety: all mutations are protected by asyncio.Lock. ONNX/PyTorch
inference (in NvidiaComplexityRouter) is not owned here — this module is
pure ACP process management.

Design invariant: at most one runtime per backend string. A second call to
get_or_create() for the same backend returns the existing runtime without
spawning a new process.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kiro_crew.acp.runtime import AcpRuntime

logger = logging.getLogger(__name__)


class BackendPool:
    """Manages a set of AcpRuntime processes, one per backend identifier.

    Usage::

        pool = BackendPool()
        rt = await pool.get_or_create(
            "opencode",
            work_dir="/tmp/sessions",
            mcp_gateway_overlay=overlay_dir,
            sandbox_mode="off",
            agent="kirocrew",
        )
        handle = await rt.create_session(...)
        ...
        await pool.kill_all()
    """

    def __init__(self) -> None:
        self._runtimes: dict[str, "AcpRuntime"] = {}
        self._lock = asyncio.Lock()

    async def get_or_create(
        self,
        backend: str,
        *,
        work_dir: str,
        mcp_gateway_overlay: str | None = None,
        sandbox_mode: str = "auto",
        agent: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> "AcpRuntime":
        """Return an initialized runtime for *backend*, spawning one if needed.

        The lock guarantees exactly one spawn per backend even under concurrent
        coroutines — a second awaiter that arrives while the first is inside
        ``spawn()`` will wait, then reuse the runtime created by the first.

        Raises ``AcpRuntimeError`` when the backend binary cannot be found or
        the ACP handshake fails. The caller is responsible for retrying or
        surfacing the error.
        """
        async with self._lock:
            existing = self._runtimes.get(backend)
            if existing is not None and existing.is_responsive():
                return existing

            # Import here to keep the module importable even if the ACP
            # runtime import chain has not settled yet (e.g. during unit tests
            # that mock the runtime).
            from kiro_crew.acp.runtime import AcpRuntime

            rt = AcpRuntime(
                acp_backend=backend,
                work_dir=work_dir,
                mcp_gateway_overlay=mcp_gateway_overlay,
                sandbox_mode=sandbox_mode,
                agent=agent,
                extra_env=extra_env,
            )
            await rt.spawn()
            self._runtimes[backend] = rt
            logger.info("BackendPool: spawned runtime for backend=%r (PID %s)", backend, rt.pid)
            return rt

    def get(self, backend: str) -> "AcpRuntime | None":
        """Return the runtime for *backend* if it exists and is responsive."""
        rt = self._runtimes.get(backend)
        if rt is not None and rt.is_responsive():
            return rt
        return None

    def backends(self) -> list[str]:
        """Return the list of backend identifiers currently in the pool."""
        return list(self._runtimes.keys())

    async def kill(self, backend: str) -> None:
        """Kill and remove the runtime for *backend*. No-op if not present."""
        async with self._lock:
            rt = self._runtimes.pop(backend, None)
            if rt is not None:
                try:
                    await rt.kill()
                    logger.info("BackendPool: killed runtime for backend=%r", backend)
                except Exception:
                    logger.warning("BackendPool: error killing backend=%r", backend, exc_info=True)

    async def kill_all(self) -> None:
        """Kill and clear all runtimes in the pool."""
        async with self._lock:
            backends = list(self._runtimes.keys())
            for backend in backends:
                rt = self._runtimes.pop(backend)
                try:
                    await rt.kill()
                    logger.info("BackendPool: killed runtime for backend=%r", backend)
                except Exception:
                    logger.warning("BackendPool: error killing backend=%r", backend, exc_info=True)

    def __len__(self) -> int:
        return len(self._runtimes)

    def __repr__(self) -> str:
        return f"BackendPool(backends={list(self._runtimes.keys())})"
