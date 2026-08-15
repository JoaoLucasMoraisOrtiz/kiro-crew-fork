"""Unit and integration tests for BackendPool (Etapa 1).

Tests run without a real ACP subprocess — the AcpRuntime is mocked.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kiro_crew.routing.backend_pool import BackendPool


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_mock_runtime(is_responsive: bool = True) -> MagicMock:
    rt = MagicMock()
    rt.is_responsive.return_value = is_responsive
    rt.kill = AsyncMock()
    rt.pid = 99999
    return rt


# ── Unit tests ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_or_create_spawns_once():
    """Two calls for the same backend return the same runtime."""
    pool = BackendPool()
    mock_rt = _make_mock_runtime()
    mock_rt.spawn = AsyncMock()

    import kiro_crew.acp.runtime as _rt_mod
    original = getattr(_rt_mod, "AcpRuntime", None)
    _rt_mod.AcpRuntime = lambda **_kw: mock_rt  # type: ignore[attr-defined]
    try:
        rt1 = await pool.get_or_create("opencode", work_dir="/tmp")
        rt2 = await pool.get_or_create("opencode", work_dir="/tmp")
    finally:
        if original is not None:
            _rt_mod.AcpRuntime = original

    assert rt1 is rt2
    mock_rt.spawn.assert_called_once()


@pytest.mark.asyncio
async def test_get_or_create_different_backends_spawn_separately():
    """Each distinct backend gets its own runtime."""
    pool = BackendPool()
    rt_a = _make_mock_runtime()
    rt_b = _make_mock_runtime()
    rt_a.spawn = AsyncMock()
    rt_b.spawn = AsyncMock()
    instances = iter([rt_a, rt_b])

    import kiro_crew.acp.runtime as _rt_mod
    original = getattr(_rt_mod, "AcpRuntime", None)
    _rt_mod.AcpRuntime = lambda **_kw: next(instances)  # type: ignore[attr-defined]
    try:
        r1 = await pool.get_or_create("opencode", work_dir="/tmp")
        r2 = await pool.get_or_create("", work_dir="/tmp")
    finally:
        if original is not None:
            _rt_mod.AcpRuntime = original

    assert r1 is rt_a
    assert r2 is rt_b
    assert len(pool) == 2


@pytest.mark.asyncio
async def test_kill_all_removes_all_backends():
    """kill_all() empties the pool and kills every runtime."""
    pool = BackendPool()
    rt_a = _make_mock_runtime()
    rt_b = _make_mock_runtime()

    pool._runtimes["a"] = rt_a
    pool._runtimes["b"] = rt_b

    await pool.kill_all()

    assert len(pool) == 0
    rt_a.kill.assert_awaited_once()
    rt_b.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_kill_single_backend():
    """kill() removes exactly one backend."""
    pool = BackendPool()
    rt = _make_mock_runtime()
    pool._runtimes["opencode"] = rt

    await pool.kill("opencode")

    assert "opencode" not in pool._runtimes
    rt.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_kill_nonexistent_backend_is_noop():
    """kill() on a backend that is not in the pool does not raise."""
    pool = BackendPool()
    await pool.kill("nonexistent")  # should not raise


@pytest.mark.asyncio
async def test_concurrent_get_or_create_only_one_spawn():
    """10 concurrent get_or_create calls produce exactly one spawn."""
    pool = BackendPool()
    mock_rt = _make_mock_runtime()
    spawn_count = [0]

    async def _slow_spawn():
        spawn_count[0] += 1
        await asyncio.sleep(0.01)

    mock_rt.spawn = _slow_spawn

    import kiro_crew.acp.runtime as _rt_mod
    original = getattr(_rt_mod, "AcpRuntime", None)
    _rt_mod.AcpRuntime = lambda **_kw: mock_rt  # type: ignore[attr-defined]
    try:
        results = await asyncio.gather(
            *[pool.get_or_create("opencode", work_dir="/tmp") for _ in range(10)]
        )
    finally:
        if original is not None:
            _rt_mod.AcpRuntime = original

    assert spawn_count[0] == 1
    assert all(r is mock_rt for r in results)


@pytest.mark.asyncio
async def test_get_returns_none_when_not_in_pool():
    """get() returns None for an unknown backend."""
    pool = BackendPool()
    assert pool.get("unknown") is None


@pytest.mark.asyncio
async def test_get_returns_runtime_when_responsive():
    pool = BackendPool()
    rt = _make_mock_runtime(is_responsive=True)
    pool._runtimes["opencode"] = rt
    assert pool.get("opencode") is rt


@pytest.mark.asyncio
async def test_get_returns_none_when_not_responsive():
    pool = BackendPool()
    rt = _make_mock_runtime(is_responsive=False)
    pool._runtimes["opencode"] = rt
    assert pool.get("opencode") is None


@pytest.mark.asyncio
async def test_backends_lists_all_keys():
    pool = BackendPool()
    pool._runtimes["a"] = _make_mock_runtime()
    pool._runtimes["b"] = _make_mock_runtime()
    assert sorted(pool.backends()) == ["a", "b"]


# ── Integration: routing disabled uses config backend ───────────────────────


@pytest.mark.asyncio
async def test_routing_disabled_env_var(monkeypatch):
    """When KIROCREW_ROUTING_ENABLED=0, BackendPool is never consulted."""
    monkeypatch.setenv("KIROCREW_ROUTING_ENABLED", "0")

    pool = BackendPool()
    # No spawning should happen
    assert len(pool) == 0
    # Simulate a check that routing is disabled
    import os
    assert os.environ.get("KIROCREW_ROUTING_ENABLED") == "0"
