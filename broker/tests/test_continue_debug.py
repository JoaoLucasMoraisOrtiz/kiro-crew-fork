"""
Debug tests para identificar por que POST /continue retorna 403.

Estratégia:
1. Testar diretamente contra o Agent (porta 3500) para confirmar comportamento real
2. Simular exatamente o que o Broker faz e ver qual combinação de headers funciona
3. Isolar a causa raiz do 403
"""
import os
import json
import asyncio
import aiohttp
import pytest

AGENT_URL = "http://localhost:3500"
BROKER_URL = "http://127.0.0.1:8090"
KIRO_HOME = os.path.expanduser(r"~\.kiro\crew-bambu-code")


async def get_token() -> str:
    """Obtém token local do Agent."""
    secret_path = os.path.join(KIRO_HOME, ".local_secret")
    with open(secret_path) as f:
        secret = f.read().strip()
    async with aiohttp.ClientSession() as s:
        async with s.get(
            f"{AGENT_URL}/api/token/local",
            headers={"X-Local-Secret": secret},
        ) as r:
            data = await r.json()
            return data["token"]


async def get_first_slot(token: str) -> str:
    """Retorna a key do primeiro slot disponível."""
    async with aiohttp.ClientSession() as s:
        async with s.get(
            f"{AGENT_URL}/api/chat/slots?token={token}",
        ) as r:
            slots = await r.json()
            assert slots, "Nenhum slot disponível"
            return slots[0]["key"]


# ─── Testes diretos no Agent ──────────────────────────────────────────────────

class TestDirectAgent:
    """Confirma o comportamento do Agent direto — baseline."""

    @pytest.mark.asyncio
    async def test_get_tags_with_token(self):
        token = await get_token()
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{AGENT_URL}/api/chat/tags?token={token}",
                headers={"Origin": AGENT_URL, "Host": "localhost:3500"},
            ) as r:
                assert r.status == 200, f"Esperado 200, got {r.status}: {await r.text()}"

    @pytest.mark.asyncio
    async def test_post_continue_direct_with_token(self):
        """POST /continue direto no Agent com token na query."""
        token = await get_token()
        slot = await get_first_slot(token)

        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={
                    "Origin": AGENT_URL,
                    "Host": "localhost:3500",
                    "Content-Type": "application/json",
                },
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"\nStatus direto: {r.status}")
                print(f"Body: {body[:200]}")
                # Aceita 200, 409 (slot running), 503 (kiro not ready) - qualquer coisa exceto 403
                assert r.status != 403, f"403 Forbidden inesperado: {body}"

    @pytest.mark.asyncio
    async def test_post_continue_direct_no_origin(self):
        """POST /continue sem Origin header - deve funcionar pois é loopback sem Origin."""
        token = await get_token()
        slot = await get_first_slot(token)

        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={"Content-Type": "application/json"},
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"\nStatus sem Origin: {r.status}")
                print(f"Body: {body[:200]}")
                assert r.status != 403, f"403 sem Origin: {body}"

    @pytest.mark.asyncio
    async def test_post_continue_with_wrong_origin(self):
        """POST /continue com Origin errado - deve dar 403."""
        token = await get_token()
        slot = await get_first_slot(token)

        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={
                    "Origin": "http://localhost:8090",  # origem errada
                    "Content-Type": "application/json",
                },
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"\nStatus com Origin errado: {r.status}")
                print(f"Body: {body[:200]}")
                # Com origin errado esperamos 403
                assert r.status == 403, f"Esperado 403 com Origin errado, got {r.status}"


# ─── Testes simulando o Broker ────────────────────────────────────────────────

class TestBrokerSimulation:
    """Simula exatamente o que o Broker faz para isolar o problema."""

    @pytest.mark.asyncio
    async def test_broker_simulation_with_host_origin(self):
        """Simula o Broker: Origin=Agent, Host=Agent, token na query."""
        token = await get_token()
        slot = await get_first_slot(token)

        # CookieJar como o Broker usa
        jar = aiohttp.CookieJar(unsafe=True)
        async with aiohttp.ClientSession(cookie_jar=jar) as s:
            # Pré-auth (seed) como o Broker faz
            async with s.get(f"{AGENT_URL}/api/health?token={token}") as seed:
                print(f"\nSeed status: {seed.status}, cookies: {len(jar._cookies)}")

            # POST /continue com headers exatos do Broker
            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={
                    "Origin": AGENT_URL,
                    "Host": "localhost:3500",
                    "Referer": f"{AGENT_URL}/",
                    "Content-Type": "application/json",
                    # NÃO passa Cookie - deixa o jar gerenciar
                },
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"Status simulado: {r.status}")
                print(f"Body: {body[:300]}")
                assert r.status != 403, f"403 na simulação do Broker: {body}"

    @pytest.mark.asyncio
    async def test_broker_simulation_seed_with_chat_slots(self):
        """Seed com /api/chat/slots para obter cookie de sessão mais completo."""
        token = await get_token()
        slot = await get_first_slot(token)

        jar = aiohttp.CookieJar(unsafe=True)
        async with aiohttp.ClientSession(cookie_jar=jar) as s:
            # Seed com endpoint que retorna cookies de sessão
            async with s.get(
                f"{AGENT_URL}/api/chat/slots?token={token}",
                headers={"Origin": AGENT_URL, "Host": "localhost:3500"},
            ) as seed:
                print(f"\nSeed /api/chat/slots: {seed.status}")
                # Inspeciona cookies recebidos
                for cookie in jar:
                    print(f"  Cookie: {cookie.key} = {str(cookie.value)[:30]}")

            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={
                    "Origin": AGENT_URL,
                    "Host": "localhost:3500",
                    "Content-Type": "application/json",
                },
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"Status após seed slots: {r.status}")
                print(f"Body: {body[:300]}")
                assert r.status != 403, f"403 após seed /api/chat/slots: {body}"


# ─── Teste via Broker real ────────────────────────────────────────────────────

class TestViaBroker:
    """Testa via o Broker rodando em 8090."""

    @pytest.mark.asyncio
    async def test_get_tags_via_broker(self):
        """GET /api/chat/tags via Broker deve retornar 200."""
        token = await get_token()
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{BROKER_URL}/api/chat/tags?token={token}",
            ) as r:
                assert r.status == 200, f"GET tags via Broker: {r.status}: {await r.text()}"

    @pytest.mark.asyncio
    async def test_post_continue_via_broker(self):
        """POST /continue via Broker - o teste que está falhando."""
        token = await get_token()
        slot = await get_first_slot(token)

        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{BROKER_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={"Content-Type": "application/json"},
                data=json.dumps({}),
            ) as r:
                body = await r.text()
                print(f"\nStatus via Broker: {r.status}")
                print(f"Body: {body[:300]}")
                assert r.status != 403, f"403 via Broker: {body}"

    @pytest.mark.asyncio
    async def test_what_broker_actually_sends(self):
        """Usa httpbin/echo para ver exatamente o que o Broker envia ao Agent."""
        # Não temos httpbin, mas podemos inspecionar comparando comportamentos
        token = await get_token()
        slot = await get_first_slot(token)

        # Primeiro via Agent direto - deve funcionar
        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{AGENT_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={"Origin": AGENT_URL, "Host": "localhost:3500", "Content-Type": "application/json"},
                data="{}",
            ) as r:
                direct_status = r.status
                direct_body = await r.text()

        # Agora via Broker
        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{BROKER_URL}/api/chat/slots/{slot}/continue?token={token}",
                headers={"Content-Type": "application/json"},
                data="{}",
            ) as r:
                broker_status = r.status
                broker_body = await r.text()

        print(f"\nDireto: {direct_status} | Via Broker: {broker_status}")
        print(f"Direto body: {direct_body[:200]}")
        print(f"Broker body: {broker_body[:200]}")

        assert direct_status != 403, f"Direto 403: {direct_body}"
        assert broker_status == direct_status, (
            f"Broker ({broker_status}) difere do Agent direto ({direct_status})\n"
            f"Broker body: {broker_body}"
        )
