# Bambu-Code Broker — Fase 0 POC

Proxy WebSocket bidirecional mínimo para validar a arquitetura distribuída do Bambu-Code.

## O que faz

```
Browser ←→ [ws_browser] Broker [ws_agent] ←→ Bambu-Code Agent
```

- Faz relay transparente de WebSocket (`/api/ws`) entre o browser e o Agent
- Faz proxy de todas as chamadas REST (`/api/*`) para o Agent
- Serve o SPA estático do Bambu-Code (opcional)
- **Sem autenticação de usuário** (Fase 0 — um único Agent alvo)

## Requisitos

- Python 3.11+
- Bambu-Code Agent rodando (ex: `start-kirocrew-opencode.cmd`)

## Instalação

```bash
cd broker
pip install -r requirements.txt
```

Para os testes:
```bash
pip install pytest pytest-asyncio aiohttp
```

## Uso

```bash
# Apenas proxy (sem SPA)
python bambu_broker.py --agent-url ws://localhost:5476

# Com SPA estático
python bambu_broker.py \
  --agent-url ws://localhost:5476 \
  --spa ../website/dist \
  --port 8080

# Com token do Agent (se o Agent exigir autenticação)
python bambu_broker.py \
  --agent-url ws://localhost:5476 \
  --agent-token SEU_TOKEN_AQUI \
  --spa ../website/dist
```

Acesse `http://localhost:8080` no browser.

## Opções

| Flag | Padrão | Descrição |
|---|---|---|
| `--host` | `127.0.0.1` | Endereço de bind (use `0.0.0.0` para acesso externo) |
| `--port` | `8080` | Porta HTTP/WS do Broker |
| `--agent-url` | `ws://localhost:5476` | URL base do Agent |
| `--agent-token` | `""` | Token de sessão do Agent |
| `--spa` | `""` | Caminho para o dist/ do SPA |
| `--log-level` | `INFO` | Nível de log |

## Testes

```bash
cd broker
pytest tests/ -v
```

Os testes cobrem:
- `BrokerConfig`: URL transformations, defaults
- Health endpoint
- SPA serving: index.html, assets, fallback, path traversal protection
- HTTP proxy: forwarding, 502 on agent down, cookie forwarding, hop-by-hop stripping
- WS proxy: graceful close when Agent unreachable
- App lifecycle: session create/cleanup

## Critério de sucesso (Fase 0)

- [ ] `pytest tests/ -v` passa com 100%
- [ ] Abrir `http://localhost:8080` com Broker + Agent rodando mostra o Bambu-Code
- [ ] Enviar uma mensagem de chat no browser funciona (streaming via Broker → Agent)
- [ ] Fechar o browser e reconectar mantém a sessão no Agent

## Próximos passos (Fase 1)

1. Adicionar sistema de accounts (email/senha + JWT)
2. Registry de Agents (agent_id, pareamento BAMBU-XXXX)
3. Múltiplos usuários → múltiplos Agents
4. Deploy VPS (Nginx + Certbot + systemd)
