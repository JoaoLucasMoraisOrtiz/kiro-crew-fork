# Bambu-Code: Arquitetura de Produto Distribuído

**Versão:** 2.1 — 17/08/2026  
**Status:** Proposta de Arquitetura (validada linha a linha contra o código-fonte)

---

## Visão geral do produto desejado

O objetivo é um produto onde:
- O usuário instala um software silencioso ("Agent") no seu próprio computador
- O código-fonte do usuário **nunca sai do computador dele**
- O usuário acessa a interface de chat por um site público que você hospeda

```
┌─── Computador do usuário ───────────────────────────────────────┐
│  Bambu-Code Agent (processo local, sem janela)                  │
│    ├── acessa o código/repositório local                        │
│    ├── executa o modelo via opencode/LiteLLM                    │
│    └── abre túnel WebSocket (saída) → VPS                       │
└─────────────────────────────────────────────────────────────────┘
                              │ TLS WebSocket (saída, sem porta aberta)
                              ▼
┌─── VPS (Bambu Hightech) ────────────────────────────────────────┐
│  Broker                                                         │
│    ├── serve bambu-code.com.br (SPA React)                      │
│    ├── /api/ws → relay para o Agent do usuário                  │
│    └── registry: user_id → agent_ws_connection                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                     Browser do usuário
                  (acessa bambu-code.com.br)
```

**Propriedade de segurança fundamental:** O Agent abre a conexão de **saída** para a VPS. O computador do usuário não precisa ter nenhuma porta aberta. O provedor de internet do usuário não consegue bloquear porque é uma conexão WebSocket de saída comum (porta 443/TLS).

---

## Análise do código existente: o que facilita e o que complica

### O que facilita muito

**1. O WebSocket do frontend já usa `location.host`**

```javascript
// website/src/hooks/useWebSocket.ts linha 484
const ws = new WebSocket(`${proto}//${location.host}/api/ws`)
```

Isso significa que se o SPA for servido de `bambu-code.com.br`, o WebSocket automaticamente vai para `wss://bambu-code.com.br/api/ws`. **Não há hardcoding de localhost no frontend.** A adaptação é muito menor do que o esperado.

**2. O protocolo de chat já é baseado em eventos assíncronos**

O gateway usa um modelo de eventos via WebSocket onde todos os updates (streaming, aprovações, subagentes) são push events. Isso é compatível com um relay intermediário.

**3. A API REST também usa o host atual**

Todas as chamadas `fetch('/api/chat', ...)` usam caminhos relativos, então também funcionarão automaticamente quando o SPA for servido da VPS.

### O que complica

**1. O gateway é stateful**

O gateway atual armazena o estado das sessões, memória, workers de embeddings e conexões ACP **em memória de processo**. Para fazer relay, o Broker na VPS precisaria ou (a) ser um proxy puro que repassa tudo para o gateway do Agent, ou (b) se tornar o gateway principal — o que seria um redesign.

**Solução:** O Broker VPS é um **proxy puro**. Ele não processa mensagens, só as repassa. O gateway completo continua rodando no computador do usuário (o Agent).

**2. Autenticação dupla**

Hoje existe um único token JWT que autentica o browser com o gateway. No produto distribuído, haverá dois nós de autenticação:
- Browser → VPS: autenticação de usuário (email/senha da conta Bambu-Code)
- VPS → Agent: autenticação de Agent (token de pareamento)

**3. O frontend assume `location.host` como o backend**

Funciona para a VPS servir o SPA + ser o proxy, mas complica se você quiser separar o CDN do backend mais tarde.

---

## Componentes a construir

### Componente 1: VPS Broker (novo, ~800 linhas)

O Broker é o coração do produto. Ele faz três coisas:

**1a. Serve o SPA React**
Copia o `website/dist/` para o Broker e o serve como arquivos estáticos. O SPA já funciona com qualquer host, então isso é trivial.

**1b. Agent Registry**
Mantém um mapa de conexões WebSocket ativas dos Agents:
```python
registry = {
    "user_abc123": AgentConnection(
        ws=<WebSocket>,          # conexão persistente do Agent
        agent_id="uuid-xxx",     # identificador único do Agent
        connected_at=timestamp,
        last_ping=timestamp,
    )
}
```
No MVP, o registry é in-memory (dict Python). Para escala, vai para Redis.

**1c. Message Relay**
Quando um browser manda uma mensagem:
```
Browser → POST /api/chat (JWT do usuário)
Broker: valida JWT → encontra Agent do usuário → relay via WebSocket
Agent: processa → responde com streaming
Broker: relay de volta para o WebSocket do browser
```

O protocolo interno de relay é um wrapper mínimo sobre o protocolo existente:
```json
{
  "relay_version": 1,
  "user_id": "abc123",
  "payload": { /* JSON exato que o gateway atual recebe/envia */ }
}
```
O `payload` é passado sem modificação para o Agent, que o processa como se o browser tivesse se conectado diretamente.

**1d. Autenticação de usuário**
O Broker precisa de um sistema de contas simples:
```python
# banco.db
users = {
    "user_abc123": {
        "email": "joao@empresa.com",
        "password_hash": "...",
        "agent_id": "uuid-xxx",
        "created_at": timestamp
    }
}
```
Para o MVP: email/senha com bcrypt. Para produção: OAuth Google/GitHub.

**Implementação sugerida:** aiohttp + SQLite (MVP) → PostgreSQL (escala)

---

### Componente 2: Agent (gateway adaptado)

O Agent é o gateway atual com duas adições:

**2a. Módulo de túnel de saída**
Um worker assíncrono que, ao iniciar o gateway, abre uma conexão WebSocket persistente para a VPS:

```python
# src/kiro_crew/tunnel/agent_tunnel.py (arquivo novo — NÃO usar src/kiro_crew/cloud/,
# que já existe e é o subsistema de launch na AWS: ec2.py, ssm.py, wizard.py)
async def run_tunnel(agent_id: str, agent_jwt: str, broker_url: str):
    """Mantém um WebSocket persistente para o Broker."""
    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    f"{broker_url}/agent-tunnel",
                    headers={"X-Agent-ID": agent_id, "Authorization": f"Bearer {agent_jwt}"}
                ) as ws:
                    logger.info("Agent tunnel connected to %s", broker_url)
                    async for msg in ws:
                        # msg.data é o JSON que o Broker quer repassar
                        await handle_broker_message(msg.data)
        except Exception as e:
            logger.warning("Tunnel disconnected: %s, retrying in %ds", e, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)  # max 60s entre tentativas
```

**2b. Identificador persistente**
O `agent_id` é gerado na primeira inicialização e persistido em `KIROCREW_HOME/agent_id`:
```python
agent_id_path = Path(os.environ["KIROCREW_HOME"]) / "agent_id"
if not agent_id_path.exists():
    agent_id_path.write_text(str(uuid.uuid4()))
agent_id = agent_id_path.read_text().strip()
```

**2c. Configuração do modo "produto"**
Uma variável de ambiente ou entrada no `config.json` ativa o modo cloud:
```json
{
  "cloud": {
    "enabled": true,
    "broker_url": "wss://api.bambu-code.com.br",
    "agent_jwt": "eyJ..."
  }
}
```

**Importante:** O Agent continua servindo o dashboard local em `localhost:5476` (porta padrão, `config/loader.py: _DEFAULT_PORT = 5476`, sobrescrevível via `KIROCREW_PORT`) mesmo no modo cloud. O usuário pode acessar ambos.

---

### Componente 3: Adaptação do frontend

**O que muda no SPA é menor do que parece:**

**3a. Tela de login/conta (novo)**
Hoje o SPA assume que o usuário já está autenticado (o token é gerado automaticamente pelo gateway). No produto, precisa de uma tela de login com email/senha.

**3b. Indicador de status do Agent**
Um badge simples na sidebar: "🟢 Agent conectado" / "🔴 Agent offline".

**3c. Tela de pareamento (novo)**
Quando o Agent não está pareado, exibir um guia para o usuário:
1. Baixar e instalar o Agent
2. Abrir o Agent (ele exibe o código BAMBU-XXXX)
3. Digitar o código no campo de pareamento do site

**3d. O que NÃO muda:**
- Toda a lógica de chat (useWebSocket, chat_runner)
- Todos os componentes de UI
- O streaming de respostas
- As aprovações de ferramentas
- O sistema de sessões e artefatos

---

### Componente 4: Sistema de pareamento

O pareamento é o momento em que um Agent (instalado no computador do usuário) fica vinculado à conta do usuário no site.

**Fluxo:**
```
1. Usuário cria conta em bambu-code.com.br (email + senha)

2. Usuário baixa e executa o instalador do Bambu-Code Agent
   → Agent gera agent_id (UUID) e agent_secret (32 bytes aleatórios)
   → Agent armazena em ~/.kiro/crew/ (KIROCREW_HOME padrão, config/paths.py)

3. Agent exibe na tela (ou na bandeja do sistema):
   Código de pareamento: BAMBU-A3F7

4. Usuário digita o código no site

5. Site chama: POST /api/pair { "code": "BAMBU-A3F7" }
   → Broker encontra o Agent com aquele código no registry
   → Broker gera um agent_jwt assinado com a chave privada do servidor
   → Broker envia o agent_jwt para o Agent via WebSocket
   → Agent armazena o agent_jwt em config.json
   → Broker associa agent_id ↔ user_id no banco

6. Pareamento completo. O Agent passa a usar agent_jwt em todas as reconexões.
```

**O código de pareamento é temporário** (expiração de 10 minutos) e de uso único.

---

## Fluxo de dados completo: uma mensagem de chat

```
[1] Usuário digita "Analise meu código Python" no site (bambu-code.com.br)

[2] Browser → WebSocket message para wss://bambu-code.com.br/api/ws
    Payload: { type: "chat_message", slot: "...", content: "..." }
    Auth: cookie de sessão do usuário

[3] Broker VPS:
    ├── valida o cookie de sessão → extrai user_id
    ├── consulta registry → encontra WebSocket do Agent para user_id
    └── relay do payload EXATO para o Agent via WebSocket do Agent

[4] Agent (no computador do usuário):
    ├── recebe o payload como se viesse do browser diretamente
    ├── passa para o chat_runner.py (lógica existente sem modificação)
    ├── chat_runner chama opencode/LiteLLM local
    ├── opencode processa (pode ler arquivos locais do usuário)
    └── streaming de resposta: emite eventos delta a cada token

[5] Agent → Broker VPS:
    Payload: { type: "chat_delta", slot: "...", delta: "texto..." }

[6] Broker VPS → Browser do usuário:
    Relay do delta para o WebSocket do browser

[7] Browser renderiza o texto em streaming (mesmo comportamento atual)
```

**Latência adicionada:** apenas a ida-e-volta VPS ↔ Agent (tipicamente <20ms em conexão doméstica). Imperceptível para o usuário.

---

## Gaps e riscos detalhados

### Gap 1: Protocolo de relay vs. protocolo atual

**Problema:** O gateway atual espera que o browser se conecte diretamente via `/api/ws`. No modelo do Broker, o "browser" que se conecta ao Agent é o próprio Broker. O Agent não sabe que está recebendo mensagens relayadas.

**Solução:** O Broker estabelece uma conexão WebSocket com o Agent exatamente como se fosse um browser. O Agent trata o Broker como um cliente normal. O Broker então faz bridge entre a conexão do browser real e essa conexão "browser simulado".

Isso cria um **proxy WebSocket duplo:**
```
Browser ←→ [ws_browser] Broker [ws_agent] ←→ Agent
```

Essa arquitetura é bem estabelecida e existem libs Python para isso (`aiohttp` suporta nativamante).

**Implicação:** Sessões abertas no browser e no Agent são 1:1. Se o browser fechar, a sessão no Agent precisa ser preservada (o Agent já faz isso com sessões em background).

---

### Gap 2: Múltiplos browsers simultâneos

**Problema:** Se o usuário abrir o site em dois browsers ao mesmo tempo (ex: casa e trabalho), ambos precisam receber os mesmos eventos do Agent.

**Solução MVP:** Não permitir. O segundo browser recebe um aviso: "Você já está conectado em outro dispositivo. Desconectar?"

**Solução completa:** O Broker mantém um set de conexões browser por usuário e faz broadcast para todas:
```python
browser_connections = defaultdict(set)
browser_connections["user_abc"].add(ws_browser_1)
browser_connections["user_abc"].add(ws_browser_2)
# Em cada relay:
for ws in browser_connections[user_id]:
    await ws.send_json(payload)
```

---

### Gap 3: Histórico de sessões

**Problema:** O histórico de chat fica em `KIROCREW_HOME` no computador do usuário. Se o usuário mudar de computador ou reinstalar o OS, perde tudo.

**Solução MVP:** Não sincronizar — o usuário é responsável por fazer backup do `KIROCREW_HOME`.

**Solução Fase 2:** Após cada sessão concluída, o Agent encripta o histórico com uma chave derivada da senha do usuário (PBKDF2) e envia para `/api/sync/history` na VPS. A VPS armazena o blob encriptado. O usuário pode baixar em outro dispositivo, descriptografar localmente.

**Nota:** A VPS nunca vê o conteúdo das conversas -- só o blob encriptado.

---

### Gap 4: Agent offline

**Problema:** Se o computador do usuário estiver desligado ou sem internet, o chat fica indisponível.

**Comportamento atual do gateway:** O gateway processa as sessões localmente. Sem o Agent, não há processamento.

**Solução para o produto:** O Broker detecta que o Agent está offline (WebSocket fechado) e exibe no frontend: "Seu Bambu-Code Agent está offline. Inicie o Agent para continuar."

**Opção futura:** Oferecer um "modo nuvem" opcional onde o processamento fica na VPS (usando modelos da VPS, sem acesso ao código local). O usuário pode escolher: privacidade total (Agent local) vs. disponibilidade total (processamento na nuvem).

---

### Gap 5: Segurança do canal VPS → Agent

**Ameaça:** Se a VPS for comprometida, um atacante poderia enviar comandos ao Agent como se fosse o usuário legítimo.

**Mitigações necessárias:**
1. **Autenticação mútua:** O agent_jwt é assinado com a chave privada da VPS. O Agent valida a assinatura antes de processar qualquer mensagem.
2. **Assinatura de mensagens (opcional):** Cada mensagem inclui um HMAC assinado com o `agent_secret` do usuário (que a VPS nunca conhece). O Agent rejeita mensagens sem HMAC válido. Isso garante que mesmo se a VPS for comprometida, o atacante não consegue se passar pelo usuário.
3. **Allowlist de operações:** O Agent só executa operações dentro do projeto do usuário. Operações de sistema operacional (`rm -rf /`) são bloqueadas pelo sistema de segurança existente.
4. **TLS obrigatório:** Todo o tráfego VPS ↔ Agent usa TLS 1.3.

---

### Gap 6: Distribuição e instalação do Agent

**Problema:** Como o usuário instala o Agent de forma simples e segura?

**Soluções por plataforma:**

**Windows:**
- Installer `.msi` gerado com PyInstaller + Inno Setup
- O installer registra o Agent para iniciar com o Windows (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run`)
- Ícone na bandeja do sistema (System Tray) para o usuário ver que está rodando

**macOS:**
- App bundle `.dmg` com LaunchAgent plist para auto-start
- Ícone na barra de menus

**Linux:**
- Script de instalação que cria um serviço systemd do usuário

**Complexidade:** O empacotamento com PyInstaller para o gateway atual (que tem ~40k linhas de Python + dependências como llama_cpp com binários nativos) pode ser desafiador. Alternativa: distribuir como um executável Python zip ou usar Docker Desktop (mais fácil de distribuir, mas mais pesado).

---

### Gap 7: Modelo de negócio e controle de acesso

**Problema:** Como controlar quem pode usar o produto, limitar uso e cobrar?

**O Broker já é o ponto de controle natural:**
- Limite de mensagens por mês por plano
- Rate limiting por usuário
- Suspensão de conta sem precisar mexer no Agent
- Logs de auditoria (sem conteúdo de conversas — só metadata: quando, quantas mensagens)

**Implementação:** Uma tabela `plans` e `usage` no banco do Broker.

---

## Roadmap de implementação (revisado)

### Fase 0 — Prova de conceito (1 semana)

Antes de qualquer empacotamento, validar a arquitetura básica:

1. Criar um Broker mínimo (~100 linhas): serve o SPA e faz proxy de WebSocket para um Agent local
2. Configurar o Agent para se conectar ao Broker em vez de servir diretamente
3. Testar: abrir o SPA via Broker, enviar uma mensagem, verificar que o Agent processa

**Critério de sucesso:** Chat funcionando via Broker em localhost, sem modificar o frontend.

---

### Fase 1 — MVP funcional (3-4 semanas)

1. **Broker com autenticação** (1 semana)
   - Login email/senha
   - JWT para browser
   - Registry de Agents

2. **Agent com túnel** (1 semana)
   - Módulo `agent_tunnel.py` no gateway
   - Config `cloud.enabled` / `cloud.broker_url`
   - Reconexão automática

3. **Sistema de pareamento** (3-4 dias)
   - Código BAMBU-XXXX gerado pelo Agent
   - Endpoint de pareamento no Broker
   - UI básica no frontend (tela de login + indicador de status)

4. **Deploy na VPS** (2-3 dias)
   - Nginx como reverse proxy
   - Certbot para TLS
   - Processo Broker como systemd service

**Resultado:** Usuário instala o Agent manualmente (executando o script Python), faz o pareamento, acessa o chat pelo site.

---

### Fase 2 — Produto polido (3-4 semanas adicionais)

1. Empacotamento do Agent como `.exe` / `.app`
2. Auto-start no OS
3. Ícone na bandeja do sistema
4. Sincronização encriptada de histórico
5. Indicadores visuais de status no frontend
6. Múltiplos Agents por usuário

---

### Fase 3 — Escala

1. Redis para o registry
2. Múltiplas instâncias do Broker (com sticky sessions por user_id no load balancer)
3. Observabilidade (Prometheus/Grafana)
4. CDN para os assets estáticos do SPA

---

## Stack técnica recomendada

| Componente | Tecnologia | Justificativa |
|---|---|---|
| Broker VPS | Python 3.11 + aiohttp | Mesmo runtime do gateway, sem aprender nada novo |
| Banco de dados (MVP) | SQLite | Sem serviços externos, simples de fazer backup |
| Banco de dados (produção) | PostgreSQL | Necessário para múltiplas instâncias do Broker |
| Cache / registry (escala) | Redis | Registry de conexões WebSocket ativas |
| Agent local | Gateway atual + módulo de túnel | Zero reescrita da lógica de chat |
| Empacotamento | PyInstaller | Produz executável standalone |
| Frontend | SPA React existente + telas de login/pareamento | Modificação mínima |
| TLS | Certbot/Let's Encrypt | Gratuito, renovação automática |
| Proxy HTTP | Nginx | Reverse proxy, terminação TLS |
| Auth inicial | JWT (bcrypt + HS256) | Simples, sem dependência externa |
| Auth futuro | OAuth 2.0 (Google/GitHub) | UX melhor para o usuário |

---

## Decisões de arquitetura a tomar antes de começar

**Decisão 1: Proxy puro vs. gateway proxy**

Opção A (recomendada): O Broker é um **proxy puro** — repassa mensagens sem processá-las. O Agent local roda o gateway completo.

Opção B: O Broker roda o gateway e o Agent é apenas um executor de ferramentas (lê arquivos, executa código). As sessões ficam na VPS.

**Análise:**
- Opção A: código local fica local (privacidade garantida), mas o Agent precisa estar online
- Opção B: sessões ficam na VPS (histórico sempre disponível), mas o código do usuário passa pela VPS para o modelo

Para o Bambu-Code a Opção A é a correta — a premissa do produto é privacidade do código.

**Decisão 2: Um Agent por usuário ou múltiplos**

No MVP: um Agent por usuário (mais simples). O usuário pode parear apenas um computador à sua conta.

Na Fase 2: múltiplos Agents por usuário, com nomes (ex: "trabalho", "casa"). O browser escolhe qual Agent usar para cada sessão.

**Decisão 3: Processar ou não processar sessões offline**

Sem o Agent, o usuário não pode usar o produto. Aceitar isso no MVP ou investir em um "modo nuvem" desde o início?

**Recomendação:** Aceitar no MVP. A maioria dos usuários técnicos entende que o Agent precisa estar rodando. Adicionar modo nuvem como feature paga na Fase 3.


---

## Descoberta crítica: o sistema "Instances" já existe

**Esta é a informação mais importante do documento.** O KiroCrew já tem um sistema completo de conexão a gateways remotos chamado **Instances** (`src/kiro_crew/instances/`). Ignorar isso seria reinventar a roda.

### O que o sistema Instances faz hoje

O Instances permite que um dashboard KiroCrew (no browser) se conecte a **outro gateway KiroCrew rodando em uma máquina remota** (ex: servidor AWS, VPS, outra máquina na mesma rede). Quando conectado, o browser trabalha com o gateway remoto exatamente como se fosse local.

O transporte atual usa **SSH tunnel** ou **AWS SSM**:
```
Browser → gateway local (porta 5476) → SSH tunnel → gateway remoto (remote_port, default 7777 em instances/registry.py)
```

O mecanismo:
1. O gateway local abre um SSH tunnel para o remoto
2. Minta um token no remoto via SSH (`kirocrew token`)
3. O browser recebe a URL com token do remoto e se conecta
4. Toda comunicação passa pelo tunnel SSH

### Por que isso é relevante para o produto

O produto Bambu-Code precisa exatamente disso, mas com **WebSocket em vez de SSH**:

```
Browser (site público) → VPS Broker → WebSocket tunnel → Agent (no cliente)
```

O sistema Instances já resolve:
- Manter múltiplos gateways remotos registrados
- Abrir/fechar tunnels
- Mint de tokens remotos
- Auto-reconexão após queda
- Interface no dashboard para gerenciar instâncias

**O que falta para o produto:**
1. Um novo `connection_method = "websocket"` além de `"ssh"` e `"ssm"`
2. O Agent abrir o WebSocket de saída (em vez de esperar SSH de entrada)
3. O Broker aceitar esses WebSockets de entrada dos Agents

### Descoberta adicional: a seam `TunnelProvider` já existe

Além do Instances, o código já tem uma seam formal para expor o dashboard por URL pública: `TunnelProvider` (`platform/interfaces.py`) + `TunnelManager` (`tunnel/manager.py`). No build OSS o provider é um no-op ("not available in OSS"); uma edição companion pluga o túnel real pela mesma interface, sem branch de edição no código. A seam já resolve:

- **Gate de segurança:** o túnel só inicia com token-auth do dashboard ativo — o deny gate de `tunnel/setup.py` roda antes de `start()`
- **CORS automático:** callbacks connect/disconnect refletem a URL pública viva no CORS allow-list
- **Status:** endpoint `/api/tunnel/status` já consumido pelo frontend

Para o Bambu-Code, o túnel Agent → Broker deve ser avaliado como uma implementação de `TunnelProvider` (ou no mínimo reutilizar o gate de auth e a reflexão de CORS), em vez de um mecanismo paralelo construído do zero — combinado com a extensão do Instances descrita acima.

**Atenção de namespace:** `src/kiro_crew/cloud/` já existe e é o subsistema de launch na AWS (EC2/SSM/wizard). O módulo do túnel do produto não deve morar em `cloud/` — usar `tunnel/` ou um pacote novo (ex.: `broker_client/`).

### Gap 8: WebSocket não é bidirecional como SSH para o protocolo existente

**Problema descoberto na análise do WS handler (`ws.py`):**

O WebSocket do gateway não é apenas um relay de chat. Ele multiplexes:
- Push de status a cada 5s (`dashboard` events, `_WS_STATUS_INTERVAL = 5` em `dashboard/ws.py`)
- Subscription de logs em tempo real (`subscribe_logs` / `unsubscribe_logs`, com replay do ring buffer)
- Refresh de PR/MR status
- Evento `slot_focused` para prefetch de sessões (blur = slot vazio/None)
- Eventos de subagentes (`subscribe_subagents`, com replay batched no reconnect)

**Atenção:** eventos de artefatos **não** passam por esse WebSocket — usam um endpoint SSE separado (`GET /api/artifacts/{slug}/events`, `dashboard/handlers/artifacts.py`). Ou seja, o Broker precisa fazer relay de REST + WebSocket **+ SSE**. Crons não têm subscription própria: apenas a contagem entra no snapshot periódico `dashboard`.

O protocolo é **bidirecional assimétrico**: o browser manda ações (subscribe, focus, chat) e o gateway manda eventos (status, deltas, approvals). Um proxy cego que apenas repassa bytes funciona, mas perde a oportunidade de otimização (ex: o status push a cada 5s não precisa cruzar o oceano se o Broker puder respondê-lo localmente).

**Solução para o MVP:** Proxy cego. Repassa tudo. Funciona. A latência extra (~20-50ms em uma VPS no Brasil) é imperceptível para o usuário.

**Solução para produção:** O Broker implementa um subset dos eventos (status, ping/pong) localmente, só repassando eventos reais de chat para o Agent. Isso reduz carga no Agent e no túnel.

---

## Gap 9: Modelo de licenciamento e validação do Agent

**Problema:** Como o Broker garante que apenas Agents legítimos (do produto Bambu-Code) se conectam?

**Solução:** O Broker assina cada `agent_jwt` com sua chave privada. O Agent só aceita comandos de um Broker com essa chave. Um Agent que alguém compilou do código-fonte mas sem o `agent_jwt` assinado pela Bambu Hightech não consegue se conectar ao Broker de produção.

**Implicação de segurança:** A chave privada do Broker é o ativo mais crítico do negócio. Comprometer ela permite criar Agents falsos.

---

## Gap 10: CORS e cookies no modelo distribuído

**Problema prático descoberto:**

Os helpers de `website/src/api/client.ts` não definem `credentials` explicitamente (vale o default do browser, equivalente a `same-origin`, mais o header `X-Session-Key`); a única exceção é `website/src/api/refreshOnce.ts`, que usa `credentials: 'include'` no `/api/auth/refresh`. O efeito prático é o mesmo: se o SPA for servido de `bambu-code.com.br` e fizer requests para `api.bambu-code.com.br`, cookies/credenciais não fluem automaticamente entre origens diferentes.

**Solução:** Servir o SPA **e** a API no mesmo domínio (`bambu-code.com.br`), com o Nginx roteando:
```nginx
location /api/    { proxy_pass http://broker:8080; }
location /api/ws  { proxy_pass http://broker:8080; upgrade websocket; }
location /        { root /srv/bambu-code/dist; try_files $uri /index.html; }
```

Ou usar um subdomínio com `credentials: 'include'` e `Access-Control-Allow-Origin` + `Access-Control-Allow-Credentials` explícitos. A segunda opção requer modificação no código do SPA.

**Recomendação:** Usar o mesmo domínio (Nginx proxy) para evitar problemas de CORS. O SPA não precisa de nenhuma modificação.

---

## Gap 11: Token de autenticação do Agent vs. token do browser

**Gap sutil no fluxo de pareamento:**

O `token_signing.key` atual no gateway é específico de cada instalação -- ele é gerado na primeira inicialização em `~/.kiro/crew/token_signing.key` (`dashboard/token_secret.py`, permissão 0600). O token local do browser **não é um JWT de 3 segmentos**: é um token HMAC de 2 segmentos (`payload.assinatura`, ver `token_auth.py`), válido apenas no próprio Agent.

No modelo do Broker, o browser se autentica com o **Broker** (usando as credenciais da conta Bambu-Code), não com o Agent. O Agent recebe mensagens do Broker e precisa confiar nelas.

**Dois sistemas de autenticação separados:**

| Sistema | Emissor | Validador | Finalidade |
|---|---|---|---|
| `user_session_jwt` | Broker (VPS) | Broker | Browser se autentica com o site |
| `agent_jwt` | Broker (VPS) | Agent | Broker se autentica com o Agent |
| `local_token` (existente) | Agent | Agent | Browser local (desenvolvimento) |

O `local_token` existente continua válido para desenvolvimento local -- quando o usuário acessa `localhost:5476` diretamente sem passar pelo Broker.

---

## Estratégia de implementação recomendada: aproveitar o sistema Instances

Em vez de construir do zero, a abordagem mais eficiente é **estender o sistema Instances existente**:

### Passo 1: Novo `connection_method = "websocket"`

Adicionar ao `instances/registry.py`:
```python
CONNECTION_METHODS: tuple[str, ...] = ("ssh", "ssm", "websocket")
```

E em `instances/ssh_tunnel_manager.py` (ou um novo `instances/ws_tunnel_manager.py`):
```python
async def _connect_websocket(self, inst: Instance) -> None:
    """Abre um WebSocket de entrada do Agent e cria o tunnel local."""
    # Aguarda o Agent se conectar ao endpoint /agent-tunnel do Broker
    # Quando conectado, cria um forward local: localhost:PORT → websocket
    ...
```

### Passo 2: Endpoint `/agent-tunnel` no Broker

O Broker aceita conexões WebSocket de Agents:
```python
@routes.get('/agent-tunnel')
async def agent_tunnel_handler(request):
    agent_id = request.headers.get('X-Agent-ID')
    agent_jwt = request.headers.get('Authorization')
    # valida agent_jwt
    # registra ws no registry
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    registry[user_id_for(agent_id)] = ws
    async for msg in ws:
        # relay para o browser correspondente
        await relay_to_browser(user_id_for(agent_id), msg)
```

### Passo 3: O Agent como uma "Instance" registrada no Broker

O Broker mantém um `instances.json` análogo ao do gateway local, mas com `connection_method = "websocket"`:
```json
{
  "instances": [{
    "id": "agent-uuid-xxx",
    "label": "João - Macbook Pro",
    "connection_method": "websocket",
    "user_id": "user-abc123",
    "last_seen": "2026-08-17T17:00:00Z",
    "status": "connected"
  }]
}
```

### Benefício desta abordagem

Ao reutilizar o sistema Instances, você herda automaticamente:
- Interface no dashboard para listar Agents conectados
- Auto-reconexão já implementada
- Modelo de token mint já testado
- Testes existentes para o sistema de instances

**Esforço estimado com essa abordagem:** 40-50% menos trabalho do que construir do zero.

---

## Checklist de implementação (versão final)

### Antes de escrever a primeira linha de código

- [ ] Decidir: domínio único (Nginx proxy) vs. subdomínio separado (CORS explícito)
- [ ] Decidir: MVP sem múltiplos browsers simultâneos ou implementar broadcast desde o início
- [ ] Definir o esquema do banco de dados do Broker (users, agents, sessions)
- [ ] Criar o repositório do Broker como projeto separado ou dentro do Bambu-Hightech?

### Fase 0 — Prova de conceito (~3 dias)

- [ ] Broker mínimo: servir o SPA + proxy WebSocket para Agent local
- [ ] Testar: chat funcionando com SPA na porta 8080 e Agent na porta 5476, sem modificar o frontend
- [ ] Validar que o protocolo WebSocket atual passa intacto pelo proxy

### Fase 1 — MVP (~3-4 semanas)

**Broker:**
- [ ] Sistema de accounts (email + senha + bcrypt)
- [ ] JWT de sessão para o browser
- [ ] Registry de Agents (dict em memória)
- [ ] Endpoint `/agent-tunnel` para Agents se conectarem
- [ ] Proxy bidirecional WebSocket (browser ↔ Broker ↔ Agent)
- [ ] Deploy na VPS (Nginx + Certbot + systemd)

**Agent:**
- [ ] Módulo `agent_tunnel.py` com reconexão automática
- [ ] Config `cloud.enabled` / `cloud.broker_url` / `cloud.agent_jwt`
- [ ] `agent_id` persistente em `KIROCREW_HOME/agent_id`

**Pareamento:**
- [ ] Geração de código BAMBU-XXXX no Agent (expira em 10 min)
- [ ] Endpoint POST `/api/pair` no Broker
- [ ] Tela de login e pareamento no SPA (nova, ~300 linhas React)

**Autenticação:**
- [ ] Confirmação de que CORS funciona (mesmo domínio via Nginx)
- [ ] Dois sistemas JWT distintos (browser←→Broker e Broker←→Agent)

### Fase 2 — Produto polido (~3-4 semanas)

- [ ] Empacotamento Windows (.exe via PyInstaller + Inno Setup)
- [ ] Empacotamento macOS (.app via PyInstaller + DMG)
- [ ] Auto-start no OS (registro Windows / LaunchAgent macOS)
- [ ] Ícone na bandeja do sistema com indicador de status
- [ ] Sincronização de histórico encriptada (opcional, pós-MVP)
- [ ] Múltiplos Agents por conta (com seletor no frontend)
- [ ] Página de conta e planos no Broker

### Fase 3 — Escala

- [ ] Redis para registry (substitui dict em memória)
- [ ] PostgreSQL (substitui SQLite)
- [ ] Load balancer com sticky sessions por user_id
- [ ] Observabilidade (Prometheus + Grafana)
- [ ] CDN para assets estáticos do SPA


---

## Gap 12: Knowledge Base — o componente mais complexo do produto distribuído

Esta é a parte que o documento anterior **completamente ignorou** e que tem o maior impacto na experiência do produto.

### O que é a Knowledge Base

A Knowledge Base é um sistema de RAG (Retrieval-Augmented Generation) local que permite ao Agent "lembrar" de documentos, código e informações que o usuário adicionou. É composta por:

**Storage (local no computador do usuário):**
```
KIROCREW_HOME/
  workspace/
    knowledge/
      knowledge.db     ← arquivo único: índice FTS5 (tabela items_fts) + vetores
                          (coluna embedding BLOB na tabela items); o grafo é um
                          SimpleDiGraph em memória reconstruído deste SQLite
                          (knowledge/store.py). NÃO existe knowledge_index.db.
  models/
    qwen3-embedding-0.6b.gguf  ← modelo de embeddings (~610MB download, ~700MB RAM)
```

**Pipeline de ingestão:**
```
Documento (PDF, MD, código, web)
  → FileReader (leitura + extração de texto)
  → HeadingAwareChunker (chunks de ~800 tokens com 25% de overlap — CHUNK_TOKEN_SIZE=800, CHUNK_OVERLAP=200)
  → EntityExtractor (extrai entidades via LLM — usa pool de workers)
  → LlamaCppEmbedder (vetoriza cada chunk via Qwen3-0.6B local)
  → KnowledgeStore (grava grafo SQLite + índice FTS5 + vetores)
```

**Pipeline de recuperação (3-way RRF):**
```
Query do usuário
  → FTS5 (busca por palavras-chave)
  → Grafo de entidades (busca por relacionamentos)
  → Vetor (busca semântica via embeddings)
  → RRF Fusion (combina os 3 rankings)
  → Chunks relevantes → injetados no prompt
```

### Implicações para o produto distribuído

**Boa notícia:** Como toda a Knowledge Base reside no `KIROCREW_HOME` do Agent, ela é **naturalmente local**. O código e os documentos do usuário ficam no computador dele e nunca saem.

**Complicação 1: O modelo de embeddings (~610MB)**

O modelo Qwen3-Embedding-0.6B é baixado na primeira inicialização em `~/.kiro/crew/models/` e pesa ~610MB (download). Para o produto:
- O instalador do Agent precisa incluir esse modelo ou baixá-lo na primeira instalação
- A primeira inicialização pode levar minutos em conexão lenta
- O modelo usa ~700MB de RAM adicional enquanto o Agent está rodando

**Complicação 2: EntityExtractor usa LLM remoto**

```python
# knowledge/llm_pool.py linha 81
# config_dir() resolves to ~/.kiro/crew (ou $KIROCREW_HOME), 
# então usa a config do usuário
```

O `EntityExtractor` chama um LLM (configurável via `knowledge.extraction_model`) para extrair entidades dos documentos. No setup atual do Bambu-Code, isso significa chamar o LiteLLM/opencode configurado pelo usuário. Isso funciona porque tudo roda localmente no Agent.

**Complicação 3: Sincronização cross-device da KB**

O `knowledge.db` pode conter GBs de embeddings se o usuário indexou um repositório grande. Sincronizar isso para a VPS (como discutido no Gap 2 do documento) é ainda mais pesado do que sincronizar o histórico de sessões.

**Solução MVP:** Não sincronizar a KB. O usuário inicia de onde parou no mesmo computador.

**Solução Fase 2:** Exportação seletiva -- o usuário pode exportar documentos específicos (sem os embeddings) para a VPS, e a VPS re-vetoriza com seu próprio modelo.

### Gap 12a: KB não funciona sem o modelo de embeddings

Se o modelo Qwen3-0.6B não estiver disponível no `KIROCREW_HOME/models/`, a perna vetorial retorna `None` e a fusão RRF continua com **FTS5 + grafo de entidades** (`knowledge/retrieval.py`). A busca semântica é perdida — a qualidade cai para queries semânticas, mas o grafo de entidades continua ativo.

**No produto:** O instalador do Agent DEVE incluir ou baixar o modelo de embeddings. Não pode ser opcional.

**Tamanho do installer:** Gateway Python (~50MB) + modelo de embeddings (~610MB) + dependências = **~1-1.5GB** para o instalador completo.

Alternativas para reduzir o tamanho:
- Baixar o modelo separadamente na primeira execução (com barra de progresso)
- Usar um modelo menor (há opções de 100-200MB com qualidade menor)
- Oferecer KB sem embeddings no plano básico (apenas FTS5)

### Gap 12b: LlamaCppEmbedder é CPU/GPU — implica em latência

Os embeddings são calculados **in-process** via llama-cpp-python. Em CPU (comum no caso do usuário médio), calcular embeddings de um repositório grande pode levar horas.

O KiroCrew já lida com isso via background processing e caching, mas o usuário precisa ser informado que a indexação completa de um repositório pode demorar.

**No produto:** A tela de pareamento/configuração deve mostrar o progresso da indexação inicial. Mensagem como: "Indexando seu repositório... isso pode levar alguns minutos."

### Gap 12c: Folder watcher depende de acesso ao filesystem local

O `FolderWatcher` monitora pastas do computador do usuário em tempo real para re-indexar documentos quando eles mudam. Isso é uma feature importante para desenvolvedores (o código é re-indexado conforme eles editam).

**Impacto no produto:** Esta feature **funciona perfeitamente** no modelo distribuído porque o Agent roda localmente com acesso ao filesystem. O Broker não precisa saber que o filesystem foi alterado -- o Agent gerencia isso internamente.

**Zero trabalho adicional necessário aqui.**

### Resumo do impacto da KB no roadmap

| Aspecto | Impacto no produto | Esforço |
|---|---|---|
| Armazenamento local da KB | Nenhum -- funciona por design | Zero |
| Folder watcher | Nenhum -- funciona por design | Zero |
| Modelo de embeddings (700MB) | Instalador mais pesado | Médio (empacotamento) |
| EntityExtractor (LLM local) | Funciona com LiteLLM local | Zero |
| Sincronização cross-device | Não suportada no MVP | Alto (Fase 2) |
| Indexação inicial lenta | Experiência de onboarding ruim se não comunicado | Baixo (UX) |

**Conclusão:** A Knowledge Base é surpreendentemente bem alinhada com o modelo distribuído -- ela é projetada para ser local por natureza. O único impacto real no produto é o tamanho do instalador e a comunicação da indexação inicial para o usuário.


---

## Gap 13: Agendamentos (Crons) no modelo distribuído

### Onde ficam armazenados

```
KIROCREW_HOME/
  crons.json          ← definição dos jobs agendados
  cron-history/       ← histórico de execuções
  crons/              ← scripts Python para jobs determinísticos
```

### Impacto no produto distribuído

**O cron roda no Agent local.** Quando o usuário agenda "todo dia às 9h, resumir meu código", o timer é ativado pelo processo do Agent no computador do usuário. O Agent precisa estar **rodando** para os crons executarem.

**Implicações:**

| Cenário | Comportamento |
|---|---|
| Computador desligado na hora do cron | Job não executa (missed) |
| Computador ligado mas Agent parado | Job não executa |
| Agent rodando, sem internet | Job executa localmente, falha se precisar enviar para o site |

**Para o MVP:** Aceitar que crons só executam quando o Agent está rodando. Comportamento idêntico ao KiroCrew atual.

**Para Fase 2 (crons na nuvem):** Oferecer um tipo de cron "cloud" que executa no Broker VPS, independente do Agent. Útil para crons de notificação/monitoramento que não precisam de acesso ao código local. Isso requer o Broker ter um scheduler e LLM disponível.

---

## Gap 14: Artefatos no modelo distribuído

### Onde ficam armazenados

```
KIROCREW_HOME/
  artifacts/
    cr-queue-dashboard/
      meta.json
      current.html      ← versão atual
      versions/
        v1.html
        v2.html
```

### Impacto no produto distribuído

Artefatos são **HTMLs gerados pelo agente** -- dashboards, relatórios, visualizações. Eles ficam no `KIROCREW_HOME` do Agent.

**Dois tipos de acesso:**

1. **Dentro do chat** (via WebSocket): O Agent serve o HTML como parte da resposta. O Broker faz relay. **Funciona automaticamente** -- zero trabalho adicional.

2. **URL pública do artefato** (`/artifacts/<slug>`): O SPA monta um endpoint HTTP para visualizar artefatos. Hoje aponta para o gateway local. No produto, precisa apontar para o Broker, que busca o HTML do Agent.

**Gap específico:** O endpoint `GET /api/artifacts/{slug}` retorna a versão atual (lê `current.html` do disco); versões específicas ficam em `GET /api/artifacts/{slug}/versions/{n}` — não existe rota `/current`. Updates em tempo real usam SSE (`GET /api/artifacts/{slug}/events`). No produto, o Broker precisaria fazer relay desses requests (incluindo o stream SSE) para o Agent, que tem o arquivo.

**Solução para MVP:** Artefatos são servidos inline no chat (funcionam via relay). O endpoint de URL direta (`/artifacts/slug`) pode exibir "este artefato está disponível apenas no chat".

**Solução para Fase 2:** O Agent sincroniza artefatos para a VPS após criação (eles são HTMLs pequenos, tipicamente <500KB). O Broker pode servir artefatos diretamente da VPS sem precisar do Agent online.

---

## Gap 15: Task Runner no modelo distribuído

### O que é

O Task Runner (`taskrunner.py`) executa planos de múltiplos passos de forma autônoma -- o usuário entrega um spec e vai dormir. O taskrunner cria subagentes, executa passos, valida resultados.

### Onde roda

**Completamente no Agent.** O taskrunner usa:
- Subagentes via runtime ACP/subagent (sessões gerenciadas, paralelismo limitado por `compute_max_subagents`; `spawn_run` é uma ferramenta MCP separada, não o mecanismo do taskrunner)
- Acesso ao filesystem (`workspace_dir`)
- LiteLLM/opencode local para cada passo

### Impacto no produto

**Boa notícia:** O Task Runner **funciona perfeitamente** no modelo distribuído por design -- é tudo local no Agent.

**Um gap:** O progresso do task runner é transmitido via WebSocket ao browser. Se o browser fechar enquanto o task está rodando, o Agent continua (já é o comportamento atual), mas o usuário não vê o progresso quando re-abre o browser.

**Solução:** O Agent persiste o registry de runs em `runs.json` dentro do `workspace_dir` do run (progresso em `TASK_PROGRESS.md`) — não em `KIROCREW_HOME/workspace/tasks/`. Quando o browser reconecta, o Broker pede o estado atual do task ao Agent e exibe o progresso acumulado. Isso já funciona no KiroCrew atual (reconexão do WebSocket retransmite o estado).

---

## Gap 16: Apps (App Kit) no modelo distribuído

### O que são os Apps

Os Apps são extensões instaláveis que adicionam funcionalidades ao dashboard -- Code Review Sage, Issue Radar, Mochi, Ops Mission Control, etc. Cada app tem:
- Código Python (backend) que roda **no processo do Agent**
- Dashboard page (React) que roda **no browser**
- Dados armazenados em `KIROCREW_HOME/apps/<name>/`

### Onde ficam instalados

```
KIROCREW_HOME/
  apps/
    code-review-sage/
      app.json          ← manifest
      installed.json    ← estado de instalação
      data/             ← dados do app
```

### Impacto no produto distribuído -- O mais complexo de todos

Esta é a parte mais difícil do produto distribuído. Existem três tipos de apps, cada um com implicações diferentes:

**Tipo 1: Apps built-in (Code Review Sage, Issue Radar, etc.)**
- Código já vem empacotado no Agent
- Dados ficam localmente em `KIROCREW_HOME/apps/`
- Dashboard pages precisam ser servidas pelo Broker (que serve o SPA)
- **Problema:** As dashboard pages desses apps fazem requests para `/api/apps/<name>/...` que precisam chegar ao Agent

**Tipo 2: Apps de terceiros (instalados via registry)**
- O usuário instala de uma URL remota
- Código Python executa no Agent
- **Problema:** Como o usuário instala um app no produto? Via dashboard no site → Broker → Agent?

**Tipo 3: Apps com servidor próprio**
- `pptx-maker` sobe um servidor MCP próprio (engine provisionado via `uv`) em uma porta local (`apps/bridges.py`)
- `spec-builder` **não** sobe servidor próprio — registra rotas no aiohttp compartilhado do gateway via `register_routes(app)`, como o `code-review-sage`
- Quando existe, esse servidor roda na máquina do Agent, em uma porta local
- **Problema crítico:** O browser não consegue acessar essa porta local do computador do Agent. O Broker precisaria fazer reverse proxy para cada app que sobe um servidor HTTP próprio.

### Solução para o MVP

**Ignorar apps de terceiros e apps com HTTP próprio no MVP.**

Os built-in apps são o caso principal. A solução é:
1. O Broker inclui as rotas `/api/apps/<name>/*` como endpoints relay para o Agent
2. O Agent processa e responde
3. O Broker faz relay da resposta para o browser

Isso é o mesmo mecanismo do relay de chat -- mais endpoints para fazer proxy.

### Solução para Fase 2 -- App Registry distribuído

Para um produto maduro, o App Registry precisa saber quais apps estão instalados no Agent e refletir isso no site. O fluxo:

```
Browser: "Instalar Code Review Sage"
  → VPS Broker: POST /api/apps/install { name: "code-review-sage" }
  → Relay para Agent: instalar e configurar app
  → Agent responde: success + versão instalada
  → Broker registra: user_id → app instalado
  → Browser: mostra app na sidebar
```

---

## Mapa de componentes: local vs. VPS no produto final

Este mapa resume onde cada componente do KiroCrew executa no produto Bambu-Code:

| Componente | Executa em | Armazenamento | Sync necessária |
|---|---|---|---|
| Chat / Sessões | Agent (local) | KIROCREW_HOME/sessions/ | Opcional (Fase 2) |
| Knowledge Base | Agent (local) | KIROCREW_HOME/workspace/knowledge/ | Não (MVP) |
| Modelo de embeddings | Agent (local) | KIROCREW_HOME/models/ | Não |
| Memory (memória semântica) | Agent (local) | KIROCREW_HOME/memory.db | Não (MVP) |
| Crons | Agent (local) | KIROCREW_HOME/crons.json | Não |
| Artefatos (criação) | Agent (local) | KIROCREW_HOME/artifacts/ | Opcional (Fase 2) |
| Artefatos (servir) | Broker relay | — | — |
| Task Runner | Agent (local) | runs.json + TASK_PROGRESS.md no workspace_dir do run | Não |
| Apps (backend) | Agent (local) | KIROCREW_HOME/apps/ | Não |
| Apps (frontend/UI) | Browser → Broker relay → Agent | — | — |
| Skills | Agent (local) | KIROCREW_HOME/skills/ | Não |
| opencode/LiteLLM | Agent (local) | — | N/A |
| Auth de usuário | Broker (VPS) | PostgreSQL/SQLite VPS | — |
| Registry de Agents | Broker (VPS) | Em memória → Redis | — |
| SPA React | Broker (VPS) | static/dist/ | Atualização via deploy |
| Websocket relay | Broker (VPS) | Stateless | — |

**Conclusão:** Praticamente tudo que processa roda no Agent local. O Broker é verdadeiramente um proxy/relay -- é simples por design. O único estado real na VPS é: conta do usuário, registry de Agents ativos, e (Fase 2) backups encriptados de histórico/artefatos.
