# Separação de Responsabilidades: KiroCrew vs opencode no protocolo ACP

**Data:** 2026-08-15  
**Branch:** `breaking_chains`

---

## 1. Resposta direta às perguntas

### O suporte ao kiro-cli foi removido ou apenas oculto?

**Mantido completamente.** Nenhuma linha de código que suporta kiro-cli foi removida.

A mudança foi **aditiva**: adicionou `ACP_BACKEND_OPENCODE = "opencode"` como uma nova opção, ao lado de `ACP_BACKEND_KIRO = ""` (kiro-cli) e `ACP_BACKEND_KAS = "kas"` que já existiam.

```python
# src/kiro_crew/acp/types.py — HOJE (branch breaking_chains)
ACP_BACKEND_KIRO     = ""          # kiro-cli — DEFAULT, intocado
ACP_BACKEND_KAS      = "kas"       # kiro-agent — intocado
ACP_BACKEND_OPENCODE = "opencode"  # NOVO — aditivo
```

A seleção acontece via `config.json`:
```json
// ~/.kiro/crew/config.json  → usa kiro-cli (padrão, inalterado)
{ "agent": { "acp_backend": "" } }

// ~/.kiro/crew-opencode/config.json  → usa opencode
{ "agent": { "acp_backend": "opencode" } }
```

As duas instâncias coexistem em paralelo sem interferência.

---

### O opencode insere um system prompt próprio quando recebe o prompt?

**Sim, e isso é intencional e correto.** O mecanismo não causa conflito. Eis por quê:

**O que o KiroCrew faz:**
O KiroCrew monta o contexto de memória, lições, skills e steering e **injeta isso como texto no início do primeiro `session/prompt`** (o campo `prompt` do payload ACP). Isso é o que aparece nas conversas como `[AGENT SYSTEM PROMPT]`.

```
Wire format de session/prompt (ACP JSON-RPC):
{
  "sessionId": "...",
  "prompt": [
    { "type": "text", "text": "[AGENT SYSTEM PROMPT]\n...memória, lições, steering...\n[END AGENT SYSTEM PROMPT]\n\n[USER MESSAGE BEGIN]\nMensagem do usuário aqui\n[USER MESSAGE END]" }
  ]
}
```

**O que o opencode faz:**
Ao receber o `session/prompt`, o opencode monta a conversa para o LLM assim:

```
┌─────────────────────────────────────────────────────────┐
│  SYSTEM PROMPT (do opencode — invisível no ACP)         │
│  "You are opencode, an interactive CLI tool..."         │
│  + skills configurados em opencode.jsonc                │
│  + ferramentas disponíveis (shell, read, write, etc.)   │
├─────────────────────────────────────────────────────────┤
│  USER MESSAGE (= o que KiroCrew enviou no prompt)       │
│  "[AGENT SYSTEM PROMPT]                                 │
│   ...memória, lições, steering do KiroCrew...           │
│   [END AGENT SYSTEM PROMPT]                             │
│                                                         │
│   [USER MESSAGE BEGIN]                                  │
│   Mensagem real do usuário                              │
│   [USER MESSAGE END]"                                   │
└─────────────────────────────────────────────────────────┘
```

O modelo LLM recebe:
1. **System prompt do opencode** — define ferramentas, comportamento de coding agent
2. **User message** — contém o contexto do KiroCrew + mensagem real do usuário

**Isso causa conflito?** Não para uso normal. O opencode tem um system prompt genérico ("você é um coding agent, seja conciso, use ferramentas"). O KiroCrew injeta seus próprios contextos como texto na user message. O LLM lê tudo e o contexto do KiroCrew domina o comportamento da sessão porque é mais específico.

**Onde pode causar problema:** O system prompt do opencode instrui o modelo a ser um "coding agent" com ferramentas de filesystem. Isso significa que o modelo tem à disposição as ferramentas do opencode (shell, read, write, grep) e NÃO as ferramentas do KiroCrew (MCP tools como spawn_run, cron_add, etc.). Isso é o maior gap funcional entre kiro-cli e opencode.

---

## 2. Diagrama de responsabilidades completo

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           KIROCREW (Python)                                  │
│                                                                             │
│  1. CONTEXTO E MEMÓRIA (responsabilidade exclusiva do KiroCrew)             │
│     ├── Memória (semantic + episodic memory)                                │
│     ├── Lições aprendidas (learn_add)                                       │
│     ├── Skills e steering files (.kiro/steering/)                           │
│     ├── Histórico de conversa (session backfill)                            │
│     └── Injeção de contexto de projeto                                      │
│                                                                             │
│  2. ORQUESTRAÇÃO E PERSISTÊNCIA (responsabilidade exclusiva do KiroCrew)    │
│     ├── Sessions, slots, session keys                                       │
│     ├── Cron jobs (scheduling)                                              │
│     ├── Sub-agentes (spawn_run)                                             │
│     ├── AutoNudge loops (monitor)                                           │
│     ├── Aprovações de ferramentas                                           │
│     ├── Security policy / governance                                        │
│     └── Dashboard (UI web)                                                 │
│                                                                             │
│  3. MCP TOOLS (responsabilidade exclusiva do KiroCrew)                      │
│     ├── kirocrew-core (spawn_run, cron_add, learn_add, etc.)                │
│     ├── kirocrew-cron (agendamento)                                         │
│     └── kirocrew-computer (computer use)                                   │
│                                                                             │
│  4. MONTAGEM DO PROMPT ACP                                                  │
│     └── Prepend: "[AGENT SYSTEM PROMPT]...[END]" + "[USER MESSAGE]...[END]" │
│         → Enviado via session/prompt no protocolo ACP                       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │  ACP (JSON-RPC over stdio)
                          ┌────────────▼──────────────────┐
                          │   OPENCODE ACP SERVER (Node)   │
                          │                               │
                          │  5. SYSTEM PROMPT (opencode)  │
                          │     "You are opencode,        │
                          │      an interactive CLI..."   │
                          │     + ferramentas disponíveis │
                          │     + skills do opencode.jsonc│
                          │                               │
                          │  6. CONSTRUÇÃO DO CONTEXTO LLM│
                          │     system_prompt (opencode)  │
                          │     + conversation_history     │
                          │     + user_message (KiroCrew) │
                          │                               │
                          │  7. FERRAMENTAS DO OPENCODE   │
                          │     ├── shell (bash)          │
                          │     ├── read_file             │
                          │     ├── write_file            │
                          │     ├── grep, glob            │
                          │     └── web_fetch, web_search │
                          └──────────────┬────────────────┘
                                         │ chamada HTTP
                          ┌──────────────▼────────────────┐
                          │   LITELLM PROXY (seu servidor) │
                          │   → MiniMax-M3 / Gemma-4-31B  │
                          └───────────────────────────────┘
```

---

## 3. O que muda com opencode vs kiro-cli

| Responsabilidade | kiro-cli | opencode |
|---|---|---|
| System prompt | **"You are Kiro..."** — identidade KiroCrew | **"You are opencode..."** — identidade coding agent |
| Ferramentas do agente | shell, read, write, grep + **MCP tools do KiroCrew** | shell, read, write, grep (SEM MCP tools do KiroCrew) |
| Contexto KiroCrew | Recebe como text block no user message | Recebe como text block no user message (idem) |
| Memória/lições | KiroCrew injeta na user message | KiroCrew injeta na user message (idem) |
| LLM provider | Kiro account → AWS Bedrock | LiteLLM → qualquer modelo |
| Orquestração | KiroCrew controla tudo | KiroCrew controla tudo (idem) |
| Compactação de contexto | kiro-cli gerencia | opencode gerencia (compactação automática no session) |

---

## 4. O gap mais importante: MCP tools

**Com kiro-cli:** O KiroCrew injeta os servidores MCP (`kirocrew-core`, `kirocrew-cron`) no parâmetro `mcpServers` do `session/new`. O kiro-cli inicializa esses servidores e os expõe para o modelo como ferramentas.

**Com opencode (após o fix da branch `breaking_chains`):** O `session/new` passa exatamente os mesmos broker stubs. O opencode recebe a lista `mcpServers` com entradas do tipo:

```json
{
  "name": "kirocrew-core",
  "command": "python",
  "args": ["-m", "kiro_crew.mcp_gateway.stub", "--socket", "/path/to/gateway.sock", ...],
  "env": {}
}
```

O opencode chama `sdk.mcp.add()` para cada servidor, que internamente usa `StdioClientTransport` para spawnar o processo Python. O stub se conecta de volta ao socket do KiroCrew gateway (que está rodando na porta 5477). Resultado: **as ferramentas do KiroCrew estão disponíveis no chat com opencode**.

**Condição:** O MCP gateway overlay precisa existir em `~/.kiro/crew-opencode/mcp-gateway/agents/`. Isso é criado quando o KiroCrew executa `kirocrew setup` ou o gateway inicializa pela primeira vez com o agente configurado.

### Como a injeção funciona na prática

```
AcpRuntime.create_session()
    ↓
pooled_session_servers(overlay_dir, agent)  ← lê overlay pré-calculado
    ↓ retorna lista de broker stubs
session/new { cwd, mcpServers: [broker_stubs] }
    ↓ (no opencode)
sdk.mcp.add({ name, config: {type:"local", command: [...], environment: {}} })
    ↓
StdioClientTransport spawna: python -m kiro_crew.mcp_gateway.stub --socket ...
    ↓
Stub conecta ao gateway socket → KiroCrew gateway
    ↓
Modelo tem: spawn_run, cron_add, learn_add, etc. disponíveis como MCP tools
```

### Quando os MCP tools NÃO estarão disponíveis

- Se `agent.mcp_gateway_overlay` estiver vazio (MCP gateway desabilitado)
- Se o overlay não tiver sido gerado para o agente padrão
- Se o gateway não estiver rodando (stub não consegue conectar)

---

## 5. Como os MCP tools foram corrigidos (já implementado)

O `AcpRuntime.create_session()` já chama `pooled_session_servers()` para todos os backends. A única mudança necessária foi **remover um comentário desatualizado** que sugeria que opencode passava `mcpServers: []`. O código real já passava os broker stubs corretamente.

**Verificação:** `src/kiro_crew/acp/runtime.py:create_session()` — o bloco `if mcp_servers is None` chama `pooled_session_servers(self._mcp_gateway_overlay, agent)` sem exclusão por backend. opencode recebe os mesmos stubs que kiro-cli.

O opencode suporta o formato wire correto via `mcpConfig()` em `service.ts`:
```typescript
// Recebe: {"name": "...", "command": "python", "args": [...], "env": []}
// Converte para: {type: "local", command: ["python", ...], environment: {...}}
// Spawna via StdioClientTransport
```

---

## 6. Resumo: o que cada camada é responsável

| O que | Quem | Configurado em |
|---|---|---|
| Identidade do agente ("você é Kiro") | KiroCrew → injeta no user message | Sistema de prompts, AGENTS.md, steering files |
| Ferramentas de coding (shell, read, write) | opencode | Nativo ao opencode |
| Ferramentas de orquestração (spawn_run, cron) | kiro-cli (não disponível com opencode) | mcpServers no session/new |
| Memória e lições | KiroCrew → injeta no user message | ~/.kiro/crew/memory |
| LLM model selection | KiroCrew seleciona → opencode executa | config.json + opencode.jsonc |
| Compactação de contexto | opencode (via session interna) | Automático |
| Aprovações de ferramentas | KiroCrew (ACP callback) | approval_mode em config.json |
| Persistência de sessão | KiroCrew (session map) | sessions/*.json |
| Routing de modelos (safe/not-safe) | KiroCrew (opencode_list_models.py) | opencode.jsonc providers |
