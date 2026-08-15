# Mecanismo de Seleção de Modelos — KiroCrew + opencode

**Data:** 2026-08-15  
**Branch:** `breaking_chains`

---

## 1. Visão geral

A seleção de modelo no KiroCrew opera em **5 camadas independentes**, da mais específica para a mais genérica. O modelo efetivo de um turno é o primeiro valor não-vazio que percorre a cadeia:

```
Usuário (por sessão)
    ↓
Agente (pin no agente específico)
    ↓
Papel/Role (background, subagent)
    ↓
Global (agent.model em config.json)
    ↓
"auto" → backend resolve (opencode/kiro-cli)
```

---

## 2. As 5 camadas em detalhes

### 2.1 Modelo por sessão (override interativo)

O usuário pode trocar o modelo no picker do dashboard durante uma sessão. Isso chama `session/set_model` no ACP e escreve `slot.model` no estado da sessão.

- **Código:** `src/kiro_crew/acp/session_handle.py:set_model()` → `resolve_usable_model(model_id, advertised)`
- **Verificação:** `resolve_usable_model` verifica se o modelo está no `advertised` anunciado pelo backend (sessão `session/new`). Se não estiver, retorna `""` (herda o default).
- **Comportamento com opencode:** opencode anuncia seus modelos no `initialize` response; um modelo não anunciado é bloqueado silenciosamente.

### 2.2 Pin por agente

Cada agente KiroCrew pode ter um modelo fixo (`agent.model` no registro do agente). Isso é resolvido antes de criar a sessão.

- **Código:** `src/kiro_crew/providers/acp.py:_start_kiro_runtime_impl()` lê `provider.resolveModel(agent)` → `GET /api/agents/{name}/model`
- **Fonte:** `~/.kiro/crew/agents/{name}.json` ou `/api/agents/{name}` no banco

### 2.3 Modelos por papel (role_models)

Para tarefas que não são chat interativo, o KiroCrew usa modelos separados configuráveis:

| Papel | Usado para | Config key |
|---|---|---|
| `background` | Títulos de sessão, tips, sumários, cron, heartbeat | `agent.role_models.background` |
| `subagent` | Sub-agentes paralelos (spawn_run) | `agent.role_models.subagent` |

- **Código:** `src/kiro_crew/config/loader.py:AgentConfig.resolve_model(role)`
- **Resolução:** `role_models[role]` → `DEFAULT_MODEL` ("auto")
- **Não herda `agent.model`** deliberadamente — evita que um modelo caro de chat seja usado automaticamente em tasks de background.

### 2.4 Modelo global (agent.model)

O modelo padrão para novas sessões de chat. Configurado em `config.json`.

- **Default:** `"auto"` — delega a escolha ao backend
- **Código:** `src/kiro_crew/config/loader.py:AgentConfig`, campo `model`
- **Validação:** `config/loader.py:_validate_role_model()` verifica se o id existe no lista anunciada pelo backend

### 2.5 Resolução "auto" pelo backend (opencode)

Quando o modelo chega como `"auto"` no ACP:
- **kiro-cli:** resolve internamente contra a conta Bedrock (seleciona o modelo mais capaz disponível para o tier)
- **opencode:** usa o `model` configurado em `opencode.jsonc` (ex: `litellm/minimax-m3`)

- **Código:** `src/kiro_crew/acp/client.py:resolve_usable_model()`
- **Regra:** `"auto"` é enviado apenas se o backend o anuncia; caso contrário envia `""` (herda o default da sessão)

---

## 3. Fluxo completo — do clique ao wire

```
Usuário abre chat
      │
      ▼
provider.resolveModel(agentName)     # GET /api/agents/{name}/model
      │  ← pin do agente (se existir)
      │  ← agent.model (se não há pin)
      │  ← "auto" (default)
      ▼
AcpRuntime.spawn()
      │  ← resolve_spawn_argv() → opencode acp
      │  ← send: initialize {protocolVersion: 1, ...}
      │  ← recv: {agentCapabilities, agentInfo, ...}
      ▼
AcpRuntime.create_session()
      │  ← send: session/new {cwd, mcpServers: []}
      │  ← recv: {sessionId, availableModels: [...]}
      │
      │ [opencode anuncia: litellm/minimax-m3, litellm/gemma-4-31b, ...]
      ▼
resolve_usable_model(model, availableModels)
      │  ← "auto" → envia "auto" se anunciado, senão ""
      │  ← "litellm/minimax-m3" → envia se estiver em availableModels
      │  ← id não anunciado → envia "" (herda default)
      ▼
session/prompt {sessionId, model: "auto"|"litellm/minimax-m3"|""}
      │
      ▼
opencode → LiteLLM → modelo real
```

---

## 4. Listagem de modelos (/api/models)

O dashboard busca modelos em `GET /api/models` a cada 8s enquanto a lista estiver degradada.

**Com opencode:** o KiroCrew chama `opencode-acp-launcher.cmd chat --list-models --format json` → `opencode_list_models.py` → `opencode models --verbose` → transforma em JSON.

Cada entrada retornada tem:

```json
{
  "model_name": "litellm/minimax-m3",
  "display_name": "MiniMax M3",
  "context_window_tokens": 1000000,
  "safe": true
}
```

O campo `safe` é novo (branch `breaking_chains`) — classifica se o modelo trafega pela infraestrutura do operador.

---

## 5. Custo atual por subsistema

Com a configuração atual (todos usando `"auto"` → MiniMax-M3):

| Subsistema | Frequência | Tokens típicos | Custo relativo |
|---|---|---|---|
| Chat interativo | Por mensagem | 1k–50k | Alto — justificado |
| Títulos de sessão | Por sessão | ~200 input + 50 output | Baixo, mas acumula |
| Tips (dicas) | A cada sessão nova | ~500 | Baixo |
| Sumário de histórico | A cada compactação | 5k–20k | Médio |
| Knowledge extraction | Por documento indexado | 2k–8k | Alto se muitos docs |
| Sub-agentes | Por task paralela | igual ao chat | Alto |
| Cron (contradiction) | Por cron conflitante | ~1k | Baixo |

---

## 6. Propostas de otimização de custo

### 6.1 Role-based model routing (disponível hoje, sem código)

Roteie os roles de background para modelos mais baratos. Basta editar `~/.kiro/crew-opencode/config.json`:

```json
{
  "agent": {
    "model": "auto",
    "role_models": {
      "background": "litellm/gemma-4-31b",
      "subagent": "litellm/gemma-4-31b"
    }
  },
  "knowledge": {
    "extraction_model": "litellm/gemma-4-31b"
  },
  "dashboard": {
    "tips_model": "litellm/gemma-4-31b"
  }
}
```

**Impacto estimado:** 40–60% de redução de custo. Gemma-4-31B é gratuito via seu LiteLLM e tem qualidade suficiente para: títulos, tips, sumários curtos, sub-agentes de pesquisa simples.

**Risco:** Gemma-4-31B pode falhar em tarefas que exigem raciocínio complexo (sub-agentes de código, knowledge extraction de docs técnicos).

---

### 6.2 Routing dinâmico por complexidade (requer implementação)

**Ideia:** Antes de enviar ao modelo principal, classificar a complexidade da tarefa com um modelo ultra-barato (ou heurística) e rotear:

```
Task recebida
    ↓
Classificador (gemma-4-31b, ~50 tokens)
    ├── simples (pergunta direta, busca, formatação) → gemma-4-31b
    ├── médio (análise, refatoração simples) → gemma-4-31b ou minimax-m3
    └── complexo (código novo, depuração, multi-step) → minimax-m3
```

**Onde implementar:** `src/kiro_crew/llm_helpers.py` — função `run_bg_oneliner()` + novo helper `classify_task_complexity()`. O `run_bg_oneliner` já é usado para títulos, tips, e sumários. A mesma função poderia aceitar um `model_hint` calculado por um pré-classificador.

**Custo do classificador:** ~50 tokens por turno. Com Gemma-4-31B (grátis), overhead = $0.

**Potencial de economia:** Dependendo do mix de tarefas, 50–70% de redução mantendo qualidade em tarefas complexas.

---

### 6.3 Cache semântico de respostas (requer implementação)

Para tarefas repetitivas (títulos, tips, sumários de sessões similares), uma busca vetorial antes do modelo poderia reutilizar respostas similares.

O KiroCrew já tem embeddings locais (Qwen3 0.6B in-process) e um índice vetorial SQLite. A infraestrutura está disponível em `src/kiro_crew/embeddings.py`.

**Onde implementar:** `src/kiro_crew/dashboard/chat_title.py` + `src/kiro_crew/tips.py` — adicionar uma camada de cache antes de `run_bg_oneliner()`.

**Threshold sugerido:** similaridade cosseno > 0.92 → servir do cache. Abaixo → chamar o modelo.

**Economia potencial:** 20–40% para gateways com muitas sessões similares.

---

### 6.4 Compactação inteligente (parcialmente disponível)

A compactação automática (ao atingir 90% do contexto) cria um sumário que descarta as mensagens antigas. Um modelo mais barato pode fazer a compactação sem perda de qualidade perceptível.

**Hoje:** compactação usa o modelo ativo da sessão (MiniMax-M3 se for o default).
**Proposta:** adicionar `agent.role_models.compaction` como role dedicado.

**Onde implementar:** `src/kiro_crew/acp/session_handle.py` — função de compactação lê um modelo de `resolve_model("compaction")` em vez de herdar o modelo da sessão.

---

## 7. Tabela de trade-offs

| Otimização | Esforço | Economia | Risco de degradação |
|---|---|---|---|
| role_models para background/subagent | Zero (só config) | 40–60% | Baixo (tasks simples) |
| Routing por complexidade | Médio (2–3 dias) | 50–70% | Médio (classificador pode errar) |
| Cache semântico | Médio (3–4 dias) | 20–40% | Baixo (fallback para modelo) |
| Role de compactação | Pequeno (1 dia) | 10–20% | Baixo (qualidade de sumário) |

**Recomendação imediata:** implementar #6.1 (role_models no config) hoje. Custo zero de implementação, impacto imediato.

**Próximo passo estratégico:** #6.2 (routing dinâmico) — maior ganho, mas requer testes de qualidade antes de produção.
