# Mapeamento de Referências a Modelos LLM no KiroCrew

**Data:** 2026-08-15  
**Branch:** `breaking_chains`  
**Objetivo:** Inventário completo de todos os lugares onde modelos LLM são referenciados ou selecionados, para habilitar configuração total via opencode.

---

## Arquitetura geral de modelos

O KiroCrew tem duas fontes de modelos que não se mesclam:

1. **`acp` (kiro-cli / opencode):** modelos retornados pelo backend ACP via `kiro-cli --list-models` (endpoint `/api/models`). São o que o usuário vê no seletor do dashboard.
2. **`claude_code` (AcpClient legado):** modelos Claude via Bedrock, com canonical keys no `model_registry.json`. **Irrelevante com opencode.**

Com o backend `opencode`, apenas o caminho ACP importa. O opencode anuncia seus modelos via `initialize` response (`agentCapabilities`) e o endpoint `/api/models` os lista.

---

## 1. Modelo padrão do chat (interativo)

| Campo | Localização | Valor padrão | Configurável via |
|---|---|---|---|
| `agent.model` | `src/kiro_crew/config/loader.py:213` | `"auto"` | `config.json` → `agent.model` |
| `DEFAULT_MODEL` | `src/kiro_crew/config/loader.py:213` | `"auto"` | Constante — não alterar |
| `DEFAULT_MODEL` (acp) | `src/kiro_crew/acp/client.py:141` | `"auto"` | Constante — não alterar |

**Como funciona com opencode:** `"auto"` passa para o opencode que escolhe o modelo configurado em `opencode.jsonc` (`model` field). Para pinnar um modelo específico: `agent.model = "litellm/minimax-m3"`.

---

## 2. Modelos por papel (role_models)

| Papel | Localização | Valor padrão | Para que serve |
|---|---|---|---|
| `agent.role_models.background` | `src/kiro_crew/config/loader.py:238-248` | `""` (herda `agent.model`) | Tarefas em background (titles, tips, cron) |
| `agent.role_models.subagent` | `src/kiro_crew/config/loader.py:238-248` | `""` (herda `agent.model`) | Sub-agentes paralelos |

**Configurável via** `config.json`:
```json
{
  "agent": {
    "role_models": {
      "background": "litellm/gemma-4-31b",
      "subagent": "litellm/minimax-m3"
    }
  }
}
```

**Código de resolução:**
- `src/kiro_crew/agent.py:187-195` → `_background_agent_model()` resolve `role_models.background` → `agent.model` → `"auto"`
- `src/kiro_crew/subagent.py:344` → `_subagent_default_model()` segue a mesma cadeia

---

## 3. Modelos de background por subsistema

Estes são constantes no código, todos com `"auto"` (herdam o default governado):

| Subsistema | Arquivo | Linha | Constante | Notas |
|---|---|---|---|---|
| **Títulos de sessão** | `dashboard/chat_title.py` | 84 | `_TITLE_MODEL = "auto"` | Gera títulos automaticamente |
| **Tips (dicas)** | `tips.py` | 828 | `cfg.dashboard.tips_model` | Configurável via `dashboard.tips_model` |
| **Sumário de sessão** | `dashboard/handlers/sessions.py` | 995 | `_SUMMARIZE_MODEL = "auto"` | Resumo de histórico |
| **Contradições de cron** | `dashboard/handlers/cron.py` | 72 | `_CONTRADICTION_MODEL = "auto"` | Valida cron jobs |
| **STT (voz)** | `dashboard/stt_stream.py` | 68 | `_ENDPOINT_MODEL = "auto"` | Transcrição de voz |
| **Agente CC fallback** | `agent.py` | 189 | `_BACKGROUND_CC_MODEL = "claude-sonnet-4.6"` | ⚠️ **Hardcoded** — só usado se backend for `claude_code` |

**Ação necessária:** `_BACKGROUND_CC_MODEL` é o único modelo hardcoded que escapa do `"auto"` — mas só é ativado quando `is_claude_backend`. Com opencode, nunca será atingido.

---

## 4. Knowledge extraction model

| Campo | Localização | Valor padrão | Configurável via |
|---|---|---|---|
| `knowledge.extraction_model` | `src/kiro_crew/config/loader.py:2106` | `""` (herda `agent.model`) | `config.json` → `knowledge.extraction_model` |

**Cadeia de resolução** (`src/kiro_crew/agent.py:3101-3111`):
```
knowledge.extraction_model → agent.model → "auto"
```

O knowledge indexer usa um **pool de workers ACP** (não um subprocess separado). O modelo é o mesmo do chat principal a menos que `knowledge.extraction_model` seja explicitamente setado.

**Configurar para modelo mais barato:**
```json
{
  "knowledge": {
    "extraction_model": "litellm/gemma-4-31b"
  }
}
```

---

## 5. Tips model (configurável via dashboard)

| Campo | Localização | Valor padrão | Configurável via |
|---|---|---|---|
| `dashboard.tips_model` | `src/kiro_crew/config/loader.py:6198` | `"auto"` | `config.json` → `dashboard.tips_model` |

Único campo de modelo no namespace `dashboard`. Lido em `tips.py:828`.

---

## 6. Listing de modelos disponíveis (`/api/models`)

**Arquivo:** `src/kiro_crew/dashboard/handlers/agents.py:915`  
**Endpoint:** `GET /api/models`

### Como funciona com kiro-cli (atual):
1. Spawn `kiro-cli chat --list-models --format json`
2. Retorna lista de modelos da conta Kiro/Bedrock
3. Frontend popula o seletor

### Como funciona com opencode:
O endpoint ainda chama `kiro-cli --list-models` (via `_resolve_kiro_bin_for_spawn`). Isso **não funciona** com opencode pois nosso launcher não implementa `chat --list-models`.

**Ação necessária para opencode:** O launcher `opencode-acp-launcher.cmd` precisa suportar `chat --list-models --format json` retornando os modelos do LiteLLM. Ou o handler precisa detectar o backend opencode e usar uma rota alternativa (ex: chamar diretamente o opencode REST API).

**Workaround atual:** O endpoint retorna 503 com `"error": "kiro binary not resolved"` quando o launcher não suporta `--list-models`, mas o picker do dashboard mostra apenas `"auto"` como fallback — o que funciona.

---

## 7. Model registry (`model_registry.json`)

**Arquivo:** `src/kiro_crew/model_registry.py`  
**Dados:** `src/kiro_crew/model_registry.json`

O registry mapeia canonical keys (`sonnet-4.6-1m`) → provider IDs Bedrock (`global.anthropic.claude-sonnet-4-6[1m]`). É específico para `claude_code` backend.

Com opencode, o registry é **irrelevante** para seleção de modelos. Os IDs de modelo são passados diretamente como strings (ex: `"litellm/minimax-m3"`). O registry só é consultado por:
- `model_window()` — tamanho do contexto (retorna `None` para modelos desconhecidos, usa 1M como fallback)
- `canonicalize_for_provider()` — normaliza o nome para display

**Impacto:** Os modelos opencode aparecem com janela `None` → fallback para 1M tokens. Isso é correto para MiniMax-M3 que tem contexto grande.

---

## 8. Resolve model flow (ACP)

**Arquivo:** `src/kiro_crew/acp/client.py:1261`

```python
def resolve_usable_model(preferred: str, advertised: Sequence[str] | None) -> str:
    # preferred = "auto" → send "auto" se advertised inclui "auto"
    # preferred = "auto" → send "" (herda default do backend) se não advertised
    # preferred = "litellm/minimax-m3" → envia se no advertised
    # preferred = id não anunciado → raise AcpModelUnavailable
```

**Com opencode:** O opencode anuncia seus modelos via `session/new` response. Se o modelo não estiver na lista anunciada, KiroCrew levanta erro. Para evitar isso ao setar um modelo específico, o opencode precisa listá-lo no `initialize` response.

---

## 9. Compaction model

A compaction (auto-summary quando o contexto atinge 90%) não tem config de modelo própria — usa o modelo da sessão atual. Sem override separado.

**Arquivo:** `src/kiro_crew/acp/session_handle.py` — chama `set_model` na sessão existente.

---

## 10. Resumo: o que configurar para opencode

### `config.json` mínimo funcional (já feito em `~/.kiro/crew-opencode/config.json`):
```json
{
  "agent": {
    "model": "auto",
    "acp_backend": "opencode"
  }
}
```

### Configuração ideal para aproveitar modelos diferentes:
```json
{
  "agent": {
    "model": "auto",
    "acp_backend": "opencode",
    "role_models": {
      "background": "litellm/gemma-4-31b",
      "subagent": "litellm/minimax-m3"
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

---

## 11. Trabalho restante para modelo picking completo

| Problema | Impacto | Solução |
|---|---|---|
| `/api/models` retorna 503 com opencode | Picker mostra só "auto" | Implementar `chat --list-models` no launcher, ou adicionar rota alternativa que lê os modelos do opencode |
| `model_registry.json` não conhece modelos opencode | Contexto sempre 1M (ok) | Adicionar entradas de `litellm/*` ao registry com seus context windows reais |
| `_BACKGROUND_CC_MODEL` hardcoded | Só ativo com `claude_code`, não afeta opencode | Sem ação necessária |

O maior gap é o **model picker no dashboard**. Com o launcher atual, o usuário não consegue selecionar modelos pela UI — precisa editar `config.json` manualmente.
