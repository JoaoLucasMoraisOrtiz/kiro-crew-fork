# Análise Arquitetural do KiroCrew — LLM, Knowledge & Loops

Data: 2026-08-15
Fonte: Exploração direta do código-fonte em `kiro_crew` (Python package) e configurações em `~/.kiro/crew/`.

---

## 1. Como os modelos LLM são usados

O KiroCrew usa LLMs em **múltiplas camadas**:

### 1.1 Camada Principal — Chat/Agent (ACP)

O modelo primário é invocado via o protocolo **ACP** (Agent Communication Protocol), que é um wrapper JSON-RPC sobre um processo `kiro-cli`. A arquitetura:

```
User Message → Gateway (Python) → AcpProvider → AcpSessionHandle → kiro-cli (subprocess) → Bedrock API
```

- Cada sessão (chat slot, canal Slack, CLI) ganha uma instância `LLMProvider` (implementação `AcpProvider`)
- O processo `kiro-cli` (binário Kiro/Claude Code) é mantido como subprocess com comunicação JSON-RPC via stdin/stdout
- Suporta multiplexação: um `AcpRuntime` gerencia múltiplas `AcpSessionHandle` no mesmo processo
- Pool de sessões quentes: 2 processos pré-aquecidos (`pool_size: 2`) com TTL de 30min (`pool_ttl_secs: 1800`)

### 1.2 Camada de Knowledge — Extraction (LLM Pool)

A Knowledge Library tem seu próprio **worker pool de LLM** separado do chat:

```
Document → Chunker → LLM Pool (3 workers) → Entity Extraction JSON → Graph Construction
```

- Pool de 3 workers AcpClient paralelos (round-robin)
- Usa o agent `kirocrew-knowledge` (Claude Haiku 4.5 — 0.4x rate)
- Workers são reciclados a cada 50% do contexto OU 20 chamadas (`WORKER_RECYCLE_PCT=50`, `WORKER_RECYCLE_CALLS=20`)
- TTL idle de 300s — após 5min sem uso o pool escala a zero

### 1.3 Modelos Suportados (Model Registry)

O `model_registry.json` define o mapeamento canonical → provider:

| Canonical Key | Provider ID (Bedrock) |
|---|---|
| `opus-4.8-1m` | `global.anthropic.claude-opus-4-8[1m]` |
| `fable-5-1m` | `global.anthropic.claude-fable-5[1m]` |
| `opus-4.7-1m` | `global.anthropic.claude-opus-4-7[1m]` |
| `sonnet-4.6-1m` | `global.anthropic.claude-sonnet-4-6[1m]` |

Além dos modelos Anthropic, o `model_windows.json` lista janelas para modelos terceiros:
- `deepseek-3.2`: 164K tokens
- `minimax-m2.5` / `minimax-m2.1`: 196K tokens
- `glm-5`: 200K tokens
- `qwen3-coder-next`: 256K tokens
- `auto`: 1M tokens (seleção dinâmica server-side)

---

## 2. Provider do LLM — Conexão e Segundo Provider

### 2.1 Provider Atual: ACP (Agent Communication Protocol)

```json
"provider": "acp"   // em config.json → agent.provider
```

A conexão funciona assim:

1. **Gateway Python** (`kiro_crew`) roda como daemon local
2. **Spawna `kiro-cli`** como subprocess (um binário que implementa o protocolo ACP)
3. **kiro-cli conecta ao Bedrock** (AWS) usando credenciais locais (`~/.aws/`)
4. A comunicação é JSON-RPC bidirecional via pipes (stdin/stdout do subprocess)

O `kiro-cli` é o "adapter" — ele traduz JSON-RPC ↔ API Anthropic/Bedrock.

### 2.2 Fluxo de Autenticação

```
Gateway → spawns kiro-cli → kiro-cli reads AWS credentials → connects to Bedrock → streams responses back
```

- Credenciais ficam em `~/.aws/` (o sandbox warning no log confirma que não há isolação de credenciais no Windows)
- O provider id usa prefixo `global.anthropic.*` = Bedrock cross-region inference

### 2.3 Seria possível criar um segundo provider?

**Sim, mas com limitações.** A arquitetura tem uma interface `LLMProvider` (ABC) com implementações:

```python
class LLMProvider(ABC):
    async def start(self) -> None
    async def shutdown(self) -> None
    async def stream(self, message: str) -> AsyncIterator[LLMEvent]
    async def approve_tool(self, request_id, *, always=False) -> None
    async def reject_tool(self, request_id) -> None
    def context_usage_pct(self) -> float
```

O diretório `providers/` contém:
- `base.py` — ABC interface
- `acp.py` — A única implementação real (ACP via kiro-cli)

**Para adicionar um segundo provider** (ex: OpenAI, LiteLLM):
- Implementar a interface `LLMProvider`
- O desafio: o `AcpProvider` não é apenas um wrapper de LLM — ele encapsula **MCP servers**, **tool approval**, **compaction**, **session state**, etc.
- Um provider "puro HTTP" (OpenAI-compatible) precisaria reimplementar toda a orquestração de ferramentas que hoje vive dentro do kiro-cli
- A rota mais viável seria configurar o kiro-cli para apontar para um backend diferente (o kiro-cli parece suportar múltiplos backends via seus modelos), mas isso é limitado pelo que o binário suporta

**Na prática**: o `model_windows.json` já lista modelos não-Anthropic (DeepSeek, MiniMax, GLM, Qwen), sugerindo que o kiro-cli backend JÁ suporta múltiplos providers — a seleção acontece no nível do modelo (`"model": "deepseek-3.2"` no config), não no nível do provider Python.

---

## 3. Outras utilizações do LLM além de Chats e Tasks

### 3.1 Knowledge Library — Entity Extraction
- Pool dedicado de 3 workers (Haiku 4.5)
- Extrai entidades, relações, categoria, sumário de cada chunk de documento
- Custo: ~0.4 créditos por chunk

### 3.2 Tips System
- Modelo configurável via `dashboard.tips_model` (default: `"auto"`)
- Gera dicas contextuais periódicas (a cada 6h) baseadas no perfil e uso do usuário
- Usa cadência com decay (`tips_recency_decay: 0.6`) e exploração (`tips_explore_ratio: 0.2`)

### 3.3 Skills Auto-Detection & Judge
- `skills.judge_model: "auto"` — julga se uma sessão tem padrão repetível para virar skill
- `skills_dedupe.py` — usa LLM para comparar skills candidatas contra existentes
- Threshold de similaridade: 0.85

### 3.4 Session Digest / History Summarization
- `session_digest.py` — sumariza sessões para memória episódica
- `history.py` — mantém log consolidado com resumos

### 3.5 Workflow Authoring
- `workflow_author` — converte intent em natural language para script Python executável
- Usa o mesmo backend ACP

### 3.6 Heartbeat Agent
- Agent dedicado (`kirocrew-heartbeat`) roda periodicamente
- Usa Claude Sonnet 4.6 (`cc_model: "claude-sonnet-4.6"`)
- Executa tarefas de polling/monitoramento

### 3.7 Embeddings (Local, Sem LLM Cloud)
- **Qwen3-Embedding-0.6B** (GGUF, 639MB)
- Roda **in-process** via llama-cpp-python vendored
- Zero custo cloud — embedding 100% local
- Usado pela Knowledge Library e Vector Memory

---

## 4. Sistema de Indexação de Conhecimento

### 4.1 Pipeline de Ingestão

```
Arquivo/URL → Reader → Chunker (400 tok, overlap 100) → LLM Extraction → Graph + Embeddings → SQLite
```

### 4.2 Chunking
- Separadores recursivos: `\n\n` → `\n` → ` `
- ~400 tokens por chunk, 100 tokens overlap
- Cap: 50 chunks por arquivo
- Suporta: plain text, markdown, .org, PDF (pdfplumber), DOCX (python-docx)

### 4.3 Extração (LLM)
- Cada chunk → JSON com: `title, entities[], relations[], category, summary`
- Entidades: nome + tipo + descrição
- Relações: source → target + tipo (owns/uses/works_on/part_of/calls/depends_on)
- 3 workers paralelos

### 4.4 Construção do Grafo
- **Nodes** = entidades (dedup case-insensitive)
- **Edges** = relações direcionadas intra-chunk
- **Cross-chunk** = implícito via nomes compartilhados (sem LLM extra)
- **Mentions** = link item↔entidade para retrieval

### 4.5 Retrieval (3-way RRF)
1. **FTS5** — busca keyword no SQLite
2. **Graph Traversal** — 1-2 hops a partir de entidades matching
3. **Vector Similarity** — coseno no embedding (quando disponível)
- Fusão: Reciprocal Rank Fusion (RRF)

### 4.6 Storage
- SQLite: `knowledge.db` (9.4MB no seu sistema)
- Tabelas: `sources`, `items` (chunks), `entities`, `entity_relations`, `mentions`
- Embeddings: coluna BLOB na tabela items

### 4.7 Connectors
- `local_folder.py` — monitora diretórios locais
- `folder_watcher.py` — watch filesystem changes
- `artifact_ingest.py` — auto-ingere artifacts salvos
- `agent_source.py` / `agent_fetch.py` — sources adicionadas pelo agente

---

## 5. Loops de Interação com o Agente

### 5.1 AutoNudge — Self-Prompting Loop

O mecanismo principal de autonomia. Estado em `autonudge.json`:

```json
{
  "id": "e9e52c9b",
  "slot_key": "chat-4-1786755259",
  "message": "...",
  "idle_secs": 30,
  "max_cycles": 0,         // 0 = ilimitado
  "cycle_count": 1,
  "active": true,
  "stop_sentinel_path": ".../.stop-chat-4-..."
}
```

**Funcionamento:**
1. Agente completa um turno → evento `HOOK_EVENT_STOP`
2. Timer idle arma (`idle_secs`, min 15s, max 24h)
3. Se nenhum input humano chegar → injeta `message` como próximo turno
4. Mensagem aparece como `[auto-nudge cycle N]`
5. Repete até: `max_cycles` atingido, sentinela STOP criado, ou agente chama `autonudge_stop`

**Channel-bound loops** (Slack/Discord): rodam em intervalo fixo (sem hooks de turno).

### 5.2 Monitor Loop (`monitor_start`)
- Variante do AutoNudge para monitoramento
- Agente verifica condição → reporta mudanças → loop continua
- `monitor_update` permite alterar instruções sem reiniciar

### 5.3 Cron Jobs (`cron_*`)
- Jobs agendados com expressão cron, `every N seconds`, ou `at_time`
- Cada execução spawna uma sessão de agente
- History persistida em `cron-history/`

### 5.4 Sub-agents (`spawn_run` / `spawn_sub_agents`)
- Até 3 concorrentes (excedente em fila automática)
- `spawn_run`: fire-and-forget com completion event
- `spawn_sub_agents`: síncrono, bloqueia até completar
- `spawn_continue`: continua contexto de sub-agente prévio
- `spawn_steer`: injeta mensagem em sub-agente rodando

### 5.5 Session Lifecycle
```
New message → get_or_create(session_key) → acquire semaphore → prompt → stream events → release
```
- Semáforo por sessão serializa mensagens
- Warm pool mantém processos pré-prontos
- Reciclagem após 6h ou 500MB RSS

---

## 6. Otimização de Utilização de Tokens

### 6.1 Auto-Compaction (Principal)

Configurado em `session.autocompact_pct: 90.0` (default 90%):

```
Turno completa → mede context_usage_pct → se >= 90% → /compact in-place
```

- **In-place**: o kiro-cli sumariza a conversa sem matar a sessão
- **Fallback**: se compact falha → recicla a sessão (mata e recria)
- **Circuit breaker**: 5 falhas consecutivas → force-reset
- **Cooldown**: backoff após falha para não retry a cada turno

### 6.2 Context Windows Inteligentes

O `model_windows.json` configura limites por modelo:
- `auto`: 1M tokens (modelo com janela máxima)
- Claude Sonnet 4.6: 1M tokens  
- Outros (Opus, Haiku, DeepSeek): 200K tokens

### 6.3 Completion Keep (Sub-agents)
```json
"completion_keep": "both",
"completion_keep_chars": 3000
```
- Sub-agentes completados enviam apenas head+tail (3000 chars) ao pai
- Full transcript fica em disco (`result.txt`, cap 512KB)
- Evita explodir o contexto do orquestrador

### 6.4 Context Blocks & Memory Budget
- `context_blocks.py` — monta o bloco de contexto injetado (memória, history, lessons, episodic)
- Episódic memory: máx 8 resultados (`episodic_max_results: 8`)
- History idle: consolida após 3h sem atividade
- Summary: 200 palavras por sub-agente (`RESULT_SUMMARY_WORDS = 200`)

### 6.5 Knowledge Worker Recycling
- Pool workers reciclam conversa a 50% contexto ou 20 chamadas
- Evita auto-compaction custosa (que é uma chamada LLM de sumarização cobrada)

### 6.6 Streaming & Early Exit
- Todos os providers usam streaming (não aguardam resposta completa)
- Cancel via `approve_tool`/`reject_tool` pode abortar turno
- `chat_turn_timeout_secs: 7200` (2h hard cap por turno)

### 6.7 Model Selection (Auto)
- `"model": "auto"` — server-side routing dinâmico
- Seleciona modelo por complexidade da tarefa
- Tips usam modelo separado (`tips_model`)
- Heartbeat usa Sonnet fixo (mais barato que Opus)

---

## Sumário Executivo

| Aspecto | Detalhe |
|---------|---------|
| **Provider** | ACP via kiro-cli → AWS Bedrock (Anthropic) |
| **Protocolo** | JSON-RPC sobre subprocess pipes |
| **Modelos** | Claude Opus 4.8, Sonnet 4.6, Fable 5 (+ DeepSeek, MiniMax, Qwen via model routing) |
| **Knowledge LLM** | Haiku 4.5 (0.4x rate), pool de 3 workers |
| **Embeddings** | Qwen3-Embedding-0.6B local (llama-cpp, zero cloud cost) |
| **Compaction** | Auto a 90% contexto, in-place com fallback recycle |
| **Loops** | AutoNudge (self-prompt), Monitor, Cron, Sub-agents |
| **Segundo provider** | Viável via novos modelos no model registry (kiro-cli backend), não via provider Python separado |
