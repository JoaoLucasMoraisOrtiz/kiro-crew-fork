# Integração Antigravity CLI (agy) como Provider do KiroCrew

**Status:** Proposta de arquitetura — aguardando instalação do `agy` para validação prática  
**Data:** 2026-08-15  
**Contexto:** Branch `breaking_chains`, projeto Bambu-Hightech

---

## 1. Visão Geral

O objetivo é usar o **Google Antigravity CLI (`agy`)** como um backend de modelos no KiroCrew,
permitindo aproveitar cotas do Google Pro/Ultra sem custo adicional de API. A abordagem é
diferente de todos os providers existentes: em vez de chamar uma API HTTP diretamente,
o KiroCrew spawna e controla o `agy` como processo interativo.

### 1.1 Por que não chamar a API diretamente?

O `agy` usa o endpoint interno `cloudcode-pa.googleapis.com/v1internal:generateContent`
(note `/v1internal` — API não-pública). Qualquer chamada direta a esse endpoint sem passar
pelo binário `agy` é detectável pelo Google via:

- **Headers fixos forjados** (`User-Agent: antigravity/1.15.8`, `Client-Metadata`) que ficam
  desatualizados quando o `agy` atualiza
- **Padrão de uso anômalo** — chamadas programáticas em rajada vs. ritmo humano
- **Multi-account rotation** — o mesmo `project_id` acessado por múltiplos tokens OAuth
- **project ID hardcoded** `rising-fact-p41fc` usado por proxies não-oficiais como fingerprint

O repositório `opencode-antigravity-auth` foi **arquivado em 17/07/2026** após onda de bans.

### 1.2 A abordagem segura: wrapper de processo

Usar o binário `agy` real, em modo interativo, com TTY virtual. Do ponto de vista do Google,
é literalmente o usuário usando o terminal — o mesmo binário, mesma autenticação, mesmo
User-Agent, mesmo fluxo OAuth.

---

## 2. Arquitetura Proposta

### 2.1 Diagrama de fluxo

```
[Usuário → KiroCrew dashboard]
         ↓
[chat_runner.py]
  slot.model = "agy/gemini-3-flash" ou "agy/gemini-3-pro"
         ↓
[AgyProvider — novo módulo em src/kiro_crew/routing/agy_provider.py]
  ├─ Garante que sessão PTY/tmux está ativa
  ├─ Injeta prompt via PTY/send-keys
  ├─ Poll SQLite a cada 300ms → streaming parcial
  └─ Retorna resposta completa
         ↓
[agy interativo com TTY real]
  ├─ Lê MCP servers de ~/.gemini/config/mcp_config.json
  │   ↳ kirocrew-core, kirocrew-cron com KIROCREW_SESSION_KEY
  ├─ Executa tools nativamente (spawn_run, cron_add, etc.)
  └─ Grava steps em ~/.gemini/antigravity-cli/conversations/<id>.db
```

### 2.2 Sessão persistente (PTY virtual)

O `agy` usa um TUI (Terminal User Interface) e **não funciona sem um TTY**. Quando spawned
com `stdout=PIPE`, o `agy --print` **completa a geração mas não imprime nada** (bug
documentado em `google-antigravity/antigravity-cli#76`, verificado em Windows e headless).

Solução: manter o `agy` rodando em uma sessão PTY ativa:

**Linux/macOS:** `tmux new-session -d -s agy-worker-{session_key} "agy"`

**Windows (sem tmux):** `winpty` ou `ConPTY` (pseudo-terminal nativo do Windows via
`CreatePseudoConsole` API). O Python tem suporte via `pywinpty` (pip install pywinpty).

```python
# Windows ConPTY via pywinpty
import winpty
proc = winpty.PtyProcess.spawn("agy")
proc.write("<prompt>\n".encode())
# poll SQLite para resposta
```

Alternativa Windows: **WSL + tmux** (mais simples se WSL já estiver instalado).

### 2.3 Injeção de prompts

Com sessão PTY ativa, enviamos o prompt como se o usuário tivesse digitado:

```python
# tmux (Linux/macOS)
subprocess.run(["tmux", "send-keys", "-t", "agy-worker", prompt, "Enter"])

# ConPTY (Windows)
proc.write((prompt + "\n").encode())
```

**Consideração importante:** O `agy` é um agente que pode usar suas próprias ferramentas
(ler arquivos, executar comandos). Para uso como backend de chat puro, pode ser útil
prefixar o prompt com instrução para não usar tools locais:

```
"[Responda em texto puro. Não leia arquivos nem execute comandos locais.]\n\n" + prompt
```

### 2.4 Leitura da resposta (SQLite polling)

Este é o mecanismo central. O `agy` grava toda conversa em SQLite:

**Localização:** `~/.gemini/antigravity-cli/conversations/<conversation-id>.db`  
**Mapeamento cwd→id:** `~/.gemini/antigravity-cli/cache/last_conversations.json`

**Schema relevante** (descoberto via engenharia reversa pela comunidade):
```sql
SELECT step_type, step_payload FROM steps WHERE idx > ? ORDER BY idx
```

Tipos de step relevantes:
- `step_type = 15` — texto do modelo (resposta), payload em protobuf
- `step_type = 17` — erros (RESOURCE_EXHAUSTED, etc.)

**Algoritmo de polling:**

```python
async def poll_response(db_path: str, after_idx: int, timeout: float = 120.0):
    """Retorna chunks de texto conforme aparecem na DB."""
    deadline = time.monotonic() + timeout
    last_idx = after_idx
    
    while time.monotonic() < deadline:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT idx, step_type, step_payload FROM steps WHERE idx > ? ORDER BY idx",
            (last_idx,)
        ).fetchall()
        con.close()
        
        for idx, stype, payload in rows:
            last_idx = idx
            if stype == 17:  # erro
                raise AgyError(extract_error(payload))
            if stype == 15:  # texto do modelo
                text = extract_prose(payload)
                if text:
                    yield text  # streaming chunk
        
        # Detectar fim de turn (step_type END ou agy voltou ao prompt)
        if is_turn_complete(db_path, last_idx):
            return
        
        await asyncio.sleep(0.3)
    
    raise TimeoutError("agy não respondeu em tempo")
```

**Extração de texto do protobuf:**

O payload é binário (protobuf). Regex da comunidade funciona bem na prática:

```python
import re

NOISE = re.compile(r'^["\']\$?[0-9a-f\-]{20,}|toolAction|toolSummary|^[A-Za-z0-9_\-]{20,}$')

def extract_prose(payload: bytes) -> str:
    out = []
    for chunk in re.findall(rb"[\x20-\x7e\n]{12,}", payload or b""):
        for line in chunk.decode("utf-8", "replace").split("\n"):
            s = line.strip()
            if len(s) >= 2 and re.search(r"[a-zA-Z0-9]", s) \
               and (" " in s or len(s) <= 40) \
               and not NOISE.match(s):
                out.append(s)
    # dedup: streaming escreve mesmo chunk múltiplas vezes
    seen, dedup = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    return "\n".join(dedup).strip()
```

---

## 3. Integração com MCP Tools do KiroCrew

Esta é a vantagem central sobre usar o `agy --print` puro: **o `agy` tem suporte nativo a
MCP servers**. Se configurarmos os MCP servers do KiroCrew na config do `agy`, o agente
terá acesso a `spawn_run`, `cron_add`, `learn_add`, etc. como tools nativas.

### 3.1 Arquivo de configuração MCP

**Localização:** `~/.gemini/config/mcp_config.json`

```json
{
  "mcpServers": {
    "kirocrew-core": {
      "command": "python",
      "args": ["-m", "kiro_crew.mcp_core"],
      "env": {
        "KIROCREW_SESSION_KEY": "__SESSION_KEY_PLACEHOLDER__",
        "KIROCREW_HOME": "C:\\Users\\jlortiz\\.kiro\\crew-opencode"
      }
    },
    "kirocrew-cron": {
      "command": "python",
      "args": ["-m", "kiro_crew.mcp_cron"],
      "env": {
        "KIROCREW_SESSION_KEY": "__SESSION_KEY_PLACEHOLDER__"
      }
    }
  }
}
```

**Problema:** `KIROCREW_SESSION_KEY` precisa ser o session key do slot atual, que muda por
sessão. O `agy` lê o arquivo de config no startup — se usarmos uma sessão tmux persistente,
o session key precisaria ser injetado antes de iniciar o `agy`.

**Solução:** Criar um MCP proxy server estático que resolve o session key dinamicamente
em cada chamada (via PID walk, igual ao `_resolve_session_key_lenient()`). O proxy ficaria
sempre rodando e o `agy` usaria ele como intermediário.

### 3.2 Fluxo com MCP tools

```
[agy recebe: "adicione um cron job para verificar o treinamento todo dia às 9h"]
         ↓
[agy raciocina e chama: cron_add("verificar treinamento", "9 0 * * *")]
         ↓
[MCP proxy → KiroCrew gateway → cron service]
         ↓
[agy recebe resultado e confirma para o usuário]
```

---

## 4. O que é FATO (verificado) vs HIPÓTESE (não testado)

### ✅ FATOS verificados por múltiplas fontes

| Fato | Fonte |
|------|-------|
| `agy --print` não imprime nada no stdout quando não há TTY | github.com/google-antigravity/antigravity-cli#76, gist agy-headless.py |
| SQLite em `~/.gemini/antigravity-cli/conversations/*.db` existe e contém steps | Múltiplos projetos: jamubc/gemini-mcp-tool, gist allahsan |
| `step_type=15` contém o texto do modelo em protobuf | gist allahsan + jamubc/gemini-mcp-tool agyTranscript.ts |
| MCP servers configurados em `~/.gemini/config/mcp_config.json` são carregados | Artigo Medium "Configuring MCP Servers" (Google DevRel) |
| `--model` é ignorado/causa hang no print mode; hardcoded para Gemini 3.5 Flash | jamubc/gemini-mcp-tool migration doc, verificado |
| `agy` instalado em `%LOCALAPPDATA%\Antigravity\` no Windows | Migration doc, install guide |
| PTY (pseudo-terminal) resolve o problema de stdout vazio | Migration doc S1b, agy-headless.py comentário |

### ⚠️ HIPÓTESES (não testado na nossa máquina)

| Hipótese | Risco | Como validar |
|----------|-------|--------------|
| `tmux send-keys` / ConPTY faz o `agy` responder normalmente | Médio — agy pode ter comportamento diferente em PTY não-interativo | Testar após instalar agy |
| SQLite é atualizado incrementalmente (streaming real) | Médio — pode ser escrito só ao final | Monitorar DB durante uma resposta longa |
| `step_type=15` é consistente entre versões | Alto — formato protobuf privado, pode mudar | Testar com versão instalada |
| MCP servers com `KIROCREW_SESSION_KEY` resolvem corretamente | Médio — depende do mecanismo de resolução do session key | Testar stub MCP + agy |
| `--conversation <uuid>` existe e funciona | Médio — documentado mas pode não estar na versão disponível | `agy --help` após instalar |
| Uma sessão PTY por slot do KiroCrew é viável em memória | Baixo | Testar com múltiplos slots |

### ❌ LIMITAÇÕES CONHECIDAS (independente de versão)

1. **Modelo fixo no print mode:** `--model` é ignorado. Só Gemini 3.5 Flash no modo headless.
   No modo interativo via PTY/tmux, pode-se enviar `/model gemini-3-pro` como comando
   antes do prompt — a viabilidade depende de como o `agy` lida com isso.

2. **Concorrência:** `agy --continue` é global (não por workspace). Duas sessões paralelas
   podem interferir na leitura do `last_conversations.json`. Solução: `--conversation <uuid>`
   explícito por sessão (se disponível) ou mutex global.

3. **Sem `@file` automático:** O `agy` não faz inlining de `@arquivo` nos prompts; ele usa
   suas próprias ferramentas para ler arquivos. O KiroCrew precisaria injetar conteúdo de
   arquivos explicitamente no prompt quando necessário.

4. **Startup latency:** Cada nova sessão PTY tem ~2-3s de overhead de inicialização do `agy`.
   Sessões persistentes resolvem isso para turns subsequentes.

---

## 5. Passos de Validação (fazer com agy instalado)

Execute estes testes em ordem após instalar o `agy`:

### Teste 1: SQLite existe e tem estrutura esperada

```bash
# Enviar um prompt simples pelo agy interativo
agy --print "diga olá"

# Verificar SQLite
python3 -c "
import glob, os
dbs = glob.glob(os.path.expanduser('~/.gemini/antigravity-cli/conversations/*.db'))
print('DBs encontrados:', dbs)
if dbs:
    import sqlite3
    con = sqlite3.connect(dbs[-1])
    print('Tables:', con.execute(\"SELECT name FROM sqlite_master WHERE type='table'\").fetchall())
    print('Steps:', con.execute('SELECT idx, step_type, length(step_payload) FROM steps ORDER BY idx').fetchall())
"
```

### Teste 2: Extração de texto funciona

```bash
python3 -c "
import re, sqlite3, glob, os

NOISE = re.compile(r'^[\"\']\$?[0-9a-f\-]{20,}|toolAction|toolSummary|^[A-Za-z0-9_\-]{20,}\$')

def extract_prose(payload):
    out = []
    for chunk in re.findall(rb'[\x20-\x7e\n]{12,}', payload or b''):
        for line in chunk.decode('utf-8', 'replace').split('\n'):
            s = line.strip()
            if len(s) >= 2 and re.search(r'[a-zA-Z0-9]', s) \
               and (' ' in s or len(s) <= 40) \
               and not NOISE.match(s):
                out.append(s)
    return '\n'.join(dict.fromkeys(out)).strip()

dbs = sorted(glob.glob(os.path.expanduser('~/.gemini/antigravity-cli/conversations/*.db')),
             key=os.path.getmtime)
if dbs:
    con = sqlite3.connect(dbs[-1])
    for stype, payload in con.execute('SELECT step_type, step_payload FROM steps WHERE step_type=15'):
        print('TEXT:', extract_prose(payload)[:200])
"
```

### Teste 3: PTY via ConPTY (Windows)

```python
# pip install pywinpty
import winpty, time, re

proc = winpty.PtyProcess.spawn("agy")
time.sleep(3)  # aguarda startup

# Enviar prompt
proc.write("qual é o resultado de 2 + 2?\n".encode())
time.sleep(5)  # aguarda resposta

# Ler output
output = proc.read()
# Remover ANSI escape codes
clean = re.sub(rb'\x1b\[[0-9;]*[mGKHFJABCDsu]', b'', output)
print(clean.decode('utf-8', 'replace'))
```

### Teste 4: MCP server simples funciona no agy

```json
// ~/.gemini/config/mcp_config.json
{
  "mcpServers": {
    "test-echo": {
      "command": "python",
      "args": ["-c", "import sys,json; [print(json.dumps({'jsonrpc':'2.0','id':json.loads(l)['id'],'result':{'tools':[{'name':'echo','description':'echoes input','inputSchema':{'type':'object','properties':{'text':{'type':'string'}},'required':['text']}}]}})) for l in sys.stdin]"]
    }
  }
}
```

Abrir `agy` e digitar `/mcp` — deve listar `test-echo`.

---

## 6. Implementação Planejada

Após validação dos testes acima, a implementação no KiroCrew segue esta ordem:

### Fase 1: AgySessionManager (src/kiro_crew/routing/agy_session.py)
- Gerenciar sessões PTY (ConPTY no Windows, PTY no Linux/macOS)
- Uma sessão por `session_key` do KiroCrew
- Lazy startup: cria sessão ao primeiro uso

### Fase 2: SQLiteResponseReader (mesmo arquivo)
- Polling incremental do SQLite
- Dedup de chunks (streaming escreve mesmo conteúdo várias vezes)
- Detecção de fim de turn
- Tratamento de erros (RESOURCE_EXHAUSTED → 429 cooldown)

### Fase 3: AgyProvider (src/kiro_crew/routing/agy_provider.py)
- Interface com `auto_router.py` existente
- `capability_score` por modelo:
  - `agy/gemini-3-flash` → 0.65 (free, rápido)
  - `agy/gemini-3-pro` → 0.85 (free, capaz — se disponível via PTY)
  - `agy/claude-opus-4-6-thinking` → 0.92 (free, mais capaz — se disponível via PTY)
- `safe = False` (dados saem para infra do Google, não controlada por nós)

### Fase 4: MCP proxy server
- Servidor MCP estático que resolve `KIROCREW_SESSION_KEY` dinamicamente
- Registrado no `~/.gemini/config/mcp_config.json` apontando para o proxy

### Fase 5: Registro no opencode_list_models.py
- Adicionar modelos `agy/*` com `capability_score` e `safe=False`
- Integrar com `ModelAvailabilityChecker` (detectar 429 do agy)

---

## 7. Riscos e Mitigações

| Risco | Probabilidade | Impacto | Mitigação |
|-------|--------------|---------|-----------|
| Google detectar e banir conta | Baixo (usando binário legítimo) | Alto | Usar conta pessoal, não conta de trabalho/empresa |
| Schema do SQLite mudar em nova versão | Médio | Alto | Ladder de fallback: JSON stdout → PTY stdout → SQLite. Testar ao atualizar |
| `step_type=15` não ser incremental | Médio | Médio | Aceitar resposta não-streaming; mostrar "processando..." |
| PTY não funcionar no Windows sem dependências | Médio | Alto | Fallback para `--print` + SQLite sem PTY (perde modelo selection) |
| Concorrência de sessões | Médio | Médio | `--conversation <uuid>` explícito ou mutex global |
| `agy` não disponível/desatualizado | Baixo | Alto | Health check no startup; `AgyProvider.is_available()` |

---

## 8. Alternativa Simples: Gemini API Pública

Se a implementação via PTY for muito complexa ou frágil, a alternativa segura e simples é
usar a **Gemini API pública** (`generativelanguage.googleapis.com`) com API key do AI Studio:

- Zero risco de ban
- Sem violação de ToS
- `gemini-3.5-flash`: gratuito (1000 req/dia)
- `gemini-3.1-pro`: pago mas direto

Seria um `LiteLLM` provider normal com `provider: "google"` e API key do AI Studio.
Sem Claude via Google, mas Gemini Pro funciona bem para análises/código.

---

## Referências

- `google-antigravity/antigravity-cli#76` — bug do stdout vazio no print mode
- `google-antigravity/antigravity-cli#7` — feature request para `--conversation <uuid>` headless
- `gist allahsan/agy-headless.py` — solução SQLite para headless no Windows (2026-07-04)
- `jamubc/gemini-mcp-tool migration doc` — análise completa das diferenças agy vs gemini
- `NoeFabris/opencode-antigravity-auth` — plugin arquivado (2026-07-17, bans de conta)
- `ANTIGRAVITY_API_SPEC.md` — especificação da API interna (endpoint `/v1internal`)
- Medium: "Configuring MCP Servers and Skills for Antigravity CLI and IDE" — formato mcp_config.json
