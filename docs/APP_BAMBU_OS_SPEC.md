# App: BAMBU-OS Kanban — Especificação de Feature

**Versão:** 2.1 — 18/08/2026  
**Status:** Especificação (validada contra os dois códigos-fonte: bambu-os e Bambu-Hightech)  
**Fonte:** `C:\Users\jlortiz\bambu-os\backend\app\controllers\bot_controller.py`

---

## Visão geral

O App **BAMBU-OS** adiciona ao Bambu-Code uma página de Kanban que espelha as tarefas de um projeto do ERP BAMBU-OS. O usuário configura o projeto que quer monitorar, autentica via token, e pode criar agendamentos para que o Bambu-Code execute autonomamente as tarefas atribuídas a ele.

```
BAMBU-OS (ERP Flask)
  GET /api/bot/tasks-context   ◄──── polling a cada N minutos
  GET /api/bot/projects        ◄──── listagem de projetos para seleção
  POST /api/bot/tasks/criar    ◄──── criação de task
  POST /api/bot/tasks/:id/mover      ◄──── mover card ao concluir
  POST /api/bot/tasks/:id/messages   ◄──── relatório de conclusão

Bambu-Code Agent (local)
  App BAMBU-OS (nova página no dashboard)
    ├── Autenticação (POST /api/bot/token com credenciais)
    ├── Seletor de projeto (via GET /api/bot/projects)
    ├── Board Kanban espelhado
    └── Agendamentos de execução autônoma
```

---

## API do BAMBU-OS — Endpoints reais (verificados no código-fonte)

### Autenticação

```
POST /api/bot/token
Body: { "license_key": "...", "email": "...", "password": "..." }
Resposta: { "token": "hex64chars", "user_email": "..." }
```

O token é temporário (TTL = `BOT_TOKEN_TTL_HOURS`, padrão 168h = 7 dias).
É armazenado no **Redis** (produção) ou em memória (fallback dev).  
Existe também `POST /api/bot/api-key` para token permanente com prefixo `bk_` — a resposta usa a chave `api_key` (não `token`). Ambos os fluxos também persistem o valor em `TenantSettings.whatsapp_crm_token` — atenção para não conflitar com a integração WhatsApp do tenant.

**Implicação para o App:** O App deve renovar o token automaticamente quando expirar, detectando 401 e refazendo o login com as credenciais salvas.

### Todos os endpoints com `@bot_auth`

Todos os endpoints protegidos requerem o header:
```
X-Bot-Token: <token_gerado>
```

O decorator `@bot_auth` injeta `request.bot_tenant_id` e `request.bot_user_id` com base no token.

### Endpoints disponíveis para o App

| Método | Endpoint | Resposta | Notas |
|---|---|---|---|
| `POST` | `/api/bot/token` | `{ token, user_email }` | TTL 7 dias |
| `GET` | `/api/bot/tasks-context` | Array de tasks | Filtra por assignee |
| `GET` | `/api/bot/tasks` | `{ text }` formatado | Com filtro `?responsible_email=` |
| `GET` | `/api/bot/tasks/:id` | `{ text, task }` | Aceita qualquer prefixo do UUID (match via `LIKE 'id%'`) |
| `POST` | `/api/bot/tasks/criar` | `{ text, id, short_id }` | Auto-resolve projeto |
| `POST` | `/api/bot/tasks/:id/mover` | `{ text }` | Por nome da coluna |
| `PATCH` | `/api/bot/tasks/:id/editar` | `{ text }` | title, priority, due_date, description, assignee_email |
| `DELETE` | `/api/bot/tasks/:id` | `{ text }` | Exclui a task |
| `POST` | `/api/bot/tasks/:id/messages` | `{ text, id }` | Comentário no chat da task |
| `GET` | `/api/bot/projects` | Array de projetos | Com columns/final_columns |
| `GET` | `/api/bot/team` | Array de colaboradores | email, cargo, nivel, setores |
| `GET` | `/api/bot/saldo` | `{ text }` | Resumo financeiro |
| `GET` | `/api/bot/vencimentos` | `{ text }` | Parcelas próximos 7 dias |

### Formato de `GET /api/bot/projects` (endpoint que precisávamos!)

```json
[
  {
    "id": "uuid-do-projeto",
    "name": "Absoluta Agro",
    "columns": ["Backlog", "A Fazer", "Em Progresso", "Revisão"],
    "final_columns": ["Concluído", "Cancelado"]
  }
]
```

Este endpoint existe! A spec v1.0 estava errada ao dizer que precisaria ser criado.

### Formato de `GET /api/bot/tasks-context`

```json
[
  {
    "id": "uuid-completo",
    "short_id": "a3f7c2",
    "title": "Implementar autenticação",
    "current_stage": "Em Progresso",
    "pipeline_stages": ["Backlog", "A Fazer", "Em Progresso", "Revisão", "Concluído"],
    "priority": "HIGH",
    "due_date": "2026-08-25"
  }
]
```

**Filtragem por assignee:** Passa `?responsible_email=bambu-code@bambu.os` para filtrar tasks do agente.  
**Sem project_id no filtro:** O endpoint retorna tasks de todos os projetos do tenant. Filtrar por `project_id` deve ser feito no cliente (App).

### Comportamento especial: usuário `bot@bambu.os`

Se o token pertencer a um usuário com email `bot@bambu.os`, **`tasks-context` retorna TODAS as tasks do tenant** (sem filtro por assignee). Isso é o modo admin/bot.  
Para contas normais, retorna apenas tasks do usuário do token.

**Implicação:** Para o App funcionar com filtro de projeto, o usuário que gera o token deve ser um usuário real (não `bot@bambu.os`) ou o App filtra no cliente.

### Formato de `GET /api/bot/tasks/:id`

Retorna **dois formatos** simultâneos:
```json
{
  "text": "📝 *Título da task*\n...",   // texto formatado
  "task": {                              // objeto estruturado
    "id": "uuid",
    "title": "...",
    "priority": "HIGH",
    "description": "...",
    "labels": ["backend"],
    "stage_name": "Em Progresso",
    "due_date": "2026-08-25",
    "project_id": "uuid",
    "project_name": "Nome do Projeto",
    "pipeline_stages": ["..."]
  }
}
```

O campo `task` é o que o executor do App vai usar para montar o prompt do agente.

### Formato de `POST /api/bot/tasks/criar`

```json
{
  "title": "Implementar login BAMBU-CODE",
  "project_id": "uuid",        // opcional — usa primeiro projeto se omitido
  "project_name": "Backend",   // alternativa ao project_id (busca por substring)
  "stage_name": "A Fazer",     // opcional — usa primeira coluna não-final
  "priority": "HIGH",          // LOW|MEDIUM|HIGH|CRITICAL
  "assignee_email": "dev@bambu.tech"  // opcional — usa usuário do token
}
```

O backend é **tolerante**: nunca cria tarefa órfã, sempre resolve projeto/coluna/responsável.

### Formato de `POST /api/bot/tasks/:id/mover`

```json
{ "stage_name": "Em Progresso" }
```

**Importante:** O backend normaliza acentos e gênero para tolerância (ex: "Concluido" encontra "Concluído"). Se a coluna não existe, retorna as disponíveis na mensagem de erro.

### Formato de `POST /api/bot/tasks/:id/messages`

```json
{ "content": "Relatório de execução: implementei X, Y e Z..." }
```

Cria um `Chat` vinculado à task (se não existir) e adiciona uma `Message`. O sender é o usuário do token.

---

## Modelo de dados relevante

```python
class Task:
    id: str (UUID)
    tenant_id: str
    title: str
    due_date: datetime
    estimated_duration: int  # minutos
    script_roteiro: str      # descrição/roteiro HTML
    priority: Priority       # LOW|MEDIUM|HIGH|CRITICAL
    current_stage_id: str
    project_id: str
    whatsapp_chat_id: str    # vinculação com WhatsApp
    
    # Relacionamentos
    current_stage: Stage     # tem .name, .is_final, .pipeline
    assignees: [TaskAssignee]  # tem .is_owner, .user.email
    labels: [TaskLabel]
    subtasks: [TaskSubtask]  # tem .title, .is_done

class Stage:
    name: str
    order: int
    is_final: bool
    pipeline_id: str
    pipeline: Pipeline → stages: [Stage]
```

---

## Componentes a construir

### 1. Backend do App (`src/kiro_crew/apps/builtins/bambu_os/`)

#### 1a. Configuração (`config.py`)
Persiste em **dois arquivos** (segredos nunca vão no `config.json` — ver aviso abaixo):

**Config não-sensível** — `KIROCREW_HOME/apps/bambu-os/data/config.json`:
```python
{
  "bambu_base_url": "https://app.bambuagromarketing.tech/bambu-os",
  "project_id": "uuid-do-projeto",
  "project_name": "Absoluta Agro",
  "assignee_email": "bambu-code@bambu.tech",  # filtra tasks para o agente
  "sync_interval_minutes": 5,
  "auto_execute": true
}
```

**Segredos** — arquivo keystone `KIROCREW_HOME/bambu_os_secrets.json`, registrado em `security._CREW_SECRET_LEAVES` (mesmo padrão de `ops_mission_control/backend/secrets.py`):
```python
{
  "license_key": "SUA-LICENSE-KEY",
  "email": "usuario@bambu.tech",
  "api_key": "bk_...",             # API key permanente (recomendado)
  "token": "hex64chars",           # cache do token temporário, se usado
  "token_expires_at": 1234567890   # unix timestamp
}
```

**Por que separar:** `GET/PUT /api/apps/<name>/config` é servido **sem session auth por design** (documentado em `ops_mission_control/backend/secrets.py:22-27`). Além disso, não existe helper de encriptação no App Kit — a proteção real de segredos é o mecanismo keystone (as ferramentas do agente não conseguem ler arquivos em `_CREW_SECRET_LEAVES`).

**Renovação de token:** Antes de cada request, verificar se `token_expires_at` está a menos de 1h. Se sim, renovar via `POST /api/bot/token`.

#### 1b. Cliente da API (`bambu_os_client.py`)

```python
class BambuOsClient:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url.rstrip('/')
        self.headers = {'X-Bot-Token': token}
    
    def get_projects(self) -> list[dict]:
        """GET /api/bot/projects"""
        
    def get_tasks_context(self, responsible_email: str = None) -> list[dict]:
        """GET /api/bot/tasks-context?responsible_email=..."""
        
    def get_task_detail(self, task_id: str) -> dict:
        """GET /api/bot/tasks/:id — retorna { text, task }"""
        
    def move_task(self, task_id: str, stage_name: str) -> bool:
        """POST /api/bot/tasks/:id/mover"""
        
    def add_task_message(self, task_id: str, content: str) -> bool:
        """POST /api/bot/tasks/:id/messages"""
        
    def get_team(self) -> list[dict]:
        """GET /api/bot/team"""
```

#### 1c. Servidor de rotas (`routes.py`)
Endpoints HTTP do App (prefixo `/api/apps/bambu-os/`):

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/config` | Retorna configuração (sem credenciais em texto) |
| `PUT` | `/config` | Salva + testa conexão via POST /api/bot/token |
| `GET` | `/projects` | Lista projetos do BAMBU-OS via GET /api/bot/projects |
| `GET` | `/board` | Colunas + tasks do projeto configurado |
| `POST` | `/tasks/:id/execute` | Dispara execução de uma task específica |
| `GET` | `/schedules` | Lista agendamentos |
| `POST` | `/schedules` | Cria agendamento |
| `DELETE` | `/schedules/:id` | Remove agendamento |

#### 1d. Sync Worker (`sync.py`)

```python
async def sync_board(config: dict) -> None:
    """
    Polling a cada config['sync_interval_minutes']:
    1. GET /api/bot/tasks-context?responsible_email=<assignee_email>
    2. Filtra por project_id configurado (client-side)
    3. Compara com estado anterior (board_state.json)
    4. Emite WS events para tasks novas ou movidas
    5. Se auto_execute: agenda tasks novas na coluna inicial
    """
```

**Nota:** A filtragem por `project_id` é feita no cliente porque o BAMBU-OS não suporta filtro por projeto no `tasks-context`. Impacto mínimo -- o payload é pequeno (apenas tasks abertas do assignee).

**Como registrar o worker:** o padrão idiomático dos builtins é o do `auto_research`: dentro de `register_routes(app)`, fazer `app.on_startup.append(_start_worker)` / `app.on_shutdown.append(_stop_worker)`, onde `_start_worker` cria um `asyncio.create_task(_sync_loop(app))` no loop do gateway. Não existe chave `"on_start"` no manifesto para builtins (os hooks `backend.hooks.on_startup` do manifesto são do mecanismo de apps de terceiros).

---

### 2. Frontend do App (`website/src/apps/bambu-os/`)

#### 2a. Tela de configuração (`SettingsView.tsx`)

Campos:
- URL base do BAMBU-OS
- License key
- Email e senha (só na configuração inicial -- não ficam na UI depois)
- Botão **Conectar** → testa via `/api/apps/bambu-os/config` PUT
- Dropdown **Selecionar Projeto** (populado após conexão)
- Campo **Assignee email** (filtro de tasks para o agente)
- Toggle **Sincronização automática** + intervalo
- Toggle **Execução autônoma**

#### 2b. Board Kanban (`BoardView.tsx`)

```
┌──────────────────────────────────────────────────────────┐
│  Absoluta Agro  [🔄 2 min atrás]  [↻ Sync manual]       │
├──────────┬──────────┬──────────┬──────────────────────────┤
│ Backlog  │ A Fazer  │Em Progr. │     Concluído            │
│          │          │          │                          │
│          │ ┌──────┐ │ ┌──────┐ │ ┌──────┐               │
│          │ │Login │ │ │Auth  │ │ │Done  │               │
│          │ │🟧Alta │ │ │🟥Crit│ │ │✅    │               │
│          │ │@bambu│ │ │25/8  │ │ └──────┘               │
│          │ │[▶]   │ │ │[⟳]   │ │                        │
│          │ └──────┘ │ └──────┘ │                        │
└──────────┴──────────┴──────────┴──────────────────────────┘
```

- Cards com `assignee = assignee_email` exibem botão ▶ Executar
- Cards em execução mostram spinner + label "Executando..."
- Colunas `is_final` têm visual diferente (cinza/verde)
- Ao concluir: card movido automaticamente + relatório postado

#### 2c. Painel de agendamentos (`SchedulesView.tsx`)

- Lista agendamentos com cron expression
- Modal de criação:
  - **Coluna de origem** (dropdown)
  - **Schedule** (seletor amigável: diário/semanal/cron)
  - **Instrução ao agente** (texto livre)

---

### 3. Fluxo de execução autônoma

```
1. Trigger: cron ou botão ▶

2. App: GET /api/bot/tasks/:id → recebe { text, task }
   task = {
     title, priority, description (script_roteiro),
     labels, pipeline_stages, project_name
   }

3. App cria sessão de chat no Bambu-Code via KiroCrew spawn:
   prompt = """
   Você tem uma tarefa do BAMBU-OS para executar:
   
   Título: {task.title}
   Projeto: {task.project_name}
   Prioridade: {task.priority}
   Prazo: {task.due_date}
   
   Descrição/Roteiro:
   {task.description}
   
   Labels: {', '.join(task.labels)}
   
   Colunas disponíveis após conclusão: {task.pipeline_stages}
   
   Execute a tarefa. Ao finalizar, responda com JSON:
   { "status": "done"|"blocked"|"partial", "report": "...", "next_stage": "..." }
   """

4. Bambu-Code executa (acessa código local, usa ferramentas, etc.)

5. App recebe resultado JSON do agente:
   { "status": "done", "report": "Implementei X...", "next_stage": "Revisão" }

6. App:
   a. POST /api/bot/tasks/:id/messages  ← relatório
   b. POST /api/bot/tasks/:id/mover     ← move para next_stage
   c. Emite WS event para atualizar o board

7. Se status="blocked":
   - Task fica na coluna atual
   - Relatório postado com motivo do bloqueio
   - Notificação visual no board
```

---

## Gaps e riscos identificados

### Gap 1: Filtragem por projeto é client-side

O `GET /api/bot/tasks-context` não aceita `project_id` como filtro. O App filtra o array retornado pelo `project_id` configurado.

**Impacto:** Baixo. O payload contém apenas tasks abertas do assignee configurado, raramente mais de 20-30 items.

### Gap 2: Token TTL e renovação automática

O token expira em 7 dias. O App precisa:
- Armazenar `token_expires_at` junto com o token
- Antes de cada request, verificar se falta menos de 1h para expirar
- Renovar via `POST /api/bot/token` usando as credenciais salvas
- As credenciais (email/senha/license_key) ficam no arquivo keystone (`_CREW_SECRET_LEAVES`), nunca no `config.json` — o App Kit não tem helper de encriptação; a proteção é o keystone

**Alternativa:** Usar `POST /api/bot/api-key` para gerar token permanente (`bk_` prefix). Mais simples para o caso de uso do App.

### Gap 3: `script_roteiro` pode ser HTML

O campo `task.description` (mapeado de `script_roteiro`) pode conter HTML. O prompt do agente precisa fazer strip de tags antes de incluir no contexto.

```python
import re
plain_description = re.sub('<[^<]+?>', '', task.get('description') or '')
```

### Gap 4: Filtro de tasks do agente

O endpoint `tasks-context` filtra por `responsible_email` via query param. Para tasks "do agente", o assignee deve ter um email fixo (ex: `bambu-code@bambu.tech`) registrado no BAMBU-OS como usuário.

**Duas opções:**
1. Criar usuário `bambu-code@bambu.tech` no BAMBU-OS e configurar como assignee
2. Usar a conta normal do usuário e o App filtra tasks manualmente

**Recomendação:** Opção 2 no MVP (mais simples). O App mostra todas as tasks do usuário autenticado e deixa o usuário marcar quais são "para o agente" executar.

### Gap 5: `POST /api/bot/tasks/:id/messages` cria um Chat novo

Se a task não tem chat associado, o endpoint cria um. Isso é comportamento esperado e não requer workaround.

### Gap 6: Permissões

Os endpoints do bot não verificam permissões granulares (como `task.edit`) -- apenas o `@bot_auth` decorator. Exceções: `orders` e `clients/create` verificam permissões de cargo.

Para tasks: qualquer usuário com token válido pode criar/mover/editar tasks do seu tenant. **Sem surpresas aqui para o caso de uso do App.**

### Gap 7: Multi-tenant por token

Cada token está vinculado a um tenant específico. O App não precisa gerenciar multi-tenant -- cada instância do Agent tem seu próprio config com seu próprio token/tenant.

---

## Estrutura de arquivos

```
src/kiro_crew/apps/builtins/bambu_os/
├── app.json              ← manifest: icon, name, description, permissions
├── __init__.py
└── backend/
    ├── routes.py         ← endpoints /api/apps/bambu-os/*
    ├── client.py         ← BambuOsClient (X-Bot-Token)
    ├── config.py         ← load/save/encrypt config
    ├── sync.py           ← worker de polling em background
    └── executor.py       ← orquestra execução autônoma (spawn + await)

website/src/apps/bambu-os/
├── BambuOsApp.tsx        ← entry point + router de tabs
├── SettingsView.tsx      ← configuração + auth
├── BoardView.tsx         ← kanban espelhado
├── SchedulesView.tsx     ← agendamentos
├── TaskCard.tsx          ← card com botão ▶
├── ExecutionStatus.tsx   ← overlay de execução em andamento
└── api.ts                ← client REST /api/apps/bambu-os/*

website/public/app-assets/bambu-os/
├── icon.svg
├── hero-dark.svg
└── hero-light.svg
```

**Passos de registro (obrigatórios):**
1. Adicionar `"bambu_os"` a `BUILTIN_NAMES` em `src/kiro_crew/apps/builtins/__init__.py` (diretório snake_case, `name` kebab-case `"bambu-os"` no `app.json` — convenção dos builtins)
2. Exportar `register_routes` no `__init__.py` do app (é o que o loop de `dashboard/routes/system.py` chama)
3. Registrar a página em `website/src/apps/builtinRegistry.ts` e declarar `ui.pages` (`{route, label, icon}`) no `app.json`

---

## Roadmap de implementação

### Fase 0 — Prova de conceito (2 dias)
1. `BambuOsClient` com token auth + `get_projects()` + `get_tasks_context()`
2. Script Python standalone que autentica e imprime o board
3. Valida que filtro por `responsible_email` e filtragem client-side por `project_id` funcionam

### Fase 1 — MVP (2 semanas)
1. Backend: config, client, routes (`/config`, `/projects`, `/board`)
2. Frontend: `SettingsView` + `BoardView` estático
3. Renovação automática de token
4. Testes: autenticação, listagem, filtro de projeto

### Fase 2 — Sync em tempo real (1 semana)
1. `sync.py` com polling configurável
2. WebSocket events para atualizar board
3. Detecção de mudanças (task nova, movida, fechada)

### Fase 3 — Execução autônoma (2 semanas)
1. `executor.py` — criação de sessão + prompt estruturado
2. Parse da resposta JSON do agente
3. Move card + posta relatório
4. `SchedulesView` + crons

---

## Checklist de pré-implementação

- [ ] Verificar se `bambu-code@bambu.tech` ou equivalente existe no BAMBU-OS como usuário (Gap 4)
- [ ] Confirmar qual usuário/credencial será usado para gerar o token (usuário normal vs bot@bambu.os)
- [ ] Decidir: token temporário (7 dias com renovação) ou API key permanente (`bk_` prefix)
- [ ] Confirmar URL base de produção do BAMBU-OS (`https://app.bambuagromarketing.tech/bambu-os` ou outra)
- [ ] Verificar se o endpoint `POST /api/bot/tasks/:id/messages` é o correto para relatórios (vs `PATCH /editar`)


---

## Achados críticos da análise da arquitetura do Bambu-Code (App Kit)

### Arquitetura de backend do App: inline routes, não subprocess

**Descoberta:** O App Kit do Bambu-Code tem dois modelos de backend:

1. **Subprocess (file-explorer, dev-fleet, md-notebook, workflows):** Manifesto declara `backend.entryPoint` + `port: "auto"`. Sobe um processo Python separado; o tráfego de `/apps/{name}/api/*` é proxied pelo gateway (com HMAC `X-KiroCrew-Proxy` no hop gateway→backend).

2. **Inline routes (pptx-maker, spec-builder, code-review-sage):** Rotas registradas DIRETAMENTE no aiohttp do gateway, servidas em `/api/apps/{name}/*`. Manifesto usa:
   ```json
   "backend": { "routes": "backend.routes:register_routes" }
   ```
   **Atenção:** para builtins essa chave é decorativa — nada lê `BackendConfig.routes`. O registro real é um loop importlib sobre `BUILTIN_NAMES` (`dashboard/routes/system.py:129-133`) que importa o pacote e chama `register_routes(app)` se existir. **Passo obrigatório:** adicionar `"bambu_os"` a `BUILTIN_NAMES` (`apps/builtins/__init__.py`) e exportar `register_routes` no `__init__.py` do app.

**Para o App BAMBU-OS, usar inline routes é mais simples e correto.** Evita gerenciar um processo separado, tem acesso direto ao `request.app['state']` do gateway, e é o padrão de todos os apps mais recentes. *(Correção da v2.0: `pptx-maker` é inline routes, não subprocess — o servidor que ele sobe em porta local é um engine MCP separado lançado via `uv`, não o backend do app.)*

### Como criar uma sessão de chat a partir do App

O spec-builder cria slots via o wrapper `_ensure_worker_slot(state, name, meta)`, que no caminho de criação chama `state.get_or_create_slot(name=slot_key, app=APP_NAME)`. **Correção da v2.0:** um slot com `app=` definido **não** aparece como conversa normal — o `slot._app` é justamente o que o mantém fora da sidebar principal (slots de app são scoped; um slot sem `_app` é o bug que o wrapper existe para prevenir). Além disso, `_dispatch_turn` é função interna do spec-builder, não uma API compartilhada — o BAMBU-OS teria que replicar o padrão, não importá-lo.

Para o executor do BAMBU-OS, o fluxo é:

```python
# Em executor.py
async def execute_task(request: web.Request, task_id: str) -> dict:
    state = request.app['state']
    
    # 1. Buscar detalhes da tarefa
    client = BambuOsClient(config['bambu_base_url'], config['token'])
    task_detail = client.get_task_detail(task_id)
    task = task_detail['task']
    
    # 2. Criar slot de chat dedicado
    slot_key = f"bambu-os-task-{task['short_id']}-{int(time.time())}"
    slot = state.get_or_create_slot(name=slot_key, app="bambu-os")
    
    # 3. Enviar prompt de execução
    prompt = _build_task_prompt(task)
    # Usar o mecanismo do dashboard para enviar uma mensagem ao slot
    # (mesmo mecanismo que o spec-builder usa)
    
    # 4. Aguardar conclusão e parsear resultado JSON
    # O slot emite WS events — o executor pode polling ou awaitar
```

**Alternativa mais simples para MVP:** Usar `cron_add` com `script` para execução autônoma — scripts determinísticos em `<config_dir>/crons/` (`cron_script.py`), executados sandboxed, com vetting de conteúdo a cada execução e auto-pause após 5 falhas consecutivas. Isso reusa a infra existente sem precisar entender o slot API em profundidade.

### Rota recomendada para o executor: Spawn SDK

O App Kit tem um adaptador sancionado para um app backend rodar um subagente headless: `src/kiro_crew/apps/spawn_sdk.py` (injetado como `permissions.spawn` pelo gateway). O fluxo:

1. Declarar `"spawn": true` nas permissions do `app.json`
2. Definir um agente restrito próprio do app (`bambu-os--executor.json`) — **obrigatório**: agente vazio ou de outro app é recusado pelo SDK (anti-escalação de privilégio)
3. `spawn_id = await sdk.run(task_prompt, agent="executor")` — roda com `approval_mode="auto"` (não há usuário presente), limitado à superfície de ferramentas do agente declarado
4. Sondar conclusão via `sdk.is_done(spawn_id)` (id desconhecido/expirado lê como done); recusa levanta `SpawnError`

Para "despachar um prompt e aguardar o resultado" a partir do backend — exatamente o caso do executor BAMBU-OS — essa rota é mais limpa que slot + dispatch, que é um padrão de UI conversacional.

### Autenticação do App Kit

O gateway protege `/api/apps/{name}/*` (inline) e `/apps/{name}/api/*` (proxy de subprocess) com o mesmo token auth do dashboard. O App frontend chama `/api/apps/bambu-os/*` usando a sessão normal do usuário -- não precisa de auth separada. **Exceção deliberada:** `GET/PUT /api/apps/<name>/config` é servido **sem** session auth por design — por isso segredos nunca vão no `config.json` (ver 1a).

### Permissões no `app.json`

Com base nos outros apps, o manifesto do BAMBU-OS precisa declarar:

```json
"permissions": {
  "api": [
    "/api/apps/bambu-os",
    "/api/apps/bambu-os/*"
  ],
  "network": true,
  "storage": true,
  "spawn": true
}
```

`"network": true` porque o App faz requests HTTP para o BAMBU-OS externo; `"spawn": true` habilita o Spawn SDK para o executor. **Nota de enforcement:** só `api` é realmente enforced (`token_auth._enforce_app_scope` confina o token do app aos prefixos `/apps/<name>` e `/api/apps/<name>`); `network` e `storage` são declarativos/auditoria no estado atual do App Kit.

### `@bot_auth`: injeção de tenant via ContextVar

O `@bot_auth` do BAMBU-OS usa `context.set_tenant_id(tenant_id)` antes de chamar a view e `context.reset_tenant_id(token)` depois. Isso é o mecanismo de isolamento multi-tenant via SQLAlchemy ContextVar.

**Para o `BambuOsClient`:** Não precisa de nada especial -- é um cliente HTTP normal. Só inclui o header `X-Bot-Token`.

### Token TTL no BAMBU-OS: configurável, não fixo

```python
# Em bot_controller.py:
ttl_hours = current_app.config.get('BOT_TOKEN_TTL_HOURS', 168)  # default 168h = 7 dias
```

Pode estar configurado diferente em produção. O App deve armazenar `token_expires_at` e renovar com margem de 1h.

**Alternativa definitiva:** Usar `POST /api/bot/api-key` que gera token permanente (`bk_` prefix). Armazenado no banco do BAMBU-OS como `settings.bot_api_key` (hash SHA256). Não expira. **Recomendado para o App.**

### API key permanente: comportamento especial

Tokens `bk_*` são API keys permanentes que, ao ser validadas pelo `_check_permanent_api_key()`, **criam automaticamente o usuário `bot@bambu.os`** no tenant se ele não existir. Esse usuário tem email `bot@bambu.os` e acesso a **todas as tasks do tenant** (sem filtro por assignee).

**Implicação:** Se o App usar API key permanente, o `responsible_email` no `tasks-context` deve ser sempre passado para filtrar as tasks do projeto correto. Sem o filtro, retorna tudo do tenant.

### Resumo final de gaps corrigidos

| Item | Status | Ação necessária |
|---|---|---|
| `/api/bot/projects` existe | ✅ Confirmado | Usar diretamente |
| Token temporário vs permanente | ⚠️ Decidir | Usar API key permanente (`bk_`) para MVP |
| Filtro por projeto | ✅ Client-side | Array.filter por project_id |
| Filtro por assignee | ✅ Via `?responsible_email=` | Passar sempre |
| `script_roteiro` é HTML | ⚠️ Atenção | Strip tags antes do prompt |
| Backend do App: subprocess vs inline | ✅ Usar inline | Registrar em `BUILTIN_NAMES` + exportar `register_routes` |
| Como executar o agente do backend | ✅ Spawn SDK (`sdk.run` + `is_done`) | `spawn: true` + agente próprio `bambu-os--executor.json` |
| Permissões no manifest | ✅ Definido | `network` + `storage` + `spawn` (só `api` é enforced) |
| Token na API key permanente → bot@bambu.os | ✅ Documentado | Sempre passar `responsible_email` |


---

## Verificação final: achados críticos de última camada

### F1: URL base de produção com BASE_PATH

**O BAMBU-OS em produção usa `BASE_PATH=/bambu-os`.** Isso prefixia TODOS os blueprints. Portanto:

```
# Desenvolvimento (BASE_PATH="")
POST http://localhost:8080/api/bot/token

# Produção (BASE_PATH="/bambu-os")
POST https://app.bambuagromarketing.tech/bambu-os/api/bot/token
```

A documentação confirma: `Base URL: https://app.bambuagromarketing.tech/bambu-os/api/bot`

**O `BambuOsClient` deve receber a URL BASE completa incluindo o path:**
```python
# Correto:
client = BambuOsClient("https://app.bambuagromarketing.tech/bambu-os")
# Internamente: f"{base_url}/api/bot/token"

# ERRADO (quebraria em produção):
client = BambuOsClient("https://app.bambuagromarketing.tech")
```

### F2: Filtro automático de tenant via ORM Event

O `database/base.py` injeta `with_loader_criteria` automaticamente em **toda query SELECT** quando `context.get_tenant_id()` retorna um valor. Isso é ativado pelo `@bot_auth` que chama `context.set_tenant_id(tenant_id)` antes de cada endpoint.

**Para o App Bambu-Code:** O `BambuOsClient` faz requests HTTP externos — não usa o SQLAlchemy do BAMBU-OS. Nenhum impacto aqui. O filtro acontece dentro do BAMBU-OS, transparente para o cliente.

### F3: BAMBU-OS pode ser desktop (SQLite local) ou servidor (MySQL + Docker)

Existem dois modos de deploy:

| Modo | URL | Banco |
|---|---|---|
| **Desktop (exe)** | `http://localhost:8080` | SQLite local |
| **Servidor (Docker + Gunicorn)** | `https://app.bambuagromarketing.tech/bambu-os` | MySQL na Hostinger |

O App Bambu-Code deve suportar ambos. A URL base é configurável pelo usuário na tela de configuração.

**Para o modo desktop:** O usuário do Bambu-Code (que roda localmente) pode apontar para `http://localhost:8080` se tiver o BAMBU-OS rodando na mesma máquina.

### F4: Gunicorn com 2 workers — Redis necessário para tokens

Em produção (Docker), há 2 workers Gunicorn. Sem Redis configurado, o `BotTokenService` cai para armazenamento em memória **por processo**. Um token gerado no worker A pode não ser encontrado pelo worker B.

**Para a API key permanente (`bk_` prefix):** Armazenada no banco MySQL — funciona corretamente com múltiplos workers. **Confirma nossa recomendação de usar API key permanente.**

### F5: `before_flush` impede troca de `tenant_id`

O evento `before_flush` do SQLAlchemy impede que objetos troquem de tenant. O App BAMBU-OS (no lado do Bambu-Code) não usa SQLAlchemy do BAMBU-OS diretamente — zero impacto.

### F6: MySQL em produção (não SQLite)

O banco de produção é MySQL na Hostinger (`srv1661.hstgr.io`). Para testes locais, o BAMBU-OS usa SQLite. O `BambuOsClient` nunca acessa o banco diretamente — só via HTTP. **Zero impacto na implementação do App.**

### F7: CORS em produção

Em produção, `CORS_ORIGINS` é configurado via env var ou usa `APP_BASE_URL` como fallback. O Bambu-Code chama o BAMBU-OS do **Agent local** (Python, não browser) — CORS não se aplica. **Requests são server-to-server do Agent para o BAMBU-OS.**

---

## Tabela consolidada final: decisões de implementação

| Decisão | Escolha | Justificativa |
|---|---|---|
| Tipo de token | **API key permanente** (`bk_` prefix) | Sem TTL, sem renovação, funciona com multi-worker sem Redis |
| Backend do App | **Inline routes** + registro em `BUILTIN_NAMES` | `backend.routes` do manifesto é decorativo para builtins |
| URL base no config | **Configurável pelo usuário** | Suporta desktop (localhost:8080) e servidor (https://...) |
| Filtro de projeto | **Client-side** (Array.filter) | tasks-context não filtra por project_id |
| Filtro de assignee | **Via `?responsible_email=`** | Suportado nativamente |
| Formato de `mover` | **Por nome** (`stage_name`) | Verificado no código — tolerante a acentos |
| Execução do agente | **Spawn SDK** (`sdk.run` + `is_done`) ou slot + `await slot.task` | `slot.event` não sinaliza conclusão (v2.0 estava errada) |
| Credenciais | **Arquivo keystone** (`_CREW_SECRET_LEAVES`) + API key permanente | Não há helper de encriptação; `/config` é servido sem session auth |
| `script_roteiro` HTML | **Strip antes do prompt** | Confirmado no código do modelo Task |
| Chamadas HTTP | **Server-to-server** (Agent → BAMBU-OS) | CORS não se aplica |
| `BASE_PATH` | **Incluído na URL base** | `/bambu-os` em produção |


---

## Auditoria final: camadas mais profundas

### A1: `slot.project` é OBRIGATÓRIO para execução de código local

**Descoberta crítica.** O `_ChatSlot.project` define o `cwd` do processo do agente (`chat_runner: cwd=slot.project`). Se `slot.project = ""` (padrão), o agente não tem contexto de diretório e **não consegue ler/editar arquivos do repositório do usuário**.

O spec-builder define `slot.project = str(safe_wd)` explicitamente antes de despachar mensagens.

**Para o executor do App BAMBU-OS:**
```python
slot = state.get_or_create_slot(name=slot_key, app="bambu-os")
slot.project = config.get("project_dir", "")  # diretório do repositório do usuário
```

**Implicação na tela de configuração:** Adicionar campo **"Diretório do projeto"** na `SettingsView`. O usuário configura qual diretório local o agente deve usar como contexto ao executar tasks. Se vazio, o agente roda sem contexto de código (ainda útil para tasks não-técnicas).

### A2: `_dispatch_turn` é síncrono mas lança `asyncio.create_task`

O `_dispatch_turn(state, slot, message)` do spec-builder (função interna dele) envolve o turno em `bounded_chat_turn(...)` / `asyncio.wait_for(..., CHAT_TURN_TIMEOUT)`, chama `asyncio.create_task(...)` e guarda o handle em `slot.task`. Isso significa que:
- A função retorna imediatamente
- O agente processa em background
- Se o slot já está `running`, o prompt é **enfileirado** em vez de despachado

Para saber quando o agente concluiu, os mecanismos reais são:
1. Aguardar o próprio task: `await asyncio.wait_for(asyncio.shield(slot.task), timeout=...)` — padrão que o spec-builder usa em teardown/pause
2. Checar a property `slot.running` (`slot.task is not None and not slot.task.done()`)
3. Para execução autônoma multi-turno, o spec-builder nem espera: fire-and-forget + loop de autonudge (`authorize_and_add_nudge`, máx. 60 ciclos)

**Não usar `slot.event`** — ver A7.

### A3: `Chat` no BAMBU-OS tem `tenant_id` -- filtro automático aplicado

O modelo `Chat` tem `tenant_id` e será filtrado automaticamente pelo ORM event quando `@bot_auth` define o contexto. O endpoint `POST /api/bot/tasks/:id/messages` funciona corretamente.

**Porém:** `Chat.task_id` tem `unique=True` -- uma task tem exatamente um chat. Se o agente postar múltiplos relatórios, todos vão para o mesmo `Chat` como mensagens separadas. Comportamento esperado e correto.

### A4: `TaskLabel` tem `tenant_id` -- labels são por tenant

Labels (`TaskLabel`) pertencem ao tenant, não são globais. O App não precisa criar labels -- apenas lê as existentes da task via `task.labels`. Para o prompt do agente, basta passar os nomes: `[l.name for l in task.labels]`.

### A5: `DEFAULT_STAGES` do `project_controller.py`

Quando o usuário cria um projeto no BAMBU-OS sem especificar colunas, as colunas padrão são:
```python
DEFAULT_STAGES = [
    {'name': 'Backlog', 'order': 0},
    {'name': 'A Fazer', 'order': 1},
    {'name': 'Em Progresso', 'order': 2},
    {'name': 'Alteração', 'order': 3},
    {'name': 'Concluído', 'order': 4, 'is_final': True, 'is_positive': True},
]
```

O executor que recebe uma task em "Backlog" ou "A Fazer" deve movê-la para "Em Progresso" ao iniciar, e para "Alteração" ou "Concluído" ao finalizar (dependendo da necessidade de revisão). O agente pode descobrir as colunas disponíveis via `task.pipeline_stages`.

### A6: `_dispatch_turn` requer loop event ativo

`_dispatch_turn` chama `asyncio.create_task()` que requer um event loop rodando. Como o backend do App usa `inline routes` (aiohttp), o loop está sempre ativo nos handlers. **Sem problemas.**

### A7: Forma correta de aguardar conclusão do agente (CORRIGIDO na v2.1)

**A v2.0 estava errada aqui.** `slot.event` **não** é sinal de fim de turno: ele é setado a cada mensagem appendada (`state.py: append()`) e limpo pelo `drain()` — é o sinal de flush do stream SSE. `await slot.event.wait()` acordaria no primeiro token do streaming, e um `clear()` manual interferiria no drain do SSE.

Os padrões corretos:

```python
# Opção A — aguardar o task do turno (padrão slot):
_dispatch_turn(state, slot, prompt)          # guarda o handle em slot.task
await asyncio.wait_for(asyncio.shield(slot.task), timeout=300.0)

# Ler a resposta filtrando por role — slot.messages também contém
# roles 'queued', 'permission' e wire-only 'chunk'/'done', e a lista
# é trimada em _MAX_SLOT_MESSAGES:
agent_messages = [m for m in slot.messages if m.get('role') == 'assistant']
last_response = agent_messages[-1]['content'] if agent_messages else ''
```

```python
# Opção B (recomendada) — Spawn SDK, sem slot:
spawn_id = await sdk.run(prompt, agent="executor")   # requer permissions.spawn
while not sdk.is_done(spawn_id):
    await asyncio.sleep(5)
```

### A8: Resultado do agente precisa ser JSON estruturado

Para o executor parsear o resultado e decidir se mover o card, o prompt deve instruir o agente a responder em JSON:

```
Ao concluir, responda SOMENTE com este JSON (sem markdown, sem texto extra):
{"status": "done", "next_stage": "Concluído", "report": "Implementei X..."}
```

O executor extrai o JSON do `last_response` via `json.loads()` com fallback para texto puro se falhar.

---

## Checklist de configuração atualizada

```
SettingsView:
  - URL base do BAMBU-OS (incluindo /bambu-os se necessário)
  - License key, email, senha → gera API key permanente (bk_)
  - Projeto para monitorar (dropdown após conexão)
  - Email do assignee para filtrar tasks
  - Diretório do projeto local (slot.project) ← NOVO
  - Intervalo de sync (minutos)
  - Toggle execução autônoma
```

### Fluxo de execução corrigido (versão final)

```python
async def execute_task(state, config, task_id):
    # 1. Buscar detalhes
    client = BambuOsClient(config['bambu_base_url'], config['api_key'])
    detail = client.get_task_detail(task_id)
    task = detail['task']
    
    # 2. Criar slot com projeto local configurado
    import time, re
    slot_key = f"bambu-os-{task['short_id']}-{int(time.time())}"
    slot = state.get_or_create_slot(name=slot_key, app="bambu-os")
    slot.project = config.get('project_dir', '')  # ← CRÍTICO
    
    # 3. Mover task para "Em Progresso" antes de executar
    client.move_task(task_id, "Em Progresso")
    
    # 4. Construir prompt e despachar
    import re as _re
    description = _re.sub('<[^<]+?>', '', task.get('description') or '')
    prompt = f"""Tarefa BAMBU-OS para executar:
Título: {task['title']}
Prioridade: {task['priority']}
Colunas disponíveis: {', '.join(task['pipeline_stages'])}
Labels: {', '.join(task.get('labels', []))}
Descrição: {description[:500]}

Execute a tarefa. Responda SOMENTE com JSON:
{{"status": "done", "next_stage": "Concluído", "report": "..."}}"""
    
    # 5. Despachar (padrão do spec-builder, replicado localmente — _dispatch_turn
    #    é interno dele; a função guarda o handle do turno em slot.task)
    _dispatch_turn(state, slot, prompt)
    
    # 6. Aguardar a conclusão do turno via slot.task — NÃO usar slot.event,
    #    que dispara a cada mensagem (é o sinal de flush do SSE)
    try:
        await asyncio.wait_for(asyncio.shield(slot.task), timeout=300.0)
    except asyncio.TimeoutError:
        return {'status': 'timeout', 'task_id': task_id}
    
    # 7. Parsear resultado
    agent_msgs = [m for m in slot.messages if m.get('role') == 'assistant']
    last = agent_msgs[-1]['content'] if agent_msgs else ''
    try:
        import json
        result = json.loads(last)
    except Exception:
        result = {'status': 'done', 'next_stage': task['pipeline_stages'][-1], 'report': last}
    
    # 8. Mover card e postar relatório
    client.move_task(task_id, result.get('next_stage', 'Concluído'))
    client.add_task_message(task_id, result.get('report', 'Tarefa executada.'))
    
    return result
```

**Alternativa recomendada (Spawn SDK):** em vez do slot, o executor pode usar `permissions.spawn` + `spawn_id = await sdk.run(prompt, agent="executor")` e sondar `sdk.is_done(spawn_id)` — elimina a dependência de internals do slot (`_dispatch_turn`, `slot.task`). O diretório de trabalho (equivalente ao `slot.project` do A1) passa a ser responsabilidade da definição do agente `bambu-os--executor.json` e do prompt.
