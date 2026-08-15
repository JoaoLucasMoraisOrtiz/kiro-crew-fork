# Plano: Roteamento SOTA entre Múltiplos Providers de LLM

**Data:** 2026-08-15  
**Branch:** `breaking_chains`  
**Objetivo:** Implementar roteamento inteligente de tasks entre kiro-cli (Bedrock) e opencode (LiteLLM), aproximando o pipeline do SOTA (RouteLLM/RouteNLP).

---

## 1. Diagnóstico: como o "auto" funciona hoje

### No opencode (quando acp_backend = "opencode")

O opencode **não faz routing inteligente**. Ao receber "auto", executa:

```typescript
// acp/service.ts:defaultModelFromConfig()
1. opencode.jsonc["model"] → "litellm/minimax-m3"  (configurado = sempre esse)
2. Primeiro modelo do provider "opencode" free tier    (fallback)
3. Melhor modelo de qualquer provider disponível       (fallback)
```

É uma seleção **estática, determinística, sem análise do prompt**. O opencode delega 100% a decisão de modelo ao operador via configuração.

### No kiro-cli (quando acp_backend = "")

O kiro-cli recebe o `model_id` que o KiroCrew envia no `session/prompt`. Com "auto", o kiro-cli resolve contra a conta Kiro/Bedrock, selecionando o modelo mais capaz disponível para o tier assinado.

### Portanto: quem deve fazer routing é o KiroCrew

Ambos os backends só executam. O roteamento entre providers (kiro-cli vs opencode) e entre modelos (minimax-m3 vs gemma-4-31b) é responsabilidade exclusiva do KiroCrew.

---

## 2. Visão da arquitetura alvo

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         KiroCrew Gateway                                │
│                                                                         │
│  Request do usuário / background task                                   │
│         ↓                                                               │
│  ┌──────────────────────────────────────────────────────┐              │
│  │          KIROCREW ROUTER (novo componente)            │              │
│  │                                                       │              │
│  │  1. Estima complexidade do prompt                     │              │
│  │     (feature extractor leve, <1ms)                    │              │
│  │                                                       │              │
│  │  2. Verifica constraints:                             │              │
│  │     - safe_only? → usa só litellm/*                   │              │
│  │     - task_type? → chat vs background vs subagent     │              │
│  │                                                       │              │
│  │  3. Seleciona: (provider, model_id)                   │              │
│  │     ├── complexo + chat → kiro-cli (Bedrock/Claude)   │              │
│  │     ├── médio + chat → opencode (minimax-m3)          │              │
│  │     └── simples + background → opencode (gemma-4-31b) │              │
│  └──────────────────────────────────┬────────────────────┘              │
│                                     │                                   │
│         ┌───────────────────────────┼────────────────────┐             │
│         ↓                           ↓                    ↓             │
│  ┌─────────────┐           ┌──────────────┐    ┌────────────────┐      │
│  │  kiro-cli   │           │  opencode    │    │  opencode      │      │
│  │  (Bedrock)  │           │  minimax-m3  │    │  gemma-4-31b   │      │
│  │  ACP_BACKEND│           │  LiteLLM     │    │  LiteLLM       │      │
│  │  = ""       │           │  ACP_BACKEND │    │  ACP_BACKEND   │      │
│  └─────────────┘           │  = "opencode"│    │  = "opencode"  │      │
│                             └──────────────┘    └────────────────┘      │
└─────────────────────────────────────────────────────────────────────────┘
```

**Diferença chave em relação ao SOTA:** O SOTA roteia entre modelos no mesmo provider. Nós precisamos rotear entre providers inteiros (kiro-cli vs opencode), o que significa também rotear entre backends ACP diferentes.

---

## 3. Plano de implementação em fases

### Fase 0 — Infra de múltiplos backends (pré-requisito)

**Objetivo:** Permitir que o KiroCrew mantenha múltiplos processos ACP simultaneamente (um kiro-cli + um opencode), ao invés de um por sessão.

**Estado atual:** `AcpRuntime` é 1:1 com um backend. A sessão escolhe `acp_backend` na criação e não muda.

**Mudança necessária:**

```python
# src/kiro_crew/session.py — novo: multi-backend pool
class MultiBackendSessionPool:
    """Mantém um pool de AcpRuntimes por backend."""
    
    _pools: dict[str, AcpRuntime] = {}  # backend_id → runtime
    
    async def get_or_create(self, backend: str) -> AcpRuntime:
        """Retorna ou cria um runtime para o backend especificado."""
        if backend not in self._pools:
            self._pools[backend] = AcpRuntime(acp_backend=backend)
            await self._pools[backend].spawn()
        return self._pools[backend]
```

**Esforço:** 3–5 dias. Principal desafio: session keys e contexto precisam ser independentes por backend.

---

### Fase 1 — Router de complexidade (feature-based, sem training)

**Objetivo:** Classificar cada prompt antes de enviar ao modelo, usando features de texto.

```python
# src/kiro_crew/routing/complexity_router.py (NOVO)
import re
from dataclasses import dataclass

@dataclass
class RoutingDecision:
    backend: str       # "opencode" | "" (kiro-cli)
    model: str         # "litellm/minimax-m3" | "litellm/gemma-4-31b" | "auto"
    reason: str        # para logging/debug

# Features que discriminam complexidade sem training
_COMPLEXITY_FEATURES = {
    "has_code_request":  (r"implement|refactor|debug|write.*code|class |def ", 0.35),
    "has_multi_step":    (r"first.*then|step \d|passo \d|after that|seguido", 0.20),
    "has_analysis":      (r"analise|compare|explain why|por que|diferença entre", 0.15),
    "token_density":     None,   # len(prompt) / 500, normalizado
    "has_math":          (r"\$\$|\\frac|equação|calcule|integral", 0.10),
    "question_depth":    None,   # prompt.count("?") / 3
}

def estimate_complexity(prompt: str) -> float:
    """Retorna score 0–1. 0 = trivial, 1 = muito complexo."""
    score = 0.0
    text = prompt.lower()
    
    for name, value in _COMPLEXITY_FEATURES.items():
        if value is None:
            if name == "token_density":
                score += min(len(prompt.split()) / 500, 1.0) * 0.15
            elif name == "question_depth":
                score += min(prompt.count("?") / 3, 1.0) * 0.05
        else:
            pattern, weight = value
            if re.search(pattern, text):
                score += weight
    
    return min(score, 1.0)

def route(
    prompt: str,
    task_type: str = "chat",  # "chat" | "background" | "subagent"
    safe_only: bool = False,
    kiro_available: bool = True,
) -> RoutingDecision:
    """Decide qual backend/modelo usar para este prompt."""
    complexity = estimate_complexity(prompt)
    
    # Background tasks: sempre modelo barato
    if task_type == "background":
        return RoutingDecision(
            backend="opencode",
            model="litellm/gemma-4-31b",
            reason=f"background task, complexity={complexity:.2f}"
        )
    
    # Safe-only: nunca usa kiro (dados saem para Bedrock)
    if safe_only:
        model = "litellm/minimax-m3" if complexity > 0.4 else "litellm/gemma-4-31b"
        return RoutingDecision(
            backend="opencode",
            model=model,
            reason=f"safe_only=True, complexity={complexity:.2f}"
        )
    
    # Chat interativo com routing por complexidade
    if kiro_available and complexity > 0.6:
        return RoutingDecision(
            backend="",           # kiro-cli
            model="auto",
            reason=f"high complexity={complexity:.2f}, routing to kiro"
        )
    
    model = "litellm/minimax-m3" if complexity > 0.35 else "litellm/gemma-4-31b"
    return RoutingDecision(
        backend="opencode",
        model=model,
        reason=f"complexity={complexity:.2f}"
    )
```

**Integração:** Chamar `route()` em `providers/acp.py:_start_kiro_runtime_impl()` antes de criar a sessão, para selecionar qual runtime usar.

**Esforço:** 2 dias. Sem training, sem dependências externas.

---

### Fase 2 — Cascade automático (AutoMix style)

**Objetivo:** Se o modelo barato gerar resposta com baixa confiança, escalar automaticamente.

**Proxy de confiança (sem acesso aos logits — APIs opacas):**
- Consistência de self-sampling: gera 2 respostas curtas, compara se concordam
- Presença de incerteza textual: "I'm not sure", "não tenho certeza", "não sei"
- Comprimento da resposta: respostas muito curtas para prompts complexos → sinal de falha

```python
# src/kiro_crew/routing/cascade_router.py (NOVO)
import asyncio
from typing import Callable, Awaitable

UNCERTAINTY_MARKERS = [
    "não tenho certeza", "não sei", "i'm not sure", "i don't know",
    "cannot determine", "unclear", "insufficient information",
]

def detect_uncertainty(response: str) -> bool:
    """True se a resposta sinaliza incerteza."""
    lower = response.lower()
    return any(marker in lower for marker in UNCERTAINTY_MARKERS)

async def cascade_prompt(
    prompt: str,
    cheap_fn: Callable[[str], Awaitable[str]],
    expensive_fn: Callable[[str], Awaitable[str]],
    max_cheap_attempts: int = 1,
) -> tuple[str, str]:
    """
    Tenta o modelo barato. Se detectar incerteza, escala.
    Retorna (resposta, modelo_usado).
    """
    response = await cheap_fn(prompt)
    
    if detect_uncertainty(response):
        expensive_response = await expensive_fn(prompt)
        return expensive_response, "escalated"
    
    return response, "cheap"
```

**Integração:** Envolver `run_bg_oneliner()` nos subsistemas de background com a cascade.

**Esforço:** 2–3 dias.

---

### Fase 3 — Roteador treinado (RouteLLM integration)

**Objetivo:** Substituir o feature router por um classificador treinado em dados reais do KiroCrew.

**Opção A — RouteLLM pré-treinado:**

```bash
pip install routellm
```

```python
from routellm.controller import Controller

controller = Controller(
    routers=["mf"],                   # Matrix Factorization
    strong_model="kiro-cli/auto",     # provider virtual
    weak_model="opencode/minimax-m3",
    config={"mf": {"checkpoint_path": "routellm/mf-mt-bench-lmsys55k"}}
)

def route_with_routellm(prompt: str, threshold: float = 0.15) -> str:
    """threshold = fração de calls ao modelo forte (kiro-cli)."""
    model = controller.route(prompt=prompt, threshold=threshold)
    return "kiro-cli" if model == "strong" else "opencode/minimax-m3"
```

**Limitação:** RouteLLM foi treinado para par GPT-4/Mixtral, não para kiro-cli/minimax. Pode não generalizar bem para tarefas específicas do KiroCrew.

**Opção B — Treinar roteador próprio:**

1. Coletar 500–1000 pares (prompt_KiroCrew, qual_modelo_respondeu_melhor)
2. Usar o histórico do `security_events.jsonl` e `sessions/` para extrair exemplos
3. Treinar DistilBERT binário (kiro-cli vs opencode/minimax-m3)
4. Exportar como ONNX para inferência rápida (4ms)

**Esforço Fase 3:** 2–4 semanas.

---

### Fase 4 — Feedback loop (RouteNLP style)

**Objetivo:** O sistema aprende com as falhas e melhora o routing automaticamente.

**Componentes:**

```python
# src/kiro_crew/routing/feedback_loop.py (NOVO)

class RoutingFeedbackCollector:
    """Coleta sinais de qualidade por (prompt_hash, backend, model)."""
    
    def record_turn(self, session_key: str, prompt_hash: str, backend: str, 
                    model: str, response_len: int, stop_reason: str):
        """Registra métricas de um turno."""
        ...
    
    def record_user_signal(self, session_key: str, signal: str):
        """
        Sinais do usuário: "good", "retry", "bad".
        Capturado quando usuário regenera resposta ou dá feedback explícito.
        """
        ...
    
    async def compute_routing_stats(self) -> dict:
        """Agrega: taxa de retry por (backend, model, complexity_bucket)."""
        ...
    
    async def export_training_data(self, output_path: str):
        """Exporta dataset para re-treino do roteador."""
        ...
```

**Loop de melhoria (mensal):**
```
1. export_training_data() → pares (prompt, preferência)
2. Re-treinar DistilBERT router
3. Avaliar: taxa de escalação reduziu? Taxa de retry também?
4. Deploy do novo router
```

**Esforço Fase 4:** 1 semana de infra + manutenção mensal.

---

## 4. Decisão de routing por tipo de task

| Task | Provider recomendado | Modelo | Razão |
|---|---|---|---|
| Chat interativo, complexo | kiro-cli | auto (Bedrock) | Qualidade máxima, MCP tools |
| Chat interativo, médio | opencode | minimax-m3 | Boa qualidade, custo menor |
| Chat interativo, simples | opencode | gemma-4-31b | Custo mínimo |
| Título de sessão | opencode | gemma-4-31b | Tarefa trivial |
| Tips / dicas | opencode | gemma-4-31b | Tarefa trivial |
| Sumário de histórico | opencode | gemma-4-31b | Síntese simples |
| Knowledge extraction | opencode | minimax-m3 | Extração semântica precisa |
| Sub-agente de pesquisa | opencode | minimax-m3 | Custo + qualidade balanceados |
| Sub-agente de código | kiro-cli | auto | Requer MCP tools |

---

## 5. Cronograma resumido

```
Semana 1-2:  Fase 0 + Fase 1
             Multi-backend pool + Feature router
             Ganho estimado: -50% custo, kiro-cli só para tasks complexas

Semana 3-4:  Fase 2
             Cascade automático por uncertainty detection
             Ganho estimado: -60% custo total

Mês 2:       Fase 3 (Opção A — RouteLLM pré-treinado)
             Ganho estimado: -70% custo

Mês 3+:      Fase 3 (Opção B) + Fase 4
             Roteador próprio treinado nos dados reais
             Ganho estimado: -75-80% custo com melhoria contínua
```

---

## 6. Considerações de segurança para routing multi-provider

Com dois providers rodando em paralelo, surgem novos vetores de risco:

1. **Dados sensíveis no provider errado:** Tasks rotuladas como `safe_only=True` NUNCA devem ir para kiro-cli (dados sairiam para Bedrock/Anthropic). O router deve verificar o flag antes de qualquer decisão.

2. **Fallback inseguro:** Se kiro-cli falhar, o fallback deve ser opencode/minimax, não expor o erro raw ao usuário e não retentar com contexto sensível em provider diferente.

3. **Auditoria de routing:** Cada decisão de routing deve ser logada em `security_events.jsonl` com: prompt_hash, task_type, backend_escolhido, safe_only_flag, reason.

4. **Throttling assimétrico:** Se o LiteLLM atingir rate limit, o fallback para kiro-cli deve ser explícito e controlado — não automático para todas as tasks.
