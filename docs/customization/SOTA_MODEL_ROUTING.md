# SOTA em Roteamento Inteligente de LLMs — Pesquisa e Aplicação ao Projeto

**Data:** 2026-08-15  
**Branch:** `breaking_chains`  
**Escopo:** Model routing / task-to-model routing para otimização custo-qualidade

---

## Sumário Executivo

O estado-da-arte em roteamento de LLMs (2024-2026) evoluiu de heurísticas simples para sistemas de 3 camadas com **roteador leve treinado**, **cascade com garantias estatísticas (conformal prediction)**, e **loop de feedback fechado (distillation co-optimization)**. Os melhores sistemas reduzem custo em **40–85%** mantendo **96–100% de qualidade** em tarefas estruturadas.

Nossa implementação atual (safe/not-safe baseado em `provider_id`) é uma **classificação estática de dados**, não um roteador dinâmico de dificuldade. Há uma lacuna significativa em relação ao SOTA, mas o gap pode ser fechado incrementalmente sem retraining de modelos.

---

## 1. Técnicas de Estimativa de Complexidade (SOTA)

### 1.1 Classificadores leves sobre embeddings do prompt

**Self-Route** (arXiv:2505.20664, 2025) usa representações de camadas intermediárias do próprio LLM para predizer se a tarefa é simples (sem CoT) ou complexa (com CoT). Reduz tokens em 30–55% comparado a raciocínio sempre-ligado.

**Prompt Difficulty Prediction** (arXiv:2511.03808, 2025) treina classificadores leves (DistilBERT, 66M params) em pares (prompt, binary_label) onde o label = modelo fraco acertou? Latência: 4–8ms por query, negligível.

**RouteNLP** (arXiv:2604.23577, 2026) usa DistilBERT-base com cabeça multi-tarefa:
- Input: texto do prompt + embedding de task type (64d)
- Output: tier predito (T1/T2/T3/T4)  
- Treinado com **preference data** + **golden labels** por tarefa
- Resultado: 62% redução de custo em produção (5K queries/dia, 8 semanas)

### 1.2 Heurísticas de tokens e features do prompt

**FrugalGPT** (Chen et al. 2024, Trans. MLR) usa features simples mas efetivas:
- Contagem de tokens do prompt
- Presença de código, tabelas, math
- Histórico de custo/acurácia por tipo de query

**Radar** (arXiv:2509.25426, 2025) usa um modelo de **Item Response Theory** (psicometria) para estimar dificuldade da query e capacidade do modelo — mapeia diretamente para o custo computacional necessário.

### 1.3 Uncertainty-based cascade (não requer training do roteador)

**AutoMix** (arXiv:2310.12963, 2024) usa **self-consistency**: gera k respostas com o modelo fraco. Se elas concordam → retorna a resposta do fraco. Se divergem → escala para o modelo forte.

**Token-level uncertainty** (equação de RouteNLP): 
```
u(model, query) = média(1 - P(token_i | tokens_anteriores))
```
Alto uncertainty → escala para tier superior. Requer acesso aos logits — funciona com modelos self-hosted, não com APIs opacas.

### 1.4 Conformal Prediction (garantias estatísticas)

**Conformal Cascade** (arXiv:2607.25018, 2026) define thresholds de deferral via conformal risk control:
- Calibração em ~500 exemplos por tier/tarefa
- Garante: P(baixa_qualidade AND não_escalado) ≤ α (ex: 5%)
- Sem treinamento de modelo, só calibração dos thresholds

---

## 2. Arquiteturas de Roteamento (SOTA)

### 2.1 RouteLLM (LMSYS/Berkeley, 2024) ⭐ Open Source

**Paper:** arXiv:2406.18665 | **Código:** https://github.com/lm-sys/RouteLLM

**Arquitetura:** Dois modelos (forte/fraco). 4 roteadores treinados em preference data do Chatbot Arena:
1. Similarity-Weighted (SW) Ranking — weighted Elo por similaridade com histórico
2. Matrix Factorization — função de scoring: P(modelo forte > modelo fraco | prompt)
3. BERT Classifier — prediz qual modelo responde melhor
4. Causal LLM Classifier — versão autoregressiva

**Resultados:**
- MT Bench: **85% redução de custo** com 95% do desempenho do GPT-4
- MMLU: **45% redução** com 95% de qualidade
- GSM8K: **35% redução**
- **Bate os sistemas comerciais** (Martian, Unify.ai) sendo 40% mais barato

**Limitação:** Treinado para par binário (forte/fraco), não múltiplos tiers.

### 2.2 RouteNLP (HKU + Stellaris AI, 2026) ⭐⭐ SOTA atual

**Paper:** arXiv:2604.23577 | **Código:** https://github.com/bettyguo/RouteNLP

**Arquitetura de 3 componentes:**

```
Query + TaskType
       ↓
[DistilBERT Router]   ← treinado em preference data + golden labels
  DistilBERT (66M)
  + task embedding (64d)
  + MLP routing head (4 tiers)
       ↓
Tier predito → gera resposta
       ↓
[Conformal Cascade]   ← calibrado via conformal prediction (sem treinamento)
  token uncertainty > δ_k_t → escala para tier superior
       ↓
[Co-Optimization Loop] ← fecha o ciclo de feedback
  Coleta falhas → clusteriza → distilação direcionada → re-treina roteador
```

**Resultados em produção (8 semanas, 5K queries/dia):**
- 58% redução de custo (vs. Always-Frontier)
- 91% de respostas aceitas por auditoria humana
- p99 latency: 387ms (vs. 1847ms com modelo único)
- Apenas 9.7% das queries precisaram do modelo frontier (T4)

### 2.3 FrugalGPT (Stanford, 2024)

**Paper:** Chen et al., Trans. MLR 2024

Cascade com orçamento explícito: dado um budget B, ativa modelos em ordem crescente de custo, aceita a resposta do mais barato que passa um scorer de qualidade (treinado). Sem roteador — é cascade puro.

### 2.4 AutoMix (Aggarwal et al., 2024)

**Paper:** arXiv:2310.12963

POMDP para decidir quando escalar: `self-consistency` do modelo fraco → se acordo alto, retorna; se baixo, paga o modelo forte. 50% de redução de custo com performance comparável. Não requer training — funciona zero-shot.

### 2.5 A Unified Approach to Routing and Cascading (ICML 2025)

**Paper:** arXiv:2410.10347

Demonstra que routing e cascading são pontos em um mesmo continuum. O ótimo teórico não é nem routing puro nem cascade puro, mas uma combinação. Fornece fundações matemáticas para os outros sistemas.

---

## 3. Métricas e Benchmarks SOTA

### 3.1 Métricas padrão

| Métrica | O que mede | Quem usa |
|---|---|---|
| **Quality Ratio** | Qualidade_roteado / Qualidade_sempre_forte | RouteNLP, RouteLLM |
| **Cost Ratio** | Custo_roteado / Custo_sempre_forte | RouteNLP, RouteLLM |
| **Pareto Frontier** | Curva qualidade vs. custo em todos os thresholds | Todos |
| **GPT-4 call %** | Fração de queries que precisaram do modelo caro | RouteLLM |
| **SLA Violation Rate** | % de queries que violaram constraint de qualidade | RouteNLP |
| **p99 latency** | Latência de cauda sob carga | RouteNLP |

### 3.2 Benchmarks de referência

- **MT Bench** — avaliação de chat multi-turn (RouteLLM baseline)
- **MMLU** — raciocínio multi-domínio
- **GSM8K** — raciocínio matemático
- **RouterBench** — benchmark dedicado para sistemas de routing (2024)
- **Arena Hard** — mais difícil que MT Bench, melhor discriminação

### 3.3 Resultados comparativos (MT Bench, 95% of GPT-4 quality)

| Sistema | GPT-4 calls needed | Custo vs. random |
|---|---|---|
| Random baseline | 50% | 1.0x |
| Martian (comercial) | ~35% | 0.7x |
| Unify.ai (comercial) | ~35% | 0.7x |
| RouteLLM Matrix Fac. + aug | **14%** | **0.25x** |
| RouteNLP (4 tiers) | ~10% | ~0.16x |

---

## 4. Melhores Práticas de Implementação

### 4.1 Latência do roteador

O roteador deve ser **ordens de magnitude mais rápido** que a inferência do modelo:

| Roteador | Latência | Viável? |
|---|---|---|
| Lookup de `provider_id` (atual) | ~0ms | ✅ (mas não é inteligente) |
| Heurística de tokens/features | ~1ms | ✅ |
| DistilBERT encoder | 4–8ms | ✅ |
| BERT-large | 15–30ms | ✅ |
| GPT-2 causal classifier | 50–100ms | ⚠️ |
| GPT-3.5 "meta-call" | 500–2000ms | ❌ (cancela o ganho) |

### 4.2 Fallback strategies

**Regra prática (RouteNLP):** Se o tier predito falha na checagem de confidence → escala para o próximo. Se o tier mais alto também falha → retorna a melhor resposta disponível com flag de baixa confiança.

**Para nosso contexto (2 modelos: gemma/minimax):**
- Tentativa no modelo mais barato → se confidence baixa → escala para minimax
- Nunca deixar a query sem resposta

### 4.3 Feedback loops e calibração contínua

1. **Recalibração dos thresholds:** semanalmente com conformal prediction (500 exemplos de calibração por task type)
2. **Co-optimization loop:** mensalmente — clusterizar falhas de escalação → distilação direcionada → re-treinar roteador
3. **Monitoring signals:** taxa de escalação por tipo de task (aumento > 10% relativo = alarme), qualidade amostrada, SLA violations

### 4.4 Quando NÃO usar routing

RouteNLP identifica casos onde routing tem benefício limitado:
- Volume < 100 queries/dia (overhead não compensa)
- Workload dominado por queries difíceis (> 50% precisariam do modelo forte)
- Single task homogênea (sem variação de dificuldade)
- Constraint de zero falhas (risco de degradação não aceitável)

---

## 5. Comparação: SOTA vs. Nossa Implementação Atual

### 5.1 Como o opencode decide o modelo quando recebe "auto"

Quando KiroCrew envia `"auto"` (ou `""`) como modelo, o opencode executa a seguinte lógica determinística, implementada em `acp/service.ts:defaultModelFromConfig()`:

```
1. Modelo configurado em opencode.jsonc ("model": "litellm/minimax-m3")
       ↓ se não configurado ou não disponível:
2. Primeiro modelo do provider "opencode" (free tier), ordenado por Provider.sort()
       ↓ se não existe provider opencode:
3. Melhor modelo de qualquer provider disponível, ordenado por Provider.sort()
       ↓ fallback:
4. "unknown/unknown" (falha)
```

**Provider.sort()** ordena os modelos segundo critérios internos do opencode (provavelmente por capability/status), não por custo ou complexidade. É uma **seleção estática, não dinâmica**.

**Conclusão:** O opencode não faz routing inteligente por dificuldade. Ele simplesmente pega o modelo configurado em `opencode.jsonc`. A decisão de qual modelo usar para cada task **é inteiramente do KiroCrew** — o opencode só executa.

### 5.2 O que temos hoje

```
Query chega
    ↓
[Filtro safe-only] ← classificação ESTÁTICA baseada em provider_id
    ↓ (se safe=true)
litellm/gemma-4-31b ou litellm/minimax-m3 (via "auto" do opencode)
    ↓ (se safe=false)
opencode/* free-tier models
```

**Limitações:**
- Não estima dificuldade da query
- Não aprende com falhas
- Não tem cascade (se o modelo fraco falha, não escala)
- "auto" delega a escolha ao opencode, que não tem routing

### 5.2 Gap em relação ao SOTA

| Dimensão | Nosso estado | SOTA | Gap |
|---|---|---|---|
| Estimativa de dificuldade | Nenhuma | DistilBERT router (4ms) | Alto |
| Cascade | Não tem | Conformal cascade automático | Alto |
| Feedback loop | Não tem | Co-optimization mensal | Alto |
| Classificação estática | Sim (safe/not-safe) | Pode complementar routing | Baixo |
| Latência de roteamento | ~0ms | 4–8ms | Irrelevante |
| Número de modelos | 2 (gemma, minimax) | 4 tiers | Médio |

### 5.3 O que a nossa safe/not-safe implementação resolve que o SOTA não aborda

O SOTA foca em **custo vs. qualidade** assumindo que todos os modelos são confiáveis. Nossa classificação `safe/not-safe` resolve um problema diferente: **privacidade e conformidade de dados** — nenhum paper de routing aborda isso. É uma dimensão ortogonal e valiosa para o nosso contexto (dados governamentais no SIGABE).

---

## 6. Melhorias Concretas e Aplicáveis

### 6.1 Imediato (zero training) — AutoMix style self-consistency

**Ideia:** Para sub-agentes e tarefas de background, usar auto-consistency como proxy de dificuldade:

```python
# Em src/kiro_crew/llm_helpers.py

async def run_bg_oneliner_with_routing(
    sessions, prompt, model=None, *, k_samples=2, threshold=0.85
):
    """Tenta o modelo barato k vezes; se concordarem, retorna. Se não, escala."""
    cheap_model = "litellm/gemma-4-31b"
    expensive_model = "litellm/minimax-m3"
    
    # Tenta k vezes com o modelo barato
    responses = [await run_bg_oneliner(sessions, prompt, model=cheap_model) 
                 for _ in range(k_samples)]
    
    # Mede concordância (similarity cosseno dos embeddings)
    agreement = compute_agreement(responses)
    
    if agreement >= threshold:
        return responses[0]  # Barato é suficiente
    else:
        return await run_bg_oneliner(sessions, prompt, model=expensive_model)
```

**Custo:** 2 calls ao modelo barato + 1 call ao modelo caro quando necessário. Com threshold 0.85, cerca de 30–40% das tasks escalaria → redução de ~60% vs. sempre usar minimax.

**Sem training necessário.** Pode implementar em 1 dia.

### 6.2 Curto prazo (1–2 semanas) — Feature-based router

Em vez de DistilBERT, usar features simples mas efetivas para classificar complexidade:

```python
# opencode_list_models.py -> novo arquivo: src/kiro_crew/routing/complexity_router.py

CHEAP_THRESHOLD = 0.35  # Abaixo → usa modelo barato

def estimate_complexity(prompt: str) -> float:
    """Score 0-1 de complexidade estimada."""
    features = {
        "token_count": len(prompt.split()) / 500,  # normalizado
        "has_code": int(bool(re.search(r"```|def |class |import ", prompt))),
        "has_math": int(bool(re.search(r"\$\$|\\\[|\\frac|integral", prompt))),
        "has_multi_step": int(bool(re.search(r"primeiro|depois|então|passo", prompt, re.I))),
        "has_analysis": int(bool(re.search(r"analise|compare|avalie|explique por que", prompt, re.I))),
        "question_depth": prompt.count("?"),
    }
    # Regressão logística simples, pesos aprendidos offline
    weights = [0.3, 0.2, 0.15, 0.15, 0.15, 0.05]
    return sum(w * v for w, v in zip(weights, features.values()))

def route_model(prompt: str, safe_only: bool = False) -> str:
    """Retorna o modelo ideal para o prompt dado."""
    complexity = estimate_complexity(prompt)
    
    if complexity < CHEAP_THRESHOLD:
        return "litellm/gemma-4-31b"  # safe + barato
    else:
        return "litellm/minimax-m3"   # safe + capaz
```

**Integração:** Substituir `"auto"` nos role_models por chamada ao router.  
**Custo:** Zero tokens extras. Latência < 1ms.  
**Estimativa de economia:** 30–50% em tarefas de background.

### 6.3 Médio prazo (3–4 semanas) — RouteLLM open-source

Usar o RouteLLM (GitHub: lm-sys/RouteLLM) como roteador pré-treinado:

```bash
pip install routellm
```

```python
# src/kiro_crew/routing/routellm_router.py
from routellm.controller import Controller

# Modelo pré-treinado no Chatbot Arena (sem training necessário)
controller = Controller(
    routers=["mf"],  # Matrix Factorization — melhor custo-benefício
    strong_model="litellm/minimax-m3",
    weak_model="litellm/gemma-4-31b",
)

def route(prompt: str, threshold: float = 0.11) -> str:
    """threshold = fração de calls ao modelo forte. 0.11 = 95% da qualidade do forte."""
    return controller.route(prompt, threshold=threshold)
```

**Resultado esperado (baseado em benchmark MT Bench):** 85% redução de calls ao modelo caro mantendo 95% de qualidade.  
**Risco:** Modelo pré-treinado no Chatbot Arena pode generalizar menos bem para tasks específicas do KiroCrew.

### 6.4 Longo prazo (2–3 meses) — RouteNLP-lite próprio

Para o caso SIGABE (dados governamentais, tasks bem definidas), treinar um roteador próprio:

1. Coletar 500–1000 exemplos de tasks de background do KiroCrew
2. Labeling: rodar cada prompt no gemma-4-31b e no minimax-m3, comparar quality
3. Treinar DistilBERT-base com cabeça binária (barato/caro)
4. Adicionar loop de feedback: todo mês, re-treinar com exemplos de escalação

**Resultado esperado:** 60–70% redução de custo em tasks de background, sem degradação.

---

## 7. Roadmap de Implementação Recomendado

```
Semana 1:  Implementar feature-based router (6.2) para role_models.background
           + Aplicar role_models config (barato para background já)
           Estimativa de ganho: -40% custo

Semana 3:  Integrar RouteLLM pre-trained (6.3) para chat sessions
           Estimativa de ganho cumulativo: -60% custo

Mês 2-3:  Coletar dados de calibração do uso real
           Treinar roteador próprio (6.4)
           Estimativa de ganho cumulativo: -70% custo

Mês 6:    Implementar loop de feedback + recalibração mensal
           Estimativa de ganho cumulativo: -75-80% custo
```

---

## 8. Fontes e Links

| Recurso | Link |
|---|---|
| RouteLLM (LMSYS, 2024) | https://arxiv.org/abs/2406.18665 |
| RouteLLM GitHub | https://github.com/lm-sys/RouteLLM |
| RouteLLM Blog Post | https://lmsys.org/blog/2024-07-01-routellm/ |
| RouteNLP (HKU, 2026) | https://arxiv.org/abs/2604.23577 |
| RouteNLP GitHub | https://github.com/bettyguo/RouteNLP |
| AutoMix | https://arxiv.org/abs/2310.12963 |
| FrugalGPT | Trans. MLR 2024, Chen et al. |
| Unified Routing+Cascading (ICML 2025) | https://arxiv.org/abs/2410.10347 |
| Self-Route (2025) | https://arxiv.org/abs/2505.20664 |
| Prompt Difficulty Prediction (2025) | https://arxiv.org/abs/2511.03808 |
| Conformal Cascade (2026) | https://arxiv.org/abs/2607.25018 |
| RouterBench | https://arxiv.org/abs/2403.12031 |
| Martian (comercial) | https://withmartian.com |
| Unify.ai (comercial) | https://unify.ai |
