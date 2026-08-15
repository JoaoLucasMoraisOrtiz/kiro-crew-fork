# Plano de Implementação: Pipeline de Routing SOTA com Feedback

**Data:** 2026-08-15  
**Branch de destino:** `breaking_chains`  
**Status:** PLANO — não implementado

---

## Visão geral do sistema final

```
Prompt do usuário
      ↓
┌─────────────────────────────────────────────────────────────────────┐
│                    KIROCREW ROUTING PIPELINE                        │
│                                                                     │
│  [1] MMBERT Router (0.3B, CPU, <30ms)                              │
│      → domínio (cs, math, biology, law...)                         │
│      → complexidade estimada                                        │
│                                                                     │
│  [2] ROUTING POLICY (rules engine com thresholds calibráveis)       │
│      + safe_only constraint                                         │
│      + task_type constraint (chat/background/subagent)              │
│      → (backend, model)                                            │
│                                                                     │
│  [3] EXECUTION                                                      │
│      → kiro-cli (Bedrock) ou opencode (LiteLLM)                    │
│                                                                     │
│  [4] FEEDBACK COLLECTOR (passivo + sinal explícito)                │
│      → routing_feedback.db                                          │
│                                                                     │
│  [5] OFFLINE CALIBRATOR (cron semanal)                             │
│      → ajusta thresholds sem retreino                               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Etapa 1 — Multi-backend pool + provider migration

### 1.1 O que implementar

Hoje cada sessão escolhe um `acp_backend` na criação e não muda. Para rotear entre kiro-cli e opencode por task, precisamos manter **dois runtimes simultâneos** no gateway.

**Arquivo principal:** `src/kiro_crew/session.py`

```python
# NOVO: src/kiro_crew/routing/backend_pool.py

from __future__ import annotations
import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kiro_crew.acp.runtime import AcpRuntime

logger = logging.getLogger(__name__)

class BackendPool:
    """Mantém um pool de AcpRuntimes por backend.
    
    Thread-safe: operações de criação são protegidas por asyncio.Lock.
    Cada backend tem no máximo um runtime compartilhado (multi-session).
    """
    
    def __init__(self) -> None:
        self._runtimes: dict[str, "AcpRuntime"] = {}
        self._lock = asyncio.Lock()
    
    async def get_or_create(
        self,
        backend: str,
        *,
        work_dir: str,
        mcp_gateway_overlay: str | None = None,
        sandbox_mode: str = "auto",
        agent: str = "",
    ) -> "AcpRuntime":
        """Retorna um runtime inicializado para o backend. Cria se necessário."""
        async with self._lock:
            if backend not in self._runtimes:
                from kiro_crew.acp.runtime import AcpRuntime
                rt = AcpRuntime(
                    acp_backend=backend,
                    work_dir=work_dir,
                    mcp_gateway_overlay=mcp_gateway_overlay,
                    sandbox_mode=sandbox_mode,
                    agent=agent,
                )
                await rt.spawn()
                self._runtimes[backend] = rt
                logger.info("BackendPool: spawned runtime for backend=%r", backend)
            return self._runtimes[backend]
    
    async def kill_all(self) -> None:
        """Encerra todos os runtimes gerenciados."""
        for backend, rt in self._runtimes.items():
            try:
                await rt.kill()
                logger.info("BackendPool: killed runtime for backend=%r", backend)
            except Exception:
                logger.warning("BackendPool: error killing backend=%r", backend, exc_info=True)
        self._runtimes.clear()
```

**Integração em `providers/acp.py`:**

A lógica de criação de sessão em `_start_kiro_runtime_impl()` precisa consultar o router antes de selecionar o runtime. O provider precisa ter acesso ao pool.

### 1.2 Preservar comportamento existente

**Regra de preservação:** Se `KIROCREW_ROUTING_ENABLED=0` (env var) OU `routing.enabled: false` em `config.json`, o comportamento atual é preservado 100%: `acp_backend` da config governa tudo, sem router.

### 1.3 Testes da Etapa 1

**Unitários (`test/test_backend_pool.py`):**
- `test_get_or_create_spawns_once()` — chamadas repetidas retornam o mesmo runtime
- `test_kill_all_encerra_todos()` — todos os runtimes são encerrados
- `test_concurrent_get_or_create_safe()` — 10 coroutines simultâneas, apenas 1 spawn
- `test_backend_not_found_raises()` — backend inválido falha com erro claro

**Integração (`test/test_routing_integration.py`):**
- `test_routing_disabled_uses_config_backend()` — KIROCREW_ROUTING_ENABLED=0 usa config
- `test_routing_enabled_creates_pool()` — pool criado quando routing habilitado
- `test_session_uses_router_decision()` — sessão criada no backend correto

**Regressão (preservar comportamento atual):**
- Rodar suite completa: `pytest test/ -k "not slow" --override-ini="addopts= "`
- Assegurar 0 falhas em tests que usam `AcpRuntime` diretamente

---

## Etapa 2 — MMBERT como router semântico

### 2.1 Análise do modelo

**Modelo:** `nvidia/prompt-task-and-complexity-classifier`

| Característica | Valor |
|---|---|
| Arquitetura | DeBERTa-v3-base (encoder-only) |
| Parâmetros | 0.2B — **menor que o mmbert** |
| Tamanho em disco | ~0.8GB (F32 safetensors), ~200MB INT8 quantizado |
| Formatos disponíveis | Safetensors (1 quantized variant no model tree) |
| Output nativo | `prompt_complexity_score` (0–1, weighted sum de 6 dimensões) |
| Task types | 11 classes (Code Generation, Open QA, Summarization, Chatbot, etc.) |
| Acurácia task | **98.1%** (10-fold cross-validation) |
| Complexity accuracy | 93.7–99.7% por dimensão |
| Contexto máximo | 512 tokens (DeBERTa-v3-base default) |
| Licença | NVIDIA Open Model License (uso comercial permitido) |

**Por que o NVIDIA é superior ao mmbert para routing:**

O `prompt_complexity_score` já é o que precisamos — calculado como:
```
0.35 * creativity + 0.25 * reasoning + 0.15 * constraints + 
0.15 * domain_knowledge + 0.05 * contextual_knowledge + 0.05 * few_shots
```

Com mmbert, precisaríamos derivar complexidade a partir de domínio (proxy). Com o NVIDIA, o score é direto, supervisionado por humanos em 4024 prompts reais.

O task type também é diretamente útil para routing:
- `Code Generation` → sempre modelo forte (kiro-cli ou minimax-m3)
- `Chatbot` → pode usar modelo barato
- `Summarization` → modelo médio

**Decisão de inferência: LOCAL via PyTorch com quantização dinâmica INT8**

ONNX não disponível out-of-the-box (sem ONNX file no repo), mas DeBERTa-v3-base é bem suportado com `torch.quantization`. Resultado: ~200MB RAM, 30-60ms na CPU.

Fallback: feature-based se modelo não disponível (preserva funcionamento sem download).

### 2.2 O que implementar

**Arquivo:** `src/kiro_crew/routing/mmbert_router.py`

```python
"""
NVIDIA DeBERTa-based prompt complexity router for task-to-backend routing.

Uses nvidia/prompt-task-and-complexity-classifier (DeBERTa-v3-base, 0.2B) for
simultaneous task type classification and complexity scoring.

Decision: LOCAL inference, not API.
  Rationale: (1) zero marginal cost per query, (2) deterministic latency,
  (3) no network dependency for the routing layer, (4) privacy-preserving.

Memory optimization: torch.quantization.quantize_dynamic (INT8) → ~200MB RAM.
Latency: 30-60ms on CPU (DeBERTa-v3-base with INT8 quantization).
Fallback: feature-based if model unavailable (gateway works without download).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_ID = "nvidia/prompt-task-and-complexity-classifier"

# Task types that typically require stronger models regardless of complexity score
_STRONG_TASK_TYPES = frozenset({"Code Generation", "Closed QA"})
# Task types that can use cheaper models even at medium complexity
_WEAK_TASK_TYPES = frozenset({"Chatbot", "Other"})


@dataclass
class RouterResult:
    task_type: str        # "Code Generation", "Open QA", "Chatbot", etc.
    complexity: float     # prompt_complexity_score [0, 1] from model
    reasoning: float      # reasoning dimension [0, 1]
    creativity: float     # creativity dimension [0, 1]
    domain_knowledge: float
    confidence: float     # task classification confidence
    latency_ms: float
    features: dict        # raw features for logging/calibration


class NvidiaComplexityRouter:
    """Wraps nvidia/prompt-task-and-complexity-classifier for routing decisions.
    
    Loaded once at gateway startup, shared across all sessions.
    Thread-safe for inference.
    """
    
    _instance: "NvidiaComplexityRouter | None" = None
    
    def __init__(self, model_cache_dir: Path) -> None:
        self._model_dir = model_cache_dir
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False
    
    @classmethod
    def get_or_load(cls, model_cache_dir: Path | None = None) -> "NvidiaComplexityRouter":
        """Singleton accessor — loads model once."""
        if cls._instance is None:
            cache = model_cache_dir or (
                Path.home() / ".kiro" / "crew" / "models" / "nvidia-complexity-router"
            )
            cls._instance = NvidiaComplexityRouter(cache)
            cls._instance._lazy_load()
        return cls._instance
    
    def _lazy_load(self) -> None:
        """Download (once) and load model with INT8 quantization."""
        try:
            import torch
            import torch.quantization
            from transformers import AutoConfig, AutoTokenizer
            from huggingface_hub import PyTorchModelHubMixin
            import torch.nn as nn
            import numpy as np
            
            # Load the custom model architecture from HuggingFace
            # The model requires its custom class (MeanPooling + multi-heads)
            # We use huggingface_hub's snapshot_download to get it locally
            from huggingface_hub import snapshot_download
            
            if not (self._model_dir / "config.json").exists():
                logger.info("NvidiaComplexityRouter: downloading %s ...", _MODEL_ID)
                snapshot_download(repo_id=_MODEL_ID, local_dir=str(self._model_dir))
            
            # Load via transformers with the HubMixin custom class
            config = AutoConfig.from_pretrained(str(self._model_dir))
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))
            
            # Import the custom class definition from the model card
            # (or replicate it locally — we replicate to avoid exec() risks)
            self._model = _load_nvidia_model(str(self._model_dir), config)
            
            # INT8 dynamic quantization: ~200MB RAM, 30-60ms CPU
            self._model = torch.quantization.quantize_dynamic(
                self._model,
                {nn.Linear},
                dtype=torch.qint8,
            )
            self._model.eval()
            self._loaded = True
            logger.info("NvidiaComplexityRouter: loaded with INT8 quantization")
            
        except Exception as e:
            logger.warning("NvidiaComplexityRouter: failed to load (%s), using fallback", e)
    
    def route(self, prompt: str) -> RouterResult:
        """Classify prompt complexity and task type. Falls back to features if unavailable."""
        t0 = time.monotonic()
        
        if not self._loaded or self._model is None:
            return self._feature_fallback(prompt, time.monotonic() - t0)
        
        try:
            import torch
            
            encoded = self._tokenizer(
                [f"Prompt: {prompt[:1500]}"],  # model trained with "Prompt: " prefix
                return_tensors="pt",
                add_special_tokens=True,
                max_length=512,
                padding="max_length",
                truncation=True,
            )
            
            with torch.inference_mode():
                result = self._model(encoded)
            
            # Extract first-batch results
            task_type = result["task_type_1"][0]
            confidence = float(result["task_type_prob"][0])
            complexity = float(result["prompt_complexity_score"][0])
            reasoning = float(result["reasoning"][0])
            creativity = float(result["creativity_scope"][0])
            domain_knowledge = float(result["domain_knowledge"][0])
            
            latency_ms = (time.monotonic() - t0) * 1000
            return RouterResult(
                task_type=task_type,
                complexity=complexity,
                reasoning=reasoning,
                creativity=creativity,
                domain_knowledge=domain_knowledge,
                confidence=confidence,
                latency_ms=latency_ms,
                features={
                    "task_type_2": result["task_type_2"][0],
                    "constraint_ct": result["constraint_ct"][0],
                    "few_shots": result["number_of_few_shots"][0],
                },
            )
        except Exception as e:
            logger.warning("NvidiaComplexityRouter.route failed: %s", e)
            return self._feature_fallback(prompt, time.monotonic() - t0)
    
    def _feature_fallback(self, prompt: str, elapsed: float) -> RouterResult:
        """Pure feature-based fallback when model unavailable."""
        import re
        score = 0.0
        for pattern, weight in [
            (r"implement|refactor|debug|write.*code|def |class ", 0.35),
            (r"first.*then|step \d|passo \d", 0.20),
            (r"analise|compare|explain why|por que", 0.15),
            (r"\$\$|\\frac|integral|calcule", 0.10),
        ]:
            if re.search(pattern, prompt, re.I):
                score += weight
        score += min(len(prompt.split()) / 500, 1.0) * 0.15
        
        # Infer task type from patterns
        task_type = "Other"
        if re.search(r"```|def |class |implement|debug|code", prompt, re.I):
            task_type = "Code Generation"
        elif re.search(r"summarize|summarise|resumo", prompt, re.I):
            task_type = "Summarization"
        
        return RouterResult(
            task_type=task_type,
            complexity=min(score, 1.0),
            reasoning=min(score * 0.8, 1.0),
            creativity=0.1,
            domain_knowledge=min(score * 0.5, 1.0),
            confidence=0.0,
            latency_ms=elapsed * 1000,
            features={"fallback": True},
        )


def _load_nvidia_model(model_dir: str, config: Any) -> Any:
    """Load the NVIDIA custom multi-head DeBERTa model.
    
    Replicates the CustomModel class from the model card locally
    to avoid exec() of untrusted remote code.
    """
    import torch
    import torch.nn as nn
    import numpy as np
    from transformers import AutoModel
    
    class MeanPooling(nn.Module):
        def forward(self, last_hidden_state, attention_mask):
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            return torch.sum(last_hidden_state * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
    
    class MulticlassHead(nn.Module):
        def __init__(self, input_size, num_classes):
            super().__init__()
            self.fc = nn.Linear(input_size, num_classes)
        def forward(self, x):
            return self.fc(x)
    
    class NvidiaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(model_dir)
            self.pool = MeanPooling()
            hidden = self.backbone.config.hidden_size
            self.heads = nn.ModuleList([
                MulticlassHead(hidden, sz)
                for sz in config.target_sizes.values()
            ])
            self.config = config
        
        def forward(self, batch):
            out = self.backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            pooled = self.pool(out.last_hidden_state, batch["attention_mask"])
            logits = [head(pooled) for head in self.heads]
            return _process_nvidia_logits(logits, config)
    
    model = NvidiaModel()
    # Load pretrained weights
    import safetensors.torch
    weights_path = Path(model_dir) / "model.safetensors"
    if weights_path.exists():
        safetensors.torch.load_model(model, str(weights_path))
    return model


def _process_nvidia_logits(logits: list, config: Any) -> dict:
    """Process raw logits into the structured output dict."""
    import torch
    import numpy as np
    
    result = {}
    targets = list(config.target_sizes.keys())
    
    for i, target in enumerate(targets):
        probs = torch.softmax(logits[i], dim=1).detach().cpu().numpy()
        
        if target == "task_type":
            top2_idx = np.argsort(probs[0])[::-1][:2]
            result["task_type_1"] = [config.task_type_map[str(top2_idx[0])]]
            result["task_type_2"] = [config.task_type_map[str(top2_idx[1])] if probs[0][top2_idx[1]] >= 0.1 else "NA"]
            result["task_type_prob"] = [round(float(probs[0][top2_idx[0]]), 3)]
        else:
            weights = np.array(config.weights_map[target])
            scores = np.sum(probs * weights, axis=1) / config.divisor_map[target]
            result[target] = [round(float(s), 4) for s in scores]
    
    # Compute overall complexity score
    result["prompt_complexity_score"] = [
        round(
            0.35 * result.get("creativity_scope", [0])[0]
            + 0.25 * result.get("reasoning", [0])[0]
            + 0.15 * result.get("constraint_ct", [0])[0]
            + 0.15 * result.get("domain_knowledge", [0])[0]
            + 0.05 * result.get("contextual_knowledge", [0])[0]
            + 0.05 * result.get("number_of_few_shots", [0])[0],
            5,
        )
    ]
    return result
```

**Actualizar `routing_policy.py` para usar `NvidiaComplexityRouter` e aproveitar `task_type`:**

```python
# Em make_routing_decision, adicionar lógica de task_type:

# Code Generation sempre precisa de modelo forte (raciocínio preciso)
if result.task_type in _STRONG_TASK_TYPES and not safe_only:
    if kiro_available:
        return RoutingDecision(backend=ACP_BACKEND_KIRO, model="auto",
                              reason=f"task_type={result.task_type}", ...)
    return RoutingDecision(backend=ACP_BACKEND_OPENCODE, model="litellm/minimax-m3", ...)

# Chatbot/Other com complexity baixa → sempre barato
if result.task_type in _WEAK_TASK_TYPES and c < medium_t:
    return RoutingDecision(backend=ACP_BACKEND_OPENCODE, model="litellm/gemma-4-31b", ...)
```
from __future__ import annotations

import functools
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Model identifier on HuggingFace Hub
_MODEL_ID = "llm-semantic-router/mmbert32k-intent-classifier-merged"

# INT8 quantized ONNX model weighs ~300MB (vs 1.2GB F32 safetensors).
# We use the ONNX version for CPU-optimized inference via onnxruntime.
_ONNX_FILENAME = "onnx/model_quantized.onnx"

# Domain classes from the model. "other" = conversational/ambiguous.
_DOMAIN_CLASSES = [
    "biology", "business", "chemistry", "computer science",
    "economics", "engineering", "health", "history",
    "law", "math", "other", "philosophy", "physics", "psychology",
]

# Domains that typically require stronger models
_HARD_DOMAINS = frozenset({"math", "physics", "chemistry", "engineering", "law"})
_MEDIUM_DOMAINS = frozenset({"computer science", "economics", "biology", "health"})


@dataclass
class RouterResult:
    domain: str           # predicted domain class
    confidence: float     # model confidence [0, 1]
    complexity: float     # derived score [0, 1]
    latency_ms: float     # inference latency in ms
    features: dict        # raw features for logging/calibration


class MMBERTRouter:
    """Semantic router using the mmbert intent classifier.
    
    Loaded once at gateway startup, shared across all sessions.
    Thread-safe (ONNX Runtime sessions are thread-safe for inference).
    """
    
    _instance: "MMBERTRouter | None" = None
    
    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._session: Any = None  # onnxruntime.InferenceSession
        self._tokenizer: Any = None
        self._loaded = False
    
    @classmethod
    def get_or_load(cls, model_cache_dir: Path | None = None) -> "MMBERTRouter":
        """Singleton accessor — loads the model once."""
        if cls._instance is None:
            cache = model_cache_dir or Path.home() / ".kiro" / "crew" / "models" / "mmbert-router"
            cls._instance = MMBERTRouter(cache)
            cls._instance._lazy_load()
        return cls._instance
    
    def _lazy_load(self) -> None:
        """Download (once) and load model into ONNX Runtime session."""
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
            
            model_path = self._model_dir / "model_quantized.onnx"
            if not model_path.exists():
                self._download_onnx()
            
            # CPU-only, all optimizations enabled
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 2  # keep CPU usage bounded
            
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))
            self._loaded = True
            logger.info("MMBERTRouter: model loaded from %s", model_path)
        except ImportError as e:
            logger.warning("MMBERTRouter: onnxruntime not installed (%s), falling back to features", e)
        except Exception as e:
            logger.warning("MMBERTRouter: failed to load model (%s), falling back to features", e)
    
    def _download_onnx(self) -> None:
        """Download INT8 ONNX model and tokenizer from HuggingFace Hub."""
        from huggingface_hub import snapshot_download
        logger.info("MMBERTRouter: downloading %s ...", _MODEL_ID)
        snapshot_download(
            repo_id=_MODEL_ID,
            local_dir=str(self._model_dir),
            allow_patterns=["onnx/model_quantized.onnx", "tokenizer*", "config.json", "*.json"],
        )
    
    def route(self, prompt: str) -> RouterResult:
        """Classify prompt and return routing decision."""
        t0 = time.monotonic()
        
        # Fallback to feature-based if model not loaded
        if not self._loaded or self._session is None:
            return self._feature_fallback(prompt, time.monotonic() - t0)
        
        try:
            # Truncate to 512 tokens for speed (most routing decisions don't need 32K)
            inputs = self._tokenizer(
                prompt[:2000],  # char limit before tokenization
                return_tensors="np",
                truncation=True,
                max_length=512,
                padding=True,
            )
            outputs = self._session.run(
                None,
                {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]},
            )
            logits = outputs[0][0]
            probs = _softmax(logits)
            pred_idx = int(np.argmax(probs))
            domain = _DOMAIN_CLASSES[pred_idx]
            confidence = float(probs[pred_idx])
            
            # Derive complexity from domain + confidence + text features
            complexity = self._derive_complexity(prompt, domain, confidence)
            
            latency_ms = (time.monotonic() - t0) * 1000
            return RouterResult(
                domain=domain,
                confidence=confidence,
                complexity=complexity,
                latency_ms=latency_ms,
                features={"prompt_len": len(prompt), "domain": domain, "confidence": confidence},
            )
        except Exception as e:
            logger.warning("MMBERTRouter.route failed: %s, using fallback", e)
            return self._feature_fallback(prompt, time.monotonic() - t0)
    
    def _derive_complexity(self, prompt: str, domain: str, confidence: float) -> float:
        """Map domain + confidence to a 0-1 complexity score.
        
        High complexity: hard domain + high confidence = model is sure this is hard.
        Low complexity: "other" + any confidence = conversational/simple.
        """
        import re
        
        # Domain-based base score
        if domain in _HARD_DOMAINS:
            base = 0.7
        elif domain in _MEDIUM_DOMAINS:
            base = 0.45
        elif domain == "other":
            base = 0.15
        else:
            base = 0.30
        
        # Amplify with confidence (model certainty about the domain)
        domain_score = base * (0.5 + 0.5 * confidence)
        
        # Text features as supplementary signal
        has_code = bool(re.search(r"```|def |class |import ", prompt))
        has_multi_step = bool(re.search(r"first.*then|step \d|passo \d", prompt, re.I))
        has_long_prompt = len(prompt) > 800
        
        feature_bonus = 0.1 * has_code + 0.05 * has_multi_step + 0.05 * has_long_prompt
        
        return min(domain_score + feature_bonus, 1.0)
    
    def _feature_fallback(self, prompt: str, elapsed: float) -> RouterResult:
        """Pure feature-based fallback when model is unavailable."""
        import re
        score = 0.0
        for pattern, weight in [
            (r"implement|refactor|debug|write.*code", 0.35),
            (r"first.*then|step \d|passo \d", 0.20),
            (r"analise|compare|explain why|por que", 0.15),
            (r"\$\$|\\frac|integral|calcule", 0.10),
        ]:
            if re.search(pattern, prompt, re.I):
                score += weight
        score += min(len(prompt.split()) / 500, 1.0) * 0.15
        return RouterResult(
            domain="other",
            confidence=0.0,
            complexity=min(score, 1.0),
            latency_ms=elapsed * 1000,
            features={"fallback": True, "prompt_len": len(prompt)},
        )


def _softmax(x: "np.ndarray") -> "np.ndarray":
    e = np.exp(x - np.max(x))
    return e / e.sum()
```

**Arquivo:** `src/kiro_crew/routing/routing_policy.py`

```python
"""
Routing policy: translates RouterResult into (backend, model) decision.
Thresholds are externally calibrated via CalibrationStore.
"""
from __future__ import annotations

from dataclasses import dataclass

from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE
from kiro_crew.routing.mmbert_router import RouterResult
from kiro_crew.routing.calibration import CalibrationStore


@dataclass
class RoutingDecision:
    backend: str
    model: str
    reason: str
    complexity: float
    domain: str


# Configurable thresholds (overridden by CalibrationStore)
_DEFAULT_THRESHOLDS = {
    "kiro_threshold": 0.65,    # complexity > this → kiro-cli
    "medium_threshold": 0.35,  # complexity > this → minimax-m3
    # below medium_threshold → gemma-4-31b
}


def make_routing_decision(
    result: RouterResult,
    task_type: str = "chat",       # "chat" | "background" | "subagent"
    safe_only: bool = False,
    kiro_available: bool = True,
    calibration: CalibrationStore | None = None,
) -> RoutingDecision:
    """Core routing logic. Pure function — easy to test."""
    thresholds = calibration.thresholds() if calibration else _DEFAULT_THRESHOLDS
    kiro_t = thresholds["kiro_threshold"]
    medium_t = thresholds["medium_threshold"]
    
    c = result.complexity
    domain = result.domain
    
    # Background tasks: always cheap model
    if task_type == "background":
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model="litellm/gemma-4-31b",
            reason=f"background, complexity={c:.2f}",
            complexity=c, domain=domain,
        )
    
    # Safe-only: never use kiro (data stays on-premises)
    if safe_only:
        model = "litellm/minimax-m3" if c > medium_t else "litellm/gemma-4-31b"
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model=model,
            reason=f"safe_only, complexity={c:.2f}",
            complexity=c, domain=domain,
        )
    
    # High complexity → kiro (best quality, has MCP tools, full Claude capability)
    if kiro_available and c > kiro_t:
        return RoutingDecision(
            backend=ACP_BACKEND_KIRO,
            model="auto",
            reason=f"high_complexity={c:.2f}>threshold={kiro_t}",
            complexity=c, domain=domain,
        )
    
    # Medium → minimax-m3
    if c > medium_t:
        return RoutingDecision(
            backend=ACP_BACKEND_OPENCODE,
            model="litellm/minimax-m3",
            reason=f"medium_complexity={c:.2f}",
            complexity=c, domain=domain,
        )
    
    # Low → gemma (free, fast, good for simple tasks)
    return RoutingDecision(
        backend=ACP_BACKEND_OPENCODE,
        model="litellm/gemma-4-31b",
        reason=f"low_complexity={c:.2f}",
        complexity=c, domain=domain,
    )
```

### 2.3 Memória e CPU: estratégia de otimização extrema

| Técnica | Economia de memória | Impacto em qualidade |
|---|---|---|
| `torch.quantization.quantize_dynamic` INT8 | ~0.8GB F32 → **~200MB INT8** | ~0.5% de acurácia |
| Truncação a 512 tokens (default DeBERTa) | -60% tempo vs 32K context | 0% (modelo foi treinado com 512) |
| `torch.inference_mode()` + `torch.no_grad()` | -20% RAM (sem grad tape) | 0% |
| `intra_op_num_threads=2` / CPU affinity | RAM previsível, CPU limitada | 0% |
| Lazy load (só na 1ª query) | Gateway start não sofre | 0% |
| Singleton (load uma vez) | 1 cópia para todas as sessões | 0% |

**Resultado esperado:** ~200MB RAM, latência 30-60ms na CPU.

**Comparação com mmbert:**
- mmbert: 0.3B params, ~300MB INT8, 14 classes (domínio), sem complexity score nativo
- NVIDIA: 0.2B params, ~200MB INT8, 11 classes (task type) + **complexity score direto 0–1**

**Fallback:** Feature-based automático se modelo não carregado (gateway funciona sem download).

### 2.4 Testes da Etapa 2

**Unitários (`test/test_nvidia_router.py`):**
```python
def test_feature_fallback_when_model_not_loaded():
    router = NvidiaComplexityRouter(Path("/nonexistent"))
    result = router.route("hello world")
    assert result.task_type == "Other"
    assert result.complexity < 0.3

def test_complexity_high_for_math_prompt():
    result = _feature_fallback_result("Derive the Fourier transform of e^(-x²)")
    assert result.complexity > 0.5

def test_task_type_code_for_code_prompt():
    result = _feature_fallback_result("Write a Python function that sorts a list")
    assert result.task_type == "Code Generation"

def test_complexity_low_for_casual_prompt():
    result = _feature_fallback_result("Hi, how are you?")
    assert result.complexity < 0.2

def test_routing_policy_code_generation_to_strong_model():
    """Code Generation sempre vai para modelo forte independente de complexity."""
    result = RouterResult(task_type="Code Generation", complexity=0.3,
                         reasoning=0.3, creativity=0.1, domain_knowledge=0.9,
                         confidence=0.97, latency_ms=5, features={})
    decision = make_routing_decision(result, kiro_available=True, safe_only=False)
    assert decision.backend == ACP_BACKEND_KIRO

def test_routing_policy_safe_only_never_kiro():
    result = RouterResult(task_type="Code Generation", complexity=0.9,
                         reasoning=0.9, creativity=0.1, domain_knowledge=0.9,
                         confidence=0.97, latency_ms=5, features={})
    decision = make_routing_decision(result, safe_only=True, kiro_available=True)
    assert decision.backend == ACP_BACKEND_OPENCODE

def test_routing_policy_chatbot_low_complexity_cheap():
    result = RouterResult(task_type="Chatbot", complexity=0.1,
                         reasoning=0.05, creativity=0.05, domain_knowledge=0.1,
                         confidence=0.9, latency_ms=5, features={})
    decision = make_routing_decision(result)
    assert decision.model == "litellm/gemma-4-31b"

def test_routing_policy_background_always_cheap():
    result = RouterResult(task_type="Code Generation", complexity=0.99,
                         reasoning=0.99, creativity=0.9, domain_knowledge=0.99,
                         confidence=0.99, latency_ms=5, features={})
    decision = make_routing_decision(result, task_type="background")
    assert decision.model == "litellm/gemma-4-31b"

def test_routing_policy_respects_calibration_threshold():
    store = CalibrationStore()
    store.set_threshold("kiro_threshold", 0.99)  # acima de tudo
    result = RouterResult(task_type="Open QA", complexity=0.8,
                         reasoning=0.8, creativity=0.1, domain_knowledge=0.7,
                         confidence=0.9, latency_ms=5, features={})
    decision = make_routing_decision(result, calibration=store, kiro_available=True)
    assert decision.backend == ACP_BACKEND_OPENCODE  # não atingiu threshold

def test_nvidia_model_output_has_complexity_score():
    """complexity score deve estar em [0, 1]."""
    result = RouterResult(task_type="Summarization", complexity=0.133,
                         reasoning=0.014, creativity=0.003, domain_knowledge=0.644,
                         confidence=0.95, latency_ms=10, features={})
    assert 0.0 <= result.complexity <= 1.0
```

---

## Etapa 3 — Mecanismo de feedback

### 3.1 Sinais de feedback disponíveis (sem UI nova)

**Sinais implícitos (já disponíveis no KiroCrew hoje):**

| Sinal | Localização | O que mede |
|---|---|---|
| **Troca manual de modelo** | `dashboard/chat_handlers.py` evento de model switch | Usuário insatisfeito com routing automático → sinal forte |
| **Regeneração de resposta** | `dashboard/chat_regenerate.py` | Resposta ruim, usuário quis outra |
| **Sessão abandonada** | `session.py` — sessão sem follow-up | Sem engajamento |
| **Mensagens de follow-up** | Comprimento e cadência | Resposta compreendida |
| **Stop reason** | `acp/client.py` `last_stop_reason` | `max_tokens` = resposta truncada (ruim) |
| **Compactação forçada** | `acp/session_handle.py` compaction events | Contexto muito longo → custo alto |

**Sinal mais valioso — troca manual de modelo:**

```
Usuário estava em "auto" → selecionou manualmente "kiro-cli/claude"
= O router escolheu modelo errado (fraco)
= Label de treinamento: (prompt_hash, kiro_was_better=True)

Usuário estava em "auto" → selecionou manualmente "gemma-4-31b" 
= O router foi conservador demais (usou modelo caro desnecessariamente)
= Label de treinamento: (prompt_hash, cheap_was_sufficient=True)
```

### 3.2 O que implementar

**Arquivo:** `src/kiro_crew/routing/feedback_collector.py`

```python
"""
Passive feedback collection for routing calibration.

Collects signals without any UI changes:
  1. model_switch: user manually changed model (strongest signal)
  2. message_regeneration: user requested regeneration
  3. session_metrics: response length, stop reason, engagement
  4. explicit_rating: future expansion point

All data stored in routing_feedback.db (SQLite, separate from memory.db).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class FeedbackEvent:
    event_type: str         # "model_switch" | "regeneration" | "session_end" | "explicit"
    session_key: str
    prompt_hash: str        # SHA256 of first 500 chars of prompt
    routing_backend: str    # what router chose
    routing_model: str
    routing_complexity: float
    routing_domain: str
    
    # Signal-specific fields
    switched_to_backend: str = ""   # for model_switch
    switched_to_model: str = ""
    stop_reason: str = ""           # "end_turn" | "max_tokens" | "cancelled"
    response_len: int = 0
    regenerated: bool = False
    explicit_score: float = -1.0    # -1 = not provided
    
    timestamp: float = 0.0
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()
    
    @staticmethod
    def prompt_hash(prompt: str) -> str:
        return hashlib.sha256(prompt[:500].encode()).hexdigest()[:16]


class FeedbackCollector:
    """Collects routing feedback events and stores them in SQLite."""
    
    def __init__(self, db_path: Path) -> None:
        self._db = db_path
        self._init_db()
    
    def _init_db(self) -> None:
        with sqlite3.connect(self._db) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS routing_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    session_key TEXT,
                    prompt_hash TEXT,
                    routing_backend TEXT,
                    routing_model TEXT,
                    routing_complexity REAL,
                    routing_domain TEXT,
                    switched_to_backend TEXT,
                    switched_to_model TEXT,
                    stop_reason TEXT,
                    response_len INTEGER,
                    regenerated INTEGER,
                    explicit_score REAL,
                    timestamp REAL,
                    extra_json TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prompt_hash ON routing_feedback(prompt_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_event_type ON routing_feedback(event_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON routing_feedback(timestamp)")
    
    def record(self, event: FeedbackEvent, extra: dict | None = None) -> None:
        """Persist a feedback event. Non-blocking (does not raise)."""
        try:
            with sqlite3.connect(self._db) as conn:
                conn.execute("""
                    INSERT INTO routing_feedback
                    (event_type, session_key, prompt_hash, routing_backend, routing_model,
                     routing_complexity, routing_domain, switched_to_backend, switched_to_model,
                     stop_reason, response_len, regenerated, explicit_score, timestamp, extra_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    event.event_type, event.session_key, event.prompt_hash,
                    event.routing_backend, event.routing_model,
                    event.routing_complexity, event.routing_domain,
                    event.switched_to_backend, event.switched_to_model,
                    event.stop_reason, event.response_len,
                    int(event.regenerated), event.explicit_score,
                    event.timestamp, json.dumps(extra or {}),
                ))
        except Exception:
            logger.debug("FeedbackCollector.record failed", exc_info=True)
    
    def get_stats(self, since_days: int = 30) -> dict:
        """Aggregate stats for calibration."""
        since = time.time() - since_days * 86400
        with sqlite3.connect(self._db) as conn:
            rows = conn.execute("""
                SELECT event_type, routing_backend, routing_model,
                       AVG(routing_complexity) as avg_complexity,
                       COUNT(*) as count
                FROM routing_feedback
                WHERE timestamp > ?
                GROUP BY event_type, routing_backend, routing_model
            """, (since,)).fetchall()
        return {
            "total_events": sum(r[4] for r in rows),
            "by_event": [dict(zip(["event", "backend", "model", "avg_complexity", "count"], r)) for r in rows],
        }
    
    def get_model_switch_labels(self, since_days: int = 30) -> list[dict]:
        """
        Returns model-switch events as training labels:
        {prompt_hash, was_routing_wrong: bool, should_have_been: str}
        """
        since = time.time() - since_days * 86400
        with sqlite3.connect(self._db) as conn:
            rows = conn.execute("""
                SELECT prompt_hash, routing_backend, routing_model,
                       switched_to_backend, switched_to_model, routing_complexity
                FROM routing_feedback
                WHERE event_type = 'model_switch' AND timestamp > ?
            """, (since,)).fetchall()
        return [
            {
                "prompt_hash": r[0],
                "routing_was_cheap": r[2] in ("litellm/gemma-4-31b",),
                "user_chose_expensive": r[4] in ("auto", "litellm/minimax-m3"),
                "routing_complexity": r[5],
                "routing_wrong": r[2] in ("litellm/gemma-4-31b",) and r[4] not in ("litellm/gemma-4-31b",),
            }
            for r in rows
        ]
```

**Integração dos sinais — onde hookar no código existente:**

1. **Troca de modelo:** `src/kiro_crew/dashboard/chat_handlers.py` — no handler que processa `slot.model` change:
   ```python
   # Após mudar o modelo, se estava em "auto routing":
   if old_was_auto_routed:
       feedback_collector.record(FeedbackEvent(
           event_type="model_switch",
           prompt_hash=FeedbackEvent.prompt_hash(last_prompt),
           routing_backend=slot.routing_decision.backend,
           routing_model=slot.routing_decision.model,
           routing_complexity=slot.routing_decision.complexity,
           routing_domain=slot.routing_decision.domain,
           switched_to_backend=new_backend,
           switched_to_model=new_model,
       ))
   ```

2. **Regeneração:** `src/kiro_crew/dashboard/chat_regenerate.py` — antes de processar o regen:
   ```python
   feedback_collector.record(FeedbackEvent(
       event_type="regeneration",
       prompt_hash=...,
       routing_backend=slot.routing_backend,
       ...
       regenerated=True,
   ))
   ```

3. **Fim de turno:** `src/kiro_crew/acp/client.py` após prompt response:
   ```python
   feedback_collector.record(FeedbackEvent(
       event_type="session_end",
       stop_reason=self.last_stop_reason,
       response_len=len(response),
       ...
   ))
   ```

### 3.3 Testes da Etapa 3

**Unitários (`test/test_feedback_collector.py`):**
```python
def test_record_and_retrieve():
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        collector = FeedbackCollector(Path(f.name))
        event = FeedbackEvent(
            event_type="model_switch",
            session_key="test",
            prompt_hash="abc123",
            routing_backend="opencode",
            routing_model="litellm/gemma-4-31b",
            routing_complexity=0.2,
            routing_domain="other",
            switched_to_backend="",
            switched_to_model="auto",
        )
        collector.record(event)
        labels = collector.get_model_switch_labels(since_days=1)
        assert len(labels) == 1
        assert labels[0]["routing_wrong"] == True

def test_record_does_not_raise_on_db_error():
    collector = FeedbackCollector(Path("/nonexistent/path.db"))
    # Should not raise — fail silently
    event = FeedbackEvent(event_type="test", session_key="x", prompt_hash="y",
                         routing_backend="x", routing_model="x",
                         routing_complexity=0.5, routing_domain="other")
    collector.record(event)  # must not raise

def test_get_stats_empty_db():
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        collector = FeedbackCollector(Path(f.name))
        stats = collector.get_stats()
        assert stats["total_events"] == 0

def test_model_switch_labels_detect_wrong_routing():
    # gemma routed → user switched to expensive = routing was wrong
    ...  # full implementation
```

---

## Etapa 4 — Calibração offline

### 4.1 O que implementar

**Arquivo:** `src/kiro_crew/routing/calibration.py`

```python
"""
Offline calibration store for routing thresholds.

No online ML training. Uses feedback statistics to adjust thresholds
deterministically. Runs as a weekly cron job.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_THRESHOLDS = {
    "kiro_threshold": 0.65,
    "medium_threshold": 0.35,
    "last_calibrated": 0.0,
    "calibration_version": 0,
    "total_events_seen": 0,
}


class CalibrationStore:
    """Persists and serves routing thresholds."""
    
    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (Path.home() / ".kiro" / "crew" / "routing_calibration.json")
        self._data: dict = self._load()
    
    def _load(self) -> dict:
        try:
            return json.loads(self._path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return dict(_DEFAULT_THRESHOLDS)
    
    def _save(self) -> None:
        self._path.write_text(json.dumps(self._data, indent=2))
    
    def thresholds(self) -> dict:
        return {k: self._data.get(k, _DEFAULT_THRESHOLDS[k])
                for k in ("kiro_threshold", "medium_threshold")}
    
    def set_threshold(self, key: str, value: float) -> None:
        self._data[key] = float(value)
        self._save()
    
    def calibrate(self, feedback_collector: "FeedbackCollector") -> dict[str, str]:
        """
        Adjust thresholds based on accumulated feedback.
        
        Algorithm:
        1. Get model_switch labels (ground truth: router was wrong)
        2. Compute error rate by complexity bucket
        3. If high error rate in HIGH complexity (too many sent to cheap) → lower kiro_threshold
        4. If high error rate in LOW complexity (too many sent to expensive) → raise thresholds
        5. Bounded adjustment: ±0.05 per calibration run (prevent oscillation)
        
        Returns: dict of changes made.
        """
        from kiro_crew.routing.feedback_collector import FeedbackCollector
        
        labels = feedback_collector.get_model_switch_labels(since_days=30)
        if len(labels) < 10:
            return {"status": "insufficient_data", "labels": len(labels)}
        
        # Compute error rates by complexity bucket
        high_complex_wrong = sum(
            1 for l in labels if l["routing_complexity"] > 0.6 and l["routing_wrong"]
        )
        high_complex_total = sum(1 for l in labels if l["routing_complexity"] > 0.6) or 1
        
        low_complex_wrong = sum(
            1 for l in labels
            if l["routing_complexity"] < 0.4 and not l["routing_wrong"]
            and l["user_chose_expensive"]  # sent to cheap but user wanted expensive
        )
        low_complex_total = sum(1 for l in labels if l["routing_complexity"] < 0.4) or 1
        
        high_error_rate = high_complex_wrong / high_complex_total
        low_overrouting = low_complex_wrong / low_complex_total
        
        changes = {}
        current_kiro = self._data.get("kiro_threshold", 0.65)
        
        # Too many complex prompts going to cheap model → lower threshold
        if high_error_rate > 0.3:
            new_kiro = max(0.45, current_kiro - 0.05)
            changes["kiro_threshold"] = f"{current_kiro:.2f} → {new_kiro:.2f} (high_error_rate={high_error_rate:.2f})"
            self._data["kiro_threshold"] = new_kiro
        
        # Too many simple prompts going to expensive model → raise threshold
        elif low_overrouting > 0.3:
            new_kiro = min(0.85, current_kiro + 0.05)
            changes["kiro_threshold"] = f"{current_kiro:.2f} → {new_kiro:.2f} (over_routing={low_overrouting:.2f})"
            self._data["kiro_threshold"] = new_kiro
        
        self._data["last_calibrated"] = time.time()
        self._data["calibration_version"] = self._data.get("calibration_version", 0) + 1
        self._data["total_events_seen"] = self._data.get("total_events_seen", 0) + len(labels)
        self._save()
        
        return {
            "status": "ok",
            "labels": len(labels),
            "high_error_rate": high_error_rate,
            "low_overrouting": low_overrouting,
            **changes,
        }
```

**Cron job de calibração semanal:**

```python
# Registrar via mcp_cron ou cron_add na inicialização do gateway
# ~/.kiro/crew/crons/routing_calibrate.py

def routing_calibrate(ctx):
    from kiro_crew.routing.calibration import CalibrationStore
    from kiro_crew.routing.feedback_collector import FeedbackCollector
    from pathlib import Path
    
    store = CalibrationStore()
    collector = FeedbackCollector(Path.home() / ".kiro" / "crew" / "routing_feedback.db")
    
    result = store.calibrate(collector)
    
    if result.get("status") == "insufficient_data":
        raise ctx.Skip(f"only {result['labels']} labels, need 10+")
    
    msg = f"Router calibrated: {result}"
    ctx.notify(msg)
    raise ctx.Report(msg)
```

### 4.2 Testes da Etapa 4

**Unitários (`test/test_calibration.py`):**
```python
def test_calibrate_lowers_threshold_on_high_error():
    """Se muitos prompts complexos foram para modelo barato → threshold diminui."""
    ...

def test_calibrate_raises_threshold_on_over_routing():
    """Se usuários trocam modelo caro por barato → threshold aumenta."""
    ...

def test_calibrate_bounded_adjustment():
    """Ajuste não pode ultrapassar ±0.05 por ciclo."""
    ...

def test_calibrate_insufficient_data_returns_skip():
    """Com < 10 labels, calibração não altera thresholds."""
    ...

def test_thresholds_persist_across_instantiation():
    """Thresholds gravados em JSON sobrevivem reinicialização."""
    ...
```

---

## Resumo de todos os arquivos novos/modificados

### Novos arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/kiro_crew/routing/__init__.py` | Package |
| `src/kiro_crew/routing/backend_pool.py` | Multi-backend pool (Etapa 1) |
| `src/kiro_crew/routing/nvidia_router.py` | NVIDIA DeBERTa classifier + fallback (Etapa 2) |
| `src/kiro_crew/routing/routing_policy.py` | Política de routing com task_type (Etapa 2) |
| `src/kiro_crew/routing/feedback_collector.py` | Coleta de feedback passivo (Etapa 3) |
| `src/kiro_crew/routing/calibration.py` | Calibração offline (Etapa 4) |
| `test/test_backend_pool.py` | Testes Etapa 1 |
| `test/test_nvidia_router.py` | Testes Etapa 2 |
| `test/test_routing_policy.py` | Testes policy (Etapa 2) |
| `test/test_feedback_collector.py` | Testes Etapa 3 |
| `test/test_calibration.py` | Testes Etapa 4 |

### Arquivos modificados

| Arquivo | Mudança |
|---|---|
| `src/kiro_crew/providers/acp.py` | Consulta router antes de criar sessão |
| `src/kiro_crew/session.py` | Passa `RoutingDecision` para o slot |
| `src/kiro_crew/dashboard/chat_handlers.py` | Hook para sinal de troca de modelo |
| `src/kiro_crew/dashboard/chat_regenerate.py` | Hook para sinal de regeneração |
| `src/kiro_crew/acp/client.py` | Hook para sinal de fim de turno (stop_reason) |
| `src/kiro_crew/config/loader.py` | Novo campo `routing.enabled` |

---

## Cronograma e sequência de implementação

```
Semana 1: Etapa 1
  Dia 1-2: BackendPool + configuração
  Dia 3-4: Integração em providers/acp.py
  Dia 5:   Testes + regressão completa

Semana 2: Etapa 2 (parte 1)
  Dia 1-2: routing_policy.py + testes (sem modelo ainda)
  Dia 3-4: mmbert_router.py feature fallback + download ONNX
  Dia 5:   Integração + testes de latência

Semana 3: Etapa 3
  Dia 1-2: feedback_collector.py + DB schema
  Dia 3-4: Hooks nos 3 pontos de captura
  Dia 5:   Testes de integração do collector

Semana 4: Etapa 4
  Dia 1-2: calibration.py + algoritmo de ajuste
  Dia 3:   Cron job
  Dia 4-5: Testes end-to-end + validação do loop
```

---

## Critérios de validação por etapa

| Etapa | Critério de sucesso |
|---|---|
| 1 | Suite existente passa 100% com routing disabled; BackendPool cria exatamente 1 runtime por backend |
| 2 | MMBERT carrega em <5s, inferência <50ms na CPU; routing policy: 100% dos prompts de background vão para gemma; 0% de prompts com safe_only vão para kiro |
| 3 | Troca de modelo capturada em 100% dos casos; DB cresce sem exceções; sinal de stop_reason registrado |
| 4 | Com 20+ model_switch events sintéticos de "roteou errado", threshold diminui 0.05; threshold nunca sai do range [0.4, 0.9] |
