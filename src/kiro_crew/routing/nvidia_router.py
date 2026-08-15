"""NVIDIA DeBERTa-based prompt complexity and task-type router.

Model: nvidia/prompt-task-and-complexity-classifier (DeBERTa-v3-base, 0.2B)
  - Classifies prompts into 11 task types (Code Generation, Open QA, Chatbot…)
  - Outputs prompt_complexity_score [0, 1] — weighted sum of 6 dimensions:
      0.35*creativity + 0.25*reasoning + 0.15*constraints +
      0.15*domain_knowledge + 0.05*contextual_knowledge + 0.05*few_shots

Decision: LOCAL inference only (not API).
  Rationale: (1) zero marginal cost per query, (2) deterministic latency,
  (3) no network dependency for the routing critical path,
  (4) prompt text never leaves the machine for classification.

Memory optimization: torch.quantization.quantize_dynamic (INT8) → ~200 MB RAM.
Expected latency: 30-60 ms on CPU with INT8-quantized DeBERTa-v3-base.

Fallback: pure feature-based heuristic when model is unavailable (gateway
continues to work without a model download or without torch installed).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_ID = "nvidia/prompt-task-and-complexity-classifier"

# Task types whose prompts should almost always go to the strongest available
# model, regardless of the computed complexity score.
_STRONG_TASK_TYPES = frozenset({"Code Generation", "Closed QA"})

# Task types whose prompts can generally use cheaper models even at medium
# complexity (conversational / creative tasks with tolerant quality bar).
_WEAK_TASK_TYPES = frozenset({"Chatbot", "Other"})

# All 11 task labels in the NVIDIA classifier
ALL_TASK_TYPES = frozenset({
    "Open QA", "Closed QA", "Summarization", "Text Generation",
    "Code Generation", "Chatbot", "Classification", "Rewrite",
    "Brainstorming", "Extraction", "Other",
})


@dataclass
class RouterResult:
    """Structured output of the complexity router.

    All scores are in [0, 1] unless noted otherwise.
    """
    task_type: str           # e.g. "Code Generation"
    complexity: float        # prompt_complexity_score — primary routing signal
    reasoning: float         # reasoning dimension
    creativity: float        # creativity dimension
    domain_knowledge: float  # domain-knowledge dimension
    confidence: float        # task-type classification confidence (softmax prob)
    latency_ms: float        # wall-clock time for inference in ms
    features: dict = field(default_factory=dict)  # extra fields for logging


class NvidiaComplexityRouter:
    """Wraps nvidia/prompt-task-and-complexity-classifier for routing decisions.

    Singleton: ``get_or_load()`` loads the model once per process and reuses it.
    Thread-safe for inference: PyTorch model inference in eval mode is safe for
    concurrent reads when no gradient computation is happening.

    The model is downloaded lazily on the first call if it is not already cached
    in ``model_cache_dir``. Failure during download or loading falls back to the
    feature-based heuristic silently.
    """

    _instance: "NvidiaComplexityRouter | None" = None

    def __init__(self, model_cache_dir: Path) -> None:
        self._model_dir = model_cache_dir
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False

    @classmethod
    def get_or_load(cls, model_cache_dir: Path | None = None) -> "NvidiaComplexityRouter":
        """Singleton accessor. Loads the model once per process."""
        if cls._instance is None:
            cache = model_cache_dir or (
                Path.home() / ".kiro" / "crew" / "models" / "nvidia-complexity-router"
            )
            cls._instance = NvidiaComplexityRouter(cache)
            cls._instance._lazy_load()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton — used in tests to isolate state."""
        cls._instance = None

    def _lazy_load(self) -> None:
        """Download (once) and load model with INT8 dynamic quantization.

        Uses torch.quantization.quantize_dynamic which replaces nn.Linear
        layers with INT8 counterparts, reducing memory from ~800 MB to ~200 MB
        with <1% accuracy loss.
        """
        try:
            import torch
            import torch.nn as nn
            import torch.quantization
            from transformers import AutoConfig, AutoTokenizer

            if not (self._model_dir / "config.json").exists():
                self._download()

            config = AutoConfig.from_pretrained(str(self._model_dir))
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))
            self._model = _build_nvidia_model(str(self._model_dir), config)

            # INT8 dynamic quantization: ~200 MB RAM, 30-60 ms CPU latency
            self._model = torch.quantization.quantize_dynamic(
                self._model,
                {nn.Linear},
                dtype=torch.qint8,
            )
            self._model.eval()
            self._loaded = True
            logger.info(
                "NvidiaComplexityRouter: model loaded (INT8) from %s", self._model_dir
            )
        except Exception as exc:
            logger.warning(
                "NvidiaComplexityRouter: failed to load model (%s) — "
                "falling back to feature heuristic",
                exc,
            )

    def _download(self) -> None:
        """Download model weights and tokenizer from HuggingFace Hub."""
        from huggingface_hub import snapshot_download
        logger.info("NvidiaComplexityRouter: downloading %s ...", _MODEL_ID)
        self._model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=_MODEL_ID,
            local_dir=str(self._model_dir),
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
        )

    # ── Public API ────────────────────────────────────────────────────────

    def route(self, prompt: str) -> RouterResult:
        """Classify the prompt and return a ``RouterResult``.

        Falls back to the feature-based heuristic when the model is not loaded
        or when inference raises an unexpected exception.
        """
        t0 = time.monotonic()
        if not self._loaded or self._model is None:
            return self._feature_fallback(prompt, time.monotonic() - t0)

        try:
            import torch

            encoded = self._tokenizer(
                # Model was trained with a "Prompt: " prefix — keep it.
                [f"Prompt: {prompt[:1500]}"],
                return_tensors="pt",
                add_special_tokens=True,
                max_length=512,
                padding="max_length",
                truncation=True,
            )
            with torch.inference_mode():
                result = self._model(encoded)

            complexity = float(result["prompt_complexity_score"][0])
            latency_ms = (time.monotonic() - t0) * 1000

            return RouterResult(
                task_type=result["task_type_1"][0],
                complexity=max(0.0, min(1.0, complexity)),
                reasoning=float(result.get("reasoning", [0.0])[0]),
                creativity=float(result.get("creativity_scope", [0.0])[0]),
                domain_knowledge=float(result.get("domain_knowledge", [0.0])[0]),
                confidence=float(result["task_type_prob"][0]),
                latency_ms=latency_ms,
                features={
                    "task_type_2": result.get("task_type_2", ["NA"])[0],
                    "constraint_ct": float(result.get("constraint_ct", [0.0])[0]),
                    "few_shots": float(result.get("number_of_few_shots", [0.0])[0]),
                    "model": "nvidia",
                },
            )
        except Exception as exc:
            logger.warning("NvidiaComplexityRouter.route failed: %s — using fallback", exc)
            return self._feature_fallback(prompt, time.monotonic() - t0)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _feature_fallback(self, prompt: str, elapsed_secs: float) -> RouterResult:
        """Pure regex/length heuristic — zero model dependencies."""
        score = 0.0
        for pattern, weight in [
            (r"implement|refactor|debug|write.*code|def |class |import ", 0.35),
            (r"first.*then|step \d|passo \d|after that", 0.20),
            (r"analise|compare|explain why|por que|analyze", 0.15),
            (r"\$\$|\\frac|integral|calcule|derivative", 0.10),
        ]:
            if re.search(pattern, prompt, re.I):
                score += weight
        score += min(len(prompt.split()) / 500.0, 1.0) * 0.15

        task_type = "Other"
        if re.search(r"```|def |class |implement|debug|code", prompt, re.I):
            task_type = "Code Generation"
        elif re.search(r"summarize|summarise|resumo|tldr", prompt, re.I):
            task_type = "Summarization"
        elif re.search(r"rewrite|rephrase|reword|reformulate", prompt, re.I):
            task_type = "Rewrite"

        complexity = min(score, 1.0)
        return RouterResult(
            task_type=task_type,
            complexity=complexity,
            reasoning=min(complexity * 0.8, 1.0),
            creativity=0.1,
            domain_knowledge=min(complexity * 0.5, 1.0),
            confidence=0.0,
            latency_ms=elapsed_secs * 1000,
            features={"fallback": True, "prompt_len": len(prompt)},
        )


# ── Model construction helpers ────────────────────────────────────────────────


def _build_nvidia_model(model_dir: str, config: Any) -> Any:
    """Instantiate and load the NVIDIA multi-head DeBERTa model.

    Replicates the CustomModel class from the model card locally to avoid
    eval() / exec() of untrusted remote code.

    The custom architecture:
      backbone: DeBERTa-v3-base
      pool:     mean-pool over non-padding tokens
      heads[k]: Linear(hidden_size → target_sizes[k]) per output
    """
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class _MeanPool(nn.Module):
        def forward(
            self, last_hidden_state: "torch.Tensor", attention_mask: "torch.Tensor"
        ) -> "torch.Tensor":
            mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            return torch.sum(last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

    class _Head(nn.Module):
        def __init__(self, in_size: int, out_size: int) -> None:
            super().__init__()
            self.fc = nn.Linear(in_size, out_size)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.fc(x)

    class _NvidiaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = AutoModel.from_pretrained(model_dir)
            self.pool = _MeanPool()
            hidden: int = self.backbone.config.hidden_size
            self.heads = nn.ModuleList(
                [_Head(hidden, sz) for sz in config.target_sizes.values()]
            )
            self._config = config

        def forward(self, batch: dict) -> dict:
            out = self.backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            pooled = self.pool(out.last_hidden_state, batch["attention_mask"])
            logits = [head(pooled) for head in self.heads]
            return _process_logits(logits, self._config)

    model = _NvidiaModel()

    # Load pretrained weights — prefer safetensors
    import os
    st_path = os.path.join(model_dir, "model.safetensors")
    bin_path = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.exists(st_path):
        import safetensors.torch
        safetensors.torch.load_model(model, st_path)
    elif os.path.exists(bin_path):
        state = torch.load(bin_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
    else:
        raise FileNotFoundError(f"No model weights found in {model_dir}")

    return model


def _process_logits(logits: list, config: Any) -> dict:
    """Convert raw head logits into the structured output dict.

    Mirrors the process_logits() logic from the NVIDIA model card exactly,
    replicating the weighted-sum complexity formula.
    """
    import torch
    import numpy as np

    result: dict = {}
    targets = list(config.target_sizes.keys())

    for i, target in enumerate(targets):
        probs: np.ndarray = torch.softmax(logits[i], dim=1).detach().cpu().numpy()

        if target == "task_type":
            top2 = np.argsort(probs[0])[::-1][:2]
            result["task_type_1"] = [config.task_type_map[str(top2[0])]]
            result["task_type_2"] = [
                config.task_type_map[str(top2[1])]
                if probs[0][top2[1]] >= 0.1
                else "NA"
            ]
            result["task_type_prob"] = [round(float(probs[0][top2[0]]), 3)]
        else:
            weights = np.array(config.weights_map[target])
            scores = np.sum(probs * weights, axis=1) / config.divisor_map[target]
            result[target] = [round(float(s), 4) for s in scores]

    # Overall complexity score (formula from model card)
    result["prompt_complexity_score"] = [
        round(
            0.35 * result.get("creativity_scope", [0.0])[0]
            + 0.25 * result.get("reasoning", [0.0])[0]
            + 0.15 * result.get("constraint_ct", [0.0])[0]
            + 0.15 * result.get("domain_knowledge", [0.0])[0]
            + 0.05 * result.get("contextual_knowledge", [0.0])[0]
            + 0.05 * result.get("number_of_few_shots", [0.0])[0],
            5,
        )
    ]
    return result
