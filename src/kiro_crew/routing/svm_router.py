"""
SVM-based routing classifier for KiroCrew.

Loads the trained model from svm_router.pkl (trained on 472 examples,
86% 2-class accuracy on 100-example holdout).

Encoder: paraphrase-multilingual-MiniLM-L12-v2 (118M, 50 languages)
Supports: EN, PT-BR, and 48 other languages

Fallback: if model not available, delegates to NvidiaComplexityRouter
which uses feature-based heuristic.
"""
from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_PATH = Path(__file__).parent / "svm_router.pkl"


@dataclass
class SVMRouterResult:
    """Result from the SVM classifier."""
    predicted_class: str      # "strong", "medium", "cheap" (3-class) or "not_cheap"/"cheap" (2-class)
    confidence: float         # max probability from SVM decision function
    is_binary: bool           # True if 2-class (not_cheap vs cheap)
    latency_ms: float
    features: dict = field(default_factory=dict)


class SVMRouter:
    """Multilingual SVM router trained on 472 code-agent routing examples.

    Uses paraphrase-multilingual-MiniLM-L12-v2 as encoder for robustness
    across PT-BR and EN prompts (common in KiroCrew's use cases).

    Model metrics (100-example holdout):
      2-class (not_cheap vs cheap): 86% accuracy
      3-class (strong/medium/cheap): 78% accuracy
    """

    _instance: "SVMRouter | None" = None

    def __init__(self, model_path: Path | None = None) -> None:
        self._path = model_path or _MODEL_PATH
        self._model_data: dict | None = None
        self._loaded = False

    @classmethod
    def get_or_load(cls, model_path: Path | None = None) -> "SVMRouter":
        """Singleton accessor."""
        if cls._instance is None:
            cls._instance = SVMRouter(model_path)
            cls._instance._lazy_load()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset for testing."""
        cls._instance = None

    def _lazy_load(self) -> None:
        """Load the pickled model."""
        try:
            with open(self._path, "rb") as f:
                self._model_data = pickle.load(f)
            self._loaded = True
            logger.info(
                "SVMRouter: loaded %s model (val_acc=%.1f%%)",
                self._model_data.get("encoder_name", "?"),
                self._model_data.get("val_accuracy", 0) * 100,
            )
        except FileNotFoundError:
            logger.info("SVMRouter: model not found at %s — train first with train_svm_router.py", self._path)
        except Exception as e:
            logger.warning("SVMRouter: failed to load (%s)", e)

    def predict(self, prompt: str) -> SVMRouterResult:
        """Predict routing class for a single prompt."""
        if not self._loaded or self._model_data is None:
            return SVMRouterResult(
                predicted_class="cheap",
                confidence=0.0,
                is_binary=True,
                latency_ms=0.0,
                features={"fallback": True},
            )

        t0 = time.monotonic()
        try:
            import scipy.sparse as sp

            enc_name = self._model_data["encoder_name"]
            encoder = self._model_data["encoder"]
            clf = self._model_data["classifier"]
            is_binary = self._model_data.get("is_binary", True)

            if enc_name == "sbert":
                X = encoder.encode([prompt], show_progress_bar=False)
            else:
                word_tfidf, char_tfidf = encoder
                X_word = word_tfidf.transform([prompt])
                X_char = char_tfidf.transform([prompt])
                X = sp.hstack([X_word, X_char])

            proba = clf.predict_proba(X)[0]
            import numpy as np
            proba = np.array(proba)
            pred_idx = int(proba.argmax())
            classes = clf.classes_
            predicted = classes[pred_idx]
            confidence = float(proba[pred_idx])

            latency_ms = (time.monotonic() - t0) * 1000
            return SVMRouterResult(
                predicted_class=predicted,
                confidence=confidence,
                is_binary=is_binary,
                latency_ms=latency_ms,
                features={"encoder": enc_name, "classes": list(classes)},
            )
        except Exception as e:
            logger.warning("SVMRouter.predict failed: %s", e)
            return SVMRouterResult(
                predicted_class="cheap",
                confidence=0.0,
                is_binary=True,
                latency_ms=(time.monotonic() - t0) * 1000,
                features={"error": str(e)},
            )

    @property
    def is_available(self) -> bool:
        return self._loaded


def svm_to_router_result(svm_result: SVMRouterResult, prompt: str) -> "Any":
    """Convert SVMRouterResult to RouterResult for use with routing_policy.

    Maps:
      "not_cheap" → Code Generation + high complexity (routes to strong)
      "strong"    → Code Generation + high complexity
      "medium"    → Open QA + medium complexity
      "cheap"     → Chatbot + low complexity
    """
    from kiro_crew.routing.nvidia_router import RouterResult

    if svm_result.is_binary:
        if svm_result.predicted_class == "not_cheap":
            # Use feature heuristic to sub-classify within not_cheap
            from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter
            router = NvidiaComplexityRouter.get_or_load()
            base = router._feature_fallback(prompt, 0)
            # Override complexity to be above medium threshold
            complexity = max(base.complexity, 0.55)
            return RouterResult(
                task_type=base.task_type,
                complexity=complexity,
                reasoning=complexity * 0.8,
                creativity=base.creativity,
                domain_knowledge=complexity * 0.6,
                confidence=svm_result.confidence,
                latency_ms=svm_result.latency_ms,
                features={"svm": True, "svm_class": svm_result.predicted_class},
            )
        else:
            # cheap → low complexity
            return RouterResult(
                task_type="Chatbot",
                complexity=0.05,
                reasoning=0.05,
                creativity=0.1,
                domain_knowledge=0.05,
                confidence=svm_result.confidence,
                latency_ms=svm_result.latency_ms,
                features={"svm": True, "svm_class": "cheap"},
            )
    else:
        # 3-class
        class_to_complexity = {"strong": 0.75, "medium": 0.40, "cheap": 0.05}
        class_to_task = {"strong": "Code Generation", "medium": "Open QA", "cheap": "Chatbot"}
        c = class_to_complexity.get(svm_result.predicted_class, 0.40)
        task = class_to_task.get(svm_result.predicted_class, "Other")
        return RouterResult(
            task_type=task,
            complexity=c,
            reasoning=c * 0.8,
            creativity=0.1,
            domain_knowledge=c * 0.6,
            confidence=svm_result.confidence,
            latency_ms=svm_result.latency_ms,
            features={"svm": True, "svm_class": svm_result.predicted_class},
        )
