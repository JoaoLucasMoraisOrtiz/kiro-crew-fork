"""
Tests for SVMRouter — covers loading, prediction, fallback, and integration.
"""
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from kiro_crew.routing.svm_router import SVMRouter, SVMRouterResult, svm_to_router_result


def _mock_svm_router(predicted: str = "not_cheap", confidence: float = 0.85, is_binary: bool = True) -> SVMRouter:
    """Create a mock SVMRouter that always returns a fixed prediction."""
    router = SVMRouter.__new__(SVMRouter)
    router._path = Path("/nonexistent")
    router._loaded = True
    mock_clf = MagicMock()
    mock_clf.predict_proba.return_value = [[0.15, 0.85]] if predicted != "cheap" else [[0.90, 0.10]]
    mock_clf.classes_ = ["cheap", "not_cheap"]
    mock_enc = MagicMock()
    mock_enc.encode.return_value = [[0.1] * 384]
    router._model_data = {
        "encoder_name": "sbert",
        "encoder": mock_enc,
        "classifier": mock_clf,
        "is_binary": is_binary,
        "labels": ["cheap", "not_cheap"],
        "val_accuracy": 0.86,
    }
    return router


class TestSVMRouterLoading:
    def test_unavailable_when_model_not_found(self, tmp_path):
        SVMRouter.reset_instance()
        router = SVMRouter(tmp_path / "nonexistent.pkl")
        router._lazy_load()
        assert not router.is_available
        SVMRouter.reset_instance()

    def test_fallback_when_not_loaded(self):
        router = SVMRouter.__new__(SVMRouter)
        router._path = Path("/x")
        router._loaded = False
        router._model_data = None
        result = router.predict("Write a function")
        assert result.predicted_class == "cheap"
        assert result.confidence == 0.0
        assert result.features.get("fallback") is True

    def test_is_available_false_when_not_loaded(self):
        router = SVMRouter.__new__(SVMRouter)
        router._loaded = False
        router._model_data = None
        assert not router.is_available

    def test_singleton_reset(self):
        SVMRouter.reset_instance()
        assert SVMRouter._instance is None


class TestSVMRouterPrediction:
    def test_not_cheap_returns_high_complexity(self):
        router = _mock_svm_router(predicted="not_cheap", confidence=0.85)
        result = router.predict("Write a quicksort implementation")
        assert result.predicted_class == "not_cheap"
        assert result.confidence > 0.5
        assert result.is_binary is True

    def test_cheap_returns_cheap(self):
        router = _mock_svm_router(predicted="cheap", confidence=0.90)
        result = router.predict("Hi how are you")
        assert result.predicted_class in ("cheap",)
        assert result.is_binary is True

    def test_latency_is_recorded(self):
        router = _mock_svm_router()
        result = router.predict("Hello")
        assert result.latency_ms >= 0.0

    def test_predict_returns_svm_router_result(self):
        router = _mock_svm_router()
        result = router.predict("test")
        assert isinstance(result, SVMRouterResult)


class TestSVMToRouterResult:
    def test_not_cheap_maps_to_high_complexity(self):
        svm_result = SVMRouterResult(
            predicted_class="not_cheap",
            confidence=0.85,
            is_binary=True,
            latency_ms=45.0,
        )
        from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter
        NvidiaComplexityRouter.reset_instance()
        router_result = svm_to_router_result(svm_result, "Write a red-black tree")
        assert router_result.complexity >= 0.50  # not cheap → strong routing
        assert router_result.confidence == 0.85

    def test_cheap_maps_to_low_complexity(self):
        svm_result = SVMRouterResult(
            predicted_class="cheap",
            confidence=0.92,
            is_binary=True,
            latency_ms=40.0,
        )
        from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter
        NvidiaComplexityRouter.reset_instance()
        router_result = svm_to_router_result(svm_result, "Hi")
        assert router_result.complexity <= 0.15
        assert router_result.task_type == "Chatbot"

    def test_svm_features_preserved(self):
        svm_result = SVMRouterResult(
            predicted_class="not_cheap",
            confidence=0.8,
            is_binary=True,
            latency_ms=50.0,
        )
        from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter
        NvidiaComplexityRouter.reset_instance()
        rr = svm_to_router_result(svm_result, "Implement an algorithm")
        assert rr.features.get("svm") is True
        assert rr.features.get("svm_class") == "not_cheap"


class TestSVMValidationAccuracy:
    """Integration test: validate SVM on actual holdout set if model is available."""

    def test_svm_model_available_and_accurate(self, tmp_path):
        """If the trained model exists, run it on the validation set."""
        from kiro_crew.routing.svm_router import _MODEL_PATH
        if not _MODEL_PATH.exists():
            pytest.skip("svm_router.pkl not found — run train_svm_router.py first")

        SVMRouter.reset_instance()
        router = SVMRouter.get_or_load()
        if not router.is_available:
            pytest.skip("SVM model failed to load")

        from kiro_crew.routing.training_data import VAL_DATA
        correct = 0
        for prompt, _, _, routing_label in VAL_DATA:
            result = router.predict(prompt)
            if result.is_binary:
                predicted_bin = result.predicted_class
                expected_bin = "cheap" if routing_label == "cheap" else "not_cheap"
                if predicted_bin == expected_bin:
                    correct += 1
            else:
                if result.predicted_class == routing_label:
                    correct += 1

        accuracy = correct / len(VAL_DATA)
        print(f"\nSVM validation accuracy: {accuracy:.1%} ({correct}/{len(VAL_DATA)})")
        assert accuracy >= 0.80, f"SVM accuracy {accuracy:.1%} is below 80% minimum"
        SVMRouter.reset_instance()
