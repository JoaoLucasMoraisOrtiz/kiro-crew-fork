"""KiroCrew intelligent routing pipeline.

Components:
- BackendPool: manages multiple ACP runtime backends simultaneously
- NvidiaComplexityRouter: NVIDIA DeBERTa-based task/complexity classifier
- RoutingDecision / make_routing_decision: policy engine with calibrated thresholds
- FeedbackCollector: passive feedback collection (model switches, regenerations)
- CalibrationStore: offline threshold adjustment without retraining
"""
from kiro_crew.routing.backend_pool import BackendPool
from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter, RouterResult
from kiro_crew.routing.routing_policy import RoutingDecision, make_routing_decision
from kiro_crew.routing.feedback_collector import FeedbackCollector, FeedbackEvent
from kiro_crew.routing.calibration import CalibrationStore

__all__ = [
    "BackendPool",
    "NvidiaComplexityRouter",
    "RouterResult",
    "RoutingDecision",
    "make_routing_decision",
    "FeedbackCollector",
    "FeedbackEvent",
    "CalibrationStore",
]
