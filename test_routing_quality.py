#!/usr/bin/env python3
"""
Routing quality test: validates NvidiaComplexityRouter against real KiroCrew prompts.

Tests 20 representative prompts and reports:
  - task_type accuracy (expected vs predicted)
  - complexity score reasonableness
  - routing decision (which backend/model would be selected)
  - latency on CPU
  - fallback behavior when model is unavailable

Usage:
  python test_routing_quality.py          # uses feature fallback (fast, no download)
  python test_routing_quality.py --model  # downloads and uses NVIDIA model (~800MB)
"""
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter, RouterResult
from kiro_crew.routing.routing_policy import make_routing_decision, RoutingDecision
from kiro_crew.routing.calibration import CalibrationStore
from kiro_crew.acp.types import ACP_BACKEND_KIRO, ACP_BACKEND_OPENCODE

USE_MODEL = "--model" in sys.argv

# ── Test prompts: (prompt, expected_task_type, expected_complexity_bucket) ──
# complexity_bucket: "low" (0-0.35), "medium" (0.35-0.65), "high" (0.65+)
TEST_CASES = [
    # Coding tasks → should route to strong model
    (
        "Write a Python function that implements a red-black tree with insert, delete, and search operations.",
        "Code Generation", "high",
    ),
    (
        "Debug this Python code: def fib(n): return fib(n-1) + fib(n-2)",
        "Code Generation", "medium",
    ),
    (
        "Write a SQL query to find the top 5 customers by revenue in the last 30 days.",
        "Code Generation", "medium",
    ),
    (
        "def hello(): print('hello')",  # trivial code — low
        "Code Generation", "low",
    ),
    # Chatbot / conversational → should route to cheap model
    (
        "Hi, how are you today?",
        "Chatbot", "low",
    ),
    (
        "What is the capital of Brazil?",
        "Open QA", "low",
    ),
    (
        "Thank you for your help!",
        "Chatbot", "low",
    ),
    # Summarization → medium
    (
        "Summarize the following article about climate change in 3 sentences: [long article text here]",
        "Summarization", "medium",
    ),
    (
        "Provide a brief summary of the main points discussed in the document.",
        "Summarization", "low",
    ),
    # Complex reasoning → high
    (
        "Analyze the time and space complexity of quicksort vs mergesort and explain when to prefer each, "
        "considering cache effects, worst-case guarantees, and memory constraints.",
        "Open QA", "high",
    ),
    (
        "Compare and contrast transformer architecture with LSTM for sequence modeling. "
        "Include discussion of attention mechanisms, parallelism, and memory requirements.",
        "Open QA", "high",
    ),
    # Extraction / classification → medium
    (
        "Extract all person names and their roles from the following meeting transcript.",
        "Extraction", "medium",
    ),
    (
        "Classify the sentiment of these 10 customer reviews as positive, negative, or neutral.",
        "Classification", "medium",
    ),
    # Rewrite → medium/low
    (
        "Rewrite this paragraph to be more concise and professional.",
        "Rewrite", "low",
    ),
    (
        "Translate the following Python code to TypeScript, maintaining the same logic.",
        "Rewrite", "medium",
    ),
    # Math / domain knowledge → high
    (
        "Derive the closed-form solution for the integral of x*sin(x) using integration by parts, "
        "step by step.",
        "Open QA", "high",
    ),
    # Background-style tasks (short, administrative)
    (
        "Create a title for this chat session about machine learning optimization.",
        "Text Generation", "low",
    ),
    (
        "Summarize the key points of our conversation so far in 2 sentences.",
        "Summarization", "low",
    ),
    # Brainstorming
    (
        "Brainstorm 10 ideas for a new mobile app feature that would improve productivity.",
        "Brainstorming", "medium",
    ),
    # Closed QA with context
    (
        "Based on the following code snippet, explain what the function does and identify any bugs:\n"
        "def sort(arr):\n    for i in range(len(arr)):\n        for j in range(i):\n            if arr[j] > arr[i]: arr[i], arr[j] = arr[j], arr[i]",
        "Closed QA", "high",
    ),
]

# Complexity bucket boundaries
COMPLEXITY_BUCKETS = {
    "low":    (0.0,  0.35),
    "medium": (0.35, 0.65),
    "high":   (0.65, 1.0),
}


def bucket(score: float) -> str:
    for name, (lo, hi) in COMPLEXITY_BUCKETS.items():
        if lo <= score <= hi:
            return name
    return "high"


def routing_label(decision: RoutingDecision) -> str:
    if decision.backend == ACP_BACKEND_KIRO:
        return "kiro-cli (Claude/Bedrock) [STRONG]"
    model = decision.model
    if "minimax" in model:
        return "opencode -> minimax-m3 [MEDIUM]"
    if "gemma" in model:
        return "opencode -> gemma-4-31b [CHEAP]"
    return f"opencode -> {model}"


def main():
    print("=" * 70)
    print("KiroCrew Routing Quality Test")
    print(f"Mode: {'NVIDIA model (real inference)' if USE_MODEL else 'Feature fallback (heuristic)'}")
    print("=" * 70)

    # Initialize router
    if USE_MODEL:
        model_dir = Path.home() / ".kiro" / "crew" / "models" / "nvidia-complexity-router"
        print(f"\nLoading NVIDIA model from {model_dir} ...")
        NvidiaComplexityRouter.reset_instance()
        router = NvidiaComplexityRouter.get_or_load(model_dir)
        if not router._loaded:
            print("⚠️  Model failed to load — falling back to feature heuristic")
    else:
        # Force fallback mode
        NvidiaComplexityRouter.reset_instance()
        router = NvidiaComplexityRouter.__new__(NvidiaComplexityRouter)
        router._model_dir = Path("/nonexistent")
        router._model = None
        router._tokenizer = None
        router._loaded = False

    calibration = CalibrationStore()
    print(f"Thresholds: kiro={calibration.thresholds()['kiro_threshold']}, medium={calibration.thresholds()['medium_threshold']}\n")

    # Run tests
    results = []
    total_latency = 0.0
    task_type_correct = 0
    complexity_correct = 0

    for i, (prompt, expected_task, expected_bucket) in enumerate(TEST_CASES, 1):
        t0 = time.monotonic()
        result: RouterResult = router.route(prompt)
        latency = (time.monotonic() - t0) * 1000
        total_latency += latency

        decision_chat = make_routing_decision(result, task_type="chat", kiro_available=True, calibration=calibration)
        decision_bg = make_routing_decision(result, task_type="background", calibration=calibration)

        got_bucket = bucket(result.complexity)
        task_ok = result.task_type == expected_task
        complexity_ok = got_bucket == expected_bucket

        if task_ok:
            task_type_correct += 1
        if complexity_ok:
            complexity_correct += 1

        task_icon = "OK" if task_ok else "XX"
        complexity_icon = "OK" if complexity_ok else "??"

        print(f"[{i:02d}] {prompt[:65]}...")
        print(f"      Task: {task_icon} {result.task_type:<22} (expected: {expected_task})")
        print(f"      Score: {complexity_icon} {result.complexity:.3f} [{got_bucket:<6}]   (expected: {expected_bucket})")
        print(f"      Chat routing: {routing_label(decision_chat)}")
        print(f"      Reasoning: {result.reasoning:.3f}  Creativity: {result.creativity:.3f}  Domain: {result.domain_knowledge:.3f}")
        print(f"      Latency: {latency:.1f}ms  Confidence: {result.confidence:.2f}")
        print()

    n = len(TEST_CASES)
    avg_latency = total_latency / n

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Task type accuracy:   {task_type_correct}/{n} ({100*task_type_correct/n:.0f}%)")
    print(f"Complexity accuracy:  {complexity_correct}/{n} ({100*complexity_correct/n:.0f}%)")
    print(f"Avg latency:          {avg_latency:.1f}ms")
    print(f"Mode:                 {'NVIDIA model' if USE_MODEL and router._loaded else 'Feature fallback'}")

    # Routing distribution
    decisions = [make_routing_decision(router.route(p), task_type="chat", kiro_available=True, calibration=calibration)
                 for p, _, _ in TEST_CASES]
    kiro_count = sum(1 for d in decisions if d.backend == ACP_BACKEND_KIRO)
    minimax_count = sum(1 for d in decisions if d.backend == ACP_BACKEND_OPENCODE and "minimax" in d.model)
    gemma_count = sum(1 for d in decisions if d.backend == ACP_BACKEND_OPENCODE and "gemma" in d.model)

    print(f"\nRouting distribution (chat mode, kiro available):")
    print(f"  kiro-cli:    {kiro_count:2d}/{n} ({100*kiro_count/n:.0f}%)  — high complexity / code tasks")
    print(f"  minimax-m3:  {minimax_count:2d}/{n} ({100*minimax_count/n:.0f}%)  — medium complexity")
    print(f"  gemma-4-31b: {gemma_count:2d}/{n} ({100*gemma_count/n:.0f}%)  — low complexity / background")

    cost_saving = (minimax_count * 0.5 + gemma_count * 0.05) / n  # rough relative cost
    print(f"\nEstimated cost vs. always-minimax: {100*(1-cost_saving):.0f}% reduction potential")

    if task_type_correct / n < 0.5:
        print("\n[WARN] LOW ACCURACY -- feature fallback may need tuning for KiroCrew prompts")
        print("   Consider downloading the NVIDIA model for much better accuracy (run with --model)")
    elif task_type_correct / n < 0.75:
        print("\n[OK] ACCEPTABLE -- routing is working but model would improve accuracy")
    else:
        print("\n[OK] GOOD -- routing is working well")


if __name__ == "__main__":
    main()
