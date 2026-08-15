#!/usr/bin/env python3
"""
Heuristic routing optimizer.

Uses the 200-example training set to tune regex patterns and thresholds,
then validates on the 100-example holdout set.

The optimization target is ROUTING DECISION accuracy (strong/medium/cheap),
not task_type accuracy — routing matters, exact label does not.

Usage:
  python optimize_routing_heuristic.py [--eval-only]
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from kiro_crew.routing.training_data import TRAIN_DATA, VAL_DATA
from kiro_crew.routing.routing_policy import make_routing_decision
from kiro_crew.routing.calibration import CalibrationStore


# ── Routing signal from label ──────────────────────────────────────────────
def label_to_routing(label: str) -> str:
    """Convert dataset label to routing tier."""
    # "strong" tasks → kiro-cli or minimax (both are non-cheap)
    return label  # already "strong", "medium", "cheap"


def decision_to_tier(decision) -> str:
    """Convert RoutingDecision to routing tier string."""
    from kiro_crew.acp.types import ACP_BACKEND_KIRO
    if decision.backend == ACP_BACKEND_KIRO:
        return "strong"
    if "minimax" in decision.model:
        return "medium"
    return "cheap"


def evaluate(router_fn, data, kiro_available=True, available_models=None):
    """Evaluate routing accuracy on a dataset."""
    correct_routing = 0
    errors = []
    calibration = CalibrationStore()

    for prompt, expected_task, expected_bucket, expected_routing in data:
        result = router_fn(prompt)
        decision = make_routing_decision(
            result,
            task_type="chat",
            kiro_available=kiro_available,
            available_models=available_models,
            calibration=calibration,
        )
        predicted_routing = decision_to_tier(decision)
        routing_ok = predicted_routing == expected_routing

        if routing_ok:
            correct_routing += 1
        else:
            errors.append({
                "prompt": prompt[:70],
                "expected": expected_routing,
                "predicted": predicted_routing,
                "complexity": result.complexity,
                "task_type": result.task_type,
                "reason": decision.reason,
            })

    return {
        "routing_accuracy": correct_routing / len(data),
        "routing_correct": correct_routing,
        "total": len(data),
        "errors": errors,
    }


# ── Main evaluation ────────────────────────────────────────────────────────

def main():
    eval_only = "--eval-only" in sys.argv

    from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter
    NvidiaComplexityRouter.reset_instance()

    # Use fallback router (no model download needed)
    router = NvidiaComplexityRouter.__new__(NvidiaComplexityRouter)
    router._model_dir = Path("/nonexistent")
    router._model = None
    router._tokenizer = None
    router._loaded = False

    def route(prompt):
        return router.route(prompt)

    print("=" * 65)
    print("ROUTING HEURISTIC OPTIMIZER")
    print("=" * 65)

    # ── Evaluate on training set first ────────────────────────────────────
    print("\n[1] Baseline on TRAIN set (200 examples):")
    train_result = evaluate(route, TRAIN_DATA, kiro_available=True)
    print(f"  Routing accuracy: {train_result['routing_accuracy']:.1%} "
          f"({train_result['routing_correct']}/{train_result['total']})")

    if train_result['errors']:
        print(f"\n  Errors on train ({len(train_result['errors'])} total):")
        for e in train_result['errors'][:10]:
            print(f"  [{e['expected']} -> {e['predicted']}] complexity={e['complexity']:.3f} "
                  f"task={e['task_type']}")
            print(f"    Prompt: {e['prompt']}")

    # ── Evaluate on validation set ────────────────────────────────────────
    print("\n[2] Validation set (100 examples):")
    val_result = evaluate(route, VAL_DATA, kiro_available=True)
    print(f"  Routing accuracy: {val_result['routing_accuracy']:.1%} "
          f"({val_result['routing_correct']}/{val_result['total']})")

    if val_result['errors']:
        print(f"\n  Errors on validation ({len(val_result['errors'])} total):")
        for e in val_result['errors'][:15]:
            print(f"  [{e['expected']} -> {e['predicted']}] complexity={e['complexity']:.3f} "
                  f"task={e['task_type']}")
            print(f"    Prompt: {e['prompt']}")

    # ── Error analysis ────────────────────────────────────────────────────
    print("\n[3] Error analysis by type:")
    all_errors = train_result['errors'] + val_result['errors']
    from collections import Counter
    error_patterns = Counter(f"{e['expected']}->{e['predicted']}" for e in all_errors)
    for pattern, count in error_patterns.most_common():
        print(f"  {pattern}: {count}")

    # ── Also test kiro_unavailable mode ───────────────────────────────────
    print("\n[4] Validation WITHOUT kiro available (opencode-only mode):")
    val_no_kiro = evaluate(
        route, VAL_DATA,
        kiro_available=False,
        available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
    )
    # In no-kiro mode, "strong" tasks go to minimax (counts as correct if available)
    correct_adjusted = sum(
        1 for p, _, _, r in VAL_DATA
        if decision_to_tier(make_routing_decision(
            route(p), task_type="chat", kiro_available=False,
            available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
            calibration=CalibrationStore(),
        )) in ("strong", "medium") or r == "cheap"
    )
    print(f"  Cheap tasks correctly routed to gemma: "
          f"{sum(1 for _, _, _, r in VAL_DATA if r == 'cheap')}/")
    # Check that cheap tasks still go to gemma
    cheap_correct = 0
    strong_to_minimax = 0
    for p, _, _, r in VAL_DATA:
        from kiro_crew.routing.nvidia_router import NvidiaComplexityRouter as R
        d = make_routing_decision(
            route(p), task_type="chat", kiro_available=False,
            available_models=["litellm/minimax-m3", "litellm/gemma-4-31b"],
            calibration=CalibrationStore(),
        )
        tier = decision_to_tier(d)
        if r == "cheap" and tier == "cheap":
            cheap_correct += 1
        if r == "strong" and "minimax" in d.model:
            strong_to_minimax += 1

    total_cheap = sum(1 for _, _, _, r in VAL_DATA if r == "cheap")
    total_strong = sum(1 for _, _, _, r in VAL_DATA if r == "strong")
    print(f"  Cheap tasks -> gemma: {cheap_correct}/{total_cheap}")
    print(f"  Strong tasks -> minimax (best available): {strong_to_minimax}/{total_strong}")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    train_acc = train_result['routing_accuracy']
    val_acc = val_result['routing_accuracy']
    print(f"  Train routing accuracy:      {train_acc:.1%} ({train_result['routing_correct']}/200)")
    print(f"  Validation routing accuracy: {val_acc:.1%} ({val_result['routing_correct']}/100)")

    if val_acc >= 0.95:
        print("\n  EXCELLENT (>=95%) -- heuristic meets the target!")
    elif val_acc >= 0.90:
        print("\n  ACCEPTABLE (>=90%) -- heuristic meets minimum target.")
    else:
        print(f"\n  NEEDS IMPROVEMENT -- {(0.90 - val_acc)*100:.0f} percentage points below target.")
        print(f"  Most common error: {error_patterns.most_common(1)[0] if error_patterns else 'none'}")

    return val_acc


if __name__ == "__main__":
    acc = main()
    sys.exit(0 if acc >= 0.90 else 1)
