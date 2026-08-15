#!/usr/bin/env python3
"""
Avalia o SVM router com e sem contexto de conversa, usando sessões reais do KiroCrew.

Para cada prompt real, testa 3 modos:
  - isolated:    classifica só o último prompt
  - context_2:   usa [prev_1, prev_2, CURRENT_PROMPT] concatenados
  - context_5:   usa [prev_1..prev_5, CURRENT_PROMPT] concatenados

Como não temos ground-truth para os prompts reais, usamos "concordância"
entre os 3 modos como proxy de estabilidade, e exibimos cases onde contexto
MUDA a decisão (flip: cheap<->not_cheap).
"""

import json
import glob
import sys
import os
import re
from pathlib import Path
from collections import Counter

# ---------------------------------------------------------------------------
# Load sessions
# ---------------------------------------------------------------------------

SESSION_DIR = Path(r"C:\Users\jlortiz\.kiro\crew\sessions")


def load_sessions() -> list[list[str]]:
    """Returns a list of sessions; each session is a list of user message strings."""
    files = list(SESSION_DIR.glob("**/*.jsonl"))
    files = [f for f in files if ".lock" not in f.name]
    files.sort()

    sessions = []
    for f in files:
        msgs = []
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if obj.get("role") == "user":
                            content = obj.get("content", "")
                            if isinstance(content, str) and len(content.strip()) > 10:
                                # Strip system-injected wrappers
                                clean = content.strip()
                                clean = re.sub(r"\[image: [^\]]+\]", "[image]", clean)
                                msgs.append(clean)
                    except Exception:
                        pass
        except Exception:
            pass
        if msgs:
            sessions.append(msgs)
    return sessions


# ---------------------------------------------------------------------------
# Load SVM router
# ---------------------------------------------------------------------------

def load_router():
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    try:
        from kiro_crew.routing.svm_router import SVMRouter
        router = SVMRouter.get_or_load()
        return router
    except Exception as e:
        print(f"[WARN] Could not load SVMRouter: {e}")
        return None


# ---------------------------------------------------------------------------
# Context concatenation strategies
# ---------------------------------------------------------------------------

def make_input_isolated(history: list[str], current: str) -> str:
    return current


def make_input_context(history: list[str], current: str, window: int) -> str:
    """Concatenate last `window` turns with separator."""
    prev = history[-window:] if len(history) >= window else history
    parts = []
    for i, msg in enumerate(prev):
        # Truncate each prior turn to 200 chars to avoid blowing up the embedding
        parts.append(f"[turn-{i+1}] {msg[:200]}")
    parts.append(f"[current] {current}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Routing wrapper
# ---------------------------------------------------------------------------

def route(router, text: str) -> tuple[str, float]:
    """Returns (label, confidence). label: 'not_cheap' | 'cheap'"""
    if router is None:
        # Fallback: simple heuristics
        tokens = text.lower().split()
        code_words = {"implement", "write", "create", "debug", "fix", "refactor",
                      "build", "design", "architecture", "optimize", "algorithm"}
        if any(w in tokens for w in code_words):
            return "not_cheap", 0.75
        if len(tokens) < 5:
            return "cheap", 0.9
        return "cheap", 0.55

    result = router.predict(text)
    # Normalize 3-class to binary
    label = "not_cheap" if result.predicted_class in ("not_cheap", "strong", "medium") else "cheap"
    return label, result.confidence


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def short(text: str, n: int = 80) -> str:
    t = text.replace("\n", " ").strip()
    return t[:n] + "..." if len(t) > n else t


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate():
    print("Loading sessions...")
    sessions = load_sessions()
    total_msgs = sum(len(s) for s in sessions)
    print(f"Loaded {len(sessions)} sessions, {total_msgs} user messages total\n")

    print("Loading SVM router...")
    router = load_router()
    if router:
        print("SVMRouter loaded OK\n")
    else:
        print("SVMRouter unavailable, using fallback heuristic\n")

    # Per-message results
    results = []
    for sess_idx, session in enumerate(sessions):
        for turn_idx, current in enumerate(session):
            history = session[:turn_idx]  # everything before current turn

            # Three input modes
            isolated = make_input_isolated(history, current)
            ctx2 = make_input_context(history, current, window=2)
            ctx5 = make_input_context(history, current, window=5)

            label_iso, conf_iso = route(router, isolated)
            label_c2,  conf_c2  = route(router, ctx2)
            label_c5,  conf_c5  = route(router, ctx5)

            flipped_c2 = label_iso != label_c2
            flipped_c5 = label_iso != label_c5
            any_flip   = flipped_c2 or flipped_c5

            results.append({
                "session": sess_idx,
                "turn": turn_idx,
                "text": current,
                "isolated": label_iso,
                "conf_iso": conf_iso,
                "ctx2": label_c2,
                "conf_c2": conf_c2,
                "ctx5": label_c5,
                "conf_c5": conf_c5,
                "flipped_c2": flipped_c2,
                "flipped_c5": flipped_c5,
                "any_flip": any_flip,
            })

    # ---------------------------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------------------------
    total = len(results)
    flips_c2 = sum(1 for r in results if r["flipped_c2"])
    flips_c5 = sum(1 for r in results if r["flipped_c5"])

    print("=" * 70)
    print("ROUTING STABILITY ANALYSIS")
    print("=" * 70)
    print(f"Total prompts evaluated:          {total}")
    print(f"Flips with context_2 (2 prior):   {flips_c2}/{total}  ({100*flips_c2/total:.1f}%)")
    print(f"Flips with context_5 (5 prior):   {flips_c5}/{total}  ({100*flips_c5/total:.1f}%)")
    print()

    # Distribution of isolated labels
    iso_dist = Counter(r["isolated"] for r in results)
    print(f"Label distribution (isolated):")
    for k, v in sorted(iso_dist.items()):
        print(f"  {k:12s}: {v:3d}  ({100*v/total:.1f}%)")
    print()

    # Confidence distribution
    import statistics
    confs_iso = [r["conf_iso"] for r in results]
    confs_c5  = [r["conf_c5"]  for r in results]
    if confs_iso:
        print(f"Confidence (isolated) mean={statistics.mean(confs_iso):.3f}  "
              f"median={statistics.median(confs_iso):.3f}  "
              f"stdev={statistics.stdev(confs_iso) if len(confs_iso)>1 else 0:.3f}")
    if confs_c5:
        print(f"Confidence (ctx5)     mean={statistics.mean(confs_c5):.3f}  "
              f"median={statistics.median(confs_c5):.3f}  "
              f"stdev={statistics.stdev(confs_c5) if len(confs_c5)>1 else 0:.3f}")
    print()

    # ---------------------------------------------------------------------------
    # Show flip cases: where context changes the routing decision
    # ---------------------------------------------------------------------------
    flips = [r for r in results if r["any_flip"]]
    if flips:
        print("=" * 70)
        print(f"CASES WHERE CONTEXT CHANGED THE ROUTING DECISION ({len(flips)} total)")
        print("=" * 70)
        for r in flips[:20]:  # show max 20
            direction_c2 = f"{r['isolated']:9s} -> {r['ctx2']:9s}" if r["flipped_c2"] else f"{'(same)':21s}"
            direction_c5 = f"{r['isolated']:9s} -> {r['ctx5']:9s}" if r["flipped_c5"] else f"{'(same)':21s}"
            print(f"[S{r['session']:d} T{r['turn']:2d}] {short(r['text'])}")
            print(f"         ctx2: {direction_c2}   ctx5: {direction_c5}")
    else:
        print("No flips detected -- routing is stable across all context windows.")
    print()

    # ---------------------------------------------------------------------------
    # Show interesting context-flip examples with context text
    # ---------------------------------------------------------------------------
    print("=" * 70)
    print("DETAILED FLIP EXAMPLES (up to 5)")
    print("=" * 70)
    for r in [x for x in flips if x["flipped_c5"]][:5]:
        session_msgs = sessions[r["session"]]
        print(f"\n{'─'*60}")
        print(f"Session {r['session']}, Turn {r['turn']}")
        print(f"CURRENT PROMPT: {short(r['text'], 120)}")
        if r["turn"] > 0:
            prev = session_msgs[max(0, r["turn"]-3):r["turn"]]
            print(f"PRIOR TURNS (last {len(prev)}):")
            for i, p in enumerate(prev):
                print(f"  [{i+1}] {short(p, 100)}")
        print(f"ROUTING:  isolated={r['isolated']} ({r['conf_iso']:.2f})"
              f"  ctx5={r['ctx5']} ({r['conf_c5']:.2f})")

    # ---------------------------------------------------------------------------
    # Per-session flip rate
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PER-SESSION FLIP RATE (ctx5)")
    print("=" * 70)
    session_stats: dict[int, dict] = {}
    for r in results:
        s = r["session"]
        if s not in session_stats:
            session_stats[s] = {"total": 0, "flips": 0}
        session_stats[s]["total"] += 1
        if r["flipped_c5"]:
            session_stats[s]["flips"] += 1
    for s_idx, stats in sorted(session_stats.items()):
        pct = 100 * stats["flips"] / stats["total"]
        bar = "#" * stats["flips"] + "." * (stats["total"] - stats["flips"])
        print(f"  Session {s_idx}: {stats['flips']:2d}/{stats['total']:2d} flips  {pct:4.0f}%  {bar}")

    # ---------------------------------------------------------------------------
    # The key question: does context HELP or HURT?
    # "help" = prompt is short/ambiguous isolated but clear in context
    # "hurt" = we can't tell without ground truth, but we can report flip direction
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("FLIP DIRECTION ANALYSIS")
    print("=" * 70)
    cheap_to_not = sum(1 for r in flips if r["flipped_c5"] and r["isolated"] == "cheap" and r["ctx5"] == "not_cheap")
    not_to_cheap = sum(1 for r in flips if r["flipped_c5"] and r["isolated"] == "not_cheap" and r["ctx5"] == "cheap")
    print(f"  cheap -> not_cheap (context UPGRADES): {cheap_to_not}")
    print(f"  not_cheap -> cheap (context DOWNGRADES): {not_to_cheap}")
    print()
    print("  'cheap -> not_cheap' = short/ambiguous follow-up that looks cheap")
    print("  in isolation but is actually continuing a complex task.")
    print("  This is the VALUABLE flip -- context adds information.")
    print()
    print("  'not_cheap -> cheap' = prompt that looks complex in isolation but")
    print("  is a trivial confirmation/ack in a long conversation.")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    if flips_c5 == 0:
        print("Context has NO effect -- the SVM router is purely lexical.")
        print("This is expected: sentence-transformers encode semantics but not")
        print("conversational dependency. To use context, you'd need a model")
        print("that was trained ON context windows, not just isolated prompts.")
    elif flips_c5 / total < 0.05:
        print(f"Context changes routing in {100*flips_c5/total:.1f}% of cases -- low but non-zero.")
        print("Most routing decisions are stable. Context matters for short follow-ups.")
    else:
        print(f"Context changes routing in {100*flips_c5/total:.1f}% of cases -- significant!")
        print("Implementing context-aware routing would materially change decisions.")


if __name__ == "__main__":
    evaluate()
