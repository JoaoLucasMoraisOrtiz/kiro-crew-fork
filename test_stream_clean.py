#!/usr/bin/env python3
"""Validate that streaming response ends cleanly with no extra data after [DONE]."""
import urllib.request
import json

body = json.dumps({
    "model": "antigravity/gemini-3.5-flash-low",
    "messages": [{"role": "user", "content": "reply only: STREAM_CLEAN_OK"}],
    "stream": True,
}).encode()

req = urllib.request.Request(
    "http://localhost:3000/antigravity/v1/chat/completions",
    data=body,
    method="POST",
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    raw = r.read().decode()

lines = raw.strip().split("\n")
print(f"Total lines: {len(lines)}")

done_idx = next((i for i, l in enumerate(lines) if "[DONE]" in l), -1)
print(f"[DONE] at line index: {done_idx}")

after_done = [l for l in lines[done_idx + 1:] if l.strip()]
if after_done:
    print(f"[FAIL] Extra data after [DONE]: {after_done}")
else:
    print("[PASS] No extra data after [DONE]")

chunks = []
for line in lines:
    if line.startswith("data:") and "[DONE]" not in line:
        try:
            chunks.append(json.loads(line[5:].strip()))
        except Exception:
            pass

print(f"Valid SSE chunks: {len(chunks)}")
last = chunks[-1] if chunks else None
if last:
    fr = last["choices"][0]["finish_reason"]
    print(f"Last chunk finish_reason: {fr}")
    assert fr == "stop", f"Expected 'stop', got {fr}"
    print("[PASS] Correct finish_reason")
