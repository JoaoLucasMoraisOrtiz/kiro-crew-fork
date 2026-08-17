#!/usr/bin/env python3
"""Test long context works without WinError 206 (stdin fix)."""
import urllib.request
import json

BASE = "http://localhost:3000"

long_system = "You are KiroCrew, an expert coding assistant. " * 50
long_history = [
    {"role": "user", "content": "Vamos trabalhar no projeto Bambu-Hightech. " * 20},
    {"role": "assistant", "content": "Entendido! Estou pronto para ajudar com o projeto. " * 20},
    {"role": "user", "content": "Explique o sistema de routing que implementamos. " * 10},
    {"role": "assistant", "content": "O sistema de routing usa SVM + capability_score... " * 15},
    {"role": "user", "content": "Responda apenas: LONG_CONTEXT_OK"},
]
messages = [{"role": "system", "content": long_system}] + long_history
total_chars = sum(len(m["content"]) for m in messages)
print(f"Total prompt chars: {total_chars}")

body = json.dumps({
    "model": "antigravity/gemini-3.5-flash-low",
    "messages": messages,
    "stream": False,
}).encode()

req = urllib.request.Request(
    BASE + "/antigravity/v1/chat/completions",
    data=body,
    method="POST",
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    data = json.loads(r.read())

if "choices" in data:
    content = data["choices"][0]["message"]["content"]
    print(f"Response: {content[:100]}")
    print("[PASS] Long context works without WinError 206")
elif "error" in data:
    print(f"[FAIL] Error: {data['error']}")
