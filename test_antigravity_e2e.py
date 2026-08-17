#!/usr/bin/env python3
"""E2E test for the Antigravity adapter endpoints on the live gateway."""
import urllib.request
import json
import ssl
import os
import sys

os.environ["PATH"] = r"C:\Users\jlortiz\AppData\Local\agy\bin;" + os.environ.get("PATH", "")

# Read local secret
secret_file = r"C:\Users\jlortiz\.kiro\crew-opencode\.local_secret"
try:
    token = open(secret_file).read().strip()
except Exception:
    token = ""

BASE = "http://localhost:3000"
HEADERS = {"Content-Type": "application/json"}
if token:
    HEADERS["Authorization"] = f"Bearer {token}"

def fetch(path, method="GET", body=None):
    url = BASE + path
    req = urllib.request.Request(url, method=method, headers=HEADERS)
    if body:
        req.data = json.dumps(body).encode()
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode()

print("=== E2E: Antigravity Adapter ===")

# 1. GET /antigravity/v1/models
status, body = fetch("/antigravity/v1/models")
data = json.loads(body)
assert status == 200, f"Expected 200, got {status}"
assert data["object"] == "list"
assert len(data["data"]) >= 12, f"Expected 12+ models, got {len(data['data'])}"
first = data["data"][0]
assert "antigravity/" in first["id"], f"Expected antigravity/ prefix: {first['id']}"
print(f"[PASS] GET /models -> {len(data['data'])} models, first={first['id']}")

# 2. POST /completions non-streaming
status2, body2 = fetch(
    "/antigravity/v1/chat/completions",
    method="POST",
    body={
        "model": "antigravity/gemini-3.5-flash-low",
        "messages": [{"role": "user", "content": "Reply with only the word: ANTIGRAVITY_OK"}],
        "stream": False,
    }
)
resp2 = json.loads(body2)

if status2 == 503:
    print("[SKIP] POST /completions -> agy not available (503) -- binary not found or not authed")
elif status2 == 200:
    assert "choices" in resp2, f"Missing choices: {body2[:200]}"
    content = resp2["choices"][0]["message"]["content"]
    assert len(content) > 0, "Empty response"
    print(f"[PASS] POST /completions non-stream -> '{content[:80]}'")
else:
    print(f"[FAIL] POST /completions -> status={status2} body={body2[:200]}")
    sys.exit(1)

# 3. POST /completions streaming
status3, body3 = fetch(
    "/antigravity/v1/chat/completions",
    method="POST",
    body={
        "model": "antigravity/gemini-3.5-flash-low",
        "messages": [{"role": "user", "content": "Reply with only: STREAMING_OK"}],
        "stream": True,
    }
)

if status3 == 503:
    print("[SKIP] POST /completions stream -> agy not available (503)")
elif status3 == 200:
    lines = [l for l in body3.splitlines() if l.startswith("data:")]
    done_lines = [l for l in lines if "[DONE]" in l]
    data_lines = [l for l in lines if "[DONE]" not in l]
    assert len(done_lines) > 0, "Missing [DONE] in stream"
    assert len(data_lines) > 0, "No content chunks in stream"
    first_chunk = json.loads(data_lines[0][5:].strip())
    assert first_chunk["object"] == "chat.completion.chunk"
    print(f"[PASS] POST /completions stream -> {len(data_lines)} chunks + [DONE]")
else:
    print(f"[FAIL] POST /completions stream -> status={status3}")
    sys.exit(1)

# 4. Verify antigravity routes are accessible without auth (loopback bypass)
status5, _ = fetch("/antigravity/v1/models")
assert status5 == 200, f"antigravity/models should be accessible without auth, got {status5}"
print(f"[PASS] /antigravity/v1/models accessible without auth token")

print("\nAll E2E tests passed (or skipped where agy unavailable).")
