#!/usr/bin/env python3
"""Test the /api/agy/tool-approval endpoint."""
import urllib.request
import json

BASE = "http://localhost:3000"


def post(path, body, timeout=5):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


print("=== Testing /api/agy/tool-approval ===")

# read_file — always auto-approved
r = post("/api/agy/tool-approval", {
    "slot": "test", "tool": "read_file",
    "description": "Read foo.py", "details": "path=foo.py", "source": "agy_mcp"
})
print(f"read_file:      approved={r['approved']} reason={r.get('reason', '?')}")
assert r["approved"] is True, f"read_file should be auto-approved"

# list_directory — always auto-approved
r = post("/api/agy/tool-approval", {
    "slot": "test", "tool": "list_directory",
    "description": "List src/", "details": "path=src/", "source": "agy_mcp"
})
print(f"list_directory: approved={r['approved']} reason={r.get('reason', '?')}")
assert r["approved"] is True

# grep_files — always auto-approved
r = post("/api/agy/tool-approval", {
    "slot": "test", "tool": "grep_files",
    "description": "Search pattern", "details": "pattern=foo", "source": "agy_mcp"
})
print(f"grep_files:     approved={r['approved']} reason={r.get('reason', '?')}")
assert r["approved"] is True

# write_file with empty slot — no_state path, denied immediately
r = post("/api/agy/tool-approval", {
    "slot": "", "tool": "write_file",
    "description": "Write foo.py", "details": "content=...", "source": "agy_mcp"
})
print(f"write_file (empty slot): approved={r['approved']} reason={r.get('reason', '?')}")
assert r["approved"] is False, f"write_file without slot should be denied"

print("\n[PASS] All approval tests passed")
print("Note: write_file/run_shell with a valid slot blocks until user approves in dashboard")
print("      In yolo mode or trust mode, they auto-approve without blocking")
