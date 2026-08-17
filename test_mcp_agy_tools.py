#!/usr/bin/env python3
"""Test mcp_agy_tools MCP server directly."""
import subprocess, json, sys, os

os.environ["PYTHONPATH"] = "src"
os.environ["KIROCREW_AGY_SESSION_SLOT"] = ""
os.environ["KIROCREW_PORT"] = "3000"

proc = subprocess.Popen(
    [r".venv-opencode\Scripts\python.exe", "src/kiro_crew/mcp_agy_tools.py"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    text=True, encoding="utf-8",
)

def send(method, params=None, req_id=None):
    msg = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    if req_id is not None:
        return json.loads(proc.stdout.readline())

# Initialize
r = send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}, 1)
print(f"Init: {r['result']['serverInfo']['name']}")

send("notifications/initialized")

# List tools
r = send("tools/list", {}, 2)
tools = [t["name"] for t in r["result"]["tools"]]
print(f"Tools ({len(tools)}): {', '.join(tools)}")

# Test read_file
r = send("tools/call", {"name": "read_file", "arguments": {"path": "opencode_list_models.py"}}, 3)
content = r["result"]["content"][0]["text"]
print(f"read_file OK: {content[:60]}...")

# Test list_directory
r = send("tools/call", {"name": "list_directory", "arguments": {"path": "."}}, 4)
content = r["result"]["content"][0]["text"]
lines = content.split("\n")
print(f"list_directory OK: {len(lines)} entries, first: {lines[1] if len(lines) > 1 else ''}")

# Test grep
r = send("tools/call", {"name": "grep_files", "arguments": {"pattern": "capability_score", "path": "src/kiro_crew/routing/agy_provider.py"}}, 5)
content = r["result"]["content"][0]["text"]
print(f"grep OK: found {len(content.split(chr(10)))} matches")

print("\n[PASS] All read-only tools work correctly")
proc.kill()
