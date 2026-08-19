#!/usr/bin/env python3
import sys, json, subprocess, os, logging
logging.disable(logging.CRITICAL)
sys.path.insert(0, "src")

proc = subprocess.Popen(
    [r".venv-opencode\Scripts\python.exe", "-m", "kiro_crew.mcp_core"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    env={**os.environ, "KIROCREW_SESSION_KEY": "test-session"}
)
req1 = json.dumps({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}})
proc.stdin.write((req1 + "\n").encode()); proc.stdin.flush()
proc.stdout.readline()

req2 = json.dumps({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})
proc.stdin.write((req2 + "\n").encode()); proc.stdin.flush()
resp2 = proc.stdout.readline()
data = json.loads(resp2)
tools = data.get("result", {}).get("tools", [])
print(f"Tools in kirocrew-core MCP ({len(tools)}):")
for t in tools:
    print(f"  {t['name']}: {t['description'][:60]}")
proc.kill()
