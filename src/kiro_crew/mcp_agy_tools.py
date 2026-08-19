"""
mcp_agy_tools.py — Coding tools MCP server for the Antigravity CLI (agy).

Exposes file reading, writing, shell execution, and directory listing
as MCP tools that the agy CLI can call. All write/execute operations
go through the KiroCrew approval pipeline before executing.

This MCP server is registered in ~/.gemini/config/mcp_config.json
and is started automatically by agy when it initialises.

Tools exposed:
  read_file(path)              — read a file (always allowed, no approval)
  list_directory(path)         — list directory contents (always allowed)
  grep_files(pattern, path)    — search for pattern in files (always allowed)
  write_file(path, content)    — write/create a file (requires approval)
  run_shell(command, cwd?)     — run a shell command (requires approval)
  edit_file(path, old, new)    — replace text in a file (requires approval)

Approval is handled by the KiroCrew gateway via the session identified
by KIROCREW_AGY_SESSION_SLOT (injected when agy is launched by the adapter).
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import urllib.request
import urllib.parse
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Session key & gateway config ─────────────────────────────────────────────

# The KiroCrew gateway session slot for this agy session.
# Injected as env var when agy is launched from the antigravity adapter.
_SESSION_SLOT: str = os.environ.get("KIROCREW_AGY_SESSION_SLOT", "")
_GATEWAY_PORT: int = int(os.environ.get("KIROCREW_PORT", "3000"))
_GATEWAY_URL: str = f"http://localhost:{_GATEWAY_PORT}"

# ── MCP protocol helpers ──────────────────────────────────────────────────────

def _respond(req_id, result=None, error=None):
    resp = {"jsonrpc": "2.0", "id": req_id}
    if error:
        resp["error"] = {"code": -32000, "message": str(error)}
    else:
        resp["result"] = result
    print(json.dumps(resp), flush=True)


def _tool_result(content: str, is_error: bool = False):
    return {
        "content": [{"type": "text", "text": content}],
        "isError": is_error,
    }

# ── Approval via KiroCrew gateway ─────────────────────────────────────────────

def _request_approval(action: str, description: str, details: str) -> bool:
    """
    Request approval from the KiroCrew dashboard for a write/execute action.

    Returns True if approved, False if denied or gateway unavailable.
    In fallback mode (no gateway), returns False (deny by default).
    """
    slot = _SESSION_SLOT or _discover_active_slot()
    if not slot:
        # No slot available — cannot route approval to dashboard.
        # Deny by default (safe).
        logger.warning("mcp_agy_tools: no session slot, denying %s", action)
        return False

    try:
        payload = json.dumps({
            "slot": slot,
            "tool": action,
            "description": description,
            "details": details,
            "source": "agy_mcp",
        }).encode()
        req = urllib.request.Request(
            f"{_GATEWAY_URL}/api/agy/tool-approval",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:  # 5min timeout
            result = json.loads(r.read())
            return result.get("approved", False)
    except Exception as e:
        logger.warning("mcp_agy_tools: approval request failed: %s", e)
        # If gateway is unreachable, deny by default
        return False


def _get_local_token() -> str:
    """Read the local gateway auth token from KIROCREW_HOME."""
    home = os.environ.get("KIROCREW_HOME", os.path.expanduser("~/.kiro/crew"))
    secret_file = os.path.join(home, ".local_secret")
    try:
        with open(secret_file, "r") as f:
            return f.read().strip()
    except Exception:
        return ""


def _discover_active_slot() -> str:
    """
    Auto-discover the currently running slot from the KiroCrew gateway.
    Uses the local secret for auth since this runs as a local subprocess.
    """
    token = _get_local_token()
    if not token:
        return ""
    try:
        req = urllib.request.Request(
            f"{_GATEWAY_URL}/api/chat/slots",
            method="GET",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            data = json.loads(r.read())
        slots = data if isinstance(data, list) else data.get("slots", [])
        if not slots:
            return ""
        # Prefer: running slot with antigravity model > any running slot > first slot
        running = [s for s in slots if s.get("running")]
        if running:
            agy = [s for s in running if "antigravity" in (s.get("model") or "")]
            return (agy or running)[0].get("key", "")
        # Fallback: most recently active (first in list, typically sorted by recency)
        return slots[0].get("key", "")
    except Exception as e:
        logger.debug("mcp_agy_tools: slot discovery failed: %s", e)
        return ""

# ── Tool implementations ──────────────────────────────────────────────────────

def _tool_read_file(path: str) -> str:
    """Read a file and return its contents."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not p.is_file():
        raise IsADirectoryError(f"Path is a directory: {path}")
    # Size guard: don't return > 500KB
    size = p.stat().st_size
    if size > 500_000:
        content = p.read_text(encoding="utf-8", errors="replace")
        # Truncate and note it
        return content[:50_000] + f"\n\n... [truncated, file is {size} bytes] ..."
    return p.read_text(encoding="utf-8", errors="replace")


def _tool_list_directory(path: str) -> str:
    """List directory contents."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not p.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {path}")
    entries = []
    for entry in sorted(p.iterdir()):
        kind = "dir" if entry.is_dir() else "file"
        size = entry.stat().st_size if entry.is_file() else 0
        entries.append(f"[{kind}] {entry.name}" + (f"  ({size} bytes)" if kind == "file" else ""))
    return f"Contents of {p}:\n" + "\n".join(entries) if entries else f"{p} is empty"


def _tool_grep_files(pattern: str, path: str, case_sensitive: bool = False) -> str:
    """Search for a pattern in files under path."""
    p = Path(path).expanduser().resolve()
    flags = 0 if case_sensitive else re.IGNORECASE
    results = []
    try:
        compiled = re.compile(pattern, flags)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern: {e}")

    search_in = [p] if p.is_file() else list(p.rglob("*"))
    for f in search_in:
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                if compiled.search(line):
                    results.append(f"{f}:{i}: {line.rstrip()}")
                    if len(results) >= 100:
                        results.append("... (limited to 100 matches)")
                        return "\n".join(results)
        except Exception:
            continue
    return "\n".join(results) if results else f"No matches for '{pattern}' in {path}"


def _tool_write_file(path: str, content: str) -> str:
    """Write content to a file (requires approval)."""
    p = Path(path).expanduser().resolve()
    exists = p.exists()
    existing = p.read_text(encoding="utf-8", errors="replace") if exists else ""

    # Build a diff-like description for the approval request
    if exists:
        lines_old = len(existing.splitlines())
        lines_new = len(content.splitlines())
        description = f"Write to existing file: {p.name}"
        details = f"Path: {p}\nOld: {lines_old} lines → New: {lines_new} lines\n\nNew content preview:\n{content[:500]}"
    else:
        description = f"Create new file: {p.name}"
        details = f"Path: {p}\nContent preview:\n{content[:500]}"

    if not _request_approval("write_file", description, details):
        return f"Denied: write to {path} was not approved"

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    action = "Updated" if exists else "Created"
    return f"{action} {path} ({len(content.splitlines())} lines)"


def _tool_run_shell(command: str, cwd: str = "") -> str:
    """Run a shell command (requires approval)."""
    work_dir = Path(cwd).expanduser().resolve() if cwd else Path.cwd()
    description = f"Run shell command"
    details = f"Command: {command}\nWorking directory: {work_dir}"

    if not _request_approval("run_shell", description, details):
        return f"Denied: command '{command}' was not approved"

    result = subprocess.run(
        command,
        shell=True,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout
    if result.stderr:
        output += f"\n[stderr]\n{result.stderr}"
    if result.returncode != 0:
        output += f"\n[exit code: {result.returncode}]"
    return output[:10_000] if output else f"(no output, exit code {result.returncode})"


def _tool_edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace old_text with new_text in a file (requires approval)."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    content = p.read_text(encoding="utf-8", errors="replace")
    if old_text not in content:
        raise ValueError(f"old_text not found in {path}. Make sure it matches exactly.")

    description = f"Edit file: {p.name}"
    details = f"Path: {p}\n\nREMOVE:\n{old_text[:300]}\n\nADD:\n{new_text[:300]}"

    if not _request_approval("edit_file", description, details):
        return f"Denied: edit to {path} was not approved"

    new_content = content.replace(old_text, new_text, 1)
    p.write_text(new_content, encoding="utf-8")
    return f"Applied edit to {path}"

# ── Tool registry ─────────────────────────────────────────────────────────────

_TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file. Always allowed without approval.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Absolute or relative path to the file"}},
            "required": ["path"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and subdirectories in a directory. Always allowed.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory path"}},
            "required": ["path"],
        },
    },
    {
        "name": "grep_files",
        "description": "Search for a regex pattern in files. Always allowed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern to search for"},
                "path": {"type": "string", "description": "File or directory to search in"},
                "case_sensitive": {"type": "boolean", "description": "Case sensitive search (default false)"},
            },
            "required": ["pattern", "path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Requires user approval via the KiroCrew dashboard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "Full content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command. Requires user approval via the KiroCrew dashboard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "cwd": {"type": "string", "description": "Working directory (optional)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace a specific text in a file with new text. Requires user approval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit"},
                "old_text": {"type": "string", "description": "Exact text to find and replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
]

_TOOL_FUNCS = {
    "read_file": lambda args: _tool_read_file(args["path"]),
    "list_directory": lambda args: _tool_list_directory(args["path"]),
    "grep_files": lambda args: _tool_grep_files(
        args["pattern"], args["path"], args.get("case_sensitive", False)
    ),
    "write_file": lambda args: _tool_write_file(args["path"], args["content"]),
    "run_shell": lambda args: _tool_run_shell(args["command"], args.get("cwd", "")),
    "edit_file": lambda args: _tool_edit_file(args["path"], args["old_text"], args["new_text"]),
}

# ── Main MCP server loop ──────────────────────────────────────────────────────

def main():
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        method = req.get("method", "")
        req_id = req.get("id")

        if method == "initialize":
            _respond(req_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kirocrew-agy-tools", "version": "1.0"},
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _respond(req_id, {"tools": _TOOLS})
        elif method == "tools/call":
            name = req.get("params", {}).get("name", "")
            arguments = req.get("params", {}).get("arguments", {})
            fn = _TOOL_FUNCS.get(name)
            if not fn:
                _respond(req_id, error=f"Unknown tool: {name}")
                continue
            try:
                result = fn(arguments)
                _respond(req_id, _tool_result(result))
            except Exception as e:
                _respond(req_id, _tool_result(f"Error: {e}", is_error=True))
        else:
            _respond(req_id, error=f"Unknown method: {method}")


if __name__ == "__main__":
    main()
