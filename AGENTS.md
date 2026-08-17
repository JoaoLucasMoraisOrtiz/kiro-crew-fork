# KiroCrew Project Rules for Antigravity CLI

## Tool Usage Policy

When working in this project via the Antigravity CLI (agy), you MUST follow these rules:

### ALLOWED tools (use freely):
- `call_mcp_tool` with server `kirocrew-agy-tools` — for reading/writing files and running commands
- `call_mcp_tool` with server `kirocrew-core` — for spawning agents, scheduling, and learning
- `call_mcp_tool` with server `kirocrew-cron` — for scheduling tasks

### RESTRICTED tools (do NOT use directly):
- `view_file` — use `kirocrew-agy-tools/read_file` instead
- `replace_file_content` / `multi_replace_file_content` — use `kirocrew-agy-tools/edit_file` instead
- `write_to_file` — use `kirocrew-agy-tools/write_file` instead
- `run_command` / `execute_command` — use `kirocrew-agy-tools/run_shell` instead
- `list_dir` — use `kirocrew-agy-tools/list_directory` instead
- `grep_search` — use `kirocrew-agy-tools/grep_files` instead

### Why:
All file/shell operations via `kirocrew-agy-tools` are routed through the KiroCrew
approval system, which shows the user what you want to do and gets explicit approval
before executing. This is the correct security model for an autonomous coding agent.

## Working Directory
Always operate on files relative to the project root unless the user specifies otherwise.
