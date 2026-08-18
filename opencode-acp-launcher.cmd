@echo off
REM opencode-acp-launcher.cmd
REM Launcher for opencode as ACP backend, replacing kiro-cli.
REM KiroCrew sets KIROCREW_KIRO_BIN to this script.
REM
REM Handles the commands KiroCrew sends:
REM   opencode-acp-launcher.cmd --version        -> print version
REM   opencode-acp-launcher.cmd whoami            -> print identity
REM   opencode-acp-launcher.cmd acp [...]         -> start ACP server over stdio
REM   opencode-acp-launcher.cmd chat --list-models --format json -> list models as JSON

set OPENCODE_ROOT=C:\Users\jlortiz\opencode-breaking-chains
set OPENCODE_CONFIG=%OPENCODE_ROOT%\opencode.jsonc
set LITELLM_API_KEY=sk-8VpaPQuygNy2p7gfrV8gUg
set NODE_TLS_REJECT_UNAUTHORIZED=0

REM Handle --version (KiroCrew readiness gate)
if "%~1"=="--version" (
    echo opencode-acp 0.1.0
    exit /b 0
)

REM Handle whoami (KiroCrew readiness gate)
if "%~1"=="whoami" (
    echo opencode-local-user
    exit /b 0
)

REM Handle acp (the actual ACP server mode)
if "%~1"=="acp" (
    bun run --cwd "%OPENCODE_ROOT%\packages\opencode" --conditions=browser src/index.ts acp %2 %3 %4 %5 %6 %7 %8 %9
    exit /b %ERRORLEVEL%
)

REM Handle chat --list-models --format json (model picker for the dashboard)
if "%~1"=="chat" (
    if "%~2"=="--list-models" (
        python "%~dp0opencode_list_models.py" "%OPENCODE_ROOT%"
        exit /b %ERRORLEVEL%
    )
)

REM Fallback: pass through to opencode CLI
bun run --cwd "%OPENCODE_ROOT%\packages\opencode" --conditions=browser src/index.ts %*
exit /b %ERRORLEVEL%
