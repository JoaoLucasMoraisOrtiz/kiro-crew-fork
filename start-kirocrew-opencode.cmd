@echo off
REM start-kirocrew-opencode.cmd
REM Starts a second KiroCrew instance backed by opencode instead of kiro-cli.
REM Uses a separate KIROCREW_HOME and port to coexist with the main instance.
REM
REM Requirements:
REM   - bun installed (already available)
REM   - opencode cloned at C:\Users\jlortiz\opencode-breaking-chains
REM   - KiroCrew source at C:\Users\jlortiz\Bambu-Hightech (branch breaking_chains)

set KIROCREW_HOME=C:\Users\jlortiz\.kiro\crew-bambu-code
set KIROCREW_PORT=3500
set KIROCREW_KIRO_BIN=C:\Users\jlortiz\Bambu-Hightech\opencode-acp-launcher.cmd
set LITELLM_API_KEY=sk-8VpaPQuygNy2p7gfrV8gUg
set NODE_TLS_REJECT_UNAUTHORIZED=0

REM Ensure the venv with our patched KiroCrew is used
cd /d C:\Users\jlortiz\Bambu-Hightech

REM Activate the venv if it exists, otherwise use the source install
if exist ".venv-opencode\Scripts\activate.bat" (
    call .venv-opencode\Scripts\activate.bat
)

echo ================================================
echo  KiroCrew (opencode backend) starting...
echo  Dashboard: http://localhost:5477
echo  Home: %KIROCREW_HOME%
echo  Backend: opencode (via %KIROCREW_KIRO_BIN%)
echo ================================================

REM Start the gateway -- pass KIROCREW_HOME explicitly via env prefix
REM so it survives the activate.bat call above and any shell inheritance
set "KIROCREW_HOME=C:\Users\jlortiz\.kiro\crew-bambu-code"
set "KIROCREW_PORT=3500"
set "KIROCREW_KIRO_BIN=C:\Users\jlortiz\Bambu-Hightech\opencode-acp-launcher.cmd"
.venv-opencode\Scripts\kirocrew.exe gateway --port %KIROCREW_PORT%
