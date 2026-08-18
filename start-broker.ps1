# start-broker.ps1
# Inicia o Broker apontando para o Bambu-Code (porta 3500).
# Captura o token JWT do Bambu-Code lendo da signing key diretamente.
#
# Uso:
#   .\start-broker.ps1
#   .\start-broker.ps1 -AgentPort 5476    # apontar para o KiroCrew principal
#   .\start-broker.ps1 -BrokerPort 9090   # usar outra porta para o Broker

param(
    [int]$AgentPort = 3500,
    [int]$BrokerPort = 8100,
    [string]$KiroHome = "$env:USERPROFILE\.kiro\crew-bambu-code"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# ─── 1. Verificar se o Agent está rodando ────────────────────────────────────
Write-Host "Verificando Agent na porta $AgentPort..." -ForegroundColor Cyan
try {
    $health = Invoke-WebRequest -Uri "http://localhost:$AgentPort/api/health" `
              -UseBasicParsing -TimeoutSec 3
    Write-Host "  Agent OK: $($health.Content.Substring(0, [Math]::Min(80, $health.Content.Length)))" -ForegroundColor Green
} catch {
    Write-Host "  ERRO: Agent nao responde na porta $AgentPort" -ForegroundColor Red
    Write-Host "  Inicie o Agent primeiro com start-kirocrew-opencode.cmd" -ForegroundColor Yellow
    exit 1
}

# ─── 2. Gerar um token JWT usando a signing key do Agent ──────────────────────
Write-Host "Gerando token JWT para o Agent..." -ForegroundColor Cyan

$tokenScript = @"
import sys, os, time, json, base64, hashlib, hmac, struct

home = r'$KiroHome'
key_path = os.path.join(home, 'token_signing.key')

if not os.path.exists(key_path):
    print('ERROR: key not found at ' + key_path)
    sys.exit(1)

with open(key_path, 'rb') as f:
    secret = f.read()

# Build a minimal JWT-like token that the KiroCrew token_auth accepts.
# KiroCrew uses its own HMAC-based format (not standard JWT).
# The simplest approach: call the internal API with the local secret.
# Since /api/token/local is in _BYPASS_EXACT, it doesn't require auth.
import urllib.request, urllib.parse

local_secret_path = os.path.join(home, '.local_secret')
with open(local_secret_path) as f:
    local_secret = f.read().strip()

req = urllib.request.Request(
    'http://localhost:$AgentPort/api/token/local',
    method='GET',
    headers={
        'X-Local-Secret': local_secret,
    },
)
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read())
        token = data.get('token') or data.get('url', '').split('token=')[-1].split('&')[0]
        if token:
            print(token)
        else:
            print('ERROR: no token in response: ' + str(data))
            sys.exit(1)
except Exception as e:
    print('ERROR: ' + str(e))
    sys.exit(1)
"@

$venv = "$ScriptDir\.venv-opencode\Scripts\python.exe"
if (-not (Test-Path $venv)) {
    $venv = "python"
}

$tokenOutput = & $venv -c $tokenScript 2>&1
if ($tokenOutput -match "^ERROR") {
    Write-Host "  Nao foi possivel gerar token automaticamente: $tokenOutput" -ForegroundColor Yellow
    Write-Host "  Iniciando sem token (voce precisara acessar o Agent com token primeiro)" -ForegroundColor Yellow
    $token = ""
} else {
    $token = $tokenOutput.Trim()
    Write-Host "  Token obtido: $($token.Substring(0, [Math]::Min(40, $token.Length)))..." -ForegroundColor Green
}

# ─── 3. Verificar porta do Broker ────────────────────────────────────────────
$portInUse = Get-NetTCPConnection -LocalPort $BrokerPort -ErrorAction SilentlyContinue
if ($portInUse) {
    Write-Host "  Porta $BrokerPort ocupada (PID $($portInUse.OwningProcess | Select-Object -First 1))" -ForegroundColor Yellow
    $BrokerPort = $BrokerPort + 10
    Write-Host "  Usando porta $BrokerPort" -ForegroundColor Cyan
}

# ─── 4. Iniciar o Broker ─────────────────────────────────────────────────────
$spaDir = "$ScriptDir\website\dist"
if (-not (Test-Path $spaDir)) {
    Write-Host "  AVISO: SPA nao encontrado em $spaDir" -ForegroundColor Yellow
    Write-Host "  Execute: cd website && npm run build" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════╗" -ForegroundColor Magenta
Write-Host "║  Bambu-Code Broker iniciando...                      ║" -ForegroundColor Magenta
Write-Host "╠══════════════════════════════════════════════════════╣" -ForegroundColor Magenta
Write-Host "║  Broker:  http://localhost:$BrokerPort$('' * (40 - "$BrokerPort".Length))   ║" -ForegroundColor Magenta
Write-Host "║  Agent:   ws://localhost:$AgentPort$('' * (41 - "$AgentPort".Length))   ║" -ForegroundColor Magenta
Write-Host "╚══════════════════════════════════════════════════════╝" -ForegroundColor Magenta
Write-Host ""

if ($token) {
    Write-Host "Acesse: http://localhost:$BrokerPort" -ForegroundColor Green
    Write-Host "  (token injetado automaticamente via --agent-token)" -ForegroundColor DarkGray
} else {
    Write-Host "Acesse: http://localhost:$AgentPort?token=TOKEN_DO_AGENT" -ForegroundColor Yellow
    Write-Host "  Depois abra: http://localhost:$BrokerPort" -ForegroundColor Yellow
    Write-Host "  (o cookie de sessao sera encaminhado automaticamente)" -ForegroundColor DarkGray
}
Write-Host ""

$args = @(
    "broker\bambu_broker.py",
    "--agent-url", "ws://localhost:$AgentPort",
    "--spa", $spaDir,
    "--port", $BrokerPort
)
if ($token) {
    $args += "--agent-token"
    $args += $token
}

& $venv @args
