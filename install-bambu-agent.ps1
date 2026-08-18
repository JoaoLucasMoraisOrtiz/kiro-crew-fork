#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Installs and configures the Bambu-Code agent-side (KiroCrew local instance).

.DESCRIPTION
    This script sets up everything the Bambu-Code local agent needs:
      1. Creates KIROCREW_HOME directory structure
      2. Writes config.json with correct settings (mcp_gateway enabled, opencode backend, etc.)
      3. Installs ~/.kiro/agents/kirocrew.json with kirocrew-core/cron/computer MCP servers
         pointing to this Bambu-Code venv with correct KIROCREW_HOME
      4. Runs kirocrew setup --agent-only to generate MCP gateway overlays
      5. Verifies the installation

.PARAMETER KirocrewHome
    Path to the KIROCREW_HOME directory. Default: C:\Users\<user>\.kiro\crew-bambu-code

.PARAMETER Port
    Dashboard port for the Bambu-Code gateway. Default: 3500

.PARAMETER LiteLLMKey
    LiteLLM API key for model routing. Required.

.PARAMETER OpencodeDir
    Path to the opencode source directory. Default: C:\Users\<user>\opencode-breaking-chains

.PARAMETER ProjectDir
    Path to the Bambu-Hightech project. Default: directory of this script.

.EXAMPLE
    .\install-bambu-agent.ps1 -LiteLLMKey "sk-xxx"
    .\install-bambu-agent.ps1 -LiteLLMKey "sk-xxx" -KirocrewHome "D:\bambu-code-data"
#>

param(
    [string]$KirocrewHome = "$env:USERPROFILE\.kiro\crew-bambu-code",
    [int]$Port = 3500,
    [string]$LiteLLMKey = "",
    [string]$OpencodeDir = "$env:USERPROFILE\opencode-breaking-chains",
    [string]$ProjectDir = $PSScriptRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── Colors ──────────────────────────────────────────────────────────────────
function Write-Step([string]$msg) { Write-Host "`n▶ $msg" -ForegroundColor Cyan }
function Write-OK([string]$msg)   { Write-Host "  ✅ $msg" -ForegroundColor Green }
function Write-Warn([string]$msg) { Write-Host "  ⚠️  $msg" -ForegroundColor Yellow }
function Write-Fail([string]$msg) { Write-Host "  ❌ $msg" -ForegroundColor Red }

Write-Host @"
╔══════════════════════════════════════════════════════╗
║     Bambu-Code Agent Installer                       ║
╚══════════════════════════════════════════════════════╝
"@ -ForegroundColor Magenta

# ── Derive paths ─────────────────────────────────────────────────────────────
$VenvPython  = Join-Path $ProjectDir ".venv-opencode\Scripts\python.exe"
$VenvKiro    = Join-Path $ProjectDir ".venv-opencode\Scripts\kirocrew.exe"
$Launcher    = Join-Path $ProjectDir "opencode-acp-launcher.cmd"
$AgentsDir   = "$env:USERPROFILE\.kiro\agents"
$AgentFile   = Join-Path $AgentsDir "kirocrew.json"
$McpGwDir    = Join-Path $KirocrewHome "mcp-gateway\agents"

# ── Validate prerequisites ────────────────────────────────────────────────────
Write-Step "Checking prerequisites"

if (-not (Test-Path $VenvPython)) {
    Write-Fail "venv not found at $VenvPython"
    Write-Fail "Run: python -m venv .venv-opencode && .venv-opencode\Scripts\pip install -e .[voice]"
    exit 1
}
Write-OK "venv found: $VenvPython"

if (-not (Test-Path $VenvKiro)) {
    Write-Fail "kirocrew.exe not found in venv. Install the package first."
    exit 1
}
Write-OK "kirocrew.exe found"

if (-not (Test-Path $Launcher)) {
    Write-Fail "Launcher not found: $Launcher"
    exit 1
}
Write-OK "opencode-acp-launcher.cmd found"

if (-not (Test-Path $OpencodeDir)) {
    Write-Warn "opencode dir not found: $OpencodeDir"
    Write-Warn "Set -OpencodeDir to the correct path if different"
} else {
    Write-OK "opencode dir found: $OpencodeDir"
}

if (-not $LiteLLMKey) {
    Write-Warn "No -LiteLLMKey provided. Model routing may not work."
    Write-Warn "Pass -LiteLLMKey 'sk-xxx' to configure it."
}

# ── Step 1: Create KIROCREW_HOME directory structure ─────────────────────────
Write-Step "Creating KIROCREW_HOME structure at: $KirocrewHome"

$dirs = @(
    $KirocrewHome,
    (Join-Path $KirocrewHome "workspace"),
    (Join-Path $KirocrewHome "sessions"),
    (Join-Path $KirocrewHome "logs"),
    (Join-Path $KirocrewHome "skills"),
    (Join-Path $KirocrewHome "apps"),
    (Join-Path $KirocrewHome "artifacts"),
    (Join-Path $KirocrewHome "cron-history"),
    (Join-Path $KirocrewHome "trust"),
    (Join-Path $KirocrewHome "run"),
    (Join-Path $KirocrewHome "models"),
    $McpGwDir
)

foreach ($d in $dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
        Write-OK "Created: $d"
    } else {
        Write-Host "  · exists: $d" -ForegroundColor DarkGray
    }
}

# ── Step 2: Write config.json ─────────────────────────────────────────────────
Write-Step "Writing config.json"

$configPath = Join-Path $KirocrewHome "config.json"

# Read existing config if present, otherwise start fresh
if (Test-Path $configPath) {
    $cfg = Get-Content $configPath -Raw | ConvertFrom-Json
    Write-Host "  · Updating existing config.json" -ForegroundColor DarkGray
} else {
    $cfg = [PSCustomObject]@{}
    Write-OK "Creating new config.json"
}

# Ensure nested objects exist
if (-not $cfg.PSObject.Properties["meta"])      { $cfg | Add-Member -NotePropertyName meta      -NotePropertyValue ([PSCustomObject]@{}) }
if (-not $cfg.PSObject.Properties["agent"])     { $cfg | Add-Member -NotePropertyName agent     -NotePropertyValue ([PSCustomObject]@{}) }
if (-not $cfg.PSObject.Properties["mcp_gateway"]) { $cfg | Add-Member -NotePropertyName mcp_gateway -NotePropertyValue ([PSCustomObject]@{}) }
if (-not $cfg.PSObject.Properties["dashboard"]) { $cfg | Add-Member -NotePropertyName dashboard -NotePropertyValue ([PSCustomObject]@{}) }

# Agent settings
$agentProps = @{
    provider                    = "acp"
    acp_backend                 = "opencode"
    model                       = "auto"
    approval_mode               = "auto"
    sandbox                     = "auto"
    sandbox_allow_unsandboxed_exec = $true
    streaming                   = $true
    log_level                   = "WARNING"
}
foreach ($k in $agentProps.Keys) {
    if (-not $cfg.agent.PSObject.Properties[$k]) {
        $cfg.agent | Add-Member -NotePropertyName $k -NotePropertyValue $agentProps[$k]
    } else {
        $cfg.agent.$k = $agentProps[$k]
    }
}

# MCP gateway — must be enabled for kirocrew-core tools to work
$mcpProps = @{
    enabled      = $true
    apps_enabled = $true
}
foreach ($k in $mcpProps.Keys) {
    if (-not $cfg.mcp_gateway.PSObject.Properties[$k]) {
        $cfg.mcp_gateway | Add-Member -NotePropertyName $k -NotePropertyValue $mcpProps[$k]
    } else {
        $cfg.mcp_gateway.$k = $mcpProps[$k]
    }
}

# Dashboard settings
$dashProps = @{
    bot_name   = "Bambu-Code"
    onboarded  = $true
    import_onboarded = $true
    privacy_acked    = $true
}
foreach ($k in $dashProps.Keys) {
    if (-not $cfg.dashboard.PSObject.Properties[$k]) {
        $cfg.dashboard | Add-Member -NotePropertyName $k -NotePropertyValue $dashProps[$k]
    } else {
        $cfg.dashboard.$k = $dashProps[$k]
    }
}

$cfg | ConvertTo-Json -Depth 10 | Set-Content $configPath -Encoding UTF8
Write-OK "config.json written (mcp_gateway.enabled=true, acp_backend=opencode)"

# ── Step 3: Install ~/.kiro/agents/kirocrew.json ──────────────────────────────
Write-Step "Installing agent config: $AgentFile"

if (-not (Test-Path $AgentsDir)) {
    New-Item -ItemType Directory -Path $AgentsDir -Force | Out-Null
    Write-OK "Created $AgentsDir"
}

# Build the MCP server entries — each points to THIS venv's kirocrew.exe
# and sets KIROCREW_HOME so it connects to the right instance
$mcpEnv = [PSCustomObject]@{
    KIROCREW_HOME = $KirocrewHome
}
if ($LiteLLMKey) {
    $mcpEnv | Add-Member -NotePropertyName LITELLM_API_KEY -NotePropertyValue $LiteLLMKey
}

$mcpServers = [PSCustomObject]@{
    "kirocrew-core" = [PSCustomObject]@{
        command = $VenvKiro
        args    = @("mcp-core")
        env     = $mcpEnv
    }
    "kirocrew-cron" = [PSCustomObject]@{
        command = $VenvKiro
        args    = @("mcp-cron")
        env     = $mcpEnv
    }
    "kirocrew-computer" = [PSCustomObject]@{
        command = $VenvKiro
        args    = @("mcp-computer")
        env     = $mcpEnv
    }
}

# Load existing agent file if present to preserve any custom settings
if (Test-Path $AgentFile) {
    $existingAgent = Get-Content $AgentFile -Raw | ConvertFrom-Json
    # Update only mcpServers — preserve system prompt and other agent settings
    if ($existingAgent.PSObject.Properties["mcpServers"]) {
        $existingAgent.mcpServers = $mcpServers
    } else {
        $existingAgent | Add-Member -NotePropertyName mcpServers -NotePropertyValue $mcpServers
    }
    $agentConfig = $existingAgent
    Write-Host "  · Updating existing kirocrew.json (preserving other settings)" -ForegroundColor DarkGray
} else {
    $agentConfig = [PSCustomObject]@{
        mcpServers = $mcpServers
    }
    Write-OK "Creating new kirocrew.json"
}

$agentConfig | ConvertTo-Json -Depth 10 | Set-Content $AgentFile -Encoding UTF8
Write-OK "kirocrew.json installed with kirocrew-core/cron/computer pointing to $VenvKiro"

# ── Step 4: Run kirocrew setup --agent-only ────────────────────────────────────
Write-Step "Running kirocrew setup --agent-only to generate MCP gateway overlays"

$env:KIROCREW_HOME    = $KirocrewHome
$env:KIROCREW_PORT    = $Port
$env:KIROCREW_KIRO_BIN = $Launcher
if ($LiteLLMKey) { $env:LITELLM_API_KEY = $LiteLLMKey }
$env:NODE_TLS_REJECT_UNAUTHORIZED = "0"

try {
    & $VenvKiro setup --agent-only 2>&1 | ForEach-Object { Write-Host "  $_" }
    Write-OK "kirocrew setup completed"
} catch {
    Write-Warn "kirocrew setup failed: $_"
    Write-Warn "You can run it manually: .\start-kirocrew-opencode.cmd then: kirocrew setup --agent-only"
}

# ── Step 5: Verify ────────────────────────────────────────────────────────────
Write-Step "Verifying installation"

$checks = @(
    @{ path = $AgentFile;                              label = "kirocrew.json" },
    @{ path = (Join-Path $KirocrewHome "config.json"); label = "config.json" },
    @{ path = (Join-Path $KirocrewHome "workspace");   label = "workspace dir" }
)

$allOk = $true
foreach ($c in $checks) {
    if (Test-Path $c.path) {
        Write-OK $c.label
    } else {
        Write-Fail "$($c.label) missing: $($c.path)"
        $allOk = $false
    }
}

# Check mcp_gateway overlay was created
$overlayCheck = Get-ChildItem $McpGwDir -Filter "*.json" -ErrorAction SilentlyContinue
if ($overlayCheck) {
    Write-OK "MCP gateway overlays generated ($($overlayCheck.Count) files)"
} else {
    Write-Warn "MCP gateway overlays not yet generated — they are created on first gateway start"
    Write-Warn "Start the gateway once: .\start-kirocrew-opencode.cmd"
    Write-Warn "The overlays will appear in: $McpGwDir"
}

# Check config has mcp_gateway enabled
$cfgCheck = Get-Content $configPath -Raw | ConvertFrom-Json
if ($cfgCheck.mcp_gateway.enabled -eq $true) {
    Write-OK "mcp_gateway.enabled = true"
} else {
    Write-Fail "mcp_gateway.enabled is still false in config.json!"
    $allOk = $false
}

# ── Summary ───────────────────────────────────────────────────────────────────
Write-Host ""
if ($allOk) {
    Write-Host "══════════════════════════════════════════" -ForegroundColor Green
    Write-Host " Installation complete! Next steps:" -ForegroundColor Green
    Write-Host "══════════════════════════════════════════" -ForegroundColor Green
    Write-Host "  1. Start the agent:   .\start-kirocrew-opencode.cmd" -ForegroundColor White
    Write-Host "  2. Start the broker:  .\start-broker.ps1" -ForegroundColor White
    Write-Host "  3. Open: http://127.0.0.1:8100" -ForegroundColor White
    Write-Host ""
    Write-Host "  MCP tools available after first gateway start:" -ForegroundColor DarkGray
    Write-Host "    kirocrew-core  (learn_add, spawn_run, artifacts, ...)" -ForegroundColor DarkGray
    Write-Host "    kirocrew-cron  (cron_add, cron_list, ...)" -ForegroundColor DarkGray
    Write-Host "    kirocrew-computer (computer_use)" -ForegroundColor DarkGray
} else {
    Write-Host "══════════════════════════════════════════" -ForegroundColor Red
    Write-Host " Installation incomplete — fix errors above" -ForegroundColor Red
    Write-Host "══════════════════════════════════════════" -ForegroundColor Red
    exit 1
}
