#!/bin/bash
# docker-entrypoint.sh — Bambu-Code container startup
set -e

echo "🐳 Bambu-Code container starting..."
echo "   KIROCREW_HOME: ${KIROCREW_HOME}"
echo "   Port: ${KIROCREW_PORT:-3500}"

# Initialize KIROCREW_HOME if first run
if [ ! -f "${KIROCREW_HOME}/.kiro_cli_setup_complete" ]; then
    echo "📦 First run: initializing agent configuration..."
    mkdir -p "${KIROCREW_HOME}/workspace"
    mkdir -p "${KIROCREW_HOME}/sessions"
    mkdir -p "${KIROCREW_HOME}/logs"
    mkdir -p "${KIROCREW_HOME}/mcp-gateway/agents"

    # Write minimal config.json
    python3 -c "
import json, os
cfg = {
    'agent': {
        'provider': 'acp',
        'acp_backend': 'opencode',
        'model': 'auto',
        'approval_mode': 'auto',
        'sandbox': 'auto',
        'sandbox_allow_unsandboxed_exec': True,
    },
    'mcp_gateway': {'enabled': True, 'apps_enabled': True},
    'dashboard': {'bot_name': 'Bambu-Code', 'onboarded': True, 'privacy_acked': True},
}
with open(os.path.join(os.environ['KIROCREW_HOME'], 'config.json'), 'w') as f:
    json.dump(cfg, f, indent=2)
print('  config.json written')
"
    touch "${KIROCREW_HOME}/.kiro_cli_setup_complete"
    echo "✅ Initialization complete"
fi

# Start gateway
exec python -m kiro_crew gateway --port "${KIROCREW_PORT:-3500}"
