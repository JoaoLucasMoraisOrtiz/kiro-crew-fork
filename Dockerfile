# Bambu-Code — production image
# Multi-stage: (1) build frontend SPA, (2) assemble Python runtime
#
# Usage:
#   docker build -t bambu-code .
#   docker run -p 3500:3500 \
#     -e LITELLM_API_KEY=sk-xxx \
#     -e KIROCREW_HOME=/data \
#     -v bambu-data:/data \
#     bambu-code

# ── Stage 1: Frontend build ──────────────────────────────────────────────────
FROM node:22-slim AS frontend-builder

WORKDIR /build/website
COPY website/package*.json ./
RUN npm ci --prefer-offline

COPY website/ ./
RUN npm run build

# ── Stage 2: Python runtime ───────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# System deps: bun (for opencode), git, curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    unzip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install bun
RUN curl -fsSL https://bun.sh/install | bash
ENV PATH="/root/.bun/bin:$PATH"

WORKDIR /app

# Install Python deps first (cacheable layer)
COPY requirements*.txt pyproject.toml setup.py setup.cfg ./
RUN pip install --no-cache-dir -e ".[voice]" || pip install --no-cache-dir -e .

# Copy source
COPY src/ ./src/
COPY broker/ ./broker/
COPY opencode-acp-launcher.cmd ./
COPY start-kirocrew-opencode.cmd ./
COPY install-bambu-agent.ps1 ./

# Copy built frontend into static location
COPY --from=frontend-builder /build/website/dist ./src/kiro_crew/static/dist/

# Copy opencode source (bun project)
# In production, mount the opencode dir or build it into the image
# For now, expect OPENCODE_ROOT env var pointing to a mounted volume
# or use the bundled version if present
COPY opencode-breaking-chains/ /opencode/ 2>/dev/null || true

# Runtime config
ENV KIROCREW_HOME=/data
ENV KIROCREW_PORT=3500
ENV OPENCODE_ROOT=/opencode
ENV NODE_TLS_REJECT_UNAUTHORIZED=0
ENV PYTHONUNBUFFERED=1

# Data volume for persistent state
VOLUME ["/data"]

EXPOSE 3500

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:3500/api/health || exit 1

# Entrypoint: run install script then start gateway
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

ENTRYPOINT ["/docker-entrypoint.sh"]
