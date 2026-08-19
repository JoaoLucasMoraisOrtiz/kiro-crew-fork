# docs/BRANCHING_STRATEGY.md

# Bambu-Code — Branch Strategy & CI/CD

## Branch Model

```
upstream (kirodotdev/KiroCrew)
    │
    ▼ weekly sync (GitHub Actions)
  main          ← mirror of upstream, never commit directly
    │
    ▼ cherry-pick / rebase our patches
  breaking_chains  ← integration layer (our patches on top of main)
    │
    ▼ feature PRs merge here
  dev           ← active development (integrations, new features)
    │
    ▼ promoted when stable
  stable        ← production releases, tagged vX.Y.Z
```

## Branch Purposes

| Branch | Purpose | Who commits | Protection |
|--------|---------|-------------|------------|
| `main` | Upstream KiroCrew mirror | GitHub Actions only | No direct push |
| `breaking_chains` | Our patches on top of upstream | Kiro/João via rebase | Requires CI pass |
| `dev` | Active feature development | Kiro/João via PR | Requires CI pass |
| `stable` | Production releases | PR from dev, tagged | Requires CI + review |

## Workflow

### Adding a new feature
```bash
# Work on dev
git checkout dev
# ... make changes ...
git push origin dev
# Open PR: dev → breaking_chains (CI runs automatically)
```

### Syncing with upstream KiroCrew
```
Runs automatically every Monday 03:00 UTC.
On conflict: GitHub issue is opened with resolution instructions.
After main is updated: rebase breaking_chains onto main.
```

### Publishing a release
```bash
git checkout stable
git merge breaking_chains   # or dev when ready
git tag v1.2.3
git push origin stable --tags
# GitHub Actions publishes Docker image to GHCR automatically
```

## CI/CD Pipeline

### On every PR (targeting dev, breaking_chains, stable)
1. **Python tests** — unit + broker tests, 60s timeout
2. **Frontend build** — `npm run check` + `npm run build`
3. **Docker build** — multi-stage build + smoke test (health check)
4. **All checks gate** — required status check for branch protection

Configure **branch protection** in GitHub Settings → Branches:
- Require status check: `All checks pass`
- Require PR before merging
- Auto-merge enabled (when all checks pass)

### On push to stable with vX.Y.Z tag
1. Build frontend
2. Build & push Docker image to `ghcr.io/<owner>/bambu-code`
3. Create GitHub Release with install instructions

## Containerization

The Dockerfile produces a reproducible environment that eliminates
"works on my machine" issues:

```bash
# Build locally
docker build -t bambu-code .

# Run (matches production exactly)
docker run -p 3500:3500 \
  -e LITELLM_API_KEY=sk-xxx \
  -e KIROCREW_HOME=/data \
  -v bambu-data:/data \
  bambu-code
```

The container:
- Includes the compiled frontend SPA
- Initializes KIROCREW_HOME on first run
- Exposes port 3500
- Has a health check at `/api/health`

## Quick Start (new machine, no KiroCrew installed)

```powershell
# Option A: Docker (recommended, zero dependencies)
docker run -p 3500:3500 -e LITELLM_API_KEY=sk-xxx -v bambu-data:/data \
  ghcr.io/joaolucasmoraisortiz/bambu-code:stable

# Option B: Local install
git clone https://github.com/JoaoLucasMoraisOrtiz/Bambu-Hightech
cd Bambu-Hightech
git checkout stable
python -m venv .venv-opencode
.venv-opencode\Scripts\pip install -e .
.\install-bambu-agent.ps1 -LiteLLMKey "sk-xxx"
.\start-kirocrew-opencode.cmd
```
