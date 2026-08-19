/**
 * Integration test: safe field pipeline from /api/models response → ModelInfo → safe filter.
 *
 * Validates that:
 * 1. The ACP adapter correctly parses safe from a /api/models raw response.
 * 2. The field is preserved through the full fetchAvailableModels → withAutoFirst chain.
 * 3. The safe-only filter removes unsafe models and keeps auto + safe ones.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { withAutoFirst } from '../providers/modelList'

// ---- Simulate the raw /api/models response from the opencode launcher ----

const RAW_API_MODELS_RESPONSE = [
  {
    model_name: 'auto',
    description: 'Models chosen by task',
    context_window_tokens: 200_000,
    // auto has no safe field (old/kiro models)
  },
  {
    model_name: 'litellm/minimax-m3',
    description: 'MiniMax M3',
    context_window_tokens: 1_000_000,
    safe: true,
  },
  {
    model_name: 'litellm/gemma-4-31b',
    description: 'Gemma 4 31B',
    context_window_tokens: 128_000,
    safe: true,
  },
  {
    model_name: 'opencode/big-pickle',
    description: 'Big Pickle',
    context_window_tokens: 200_000,
    safe: false,
  },
  {
    model_name: 'opencode/deepseek-v4-flash-free',
    description: 'DeepSeek V4 Flash Free',
    context_window_tokens: 200_000,
    safe: false,
  },
]

// ---- Mirror the adapter transform (from acp.ts fetchAvailableModels) ----

interface RawModel {
  model_name: string
  description?: string
  context_window?: number
  context_window_tokens?: number
  rate_multiplier?: number
  safe?: boolean
}

function rawToModelInfo(m: RawModel) {
  const reported = m.context_window_tokens || m.context_window || 0
  return {
    name: m.model_name,
    description: m.description || '',
    contextWindow: reported || 200_000,
    rateMultiplier: m.rate_multiplier,
    safe: m.safe,
  }
}

// ---- Mirror the safe-only filter from useAvailableModels ----

function applySafeFilter<T extends { name: string; safe?: boolean }>(
  models: T[],
  safeOnly: boolean,
): T[] {
  if (!safeOnly) return models
  const safe = models.filter(m => m.name === 'auto' || m.safe === true)
  return safe.length > 1 ? safe : models
}

// ---- Tests ----

describe('safe field integration: /api/models → ModelInfo → filter', () => {
  let modelInfos: ReturnType<typeof rawToModelInfo>[]

  beforeEach(() => {
    modelInfos = RAW_API_MODELS_RESPONSE.map(rawToModelInfo)
  })

  it('adapter preserves safe=true for litellm models', () => {
    const m3 = modelInfos.find(m => m.name === 'litellm/minimax-m3')!
    expect(m3.safe).toBe(true)
    const gemma = modelInfos.find(m => m.name === 'litellm/gemma-4-31b')!
    expect(gemma.safe).toBe(true)
  })

  it('adapter preserves safe=false for opencode free models', () => {
    const pickle = modelInfos.find(m => m.name === 'opencode/big-pickle')!
    expect(pickle.safe).toBe(false)
    const deepseek = modelInfos.find(m => m.name === 'opencode/deepseek-v4-flash-free')!
    expect(deepseek.safe).toBe(false)
  })

  it('adapter passes safe=undefined for auto (no field in raw)', () => {
    const autoModel = modelInfos.find(m => m.name === 'auto')!
    expect(autoModel.safe).toBeUndefined()
  })

  it('withAutoFirst preserves safe fields on non-auto models', () => {
    // Cast to satisfy ModelInfo interface (safe is optional)
    const ordered = withAutoFirst(modelInfos as any)
    const m3 = ordered.find(m => m.name === 'litellm/minimax-m3')!
    expect((m3 as any).safe).toBe(true)
    const pickle = ordered.find(m => m.name === 'opencode/big-pickle')!
    expect((pickle as any).safe).toBe(false)
  })

  it('full pipeline: all models → safe filter → only safe + auto remain', () => {
    const ordered = withAutoFirst(modelInfos as any) as typeof modelInfos
    const filtered = applySafeFilter(ordered, true)

    const names = filtered.map(m => m.name)
    expect(names).toContain('auto')
    expect(names).toContain('litellm/minimax-m3')
    expect(names).toContain('litellm/gemma-4-31b')
    expect(names).not.toContain('opencode/big-pickle')
    expect(names).not.toContain('opencode/deepseek-v4-flash-free')
    // 4 total: auto + auto-safe (synthetic) + 2 litellm safe models
    expect(filtered).toHaveLength(4)
  })

  it('full pipeline: safeOnly=false returns all 6 models (auto + auto-safe synthetic + 4 real)', () => {
    const ordered = withAutoFirst(modelInfos as any) as typeof modelInfos
    const filtered = applySafeFilter(ordered, false)
    // 6 = auto + auto-safe (synthetic, added by withAutoFirst) + 4 real models
    expect(filtered).toHaveLength(6)
  })

  it('safe filter degrades gracefully: if all models lack safe, returns full list', () => {
    const legacyModels = modelInfos.map(m => ({ ...m, safe: undefined }))
    const ordered = withAutoFirst(legacyModels as any) as typeof legacyModels
    const filtered = applySafeFilter(ordered, true)
    // All models lack safe=true → only auto passes → fallback to full list
    expect(filtered).toHaveLength(legacyModels.length)
  })

  it('context windows are preserved through the safe filter', () => {
    const ordered = withAutoFirst(modelInfos as any) as typeof modelInfos
    const filtered = applySafeFilter(ordered, true)
    const m3 = filtered.find(m => m.name === 'litellm/minimax-m3')!
    expect(m3.contextWindow).toBe(1_000_000)
  })
})
