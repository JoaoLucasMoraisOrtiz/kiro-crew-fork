/**
 * Unit tests for useAvailableModels safeOnly filter.
 *
 * Tests: safe=true models pass through, safe=false are filtered,
 * auto always included, fallback when no safe models.
 */
import { describe, it, expect } from 'vitest'
import { withAutoFirst } from '../providers/modelList'
import type { ModelInfo } from '../providers/types'

// Simulate the model list that fetchAvailableModels would return after
// the backend serves safe=true/false fields.
const ALL_MODELS: ModelInfo[] = [
  { name: 'auto', description: '', safe: undefined },         // auto: no safe field
  { name: 'litellm/minimax-m3', description: 'MiniMax M3', safe: true, contextWindow: 1_000_000 },
  { name: 'litellm/gemma-4-31b', description: 'Gemma 4 31B', safe: true, contextWindow: 128_000 },
  { name: 'opencode/big-pickle', description: 'Big Pickle', safe: false, contextWindow: 200_000 },
  { name: 'opencode/nemotron-free', description: 'Nemotron Free', safe: false, contextWindow: 1_000_000 },
]

/** Mirror the filtering logic from useAvailableModels. */
function applySafeFilter(models: ModelInfo[], safeOnly: boolean): ModelInfo[] {
  if (!safeOnly) return models
  const safe = models.filter(m => m.name === 'auto' || m.safe === true)
  return safe.length > 1 ? safe : models
}

describe('safe-only model filter logic', () => {
  it('safeOnly=false returns all models unchanged', () => {
    const result = applySafeFilter(ALL_MODELS, false)
    expect(result).toHaveLength(ALL_MODELS.length)
    expect(result.map(m => m.name)).toEqual(ALL_MODELS.map(m => m.name))
  })

  it('safeOnly=true includes auto', () => {
    const result = applySafeFilter(ALL_MODELS, true)
    expect(result.find(m => m.name === 'auto')).toBeDefined()
  })

  it('safeOnly=true includes litellm/* (safe=true) models', () => {
    const result = applySafeFilter(ALL_MODELS, true)
    const names = result.map(m => m.name)
    expect(names).toContain('litellm/minimax-m3')
    expect(names).toContain('litellm/gemma-4-31b')
  })

  it('safeOnly=true excludes opencode/* (safe=false) models', () => {
    const result = applySafeFilter(ALL_MODELS, true)
    const names = result.map(m => m.name)
    expect(names).not.toContain('opencode/big-pickle')
    expect(names).not.toContain('opencode/nemotron-free')
  })

  it('safeOnly=true result has exactly auto + safe models', () => {
    const result = applySafeFilter(ALL_MODELS, true)
    expect(result).toHaveLength(3) // auto + 2 litellm
  })

  it('falls back to all models when no model has safe=true', () => {
    const noSafeModels: ModelInfo[] = [
      { name: 'auto', description: '' },
      { name: 'opencode/big-pickle', description: '', safe: false },
    ]
    const result = applySafeFilter(noSafeModels, true)
    // Only auto would pass — length=1 triggers fallback to full list
    expect(result).toHaveLength(noSafeModels.length)
  })

  it('withAutoFirst preserves safe field on auto row', () => {
    const models: ModelInfo[] = [
      { name: 'auto', description: 'full description', safe: undefined },
      { name: 'litellm/minimax-m3', description: 'MiniMax', safe: true },
    ]
    const ordered = withAutoFirst(models)
    // auto is first; its safe field (undefined) is carried through
    expect(ordered[0].name).toBe('auto')
    // safe field on the litellm model must not be dropped
    expect(ordered[1].safe).toBe(true)
  })

  it('models without safe field behave as not-safe in filter', () => {
    const legacyModel: ModelInfo = { name: 'some-legacy-model', description: '' }
    // safe === undefined — should NOT appear in safe-only results (same as false)
    const models: ModelInfo[] = [
      { name: 'auto', description: '' },
      legacyModel,
      { name: 'litellm/minimax-m3', description: '', safe: true },
    ]
    const result = applySafeFilter(models, true)
    expect(result.find(m => m.name === 'some-legacy-model')).toBeUndefined()
    expect(result.find(m => m.name === 'litellm/minimax-m3')).toBeDefined()
  })
})

describe('ModelInfo.safe field type contract', () => {
  it('safe is an optional boolean — undefined, true, false are all valid', () => {
    const a: ModelInfo = { name: 'a', description: '' }
    const b: ModelInfo = { name: 'b', description: '', safe: true }
    const c: ModelInfo = { name: 'c', description: '', safe: false }
    expect(a.safe).toBeUndefined()
    expect(b.safe).toBe(true)
    expect(c.safe).toBe(false)
  })
})
