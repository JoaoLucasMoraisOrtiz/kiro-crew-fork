import { useQuery } from '@tanstack/react-query'

import { useProvider } from '../providers'
import { modelListRefetchInterval } from '../providers/modelListHealth'
import { withAutoFirst, AUTO_SAFE_NAME } from '../providers/modelList'
import type { ModelInfo } from '../providers/types'

/** Auto-only list used before the first fetch resolves. */
const PLACEHOLDER: ModelInfo[] = [{ name: 'auto', description: '' }]

/**
 * THE model list. Every picker reads it through here.
 *
 * `safeOnly` filters to models with safe=true (plus auto/auto-safe).
 * When true, the auto-safe row is hidden (selecting auto-safe already implies
 * safe-only, so the toggle row in the footer is redundant).
 */
export function useAvailableModels({ enabled, safeOnly }: { enabled?: boolean; safeOnly?: boolean } = {}): ModelInfo[] {
  const provider = useProvider()
  const { data } = useQuery({
    queryKey: ['available-models', provider.id],
    queryFn: async () => withAutoFirst(await provider.fetchAvailableModels()),
    refetchInterval: modelListRefetchInterval,
    ...(enabled === undefined ? {} : { enabled }),
  })
  const all = data ?? PLACEHOLDER
  if (!safeOnly) return all
  // In safe-only mode: keep "auto" (always present) + models explicitly marked safe.
  // Hide auto-safe (it's redundant when already in safe-only mode).
  // If no model carries safe=true (cold start), fall back to the full list.
  const safeModels = all.filter(m => m.name === 'auto' || (m.safe === true && m.name !== AUTO_SAFE_NAME))
  return safeModels.length > 1 ? safeModels : all
}
