import { useState, useCallback } from 'react'

const LS_KEY = 'kirocrew:model-safe-only'

/** Persist and read the "safe-only" model filter preference.
 *
 *  - `safeOnly = true`  → picker shows only models with `safe: true` (plus Auto)
 *  - `safeOnly = false` → picker shows all models (default)
 *
 *  Stored in localStorage so the choice survives page reloads.
 */
export function useSafeModelFilter(): [boolean, (v: boolean) => void] {
  const [safeOnly, setSafeOnlyState] = useState<boolean>(() => {
    try {
      return localStorage.getItem(LS_KEY) === 'true'
    } catch {
      return false
    }
  })

  const setSafeOnly = useCallback((v: boolean) => {
    try {
      if (v) {
        localStorage.setItem(LS_KEY, 'true')
      } else {
        localStorage.removeItem(LS_KEY)
      }
    } catch {
      // ignore storage errors
    }
    setSafeOnlyState(v)
  }, [])

  return [safeOnly, setSafeOnly]
}
