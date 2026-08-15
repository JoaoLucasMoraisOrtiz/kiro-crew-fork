/**
 * Unit tests for useSafeModelFilter hook.
 *
 * Tests: localStorage persistence, toggle behavior, default value.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useSafeModelFilter } from '../hooks/useSafeModelFilter'

const LS_KEY = 'kirocrew:model-safe-only'

describe('useSafeModelFilter', () => {
  beforeEach(() => {
    localStorage.clear()
  })
  afterEach(() => {
    localStorage.clear()
  })

  it('defaults to false (all models) when localStorage is empty', () => {
    const { result } = renderHook(() => useSafeModelFilter())
    expect(result.current[0]).toBe(false)
  })

  it('reads true from localStorage on mount', () => {
    localStorage.setItem(LS_KEY, 'true')
    const { result } = renderHook(() => useSafeModelFilter())
    expect(result.current[0]).toBe(true)
  })

  it('sets to true and persists to localStorage', () => {
    const { result } = renderHook(() => useSafeModelFilter())
    act(() => result.current[1](true))
    expect(result.current[0]).toBe(true)
    expect(localStorage.getItem(LS_KEY)).toBe('true')
  })

  it('sets to false and removes the localStorage key', () => {
    localStorage.setItem(LS_KEY, 'true')
    const { result } = renderHook(() => useSafeModelFilter())
    act(() => result.current[1](false))
    expect(result.current[0]).toBe(false)
    expect(localStorage.getItem(LS_KEY)).toBeNull()
  })

  it('toggling false -> true -> false round-trips correctly', () => {
    const { result } = renderHook(() => useSafeModelFilter())
    act(() => result.current[1](true))
    expect(result.current[0]).toBe(true)
    act(() => result.current[1](false))
    expect(result.current[0]).toBe(false)
    expect(localStorage.getItem(LS_KEY)).toBeNull()
  })

  it('survives a localStorage error silently', () => {
    const spy = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota') })
    const { result } = renderHook(() => useSafeModelFilter())
    expect(() => act(() => result.current[1](true))).not.toThrow()
    spy.mockRestore()
  })
})
