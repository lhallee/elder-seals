/**
 * Persisted AI Engine Tier preference (`'cpu'` default vs `'webgpu'` opt-in)
 * and runtime status types for Isles of Casco Bots & AI Strategy Coach.
 *
 * Zero imports from Elder Seals (`src/state/`, `src/ai/`) or Catan neural
 * weights so cold loads stay strictly lightweight.
 */

import type { StorageLike } from '../../auth/wardGate';

export const CATAN_AI_ENGINE_PREF_KEY = 'isles_of_casco.ai_engine_pref.v1';

export type CatanAiEnginePreference = 'cpu' | 'webgpu';
export type CatanAiEngineStatus = 'cpu' | 'webgpu' | 'webgpu_unavailable';
export type CatanCoachBackendKind = 'neural_webgpu' | 'neural_cpu' | 'heuristic' | 'none';

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function isCatanAiEnginePreference(value: unknown): value is CatanAiEnginePreference {
  return value === 'cpu' || value === 'webgpu';
}

export function loadCatanAiEnginePreference(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback: CatanAiEnginePreference = 'cpu',
): CatanAiEnginePreference {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(CATAN_AI_ENGINE_PREF_KEY);
    return isCatanAiEnginePreference(raw) ? raw : fallback;
  } catch {
    return fallback;
  }
}

export function saveCatanAiEnginePreference(
  preference: CatanAiEnginePreference,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    storage.setItem(CATAN_AI_ENGINE_PREF_KEY, preference);
  } catch {
    // Ignore storage write errors.
  }
}

export function isCatanWebGpuSupported(
  nav: { readonly gpu?: unknown } | null = typeof navigator !== 'undefined'
    ? (navigator as { readonly gpu?: unknown })
    : null,
): boolean {
  return Boolean(nav && typeof nav.gpu === 'object' && nav.gpu !== null);
}
