/**
 * Persisted AI Engine Tier preference (`'cpu'` default vs `'webgpu'` opt-in)
 * and live runtime status types for Elder Seals V2 Browser AI.
 *
 * Intentionally imports ZERO modules from `src/ai/` so the cold-load bundle
 * stays strictly 0 KB until the user enables AI Coach or adds an AI Bot seat.
 */

import type { StorageLike } from '../auth/wardGate';
import { safeStorageSetItem } from '../net/storage';

export const AI_ENGINE_PREF_STORAGE_KEY = 'elder_seals.ai_engine_pref.v1';

/** User-selectable inference tier (`'cpu'` default, `'webgpu'` opt-in Heavy AI). */
export type AiEnginePreference = 'cpu' | 'webgpu';

/** Live effective runtime tier status exposed to Coach/Settings UI. */
export type AiEngineStatus = 'cpu' | 'webgpu' | 'webgpu_unavailable';

/** Specific active scorer backend backing Coach & Bot decisions. */
export type CoachBackendKind = 'v2_webgpu' | 'v2_cpu' | 'v1_cpu' | 'heuristic' | 'none';

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function isAiEnginePreference(value: unknown): value is AiEnginePreference {
  return value === 'cpu' || value === 'webgpu';
}

export function loadAiEnginePreference(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback: AiEnginePreference = 'cpu',
): AiEnginePreference {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(AI_ENGINE_PREF_STORAGE_KEY);
    return isAiEnginePreference(raw) ? raw : fallback;
  } catch {
    return fallback;
  }
}

export function saveAiEnginePreference(
  preference: AiEnginePreference,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeStorageSetItem(storage, AI_ENGINE_PREF_STORAGE_KEY, preference);
}

/**
 * Lightweight synchronous feature-detection check for browser WebGPU (`navigator.gpu`).
 * Full adapter negotiation happens lazily inside `src/ai/flagshipWebGpu.ts` only if opted in.
 */
export function isWebGpuFeatureDetected(
  nav: { readonly gpu?: unknown } | null = typeof navigator !== 'undefined'
    ? (navigator as { readonly gpu?: unknown })
    : null,
): boolean {
  return Boolean(nav && typeof nav.gpu === 'object' && nav.gpu !== null);
}
