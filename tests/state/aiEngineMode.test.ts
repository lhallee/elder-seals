import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  AI_ENGINE_PREF_STORAGE_KEY,
  heuristicCoachScorer,
  isAiEnginePreference,
  isWebGpuFeatureDetected,
  loadAiEnginePreference,
  resetCachedCoachScorer,
  saveAiEnginePreference,
  type AiEnginePreference,
  type CoachScorer,
} from '../../src/state';
import { createMemoryStoragePair, createStubEngineAdapter } from '../net/testHelpers';

const hookRuntime = vi.hoisted(() => {
  interface EffectSlot {
    readonly deps: readonly unknown[] | undefined;
    readonly cleanup: (() => void) | void;
  }

  let slots: unknown[] = [];
  let cursor = 0;
  let pendingEffects: {
    readonly index: number;
    readonly factory: () => (() => void) | void;
    readonly deps: readonly unknown[] | undefined;
  }[] = [];
  let activeEffects = new Map<number, EffectSlot>();

  function depsEqual(
    prev: readonly unknown[] | undefined,
    next: readonly unknown[] | undefined,
  ): boolean {
    if (!prev || !next || prev.length !== next.length) return false;
    for (let i = 0; i < prev.length; i += 1) {
      if (!Object.is(prev[i], next[i])) return false;
    }
    return true;
  }

  return {
    reset(): void {
      for (const slot of activeEffects.values()) {
        if (typeof slot.cleanup === 'function') slot.cleanup();
      }
      slots = [];
      cursor = 0;
      pendingEffects = [];
      activeEffects = new Map();
    },
    render<T>(fn: () => T): T {
      cursor = 0;
      pendingEffects = [];
      const result = fn();
      for (const eff of pendingEffects) {
        const prev = activeEffects.get(eff.index);
        if (!prev || !depsEqual(prev.deps, eff.deps)) {
          if (prev && typeof prev.cleanup === 'function') prev.cleanup();
          const cleanup = eff.factory();
          activeEffects.set(eff.index, { deps: eff.deps, cleanup });
        }
      }
      return result;
    },
    useState<S>(initial: S | (() => S)): [S, (next: S | ((prev: S) => S)) => void] {
      const idx = cursor++;
      if (idx >= slots.length) {
        slots[idx] = typeof initial === 'function' ? (initial as () => S)() : initial;
      }
      const setState = (next: S | ((prev: S) => S)) => {
        const current = slots[idx] as S;
        slots[idx] = typeof next === 'function' ? (next as (prev: S) => S)(current) : next;
      };
      return [slots[idx] as S, setState];
    },
    useRef<T>(initial: T): { current: T } {
      const idx = cursor++;
      if (idx >= slots.length) {
        slots[idx] = { current: initial };
      }
      return slots[idx] as { current: T };
    },
    useMemo<T>(factory: () => T, deps: readonly unknown[]): T {
      const idx = cursor++;
      const prev = slots[idx] as { readonly value: T; readonly deps: readonly unknown[] } | undefined;
      if (prev && depsEqual(prev.deps, deps)) return prev.value;
      const value = factory();
      slots[idx] = { value, deps };
      return value;
    },
    useCallback<T extends (...args: never[]) => unknown>(fn: T, deps: readonly unknown[]): T {
      const idx = cursor++;
      const prev = slots[idx] as { readonly fn: T; readonly deps: readonly unknown[] } | undefined;
      if (prev && depsEqual(prev.deps, deps)) return prev.fn;
      slots[idx] = { fn, deps };
      return fn;
    },
    useEffect(factory: () => (() => void) | void, deps?: readonly unknown[]): void {
      const idx = cursor++;
      pendingEffects.push({ index: idx, factory, deps });
    },
  };
});

vi.mock('react', () => ({
  useState: hookRuntime.useState,
  useRef: hookRuntime.useRef,
  useMemo: hookRuntime.useMemo,
  useCallback: hookRuntime.useCallback,
  useEffect: hookRuntime.useEffect,
}));

import { useGameController } from '../../src/state/useGameController';

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

describe('AI Engine Tier Persistence & Dual-Tier Controller Wiring', () => {
  afterEach(() => {
    hookRuntime.reset();
    resetCachedCoachScorer();
    vi.restoreAllMocks();
  });

  it('persists cpu (default) vs webgpu preference safely and detects navigator.gpu', () => {
    const { local } = createMemoryStoragePair();
    expect(loadAiEnginePreference(local)).toBe('cpu');
    expect(isAiEnginePreference('cpu')).toBe(true);
    expect(isAiEnginePreference('webgpu')).toBe(true);
    expect(isAiEnginePreference('invalid')).toBe(false);

    saveAiEnginePreference('webgpu', local);
    expect(local.getItem(AI_ENGINE_PREF_STORAGE_KEY)).toBe('webgpu');
    expect(loadAiEnginePreference(local)).toBe('webgpu');

    local.setItem(AI_ENGINE_PREF_STORAGE_KEY, 'corrupt_value');
    expect(loadAiEnginePreference(local)).toBe('cpu');

    expect(isWebGpuFeatureDetected(null)).toBe(false);
    expect(isWebGpuFeatureDetected({})).toBe(false);
    expect(isWebGpuFeatureDetected({ gpu: {} })).toBe(true);
  });

  it('loads CPU by default, reloads on WebGPU opt-in, surfaces fallback notice when unavailable, and supports async WebGPU scoring', async () => {
    const { local, pair } = createMemoryStoragePair();
    const engine = createStubEngineAdapter();
    const loaderCalls: (AiEnginePreference | undefined)[] = [];
    let simulateWebGpuAvailable = false;

    const coachScorerLoader = async (pref?: AiEnginePreference): Promise<CoachScorer> => {
      loaderCalls.push(pref);
      if (pref === 'webgpu' && !simulateWebGpuAvailable) {
        return {
          ...heuristicCoachScorer,
          source: 'neural',
          backend: 'v2_cpu',
          engineStatus: 'webgpu_unavailable',
          fallbackNotice: 'WebGPU unavailable — using Fast CPU Coach.',
        };
      }
      if (pref === 'webgpu' && simulateWebGpuAvailable) {
        return {
          source: 'neural',
          backend: 'v2_webgpu',
          engineStatus: 'webgpu',
          fallbackNotice: null,
          score: heuristicCoachScorer.score,
          async scoreAsync(state, history, legal) {
            const base = heuristicCoachScorer.score(state, history, legal);
            return { ...base, modelSource: 'neural', winProb: 0.88 };
          },
        };
      }
      return {
        ...heuristicCoachScorer,
        source: 'neural',
        backend: 'v2_cpu',
        engineStatus: 'cpu',
        fallbackNotice: null,
      };
    };

    const render = () =>
      hookRuntime.render(() =>
        useGameController({
          engine,
          storage: pair,
          autoJoinInvite: false,
          disableTelemetry: true,
          coachScorerLoader,
        }),
      );

    let ctrl = render();
    expect(ctrl.coach.enginePreference).toBe('cpu');
    expect(ctrl.coach.engineStatus).toBe('cpu');
    expect(ctrl.coach.engineBackend).toBe('none');
    expect(loaderCalls).toEqual([]); // 0 KB loaded while Coach OFF

    // Start Solo game and enable Coach -> loads CPU tier
    ctrl.startQuickSoloGame({ seed: 1926 });
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();
    ctrl.coach.toggleEnabled();
    ctrl = render();
    await flushMicrotasks();
    ctrl = render();

    expect(loaderCalls).toEqual(['cpu']);
    expect(ctrl.coach.engineStatus).toBe('cpu');
    expect(ctrl.coach.engineBackend).toBe('v2_cpu');
    expect(ctrl.coach.ready).toBe(true);

    // Switch to WebGPU while unavailable -> persists preference, falls back to CPU + notice!
    ctrl.coach.setEnginePreference('webgpu');
    ctrl = render();
    await flushMicrotasks();
    ctrl = render();

    expect(local.getItem(AI_ENGINE_PREF_STORAGE_KEY)).toBe('webgpu');
    expect(loaderCalls).toEqual(['cpu', 'webgpu']);
    expect(ctrl.coach.enginePreference).toBe('webgpu');
    expect(ctrl.coach.engineStatus).toBe('webgpu_unavailable');
    expect(ctrl.coach.engineBackend).toBe('v2_cpu');
    expect(ctrl.notifications.some((n) => n.text.includes('Fast CPU Coach'))).toBe(true);

    // Switch back to CPU, then opt into WebGPU when available -> uses async WebGPU scoring
    simulateWebGpuAvailable = true;
    ctrl.coach.setEnginePreference('cpu');
    ctrl = render();
    await flushMicrotasks();
    ctrl = render();
    expect(ctrl.coach.engineStatus).toBe('cpu');

    ctrl.coach.setEnginePreference('webgpu');
    ctrl = render();
    await flushMicrotasks();
    ctrl = render();
    await flushMicrotasks();
    ctrl = render();

    expect(ctrl.coach.engineStatus).toBe('webgpu');
    expect(ctrl.coach.engineBackend).toBe('v2_webgpu');
    expect(ctrl.coach.winProb).toBeCloseTo(0.88, 5);
  });
});
