import { afterEach, describe, expect, it, vi } from 'vitest';
import type { GameAction, GameOutcome, GameState, ResolutionEvent } from '../../src/engine/types';
import { createBoardVisualSnapshot, type EngineAdapter } from '../../src/net';
import {
  GameTelemetryRecorder,
  GITHUB_TOKEN_STORAGE_KEY,
  GITHUB_UPLOADED_MAP_KEY,
  saveRecordToArchive,
  setGithubUploadToken,
  TELEMETRY_ARCHIVE_KEY,
  type GameTelemetryRecord,
} from '../../src/telemetry';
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
        if (typeof slot.cleanup === 'function') {
          slot.cleanup();
        }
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
          if (prev && typeof prev.cleanup === 'function') {
            prev.cleanup();
          }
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
      if (prev && depsEqual(prev.deps, deps)) {
        return prev.value;
      }
      const value = factory();
      slots[idx] = { value, deps };
      return value;
    },
    useCallback<T extends (...args: never[]) => unknown>(fn: T, deps: readonly unknown[]): T {
      const idx = cursor++;
      const prev = slots[idx] as { readonly fn: T; readonly deps: readonly unknown[] } | undefined;
      if (prev && depsEqual(prev.deps, deps)) {
        return prev.fn;
      }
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

import {
  useGameController,
  type UseGameControllerOptions,
} from '../../src/state/useGameController';

function createCompletableStubEngine(terminalOutcome: GameOutcome): EngineAdapter {
  const base = createStubEngineAdapter();
  return {
    ...base,
    applyAction(state: GameState, action: GameAction) {
      if (action.type === 'end_actions') {
        const before = createBoardVisualSnapshot(state);
        const nextState: GameState = {
          ...state,
          outcome: terminalOutcome,
          eventSeq: state.eventSeq + 1,
        };
        const after = createBoardVisualSnapshot(nextState);
        const event: ResolutionEvent = {
          seq: nextState.eventSeq,
          kind: terminalOutcome.status === 'won' ? 'game_won' : 'game_lost',
          severity: terminalOutcome.status === 'won' ? 'triumph' : 'danger',
          title: terminalOutcome.status === 'won' ? 'All Gates Sealed' : 'Expedition Lost',
          narrative: 'Synthetic terminal event for telemetry isolation tests.',
          affectedLocations: [],
          before,
          after,
        };
        return { state: nextState, events: [event] };
      }
      return base.applyAction(state, action);
    },
  };
}

function buildSeededArchiveRecord(engine: EngineAdapter): GameTelemetryRecord {
  const created = engine.createGame({
    seed: 9001,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Prior #1' },
      { investigatorId: 'physician', displayName: 'Prior #2' },
    ],
  });
  const recorder = new GameTelemetryRecorder();
  recorder.beginGame({
    gameId: 'es_prior_archived_game',
    mode: 'solo',
    initialState: created.state,
  });
  const finished = engine.applyAction(created.state, { type: 'end_actions' }).state;
  recorder.recordAction({
    preState: created.state,
    postState: finished,
    action: { type: 'end_actions' },
  });
  const completed = recorder.finalize(finished);
  if (!completed) {
    throw new Error('Failed to build seeded telemetry record');
  }
  return completed;
}

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

describe('useGameController disableTelemetry option', () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    hookRuntime.reset();
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('suppresses telemetry recording, archive writes, and GitHub auto-upload when disableTelemetry is true', async () => {
    const engine = createCompletableStubEngine({ status: 'won', turnNumber: 1 });
    const { local, pair } = createMemoryStoragePair();

    // Pre-populate an existing archive entry and local upload token to prove zero pollution or mutation.
    const preExistingRecord = buildSeededArchiveRecord(engine);
    saveRecordToArchive(preExistingRecord, local);
    setGithubUploadToken('synthetic-local-upload-token', local);
    const initialArchiveRaw = local.getItem(TELEMETRY_ARCHIVE_KEY);
    const initialTokenRaw = local.getItem(GITHUB_TOKEN_STORAGE_KEY);
    expect(initialArchiveRaw).not.toBeNull();
    expect(initialTokenRaw).toBe('synthetic-local-upload-token');

    const setItemSpy = vi.spyOn(local, 'setItem');
    const removeItemSpy = vi.spyOn(local, 'removeItem');
    const fetchSpy = vi.fn<typeof fetch>().mockResolvedValue({
      ok: true,
      status: 201,
      json: async () => ({
        number: 999,
        html_url: 'https://github.com/lhallee/elder-seals/issues/999',
      }),
    } as Response);
    globalThis.fetch = fetchSpy;

    const options: UseGameControllerOptions = {
      engine,
      storage: pair,
      autoJoinInvite: false,
      disableTelemetry: true,
    };
    const render = () => hookRuntime.render(() => useGameController(options));

    let ctrl = render();
    expect(ctrl.telemetry.archive).toEqual([]);
    expect(ctrl.telemetry.hasAutoUploadToken).toBe(false);
    expect(ctrl.telemetry.currentActionCount).toBe(0);
    expect(ctrl.telemetry.lastCompletedRecord).toBeNull();
    expect(ctrl.telemetry.uploadStatus).toBe('idle');

    // Start a Solo game, execute reversible actions + undo + complete game.
    expect(ctrl.startQuickSoloGame({ seed: 1926 }).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();

    expect((await ctrl.dispatchAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();
    expect(ctrl.telemetry.currentActionCount).toBe(0);

    expect((await ctrl.undoLastAction()).ok).toBe(true);
    ctrl = render();
    expect(ctrl.telemetry.currentActionCount).toBe(0);

    expect((await ctrl.dispatchAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();

    // Finish the game -> triggers terminal outcome branch in stateUpdated.
    expect((await ctrl.dispatchAction({ type: 'end_actions' })).ok).toBe(true);
    await flushMicrotasks();
    ctrl = render();

    expect(ctrl.liveState?.outcome.status).toBe('won');
    expect(ctrl.telemetry.currentActionCount).toBe(0);
    expect(ctrl.telemetry.lastCompletedRecord).toBeNull();
    expect(ctrl.telemetry.archive).toEqual([]);
    expect(ctrl.telemetry.uploadStatus).toBe('idle');
    expect(ctrl.telemetry.lastIssueUrl).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();

    // Verify resync / importSave path also keeps telemetry disabled.
    const savedJson = ctrl.exportSave();
    expect(savedJson).not.toBeNull();
    expect(ctrl.importSave(savedJson!, { mode: 'solo' }).ok).toBe(true);
    await flushMicrotasks();
    ctrl = render();
    expect(ctrl.telemetry.currentActionCount).toBe(0);
    expect(ctrl.telemetry.lastCompletedRecord).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();

    // Explicit telemetry actions must remain inert and never mutate storage or call GitHub.
    const submitRes = await ctrl.telemetry.submitToGithub();
    expect(submitRes).toEqual({
      ok: false,
      error: 'Telemetry is disabled for this session.',
    });
    const explicitSubmitRes = await ctrl.telemetry.submitToGithub(preExistingRecord);
    expect(explicitSubmitRes.ok).toBe(false);
    expect(ctrl.telemetry.openGithubIssueFallback(preExistingRecord)).toBeNull();
    expect(ctrl.telemetry.exportCurrentJson(preExistingRecord)).toBeNull();
    expect(ctrl.telemetry.exportArchiveJsonl()).toBe('');

    ctrl.telemetry.deleteArchivedGame(preExistingRecord.gameId);
    ctrl.telemetry.setAutoUploadToken('should-not-persist');
    ctrl.telemetry.clearAutoUploadToken();
    ctrl = render();

    expect(ctrl.telemetry.uploadStatus).toBe('idle');
    expect(fetchSpy).not.toHaveBeenCalled();

    // Confirm zero writes or removals touched telemetry archive or GitHub token/receipt storage keys.
    const telemetryKeys = new Set([
      TELEMETRY_ARCHIVE_KEY,
      GITHUB_TOKEN_STORAGE_KEY,
      GITHUB_UPLOADED_MAP_KEY,
    ]);
    const writtenTelemetryKeys = setItemSpy.mock.calls
      .map((call) => call[0])
      .filter((key) => telemetryKeys.has(key));
    const removedTelemetryKeys = removeItemSpy.mock.calls
      .map((call) => call[0])
      .filter((key) => telemetryKeys.has(key));
    expect(writtenTelemetryKeys).toEqual([]);
    expect(removedTelemetryKeys).toEqual([]);
    expect(local.getItem(TELEMETRY_ARCHIVE_KEY)).toBe(initialArchiveRaw);
    expect(local.getItem(GITHUB_TOKEN_STORAGE_KEY)).toBe(initialTokenRaw);
  });

  it('keeps default telemetry recording, archive persistence, and GitHub auto-upload intact when disableTelemetry is omitted', async () => {
    const engine = createCompletableStubEngine({ status: 'won', turnNumber: 1 });
    const { local, pair } = createMemoryStoragePair();

    const preExistingRecord = buildSeededArchiveRecord(engine);
    saveRecordToArchive(preExistingRecord, local);
    setGithubUploadToken('synthetic-local-upload-token', local);

    const fetchSpy = vi.fn<typeof fetch>().mockResolvedValue({
      ok: true,
      status: 201,
      json: async () => ({
        number: 77,
        html_url: 'https://github.com/lhallee/elder-seals/issues/77',
      }),
    } as Response);
    globalThis.fetch = fetchSpy;

    const options: UseGameControllerOptions = {
      engine,
      storage: pair,
      autoJoinInvite: false,
    };
    const render = () => hookRuntime.render(() => useGameController(options));

    let ctrl = render();
    expect(ctrl.telemetry.archive).toHaveLength(1);
    expect(ctrl.telemetry.hasAutoUploadToken).toBe(true);

    expect(ctrl.startQuickSoloGame({ seed: 2026 }).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();

    expect((await ctrl.dispatchAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();
    expect(ctrl.telemetry.currentActionCount).toBe(1);

    expect((await ctrl.dispatchAction({ type: 'end_actions' })).ok).toBe(true);
    await flushMicrotasks();
    ctrl = render();

    expect(ctrl.telemetry.currentActionCount).toBe(2);
    expect(ctrl.telemetry.lastCompletedRecord).not.toBeNull();
    expect(ctrl.telemetry.lastCompletedRecord?.outcome).toBe('victory');
    expect(ctrl.telemetry.archive).toHaveLength(2);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(ctrl.telemetry.uploadStatus).toBe('uploaded');
    expect(ctrl.telemetry.lastIssueUrl).toBe('https://github.com/lhallee/elder-seals/issues/77');
  });

  it('also suppresses telemetry archive and GitHub upload on defeat outcomes when disableTelemetry is true', async () => {
    const engine = createCompletableStubEngine({
      status: 'lost',
      reason: 'cthulhu_awakened',
      turnNumber: 1,
    });
    const { local, pair } = createMemoryStoragePair();
    setGithubUploadToken('synthetic-local-upload-token', local);

    const fetchSpy = vi.fn<typeof fetch>();
    globalThis.fetch = fetchSpy;

    const options: UseGameControllerOptions = {
      engine,
      storage: pair,
      autoJoinInvite: false,
      disableTelemetry: true,
    };
    const render = () => hookRuntime.render(() => useGameController(options));

    let ctrl = render();
    expect(ctrl.startQuickSoloGame({ seed: 3026 }).ok).toBe(true);
    ctrl = render();
    ctrl.playback.skipRemaining();
    ctrl = render();

    expect((await ctrl.dispatchAction({ type: 'end_actions' })).ok).toBe(true);
    await flushMicrotasks();
    ctrl = render();

    expect(ctrl.liveState?.outcome.status).toBe('lost');
    expect(ctrl.telemetry.currentActionCount).toBe(0);
    expect(ctrl.telemetry.lastCompletedRecord).toBeNull();
    expect(ctrl.telemetry.archive).toEqual([]);
    expect(local.getItem(TELEMETRY_ARCHIVE_KEY)).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
