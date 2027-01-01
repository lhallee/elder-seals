import { describe, expect, it, vi } from 'vitest';
import type { StorageLike } from '../../src/auth/wardGate';
import { assertInvariants, getLegalActions } from '../../src/engine';
import type { ResolutionEvent } from '../../src/engine/types';
import {
  createSavedGameBundle,
  isConnectionBackpressured,
  liveEngineAdapter,
  loadMirroredSnapshot,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseNetMessage,
  PROTOCOL_VERSION,
  saveMirroredSnapshot,
  serializeNetMessage,
  SPECTATOR_BACKPRESSURE_LIMIT_BYTES,
  type LobbyState,
  type NetMessage,
} from '../../src/net';
import {
  compactEventHistoryForMemory,
  deriveLobbyPresenceNotices,
  ScreenWakeLockController,
  shouldConfirmBeforeUnload,
  SoundEngine,
  WAKE_LOCK_STORAGE_KEY,
  type WakeLockDocumentLike,
  type WakeLockNavigatorLike,
  type WakeLockSentinelLike,
} from '../../src/state';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

class QuotaBoundedStorage implements StorageLike {
  private readonly map = new Map<string, string>();
  writes = 0;
  quotaErrors = 0;

  constructor(private readonly maxBytesPerValue: number) {}

  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.writes += 1;
    if (value.length > this.maxBytesPerValue) {
      this.quotaErrors += 1;
      const err = new Error('Storage quota exceeded');
      err.name = 'QuotaExceededError';
      throw err;
    }
    this.map.set(key, value);
  }

  removeItem(key: string): void {
    this.map.delete(key);
  }
}

describe('Pass 9 Stability, Network Smoothness, Memory/Quota & Mobile Resilience', () => {
  it('deduplicates exact duplicate requestIds cleanly (zero double moves) and rejects stale expectedStateSeq with automatic resync', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-9101',
      playerId: 'p_alice',
      playerName: 'Alice',
      engine: liveEngineAdapter,
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-9101',
      playerId: 'p_bob',
      playerName: 'Bob',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 9101 }).ok).toBe(true);

    // Wire validation accepts expectedStateSeq on ACTION_REQUEST & UNDO_REQUEST
    const reqMsg: NetMessage = {
      protocolVersion: PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: 1,
      expectedStateSeq: 1,
      requestId: 'req_dup_01',
      playerId: 'p_bob',
      action: { type: 'end_actions' },
    };
    expect(parseNetMessage(serializeNetMessage(reqMsg))).toEqual(reqMsg);

    // Advance turn to Bob (physician)
    expect((await host.sendAction({ type: 'end_actions' })).ok).toBe(true);
    for (let i = 0; i < 16; i += 1) {
      const st = host.getLatestState()!.state;
      if (st.activePlayerIndex === 1 && st.turnPhase === 'actions' && st.pendingPromptQueue.length === 0) {
        break;
      }
      const legalHost = getLegalActions(st, 'investigator');
      const legalBob = getLegalActions(st, 'physician');
      if (legalHost.length > 0) {
        expect((await host.sendAction(legalHost[0]!.action)).ok).toBe(true);
      } else if (legalBob.length > 0) {
        expect((await bob.sendAction(legalBob[0]!.action)).ok).toBe(true);
      }
    }

    const bobState = host.getLatestState()!.state;
    const seqBefore = host.getLatestState()!.stateSeq;
    const actionsBefore = bobState.actionsRemaining;
    const safeWalk = (
      getLegalActions(bobState, 'physician').find(
        (a) => a.action.type === 'walk' && bobState.locations[a.action.to].shoggoths === 0,
      ) ?? getLegalActions(bobState, 'physician').find((a) => a.category === 'walk')!
    ).action;

    // Track host stateUpdated emissions to prove duplicate requestId emits ZERO extra transitions
    let hostUpdateCount = 0;
    host.subscribe('stateUpdated', () => {
      hostUpdateCount += 1;
    });

    // 1. First transmission of requestId='dup_tap_1' applies cleanly
    const first = await bob.sendAction(safeWalk, seqBefore, {
      requestId: 'dup_tap_1',
      expectedStateSeq: seqBefore,
    });
    expect(first.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(host.getLatestState()!.state.actionsRemaining).toBe(actionsBefore - 1);
    expect(hostUpdateCount).toBe(1);

    // 2. Exact duplicate retry with same requestId='dup_tap_1' (even though stateSeq already moved!)
    // is silently acked with ZERO double move and ZERO extra stateSeq bump!
    const dup = await bob.sendAction(safeWalk, seqBefore, {
      requestId: 'dup_tap_1',
      expectedStateSeq: seqBefore,
    });
    expect(dup.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(host.getLatestState()!.state.actionsRemaining).toBe(actionsBefore - 1);
    expect(hostUpdateCount).toBe(1);

    // 3. Stale expectedStateSeq (< authoritative stateSeq) with a NEW requestId rejects cleanly with
    // 'stale_state' and triggers automatic lightweight WELCOME resync back to the guest!
    const staleRes = await bob.sendAction(safeWalk, seqBefore, {
      requestId: 'fresh_stale_req_2',
      expectedStateSeq: seqBefore,
    });
    expect(staleRes.ok).toBe(false);
    if (!staleRes.ok) {
      expect(staleRes.code).toBe('stale_state');
    }
    expect(bob.getLatestState()!.stateSeq).toBe(host.getLatestState()!.stateSeq);
    assertInvariants(host.getLatestState()!.state);

    bob.dispose();
    host.dispose();
  });

  it('gracefully trims eventHistory on QuotaExceededError while preserving full GameState + roomCode, compacts long eventHistory in RAM, and detects spectator backpressure', () => {
    const engine = createStubEngineAdapter();
    const { state, events } = engine.createGame({
      seed: 4242,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Sarah' },
        { investigatorId: 'physician', displayName: 'Logan' },
      ],
    });
    const baseEvent = events[0]!;
    // Build a long 60-event history (large JSON when full snapshots are attached)
    const longHistory: ResolutionEvent[] = [
      { ...baseEvent, seq: 1, kind: 'game_setup' },
      ...Array.from({ length: 59 }, (_, i) => ({
        ...baseEvent,
        seq: i + 2,
        kind: 'cultist_defeated' as const,
        before: { ...baseEvent.before, cultistSupply: 18 },
        after: { ...baseEvent.after, cultistSupply: 19 },
      })),
    ];

    const fullBundle = createSavedGameBundle({
      roomCode: 'CASCO-9202',
      stateSeq: 60,
      lobby: {
        roomCode: 'CASCO-9202',
        hostPlayerId: 'h1',
        mode: 'online_host',
        phase: 'in_game',
        difficulty: 'standard',
        targetPlayerCount: 2,
        seed: 4242,
        players: [],
        updatedAt: 1000,
      },
      state,
      eventHistory: longHistory,
    });

    const fullSize = JSON.stringify(fullBundle).length;
    const zeroHistorySize = JSON.stringify({ ...fullBundle, eventHistory: [] }).length;
    expect(fullSize).toBeGreaterThan(zeroHistorySize * 2);

    // Constrain storage quota strictly between zeroHistorySize and fullSize so 120 & 20 tiers throw QuotaExceededError
    const tightStorage = new QuotaBoundedStorage(zeroHistorySize + 256);
    expect(saveMirroredSnapshot(fullBundle, tightStorage)).toBe(true);
    expect(tightStorage.quotaErrors).toBeGreaterThan(0);

    // Restored mirror preserves 100% intact GameState, roomCode, stateSeq, and checksum!
    const loaded = loadMirroredSnapshot('CASCO-9202', tightStorage);
    expect(loaded).not.toBeNull();
    expect(loaded!.roomCode).toBe('CASCO-9202');
    expect(loaded!.stateSeq).toBe(60);
    expect(loaded!.state).toEqual(state);
    expect(loaded!.checksum).toBe(fullBundle.checksum);
    expect(loaded!.eventHistory).toHaveLength(0);

    // In-memory history compaction keeps full snapshots on latest 40 + game_setup,
    // and preserves scalar stats (`cultistSupply`, `turnPhase`) on older compacted events!
    const compacted = compactEventHistoryForMemory(longHistory, 40);
    expect(compacted).toHaveLength(60);
    expect(compacted[0]!.kind).toBe('game_setup');
    expect(compacted[0]!.after.locations).toBe(longHistory[0]!.after.locations);
    // Older event #5 (index 4 < 20) shares frozen shell while preserving cultistSupply delta!
    expect(compacted[4]!.after.cultistSupply - compacted[4]!.before.cultistSupply).toBe(1);
    expect(compacted[4]!.after.locations).not.toBe(longHistory[4]!.after.locations);
    expect(compacted[4]!.after.locations).toBe(compacted[5]!.after.locations);
    // Tail event #55 keeps full original snapshot intact
    expect(compacted[55]!.after.locations).toBe(longHistory[55]!.after.locations);

    // WebRTC spectator backpressure guard (> 512_000 bytes)
    expect(isConnectionBackpressured({ dataChannel: { bufferedAmount: 100_000 } })).toBe(false);
    expect(
      isConnectionBackpressured({
        dataChannel: { bufferedAmount: SPECTATOR_BACKPRESSURE_LIMIT_BYTES + 1 },
      }),
    ).toBe(true);
    expect(isConnectionBackpressured(null)).toBe(false);
  });

  it('manages Screen Wake Lock acquire/release/reacquire on visibilitychange and suspends/resumes SoundEngine AudioContext', async () => {
    const storage = new MemoryStorage();
    let visState = 'visible';
    const docListeners = new Map<string, Set<() => void>>();
    const mockDoc: WakeLockDocumentLike = {
      get visibilityState() {
        return visState;
      },
      addEventListener(type, listener) {
        let bucket = docListeners.get(type);
        if (!bucket) {
          bucket = new Set();
          docListeners.set(type, bucket);
        }
        bucket.add(listener);
      },
      removeEventListener(type, listener) {
        docListeners.get(type)?.delete(listener);
      },
    };
    const emitVisibility = (next: 'visible' | 'hidden') => {
      visState = next;
      for (const fn of docListeners.get('visibilitychange') ?? []) {
        fn();
      }
    };

    let requestCalls = 0;
    const sentinels: { released: boolean; releaseListeners: Set<() => void>; release: () => Promise<void> }[] = [];
    const mockNav: WakeLockNavigatorLike = {
      maxTouchPoints: 5,
      wakeLock: {
        request: async () => {
          requestCalls += 1;
          const s = {
            released: false,
            releaseListeners: new Set<() => void>(),
            addEventListener(_type: 'release', cb: () => void) {
              s.releaseListeners.add(cb);
            },
            removeEventListener(_type: 'release', cb: () => void) {
              s.releaseListeners.delete(cb);
            },
            async release() {
              if (!s.released) {
                s.released = true;
                for (const cb of [...s.releaseListeners]) cb();
              }
            },
          };
          sentinels.push(s);
          return s as WakeLockSentinelLike;
        },
      },
    };

    const wakeLock = new ScreenWakeLockController({
      storage,
      navigator: mockNav,
      document: mockDoc,
    });
    expect(wakeLock.isSupported()).toBe(true);
    expect(wakeLock.isEnabled()).toBe(true); // defaults true on touch devices!
    expect(wakeLock.isActive()).toBe(false);

    // Entering an active game acquires the screen wake lock
    wakeLock.setGameActive(true);
    await Promise.resolve();
    expect(requestCalls).toBe(1);
    expect(wakeLock.isActive()).toBe(true);

    // Mobile OS releases wake lock when app goes to background (`hidden`)
    emitVisibility('hidden');
    await sentinels[0]!.release();
    expect(wakeLock.isActive()).toBe(false);

    // Returning to foreground (`visible`) automatically re-acquires the wake lock!
    emitVisibility('visible');
    await Promise.resolve();
    expect(requestCalls).toBe(2);
    expect(wakeLock.isActive()).toBe(true);

    // Toggling off releases and persists `false` in storage
    expect(wakeLock.toggle()).toBe(false);
    await Promise.resolve();
    expect(wakeLock.isActive()).toBe(false);
    expect(storage.getItem(WAKE_LOCK_STORAGE_KEY)).toBe('false');
    wakeLock.dispose();

    // Unsupported browser gracefully no-ops
    const unsupported = new ScreenWakeLockController({
      storage: new MemoryStorage(),
      navigator: {},
      document: null,
    });
    expect(unsupported.isSupported()).toBe(false);
    expect(await unsupported.acquire()).toBe(false);
    unsupported.dispose();

    // SoundEngine suspends AudioContext when tab goes hidden, bails on suspended play()
    // without queueing burst oscillators, disconnects nodes in onended, and resumes on visible
    let ctxState: 'running' | 'suspended' = 'running';
    const suspendSpy = vi.fn(async () => {
      ctxState = 'suspended';
    });
    const resumeSpy = vi.fn(async () => {
      await Promise.resolve();
      ctxState = 'running';
    });
    const closeSpy = vi.fn(async () => {});
    const disconnectSpy = vi.fn();
    let lastOsc: { onended?: (() => void) | null } | null = null;
    const origAC = (globalThis as unknown as { AudioContext?: unknown }).AudioContext;
    (globalThis as unknown as { AudioContext?: unknown }).AudioContext = class FakeAudioContext {
      get state() {
        return ctxState;
      }
      currentTime = 0;
      sampleRate = 44100;
      destination = {};
      suspend = suspendSpy;
      resume = resumeSpy;
      close = closeSpy;
      createOscillator() {
        const osc = {
          type: 'sine',
          frequency: { setValueAtTime() {}, exponentialRampToValueAtTime() {}, linearRampToValueAtTime() {} },
          connect() {},
          disconnect: disconnectSpy,
          start() {},
          stop() {},
          onended: null as (() => void) | null,
        };
        lastOsc = osc;
        return osc;
      }
      createGain() {
        return {
          gain: { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} },
          connect() {},
          disconnect: disconnectSpy,
        };
      }
    };
    try {
      const vibrateSpy = vi.fn(() => true);
      vi.stubGlobal('navigator', {
        vibrate: vibrateSpy,
        userActivation: { hasBeenActive: false },
      });
      const sound = new SoundEngine({ storage: new MemoryStorage(), document: mockDoc });
      // Before first user gesture, vibrate() cleanly bails without calling navigator.vibrate
      expect(sound.vibrate([18, 30, 18])).toBe(false);
      expect(vibrateSpy).not.toHaveBeenCalled();

      // After first pointerdown gesture, vibrate() activates cleanly
      for (const fn of docListeners.get('pointerdown') ?? []) fn();
      expect(sound.vibrate([18, 30, 18])).toBe(true);
      expect(vibrateSpy).toHaveBeenCalledTimes(1);

      expect(sound.play('move_click')).toBe(true);
      expect(lastOsc).not.toBeNull();
      lastOsc!.onended?.();
      expect(disconnectSpy).toHaveBeenCalledTimes(2);
      emitVisibility('hidden');
      expect(suspendSpy).toHaveBeenCalledTimes(1);
      // While suspended, play() returns false rather than queueing burst oscillators at t=0
      expect(sound.play('move_click')).toBe(false);
      emitVisibility('visible');
      expect(resumeSpy).toHaveBeenCalled();
      sound.dispose();
      expect(closeSpy).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
      (globalThis as unknown as { AudioContext?: unknown }).AudioContext = origAC;
    }
  });

  it('derives crisp presence/sync notices for joins, step-aways, seat claims, disconnects/reconnects, and guards active online Host beforeunload', () => {
    const baseLobby: LobbyState = {
      roomCode: 'QUODDY-9303',
      hostPlayerId: 'p_host',
      mode: 'online_host',
      phase: 'in_game',
      difficulty: 'standard',
      targetPlayerCount: 2,
      seed: 1926,
      players: [
        {
          playerId: 'p_host',
          peerId: null,
          name: 'Sarah',
          isHost: true,
          ready: true,
          selectedInvestigatorId: 'investigator',
          assignedInvestigatorIds: ['investigator'],
          connectionStatus: 'connected',
          lastSeenAt: 1000,
          latencyMs: 0,
        },
        {
          playerId: 'p_dave',
          peerId: 'peer_dave',
          name: 'Dave',
          isHost: false,
          ready: true,
          selectedInvestigatorId: 'physician',
          assignedInvestigatorIds: ['physician'],
          connectionStatus: 'connected',
          lastSeenAt: 1000,
          latencyMs: 25,
        },
      ],
      spectators: [],
      updatedAt: 1000,
    };

    // Host close guard is true ONLY when online_host has >= 1 connected peer
    expect(shouldConfirmBeforeUnload({ mode: 'online_host', lobby: baseLobby })).toBe(true);
    expect(shouldConfirmBeforeUnload({ mode: 'online_guest', lobby: baseLobby })).toBe(false);
    expect(shouldConfirmBeforeUnload({ mode: 'solo', lobby: baseLobby })).toBe(false);
    const soloHostLobby: LobbyState = {
      ...baseLobby,
      players: [
        baseLobby.players[0]!,
        { ...baseLobby.players[1]!, connectionStatus: 'offline' },
      ],
    };
    expect(shouldConfirmBeforeUnload({ mode: 'online_host', lobby: soloHostLobby })).toBe(false);

    // 1. Spectator Maya joins
    const withMaya: LobbyState = {
      ...baseLobby,
      spectators: [
        {
          playerId: 'p_maya',
          peerId: 'peer_maya',
          name: 'Maya',
          connected: true,
          connectedAt: 1100,
          lastSeenAt: 1100,
          latencyMs: 20,
        },
      ],
    };
    expect(deriveLobbyPresenceNotices(baseLobby, withMaya, 'p_host')).toEqual([
      { kind: 'presence', text: 'Maya is watching' },
    ]);
    // Host with connected spectator ALSO triggers beforeunload guard even if seated guest is offline
    expect(
      shouldConfirmBeforeUnload({
        mode: 'online_host',
        lobby: { ...soloHostLobby, spectators: withMaya.spectators },
      }),
    ).toBe(true);

    // 2. Dave steps away to Spectator
    const daveSteppedAway: LobbyState = {
      ...withMaya,
      players: [
        withMaya.players[0]!,
        {
          ...withMaya.players[1]!,
          playerId: 'vacant_physician_1200',
          peerId: null,
          connectionStatus: 'offline',
          openForClaim: true,
          lastOwnerPlayerId: 'p_dave',
        },
      ],
      spectators: [
        ...withMaya.spectators!,
        {
          playerId: 'p_dave',
          peerId: 'peer_dave',
          name: 'Dave',
          connected: true,
          connectedAt: 1200,
          lastSeenAt: 1200,
          latencyMs: 25,
        },
      ],
    };
    expect(deriveLobbyPresenceNotices(withMaya, daveSteppedAway, 'p_host')).toEqual([
      { kind: 'presence', text: 'Dave stepped away' },
    ]);

    // 3. Spectator Maya claims physician seat
    const mayaClaimed: LobbyState = {
      ...daveSteppedAway,
      players: [
        daveSteppedAway.players[0]!,
        {
          ...daveSteppedAway.players[1]!,
          playerId: 'p_maya',
          peerId: 'peer_maya',
          name: 'Maya',
          connectionStatus: 'connected',
          openForClaim: false,
        },
      ],
      spectators: daveSteppedAway.spectators!.filter((s) => s.playerId !== 'p_maya'),
    };
    expect(deriveLobbyPresenceNotices(daveSteppedAway, mayaClaimed, 'p_host')).toEqual([
      { kind: 'presence', text: 'Maya claimed Coastal Physician' },
    ]);

    // 4. Maya disconnects -> reconnects
    const mayaOffline: LobbyState = {
      ...mayaClaimed,
      players: [
        mayaClaimed.players[0]!,
        { ...mayaClaimed.players[1]!, connectionStatus: 'offline' },
      ],
    };
    expect(deriveLobbyPresenceNotices(mayaClaimed, mayaOffline, 'p_host')).toEqual([
      { kind: 'warning', text: 'Maya disconnected' },
    ]);
    expect(deriveLobbyPresenceNotices(mayaOffline, mayaClaimed, 'p_host')).toEqual([
      { kind: 'presence', text: 'Maya reconnected' },
    ]);
  });
});
