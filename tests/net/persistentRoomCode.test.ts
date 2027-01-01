import { afterEach, describe, expect, it, vi } from 'vitest';
import { assertInvariants, getLegalActions } from '../../src/engine';
import {
  createSavedGameBundle,
  deriveDeterministicRoomCode,
  isValidRoomCode,
  liveEngineAdapter,
  loadMirroredSnapshot,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseInviteFromUrl,
  parseSavedGameBundle,
  PeerJsHostTransport,
  roomCodeToPeerId,
  serializeSavedGameBundle,
  syncRoomUrlInBrowser,
  type BrowserHistoryWindowLike,
  type PeerLike,
} from '../../src/net';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

class FakePeer implements PeerLike {
  destroyed = false;
  disconnected = false;
  private readonly handlers = new Map<string, ((arg?: unknown) => void)[]>();

  constructor(readonly peerId: string) {}

  on(event: 'open', cb: () => void): void;
  on(event: 'connection', cb: (conn: never) => void): void;
  on(event: 'disconnected', cb: () => void): void;
  on(event: 'error', cb: (err: { readonly message?: string; readonly type?: string }) => void): void;
  on(event: string, cb: (arg: never) => void): void {
    const list = this.handlers.get(event) ?? [];
    list.push(cb as (arg?: unknown) => void);
    this.handlers.set(event, list);
  }

  emit(event: string, arg?: unknown): void {
    for (const fn of this.handlers.get(event) ?? []) {
      fn(arg);
    }
  }

  reconnect(): void {
    this.disconnected = false;
  }

  destroy(): void {
    this.destroyed = true;
  }
}

describe('Persistent Game Room Code, Unavailable-ID Retry & URL Sync', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('preserves roomCode across Export -> Import JSON, localStorage mirror, Solo -> Online promotion, and legacy saves', () => {
    const storage = new MemoryStorage();
    const solo = new LocalGameTransport({
      mode: 'solo',
      playerId: 'plr_logan',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      targetPlayerCount: 2,
      storage,
    });

    // Every Solo/Local game receives a real persistent Maine room code in lobby & mirror
    const soloRoomCode = solo.getLobby().roomCode;
    expect(isValidRoomCode(soloRoomCode)).toBe(true);
    // Solo HUD stays clean (`roomStatus.roomCode` remains null while offline)
    expect(solo.getConnectionInfo().roomCode).toBeNull();

    expect(solo.startGame({ seed: 1926 }).ok).toBe(true);

    // Mirrored snapshot preserves the exact persistent Maine room code
    const mirrored = loadMirroredSnapshot(undefined, storage)!;
    expect(mirrored.roomCode).toBe(soloRoomCode);
    expect(mirrored.lobby.roomCode).toBe(soloRoomCode);

    // Export -> Import JSON round-trip preserves the exact persistent room code
    const exportedJson = serializeSavedGameBundle(mirrored);
    const parsed = parseSavedGameBundle(exportedJson);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.bundle.roomCode).toBe(soloRoomCode);
    expect(parsed.bundle.lobby.roomCode).toBe(soloRoomCode);

    // Resuming into Solo keeps that exact persistent room code (never reverts to SOLO-LOCAL)
    const soloResumed = new LocalGameTransport({
      mode: 'solo',
      playerId: 'plr_logan',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      storage,
    });
    expect(soloResumed.restoreFromBundle(parsed.bundle).ok).toBe(true);
    expect(soloResumed.getLobby().roomCode).toBe(soloRoomCode);
    soloResumed.dispose();
    solo.dispose();

    // Legacy save JSON with `roomCode: null` and `lobby.roomCode: "SOLO-LOCAL"` validates &
    // deterministically derives a stable valid Maine code on parse
    const engine = createStubEngineAdapter();
    const { state, events } = engine.createGame({
      seed: 7777,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'physician', displayName: 'B' },
      ],
    });
    const baseBundle = createSavedGameBundle({
      roomCode: 'CASCO-4821',
      stateSeq: 3,
      lobby: {
        roomCode: 'CASCO-4821',
        hostPlayerId: 'h1',
        mode: 'solo',
        phase: 'in_game',
        difficulty: 'standard',
        targetPlayerCount: 2,
        seed: 7777,
        gameId: 'es_20261231_legacy01',
        players: [],
        updatedAt: 1000,
      },
      state,
      eventHistory: events,
    });
    const legacyJson = JSON.stringify({
      ...baseBundle,
      roomCode: null,
      lobby: { ...baseBundle.lobby, roomCode: 'SOLO-LOCAL' },
    });
    const parsedLegacy1 = parseSavedGameBundle(legacyJson);
    const parsedLegacy2 = parseSavedGameBundle(legacyJson);
    expect(parsedLegacy1.ok).toBe(true);
    expect(parsedLegacy2.ok).toBe(true);
    if (parsedLegacy1.ok && parsedLegacy2.ok) {
      const expectedDerived = deriveDeterministicRoomCode('es_20261231_legacy01');
      expect(isValidRoomCode(expectedDerived)).toBe(true);
      expect(parsedLegacy1.bundle.roomCode).toBe(expectedDerived);
      expect(parsedLegacy1.bundle.lobby.roomCode).toBe(expectedDerived);
      expect(parsedLegacy2.bundle.roomCode).toBe(expectedDerived);
    }
  });

  it('PeerJsHostTransport retries preferredRoomCode on unavailable-id (up to 2x) and falls back only after retries exhaust', () => {
    vi.useFakeTimers();

    // Case A: Fast refresh — attempt 1 gets unavailable-id, retry 1 succeeds on the EXACT SAME preferredRoomCode!
    const createdA: FakePeer[] = [];
    const hostA = new PeerJsHostTransport({
      playerId: 'p_host',
      playerName: 'Sarah',
      engine: createStubEngineAdapter(),
      preferredRoomCode: 'CASCO-4821',
      unavailableIdMaxRetries: 2,
      unavailableIdRetryDelayMs: 1200,
      baseUrl: 'https://lhallee.github.io/elder-seals/',
      peerFactory: (peerId) => {
        const fake = new FakePeer(peerId);
        createdA.push(fake);
        return fake;
      },
    });

    expect(createdA).toHaveLength(1);
    expect(createdA[0]!.peerId).toBe(roomCodeToPeerId('CASCO-4821'));

    // Simulate fast browser refresh where old PeerJS signaling socket hasn't expired yet
    createdA[0]!.emit('error', { type: 'unavailable-id', message: 'ID taken' });
    expect(createdA[0]!.destroyed).toBe(true);
    expect(hostA.getConnectionInfo().status).toBe('reconnecting');
    expect(hostA.getConnectionInfo().roomCode).toBe('CASCO-4821');

    // Advance retry delay -> retries the EXACT SAME preferredRoomCode!
    vi.advanceTimersByTime(1200);
    expect(createdA).toHaveLength(2);
    expect(createdA[1]!.peerId).toBe(roomCodeToPeerId('CASCO-4821'));

    // Retry succeeds!
    createdA[1]!.emit('open');
    expect(hostA.getConnectionInfo().status).toBe('connected');
    expect(hostA.getConnectionInfo().roomCode).toBe('CASCO-4821');
    expect(hostA.getConnectionInfo().inviteUrl).toBe(
      'https://lhallee.github.io/elder-seals/?room=CASCO-4821',
    );
    expect(hostA.getLobby().roomCode).toBe('CASCO-4821');
    hostA.dispose();

    // Case B: Preferred room code genuinely permanently held -> retries 2x then falls back to fresh code!
    const createdB: FakePeer[] = [];
    const hostB = new PeerJsHostTransport({
      playerId: 'p_host',
      playerName: 'Sarah',
      engine: createStubEngineAdapter(),
      preferredRoomCode: 'QUODDY-7392',
      unavailableIdMaxRetries: 2,
      unavailableIdRetryDelayMs: 1200,
      baseUrl: 'https://lhallee.github.io/elder-seals/',
      peerFactory: (peerId) => {
        const fake = new FakePeer(peerId);
        createdB.push(fake);
        return fake;
      },
    });

    // Attempt 1 (initial) fails
    expect(createdB[0]!.peerId).toBe(roomCodeToPeerId('QUODDY-7392'));
    createdB[0]!.emit('error', { type: 'unavailable-id' });
    vi.advanceTimersByTime(1200);

    // Attempt 2 (retry 1) fails
    expect(createdB).toHaveLength(2);
    expect(createdB[1]!.peerId).toBe(roomCodeToPeerId('QUODDY-7392'));
    createdB[1]!.emit('error', { type: 'unavailable-id' });
    vi.advanceTimersByTime(1200);

    // Attempt 3 (retry 2) fails -> now exhausts retries and immediately opens a freshly generated fallback code!
    expect(createdB).toHaveLength(3);
    expect(createdB[2]!.peerId).toBe(roomCodeToPeerId('QUODDY-7392'));
    createdB[2]!.emit('error', { type: 'unavailable-id' });

    expect(createdB).toHaveLength(4);
    const fallbackCode = hostB.getConnectionInfo().roomCode!;
    expect(isValidRoomCode(fallbackCode)).toBe(true);
    expect(fallbackCode).not.toBe('QUODDY-7392');
    expect(createdB[3]!.peerId).toBe(roomCodeToPeerId(fallbackCode));
    expect(hostB.getLobby().roomCode).toBe(fallbackCode);
    expect(hostB.getConnectionInfo().inviteUrl).toBe(
      `https://lhallee.github.io/elder-seals/?room=${fallbackCode}`,
    );

    createdB[3]!.emit('open');
    expect(hostB.getConnectionInfo().status).toBe('connected');
    hostB.dispose();
  });

  it('syncs ?room=CODE (and &watch=1 only for spectators) in browser URL and clears cleanly on leaveRoom', () => {
    const historyCalls: string[] = [];
    let currentHref = 'https://lhallee.github.io/elder-seals/?debug=1#table';
    const mockWin: BrowserHistoryWindowLike = {
      location: {
        get href() {
          return currentHref;
        },
      },
      history: {
        replaceState: (_data, _unused, url) => {
          if (typeof url === 'string') {
            currentHref = url;
            historyCalls.push(url);
          }
        },
      },
    };

    // Active Host/Player syncs ?room=CASCO-4821 preserving debug=1 and #table
    syncRoomUrlInBrowser({ roomCode: 'CASCO-4821', asSpectator: false }, { win: mockWin });
    expect(currentHref).toBe('https://lhallee.github.io/elder-seals/?debug=1&room=CASCO-4821#table');
    expect(historyCalls).toHaveLength(1);

    // Calling again with identical params does NOT churn history.replaceState
    syncRoomUrlInBrowser({ roomCode: 'CASCO-4821', asSpectator: false }, { win: mockWin });
    expect(historyCalls).toHaveLength(1);

    // Switching to Spectator appends &watch=1
    syncRoomUrlInBrowser({ roomCode: 'CASCO-4821', asSpectator: true }, { win: mockWin });
    expect(currentHref).toBe(
      'https://lhallee.github.io/elder-seals/?debug=1&room=CASCO-4821&watch=1#table',
    );
    expect(parseInviteFromUrl(currentHref)).toEqual({ roomCode: 'CASCO-4821', asSpectator: true });

    // Claiming a seat drops &watch=1 cleanly
    syncRoomUrlInBrowser({ roomCode: 'CASCO-4821', asSpectator: false }, { win: mockWin });
    expect(currentHref).toBe('https://lhallee.github.io/elder-seals/?debug=1&room=CASCO-4821#table');
    expect(parseInviteFromUrl(currentHref)).toEqual({ roomCode: 'CASCO-4821', asSpectator: false });

    // Explicit leaveRoom clears room & watch while leaving unrelated query/hash intact
    syncRoomUrlInBrowser({ roomCode: null }, { win: mockWin });
    expect(currentHref).toBe('https://lhallee.github.io/elder-seals/?debug=1#table');
  });

  it('reuses the exact persistent roomCode on Host resume/takeover so Guest reload via ?room=CODE reclaims their exact seat', async () => {
    const bus = new MockNetworkBus();
    const hostStorage = new MemoryStorage();
    const guestStorage = new MemoryStorage();

    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      storage: hostStorage,
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'p_logan',
      playerName: 'Logan',
      peerId: 'peer_logan_1',
      storage: guestStorage,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 1926 }).ok).toBe(true);

    // Play a live turn step
    const move1 = getLegalActions(host.getLatestState()!.state, 'investigator').find(
      (a) => a.category === 'walk',
    )!;
    expect((await host.sendAction(move1.action)).ok).toBe(true);

    // Both peers close tabs; Host mirrors snapshot with persistent roomCode CASCO-4821
    const hostMirrored = loadMirroredSnapshot('CASCO-4821', hostStorage)!;
    expect(hostMirrored.roomCode).toBe('CASCO-4821');
    const guestMirrored = loadMirroredSnapshot('CASCO-4821', guestStorage)!;
    expect(guestMirrored.roomCode).toBe('CASCO-4821');

    guest.dispose();
    host.dispose();

    // Later, Host resumes from mirrored snapshot reusing the EXACT SAME persistent roomCode!
    const resumedHost = new MockHostTransport({
      bus,
      roomCode: hostMirrored.roomCode!,
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      storage: hostStorage,
    });
    expect(resumedHost.restoreFromBundle(hostMirrored).ok).toBe(true);
    expect(resumedHost.getConnectionInfo().roomCode).toBe('CASCO-4821');
    expect(resumedHost.getLobby().roomCode).toBe('CASCO-4821');

    // Guest taps the exact original ?room=CASCO-4821 URL from browser refresh / group chat
    const parsedInvite = parseInviteFromUrl('https://lhallee.github.io/elder-seals/?room=CASCO-4821');
    expect(parsedInvite).toEqual({ roomCode: 'CASCO-4821', asSpectator: false });

    const reloadedGuest = new MockGuestTransport({
      bus,
      roomCode: parsedInvite!.roomCode,
      playerId: 'p_logan',
      playerName: 'Logan',
      peerId: 'peer_logan_reloaded',
      storage: guestStorage,
    });

    expect(reloadedGuest.getConnectionInfo().role).toBe('player');
    expect(
      resumedHost.getLobby().players.find((p) => p.playerId === 'p_logan')?.assignedInvestigatorIds,
    ).toEqual(['physician']);
    expect(reloadedGuest.getLatestState()!.stateSeq).toBe(resumedHost.getLatestState()!.stateSeq);

    // Advance from Sarah's turn to Logan's turn and confirm Logan plays cleanly
    expect((await resumedHost.sendAction({ type: 'end_actions' })).ok).toBe(true);
    for (let i = 0; i < 16; i += 1) {
      const st = resumedHost.getLatestState()!.state;
      if (
        st.outcome.status !== 'ongoing' ||
        (st.activePlayerIndex === 1 && st.turnPhase === 'actions' && st.pendingPromptQueue.length === 0)
      ) {
        break;
      }
      const legalHost = getLegalActions(st, 'investigator');
      const legalGuest = getLegalActions(st, 'physician');
      if (legalHost.length > 0) {
        expect((await resumedHost.sendAction(legalHost[0]!.action)).ok).toBe(true);
      } else if (legalGuest.length > 0) {
        expect((await reloadedGuest.sendAction(legalGuest[0]!.action)).ok).toBe(true);
      } else {
        break;
      }
    }
    const postSt = reloadedGuest.getLatestState()!.state;
    if (postSt.outcome.status === 'ongoing' && postSt.activePlayerIndex === 1) {
      const loganLegal = getLegalActions(postSt, 'physician');
      const chosen = loganLegal.find((a) => a.category === 'walk') ?? loganLegal[0]!;
      expect((await reloadedGuest.sendAction(chosen.action)).ok).toBe(true);
      assertInvariants(resumedHost.getLatestState()!.state);
    }

    reloadedGuest.dispose();
    resumedHost.dispose();
  });
});
