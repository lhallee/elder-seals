import { describe, expect, it, vi } from 'vitest';
import { applyAction, assertInvariants, createGame, getLegalActions } from '../../src/engine';
import type { GameState, LegalAction } from '../../src/engine/types';
import {
  createSavedGameBundle,
  DEFAULT_HEARTBEAT_INTERVAL_MS,
  DEFAULT_WEBRTC_ICE_SERVERS,
  generateRoomCode,
  isValidRoomCode,
  liveEngineAdapter,
  loadMirroredSnapshot,
  LocalGameTransport,
  MIRROR_LATEST_KEY,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  saveMirroredSnapshot,
  type RoomConnectionInfo,
} from '../../src/net';
import { PlaybackRunner } from '../../src/state/playback';
import {
  attachMobileWakeRecovery,
  isEquivalentRoomConnectionInfo,
  syncTelemetryRecorderFromResync,
  type WakeRecoveryDocument,
  type WakeRecoveryEventTarget,
} from '../../src/state/useGameController';
import {
  GameTelemetryRecorder,
  loadTelemetryArchive,
  saveRecordToArchive,
  submitRecordToGithubApi,
} from '../../src/telemetry';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

function pickAction(legal: readonly LegalAction[]): LegalAction {
  return (
    legal.find((l) => l.category === 'resolve_prompt') ??
    legal.find((l) => l.category === 'advance_phase') ??
    legal.find((l) => l.category === 'end_actions') ??
    legal[0]!
  );
}

class FakeEventTarget implements WakeRecoveryEventTarget {
  private readonly map = new Map<string, Set<(ev?: unknown) => void>>();

  addEventListener(type: string, listener: (ev?: unknown) => void): void {
    let set = this.map.get(type);
    if (!set) {
      set = new Set();
      this.map.set(type, set);
    }
    set.add(listener);
  }

  removeEventListener(type: string, listener: (ev?: unknown) => void): void {
    this.map.get(type)?.delete(listener);
  }

  dispatch(type: string, ev?: unknown): void {
    for (const fn of [...(this.map.get(type) ?? [])]) {
      fn(ev);
    }
  }
}

describe('Pass 6: Anyone-Can-Host WebRTC, Guest Telemetry & Mobile Wake Recovery', () => {
  it('configures reliable 4-server STUN ICE list and allows any visitor to host with fresh room codes and default names', async () => {
    const urls = DEFAULT_WEBRTC_ICE_SERVERS.map((s) => s.urls);
    expect(urls).toContain('stun:stun.l.google.com:19302');
    expect(urls).toContain('stun:stun1.l.google.com:19302');
    expect(urls).toContain('stun:stun2.l.google.com:19302');
    expect(urls).toContain('stun:stun.cloudflare.com:3478');

    const bus = new MockNetworkBus();
    const room1 = generateRoomCode(() => 0.11);
    const room2 = generateRoomCode(() => 0.73);
    expect(isValidRoomCode(room1)).toBe(true);
    expect(isValidRoomCode(room2)).toBe(true);
    expect(room1).not.toBe(room2);

    // Arbitrary visitor "Sarah" (no account, no PAT) hosts cleanly
    const sarahHost = new MockHostTransport({
      bus,
      roomCode: room1,
      playerId: 'visitor_sarah_001',
      playerName: 'Sarah',
      engine: createStubEngineAdapter(),
    });

    // Guest with blank name receives friendly fallback name automatically
    const anonymousGuest = new MockGuestTransport({
      bus,
      roomCode: room1,
      playerId: 'visitor_anon_002',
      playerName: '   ',
    });

    expect(sarahHost.getLobby().hostPlayerId).toBe('visitor_sarah_001');
    expect(sarahHost.getLobby().players).toHaveLength(2);
    expect(sarahHost.getLobby().players[0]?.name).toBe('Sarah');
    expect(sarahHost.getLobby().players[1]?.name).toBe('Guest');

    anonymousGuest.updateLocalPlayer({ ready: true });
    expect(sarahHost.startGame({ seed: 2026 }).ok).toBe(true);
    expect(anonymousGuest.getLatestState()?.stateSeq).toBe(1);

    anonymousGuest.dispose();
    sarahHost.dispose();
  });

  it('archives identical GameTelemetryRecord with shared gameId on BOTH Host and Guest when friend hosts, and supports Guest PAT auto-upload', async () => {
    const bus = new MockNetworkBus();
    const sarahStorage = new MemoryStorage();
    const loganStorage = new MemoryStorage();

    const sarahHost = new MockHostTransport({
      bus,
      roomCode: 'CASCO-8811',
      playerId: 'friend_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      difficulty: 'standard',
      storage: sarahStorage,
    });
    const loganGuest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-8811',
      playerId: 'guest_logan',
      playerName: 'Logan',
      storage: loganStorage,
    });

    sarahHost.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    loganGuest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });

    const hostRecorder = new GameTelemetryRecorder();
    const guestRecorder = new GameTelemetryRecorder();
    let prevHost: GameState | null = null;
    let prevGuest: GameState | null = null;
    let archivedHostGameId: string | null = null;
    let archivedGuestGameId: string | null = null;

    sarahHost.subscribe('stateUpdated', (u) => {
      const gameId = u.gameId ?? sarahHost.getLobby().gameId ?? undefined;
      if (u.stateSeq === 1 && !u.appliedAction) {
        hostRecorder.beginGame({ gameId, mode: 'online_host', initialState: u.state });
      } else if (u.appliedAction && prevHost) {
        hostRecorder.recordAction({ preState: prevHost, postState: u.state, action: u.appliedAction });
      }
      prevHost = u.state;
      if (
        u.state.outcome.status !== 'ongoing' &&
        hostRecorder.isActive() &&
        archivedHostGameId !== hostRecorder.getGameId()
      ) {
        const done = hostRecorder.finalize(u.state);
        if (done) {
          archivedHostGameId = done.gameId;
          saveRecordToArchive(done, sarahStorage);
        }
      }
    });

    loganGuest.subscribe('stateUpdated', (u) => {
      const gameId = u.gameId ?? loganGuest.getLobby()?.gameId ?? undefined;
      if (u.stateSeq === 1 && !u.appliedAction) {
        guestRecorder.beginGame({ gameId, mode: 'online_guest', initialState: u.state });
      } else if (u.appliedAction && prevGuest) {
        guestRecorder.recordAction({ preState: prevGuest, postState: u.state, action: u.appliedAction });
      }
      prevGuest = u.state;
      if (
        u.state.outcome.status !== 'ongoing' &&
        guestRecorder.isActive() &&
        archivedGuestGameId !== guestRecorder.getGameId()
      ) {
        const done = guestRecorder.finalize(u.state);
        if (done) {
          archivedGuestGameId = done.gameId;
          saveRecordToArchive(done, loganStorage);
        }
      }
    });

    expect(sarahHost.startGame({ seed: 7771 }).ok).toBe(true);

    // Play full live 2-player game to terminal outcome
    let guard = 0;
    while (guard < 400) {
      const live = sarahHost.getLatestState()!.state;
      if (live.outcome.status !== 'ongoing') break;
      const topPrompt = live.pendingPromptQueue[0];
      const ownerId =
        topPrompt && 'investigatorId' in topPrompt
          ? topPrompt.investigatorId
          : topPrompt && topPrompt.kind === 'atlach_nacha_choice'
            ? topPrompt.pendingInvestigatorIds[0]!
            : topPrompt && topPrompt.kind === 'bowdoin_folio_order'
              ? topPrompt.actorId
              : live.investigators[live.activePlayerIndex]!.id;

      const legal = getLegalActions(live, ownerId);
      const chosen = pickAction(legal.length > 0 ? legal : getLegalActions(live));
      const sender = ownerId === 'investigator' ? sarahHost : loganGuest;
      expect((await sender.sendAction(chosen.action)).ok).toBe(true);
      guard += 1;
    }

    const sarahArchive = loadTelemetryArchive(sarahStorage);
    const loganArchive = loadTelemetryArchive(loganStorage);
    expect(sarahArchive).toHaveLength(1);
    expect(loganArchive).toHaveLength(1);

    const hostRec = sarahArchive[0]!;
    const guestRec = loganArchive[0]!;

    // Exact same authoritative gameId, outcome, action sequence, and supply metrics!
    expect(guestRec.gameId).toBe(hostRec.gameId);
    expect(guestRec.gameId).toMatch(/^es_\d{8}_[0-9a-f]{8}$/);
    expect(guestRec.outcome).toBe(hostRec.outcome);
    expect(guestRec.lossReason).toBe(hostRec.lossReason);
    expect(guestRec.turnsPlayed).toBe(hostRec.turnsPlayed);
    expect(guestRec.actions.map((a) => a.action)).toEqual(hostRec.actions.map((a) => a.action));
    expect(guestRec.finalSupply).toEqual(hostRec.finalSupply);

    // Guest's archived record deterministically replays through REAL src/engine/
    let replay = createGame(guestRec.setup).state;
    for (const step of guestRec.actions) {
      replay = applyAction(replay, step.action).state;
      assertInvariants(replay);
    }
    expect(replay.outcome.status).toBe(guestRec.outcome === 'victory' ? 'won' : 'lost');

    // Guest PAT auto-upload submits cleanly & deduplicates by shared gameId
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({ number: 77, html_url: 'https://github.com/lhallee/elder-seals/issues/77' }),
        { status: 201, headers: { 'Content-Type': 'application/json' } },
      ),
    );
    const upload = await submitRecordToGithubApi(guestRec, 'guest_pat_token', {
      fetchFn: fetchMock,
      storage: loganStorage,
    });
    expect(upload.ok).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    loganGuest.dispose();
    sarahHost.dispose();
  });

  it('recovers cleanly on mobile visibilitychange / online wake without duplicating events and catches up missed telemetry', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-6060',
      playerId: 'host_1',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-6060',
      playerId: 'guest_phone',
      playerName: 'Logan',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });

    const guestPlayback = new PlaybackRunner({ speed: 'fast' });
    const guestRecorder = new GameTelemetryRecorder();
    let guestStateUpdates = 0;
    let prevGuest: GameState | null = null;

    guest.subscribe('stateUpdated', (u) => {
      guestStateUpdates += 1;
      const gameId = u.gameId ?? guest.getLobby()?.gameId ?? undefined;
      if (u.stateSeq === 1 && !u.appliedAction) {
        guestRecorder.beginGame({ gameId, mode: 'online_guest', initialState: u.state });
      } else if (u.appliedAction && prevGuest) {
        guestRecorder.recordAction({ preState: prevGuest, postState: u.state, action: u.appliedAction });
      } else if (u.isInitialSync) {
        syncTelemetryRecorderFromResync({
          recorder: guestRecorder,
          engine: liveEngineAdapter,
          mode: 'online_guest',
          gameId,
          state: u.state,
          allowUndo: guest.getLobby()?.allowUndo ?? true,
          actionLog: u.actionLog,
        });
      }
      prevGuest = u.state;
      if (u.isInitialSync) {
        guestPlayback.hydrate(guestPlayback.getState().latestSnapshot ?? u.events[0]?.after ?? createGame(guestRecorder.buildRecord()!.setup).events[0]!.after, u.eventHistory ?? []);
      } else {
        guestPlayback.enqueue(u.events);
      }
    });

    expect(host.startGame({ seed: 1926 }).ok).toBe(true);
    guestPlayback.skipRemaining();

    const docTarget = new FakeEventTarget();
    let visState = 'visible';
    const fakeDoc: WakeRecoveryDocument = {
      get visibilityState() {
        return visState;
      },
      addEventListener: (t, l) => docTarget.addEventListener(t, l),
      removeEventListener: (t, l) => docTarget.removeEventListener(t, l),
    };
    const fakeWin = new FakeEventTarget();
    const detachWake = attachMobileWakeRecovery(() => guest, { doc: fakeDoc, win: fakeWin });

    // 1) Wake while already up-to-date: verifies connection WITHOUT duplicating stateUpdated or events!
    const updatesBeforeWake = guestStateUpdates;
    const historyBeforeWake = guestPlayback.getState().eventHistory.length;
    visState = 'hidden';
    docTarget.dispatch('visibilitychange');
    visState = 'visible';
    docTarget.dispatch('visibilitychange');

    expect(guestStateUpdates).toBe(updatesBeforeWake);
    expect(guestPlayback.getState().eventHistory.length).toBe(historyBeforeWake);

    // 2) Phone sleeps & drops link -> Host takes 2 legal actions -> Phone wakes & comes online!
    bus.setLinkDisconnected(guest.getPeerId(), true);
    const live1 = host.getLatestState()!.state;
    const act1 = pickAction(getLegalActions(live1, 'investigator'));
    expect((await host.sendAction(act1.action)).ok).toBe(true);

    const live2 = host.getLatestState()!.state;
    const act2 = pickAction(getLegalActions(live2, 'investigator'));
    expect((await host.sendAction(act2.action)).ok).toBe(true);

    expect(host.getLatestState()!.stateSeq).toBe(3);
    expect(guest.getLatestState()!.stateSeq).toBe(1); // missed 2 moves while sleeping

    // Phone wakes back up & regains signal
    bus.setLinkDisconnected(guest.getPeerId(), false);
    fakeWin.dispatch('online');

    // Guest caught up cleanly to stateSeq 3 AND telemetry recovered both missed actions!
    expect(guest.getLatestState()!.stateSeq).toBe(3);
    expect(guest.getLatestState()!.state).toEqual(host.getLatestState()!.state);
    expect(guestRecorder.getActionCount()).toBe(2);
    expect(guestRecorder.buildRecord()!.actions.map((a) => a.action)).toEqual([
      act1.action,
      act2.action,
    ]);

    // 3) Solo transport is ignored by mobile wake recovery cleanly
    const solo = new LocalGameTransport({
      mode: 'solo',
      playerId: 'solo_p',
      playerName: 'Logan',
      engine: createStubEngineAdapter(),
    });
    const spySolo = vi.spyOn(solo, 'recoverConnection');
    const detachSolo = attachMobileWakeRecovery(() => solo, { doc: fakeDoc, win: fakeWin });
    fakeWin.dispatch('online');
    expect(spySolo).not.toHaveBeenCalled();

    detachSolo();
    detachWake();
    solo.dispose();
    guestPlayback.dispose();
    guest.dispose();
    host.dispose();
  });

  it('eliminates idle PONG re-render churn and stores compact single-line mirrored snapshots', () => {
    expect(DEFAULT_HEARTBEAT_INTERVAL_MS).toBe(5000);

    const baseConn: RoomConnectionInfo = {
      mode: 'online_guest',
      status: 'connected',
      roomCode: 'CASCO-4821',
      inviteUrl: 'https://example.test/?room=CASCO-4821',
      localPlayerId: 'p_guest',
      isHost: false,
      role: 'player',
      latencyMs: 32,
      reconnectAttempt: 0,
      lastSyncedAt: 1000,
      errorMessage: null,
    };

    // Sub-25ms latency jitter treated as equivalent (no full-app React re-render)
    expect(isEquivalentRoomConnectionInfo(baseConn, { ...baseConn, latencyMs: 34 })).toBe(true);
    expect(isEquivalentRoomConnectionInfo(baseConn, { ...baseConn, latencyMs: 56 })).toBe(true);
    // >= 25ms latency jump, first sample, status change, or role change triggers update
    expect(isEquivalentRoomConnectionInfo(baseConn, { ...baseConn, latencyMs: 57 })).toBe(false);
    expect(isEquivalentRoomConnectionInfo({ ...baseConn, latencyMs: null }, baseConn)).toBe(false);
    expect(isEquivalentRoomConnectionInfo(baseConn, { ...baseConn, status: 'reconnecting' })).toBe(false);
    expect(isEquivalentRoomConnectionInfo(baseConn, { ...baseConn, role: 'spectator' })).toBe(false);

    // Compact JSON localStorage mirror (no multi-line indentation bloat) round-trips cleanly
    const storage = new MemoryStorage();
    const { state, events } = createGame({
      seed: 1926,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'physician', displayName: 'B' },
      ],
    });
    const bundle = createSavedGameBundle({
      roomCode: 'CASCO-4821',
      stateSeq: 1,
      lobby: {
        roomCode: 'CASCO-4821',
        hostPlayerId: 'h1',
        mode: 'online_host',
        phase: 'in_game',
        difficulty: 'standard',
        targetPlayerCount: 2,
        seed: 1926,
        players: [],
        updatedAt: 1000,
      },
      state,
      eventHistory: events,
      savedAt: 1000,
    });
    expect(saveMirroredSnapshot(bundle, storage)).toBe(true);
    const rawStored = storage.getItem(MIRROR_LATEST_KEY)!;
    expect(rawStored).not.toContain('\n  ');
    const restored = loadMirroredSnapshot('CASCO-4821', storage);
    expect(restored?.checksum).toBe(bundle.checksum);
  });
});
