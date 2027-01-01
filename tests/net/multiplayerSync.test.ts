import { describe, expect, it } from 'vitest';
import { assertInvariants, getLegalActions } from '../../src/engine';
import type { ResolutionEvent } from '../../src/engine/types';
import {
  liveEngineAdapter,
  loadMirroredSnapshot,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
} from '../../src/net';
import { PlaybackRunner } from '../../src/state/playback';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

describe('Host-Authoritative Multiplayer Sync, Local Mode & Host Takeover', () => {
  it('synchronizes lobby setup, authoritative moves, lockstep events, and rejects illegal/stale/unauthorized actions', async () => {
    const bus = new MockNetworkBus();
    const engine = createStubEngineAdapter();
    const hostStorage = new MemoryStorage();
    const guestStorage = new MemoryStorage();

    let clock = 1700000000000;
    const now = () => clock;

    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'plr_logan',
      playerName: 'Logan',
      engine,
      difficulty: 'standard',
      storage: hostStorage,
      now,
    });

    const guest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'plr_nora',
      playerName: 'Nora',
      storage: guestStorage,
      now,
    });

    // Both peers see 2 players in lobby
    expect(host.getLobby().players).toHaveLength(2);
    expect(guest.getLobby()?.players).toHaveLength(2);

    // Investigator selection & collision prevention
    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'investigator' }); // already taken by host!
    expect(guest.getLobby()?.players[1]?.selectedInvestigatorId).toBeNull();

    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician' });
    expect(host.getLobby().players[1]?.selectedInvestigatorId).toBe('physician');

    // Cannot start while guest is not ready
    const blockedStart = host.startGame({ seed: 1926 });
    expect(blockedStart.ok).toBe(false);

    // Guest readies up -> Host starts game
    guest.updateLocalPlayer({ ready: true });
    host.updateLobbySettings({ difficulty: 'expert' });

    const hostEvents: ResolutionEvent[] = [];
    const guestEvents: ResolutionEvent[] = [];
    const hostPlayback = new PlaybackRunner({ speed: 'fast' });
    const guestPlayback = new PlaybackRunner({ speed: 'fast' });

    host.subscribe('stateUpdated', (u) => {
      hostEvents.push(...u.events);
      hostPlayback.enqueue(u.events);
    });
    guest.subscribe('stateUpdated', (u) => {
      guestEvents.push(...u.events);
      guestPlayback.enqueue(u.events);
    });

    const started = host.startGame({ seed: 1926 });
    expect(started.ok).toBe(true);
    expect(host.getLatestState()?.stateSeq).toBe(1);
    expect(guest.getLatestState()?.stateSeq).toBe(1);
    expect(guest.getLatestState()?.state.difficulty).toBe('expert');

    // Guest cannot move during Host's turn (unauthorized_player)
    const unauth = await guest.sendAction({ type: 'walk', to: 'observatory_hill' });
    expect(unauth.ok).toBe(false);
    if (!unauth.ok) {
      expect(unauth.code).toBe('unauthorized_player');
    }

    // Host moves legally -> both clients advance to stateSeq 2 with identical ResolutionEvent
    const hostMove = await host.sendAction({ type: 'walk', to: 'observatory_hill' });
    expect(hostMove.ok).toBe(true);
    expect(host.getLatestState()?.stateSeq).toBe(2);
    expect(guest.getLatestState()?.stateSeq).toBe(2);
    expect(guest.getLatestState()?.state.investigators[0]?.locationId).toBe('observatory_hill');

    // Illegal non-adjacent walk rejected loudly without mutating state
    const illegal = await host.sendAction({ type: 'walk', to: 'bass_harbor_light' });
    expect(illegal.ok).toBe(false);
    if (!illegal.ok) {
      expect(illegal.code).toBe('illegal_action');
    }
    expect(host.getLatestState()?.stateSeq).toBe(2);

    // Host ends actions -> turn hands off to Guest (physician) with 2 paced events!
    const endTurn = await host.sendAction({ type: 'end_actions' });
    expect(endTurn.ok).toBe(true);
    expect(guest.getLatestState()?.stateSeq).toBe(3);
    expect(guest.getLatestState()?.state.activePlayerIndex).toBe(1);

    // Stale sequence from Guest rejected with stale_sequence
    const stale = await guest.sendAction({ type: 'walk', to: 'kenduskeag_cafe' }, 1);
    expect(stale.ok).toBe(false);
    if (!stale.ok) {
      expect(stale.code).toBe('stale_sequence');
    }

    // Guest performs legal move on their turn -> both sync to stateSeq 4
    const guestMove = await guest.sendAction({ type: 'walk', to: 'kenduskeag_cafe' });
    expect(guestMove.ok).toBe(true);
    expect(host.getLatestState()?.stateSeq).toBe(4);
    expect(guest.getLatestState()?.stateSeq).toBe(4);
    expect(host.getLatestState()?.state.investigators[1]?.locationId).toBe('kenduskeag_cafe');

    // Off-turn Relic played by Host (owner of granite_fetish) during Guest's turn succeeds!
    const relicPlay = await host.sendAction({
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_granite_fetish',
      payload: { relicId: 'granite_fetish' },
    });
    expect(relicPlay.ok).toBe(true);
    expect(guest.getLatestState()?.state.activeRelicEffects.skipNextSummoningStep).toBe(true);

    // Exact lockstep event stream parity between Host and Guest!
    expect(hostEvents.map((e) => [e.seq, e.kind])).toEqual(guestEvents.map((e) => [e.seq, e.kind]));

    // Heartbeat ping/pong measures latency & heartbeat timeout sweep transitions peer quality
    clock += 1000;
    guest.sendPing(1);
    expect(guest.getConnectionInfo().latencyMs).toBe(0);

    clock += 8000;
    host.simulatePeerHeartbeatSweep(7000, 16000);
    expect(host.getLobby().players[1]?.connectionStatus).toBe('reconnecting');

    clock += 10000;
    host.simulatePeerHeartbeatSweep(7000, 16000);
    expect(host.getLobby().players[1]?.connectionStatus).toBe('offline');

    hostPlayback.dispose();
    guestPlayback.dispose();
    guest.dispose();
    host.dispose();
  });

  it('recovers seamlessly via Guest Snapshot Mirroring and One-Click Claim Host & Resume when original host crashes', async () => {
    const bus = new MockNetworkBus();
    const engine = createStubEngineAdapter();
    const hostStorage = new MemoryStorage();
    const guestStorage = new MemoryStorage();

    const originalHost = new MockHostTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'plr_alice',
      playerName: 'Alice',
      engine,
      storage: hostStorage,
    });

    const originalGuest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-4821',
      playerId: 'plr_bob',
      playerName: 'Bob',
      storage: guestStorage,
    });

    originalHost.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    originalGuest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(originalHost.startGame({ seed: 777 }).ok).toBe(true);
    expect((await originalHost.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect((await originalHost.sendAction({ type: 'end_actions' })).ok).toBe(true);

    // Verify Bob mirrored authoritative stateSeq 3 into localStorage
    const mirrored = loadMirroredSnapshot('CASCO-4821', guestStorage);
    expect(mirrored).not.toBeNull();
    expect(mirrored!.stateSeq).toBe(3);
    expect(mirrored!.state.investigators[0]?.locationId).toBe('observatory_hill');

    // Original host browser dies!
    originalHost.dispose();
    originalGuest.dispose();

    // Bob clicks "Claim Host & Resume" on a new room code QUODDY-7392
    const bobNewHost = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-7392',
      playerId: 'plr_bob',
      playerName: 'Bob',
      engine,
      storage: guestStorage,
    });
    const restored = bobNewHost.restoreFromBundle(mirrored!);
    expect(restored.ok).toBe(true);
    expect(bobNewHost.getLobby().hostPlayerId).toBe('plr_bob');
    expect(bobNewHost.getLatestState()?.stateSeq).toBe(3);
    expect(bobNewHost.getLobby().players.find((p) => p.playerId === 'plr_alice')?.connectionStatus).toBe(
      'offline',
    );

    // Bob takes his turn as new authoritative host -> stateSeq 4
    expect((await bobNewHost.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect(bobNewHost.getLatestState()?.stateSeq).toBe(4);

    // Alice reconnects to QUODDY-7392 -> automatically rebound to her exact investigator seat & synced to stateSeq 4!
    const aliceRejoinedGuest = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-7392',
      playerId: 'plr_alice',
      playerName: 'Alice',
      storage: hostStorage,
    });

    expect(aliceRejoinedGuest.getConnectionInfo().status).toBe('connected');
    expect(aliceRejoinedGuest.getLatestState()?.stateSeq).toBe(4);
    expect(
      aliceRejoinedGuest.getLobby()?.players.find((p) => p.playerId === 'plr_alice')
        ?.assignedInvestigatorIds,
    ).toEqual(['investigator']);
    expect(
      aliceRejoinedGuest.getLatestState()?.state.investigators[1]?.locationId,
    ).toBe('observatory_hill');

    aliceRejoinedGuest.dispose();
    bobNewHost.dispose();
  });

  it('supports Solo 2-4 multi-hand and Local Pass-and-Play with save restoration', async () => {
    const engine = createStubEngineAdapter();
    const storage = new MemoryStorage();

    const solo = new LocalGameTransport({
      mode: 'solo',
      playerId: 'plr_solo',
      playerName: 'Logan',
      engine,
      difficulty: 'introductory',
      targetPlayerCount: 3,
      storage,
    });

    solo.setLocalSeats([
      { name: 'Logan A', investigatorId: 'investigator' },
      { name: 'Logan B', investigatorId: 'physician' },
      { name: 'Logan C', investigatorId: 'slayer' },
    ]);

    expect(solo.startGame({ seed: 2026 }).ok).toBe(true);
    expect(solo.getLatestState()?.state.investigators.map((i) => i.id)).toEqual([
      'investigator',
      'physician',
      'slayer',
    ]);

    expect((await solo.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect((await solo.sendAction({ type: 'end_actions' })).ok).toBe(true);
    // In Solo mode, local player controls investigator #2 automatically on next turn!
    expect((await solo.sendAction({ type: 'walk', to: 'kenduskeag_cafe' })).ok).toBe(true);
    expect(solo.getLatestState()?.state.investigators[1]?.locationId).toBe('kenduskeag_cafe');

    const saved = loadMirroredSnapshot(undefined, storage);
    expect(saved).not.toBeNull();
    expect(saved!.stateSeq).toBe(4);
    solo.dispose();

    // Restore into a fresh Pass-and-Play transport
    const localResume = new LocalGameTransport({
      mode: 'local',
      playerId: 'plr_solo',
      playerName: 'Logan',
      engine,
      storage,
    });
    expect(localResume.restoreFromBundle(saved!).ok).toBe(true);
    expect(localResume.getLatestState()?.stateSeq).toBe(4);
    expect(localResume.getLatestState()?.state.investigators[1]?.locationId).toBe('kenduskeag_cafe');
    localResume.dispose();
  });

  it('enforces 4-player room cap, transient disconnect resync, offline-seat host proxy, and 2-player 4-investigator multi-hand', async () => {
    const bus = new MockNetworkBus();
    const engine = createStubEngineAdapter();
    let clock = 1700000000000;
    const now = () => clock;

    const host = new MockHostTransport({
      bus,
      roomCode: 'ACADIA-3104',
      playerId: 'p1',
      playerName: 'Host',
      engine,
      now,
    });
    const g2 = new MockGuestTransport({ bus, roomCode: 'ACADIA-3104', playerId: 'p2', playerName: 'Guest2', now });
    const g3 = new MockGuestTransport({ bus, roomCode: 'ACADIA-3104', playerId: 'p3', playerName: 'Guest3', now });
    const g4 = new MockGuestTransport({ bus, roomCode: 'ACADIA-3104', playerId: 'p4', playerName: 'Guest4', now });

    expect(host.getLobby().players).toHaveLength(4);

    // 5th joiner is seamlessly admitted as a Spectator (keeping seated players strictly capped at 4)
    const g5 = new MockGuestTransport({ bus, roomCode: 'ACADIA-3104', playerId: 'p5', playerName: 'Latecomer', now });
    expect(host.getLobby().players).toHaveLength(4);
    expect(host.getLobby().spectators).toHaveLength(1);
    expect(g5.getConnectionInfo().role).toBe('spectator');
    g5.dispose();
    expect(host.getLobby().spectators).toHaveLength(0);

    // Start 4-player game
    g2.updateLocalPlayer({ ready: true });
    g3.updateLocalPlayer({ ready: true });
    g4.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 404 }).ok).toBe(true);

    // Transient disconnect for Guest2 while Host ends turn -> Guest2's turn begins while offline
    bus.setLinkDisconnected(g2.getPeerId(), true);
    expect((await host.sendAction({ type: 'end_actions' })).ok).toBe(true);
    expect(host.getLatestState()?.stateSeq).toBe(2);
    expect(g2.getLatestState()?.stateSeq).toBe(1); // missed update while disconnected

    // While Guest2 is still marked 'connected', Host cannot move Guest2's investigator
    const blockedProxy = await host.sendAction({ type: 'walk', to: 'observatory_hill' });
    expect(blockedProxy.ok).toBe(false);

    // Once heartbeat sweep marks Guest2 offline, Host can proxy for Guest2 to prevent table deadlock
    clock += 20000;
    host.simulatePeerHeartbeatSweep(7000, 16000);
    expect(host.getLobby().players[1]?.connectionStatus).toBe('offline');
    const allowedProxy = await host.sendAction({ type: 'walk', to: 'observatory_hill' });
    expect(allowedProxy.ok).toBe(true);
    expect(host.getLatestState()?.stateSeq).toBe(3);

    // Guest2's link recovers and resyncs straight to stateSeq 3!
    bus.setLinkDisconnected(g2.getPeerId(), false);
    g2.requestResync();
    expect(g2.getLatestState()?.stateSeq).toBe(3);
    expect(g2.getLatestState()?.state.investigators[1]?.locationId).toBe('observatory_hill');

    g4.dispose();
    g3.dispose();
    g2.dispose();
    host.dispose();

    // Verify 2 online players sharing 4 investigators (2 hands each)
    const mhHost = new MockHostTransport({
      bus,
      roomCode: 'BANGOR-8842',
      playerId: 'mh1',
      playerName: 'Logan',
      engine,
      targetPlayerCount: 4,
    });
    const mhGuest = new MockGuestTransport({
      bus,
      roomCode: 'BANGOR-8842',
      playerId: 'mh2',
      playerName: 'Friend',
    });
    mhGuest.updateLocalPlayer({ ready: true });
    expect(mhHost.startGame({ seed: 99 }).ok).toBe(true);
    expect(mhHost.getLatestState()?.state.investigators).toHaveLength(4);
    expect(mhHost.getLobby().players[0]?.assignedInvestigatorIds).toHaveLength(2);
    expect(mhHost.getLobby().players[1]?.assignedInvestigatorIds).toHaveLength(2);

    mhGuest.dispose();
    mhHost.dispose();
  });

  it('runs a multi-turn 2-player online game end-to-end against the live rules engine with lockstep playback and Host Takeover', async () => {
    const bus = new MockNetworkBus();
    const hostStorage = new MemoryStorage();
    const guestStorage = new MemoryStorage();

    const host = new MockHostTransport({
      bus,
      roomCode: 'MONHEG-1926',
      playerId: 'live_host',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      difficulty: 'standard',
      storage: hostStorage,
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'MONHEG-1926',
      playerId: 'live_guest',
      playerName: 'Clara',
      storage: guestStorage,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });

    const hostEventSeqs: number[] = [];
    const guestEventSeqs: number[] = [];
    const hostPlayback = new PlaybackRunner({ speed: 'fast' });
    const guestPlayback = new PlaybackRunner({ speed: 'fast' });

    host.subscribe('stateUpdated', (u) => {
      hostEventSeqs.push(...u.events.map((e) => e.seq));
      hostPlayback.enqueue(u.events);
    });
    guest.subscribe('stateUpdated', (u) => {
      guestEventSeqs.push(...u.events.map((e) => e.seq));
      guestPlayback.enqueue(u.events);
    });

    expect(host.startGame({ seed: 1926 }).ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);
    assertInvariants(guest.getLatestState()!.state);

    // Play 12 live turns/steps seamlessly across host and guest turns using real getLegalActions
    let stepsCompleted = 0;
    while (stepsCompleted < 16) {
      const live = host.getLatestState()!.state;
      if (live.outcome.status !== 'ongoing') break;

      const activeInv = live.investigators[live.activePlayerIndex]!;
      const topPrompt = live.pendingPromptQueue[0];
      const ownerId =
        topPrompt && 'investigatorId' in topPrompt
          ? topPrompt.investigatorId
          : topPrompt && topPrompt.kind === 'atlach_nacha_choice'
            ? topPrompt.pendingInvestigatorIds[0]!
            : topPrompt && topPrompt.kind === 'bowdoin_folio_order'
              ? topPrompt.actorId
              : activeInv.id;

      const legal = getLegalActions(live, ownerId);
      const fallbackLegal = legal.length > 0 ? legal : getLegalActions(live);
      expect(fallbackLegal.length).toBeGreaterThan(0);

      // Prefer a non-relic movement or phase-advance action so we exercise full turn cycles
      const chosen =
        fallbackLegal.find((l) => l.category === 'resolve_prompt') ??
        fallbackLegal.find((l) => l.category === 'advance_phase') ??
        fallbackLegal.find((l) => l.category === 'walk') ??
        fallbackLegal[0]!;

      const isHostTurn = ownerId === 'investigator';
      const sender = isHostTurn ? host : guest;
      const result = await sender.sendAction(chosen.action);
      expect(result.ok).toBe(true);

      const postHost = host.getLatestState()!.state;
      const postGuest = guest.getLatestState()!.state;
      assertInvariants(postHost);
      expect(postGuest).toEqual(postHost);
      stepsCompleted += 1;
    }

    expect(stepsCompleted).toBeGreaterThanOrEqual(8);
    expect(hostEventSeqs).toEqual(guestEventSeqs);
    expect(hostEventSeqs.length).toBeGreaterThan(stepsCompleted);

    // Verify Guest mirrored snapshot passes integrity check and supports Host Takeover on live engine state
    const mirrored = loadMirroredSnapshot('MONHEG-1926', guestStorage);
    expect(mirrored).not.toBeNull();
    const seqBeforeCrash = host.getLatestState()!.stateSeq;
    expect(mirrored!.stateSeq).toBe(seqBeforeCrash);

    host.dispose();
    guest.dispose();

    const resumedHost = new MockHostTransport({
      bus,
      roomCode: 'LUBEC-4096',
      playerId: 'live_guest',
      playerName: 'Clara',
      engine: liveEngineAdapter,
      storage: guestStorage,
    });
    expect(resumedHost.restoreFromBundle(mirrored!).ok).toBe(true);
    assertInvariants(resumedHost.getLatestState()!.state);
    expect(resumedHost.getLatestState()!.stateSeq).toBe(seqBeforeCrash);

    hostPlayback.dispose();
    guestPlayback.dispose();
    resumedHost.dispose();
  });
});
