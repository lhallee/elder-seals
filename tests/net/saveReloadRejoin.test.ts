import { describe, expect, it } from 'vitest';
import { assertInvariants, getLegalActions } from '../../src/engine';
import {
  createSavedGameBundle,
  HostAuthority,
  liveEngineAdapter,
  loadMirroredSnapshot,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseSavedGameBundle,
  PROTOCOL_VERSION,
  serializeSavedGameBundle,
} from '../../src/net';
import { MemoryStorage } from './testHelpers';

describe('Save -> Reload -> Online Rejoin Resilience', () => {
  it('rebinds a reloaded Guest with a brand-new peerId to their exact seated investigator (never demoted to Spectator) even if stale old socket closes late', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-7171',
      playerId: 'plr_host',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
    });
    const guestBeforeReload = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-7171',
      playerId: 'plr_logan',
      playerName: 'Logan',
      peerId: 'peer_logan_old',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guestBeforeReload.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 1926 }).ok).toBe(true);

    // Advance turn so it is Logan's turn (activePlayerIndex === 1)
    const walk1 = getLegalActions(host.getLatestState()!.state, 'investigator').find(
      (a) => a.category === 'walk',
    )!;
    expect((await host.sendAction(walk1.action)).ok).toBe(true);

    // Simulate Logan's phone refreshing: brand-new peerId, same persisted playerId from localStorage
    const guestAfterReload = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-7171',
      playerId: 'plr_logan',
      playerName: 'Logan',
      peerId: 'peer_logan_new',
    });

    expect(guestAfterReload.getConnectionInfo().role).toBe('player');
    expect(host.getLobby().spectators).toHaveLength(0);
    expect(host.getLobby().players).toHaveLength(2);
    const loganSeat = host.getLobby().players.find((p) => p.playerId === 'plr_logan');
    expect(loganSeat?.assignedInvestigatorIds).toEqual(['physician']);
    expect(loganSeat?.peerId).toBe('peer_logan_new');
    expect(loganSeat?.connectionStatus).toBe('connected');
    expect(guestAfterReload.getLatestState()?.stateSeq).toBe(host.getLatestState()!.stateSeq);

    // Also verify HostAuthority.markPeerDisconnected ignores a late-closing stale peer_old
    const auth = new HostAuthority({
      roomCode: 'CASCO-7172',
      mode: 'online_host',
      hostPlayerId: 'h',
      hostName: 'Sarah',
      engine: liveEngineAdapter,
    });
    auth.handleJoin('peer_old', {
      protocolVersion: PROTOCOL_VERSION,
      type: 'JOIN_REQUEST',
      playerId: 'plr_logan',
      name: 'Logan',
    });
    auth.handleLobbyUpdate({
      protocolVersion: PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: 'plr_logan',
      ready: true,
    });
    expect(auth.startGame('h', { seed: 42 }).ok).toBe(true);

    // Reload reconnects on peer_new BEFORE peer_old closes
    const rejoin = auth.handleJoin('peer_new', {
      protocolVersion: PROTOCOL_VERSION,
      type: 'JOIN_REQUEST',
      playerId: 'plr_logan',
      name: 'Logan',
    });
    expect(rejoin.ok).toBe(true);
    if (rejoin.ok) {
      expect(rejoin.welcome.role).toBe('player');
    }

    // Late close on peer_old MUST NOT mark peer_new as reconnecting!
    expect(auth.markPeerDisconnected('peer_old')).toBeNull();
    expect(auth.getLobby().players[1]?.connectionStatus).toBe('connected');
    expect(auth.getLobby().players[1]?.peerId).toBe('peer_new');

    // Now test fresh browser / incognito reload matching nickname on a 'reconnecting' seat
    auth.markPeerDisconnected('peer_new');
    expect(auth.getLobby().players[1]?.connectionStatus).toBe('reconnecting');
    const incognitoRejoin = auth.handleJoin('peer_incognito', {
      protocolVersion: PROTOCOL_VERSION,
      type: 'JOIN_REQUEST',
      playerId: 'plr_brand_new_id',
      name: 'logan', // case-insensitive match!
    });
    expect(incognitoRejoin.ok).toBe(true);
    if (incognitoRejoin.ok) {
      expect(incognitoRejoin.welcome.role).toBe('player');
    }
    expect(auth.getLobby().players[1]?.playerId).toBe('plr_brand_new_id');
    expect(auth.getLobby().players[1]?.connectionStatus).toBe('connected');
    expect(auth.getSpectators()).toHaveLength(0);

    guestAfterReload.dispose();
    host.dispose();
  });

  it('supports next-day Export JSON Save -> Import into Online Host -> 3 friends reclaim seats -> 5th friend joins as Spectator', async () => {
    const bus = new MockNetworkBus();
    const day1Host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-1111',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const p2 = new MockGuestTransport({ bus, roomCode: 'CASCO-1111', playerId: 'p_logan', playerName: 'Logan' });
    const p3 = new MockGuestTransport({ bus, roomCode: 'CASCO-1111', playerId: 'p_clara', playerName: 'Clara' });
    const p4 = new MockGuestTransport({ bus, roomCode: 'CASCO-1111', playerId: 'p_silas', playerName: 'Silas' });

    day1Host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    p2.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    p3.updateLocalPlayer({ selectedInvestigatorId: 'slayer', ready: true });
    p4.updateLocalPlayer({ selectedInvestigatorId: 'chauffeur', ready: true });

    expect(day1Host.startGame({ seed: 19264 }).ok).toBe(true);

    // Play 1 live move on Day 1
    const move1 = getLegalActions(day1Host.getLatestState()!.state, 'investigator').find(
      (a) => a.category === 'walk',
    )!;
    expect((await day1Host.sendAction(move1.action)).ok).toBe(true);
    const savedStateSeq = day1Host.getLatestState()!.stateSeq;

    // Export JSON save file at end of Day 1
    const exportedJson = serializeSavedGameBundle(
      createSavedGameBundle({
        roomCode: 'CASCO-1111',
        stateSeq: savedStateSeq,
        lobby: day1Host.getLobby(),
        state: day1Host.getLatestState()!.state,
        eventHistory: day1Host.getEventHistory(),
      }),
    );

    p4.dispose();
    p3.dispose();
    p2.dispose();
    day1Host.dispose();

    // --- NEXT DAY: Sarah imports the JSON save into a fresh Online Host room BARHAR-8080 ---
    const parsed = parseSavedGameBundle(exportedJson);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const day2Host = new MockHostTransport({
      bus,
      roomCode: 'BARHAR-8080',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
    });
    expect(day2Host.restoreFromBundle(parsed.bundle).ok).toBe(true);
    expect(day2Host.getLatestState()!.stateSeq).toBe(savedStateSeq);
    expect(day2Host.getLobby().players).toHaveLength(4);
    expect(day2Host.getLobby().players[0]?.connectionStatus).toBe('connected');
    expect(day2Host.getLobby().players[1]?.connectionStatus).toBe('offline');
    expect(day2Host.getLobby().players[2]?.connectionStatus).toBe('offline');
    expect(day2Host.getLobby().players[3]?.connectionStatus).toBe('offline');

    // Friend 1 (Logan): same saved playerId, brand-new peerId -> reclaims physician!
    const day2Logan = new MockGuestTransport({
      bus,
      roomCode: 'BARHAR-8080',
      playerId: 'p_logan',
      playerName: 'Logan',
      peerId: 'day2_logan_peer',
    });
    expect(day2Logan.getConnectionInfo().role).toBe('player');
    expect(
      day2Host.getLobby().players.find((p) => p.playerId === 'p_logan')?.assignedInvestigatorIds,
    ).toEqual(['physician']);

    // Friend 2 (Clara): fresh browser (new playerId), case-insensitive nickname "clara" -> reclaims slayer!
    const day2Clara = new MockGuestTransport({
      bus,
      roomCode: 'BARHAR-8080',
      playerId: 'p_clara_fresh_phone',
      playerName: 'clara',
      peerId: 'day2_clara_peer',
    });
    expect(day2Clara.getConnectionInfo().role).toBe('player');
    expect(
      day2Host.getLobby().players.find((p) => p.playerId === 'p_clara_fresh_phone')
        ?.assignedInvestigatorIds,
    ).toEqual(['slayer']);

    // Friend 3 (Silas): fresh browser (new playerId) AND different nickname -> claims remaining offline chauffeur seat!
    const day2Silas = new MockGuestTransport({
      bus,
      roomCode: 'BARHAR-8080',
      playerId: 'p_silas_new_laptop',
      playerName: 'Silas-Laptop',
      peerId: 'day2_silas_peer',
    });
    expect(day2Silas.getConnectionInfo().role).toBe('player');
    expect(
      day2Host.getLobby().players.find((p) => p.playerId === 'p_silas_new_laptop')
        ?.assignedInvestigatorIds,
    ).toEqual(['chauffeur']);

    // Friend 4 (5th person, Maya): all 4 seats actively connected -> seamlessly joins as Spectator!
    const day2Maya = new MockGuestTransport({
      bus,
      roomCode: 'BARHAR-8080',
      playerId: 'p_maya',
      playerName: 'Maya',
    });
    expect(day2Maya.getConnectionInfo().role).toBe('spectator');
    expect(day2Host.getLobby().spectators).toHaveLength(1);

    // Continue playing seamlessly on Day 2! Finish Sarah's turn -> Logan controls physician!
    expect((await day2Host.sendAction({ type: 'end_actions' })).ok).toBe(true);
    let safety = 0;
    while (day2Host.getLatestState()!.state.activePlayerIndex === 0 && safety < 20) {
      const st = day2Host.getLatestState()!.state;
      if (st.outcome.status !== 'ongoing') break;
      const top = st.pendingPromptQueue[0];
      const ownerId =
        top && 'investigatorId' in top
          ? top.investigatorId
          : top && top.kind === 'atlach_nacha_choice'
            ? top.pendingInvestigatorIds[0]!
            : st.investigators[st.activePlayerIndex]!.id;
      const legal = getLegalActions(st, ownerId);
      const act = (legal.length > 0 ? legal : getLegalActions(st))[0]!;
      const sender =
        ownerId === 'investigator'
          ? day2Host
          : ownerId === 'physician'
            ? day2Logan
            : ownerId === 'slayer'
              ? day2Clara
              : day2Silas;
      expect((await sender.sendAction(act.action)).ok).toBe(true);
      safety += 1;
    }

    // Now it's Logan's turn (physician) and Logan legally acts on Day 2!
    const loganState = day2Logan.getLatestState()!.state;
    if (loganState.outcome.status === 'ongoing' && loganState.activePlayerIndex === 1) {
      const loganWalk = getLegalActions(loganState, 'physician').find((a) => a.category === 'walk')!;
      expect((await day2Logan.sendAction(loganWalk.action)).ok).toBe(true);
      assertInvariants(day2Host.getLatestState()!.state);
      expect(day2Maya.getLatestState()!.state).toEqual(day2Host.getLatestState()!.state);
    }

    day2Maya.dispose();
    day2Silas.dispose();
    day2Clara.dispose();
    day2Logan.dispose();
    day2Host.dispose();
  });

  it('promotes a 3-investigator Solo save into an Online Host room splitting seats cleanly for joining friends', async () => {
    const storage = new MemoryStorage();
    const solo = new LocalGameTransport({
      mode: 'solo',
      playerId: 'plr_logan',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      targetPlayerCount: 3,
      storage,
    });
    solo.setLocalSeats([
      { name: 'Logan', investigatorId: 'investigator' },
      { name: 'Sarah', investigatorId: 'physician' },
      { name: 'Clara', investigatorId: 'slayer' },
    ]);
    expect(solo.startGame({ seed: 303 }).ok).toBe(true);
    const saved = loadMirroredSnapshot(undefined, storage)!;
    solo.dispose();

    // Import Solo save into Online Host room -> splits into 1 Host seat + 2 offline seats!
    const bus = new MockNetworkBus();
    const onlineHost = new MockHostTransport({
      bus,
      roomCode: 'MONHEG-3030',
      playerId: 'plr_logan',
      playerName: 'Logan',
      engine: liveEngineAdapter,
    });
    expect(onlineHost.restoreFromBundle(saved).ok).toBe(true);
    expect(onlineHost.getLobby().players).toHaveLength(3);
    expect(onlineHost.getLobby().players[0]?.assignedInvestigatorIds).toEqual(['investigator']);
    expect(onlineHost.getLobby().players[1]?.connectionStatus).toBe('offline');
    expect(onlineHost.getLobby().players[2]?.connectionStatus).toBe('offline');

    // Friends join and automatically claim physician and slayer!
    const friend1 = new MockGuestTransport({
      bus,
      roomCode: 'MONHEG-3030',
      playerId: 'plr_sarah',
      playerName: 'Sarah',
    });
    const friend2 = new MockGuestTransport({
      bus,
      roomCode: 'MONHEG-3030',
      playerId: 'plr_clara',
      playerName: 'Clara',
    });
    expect(friend1.getConnectionInfo().role).toBe('player');
    expect(friend2.getConnectionInfo().role).toBe('player');
    expect(
      onlineHost.getLobby().players.find((p) => p.playerId === 'plr_sarah')?.assignedInvestigatorIds,
    ).toEqual(['physician']);
    expect(
      onlineHost.getLobby().players.find((p) => p.playerId === 'plr_clara')?.assignedInvestigatorIds,
    ).toEqual(['slayer']);

    friend2.dispose();
    friend1.dispose();
    onlineHost.dispose();
  });
});
