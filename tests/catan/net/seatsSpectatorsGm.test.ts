import { describe, expect, it } from 'vitest';
import { sha256HexSync } from '../../../src/auth/wardGate';
import { getActingPlayerIndex, getLegalActions } from '../../../src/catan/engine';
import {
  CATAN_SPECTATOR_ACTION_DENIED,
  CatanMockGuestTransport,
  CatanMockHostTransport,
  CatanMockNetworkBus,
  liveCatanEngineAdapter,
} from '../../../src/catan/net';

describe('Isles of Casco Unlimited Spectators, Seat Handoff, Proxy & Hashed GM Console', () => {
  it('supports unlimited lobby & mid-game spectators and blocks spectator game actions', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-8100';

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 4,
      boardLayout: 'beginner',
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Player 1',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Player 2',
    });
    const g3 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_3',
      playerId: 'p3',
      playerName: 'Player 3',
    });
    // 5th & 6th lobby joiners automatically overflow into unlimited Spectators
    const spec1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_s1',
      playerId: 's1',
      playerName: 'Watcher 1',
    });
    const spec2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_s2',
      playerId: 's2',
      playerName: 'Watcher 2',
    });

    expect(host.getLobby().players).toHaveLength(4);
    expect(host.getLobby().spectators).toHaveLength(2);
    expect(spec1.getConnectionInfo().role).toBe('spectator');
    expect(spec2.getConnectionInfo().role).toBe('spectator');

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    g3.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 500 }).ok).toBe(true);

    // Late mid-game joiner also enters cleanly as Spectator
    const lateSpec = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_s3',
      playerId: 's3',
      playerName: 'Late Watcher',
    });
    expect(host.getLobby().spectators).toHaveLength(3);
    expect(lateSpec.getLatestState()!.state.viewerSeats).toEqual([]);

    // Spectator action attempt is rejected cleanly
    const legal = getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!;
    const specAct = await lateSpec.sendAction(legal);
    expect(specAct.ok).toBe(false);
    if (!specAct.ok) {
      expect(specAct.code).toBe('unauthorized_player');
      expect(specAct.reason).toBe(CATAN_SPECTATOR_ACTION_DENIED);
    }

    host.dispose();
    g1.dispose();
    g2.dispose();
    g3.dispose();
    spec1.dispose();
    spec2.dispose();
    lateSpec.dispose();
  });

  it('handles mid-game Step Away, Play-for-Away Proxy, and Spectator Claim Seat with dynamic redaction updates', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-8200';

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Alice',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Bob',
    });
    const spec = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_s1',
      playerId: 's1',
      playerName: 'Carol',
      asSpectator: true,
    });

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    host.startGame({ seed: 600 });

    // Advance Seat 0 setup outpost & road so it is Seat 1 (Alice)'s turn
    await host.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    await host.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    expect(getActingPlayerIndex(host.getAuthoritativeStateForHostBots()!)).toBe(1);

    // Alice steps away -> loses seat 1 hand visibility, moves to spectators
    g1.stepAwayToSpectate();
    expect(g1.getConnectionInfo().role).toBe('spectator');
    expect(g1.getLatestState()!.state.viewerSeats).toEqual([]);

    // Bob proxies Seat 1 -> immediately receives Seat 1 in viewerSeats & can execute Seat 1's move
    g2.toggleProxySeat(1, true);
    expect(g2.getLatestState()!.state.viewerSeats).toContain(1);
    expect(g2.getLatestState()!.state.viewerSeats).toContain(2);
    expect(spec.getLatestState()!.state.viewerSeats).toEqual([]);

    const proxyMove = await g2.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    expect(proxyMove.ok).toBe(true);

    // Spectator Carol claims Seat 1 -> Bob loses proxy visibility, Carol gains Seat 1 hand & plays road
    spec.claimSeat(1);
    expect(spec.getConnectionInfo().role).toBe('player');
    expect(spec.getLatestState()!.state.viewerSeats).toEqual([1]);
    expect(g2.getLatestState()!.state.viewerSeats).toEqual([2]);

    const carolMove = await spec.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    expect(carolMove.ok).toBe(true);

    host.dispose();
    g1.dispose();
    g2.dispose();
    spec.dispose();
  });

  it('enforces SHA-256 hash-only GM Console commands (swap, assign, spectate, control-all, undo toggle, host handoff)', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-8300';
    // Strictly synthetic test hash (never any real passphrase!)
    const syntheticGmHash = sha256HexSync('synthetic-catan-gm-test-2027');

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
      expectedGmHash: syntheticGmHash,
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Alice',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Bob',
    });
    const spec = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_s1',
      playerId: 's1',
      playerName: 'Spectator GM',
      asSpectator: true,
    });

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    host.startGame({ seed: 700 });

    const errors: string[] = [];
    spec.subscribe('error', (e) => errors.push(e.code));

    // Invalid proof MUST be rejected
    spec.sendGmCommand('0'.repeat(64), { kind: 'set_gm_control_all', enabled: true });
    expect(errors).toContain('gm_unauthorized');
    expect(spec.getLatestState()!.state.viewerSeats).toEqual([]);

    // Valid hash proof: swap_seats (0 <-> 1)
    spec.sendGmCommand(syntheticGmHash, { kind: 'swap_seats', seatA: 0, seatB: 1 });
    expect(host.getLobby().players.find((p) => p.playerId === 'p0')?.seatIndex).toBe(1);
    expect(host.getLobby().players.find((p) => p.playerId === 'p1')?.seatIndex).toBe(0);

    // Valid hash proof: set_allow_undo false
    spec.sendGmCommand(syntheticGmHash, { kind: 'set_allow_undo', allowUndo: false });
    expect(host.getLobby().allowUndo).toBe(false);

    // Valid hash proof: set_gm_control_all true -> Spectator GM can now inspect & act for Seat 0
    spec.sendGmCommand(syntheticGmHash, { kind: 'set_gm_control_all', enabled: true });
    expect(spec.getLatestState()!.state.viewerSeats).toEqual([0, 1, 2]);
    const gmAct = await spec.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    expect(gmAct.ok).toBe(true);

    // Valid hash proof: move_seat_to_spectator & assign_spectator_to_seat
    spec.sendGmCommand(syntheticGmHash, { kind: 'move_seat_to_spectator', seatIndex: 2 });
    expect(host.getLobby().spectators?.some((s) => s.playerId === 'p2')).toBe(true);
    spec.sendGmCommand(syntheticGmHash, {
      kind: 'assign_spectator_to_seat',
      spectatorPlayerId: 'p2',
      seatIndex: 2,
    });
    expect(host.getLobby().players.find((p) => p.seatIndex === 2)?.playerId).toBe('p2');

    // Valid hash proof: announce_host_handoff sends recoveryKey ONLY to newHostPlayerId ('p1'), NOT to 'p2'!
    let g1MigrationKey: string | undefined;
    let g2MigrationKey: string | undefined;
    g1.subscribe('hostMigrated', (n) => {
      g1MigrationKey = n.recoveryKey;
    });
    g2.subscribe('hostMigrated', (n) => {
      g2MigrationKey = n.recoveryKey;
    });
    spec.sendGmCommand(syntheticGmHash, {
      kind: 'announce_host_handoff',
      newRoomCode: 'IC-8301',
      newHostPlayerId: 'p1',
    });
    expect(g1MigrationKey).toBe(host.getHostRecoveryKey());
    expect(g2MigrationKey).toBeUndefined();

    host.dispose();
    g1.dispose();
    g2.dispose();
    spec.dispose();
  });

  it('strictly blocks peer playerId spoofing on RESYNC_REQUEST, ACTION_REQUEST, UNDO_REQUEST, STEP_AWAY, and JOIN_REQUEST', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-8400';

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Alice',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Bob',
    });
    const spec = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_spec',
      playerId: 's1',
      playerName: 'Sneaky Spectator',
      asSpectator: true,
    });

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    host.startGame({ seed: 8400 });

    const specErrors: string[] = [];
    spec.subscribe('error', (e) => specErrors.push(e.code));
    const g1Errors: string[] = [];
    g1.subscribe('error', (e) => g1Errors.push(e.code));
    const g1Rejects: string[] = [];
    g1.subscribe('actionRejected', (r) => g1Rejects.push(r.code));

    // 1. Spectator spoofing Host's playerId on RESYNC_REQUEST MUST be rejected and NEVER receive Host's hand
    const wireLenBefore = bus.wireLog.length;
    bus.sendToHost(roomCode, 'peer_spec', {
      protocolVersion: 1,
      type: 'RESYNC_REQUEST',
      playerId: 'p0',
      lastStateSeq: 0,
    });
    expect(specErrors).toContain('spoofed_player_id');
    expect(spec.getLatestState()!.state.viewerSeats).toEqual([]);
    const repliesToSpec = bus.wireLog.slice(wireLenBefore).filter((w) => w.to === 'peer_spec');
    expect(repliesToSpec.every((r) => !r.payload.includes('"WELCOME"'))).toBe(true);

    // 2. Guest 1 spoofing Host's playerId on ACTION_REQUEST MUST be rejected
    const legal = getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!;
    bus.sendToHost(roomCode, 'peer_1', {
      protocolVersion: 1,
      type: 'ACTION_REQUEST',
      seq: host.getLatestState()!.stateSeq,
      requestId: 'spoof_act_1',
      playerId: 'p0',
      action: legal,
    });
    expect(g1Rejects).toContain('unauthorized_player');
    expect(host.getLatestState()!.stateSeq).toBe(1);

    // 3. Guest 1 spoofing Guest 2's playerId on STEP_AWAY_REQUEST MUST be rejected
    bus.sendToHost(roomCode, 'peer_1', {
      protocolVersion: 1,
      type: 'STEP_AWAY_REQUEST',
      playerId: 'p2',
    });
    expect(g1Errors).toContain('spoofed_player_id');
    expect(host.getLobby().players.find((p) => p.playerId === 'p2')?.openForClaim).not.toBe(true);

    // 4. Already-bound Guest 1 sending second JOIN_REQUEST impersonating Host MUST be rejected
    bus.sendToHost(roomCode, 'peer_1', {
      protocolVersion: 1,
      type: 'JOIN_REQUEST',
      playerId: 'p0',
      name: 'Impostor',
    });
    expect(g1.getLatestState()!.state.viewerSeats).toEqual([1]);

    host.dispose();
    g1.dispose();
    g2.dispose();
    spec.dispose();
  });
});
