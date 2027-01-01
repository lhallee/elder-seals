import { describe, expect, it } from 'vitest';
import { assertInvariants, getLegalActions } from '../../src/engine';
import type { GameState, InvestigatorId } from '../../src/engine/types';
import {
  canPlayerControlInvestigator,
  isSeatOpenForClaim,
  liveEngineAdapter,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseNetMessage,
  PROTOCOL_VERSION,
  serializeNetMessage,
  SPECTATOR_ACTION_DENIED,
  type NetMessage,
} from '../../src/net';

async function advanceTurnToInvestigator(
  host: MockHostTransport,
  actorByInvestigator: Map<InvestigatorId, MockHostTransport | MockGuestTransport>,
  targetId: InvestigatorId,
): Promise<GameState> {
  for (let guard = 0; guard < 24; guard += 1) {
    const state = host.getLatestState()!.state;
    const active = state.investigators[state.activePlayerIndex]!;
    if (active.id === targetId && state.turnPhase === 'actions' && state.pendingPromptQueue.length === 0) {
      return state;
    }
    const actor = actorByInvestigator.get(active.id) ?? host;
    const legal = getLegalActions(state, active.id);
    const chosen =
      state.turnPhase === 'actions'
        ? legal.find((l) => l.action.type === 'end_actions') ?? legal[0]!
        : legal[0]!;
    const res = await actor.sendAction(chosen.action);
    expect(res.ok).toBe(true);
  }
  throw new Error(`Failed to reach turn for ${targetId}`);
}

describe('Mid-Game Seat Handoff, Proxy Play & Switching', () => {
  it('serializes and validates CLAIM_SEAT, STEP_AWAY, PROXY_SEAT, and HOST_SEAT_CONTROL messages', () => {
    const validMessages: NetMessage[] = [
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'CLAIM_SEAT_REQUEST',
        playerId: 'spec_maya',
        investigatorId: 'physician',
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'STEP_AWAY_REQUEST',
        playerId: 'p_bob',
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'PROXY_SEAT_REQUEST',
        playerId: 'p_bob',
        investigatorId: 'esotericist',
        enable: true,
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'HOST_SEAT_CONTROL_REQUEST',
        playerId: 'p_host',
        investigatorId: 'esotericist',
        mode: 'release_seat',
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'HOST_SEAT_CONTROL_REQUEST',
        playerId: 'p_host',
        investigatorId: 'esotericist',
        mode: 'toggle_proxy',
      },
    ];

    for (const msg of validMessages) {
      expect(parseNetMessage(serializeNetMessage(msg))).toEqual(msg);
    }

    expect(
      parseNetMessage({
        protocolVersion: PROTOCOL_VERSION,
        type: 'CLAIM_SEAT_REQUEST',
        playerId: 'p1',
        investigatorId: 'not_a_real_investigator',
      }),
    ).toBeNull();
    expect(
      parseNetMessage({
        protocolVersion: PROTOCOL_VERSION,
        type: 'PROXY_SEAT_REQUEST',
        playerId: 'p1',
        investigatorId: 'esotericist',
        enable: 'yes',
      }),
    ).toBeNull();
    expect(
      parseNetMessage({
        protocolVersion: PROTOCOL_VERSION,
        type: 'HOST_SEAT_CONTROL_REQUEST',
        playerId: 'p1',
        investigatorId: 'esotericist',
        mode: 'kick_forever',
      }),
    ).toBeNull();
  });

  it('(a) lets a seated player step away into Spectator and lets another Spectator claim the seat and play that turn', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-8101',
      playerId: 'p_alice',
      playerName: 'Alice',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-8101',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const charlie = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-8101',
      playerId: 'p_charlie',
      playerName: 'Charlie',
    });
    const maya = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-8101',
      playerId: 'p_maya',
      playerName: 'Maya',
      asSpectator: true,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    charlie.updateLocalPlayer({ selectedInvestigatorId: 'esotericist', ready: true });
    expect(host.startGame({ seed: 8101 }).ok).toBe(true);

    const actors = new Map<InvestigatorId, MockHostTransport | MockGuestTransport>([
      ['investigator', host],
      ['physician', bob],
      ['esotericist', charlie],
    ]);

    // Advance turn to Bob (physician)
    const bobTurnState = await advanceTurnToInvestigator(host, actors, 'physician');
    expect(bobTurnState.investigators[bobTurnState.activePlayerIndex]!.id).toBe('physician');

    // Bob gracefully steps away to Spectator mid-game
    bob.stepAwayToSpectate();

    const lobbyAfterStepAway = host.getLobby();
    expect(bob.getConnectionInfo().role).toBe('spectator');
    expect(lobbyAfterStepAway.spectators?.some((s) => s.playerId === 'p_bob')).toBe(true);
    const physicianSeat = lobbyAfterStepAway.players.find((p) =>
      p.assignedInvestigatorIds.includes('physician'),
    )!;
    expect(physicianSeat.connectionStatus).toBe('offline');
    expect(physicianSeat.openForClaim).toBe(true);
    expect(physicianSeat.lastOwnerPlayerId).toBe('p_bob');
    expect(isSeatOpenForClaim(physicianSeat)).toBe(true);
    expect(canPlayerControlInvestigator(lobbyAfterStepAway, 'p_bob', 'physician')).toBe(false);

    // Bob (now spectating) cannot execute actions on physician's turn
    const walkAction = getLegalActions(bobTurnState, 'physician').find(
      (a) => a.category === 'walk',
    )!.action;
    const bobBlocked = await bob.sendAction(walkAction);
    expect(bobBlocked.ok).toBe(false);
    if (!bobBlocked.ok) {
      expect(bobBlocked.code).toBe('unauthorized_player');
      expect(bobBlocked.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    // Spectator Maya claims the open physician seat
    maya.claimSeat('physician');

    const lobbyAfterClaim = host.getLobby();
    expect(maya.getConnectionInfo().role).toBe('player');
    expect(lobbyAfterClaim.spectators?.some((s) => s.playerId === 'p_maya')).toBe(false);
    const claimedSeat = lobbyAfterClaim.players.find((p) =>
      p.assignedInvestigatorIds.includes('physician'),
    )!;
    expect(claimedSeat.playerId).toBe('p_maya');
    expect(claimedSeat.name).toBe('Maya');
    expect(claimedSeat.connectionStatus).toBe('connected');
    expect(claimedSeat.openForClaim).toBe(false);
    expect(claimedSeat.proxyByPlayerId).toBeNull();
    expect(canPlayerControlInvestigator(lobbyAfterClaim, 'p_maya', 'physician')).toBe(true);
    expect(canPlayerControlInvestigator(lobbyAfterClaim, 'p_alice', 'physician')).toBe(false);

    // Maya legally executes physician's walk action and can even undo it!
    const seqBefore = host.getLatestState()!.stateSeq;
    const mayaWalk = await maya.sendAction(walkAction);
    expect(mayaWalk.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(maya.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(bob.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    assertInvariants(host.getLatestState()!.state);

    const mayaUndo = await maya.sendUndo();
    expect(mayaUndo.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore + 2);
    assertInvariants(host.getLatestState()!.state);

    maya.dispose();
    charlie.dispose();
    bob.dispose();
    host.dispose();
  });

  it('(b) lets a seated player switch directly into another open seat while releasing their previous seat', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-8202',
      playerId: 'p_alice',
      playerName: 'Alice',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-8202',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const charlie = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-8202',
      playerId: 'p_charlie',
      playerName: 'Charlie',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    charlie.updateLocalPlayer({ selectedInvestigatorId: 'esotericist', ready: true });
    expect(host.startGame({ seed: 8202 }).ok).toBe(true);

    // Charlie steps away, opening the esotericist seat
    charlie.stepAwayToSpectate();
    expect(charlie.getConnectionInfo().role).toBe('spectator');

    // Seated Bob switches into Charlie's open esotericist seat
    bob.claimSeat('esotericist');

    const lobby = host.getLobby();
    const esotericistSeat = lobby.players.find((p) =>
      p.assignedInvestigatorIds.includes('esotericist'),
    )!;
    const physicianSeat = lobby.players.find((p) =>
      p.assignedInvestigatorIds.includes('physician'),
    )!;

    expect(esotericistSeat.playerId).toBe('p_bob');
    expect(esotericistSeat.connectionStatus).toBe('connected');
    expect(esotericistSeat.openForClaim).toBe(false);
    expect(bob.getConnectionInfo().role).toBe('player');

    // Bob's old physician seat is now open for anyone else to claim
    expect(physicianSeat.playerId).not.toBe('p_bob');
    expect(physicianSeat.connectionStatus).toBe('offline');
    expect(physicianSeat.openForClaim).toBe(true);
    expect(physicianSeat.lastOwnerPlayerId).toBe('p_bob');
    expect(isSeatOpenForClaim(physicianSeat)).toBe(true);

    expect(canPlayerControlInvestigator(lobby, 'p_bob', 'esotericist')).toBe(true);
    expect(canPlayerControlInvestigator(lobby, 'p_bob', 'physician')).toBe(false);

    // Charlie (spectating) can step right into Bob's vacated physician seat!
    charlie.claimSeat('physician');
    const lobbyAfterSwap = host.getLobby();
    expect(canPlayerControlInvestigator(lobbyAfterSwap, 'p_charlie', 'physician')).toBe(true);
    expect(canPlayerControlInvestigator(lobbyAfterSwap, 'p_bob', 'esotericist')).toBe(true);

    // Advance to esotericist's turn and confirm Bob legally plays esotericist
    const actors = new Map<InvestigatorId, MockHostTransport | MockGuestTransport>([
      ['investigator', host],
      ['physician', charlie],
      ['esotericist', bob],
    ]);
    const detState = await advanceTurnToInvestigator(host, actors, 'esotericist');
    const detWalk = getLegalActions(detState, 'esotericist').find((a) => a.category === 'walk')!.action;
    expect((await bob.sendAction(detWalk)).ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    charlie.dispose();
    bob.dispose();
    host.dispose();
  });

  it('(c) lets a non-host seated player proxy an offline player turn and auto-clears proxy when that player rejoins', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'LUBEC-8303',
      playerId: 'p_alice',
      playerName: 'Alice',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'LUBEC-8303',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const charlie = new MockGuestTransport({
      bus,
      roomCode: 'LUBEC-8303',
      playerId: 'p_charlie',
      playerName: 'Charlie',
    });
    const watcher = new MockGuestTransport({
      bus,
      roomCode: 'LUBEC-8303',
      playerId: 'p_watcher',
      playerName: 'Watcher',
      asSpectator: true,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    charlie.updateLocalPlayer({ selectedInvestigatorId: 'esotericist', ready: true });
    expect(host.startGame({ seed: 8303 }).ok).toBe(true);

    const actors = new Map<InvestigatorId, MockHostTransport | MockGuestTransport>([
      ['investigator', host],
      ['physician', bob],
      ['esotericist', charlie],
    ]);

    const detTurnState = await advanceTurnToInvestigator(host, actors, 'esotericist');

    // Non-host Bob cannot proxy Charlie while Charlie is still actively connected
    const bobErrors: string[] = [];
    bob.subscribe('error', (e) => bobErrors.push(e.code));
    bob.toggleProxySeat('esotericist', true);
    expect(bobErrors).toContain('seat_active');

    // Charlie drops offline
    charlie.dispose();
    const lobbyOffline = host.getLobby();
    const offlineSeat = lobbyOffline.players.find((p) =>
      p.assignedInvestigatorIds.includes('esotericist'),
    )!;
    expect(offlineSeat.connectionStatus).toBe('offline');

    // Regular spectator cannot proxy an offline seat (must claim directly)
    const watcherErrors: string[] = [];
    watcher.subscribe('error', (e) => watcherErrors.push(e.code));
    watcher.toggleProxySeat('esotericist', true);
    expect(watcherErrors).toContain('spectator_cannot_proxy');

    // Before enabling proxy, Bob cannot act on Charlie's turn
    const detWalk = getLegalActions(detTurnState, 'esotericist').find(
      (a) => a.category === 'walk',
    )!.action;
    const preProxyAttempt = await bob.sendAction(detWalk);
    expect(preProxyAttempt.ok).toBe(false);

    // Non-host Bob toggles proxy ON for offline Charlie's esotericist seat
    bob.toggleProxySeat('esotericist');
    const lobbyProxied = host.getLobby();
    const proxiedSeat = lobbyProxied.players.find((p) =>
      p.assignedInvestigatorIds.includes('esotericist'),
    )!;
    expect(proxiedSeat.proxyByPlayerId).toBe('p_bob');
    expect(canPlayerControlInvestigator(lobbyProxied, 'p_bob', 'esotericist')).toBe(true);
    expect(canPlayerControlInvestigator(lobbyProxied, 'p_bob', 'physician')).toBe(true);
    // Explicit proxy by Bob takes precedence over Host's passive offline fallback
    expect(canPlayerControlInvestigator(lobbyProxied, 'p_alice', 'esotericist')).toBe(false);

    // Bob legally plays Charlie's turn and can also undo while proxying!
    const bobProxyMove = await bob.sendAction(detWalk);
    expect(bobProxyMove.ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    const bobProxyUndo = await bob.sendUndo();
    expect(bobProxyUndo.ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    // Charlie rejoins the room with the same playerId -> automatically reclaims seat & clears proxy!
    const charlieRejoined = new MockGuestTransport({
      bus,
      roomCode: 'LUBEC-8303',
      playerId: 'p_charlie',
      playerName: 'Charlie',
      peerId: 'mock_peer_charlie_rejoined',
    });

    const lobbyRejoined = host.getLobby();
    const reclaimedSeat = lobbyRejoined.players.find((p) =>
      p.assignedInvestigatorIds.includes('esotericist'),
    )!;
    expect(reclaimedSeat.playerId).toBe('p_charlie');
    expect(reclaimedSeat.connectionStatus).toBe('connected');
    expect(reclaimedSeat.proxyByPlayerId).toBeNull();
    expect(reclaimedSeat.openForClaim).toBe(false);
    expect(canPlayerControlInvestigator(lobbyRejoined, 'p_bob', 'esotericist')).toBe(false);
    expect(canPlayerControlInvestigator(lobbyRejoined, 'p_charlie', 'esotericist')).toBe(true);

    // Bob is immediately blocked from acting for esotericist; Charlie acts cleanly!
    const bobPostRejoin = await bob.sendAction(detWalk);
    expect(bobPostRejoin.ok).toBe(false);
    if (!bobPostRejoin.ok) {
      expect(bobPostRejoin.code).toBe('unauthorized_player');
    }

    const charlieMove = await charlieRejoined.sendAction(detWalk);
    expect(charlieMove.ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    charlieRejoined.dispose();
    watcher.dispose();
    bob.dispose();
    host.dispose();
  });

  it('(d) lets Host proxy or release an AFK connected seat so a friend immediately steps in, while blocking non-hosts', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'PEMAQUID-8404',
      playerId: 'p_alice',
      playerName: 'Alice',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'PEMAQUID-8404',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const afkCharlie = new MockGuestTransport({
      bus,
      roomCode: 'PEMAQUID-8404',
      playerId: 'p_charlie',
      playerName: 'Charlie',
    });
    const friendSam = new MockGuestTransport({
      bus,
      roomCode: 'PEMAQUID-8404',
      playerId: 'p_sam',
      playerName: 'Sam',
      asSpectator: true,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    afkCharlie.updateLocalPlayer({ selectedInvestigatorId: 'esotericist', ready: true });
    expect(host.startGame({ seed: 8404 }).ok).toBe(true);

    const actors = new Map<InvestigatorId, MockHostTransport | MockGuestTransport>([
      ['investigator', host],
      ['physician', bob],
      ['esotericist', afkCharlie],
    ]);
    const detTurnState = await advanceTurnToInvestigator(host, actors, 'esotericist');

    // Non-host Bob cannot use Host's releaseAfkSeat control
    const bobErrors: string[] = [];
    bob.subscribe('error', (e) => bobErrors.push(e.code));
    bob.releaseAfkSeat('esotericist');
    expect(bobErrors).toContain('host_only');
    expect(afkCharlie.getConnectionInfo().role).toBe('player');

    // Host CAN temporarily toggle proxy ON for a connected-but-AFK player's seat
    host.toggleProxySeat('esotericist');
    expect(
      host.getLobby().players.find((p) => p.assignedInvestigatorIds.includes('esotericist'))
        ?.proxyByPlayerId,
    ).toBe('p_alice');
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_alice', 'esotericist')).toBe(true);

    const walk1 = getLegalActions(detTurnState, 'esotericist').find((a) => a.category === 'walk')!.action;
    expect((await host.sendAction(walk1)).ok).toBe(true);

    // Host toggles proxy back OFF
    host.toggleProxySeat('esotericist');
    expect(
      host.getLobby().players.find((p) => p.assignedInvestigatorIds.includes('esotericist'))
        ?.proxyByPlayerId,
    ).toBeNull();
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_alice', 'esotericist')).toBe(false);

    // Host releases AFK Charlie's seat -> Charlie moves cleanly to Spectator & seat opens
    host.releaseAfkSeat('esotericist');
    const lobbyReleased = host.getLobby();
    expect(afkCharlie.getConnectionInfo().role).toBe('spectator');
    expect(lobbyReleased.spectators?.some((s) => s.playerId === 'p_charlie')).toBe(true);
    const releasedSeat = lobbyReleased.players.find((p) =>
      p.assignedInvestigatorIds.includes('esotericist'),
    )!;
    expect(releasedSeat.openForClaim).toBe(true);
    expect(releasedSeat.connectionStatus).toBe('offline');
    expect(releasedSeat.lastOwnerPlayerId).toBe('p_charlie');

    // Released AFK player can no longer act
    const stateAfterWalk1 = host.getLatestState()!.state;
    const walk2 = getLegalActions(stateAfterWalk1, 'esotericist').find(
      (a) => a.category === 'walk',
    )!.action;
    const afkBlocked = await afkCharlie.sendAction(walk2);
    expect(afkBlocked.ok).toBe(false);
    if (!afkBlocked.ok) {
      expect(afkBlocked.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    // Friend Sam (waiting in Spectators) immediately claims the released seat and plays!
    friendSam.claimSeat('esotericist');
    expect(friendSam.getConnectionInfo().role).toBe('player');
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_sam', 'esotericist')).toBe(true);
    expect((await friendSam.sendAction(walk2)).ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    friendSam.dispose();
    afkCharlie.dispose();
    bob.dispose();
    host.dispose();
  });

  it('lets Host step away cleanly to Spectator without retaining passive control over their vacated seat until reclaiming or proxying', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'MONHEGAN-8505',
      playerId: 'p_host',
      playerName: 'Host',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'MONHEGAN-8505',
      playerId: 'p_guest',
      playerName: 'Guest',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 8505 }).ok).toBe(true);

    // Host steps away to Spectate
    host.stepAwayToSpectate();
    expect(host.getConnectionInfo().role).toBe('spectator');
    expect(host.getLobby().spectators?.some((s) => s.playerId === 'p_host')).toBe(true);
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_host', 'investigator')).toBe(false);

    // Host cannot passively submit actions while spectating without explicitly proxying or reclaiming
    const walk = getLegalActions(host.getLatestState()!.state, 'investigator').find(
      (a) => a.category === 'walk',
    )!.action;
    const blocked = await host.sendAction(walk);
    expect(blocked.ok).toBe(false);
    if (!blocked.ok) {
      expect(blocked.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    // Host can explicitly reclaim their seat and resume playing immediately
    host.claimSeat('investigator');
    expect(host.getConnectionInfo().role).toBe('player');
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_host', 'investigator')).toBe(true);
    expect((await host.sendAction(walk)).ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    guest.dispose();
    host.dispose();
  });
});
