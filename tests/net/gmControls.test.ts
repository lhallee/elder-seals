import { describe, expect, it } from 'vitest';
import {
  DEFAULT_GM_PASSPHRASE_HASH,
  getExpectedGmHash,
  getGmStatus,
  getStoredGmHashProof,
  GM_STORAGE_KEY,
  isGmUnlocked,
  lockGmMode,
  sha256HexSync,
  unlockGmMode,
  verifyGmHashProof,
  verifyGmPassphrase,
  verifyGmPassphraseSync,
} from '../../src/auth/wardGate';
import { assertInvariants, getLegalActions } from '../../src/engine';
import type { GameState, InvestigatorId } from '../../src/engine/types';
import {
  canPlayerControlInvestigator,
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
import { GameTelemetryRecorder } from '../../src/telemetry';
import { createMemoryStoragePair } from './testHelpers';

// Synthetic dummy passphrase & digest strictly for unit testing (never a real credential).
const DUMMY_GM_PASSPHRASE = 'EXAMPLE-GM-TEST-KEY';
const DUMMY_GM_HASH = sha256HexSync(DUMMY_GM_PASSPHRASE);

async function advanceToInvestigatorTurn(
  host: MockHostTransport,
  actorByInvestigator: Map<InvestigatorId, MockHostTransport | MockGuestTransport>,
  targetId: InvestigatorId,
): Promise<GameState> {
  for (let guard = 0; guard < 24; guard += 1) {
    const state = host.getLatestState()!.state;
    const active = state.investigators[state.activePlayerIndex]!;
    if (
      active.id === targetId &&
      state.turnPhase === 'actions' &&
      state.pendingPromptQueue.length === 0
    ) {
      return state;
    }
    const actor = actorByInvestigator.get(active.id) ?? host;
    const legal = getLegalActions(state, active.id);
    const chosen =
      state.turnPhase === 'actions'
        ? legal.find((l) => l.action.type === 'end_actions') ?? legal[0]!
        : legal[0]!;
    expect((await actor.sendAction(chosen.action)).ok).toBe(true);
  }
  throw new Error(`Unable to reach turn for ${targetId}`);
}

describe('Keeper / Game Master Global Override (Auth, Wire Commands & Control-All)', () => {
  it('verifies GM passphrases via SHA-256 only, persists session-only by default, and supports hash proof verification', async () => {
    expect(DEFAULT_GM_PASSPHRASE_HASH).toMatch(/^[0-9a-f]{64}$/);
    expect(DEFAULT_GM_PASSPHRASE_HASH).not.toBe(sha256HexSync(''));
    expect(DEFAULT_GM_PASSPHRASE_HASH).not.toBe(DUMMY_GM_HASH);
    expect(getExpectedGmHash(DUMMY_GM_HASH)).toBe(DUMMY_GM_HASH);
    expect(getExpectedGmHash('invalid-short-hash')).toBe(DEFAULT_GM_PASSPHRASE_HASH);

    // Case tolerance for uppercase/lowercase matching against synthetic dummy hash
    expect(verifyGmPassphraseSync(DUMMY_GM_PASSPHRASE, DUMMY_GM_HASH)).toBe(true);
    expect(await verifyGmPassphrase('  example-gm-test-key  ', DUMMY_GM_HASH)).toBe(true);
    expect(await verifyGmPassphrase('wrong-key', DUMMY_GM_HASH)).toBe(false);
    expect(await verifyGmPassphrase('   ', DUMMY_GM_HASH)).toBe(false);

    // Mixed-case custom hash remains case-sensitive
    const mixedHash = sha256HexSync('MixedCase!Key42');
    expect(await verifyGmPassphrase('MixedCase!Key42', mixedHash)).toBe(true);
    expect(await verifyGmPassphrase('mixedcase!key42', mixedHash)).toBe(false);

    // Constant-time proof validation
    expect(verifyGmHashProof(DUMMY_GM_HASH, DUMMY_GM_HASH)).toBe(true);
    expect(verifyGmHashProof(DUMMY_GM_HASH.toUpperCase(), DUMMY_GM_HASH)).toBe(true);
    expect(verifyGmHashProof(sha256HexSync('wrong'), DUMMY_GM_HASH)).toBe(false);
    expect(verifyGmHashProof('not-hex', DUMMY_GM_HASH)).toBe(false);

    // Session-only persistence by default so closing the tab locks GM mode
    const { session, local, pair } = createMemoryStoragePair();
    expect(isGmUnlocked(pair, DUMMY_GM_HASH)).toBe(false);
    expect(getStoredGmHashProof(pair, DUMMY_GM_HASH)).toBeNull();

    const badUnlock = await unlockGmMode('wrong', { storage: pair, expectedHash: DUMMY_GM_HASH });
    expect(badUnlock.ok).toBe(false);
    expect(badUnlock.hashProof).toBeNull();

    const okUnlock = await unlockGmMode(DUMMY_GM_PASSPHRASE, {
      storage: pair,
      expectedHash: DUMMY_GM_HASH,
      now: 1700000000000,
    });
    expect(okUnlock.ok).toBe(true);
    expect(okUnlock.hashProof).toBe(DUMMY_GM_HASH);
    expect(isGmUnlocked(pair, DUMMY_GM_HASH)).toBe(true);
    expect(getStoredGmHashProof(pair, DUMMY_GM_HASH)).toBe(DUMMY_GM_HASH);
    expect(session.getItem(GM_STORAGE_KEY)).not.toBeNull();
    expect(local.getItem(GM_STORAGE_KEY)).toBeNull();

    // New tab (fresh sessionStorage) is locked unless remember=true was passed
    const newTabPair = { session: createMemoryStoragePair().session, local };
    expect(getGmStatus(newTabPair, DUMMY_GM_HASH).unlocked).toBe(false);

    lockGmMode(pair);
    expect(isGmUnlocked(pair, DUMMY_GM_HASH)).toBe(false);
    expect(getStoredGmHashProof(pair, DUMMY_GM_HASH)).toBeNull();
  });

  it('serializes and strictly validates GM_COMMAND_REQUEST wire messages', () => {
    const valid: NetMessage[] = [
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'swap_seats', investigatorA: 'investigator', investigatorB: 'physician' },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: {
          kind: 'assign_spectator_to_seat',
          spectatorPlayerId: 'p_spec',
          investigatorId: 'slayer',
        },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'move_seat_to_spectator', investigatorId: 'physician' },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'set_seat_proxy', investigatorId: 'physician', proxyPlayerId: 'p_gm' },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'set_gm_control_all', enabled: true },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'set_allow_undo', allowUndo: false },
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: {
          kind: 'announce_host_handoff',
          newRoomCode: 'CASCO-4821',
          newHostPlayerId: 'p_gm',
        },
      },
    ];

    for (const msg of valid) {
      expect(parseNetMessage(serializeNetMessage(msg))).toEqual(msg);
    }

    expect(
      parseNetMessage({
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'drop_table_users' },
      }),
    ).toBeNull();
  });

  it('rejects invalid gmHashProof while allowing an authenticated GM Guest to swap seats, promote/demote spectators, set proxies, toggle undo, and announce host handoff live', () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-9901',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      expectedGmHash: DUMMY_GM_HASH,
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-9901',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const charlie = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-9901',
      playerId: 'p_charlie',
      playerName: 'Charlie',
    });
    const maya = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-9901',
      playerId: 'p_maya',
      playerName: 'Maya',
      asSpectator: true,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    charlie.updateLocalPlayer({ selectedInvestigatorId: 'slayer', ready: true });
    expect(host.startGame({ seed: 9901 }).ok).toBe(true);

    // 1. Invalid gmHashProof is strictly rejected with zero mutation!
    const bobErrors: string[] = [];
    bob.subscribe('error', (e) => bobErrors.push(e.code));
    bob.sendGmCommand(sha256HexSync('wrong-gm-key'), {
      kind: 'swap_seats',
      investigatorA: 'physician',
      investigatorB: 'slayer',
    });
    expect(bobErrors).toContain('invalid_gm_proof');
    expect(
      host.getLobby().players.find((p) => p.playerId === 'p_bob')?.assignedInvestigatorIds,
    ).toEqual(['physician']);

    // 2. Authenticated GM Guest (Bob) remotely swaps Bob <-> Charlie investigators live!
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'swap_seats',
      investigatorA: 'physician',
      investigatorB: 'slayer',
    });
    expect(
      host.getLobby().players.find((p) => p.playerId === 'p_bob')?.assignedInvestigatorIds,
    ).toEqual(['slayer']);
    expect(
      host.getLobby().players.find((p) => p.playerId === 'p_charlie')?.assignedInvestigatorIds,
    ).toEqual(['physician']);
    // Synced to all peers
    expect(
      charlie.getLobby()?.players.find((p) => p.playerId === 'p_charlie')?.assignedInvestigatorIds,
    ).toEqual(['physician']);

    // 3. Authenticated GM promotes Spectator Maya -> physician seat (displacing Charlie cleanly into Spectators!)
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'assign_spectator_to_seat',
      spectatorPlayerId: 'p_maya',
      investigatorId: 'physician',
    });
    expect(maya.getConnectionInfo().role).toBe('player');
    expect(charlie.getConnectionInfo().role).toBe('spectator');
    expect(
      host.getLobby().players.find((p) => p.assignedInvestigatorIds.includes('physician'))?.playerId,
    ).toBe('p_maya');
    expect(host.getLobby().spectators?.some((s) => s.playerId === 'p_charlie')).toBe(true);

    // 4. Authenticated GM demotes seated Maya -> Spectator (seat opens cleanly)
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'move_seat_to_spectator',
      investigatorId: 'physician',
    });
    expect(maya.getConnectionInfo().role).toBe('spectator');
    const openSeat = host
      .getLobby()
      .players.find((p) => p.assignedInvestigatorIds.includes('physician'))!;
    expect(openSeat.openForClaim).toBe(true);
    expect(openSeat.connectionStatus).toBe('offline');

    // 5. Authenticated GM assigns & clears explicit seat proxy on Sarah's connected seat!
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'set_seat_proxy',
      investigatorId: 'investigator',
      proxyPlayerId: 'p_bob',
    });
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_bob', 'investigator')).toBe(true);
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'set_seat_proxy',
      investigatorId: 'investigator',
      proxyPlayerId: null,
    });
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_bob', 'investigator')).toBe(false);

    // 6. Authenticated GM toggles allowUndo live mid-game
    expect(host.getLobby().allowUndo).toBe(true);
    bob.sendGmCommand(DUMMY_GM_HASH, { kind: 'set_allow_undo', allowUndo: false });
    expect(host.getLobby().allowUndo).toBe(false);
    expect(charlie.getLobby()?.allowUndo).toBe(false);

    // 7. Authenticated GM announces clean host handoff with persistent room code
    const handoffNotices: string[] = [];
    charlie.subscribe('hostMigrated', (n) => handoffNotices.push(`${n.newRoomCode}:${n.newHostPlayerId}`));
    bob.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'announce_host_handoff',
      newRoomCode: 'CASCO-9901',
      newHostPlayerId: 'p_bob',
    });
    expect(handoffNotices).toEqual(['CASCO-9901:p_bob']);

    maya.dispose();
    charlie.dispose();
    bob.dispose();
    host.dispose();
  });

  it('lets an authenticated GM Spectator enable controlAllSeats, legally act & undo on another connected player turn with valid invariants/telemetry, and lock back to read-only', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-9902',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      expectedGmHash: DUMMY_GM_HASH,
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-9902',
      playerId: 'p_bob',
      playerName: 'Bob',
    });
    const gmWatcher = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-9902',
      playerId: 'p_logan_gm',
      playerName: 'Logan',
      asSpectator: true,
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 9902 }).ok).toBe(true);

    // Track telemetry from live actions to confirm GM actions preserve replay integrity
    const recorder = new GameTelemetryRecorder();
    recorder.beginGame({
      gameId: host.getLobby().gameId ?? undefined,
      mode: 'online_host',
      initialState: host.getLatestState()!.state,
      allowUndo: true,
    });
    let prevState = host.getLatestState()!.state;
    host.subscribe('stateUpdated', (u) => {
      if (u.appliedAction) {
        recorder.recordAction({
          preState: prevState,
          postState: u.state,
          action: u.appliedAction,
        });
      }
      prevState = u.state;
    });

    const actors = new Map<InvestigatorId, MockHostTransport | MockGuestTransport>([
      ['investigator', host],
      ['physician', bob],
    ]);
    const bobTurnState = await advanceToInvestigatorTurn(host, actors, 'physician');
    const bobWalk = (
      getLegalActions(bobTurnState, 'physician').find(
        (a) => a.action.type === 'walk' && bobTurnState.locations[a.action.to].shoggoths === 0,
      ) ?? getLegalActions(bobTurnState, 'physician').find((a) => a.category === 'walk')!
    ).action;

    // Before enabling controlAllSeats, GM Spectator is strictly read-only
    const blocked = await gmWatcher.sendAction(bobWalk);
    expect(blocked.ok).toBe(false);
    if (!blocked.ok) {
      expect(blocked.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    // Enable GM Control-All Seats
    gmWatcher.sendGmCommand(DUMMY_GM_HASH, { kind: 'set_gm_control_all', enabled: true });
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_logan_gm', 'investigator')).toBe(true);
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_logan_gm', 'physician')).toBe(true);

    // GM Spectator legally acts on connected Bob's physician turn!
    const gmAct = await gmWatcher.sendAction(bobWalk);
    expect(gmAct.ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);
    expect(bob.getLatestState()!.state).toEqual(host.getLatestState()!.state);
    expect(recorder.getActionCount()).toBeGreaterThan(0);

    // Illegal actions are STILL strictly rejected by the formal rules engine even for GM!
    const illegalAct = await gmWatcher.sendAction({
      type: 'seal_gate',
      discardCardUids: [],
    });
    expect(illegalAct.ok).toBe(false);
    if (!illegalAct.ok) {
      expect(illegalAct.code).toBe('illegal_action');
    }

    // GM can also undo the safe action cleanly
    const gmUndo = await gmWatcher.sendUndo();
    expect(gmUndo.ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    // Disable GM Control-All Seats -> immediately returns to strict read-only spectator!
    gmWatcher.sendGmCommand(DUMMY_GM_HASH, { kind: 'set_gm_control_all', enabled: false });
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_logan_gm', 'physician')).toBe(false);
    const blockedAgain = await gmWatcher.sendAction(bobWalk);
    expect(blockedAgain.ok).toBe(false);
    if (!blockedAgain.ok) {
      expect(blockedAgain.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    gmWatcher.dispose();
    bob.dispose();
    host.dispose();
  });
});
