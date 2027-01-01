import { describe, expect, it, vi } from 'vitest';
import { sha256HexSync } from '../../src/auth/wardGate';
import { assertInvariants, getLegalActions } from '../../src/engine';
import {
  canPlayerControlInvestigator,
  isInvestigatorBotControlled,
  liveEngineAdapter,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseNetMessage,
  PROTOCOL_VERSION,
  serializeNetMessage,
  type EngineAdapter,
  type NetMessage,
} from '../../src/net';
import {
  COACH_ENABLED_STORAGE_KEY,
  getNextBotActor,
  heuristicCoachScorer,
  loadCoachEnabled,
  loadDefaultCoachScorer,
  pickBotAction,
  resetCachedCoachScorer,
  saveCoachEnabled,
  scoreLegalActionsHeuristic,
} from '../../src/state';
import { GameTelemetryRecorder } from '../../src/telemetry';
import { MemoryStorage } from './testHelpers';

const DUMMY_GM_HASH = sha256HexSync('EXAMPLE-BOT-GM-KEY');

describe('Pass 10 Bot Investigators, All-Bot Spectate, Winnable Deals Only & AI Coach', () => {
  it('(a) runs a 2 Humans + 2 Bots online room with authoritative Bot turns synced to Guests while blocking Guests from hijacking Bot seats', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-1001',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
    });
    const logan = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-1001',
      playerId: 'p_logan',
      playerName: 'Logan',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    logan.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    // Host adds 2 AI Bot teammates -> full 4-investigator party!
    host.addBotSeat('slayer');
    host.addBotSeat('chauffeur');

    expect(host.getLobby().players).toHaveLength(4);
    expect(host.getLobby().players.filter((p) => p.isBot)).toHaveLength(2);
    expect(host.startGame({ seed: 1001 }).ok).toBe(true);
    expect(logan.getLatestState()!.state.investigators).toHaveLength(4);

    // Advance from Sarah (0) and Logan (1) to Bot #1 (slayer, index 2)
    for (let step = 0; step < 30; step += 1) {
      const st = host.getLatestState()!.state;
      const lobby = host.getLobby();
      if (st.outcome.status !== 'ongoing') break;
      const botActor = getNextBotActor(st, lobby);
      if (botActor) break;
      const active = st.investigators[st.activePlayerIndex]!;
      const sender = canPlayerControlInvestigator(lobby, 'p_logan', active.id) ? logan : host;
      const legal = getLegalActions(st, active.id);
      const chosen =
        st.turnPhase === 'actions'
          ? legal.find((l) => l.action.type === 'end_actions') ?? legal[0]!
          : legal[0]!;
      expect((await sender.sendAction(chosen.action)).ok).toBe(true);
    }

    const stOnBotTurn = host.getLatestState()!.state;
    const lobbyOnBotTurn = host.getLobby();
    const botActor = getNextBotActor(stOnBotTurn, lobbyOnBotTurn);
    expect(botActor).toBe('slayer');
    expect(isInvestigatorBotControlled(lobbyOnBotTurn, 'slayer')).toBe(true);
    // Human UI turn checks return false for Bot seat
    expect(canPlayerControlInvestigator(lobbyOnBotTurn, 'p_sarah', 'slayer')).toBe(false);
    expect(canPlayerControlInvestigator(lobbyOnBotTurn, 'p_logan', 'slayer')).toBe(false);

    const picked = pickBotAction({
      state: stOnBotTurn,
      lobby: lobbyOnBotTurn,
      eventHistory: host.getEventHistory(),
      engine: liveEngineAdapter,
      scorer: heuristicCoachScorer,
    });
    expect(picked).not.toBeNull();

    // Non-host Guest CANNOT hijack a Bot seat's action!
    const guestHijack = await logan.sendAction(picked!.action);
    expect(guestHijack.ok).toBe(false);
    if (!guestHijack.ok) {
      expect(guestHijack.code).toBe('unauthorized_player');
    }

    // Authoritative Host dispatches Bot action -> succeeds & syncs identically to Guest!
    const seqBefore = host.getLatestState()!.stateSeq;
    const hostBotAct = await host.sendAction(picked!.action);
    expect(hostBotAct.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(logan.getLatestState()!.stateSeq).toBe(seqBefore + 1);
    expect(logan.getLatestState()!.state).toEqual(host.getLatestState()!.state);
    assertInvariants(host.getLatestState()!.state);

    logan.dispose();
    host.dispose();
  });

  it('(b) runs an All-Bot Spectate Match smoothly with local user watching as Spectator', async () => {
    const storage = new MemoryStorage();
    const local = new LocalGameTransport({
      mode: 'solo',
      playerId: 'p_watcher',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      targetPlayerCount: 4,
      storage,
    });

    local.setLocalSeats([
      { name: 'AI Bot #1', investigatorId: 'investigator', isBot: true },
      { name: 'AI Bot #2', investigatorId: 'physician', isBot: true },
      { name: 'AI Bot #3', investigatorId: 'slayer', isBot: true },
      { name: 'AI Bot #4', investigatorId: 'esotericist', isBot: true },
    ]);

    expect(local.startGame({ seed: 1002 }).ok).toBe(true);

    // Local user is now a Spectator watching 4 Bot seats play!
    const lobby = local.getLobby();
    expect(lobby.spectators?.some((s) => s.playerId === 'p_watcher')).toBe(true);
    expect(lobby.players).toHaveLength(4);
    expect(lobby.players.every((p) => p.isBot === true)).toBe(true);

    // Step 25 consecutive autonomous Bot actions cleanly through live engine + HostAuthority
    let botStepsExecuted = 0;
    for (let i = 0; i < 25; i += 1) {
      const latest = local.getLatestState()!;
      if (latest.state.outcome.status !== 'ongoing') break;
      const picked = pickBotAction({
        state: latest.state,
        lobby: local.getLobby(),
        eventHistory: local.getEventHistory(),
        engine: liveEngineAdapter,
        scorer: heuristicCoachScorer,
      });
      expect(picked).not.toBeNull();
      const res = await local.sendAction(picked!.action);
      expect(res.ok).toBe(true);
      assertInvariants(local.getLatestState()!.state);
      botStepsExecuted += 1;
    }
    expect(botStepsExecuted).toBeGreaterThanOrEqual(20);
    expect(local.getLatestState()!.stateSeq).toBe(1 + botStepsExecuted);

    local.dispose();
  });

  it('(c) lets Host or GM assign an AI Bot to take over an away seat mid-game and cleanly yields when the player rejoins', async () => {
    // Validate new wire message variants for Bot takeover
    const wireMessages: NetMessage[] = [
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'HOST_SEAT_CONTROL_REQUEST',
        playerId: 'p_host',
        investigatorId: 'physician',
        mode: 'assign_bot',
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'HOST_SEAT_CONTROL_REQUEST',
        playerId: 'p_host',
        investigatorId: 'physician',
        mode: 'release_bot',
      },
      {
        protocolVersion: PROTOCOL_VERSION,
        type: 'GM_COMMAND_REQUEST',
        playerId: 'p_gm',
        gmHashProof: DUMMY_GM_HASH,
        command: { kind: 'set_seat_bot', investigatorId: 'physician', isBot: true },
      },
    ];
    for (const msg of wireMessages) {
      expect(parseNetMessage(serializeNetMessage(msg))).toEqual(msg);
    }

    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-1003',
      playerId: 'p_sarah',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      expectedGmHash: DUMMY_GM_HASH,
    });
    const bob = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-1003',
      playerId: 'p_bob',
      playerName: 'Bob',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    bob.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 1003 }).ok).toBe(true);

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

    // Bob drops offline mid-game -> Host assigns an AI Bot to take over physician!
    bob.dispose();
    host.assignBotToSeat('physician', true);

    const botSeat = host
      .getLobby()
      .players.find((p) => p.assignedInvestigatorIds.includes('physician'))!;
    expect(botSeat.isBot).toBe(true);
    expect(botSeat.openForClaim).toBe(true);
    expect(botSeat.lastOwnerPlayerId).toBe('p_bob');
    expect(getNextBotActor(host.getLatestState()!.state, host.getLobby())).toBe('physician');

    // Bot legally executes a move on Bob's turn!
    const picked = pickBotAction({
      state: host.getLatestState()!.state,
      lobby: host.getLobby(),
      eventHistory: host.getEventHistory(),
      engine: liveEngineAdapter,
      scorer: heuristicCoachScorer,
    });
    expect(picked).not.toBeNull();
    expect((await host.sendAction(picked!.action)).ok).toBe(true);
    assertInvariants(host.getLatestState()!.state);

    // Bob rejoins the room -> Bot AUTOMATICALLY yields and Bob reclaims exact control!
    const bobRejoined = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-1003',
      playerId: 'p_bob',
      playerName: 'Bob',
      peerId: 'peer_bob_back',
    });

    const reclaimedSeat = host
      .getLobby()
      .players.find((p) => p.assignedInvestigatorIds.includes('physician'))!;
    expect(reclaimedSeat.playerId).toBe('p_bob');
    expect(reclaimedSeat.isBot).toBe(false);
    expect(reclaimedSeat.openForClaim).toBe(false);
    expect(reclaimedSeat.connectionStatus).toBe('connected');
    expect(getNextBotActor(host.getLatestState()!.state, host.getLobby())).toBeNull();
    expect(canPlayerControlInvestigator(host.getLobby(), 'p_bob', 'physician')).toBe(true);

    // Bob immediately takes the next action on physician's turn
    const postSt = bobRejoined.getLatestState()!.state;
    if (postSt.outcome.status === 'ongoing' && postSt.activePlayerIndex === 1) {
      const legalBob = getLegalActions(postSt, 'physician');
      expect((await bobRejoined.sendAction(legalBob[0]!.action)).ok).toBe(true);
    }

    // Keeper/GM can also toggle bot takeover via GM_COMMAND_REQUEST
    bobRejoined.sendGmCommand(DUMMY_GM_HASH, {
      kind: 'set_seat_bot',
      investigatorId: 'physician',
      isBot: true,
    });
    expect(isInvestigatorBotControlled(host.getLobby(), 'physician')).toBe(true);
    expect(bobRejoined.getConnectionInfo().role).toBe('spectator');

    bobRejoined.dispose();
    host.dispose();
  });

  it('(d) defaults winnableDealsOnly to true, invokes pickWinnableSeed on unseeded launch, avoids Turn-0 Union Station Shoggoth, and records in telemetry', () => {
    const pickerSpy = vi.fn(() => 77777);
    const wrappedEngine: EngineAdapter = {
      ...liveEngineAdapter,
      pickWinnableSeed: pickerSpy,
    };

    const transport = new LocalGameTransport({
      mode: 'solo',
      playerId: 'p1',
      playerName: 'Logan',
      engine: wrappedEngine,
    });

    // Defaults to true!
    expect(transport.getLobby().winnableDealsOnly).toBe(true);
    expect(transport.startGame().ok).toBe(true);
    expect(pickerSpy).toHaveBeenCalledTimes(1);
    expect(transport.getLatestState()!.state.seed).toBe(77777);

    // Telemetry records winnableDealsOnly cleanly
    const recorder = new GameTelemetryRecorder();
    recorder.beginGame({
      mode: 'solo',
      initialState: transport.getLatestState()!.state,
      allowUndo: true,
      winnableDealsOnly: transport.getLobby().winnableDealsOnly,
    });
    expect(recorder.buildRecord()?.winnableDealsOnly).toBe(true);
    transport.dispose();

    // Toggling winnableDealsOnly=false bypasses pickWinnableSeed
    const pickerSpy2 = vi.fn(() => 88888);
    const rawTransport = new LocalGameTransport({
      mode: 'solo',
      playerId: 'p1',
      playerName: 'Logan',
      engine: { ...liveEngineAdapter, pickWinnableSeed: pickerSpy2 },
    });
    rawTransport.updateLobbySettings({ winnableDealsOnly: false });
    expect(rawTransport.getLobby().winnableDealsOnly).toBe(false);
    expect(rawTransport.startGame().ok).toBe(true);
    expect(pickerSpy2).not.toHaveBeenCalled();
    rawTransport.dispose();

    // Built-in liveEngineAdapter.pickWinnableSeed screens out Turn-0 Union Station Shoggoth (seed 16!)
    const screenedSeed = liveEngineAdapter.pickWinnableSeed!({
      difficulty: 'standard',
      playerCount: 2,
      investigators: ['investigator', 'physician'],
      baseSeed: 16,
    });
    const screenedState = liveEngineAdapter.createGame({
      seed: screenedSeed,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'physician', displayName: 'B' },
      ],
    }).state;
    expect(screenedState.locations.union_station.shoggoths).toBe(0);
  });

  it('(e) AI Coach persists toggle (default false) and returns strictly legal suggestions summing to 1.0 with calibrated winProb in [0, 1]', () => {
    const storage = new MemoryStorage();
    expect(loadCoachEnabled(storage)).toBe(false);
    saveCoachEnabled(true, storage);
    expect(storage.getItem(COACH_ENABLED_STORAGE_KEY)).toBe('true');
    expect(loadCoachEnabled(storage)).toBe(true);

    const { state, events } = liveEngineAdapter.createGame({
      seed: 1926,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Sarah' },
        { investigatorId: 'physician', displayName: 'Logan' },
      ],
    });
    const legal = liveEngineAdapter.getLegalActions(state, 'investigator');
    expect(legal.length).toBeGreaterThan(1);

    const evaluation = scoreLegalActionsHeuristic(state, events, legal);
    expect(evaluation.modelSource).toBe('heuristic');
    expect(evaluation.winProb).toBeGreaterThanOrEqual(0);
    expect(evaluation.winProb).toBeLessThanOrEqual(1);
    expect(evaluation.ranked).toHaveLength(legal.length);
    expect(evaluation.suggestions.length).toBeGreaterThan(0);
    expect(evaluation.suggestions.length).toBeLessThanOrEqual(3);

    // Probabilities sum strictly to 1.0 and are sorted descending
    const probSum = evaluation.ranked.reduce((acc, r) => acc + r.prob, 0);
    expect(probSum).toBeCloseTo(1.0, 6);
    for (let i = 1; i < evaluation.ranked.length; i += 1) {
      expect(evaluation.ranked[i - 1]!.prob).toBeGreaterThanOrEqual(evaluation.ranked[i]!.prob);
    }

    // Every suggestion is a real legal action with non-empty label & reason
    for (const s of evaluation.suggestions) {
      expect(s.label.length).toBeGreaterThan(0);
      expect(s.reason.length).toBeGreaterThan(0);
      expect(liveEngineAdapter.validateAction!(state, s.action)).toBeNull();
    }

    // Single forced legal action gets exact prob=1.0
    const single = scoreLegalActionsHeuristic(state, events, [legal[0]!]);
    expect(single.ranked).toHaveLength(1);
    expect(single.ranked[0]!.prob).toBe(1);
  });

  it('lazy-loads default AI Coach scorer cleanly against src/ai/ with graceful fallback in headless Node', async () => {
    resetCachedCoachScorer();
    const scorer = await loadDefaultCoachScorer();
    expect(['neural', 'heuristic']).toContain(scorer.source);

    const { state, events } = liveEngineAdapter.createGame({
      seed: 1926,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Sarah' },
        { investigatorId: 'physician', displayName: 'Logan' },
      ],
    });
    const legal = liveEngineAdapter.getLegalActions(state, 'investigator');
    const evaluation = scorer.score(state, events, legal);
    expect(evaluation.winProb).toBeGreaterThanOrEqual(0);
    expect(evaluation.winProb).toBeLessThanOrEqual(1);
    expect(evaluation.ranked).toHaveLength(legal.length);
    const sum = evaluation.ranked.reduce((acc, r) => acc + r.prob, 0);
    expect(sum).toBeCloseTo(1.0, 5);
    expect(evaluation.suggestions.length).toBeGreaterThan(0);
    resetCachedCoachScorer();
  });
});
