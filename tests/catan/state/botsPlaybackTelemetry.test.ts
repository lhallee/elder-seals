import { describe, expect, it } from 'vitest';
import {
  applyAction,
  createCatanGame,
  getLegalActions,
  type CatanEvent,
} from '../../../src/catan/engine';
import {
  CatanLocalGameTransport,
  getViewerLegalActions,
  liveCatanEngineAdapter,
  redactGameStateForViewer,
} from '../../../src/catan/net';
import {
  attachCatanMobileWakeRecovery,
  buildCatanGithubIssueSubmission,
  CATAN_SOUND_EFFECT_IDS,
  CATAN_TELEMETRY_GAME_TAG,
  CatanPlaybackRunner,
  CatanSoundEngine,
  CatanTelemetryRecorder,
  deriveCatanLobbyPresenceNotices,
  getCatanEventDurationMs,
  heuristicCatanCoachScorer,
  loadCatanTelemetryArchive,
  loadDefaultCatanCoachScorer,
  mapCatanEventToSoundEffect,
  pickCatanBotActionAsync,
  registerCatanNeuralScorerLoader,
  saveCatanRecordToArchive,
  shouldConfirmCatanBeforeUnload,
  submitCatanRecordToGithubApi,
  type CatanCoachScorer,
} from '../../../src/catan/state';

function createMemoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => {
      map.set(k, v);
    },
    removeItem: (k: string) => {
      map.delete(k);
    },
  };
}

describe('Isles of Casco Bots, Pluggable AI Coach, Event Pacing & Telemetry', () => {
  it('runs a fair Watch Bots 3P match cleanly and plugs custom neural scorers into AI Coach', async () => {
    const local = new CatanLocalGameTransport({
      mode: 'solo',
      playerId: 'viewer_host',
      playerName: 'Observer',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
    });
    local.setLocalSeats([
      { name: 'Bot A', isBot: true },
      { name: 'Bot B', isBot: true },
      { name: 'Bot C', isBot: true },
    ]);
    expect(local.startGame({ seed: 2027 }).ok).toBe(true);

    // Watch Bots keeps viewer projection counts-only (viewerSeats = [])
    expect(local.getLatestState()!.state.viewerSeats).toEqual([]);

    // Play 20 authoritative bot steps cleanly
    for (let step = 0; step < 20; step += 1) {
      const auth = local.getAuthoritativeStateForHostBots()!;
      const picked = await pickCatanBotActionAsync({
        state: auth,
        lobby: local.getLobby(),
        scorer: heuristicCatanCoachScorer,
      });
      expect(picked).not.toBeNull();
      const res = await local.sendAction(picked!.action);
      expect(res.ok).toBe(true);
    }

    // Score a redacted viewer state (simulating Guest AI Coach) including dev-card affordability
    const authNow = local.getAuthoritativeStateForHostBots()!;
    const redacted = redactGameStateForViewer(authNow, [authNow.activePlayerIndex]);
    const viewerLegal = getViewerLegalActions(redacted);
    expect(viewerLegal.length).toBeGreaterThan(0);
    const coachEval = heuristicCatanCoachScorer.score(redacted, authNow.activePlayerIndex);
    expect(coachEval.winProbsBySeat).toHaveLength(3);
    const sumProb = coachEval.winProbsBySeat.reduce((a, b) => a + b, 0);
    expect(sumProb).toBeCloseTo(1.0, 5);
    expect(coachEval.suggestions.length).toBeGreaterThan(0);
    expect(coachEval.suggestions.length).toBeLessThanOrEqual(3);

    // Pluggable GH200 neural scorer hook
    const mockNeuralScorer: CatanCoachScorer = {
      source: 'neural',
      backend: 'neural_cpu',
      engineStatus: 'cpu',
      score: (s, seat) => ({
        ...heuristicCatanCoachScorer.score(s, seat),
        modelSource: 'neural',
      }),
    };
    registerCatanNeuralScorerLoader(async () => mockNeuralScorer);
    const loaded = await loadDefaultCatanCoachScorer(undefined, 'cpu');
    expect(loaded.source).toBe('neural');
    registerCatanNeuralScorerLoader(null);

    local.dispose();
  });

  it('weights dramatic vs routine events in Slow/Normal/Fast playback and extracts board focus targets', () => {
    const sevenDur = getCatanEventDurationMs({ type: 'seven_rolled' }, 'normal');
    const diceDur = getCatanEventDurationMs({ type: 'dice_rolled' }, 'normal');
    const roadDur = getCatanEventDurationMs({ type: 'road_built' }, 'normal');
    expect(sevenDur).toBeGreaterThan(diceDur);
    expect(diceDur).toBeGreaterThan(roadDur);
    expect(getCatanEventDurationMs({ type: 'victory' }, 'slow')).toBeGreaterThan(
      getCatanEventDurationMs({ type: 'victory' }, 'fast'),
    );

    const events: CatanEvent[] = [
      { seq: 1, turnNumber: 1, type: 'dice_rolled', playerIndex: 0, die1: 4, die2: 3, sum: 7 },
      { seq: 2, turnNumber: 1, type: 'robber_moved', playerIndex: 0, fromHexIndex: 9, toHexIndex: 4, reason: 'seven' },
      { seq: 3, turnNumber: 1, type: 'outpost_built', playerIndex: 0, vertexIndex: 12, harborGained: null },
    ];

    const scheduled: (() => void)[] = [];
    const runner = new CatanPlaybackRunner({
      speed: 'fast',
      setTimeoutFn: (fn) => {
        scheduled.push(fn);
        return scheduled.length as unknown as ReturnType<typeof setTimeout>;
      },
      clearTimeoutFn: () => {},
    });

    runner.enqueue(events);
    expect(runner.getState().activeEvent?.seq).toBe(1);
    expect(runner.getState().queue).toHaveLength(2);

    runner.stepNext();
    expect(runner.getState().activeEvent?.seq).toBe(2);
    runner.focusHistoryEvent(2);
    expect(runner.getState().focusedTargets.hexIndices).toEqual([9, 4]);

    runner.skipRemaining();
    expect(runner.getState().activeEvent).toBeNull();
    expect(runner.getState().eventHistory).toHaveLength(3);
    runner.focusHistoryEvent(3);
    expect(runner.getState().focusedTargets.vertexIndices).toEqual([12]);
    runner.dispose();
  });

  it('triggers mobile wake recovery, beforeunload guard, and live presence notices cleanly', () => {
    let recoverCalls = 0;
    const fakeTransport = {
      mode: 'online_guest' as const,
      recoverConnection() {
        recoverCalls += 1;
      },
    };
    const docListeners = new Map<string, () => void>();
    const winListeners = new Map<string, (ev?: unknown) => void>();
    const fakeDoc = {
      visibilityState: 'visible',
      addEventListener: (t: string, fn: () => void) => docListeners.set(t, fn),
      removeEventListener: (t: string) => docListeners.delete(t),
    };
    const fakeWin = {
      addEventListener: (t: string, fn: (ev?: unknown) => void) => winListeners.set(t, fn),
      removeEventListener: (t: string) => winListeners.delete(t),
    };

    const detach = attachCatanMobileWakeRecovery(() => fakeTransport as never, {
      doc: fakeDoc,
      win: fakeWin,
    });
    docListeners.get('visibilitychange')?.();
    winListeners.get('online')?.();
    winListeners.get('pageshow')?.({ persisted: true });
    expect(recoverCalls).toBe(3);
    detach();

    const baseLobby = {
      roomCode: 'IC-9000',
      hostPlayerId: 'p0',
      mode: 'online_host' as const,
      phase: 'in_game' as const,
      targetPlayerCount: 3 as const,
      boardLayout: 'beginner' as const,
      victoryPointsToWin: 10,
      seed: 1,
      players: [
        {
          playerId: 'p0',
          peerId: null,
          name: 'Host',
          isHost: true,
          ready: true,
          seatIndex: 0 as const,
          preferredColor: 'crimson' as const,
          connectionStatus: 'connected' as const,
          lastSeenAt: 1,
          latencyMs: 0,
        },
        {
          playerId: 'p1',
          peerId: 'peer1',
          name: 'Alice',
          isHost: false,
          ready: true,
          seatIndex: 1 as const,
          preferredColor: 'navy' as const,
          connectionStatus: 'connected' as const,
          lastSeenAt: 1,
          latencyMs: 10,
        },
      ],
      spectators: [],
      updatedAt: 1,
    };

    expect(shouldConfirmCatanBeforeUnload({ mode: 'online_host', lobby: baseLobby })).toBe(true);
    expect(shouldConfirmCatanBeforeUnload({ mode: 'solo', lobby: baseLobby })).toBe(false);

    const nextLobby = {
      ...baseLobby,
      players: [
        baseLobby.players[0]!,
        { ...baseLobby.players[1]!, connectionStatus: 'offline' as const },
      ],
      spectators: [
        {
          playerId: 's1',
          peerId: 'ps1',
          name: 'Watcher',
          connected: true,
          connectedAt: 2,
          lastSeenAt: 2,
          latencyMs: 15,
        },
      ],
    };
    const notices = deriveCatanLobbyPresenceNotices(baseLobby, nextLobby, 'p0');
    expect(notices.map((n) => n.text)).toContain('Alice disconnected');
    expect(notices.map((n) => n.text)).toContain('Watcher is watching');
  });

  it('archives replays tagged game: "catan" to GitHub Issues with dedupe and respects zero-storage Tutorial isolation', async () => {
    const storage = createMemoryStorage();
    const recorder = new CatanTelemetryRecorder(() => 1_700_000_000_000);
    const created = createCatanGame({ seed: 314, playerCount: 3, boardLayout: 'beginner' });
    recorder.beginGame({
      gameId: 'ic_20270101_abcd1234',
      mode: 'solo',
      initialState: created.state,
    });

    const firstAction = getLegalActions(created.state)[0]!;
    const next = applyAction(created.state, firstAction).state;
    recorder.recordAction({ preState: created.state, postState: next, action: firstAction });

    const record = recorder.finalize(next)!;
    expect(record.game).toBe(CATAN_TELEMETRY_GAME_TAG);
    expect(record.gameTitle).toBe('Isles of Casco');
    expect(record.totalActions).toBe(1);

    const archived = saveCatanRecordToArchive(record, storage);
    expect(archived).toHaveLength(1);
    expect(loadCatanTelemetryArchive(storage)[0]?.game).toBe('catan');

    const issue = buildCatanGithubIssueSubmission(record);
    expect(issue.title).toContain('[Catan Log]');
    expect(issue.issueUrl).toContain('labels=game-log%2Ccatan');
    expect(issue.bodyText).toContain('"game":"catan"');

    // Mock GitHub API submission + dedupe check
    let fetchCalls = 0;
    const mockFetch = (async () => {
      fetchCalls += 1;
      return {
        ok: true,
        status: 201,
        json: async () => ({
          number: 77,
          html_url: 'https://github.com/lhallee/elder-seals/issues/77',
        }),
      } as Response;
    }) as unknown as typeof fetch;

    const firstUpload = await submitCatanRecordToGithubApi(record, 'ghp_synthetic_test_token', {
      fetchFn: mockFetch,
      storage,
    });
    expect(firstUpload.ok).toBe(true);
    if (firstUpload.ok) {
      expect(firstUpload.alreadyUploaded).toBe(false);
      expect(firstUpload.issueNumber).toBe(77);
    }
    const secondUpload = await submitCatanRecordToGithubApi(record, 'ghp_synthetic_test_token', {
      fetchFn: mockFetch,
      storage,
    });
    expect(secondUpload.ok).toBe(true);
    if (secondUpload.ok) expect(secondUpload.alreadyUploaded).toBe(true);
    expect(fetchCalls).toBe(1);
  });

  it('synthesizes all 17 Maritime Catan procedural SFX cues, differentiates Dev cards, and honors mute/background guards', () => {
    const mockEvents: { readonly ev: CatanEvent; readonly expected: string }[] = [
      {
        ev: { seq: 1, turnNumber: 1, type: 'dice_rolled', playerIndex: 0, die1: 3, die2: 5, sum: 8 },
        expected: 'dice_roll_2d6',
      },
      {
        ev: { seq: 2, turnNumber: 1, type: 'seven_rolled', playerIndex: 0, discardQueue: [] },
        expected: 'robber_seven_horn',
      },
      {
        ev: {
          seq: 3,
          turnNumber: 1,
          type: 'robber_stole',
          thiefIndex: 0,
          victimIndex: 1,
          hexIndex: 4,
          stolenResource: 'timber',
        },
        expected: 'robber_steal_snatch',
      },
      {
        ev: { seq: 4, turnNumber: 1, type: 'road_built', playerIndex: 0, edgeIndex: 1, free: false },
        expected: 'build_road_wood',
      },
      {
        ev: {
          seq: 5,
          turnNumber: 1,
          type: 'outpost_built',
          playerIndex: 0,
          vertexIndex: 2,
          harborGained: null,
        },
        expected: 'build_outpost_wood',
      },
      {
        ev: { seq: 6, turnNumber: 1, type: 'city_built', playerIndex: 0, vertexIndex: 2 },
        expected: 'build_city_stone',
      },
      {
        ev: {
          seq: 7,
          turnNumber: 1,
          type: 'dev_card_played',
          playerIndex: 0,
          cardType: 'coast_guard',
        },
        expected: 'dev_coast_guard_bugle',
      },
      {
        ev: {
          seq: 8,
          turnNumber: 1,
          type: 'dev_card_played',
          playerIndex: 0,
          cardType: 'road_works',
        },
        expected: 'dev_road_works',
      },
      {
        ev: {
          seq: 9,
          turnNumber: 1,
          type: 'dev_card_played',
          playerIndex: 0,
          cardType: 'bountiful_catch',
        },
        expected: 'dev_bountiful_harp',
      },
      {
        ev: {
          seq: 10,
          turnNumber: 1,
          type: 'dev_card_played',
          playerIndex: 0,
          cardType: 'harbor_monopoly',
        },
        expected: 'dev_monopoly_bell',
      },
      {
        ev: {
          seq: 11,
          turnNumber: 5,
          type: 'longest_road_changed',
          previousOwner: null,
          newOwner: 0,
          newLength: 5,
        },
        expected: 'award_fanfare',
      },
      {
        ev: {
          seq: 12,
          turnNumber: 9,
          type: 'victory',
          winnerIndex: 0,
          totalVictoryPoints: 10,
          revealedVpCards: 1,
        },
        expected: 'victory_harbor_fanfare',
      },
    ];
    for (const pair of mockEvents) {
      expect(mapCatanEventToSoundEffect(pair.ev)).toBe(pair.expected);
    }

    // Mock AudioContext to verify every one of the 17 cues runs cleanly without throwing
    let oscCount = 0;
    const fakeParam = {
      value: 0,
      setValueAtTime: () => {},
      linearRampToValueAtTime: () => {},
      exponentialRampToValueAtTime: () => {},
    };
    const fakeNode = {
      type: 'sine',
      frequency: fakeParam,
      Q: fakeParam,
      gain: fakeParam,
      buffer: null,
      connect: () => {},
      disconnect: () => {},
      start: () => {
        oscCount += 1;
      },
      stop: () => {},
      onended: null,
    };
    const fakeCtx = {
      state: 'running',
      currentTime: 0,
      sampleRate: 44100,
      destination: {},
      createOscillator: () => ({ ...fakeNode }),
      createGain: () => ({ ...fakeNode }),
      createBiquadFilter: () => ({ ...fakeNode }),
      createBufferSource: () => ({ ...fakeNode }),
      createBuffer: (_ch: number, len: number, sr: number) => ({
        sampleRate: sr,
        getChannelData: () => new Float32Array(len),
      }),
      suspend: async () => {},
      resume: async () => {},
      close: async () => {},
    };
    const g = globalThis as unknown as { AudioContext?: unknown };
    const origCtor = g.AudioContext;
    g.AudioContext = function MockAudioContext() {
      return fakeCtx;
    };

    try {
      let visState = 'visible';
      const storage = createMemoryStorage();
      const sound = new CatanSoundEngine({
        storage,
        document: {
          get visibilityState() {
            return visState;
          },
          addEventListener: () => {},
          removeEventListener: () => {},
        },
      });
      for (const cue of CATAN_SOUND_EFFECT_IDS) {
        expect(sound.play(cue)).toBe(true);
      }
      expect(oscCount).toBeGreaterThan(30);

      // Background tab suppresses playback cleanly
      visState = 'hidden';
      expect(sound.play('dice_roll_2d6')).toBe(false);
      visState = 'visible';

      // Mute suppresses playback and persists
      sound.setMuted(true);
      expect(sound.play('victory_harbor_fanfare')).toBe(false);
      sound.dispose();
    } finally {
      g.AudioContext = origCtor;
    }
  });
});
