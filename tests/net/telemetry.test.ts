import { describe, expect, it, vi } from 'vitest';
import { applyAction, assertInvariants, createGame, getLegalActions } from '../../src/engine';
import type { GameState, LegalAction } from '../../src/engine/types';
import {
  liveEngineAdapter,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
} from '../../src/net';
import {
  buildGithubIssueSubmission,
  clearGithubUploadToken,
  deleteRecordFromArchive,
  exportArchiveJsonl,
  exportRecordJson,
  extractBoardFeatures,
  GameTelemetryRecorder,
  getGithubUploadToken,
  hasGithubUploadToken,
  isValidTelemetryRecord,
  loadTelemetryArchive,
  markRecordSubmittedInArchive,
  MAX_ARCHIVED_GAMES,
  MAX_GITHUB_ISSUE_URL_LENGTH,
  saveRecordToArchive,
  setGithubUploadToken,
  submitRecordToGithubApi,
  TELEMETRY_GITHUB_LABEL,
  TELEMETRY_GITHUB_REPO,
  type GameTelemetryRecord,
} from '../../src/telemetry';
import { MemoryStorage } from './testHelpers';

function pickDeterministicAction(legal: readonly LegalAction[]): LegalAction {
  return (
    legal.find((l) => l.category === 'resolve_prompt') ??
    legal.find((l) => l.category === 'advance_phase') ??
    legal.find((l) => l.category === 'end_actions') ??
    legal[0]!
  );
}

describe('Solo 4-Investigator Support & Data-Science Telemetry Pipeline', () => {
  it('runs a full 4-investigator Solo game to completion, records every action, and deterministically replays identically through src/engine/', async () => {
    const storage = new MemoryStorage();
    const transport = new LocalGameTransport({
      mode: 'solo',
      playerId: 'plr_solo4',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      difficulty: 'standard',
      targetPlayerCount: 2,
      storage,
    });

    // Resize smoothly 2 -> 3 -> 4 investigators
    transport.updateLobbySettings({ targetPlayerCount: 3 });
    expect(transport.getLocalSeats()).toHaveLength(3);
    transport.updateLobbySettings({ targetPlayerCount: 4 });
    expect(transport.getLocalSeats()).toHaveLength(4);

    transport.setLocalSeats([
      { name: 'Logan (Detective)', investigatorId: 'investigator' },
      { name: 'Logan (Physician)', investigatorId: 'physician' },
      { name: 'Logan (Harpooner)', investigatorId: 'slayer' },
      { name: 'Logan (Driver)', investigatorId: 'chauffeur' },
    ]);

    const recorder = new GameTelemetryRecorder();
    let prevState: GameState | null = null;
    const seenActiveIndices = new Set<number>();

    transport.subscribe('stateUpdated', (payload) => {
      seenActiveIndices.add(payload.state.activePlayerIndex);
      if (payload.stateSeq === 1 && !payload.appliedAction) {
        recorder.beginGame({
          gameId: 'es_20261231_solo4test',
          mode: 'solo',
          initialState: payload.state,
          startedAtMs: 1700000000000,
        });
      } else if (payload.appliedAction && prevState) {
        recorder.recordAction({
          preState: prevState,
          postState: payload.state,
          action: payload.appliedAction,
          timestampMs: 1700000000000 + recorder.getActionCount() * 1000,
        });
      }
      prevState = payload.state;
    });

    expect(transport.startGame({ seed: 19264 }).ok).toBe(true);
    const assigned = transport.getLobby().players[0]?.assignedInvestigatorIds;
    expect(assigned).toEqual(['investigator', 'physician', 'slayer', 'chauffeur']);

    // Drive full 4-investigator solo game until terminal outcome
    let guard = 0;
    while (guard < 400) {
      const live = transport.getLatestState()!.state;
      if (live.outcome.status !== 'ongoing') break;
      const legal = getLegalActions(live);
      expect(legal.length).toBeGreaterThan(0);
      const chosen = pickDeterministicAction(legal);
      const res = await transport.sendAction(chosen.action);
      expect(res.ok).toBe(true);
      guard += 1;
    }

    const finalState = transport.getLatestState()!.state;
    expect(finalState.outcome.status).not.toBe('ongoing');
    // Confirmed cycling through all 4 solo investigators
    expect([...seenActiveIndices].sort()).toEqual([0, 1, 2, 3]);

    const record = recorder.finalize(finalState, 1700000000000 + guard * 1000);
    expect(record).not.toBeNull();
    expect(isValidTelemetryRecord(record)).toBe(true);
    expect(record!.playerCount).toBe(4);
    expect(record!.investigators).toEqual(['investigator', 'physician', 'slayer', 'chauffeur']);
    expect(record!.oldOneDeckOrder).toHaveLength(7);
    expect(record!.oldOneDeckOrder[6]).toBe('cthulhu');
    expect(record!.totalActions).toBe(record!.actions.length);
    expect(record!.totalActions).toBeGreaterThan(10);

    // Deterministic CI Replay Verification through REAL src/engine/!
    let replayState = createGame(record!.setup).state;
    assertInvariants(replayState);
    for (const step of record!.actions) {
      expect(extractBoardFeatures(replayState)).toEqual(step.preFeatures);
      replayState = applyAction(replayState, step.action).state;
      assertInvariants(replayState);
      expect(extractBoardFeatures(replayState)).toEqual(step.postFeatures);
    }

    const expectedOutcome = replayState.outcome.status === 'won' ? 'victory' : 'defeat';
    expect(record!.outcome).toBe(expectedOutcome);
    expect(record!.lossReason).toBe(
      replayState.outcome.status === 'lost' ? replayState.outcome.reason : null,
    );
    expect(record!.turnsPlayed).toBe(replayState.turnNumber);
    expect(record!.finalSupply).toEqual({
      cultistsLeft: replayState.cultistSupply,
      shoggothsLeft: replayState.shoggothSupply,
      playerDeckLeft: replayState.playerDeck.length,
    });

    transport.dispose();
  });

  it('captures identical action telemetry across 2-player online Host and Guest via appliedAction', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-5510',
      playerId: 'h1',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      difficulty: 'introductory',
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-5510',
      playerId: 'g1',
      playerName: 'Friend',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });

    const hostRec = new GameTelemetryRecorder();
    const guestRec = new GameTelemetryRecorder();
    let prevHost: GameState | null = null;
    let prevGuest: GameState | null = null;

    host.subscribe('stateUpdated', (u) => {
      if (u.stateSeq === 1 && !u.appliedAction) {
        hostRec.beginGame({ gameId: 'es_sync_test', mode: 'online_host', initialState: u.state });
      } else if (u.appliedAction && prevHost) {
        hostRec.recordAction({ preState: prevHost, postState: u.state, action: u.appliedAction });
      }
      prevHost = u.state;
    });

    guest.subscribe('stateUpdated', (u) => {
      if (u.stateSeq === 1 && !u.appliedAction) {
        guestRec.beginGame({ gameId: 'es_sync_test', mode: 'online_guest', initialState: u.state });
      } else if (u.appliedAction && prevGuest) {
        guestRec.recordAction({ preState: prevGuest, postState: u.state, action: u.appliedAction });
      }
      prevGuest = u.state;
    });

    expect(host.startGame({ seed: 4242 }).ok).toBe(true);

    // Execute 6 actions alternating between Host and Guest turns
    for (let i = 0; i < 6; i += 1) {
      const live = host.getLatestState()!.state;
      if (live.outcome.status !== 'ongoing') break;
      const activeId = live.investigators[live.activePlayerIndex]!.id;
      const legal = getLegalActions(live, activeId);
      const chosen = pickDeterministicAction(legal.length > 0 ? legal : getLegalActions(live));
      const sender = activeId === 'investigator' ? host : guest;
      expect((await sender.sendAction(chosen.action)).ok).toBe(true);
    }

    const hostLog = hostRec.buildRecord()!;
    const guestLog = guestRec.buildRecord()!;
    expect(hostLog.actions.map((a) => a.action)).toEqual(guestLog.actions.map((a) => a.action));
    expect(hostLog.actions.length).toBeGreaterThanOrEqual(4);

    guest.dispose();
    host.dispose();
  });

  it('persists bounded localStorage archive and exports valid JSON & pandas/DuckDB JSONL', () => {
    const storage = new MemoryStorage();
    const { state } = createGame({
      seed: 101,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'physician', displayName: 'B' },
      ],
    });

    const makeRecord = (id: string, ts: number): GameTelemetryRecord => {
      const rec = new GameTelemetryRecorder();
      rec.beginGame({ gameId: id, mode: 'solo', initialState: state, startedAtMs: ts });
      return rec.finalize(state, ts + 5000)!;
    };

    const r1 = makeRecord('es_20261231_0001', 1700000001000);
    const r2 = makeRecord('es_20261231_0002', 1700000009000);

    saveRecordToArchive(r1, storage);
    saveRecordToArchive(r2, storage);

    const loaded = loadTelemetryArchive(storage);
    expect(loaded.map((r) => r.gameId)).toEqual(['es_20261231_0002', 'es_20261231_0001']);

    // Mark submitted attaches receipt locally, stripped cleanly on export
    markRecordSubmittedInArchive(
      'es_20261231_0002',
      { issueNumber: 12, issueUrl: 'https://github.com/lhallee/elder-seals/issues/12' },
      storage,
    );
    const updated = loadTelemetryArchive(storage);
    expect(updated[0]?.githubIssueNumber).toBe(12);

    const singleJson = exportRecordJson(updated[0]!);
    const parsedSingle = JSON.parse(singleJson) as Record<string, unknown>;
    expect(parsedSingle.githubIssueNumber).toBeUndefined();
    expect(parsedSingle.gameId).toBe('es_20261231_0002');

    const jsonl = exportArchiveJsonl(updated);
    const lines = jsonl.split('\n');
    expect(lines).toHaveLength(2);
    for (const line of lines) {
      const obj = JSON.parse(line) as Record<string, unknown>;
      expect(isValidTelemetryRecord(obj)).toBe(true);
      expect(obj.githubIssueUrl).toBeUndefined();
    }

    // Delete archived entry cleanly
    const afterDelete = deleteRecordFromArchive('es_20261231_0001', storage);
    expect(afterDelete.map((r) => r.gameId)).toEqual(['es_20261231_0002']);

    // Bounded to MAX_ARCHIVED_GAMES
    expect(MAX_ARCHIVED_GAMES).toBe(200);
  });

  it('builds GitHub Issue URLs with fenced JSON, handles long-body clipboard fallback, and deduplicates PAT API uploads', async () => {
    const storage = new MemoryStorage();
    const { state } = createGame({
      seed: 333,
      difficulty: 'expert',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'slayer', displayName: 'B' },
      ],
    });

    const rec = new GameTelemetryRecorder();
    rec.beginGame({ gameId: 'es_20261231_gh01', mode: 'solo', initialState: state, startedAtMs: 1700000000000 });
    const smallRecord = rec.finalize(state, 1700000060000)!;

    // Small record fits directly inside issueUrl
    const sub = buildGithubIssueSubmission(smallRecord);
    expect(sub.title).toBe('[Game Log] in_progress | expert | 2P | 1T | es_20261231_gh01');
    expect(sub.issueUrl).toContain(`https://github.com/${TELEMETRY_GITHUB_REPO}/issues/new?`);
    expect(sub.issueUrl).toContain(`labels=${TELEMETRY_GITHUB_LABEL}`);
    expect(sub.needsClipboardCopy).toBe(false);

    // Extract fenced JSON block from markdown body (exact format CI parses)
    const match = /```json\n([\s\S]+?)\n```/.exec(sub.bodyText);
    expect(match).not.toBeNull();
    const extracted: unknown = JSON.parse(match![1]!);
    expect(isValidTelemetryRecord(extracted)).toBe(true);

    // Oversized record triggers needsClipboardCopy while keeping URL under limit
    const hugeActions = Array.from({ length: 120 }, (_, i) => ({
      stepIndex: i,
      turn: 1 + Math.floor(i / 4),
      phase: 'actions' as const,
      actorId: 'investigator' as const,
      action: { type: 'walk' as const, to: 'observatory_hill' as const },
      timestampMs: 1700000000000 + i * 1000,
      preFeatures: extractBoardFeatures(state),
      postFeatures: extractBoardFeatures(state),
    }));
    const bigRecord: GameTelemetryRecord = {
      ...smallRecord,
      gameId: 'es_20261231_gh_big',
      totalActions: hugeActions.length,
      actions: hugeActions,
    };
    const bigSub = buildGithubIssueSubmission(bigRecord);
    expect(bigSub.needsClipboardCopy).toBe(true);
    expect(bigSub.issueUrl.length).toBeLessThanOrEqual(MAX_GITHUB_ISSUE_URL_LENGTH);
    expect(bigSub.bodyText).toContain('"es_20261231_gh_big"');

    // Local PAT storage helpers
    expect(hasGithubUploadToken(storage)).toBe(false);
    setGithubUploadToken('github_pat_local_test_token', storage);
    expect(hasGithubUploadToken(storage)).toBe(true);
    expect(getGithubUploadToken(storage)).toBe('github_pat_local_test_token');

    // Mocked GitHub REST API submission + gameId deduplication
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          number: 42,
          html_url: 'https://github.com/lhallee/elder-seals/issues/42',
        }),
        { status: 201, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    const firstRes = await submitRecordToGithubApi(smallRecord, 'github_pat_local_test_token', {
      fetchFn: fetchMock,
      storage,
      now: () => 1700000100000,
    });
    expect(firstRes).toEqual({
      ok: true,
      issueNumber: 42,
      issueUrl: 'https://github.com/lhallee/elder-seals/issues/42',
      alreadyUploaded: false,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [endpoint, init] = fetchMock.mock.calls[0]!;
    expect(endpoint).toBe('https://api.github.com/repos/lhallee/elder-seals/issues');
    expect(init?.method).toBe('POST');
    const reqBody = JSON.parse(String(init?.body)) as { labels: string[]; title: string };
    expect(reqBody.labels).toEqual(['game-log']);
    expect(reqBody.title).toBe(sub.title);

    // Second submission for same gameId is deduplicated with ZERO extra HTTP requests
    const dupRes = await submitRecordToGithubApi(smallRecord, 'github_pat_local_test_token', {
      fetchFn: fetchMock,
      storage,
    });
    expect(dupRes).toEqual({
      ok: true,
      issueNumber: 42,
      issueUrl: 'https://github.com/lhallee/elder-seals/issues/42',
      alreadyUploaded: true,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // HTTP error returns clean error object without throwing
    const errFetch = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ message: 'Bad credentials' }), { status: 401 }),
    );
    const errRes = await submitRecordToGithubApi(bigRecord, 'bad_token', {
      fetchFn: errFetch,
      storage,
    });
    expect(errRes.ok).toBe(false);
    if (!errRes.ok) {
      expect(errRes.status).toBe(401);
      expect(errRes.error).toContain('Bad credentials');
    }

    clearGithubUploadToken(storage);
    expect(hasGithubUploadToken(storage)).toBe(false);
  });
});
