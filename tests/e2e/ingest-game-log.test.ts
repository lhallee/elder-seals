import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  ingestGameLogFromIssue,
  verifyAndReplayTelemetryRecord,
  type VerifiedGameSummaryRow,
} from '../../scripts/ingest-game-log';
import { applyAction, assertInvariants, createGame, getLegalActions } from '../../src/engine';
import type { GameAction, SetupConfig } from '../../src/engine/types';
import { formatGithubIssueBody } from '../../src/telemetry/githubSubmit';
import { GameTelemetryRecorder } from '../../src/telemetry/recorder';
import { isValidTelemetryRecord, type GameTelemetryRecord } from '../../src/telemetry/types';

function playDeterministicRecordedGame(
  seed: number,
  gameId: string,
): GameTelemetryRecord {
  const setup: SetupConfig = {
    seed,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Eleanor' },
      { investigatorId: 'physician', displayName: 'Arthur' },
      { investigatorId: 'chauffeur', displayName: 'Caleb' },
      { investigatorId: 'slayer', displayName: 'Maren' },
    ],
  };

  const initial = createGame(setup);
  let state = initial.state;
  assertInvariants(state);

  const recorder = new GameTelemetryRecorder();
  const baseTime = Date.parse('2026-12-31T18:00:00.000Z');
  recorder.beginGame({
    gameId,
    mode: 'solo',
    initialState: state,
    setup,
    startedAtMs: baseTime,
  });

  // Deterministic action policy that drives a real 4-investigator game to completion.
  let stepCount = 0;
  while (state.outcome.status === 'ongoing' && stepCount < 1500) {
    const legal = getLegalActions(state);
    expect(legal.length).toBeGreaterThan(0);

    // Prefer advancing phases / resolving prompts / ending actions quickly so the test stays fast
    // while still taking genuine walk/defeat actions on turn 1.
    const chosen =
      (stepCount < 4
        ? legal.find((l) => l.category === 'walk' || l.category === 'defeat_cultist')
        : undefined) ??
      legal.find((l) => l.category === 'resolve_prompt') ??
      legal.find((l) => l.category === 'advance_phase') ??
      legal.find((l) => l.category === 'end_actions') ??
      legal[0]!;

    const preState = state;
    const result = applyAction(preState, chosen.action);
    state = result.state;
    assertInvariants(state);
    recorder.recordAction({
      preState,
      postState: state,
      action: chosen.action,
      timestampMs: baseTime + (stepCount + 1) * 1000,
    });
    stepCount += 1;
  }

  expect(state.outcome.status).not.toBe('ongoing');
  const record = recorder.finalize(state, baseTime + (stepCount + 5) * 1000);
  expect(record).not.toBeNull();
  return record!;
}

describe('GitHub Game-Log Verification & Ingestion Pipeline (scripts/ingest-game-log.ts)', () => {
  const tempDirs: string[] = [];

  function makeTempRepo(): string {
    const dir = mkdtempSync(join(tmpdir(), 'elder-seals-ingest-'));
    tempDirs.push(dir);
    return dir;
  }

  afterEach(() => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  });

  it('replays a real recorded 4-investigator game, writes JSONL + replay JSON, and deduplicates by gameId', () => {
    const repoRoot = makeTempRepo();
    const record = playDeterministicRecordedGame(20261231, 'es_20261231_valid001');
    const issueBody = formatGithubIssueBody(record);

    const first = ingestGameLogFromIssue({
      issueBody,
      issueNumber: 42,
      repoRoot,
      verifiedAt: '2026-12-31T19:00:00.000Z',
    });

    expect(first.status).toBe('ingested');
    expect(first.closeReason).toBe('completed');
    expect(first.error).toBeNull();
    expect(first.gameId).toBe('es_20261231_valid001');
    expect(first.replayFile).toBe('data/replays/2026-12-31_es_20261231_valid001.json');
    expect(first.commentMarkdown).toContain('Verified Game Log Ingested');

    // Verify flat JSONL row
    const jsonlPath = join(repoRoot, 'data', 'games.jsonl');
    expect(existsSync(jsonlPath)).toBe(true);
    const lines = readFileSync(jsonlPath, 'utf8')
      .trim()
      .split(/\r?\n/);
    expect(lines).toHaveLength(1);
    const row = JSON.parse(lines[0]!) as VerifiedGameSummaryRow;
    expect(row.gameId).toBe(record.gameId);
    expect(row.outcome).toBe(record.outcome);
    expect(row.lossReason).toBe(record.lossReason);
    expect(row.playerCount).toBe(4);
    expect(row.turnsPlayed).toBe(record.turnsPlayed);
    expect(row.totalActions).toBe(record.totalActions);
    expect(row.gatesSealed).toBe(record.gatesSealed);
    expect(row.oldOnesAwakened).toBe(record.oldOnesAwakened);
    expect(row.allowUndo).toBe(true);
    expect(row.winnableDealsOnly).toBe(true);
    expect(row.replayFile).toBe(first.replayFile);
    expect(row.issueNumber).toBe(42);

    // Verify full replay JSON
    const replayPath = join(repoRoot, first.replayFile!);
    expect(existsSync(replayPath)).toBe(true);
    const archivedReplay = JSON.parse(readFileSync(replayPath, 'utf8')) as unknown;
    expect(isValidTelemetryRecord(archivedReplay)).toBe(true);

    // Re-submitting identical gameId deduplicates cleanly without modifying games.jsonl
    const duplicate = ingestGameLogFromIssue({
      issueBody,
      issueNumber: 43,
      repoRoot,
      verifiedAt: '2026-12-31T19:05:00.000Z',
    });
    expect(duplicate.status).toBe('duplicate');
    expect(duplicate.closeReason).toBe('completed');
    const linesAfterDup = readFileSync(jsonlPath, 'utf8')
      .trim()
      .split(/\r?\n/);
    expect(linesAfterDup).toHaveLength(1);

    // Explicit winnableDealsOnly: false is preserved in games.jsonl
    const rawRngRecord: GameTelemetryRecord = {
      ...playDeterministicRecordedGame(20261231, 'es_20261231_rawrng01'),
      winnableDealsOnly: false,
    };
    const second = ingestGameLogFromIssue({
      issueBody: formatGithubIssueBody(rawRngRecord),
      issueNumber: 44,
      repoRoot,
      verifiedAt: '2026-12-31T19:10:00.000Z',
    });
    expect(second.status).toBe('ingested');
    expect(second.summaryRow?.winnableDealsOnly).toBe(false);
  });

  it('rejects a tampered action trace with an illegal move without writing to data/', () => {
    const repoRoot = makeTempRepo();
    const record = playDeterministicRecordedGame(90125, 'es_20261231_tamper01');

    // Inject an illegal action (attempting to seal a gate from union_station on step 0)
    const illegalAction: GameAction = { type: 'seal_gate', discardCardUids: [] };
    const tampered: GameTelemetryRecord = {
      ...record,
      actions: record.actions.map((step, idx) =>
        idx === 0 ? { ...step, action: illegalAction } : step,
      ),
    };

    const outcome = ingestGameLogFromIssue({
      issueBody: formatGithubIssueBody(tampered),
      issueNumber: 99,
      repoRoot,
    });

    expect(outcome.status).toBe('invalid');
    expect(outcome.closeReason).toBe('not_planned');
    expect(outcome.error).toMatch(/Illegal action at step 0/i);
    expect(outcome.commentMarkdown).toContain('Game Log Verification Failed');
    expect(existsSync(join(repoRoot, 'data', 'games.jsonl'))).toBe(false);
    expect(existsSync(join(repoRoot, 'data', 'replays'))).toBe(false);
  });

  it('rejects spoofed victory/metrics metadata on a genuine defeat replay', () => {
    const record = playDeterministicRecordedGame(44201, 'es_20261231_spoof001');
    expect(record.outcome).toBe('defeat');

    const spoofedVictory: GameTelemetryRecord = {
      ...record,
      outcome: 'victory',
      lossReason: null,
      gatesSealed: 4,
    };

    const result = verifyAndReplayTelemetryRecord(spoofedVictory);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toMatch(/Outcome mismatch/i);
    }
  });

  it('rejects path-traversal gameIds and in_progress snapshots safely', () => {
    const repoRoot = makeTempRepo();
    const record = playDeterministicRecordedGame(7711, 'es_20261231_safe0001');

    const traversal = ingestGameLogFromIssue({
      issueBody: formatGithubIssueBody({ ...record, gameId: '../../pwned' }),
      repoRoot,
    });
    expect(traversal.status).toBe('invalid');
    expect(traversal.closeReason).toBe('not_planned');
    expect(traversal.error).toMatch(/Invalid gameId/i);

    const truncated: GameTelemetryRecord = {
      ...record,
      gameId: 'es_20261231_inprog01',
      outcome: 'in_progress',
      lossReason: null,
      actions: record.actions.slice(0, 2),
      totalActions: 2,
    };
    const inProgress = ingestGameLogFromIssue({
      issueBody: formatGithubIssueBody(truncated),
      repoRoot,
    });
    expect(inProgress.status).toBe('invalid');
    expect(inProgress.closeReason).toBe('not_planned');
    expect(inProgress.error).toMatch(/Only completed games/i);
  });
});
