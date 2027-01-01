/**
 * Verified GitHub Game-Log Ingestion & Deterministic Replay Pipeline.
 *
 * Extracts a `GameTelemetryRecord` JSON block from a GitHub Issue labeled
 * `game-log`, deterministically replays `setup + actions` through the real
 * rules engine (`createGame`, `applyAction`, `assertInvariants`), verifies
 * every action was legal and reproduces the exact reported outcome/metrics,
 * deduplicates by `gameId`, appends a flat data-science row to
 * `data/games.jsonl`, and writes the full replay trace to
 * `data/replays/<YYYY-MM-DD>_<gameId>.json`.
 */

import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { applyAction, assertInvariants, createGame } from '../src/engine';
import type { GameState, LossReason, SetupConfig } from '../src/engine/types';
import { extractBoardFeatures } from '../src/telemetry/recorder';
import {
  isValidTelemetryRecord,
  stripLocalTelemetryReceipt,
  TELEMETRY_SCHEMA_VERSION,
  type GameTelemetryRecord,
} from '../src/telemetry/types';

export const SAFE_GAME_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$/;
export const MAX_REPLAY_ACTIONS = 5000;

export interface VerifiedReplayStats {
  readonly outcome: 'victory' | 'defeat';
  readonly lossReason: LossReason | null;
  readonly turnsPlayed: number;
  readonly totalActions: number;
  readonly gatesSealed: number;
  readonly oldOnesAwakened: number;
  readonly insaneAtEnd: number;
  readonly totalSanityAtEnd: number;
  readonly dreadRisingDrawn: number;
  readonly cultistsLeft: number;
  readonly shoggothsLeft: number;
  readonly playerDeckLeft: number;
  readonly actionCountsByType: Readonly<Record<string, number>>;
  readonly finalState: GameState;
}

export type ReplayVerificationResult =
  | {
      readonly ok: true;
      readonly record: GameTelemetryRecord;
      readonly stats: VerifiedReplayStats;
    }
  | {
      readonly ok: false;
      readonly error: string;
    };

export interface VerifiedGameSummaryRow {
  readonly schemaVersion: typeof TELEMETRY_SCHEMA_VERSION;
  readonly gameId: string;
  readonly startedAt: string;
  readonly finishedAt: string | null;
  readonly verifiedAt: string;
  readonly issueNumber: number | null;
  readonly durationSeconds: number;
  readonly mode: GameTelemetryRecord['mode'];
  readonly difficulty: GameTelemetryRecord['difficulty'];
  readonly playerCount: GameTelemetryRecord['playerCount'];
  readonly seed: number;
  readonly allowUndo: boolean;
  readonly winnableDealsOnly: boolean;
  readonly investigators: readonly string[];
  readonly oldOneDeckOrder: readonly string[];
  readonly outcome: 'victory' | 'defeat';
  readonly victory: boolean;
  readonly lossReason: LossReason | null;
  readonly turnsPlayed: number;
  readonly totalActions: number;
  readonly avgActionsPerTurn: number;
  readonly gatesSealed: number;
  readonly oldOnesAwakened: number;
  readonly insaneAtEnd: number;
  readonly totalSanityAtEnd: number;
  readonly dreadRisingDrawn: number;
  readonly cultistsLeft: number;
  readonly shoggothsLeft: number;
  readonly playerDeckLeft: number;
  readonly actionCountsByType: Readonly<Record<string, number>>;
  readonly replayFile: string;
}

export interface IngestOutcome {
  readonly status: 'ingested' | 'duplicate' | 'invalid';
  readonly closeReason: 'completed' | 'not_planned';
  readonly gameId: string | null;
  readonly replayFile: string | null;
  readonly summaryRow: VerifiedGameSummaryRow | null;
  readonly error: string | null;
  readonly commentMarkdown: string;
}

export interface IngestIssueOptions {
  readonly issueBody: string;
  readonly issueNumber?: number | null;
  readonly repoRoot: string;
  readonly verifiedAt?: string;
}

function shallowStringArrayEqual(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function countsRecordEqual(
  a: Readonly<Record<string, number>>,
  b: Readonly<Record<string, number>>,
): boolean {
  const keysA = Object.keys(a).filter((k) => (a[k] ?? 0) !== 0).sort();
  const keysB = Object.keys(b).filter((k) => (b[k] ?? 0) !== 0).sort();
  if (!shallowStringArrayEqual(keysA, keysB)) return false;
  for (const key of keysA) {
    if (a[key] !== b[key]) return false;
  }
  return true;
}

/**
 * Extracts a JSON payload from a GitHub Issue body (preferring fenced ` ```json `
 * blocks, falling back to a generic code fence or a raw JSON object).
 */
export function extractTelemetryJsonFromIssueBody(
  issueBody: string,
): { readonly ok: true; readonly payload: unknown } | { readonly ok: false; readonly error: string } {
  const trimmed = issueBody.trim();
  if (trimmed.length === 0) {
    return { ok: false, error: 'Issue body is empty; expected a fenced ```json telemetry block.' };
  }

  const candidates: string[] = [];
  const jsonFenceRe = /```(?:json|JSON)[ \t]*\r?\n([\s\S]*?)\r?\n```/g;
  let match: RegExpExecArray | null;
  while ((match = jsonFenceRe.exec(trimmed)) !== null) {
    if (match[1] !== undefined) {
      candidates.push(match[1].trim());
    }
  }

  if (candidates.length === 0) {
    const genericFenceRe = /```[ \t]*\r?\n([\s\S]*?)\r?\n```/g;
    while ((match = genericFenceRe.exec(trimmed)) !== null) {
      if (match[1] !== undefined) {
        candidates.push(match[1].trim());
      }
    }
  }

  if (candidates.length === 0 && trimmed.startsWith('{') && trimmed.endsWith('}')) {
    candidates.push(trimmed);
  }

  if (candidates.length === 0) {
    return {
      ok: false,
      error: 'No JSON code block found in issue body. Wrap the exported GameTelemetryRecord in ```json ... ``` fences.',
    };
  }

  let lastParseError = 'Invalid JSON payload.';
  for (const raw of candidates) {
    try {
      const parsed: unknown = JSON.parse(raw);
      return { ok: true, payload: parsed };
    } catch (err) {
      lastParseError = err instanceof Error ? err.message : String(err);
    }
  }

  return {
    ok: false,
    error: `Failed to parse JSON block in issue body: ${lastParseError}`,
  };
}

function validateSetupConfig(setup: SetupConfig, record: GameTelemetryRecord): string | null {
  if (typeof setup.seed !== 'number' || !Number.isFinite(setup.seed)) {
    return 'setup.seed must be a finite number.';
  }
  if (setup.seed !== record.seed) {
    return `setup.seed (${String(setup.seed)}) does not match record.seed (${String(record.seed)}).`;
  }
  if (setup.difficulty !== record.difficulty) {
    return `setup.difficulty (${String(setup.difficulty)}) does not match record.difficulty (${String(record.difficulty)}).`;
  }
  if (!Array.isArray(setup.players) || setup.players.length !== record.playerCount) {
    return `setup.players length must equal playerCount (${String(record.playerCount)}).`;
  }
  const setupIds = setup.players.map((p) => p?.investigatorId);
  if (!shallowStringArrayEqual(setupIds, record.investigators)) {
    return `setup.players investigators [${setupIds.join(', ')}] do not match record.investigators [${record.investigators.join(', ')}].`;
  }
  return null;
}

/**
 * Deterministically replays `record.setup` + `record.actions` through the real
 * Elder Seals rules engine and checks every invariant and summary field.
 */
export function verifyAndReplayTelemetryRecord(rawPayload: unknown): ReplayVerificationResult {
  if (!isValidTelemetryRecord(rawPayload)) {
    return {
      ok: false,
      error: 'Payload does not match GameTelemetryRecord v1 schema.',
    };
  }

  const record = stripLocalTelemetryReceipt(rawPayload);

  if (!SAFE_GAME_ID_PATTERN.test(record.gameId)) {
    return {
      ok: false,
      error: `Invalid gameId "${record.gameId}": must match ${SAFE_GAME_ID_PATTERN.source}.`,
    };
  }

  if (record.outcome === 'in_progress') {
    return {
      ok: false,
      error: 'Only completed games ("victory" or "defeat") can be ingested into the verified dataset; received "in_progress".',
    };
  }

  if (record.actions.length > MAX_REPLAY_ACTIONS) {
    return {
      ok: false,
      error: `Action trace length (${String(record.actions.length)}) exceeds safety cap (${String(MAX_REPLAY_ACTIONS)}).`,
    };
  }

  if (record.totalActions !== record.actions.length) {
    return {
      ok: false,
      error: `Reported totalActions (${String(record.totalActions)}) does not match actions.length (${String(record.actions.length)}).`,
    };
  }

  const setupError = validateSetupConfig(record.setup, record);
  if (setupError !== null) {
    return { ok: false, error: setupError };
  }

  let state: GameState;
  try {
    const initial = createGame(record.setup);
    state = initial.state;
    assertInvariants(state);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    return { ok: false, error: `Engine initialization failed for setup: ${detail}` };
  }

  const replayedOldOnes = state.oldOneTrack.map((slot) => slot.oldOneId);
  if (!shallowStringArrayEqual(replayedOldOnes, record.oldOneDeckOrder)) {
    return {
      ok: false,
      error: `Initial Old One deck order mismatch: engine produced [${replayedOldOnes.join(', ')}] but record reported [${record.oldOneDeckOrder.join(', ')}].`,
    };
  }

  const replayedActionCounts: Record<string, number> = {};

  for (let i = 0; i < record.actions.length; i += 1) {
    const step = record.actions[i];
    if (!step || typeof step !== 'object' || typeof step.action !== 'object' || step.action === null) {
      return { ok: false, error: `Malformed action step at index ${String(i)}.` };
    }
    if (step.stepIndex !== i) {
      return {
        ok: false,
        error: `Non-contiguous stepIndex at index ${String(i)}: got ${String(step.stepIndex)}.`,
      };
    }
    if (state.outcome.status !== 'ongoing') {
      return {
        ok: false,
        error: `Unexpected trailing action at step ${String(i)} after game already ended (${state.outcome.status}).`,
      };
    }
    if (step.turn !== state.turnNumber || step.phase !== state.turnPhase) {
      return {
        ok: false,
        error: `Step ${String(i)} metadata mismatch: engine is at turn ${String(state.turnNumber)} (${state.turnPhase}), but log reported turn ${String(step.turn)} (${String(step.phase)}).`,
      };
    }

    try {
      const result = applyAction(state, step.action);
      state = result.state;
      assertInvariants(state);
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      const actionType =
        typeof (step.action as { type?: unknown }).type === 'string'
          ? (step.action as { type: string }).type
          : 'unknown';
      return {
        ok: false,
        error: `Illegal action at step ${String(i)} (turn ${String(state.turnNumber)}, phase ${state.turnPhase}, type "${actionType}"): ${detail}`,
      };
    }

    const actionType = step.action.type;
    replayedActionCounts[actionType] = (replayedActionCounts[actionType] ?? 0) + 1;
  }

  const replayedOutcome: 'victory' | 'defeat' | 'in_progress' =
    state.outcome.status === 'won'
      ? 'victory'
      : state.outcome.status === 'lost'
        ? 'defeat'
        : 'in_progress';
  const replayedLossReason: LossReason | null =
    state.outcome.status === 'lost' ? state.outcome.reason : null;

  if (replayedOutcome === 'in_progress') {
    return {
      ok: false,
      error: `Replaying all ${String(record.actions.length)} actions did not reach a terminal game_over state (still ongoing at turn ${String(state.turnNumber)}, phase ${state.turnPhase}).`,
    };
  }

  if (replayedOutcome !== record.outcome) {
    return {
      ok: false,
      error: `Outcome mismatch: engine replay ended in "${replayedOutcome}", but log reported "${record.outcome}".`,
    };
  }

  if (replayedLossReason !== record.lossReason) {
    return {
      ok: false,
      error: `lossReason mismatch: engine replay produced "${String(replayedLossReason)}", but log reported "${String(record.lossReason)}".`,
    };
  }

  const finalFeatures = extractBoardFeatures(state);

  if (finalFeatures.gatesSealed !== record.gatesSealed) {
    return {
      ok: false,
      error: `gatesSealed mismatch: engine replay sealed ${String(finalFeatures.gatesSealed)}, but log reported ${String(record.gatesSealed)}.`,
    };
  }

  if (finalFeatures.oldOnesAwakened !== record.oldOnesAwakened) {
    return {
      ok: false,
      error: `oldOnesAwakened mismatch: engine replay awakened ${String(finalFeatures.oldOnesAwakened)}, but log reported ${String(record.oldOnesAwakened)}.`,
    };
  }

  if (state.turnNumber !== record.turnsPlayed) {
    return {
      ok: false,
      error: `turnsPlayed mismatch: engine replay reached turn ${String(state.turnNumber)}, but log reported ${String(record.turnsPlayed)}.`,
    };
  }

  if (finalFeatures.insaneCount !== record.insaneAtEnd) {
    return {
      ok: false,
      error: `insaneAtEnd mismatch: engine replay ended with ${String(finalFeatures.insaneCount)} insane, but log reported ${String(record.insaneAtEnd)}.`,
    };
  }

  if (
    state.cultistSupply !== record.finalSupply.cultistsLeft ||
    state.shoggothSupply !== record.finalSupply.shoggothsLeft ||
    state.playerDeck.length !== record.finalSupply.playerDeckLeft
  ) {
    return {
      ok: false,
      error: `finalSupply mismatch: engine replay ended with cultists=${String(state.cultistSupply)}, shoggoths=${String(state.shoggothSupply)}, deck=${String(state.playerDeck.length)}, but log reported cultists=${String(record.finalSupply.cultistsLeft)}, shoggoths=${String(record.finalSupply.shoggothsLeft)}, deck=${String(record.finalSupply.playerDeckLeft)}.`,
    };
  }

  if (!countsRecordEqual(replayedActionCounts, record.actionCountsByType)) {
    return {
      ok: false,
      error: 'actionCountsByType does not match the replayed action stream.',
    };
  }

  return {
    ok: true,
    record,
    stats: {
      outcome: replayedOutcome,
      lossReason: replayedLossReason,
      turnsPlayed: state.turnNumber,
      totalActions: record.actions.length,
      gatesSealed: finalFeatures.gatesSealed,
      oldOnesAwakened: finalFeatures.oldOnesAwakened,
      insaneAtEnd: finalFeatures.insaneCount,
      totalSanityAtEnd: finalFeatures.totalSanity,
      dreadRisingDrawn: finalFeatures.dreadRisingDrawn,
      cultistsLeft: state.cultistSupply,
      shoggothsLeft: state.shoggothSupply,
      playerDeckLeft: state.playerDeck.length,
      actionCountsByType: replayedActionCounts,
      finalState: state,
    },
  };
}

export function formatReplayRelativePath(record: GameTelemetryRecord, fallbackIsoDate: string): string {
  const source = record.finishedAt ?? record.startedAt;
  const dateMatch = /^(\d{4}-\d{2}-\d{2})/.exec(source);
  const datePart = dateMatch?.[1] ?? fallbackIsoDate.slice(0, 10);
  return `data/replays/${datePart}_${record.gameId}.json`;
}

export function readExistingGameIds(jsonlPath: string): Set<string> {
  const ids = new Set<string>();
  if (!existsSync(jsonlPath)) {
    return ids;
  }
  const content = readFileSync(jsonlPath, 'utf8');
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0) continue;
    try {
      const parsed = JSON.parse(line) as { gameId?: unknown };
      if (typeof parsed.gameId === 'string' && parsed.gameId.length > 0) {
        ids.add(parsed.gameId);
      }
    } catch {
      // Ignore malformed lines if any exist.
    }
  }
  return ids;
}

export function buildVerifiedSummaryRow(
  record: GameTelemetryRecord,
  stats: VerifiedReplayStats,
  replayFile: string,
  verifiedAt: string,
  issueNumber: number | null,
): VerifiedGameSummaryRow {
  const avgActionsPerTurn =
    stats.turnsPlayed > 0
      ? Math.round((stats.totalActions / stats.turnsPlayed) * 100) / 100
      : stats.totalActions;

  return {
    schemaVersion: TELEMETRY_SCHEMA_VERSION,
    gameId: record.gameId,
    startedAt: record.startedAt,
    finishedAt: record.finishedAt,
    verifiedAt,
    issueNumber,
    durationSeconds: record.durationSeconds,
    mode: record.mode,
    difficulty: record.difficulty,
    playerCount: record.playerCount,
    seed: record.seed,
    allowUndo: record.allowUndo ?? true,
    winnableDealsOnly: record.winnableDealsOnly ?? true,
    investigators: record.investigators,
    oldOneDeckOrder: record.oldOneDeckOrder,
    outcome: stats.outcome,
    victory: stats.outcome === 'victory',
    lossReason: stats.lossReason,
    turnsPlayed: stats.turnsPlayed,
    totalActions: stats.totalActions,
    avgActionsPerTurn,
    gatesSealed: stats.gatesSealed,
    oldOnesAwakened: stats.oldOnesAwakened,
    insaneAtEnd: stats.insaneAtEnd,
    totalSanityAtEnd: stats.totalSanityAtEnd,
    dreadRisingDrawn: stats.dreadRisingDrawn,
    cultistsLeft: stats.cultistsLeft,
    shoggothsLeft: stats.shoggothsLeft,
    playerDeckLeft: stats.playerDeckLeft,
    actionCountsByType: stats.actionCountsByType,
    replayFile,
  };
}

function buildSuccessComment(row: VerifiedGameSummaryRow): string {
  const outcomeDetail = row.lossReason ? `${row.outcome} (${row.lossReason})` : row.outcome;
  return [
    `### Verified Game Log Ingested: \`${row.gameId}\``,
    '',
    'Deterministic replay through `src/engine/` succeeded with 0 legality errors and 0 invariant violations.',
    '',
    '| Metric | Verified Value |',
    '| :--- | :--- |',
    `| Outcome | \`${outcomeDetail}\` |`,
    `| Mode / Difficulty | \`${row.mode}\` / \`${row.difficulty}\` (${String(row.playerCount)} investigators) |`,
    `| Investigators | ${row.investigators.join(', ')} |`,
    `| Turns / Actions | ${String(row.turnsPlayed)} turns / ${String(row.totalActions)} actions |`,
    `| Gates Sealed | ${String(row.gatesSealed)} / 4 |`,
    `| Old Ones Awakened | ${String(row.oldOnesAwakened)} |`,
    `| Insane at End | ${String(row.insaneAtEnd)} (total Sanity ${String(row.totalSanityAtEnd)}) |`,
    `| Supply Left | ${String(row.cultistsLeft)} cultists, ${String(row.shoggothsLeft)} shoggoths, ${String(row.playerDeckLeft)} deck cards |`,
    `| Replay File | \`${row.replayFile}\` |`,
    '',
    'Summary row appended to `data/games.jsonl`.',
  ].join('\n');
}

function buildDuplicateComment(gameId: string): string {
  return [
    `### Duplicate Game Log Skipped: \`${gameId}\``,
    '',
    `A verified record with \`gameId\` \`${gameId}\` already exists in \`data/games.jsonl\`.`,
    'No files were modified.',
  ].join('\n');
}

function buildInvalidComment(error: string): string {
  return [
    '### Game Log Verification Failed',
    '',
    'This submission could not be verified by deterministic replay through `src/engine/` and was **not** added to `data/`.',
    '',
    `**Validation error:** ${error}`,
  ].join('\n');
}

/**
 * End-to-end ingestion entry point for a GitHub Issue body.
 */
export function ingestGameLogFromIssue(options: IngestIssueOptions): IngestOutcome {
  const verifiedAt = options.verifiedAt ?? new Date().toISOString();
  const issueNumber = options.issueNumber ?? null;

  const extracted = extractTelemetryJsonFromIssueBody(options.issueBody);
  if (!extracted.ok) {
    return {
      status: 'invalid',
      closeReason: 'not_planned',
      gameId: null,
      replayFile: null,
      summaryRow: null,
      error: extracted.error,
      commentMarkdown: buildInvalidComment(extracted.error),
    };
  }

  const verified = verifyAndReplayTelemetryRecord(extracted.payload);
  if (!verified.ok) {
    return {
      status: 'invalid',
      closeReason: 'not_planned',
      gameId: null,
      replayFile: null,
      summaryRow: null,
      error: verified.error,
      commentMarkdown: buildInvalidComment(verified.error),
    };
  }

  const { record, stats } = verified;
  const dataDir = join(options.repoRoot, 'data');
  const jsonlPath = join(dataDir, 'games.jsonl');
  const existingIds = readExistingGameIds(jsonlPath);

  if (existingIds.has(record.gameId)) {
    return {
      status: 'duplicate',
      closeReason: 'completed',
      gameId: record.gameId,
      replayFile: null,
      summaryRow: null,
      error: null,
      commentMarkdown: buildDuplicateComment(record.gameId),
    };
  }

  const replayFile = formatReplayRelativePath(record, verifiedAt);
  const replayFullPath = join(options.repoRoot, replayFile);

  mkdirSync(dirname(replayFullPath), { recursive: true });
  mkdirSync(dataDir, { recursive: true });

  const archivedReplay = {
    ...record,
    verifiedAt,
    issueNumber,
  };
  writeFileSync(replayFullPath, `${JSON.stringify(archivedReplay, null, 2)}\n`, 'utf8');

  const summaryRow = buildVerifiedSummaryRow(record, stats, replayFile, verifiedAt, issueNumber);
  appendFileSync(jsonlPath, `${JSON.stringify(summaryRow)}\n`, 'utf8');

  return {
    status: 'ingested',
    closeReason: 'completed',
    gameId: record.gameId,
    replayFile,
    summaryRow,
    error: null,
    commentMarkdown: buildSuccessComment(summaryRow),
  };
}

// ---------------------------------------------------------------------------
// CLI Runner (GitHub Actions + local verification)
// ---------------------------------------------------------------------------

function parseCliArgs(argv: readonly string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg && arg.startsWith('--')) {
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) {
        out[arg.slice(2)] = next;
        i += 1;
      } else {
        out[arg.slice(2)] = 'true';
      }
    }
  }
  return out;
}

function writeGithubOutputs(outcome: IngestOutcome): void {
  const outputPath = process.env.GITHUB_OUTPUT;
  if (!outputPath) return;
  const lines = [
    `status=${outcome.status}`,
    `close_reason=${outcome.closeReason}`,
    `game_id=${outcome.gameId ?? ''}`,
    `replay_file=${outcome.replayFile ?? ''}`,
    `comment_ready=true`,
  ];
  appendFileSync(outputPath, `${lines.join('\n')}\n`, 'utf8');
}

function runCli(): void {
  const args = parseCliArgs(process.argv.slice(2));
  const repoRoot = resolve(args['repo-root'] ?? process.cwd());
  let issueBody = '';
  let issueNumber: number | null = null;

  if (args['github-event']) {
    const eventRaw = readFileSync(args['github-event'], 'utf8').replace(/^\uFEFF/, '');
    const event = JSON.parse(eventRaw) as {
      issue?: { body?: string; number?: number };
    };
    issueBody = event.issue?.body ?? '';
    issueNumber = typeof event.issue?.number === 'number' ? event.issue.number : null;
  } else if (args['issue-file']) {
    issueBody = readFileSync(args['issue-file'], 'utf8').replace(/^\uFEFF/, '');
    if (args['issue-number']) {
      const parsedNum = Number(args['issue-number']);
      issueNumber = Number.isFinite(parsedNum) ? parsedNum : null;
    }
  } else {
    throw new Error('Provide --github-event <path> or --issue-file <path>.');
  }

  const outcome = ingestGameLogFromIssue({
    issueBody,
    issueNumber,
    repoRoot,
  });

  if (args['result-out']) {
    mkdirSync(dirname(resolve(args['result-out'])), { recursive: true });
    writeFileSync(args['result-out'], `${JSON.stringify(outcome, null, 2)}\n`, 'utf8');
  }
  if (args['comment-out']) {
    mkdirSync(dirname(resolve(args['comment-out'])), { recursive: true });
    writeFileSync(args['comment-out'], `${outcome.commentMarkdown}\n`, 'utf8');
  }

  writeGithubOutputs(outcome);
  console.log(
    JSON.stringify({
      status: outcome.status,
      closeReason: outcome.closeReason,
      gameId: outcome.gameId,
      replayFile: outcome.replayFile,
      error: outcome.error,
    }),
  );
}

const isDirectExecution = (() => {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return resolve(entry) === resolve(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
})();

if (isDirectExecution) {
  runCli();
}
