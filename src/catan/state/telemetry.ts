/**
 * Isles of Casco Replay Telemetry Recorder, Local Archive, and GitHub Issue
 * Archiving (`game: 'catan'`).
 *
 * - Tags every record explicitly with `game: 'catan'` and `labels: ['game-log', 'catan']`
 *   targeting `lhallee/elder-seals` so replays cleanly coexist alongside Elder Seals logs.
 * - Captures ONLY public/replayable setup + ordered actions (zero hidden-hand secrets
 *   or plaintext passphrases).
 * - Supports `disableTelemetry` in `useCatanController` so Tutorial Mode writes nothing.
 */

import type { StorageLike } from '../../auth/wardGate';
import { totalResources } from '../engine/catalog';
import type {
  BoardLayout,
  CatanAction,
  CatanGameState,
  CatanPhase,
  CatanSetupConfig,
  PlayerCount,
  PlayerIndex,
} from '../engine/types';
import {
  getCatanActionActorSeat,
  safeCatanStorageSetItem,
  type CatanGameMode,
} from '../net';

export const CATAN_TELEMETRY_SCHEMA_VERSION = 1 as const;
export const CATAN_TELEMETRY_GAME_TAG = 'catan' as const;
export const CATAN_TELEMETRY_GITHUB_REPO = 'lhallee/elder-seals' as const;
export const CATAN_TELEMETRY_GITHUB_LABELS = ['game-log', 'catan'] as const;
export const CATAN_TELEMETRY_ARCHIVE_KEY = 'isles_of_casco_telemetry_archive_v1';
export const CATAN_MAX_ARCHIVED_GAMES = 200;
export const CATAN_MAX_ISSUE_URL_LENGTH = 7200;

/** Shares the user's optional local-only fine-grained PAT across the Arcade Hub. */
const SHARED_GITHUB_PAT_KEY = 'elder_seals.github_upload_pat.v1';
const CATAN_GITHUB_UPLOADED_MAP_KEY = 'isles_of_casco.github_uploaded_games.v1';

export type CatanTelemetryOutcome = 'won' | 'in_progress';
export type CatanTelemetryUploadStatus = 'idle' | 'uploading' | 'uploaded' | 'error';

export interface CatanBoardFeatureSnapshot {
  readonly turnNumber: number;
  readonly phase: CatanPhase;
  readonly robberHexIndex: number;
  readonly devDeckRemaining: number;
  readonly bankTotal: number;
  readonly publicVpBySeat: readonly number[];
  readonly resourceCountsBySeat: readonly number[];
  readonly roadsBySeat: readonly number[];
  readonly outpostsBySeat: readonly number[];
  readonly citiesBySeat: readonly number[];
  readonly longestRoadOwner: PlayerIndex | null;
  readonly largestArmyOwner: PlayerIndex | null;
}

export interface CatanRecordedActionStep {
  readonly stepIndex: number;
  readonly turnNumber: number;
  readonly phase: CatanPhase;
  readonly actorSeat: PlayerIndex;
  readonly action: CatanAction;
  readonly timestampMs: number;
  readonly preFeatures: CatanBoardFeatureSnapshot;
  readonly postFeatures: CatanBoardFeatureSnapshot;
}

export interface CatanFinalPlayerSummary {
  readonly seatIndex: PlayerIndex;
  readonly displayName: string;
  readonly publicVictoryPoints: number;
  readonly roadsBuilt: number;
  readonly outpostsBuilt: number;
  readonly citiesBuilt: number;
  readonly playedKnights: number;
  readonly longestRoadLength: number;
  readonly hasLongestRoad: boolean;
  readonly hasLargestArmy: boolean;
}

export interface CatanTelemetryRecord {
  readonly schemaVersion: typeof CATAN_TELEMETRY_SCHEMA_VERSION;
  readonly game: typeof CATAN_TELEMETRY_GAME_TAG;
  readonly gameTitle: 'Isles of Casco';
  readonly gameId: string;
  readonly startedAt: string;
  readonly finishedAt: string | null;
  readonly durationSeconds: number;
  readonly mode: CatanGameMode;
  readonly boardLayout: BoardLayout;
  readonly playerCount: PlayerCount;
  readonly victoryPointsToWin: number;
  readonly seed: number;
  readonly allowUndo?: boolean;
  readonly setup: CatanSetupConfig;
  readonly outcome: CatanTelemetryOutcome;
  readonly winnerIndex: PlayerIndex | null;
  readonly turnsPlayed: number;
  readonly totalActions: number;
  readonly finalPlayers: readonly CatanFinalPlayerSummary[];
  readonly actionCountsByType: Readonly<Record<string, number>>;
  readonly actions: readonly CatanRecordedActionStep[];
  readonly githubIssueNumber?: number | null;
  readonly githubIssueUrl?: string | null;
}

export interface CatanGithubIssueSubmission {
  readonly title: string;
  readonly bodyText: string;
  readonly issueUrl: string;
  readonly needsClipboardCopy: boolean;
}

export type CatanGithubApiSubmitResult =
  | {
      readonly ok: true;
      readonly issueNumber: number;
      readonly issueUrl: string;
      readonly alreadyUploaded: boolean;
    }
  | {
      readonly ok: false;
      readonly error: string;
      readonly status?: number;
    };

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function extractCatanBoardFeatures(state: CatanGameState): CatanBoardFeatureSnapshot {
  return {
    turnNumber: state.turnNumber,
    phase: state.phase,
    robberHexIndex: state.robberHexIndex,
    devDeckRemaining: state.devDeckRemaining,
    bankTotal: totalResources(state.bank),
    publicVpBySeat: state.players.map((p) => p.publicVictoryPoints),
    resourceCountsBySeat: state.players.map((p) => p.resourceCount),
    roadsBySeat: state.players.map((p) => p.roadsBuilt),
    outpostsBySeat: state.players.map((p) => p.outpostsBuilt),
    citiesBySeat: state.players.map((p) => p.citiesBuilt),
    longestRoadOwner: state.longestRoadOwner,
    largestArmyOwner: state.largestArmyOwner,
  };
}

export function deriveCatanSetupFromState(state: CatanGameState): CatanSetupConfig {
  return {
    seed: state.seed,
    playerCount: state.playerCount,
    boardLayout: state.boardLayout,
    victoryPointsToWin: state.victoryPointsToWin,
    players: state.players.map((p) => ({
      seatIndex: p.seatIndex,
      displayName: p.displayName,
      color: p.color,
    })),
  };
}

export function stripLocalCatanTelemetryReceipt(
  record: CatanTelemetryRecord,
): CatanTelemetryRecord {
  const { githubIssueNumber: _n, githubIssueUrl: _u, ...clean } = record;
  return clean;
}

export function isValidCatanTelemetryRecord(raw: unknown): raw is CatanTelemetryRecord {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return false;
  const r = raw as Record<string, unknown>;
  if (r.schemaVersion !== CATAN_TELEMETRY_SCHEMA_VERSION) return false;
  if (r.game !== CATAN_TELEMETRY_GAME_TAG) return false;
  if (typeof r.gameId !== 'string' || r.gameId.length === 0) return false;
  if (typeof r.startedAt !== 'string') return false;
  if (r.finishedAt !== null && typeof r.finishedAt !== 'string') return false;
  if (typeof r.durationSeconds !== 'number' || !Number.isFinite(r.durationSeconds)) return false;
  if (typeof r.mode !== 'string') return false;
  if (r.boardLayout !== 'beginner' && r.boardLayout !== 'variable') return false;
  if (r.playerCount !== 2 && r.playerCount !== 3 && r.playerCount !== 4) return false;
  if (typeof r.seed !== 'number' || !Number.isFinite(r.seed)) return false;
  if (r.outcome !== 'won' && r.outcome !== 'in_progress') return false;
  if (!Array.isArray(r.actions) || !Array.isArray(r.finalPlayers)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Recorder
// ---------------------------------------------------------------------------

export class CatanTelemetryRecorder {
  private readonly now: () => number;
  private active = false;
  private gameId = '';
  private mode: CatanGameMode = 'solo';
  private allowUndo = true;
  private setup: CatanSetupConfig | null = null;
  private startedAtMs = 0;
  private latestState: CatanGameState | null = null;
  private steps: CatanRecordedActionStep[] = [];
  private actionCounts: Record<string, number> = {};

  constructor(now: () => number = () => Date.now()) {
    this.now = now;
  }

  isActive(): boolean {
    return this.active;
  }

  getGameId(): string {
    return this.gameId;
  }

  getActionCount(): number {
    return this.steps.length;
  }

  beginGame(params: {
    readonly gameId?: string;
    readonly mode: CatanGameMode;
    readonly initialState: CatanGameState;
    readonly setup?: CatanSetupConfig;
    readonly allowUndo?: boolean;
    readonly startedAtMs?: number;
  }): void {
    const startMs = params.startedAtMs ?? this.now();
    this.active = true;
    this.startedAtMs = startMs;
    this.mode = params.mode;
    this.allowUndo = params.allowUndo ?? true;
    this.setup = params.setup ?? deriveCatanSetupFromState(params.initialState);
    this.latestState = params.initialState;
    this.steps = [];
    this.actionCounts = {};
    this.gameId =
      params.gameId ??
      `ic_${new Date(startMs).toISOString().slice(0, 10).replace(/-/g, '')}_${Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, '0')}`;
  }

  recordAction(params: {
    readonly preState: CatanGameState;
    readonly postState: CatanGameState;
    readonly action: CatanAction;
    readonly timestampMs?: number;
  }): void {
    if (!this.active) return;
    const step: CatanRecordedActionStep = {
      stepIndex: this.steps.length,
      turnNumber: params.preState.turnNumber,
      phase: params.preState.phase,
      actorSeat: getCatanActionActorSeat(params.preState),
      action: params.action,
      timestampMs: params.timestampMs ?? this.now(),
      preFeatures: extractCatanBoardFeatures(params.preState),
      postFeatures: extractCatanBoardFeatures(params.postState),
    };
    this.steps.push(step);
    this.actionCounts[params.action.type] = (this.actionCounts[params.action.type] ?? 0) + 1;
    this.latestState = params.postState;
  }

  popLastAction(restoredState: CatanGameState): void {
    if (!this.active || this.steps.length === 0) return;
    const removed = this.steps.pop();
    if (removed) {
      const prev = this.actionCounts[removed.action.type] ?? 0;
      if (prev <= 1) {
        delete this.actionCounts[removed.action.type];
      } else {
        this.actionCounts[removed.action.type] = prev - 1;
      }
    }
    this.latestState = restoredState;
  }

  finalize(finalState?: CatanGameState): CatanTelemetryRecord | null {
    const state = finalState ?? this.latestState;
    if (!this.active || !state || !this.setup) return null;
    const endMs = this.now();
    const isWon = state.outcome.status === 'won';
    const record: CatanTelemetryRecord = {
      schemaVersion: CATAN_TELEMETRY_SCHEMA_VERSION,
      game: CATAN_TELEMETRY_GAME_TAG,
      gameTitle: 'Isles of Casco',
      gameId: this.gameId,
      startedAt: new Date(this.startedAtMs).toISOString(),
      finishedAt: isWon ? new Date(endMs).toISOString() : null,
      durationSeconds: Math.max(0, Math.round((endMs - this.startedAtMs) / 1000)),
      mode: this.mode,
      boardLayout: state.boardLayout,
      playerCount: state.playerCount,
      victoryPointsToWin: state.victoryPointsToWin,
      seed: state.seed,
      allowUndo: this.allowUndo,
      setup: this.setup,
      outcome: isWon ? 'won' : 'in_progress',
      winnerIndex: isWon ? state.outcome.winnerIndex : null,
      turnsPlayed: state.turnNumber,
      totalActions: this.steps.length,
      finalPlayers: state.players.map((p) => ({
        seatIndex: p.seatIndex,
        displayName: p.displayName,
        publicVictoryPoints: p.publicVictoryPoints,
        roadsBuilt: p.roadsBuilt,
        outpostsBuilt: p.outpostsBuilt,
        citiesBuilt: p.citiesBuilt,
        playedKnights: p.playedKnights,
        longestRoadLength: p.longestRoadLength,
        hasLongestRoad: p.hasLongestRoad,
        hasLargestArmy: p.hasLargestArmy,
      })),
      actionCountsByType: { ...this.actionCounts },
      actions: [...this.steps],
    };
    return record;
  }

  reset(): void {
    this.active = false;
    this.gameId = '';
    this.setup = null;
    this.latestState = null;
    this.steps = [];
    this.actionCounts = {};
  }
}

// ---------------------------------------------------------------------------
// Local Archive & JSON / JSONL Export
// ---------------------------------------------------------------------------

function sortNewestFirst(records: readonly CatanTelemetryRecord[]): CatanTelemetryRecord[] {
  return [...records].sort((a, b) => {
    const tA = Date.parse(a.finishedAt ?? a.startedAt) || 0;
    const tB = Date.parse(b.finishedAt ?? b.startedAt) || 0;
    return tB - tA;
  });
}

function persistArchive(
  records: readonly CatanTelemetryRecord[],
  storage: StorageLike | null,
): void {
  if (!storage) return;
  let candidate = sortNewestFirst(records).slice(0, CATAN_MAX_ARCHIVED_GAMES);
  while (candidate.length > 0) {
    const write = safeCatanStorageSetItem(
      storage,
      CATAN_TELEMETRY_ARCHIVE_KEY,
      JSON.stringify(candidate),
    );
    if (write.ok || !write.quotaExceeded) return;
    if (candidate.length === 1) return;
    candidate = candidate.slice(0, Math.max(1, Math.floor(candidate.length / 2)));
  }
  safeCatanStorageSetItem(storage, CATAN_TELEMETRY_ARCHIVE_KEY, '[]');
}

export function loadCatanTelemetryArchive(
  storage: StorageLike | null = getDefaultLocalStorage(),
): CatanTelemetryRecord[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(CATAN_TELEMETRY_ARCHIVE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return sortNewestFirst(parsed.filter(isValidCatanTelemetryRecord));
  } catch {
    return [];
  }
}

export function saveCatanRecordToArchive(
  record: CatanTelemetryRecord,
  storage: StorageLike | null = getDefaultLocalStorage(),
): CatanTelemetryRecord[] {
  const existing = loadCatanTelemetryArchive(storage);
  const filtered = existing.filter((r) => r.gameId !== record.gameId);
  const next = sortNewestFirst([record, ...filtered]).slice(0, CATAN_MAX_ARCHIVED_GAMES);
  persistArchive(next, storage);
  return next;
}

export function markCatanRecordSubmittedInArchive(
  gameId: string,
  receipt: { readonly issueNumber?: number | null; readonly issueUrl: string },
  storage: StorageLike | null = getDefaultLocalStorage(),
): CatanTelemetryRecord[] {
  const existing = loadCatanTelemetryArchive(storage);
  const next = existing.map((r) =>
    r.gameId === gameId
      ? {
          ...r,
          githubIssueNumber: receipt.issueNumber ?? r.githubIssueNumber ?? null,
          githubIssueUrl: receipt.issueUrl,
        }
      : r,
  );
  persistArchive(next, storage);
  return next;
}

export function deleteCatanRecordFromArchive(
  gameId: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): CatanTelemetryRecord[] {
  const existing = loadCatanTelemetryArchive(storage);
  const next = existing.filter((r) => r.gameId !== gameId);
  persistArchive(next, storage);
  return next;
}

export function exportCatanRecordJson(record: CatanTelemetryRecord): string {
  return JSON.stringify(stripLocalCatanTelemetryReceipt(record), null, 2);
}

export function exportCatanArchiveJsonl(records: readonly CatanTelemetryRecord[]): string {
  if (records.length === 0) return '';
  return records.map((r) => JSON.stringify(stripLocalCatanTelemetryReceipt(r))).join('\n');
}

// ---------------------------------------------------------------------------
// GitHub Issue Archiving (`game: 'catan'`, zero committed secrets)
// ---------------------------------------------------------------------------

interface CatanUploadReceipt {
  readonly issueNumber: number;
  readonly issueUrl: string;
  readonly uploadedAt: number;
}

const inFlightCatanUploads = new Map<string, Promise<CatanGithubApiSubmitResult>>();

export function getCatanGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): string | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(SHARED_GITHUB_PAT_KEY);
    const trimmed = raw?.trim() ?? '';
    return trimmed.length > 0 ? trimmed : null;
  } catch {
    return null;
  }
}

export function hasCatanGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): boolean {
  return getCatanGithubUploadToken(storage) !== null;
}

export function setCatanGithubUploadToken(
  token: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  const trimmed = token.trim();
  try {
    if (trimmed.length === 0) {
      storage.removeItem(SHARED_GITHUB_PAT_KEY);
    } else {
      storage.setItem(SHARED_GITHUB_PAT_KEY, trimmed);
    }
  } catch {
    // Ignore storage errors.
  }
}

export function clearCatanGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    storage.removeItem(SHARED_GITHUB_PAT_KEY);
  } catch {
    // Ignore storage errors.
  }
}

function loadUploadedMap(storage: StorageLike | null): Record<string, CatanUploadReceipt> {
  if (!storage) return {};
  try {
    const raw = storage.getItem(CATAN_GITHUB_UPLOADED_MAP_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, CatanUploadReceipt>;
    }
    return {};
  } catch {
    return {};
  }
}

function saveUploadedReceipt(
  gameId: string,
  receipt: CatanUploadReceipt,
  storage: StorageLike | null,
): void {
  if (!storage) return;
  try {
    const map = loadUploadedMap(storage);
    map[gameId] = receipt;
    const entries = Object.entries(map)
      .sort((a, b) => b[1].uploadedAt - a[1].uploadedAt)
      .slice(0, 300);
    storage.setItem(CATAN_GITHUB_UPLOADED_MAP_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Ignore storage errors.
  }
}

export function formatCatanGithubIssueTitle(record: CatanTelemetryRecord): string {
  const winnerTag =
    record.winnerIndex !== null ? `Seat${record.winnerIndex + 1}Won` : record.outcome;
  return `[Catan Log] ${winnerTag} | ${record.boardLayout} | ${record.playerCount}P | ${record.turnsPlayed}T | ${record.gameId}`;
}

export function formatCatanGithubIssueBody(record: CatanTelemetryRecord): string {
  const clean = stripLocalCatanTelemetryReceipt(record);
  const winnerName =
    clean.winnerIndex !== null
      ? clean.finalPlayers[clean.winnerIndex]?.displayName ?? `Seat ${clean.winnerIndex + 1}`
      : 'In Progress';
  return [
    `### Isles of Casco Match Record (\`game: "catan"\`) - \`${clean.gameId}\``,
    '',
    `- **Game:** \`${clean.game}\` (Isles of Casco)`,
    `- **Outcome:** \`${clean.outcome}\` (Winner: ${winnerName})`,
    `- **Board / Mode:** \`${clean.boardLayout}\` / \`${clean.mode}\` (${clean.playerCount}P, ${clean.victoryPointsToWin} VP)`,
    `- **Turns / Actions:** ${clean.turnsPlayed} turns, ${clean.totalActions} actions`,
    `- **Seed:** \`${clean.seed}\``,
    '',
    '```json',
    JSON.stringify(clean),
    '```',
  ].join('\n');
}

export function buildCatanGithubIssueSubmission(
  record: CatanTelemetryRecord,
  options: { readonly repo?: string; readonly labels?: readonly string[] } = {},
): CatanGithubIssueSubmission {
  const repo = options.repo ?? CATAN_TELEMETRY_GITHUB_REPO;
  const labels = (options.labels ?? CATAN_TELEMETRY_GITHUB_LABELS).join(',');
  const title = formatCatanGithubIssueTitle(record);
  const bodyText = formatCatanGithubIssueBody(record);
  const baseUrl = `https://github.com/${repo}/issues/new`;

  const fullParams = new URLSearchParams({ labels, title, body: bodyText });
  const fullUrl = `${baseUrl}?${fullParams.toString()}`;
  if (fullUrl.length <= CATAN_MAX_ISSUE_URL_LENGTH) {
    return { title, bodyText, issueUrl: fullUrl, needsClipboardCopy: false };
  }

  const fallbackBody = [
    `### Isles of Casco Match Record (\`game: "catan"\`) - \`${record.gameId}\``,
    '',
    'The full replay JSON was copied to your clipboard (too long for a URL query parameter).',
    'Please paste it below, replacing this line, then click **Create**.',
  ].join('\n');

  const compactParams = new URLSearchParams({ labels, title, body: fallbackBody });
  return {
    title,
    bodyText,
    issueUrl: `${baseUrl}?${compactParams.toString()}`,
    needsClipboardCopy: true,
  };
}

export async function submitCatanRecordToGithubApi(
  record: CatanTelemetryRecord,
  token: string,
  options: {
    readonly repo?: string;
    readonly labels?: readonly string[];
    readonly fetchFn?: typeof fetch;
    readonly storage?: StorageLike | null;
    readonly now?: () => number;
  } = {},
): Promise<CatanGithubApiSubmitResult> {
  const cleanedToken = token.trim();
  if (!cleanedToken) {
    return { ok: false, error: 'No GitHub Personal Access Token configured.' };
  }
  const storage = options.storage !== undefined ? options.storage : getDefaultLocalStorage();
  const existing = loadUploadedMap(storage)[record.gameId];
  if (existing) {
    return {
      ok: true,
      issueNumber: existing.issueNumber,
      issueUrl: existing.issueUrl,
      alreadyUploaded: true,
    };
  }
  const pending = inFlightCatanUploads.get(record.gameId);
  if (pending) return pending;

  const repo = options.repo ?? CATAN_TELEMETRY_GITHUB_REPO;
  const labels = [...(options.labels ?? CATAN_TELEMETRY_GITHUB_LABELS)];
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  const now = options.now ?? (() => Date.now());

  if (typeof fetchFn !== 'function') {
    return { ok: false, error: 'Fetch API is unavailable in this environment.' };
  }

  const title = formatCatanGithubIssueTitle(record);
  const body = formatCatanGithubIssueBody(record);
  const endpoint = `https://api.github.com/repos/${repo}/issues`;

  const promise: Promise<CatanGithubApiSubmitResult> = (async () => {
    try {
      const res = await fetchFn(endpoint, {
        method: 'POST',
        headers: {
          Accept: 'application/vnd.github+json',
          Authorization: `Bearer ${cleanedToken}`,
          'X-GitHub-Api-Version': '2022-11-28',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ title, body, labels }),
      });
      if (!res.ok) {
        return { ok: false, error: `GitHub API returned HTTP ${res.status}.`, status: res.status };
      }
      const data = (await res.json()) as { number?: number; html_url?: string };
      const issueNumber = typeof data.number === 'number' ? data.number : 0;
      const issueUrl =
        typeof data.html_url === 'string' && data.html_url.length > 0
          ? data.html_url
          : `https://github.com/${repo}/issues/${issueNumber}`;
      saveUploadedReceipt(record.gameId, { issueNumber, issueUrl, uploadedAt: now() }, storage);
      return { ok: true, issueNumber, issueUrl, alreadyUploaded: false };
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : 'Network error submitting to GitHub.',
      };
    } finally {
      inFlightCatanUploads.delete(record.gameId);
    }
  })();

  inFlightCatanUploads.set(record.gameId, promise);
  return promise;
}
