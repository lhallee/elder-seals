/**
 * Data-science game telemetry & deterministic replay schema for Elder Seals.
 *
 * Every finished (or in-progress) expedition captures its exact `seed`, `setup`,
 * ordered `actions` with pre/post numeric board features, and outcome metrics so
 * GitHub Actions CI can deterministically replay and verify every submitted game
 * through `src/engine/` before appending it to the `data/` database.
 */

import type {
  Difficulty,
  GameAction,
  InvestigatorId,
  LossReason,
  OldOneId,
  PlayerCount,
  SetupConfig,
  TurnPhase,
} from '../engine/types';
import type { GameMode } from '../net/protocol';

export const TELEMETRY_SCHEMA_VERSION = 1 as const;
export const TELEMETRY_GITHUB_REPO = 'lhallee/elder-seals' as const;
export const TELEMETRY_GITHUB_LABEL = 'game-log' as const;

export type TelemetryOutcome = 'victory' | 'defeat' | 'in_progress';

export interface BoardFeatureSnapshot {
  readonly cultistsOnBoard: number;
  readonly shoggothsOnBoard: number;
  readonly gatesSealed: number;
  readonly oldOnesAwakened: number;
  readonly totalSanity: number;
  readonly insaneCount: number;
  readonly handSizes: readonly number[];
  readonly deckRemaining: number;
  readonly dreadRisingDrawn: number;
}

export interface RecordedActionStep {
  readonly stepIndex: number;
  readonly turn: number;
  readonly phase: TurnPhase;
  readonly actorId: InvestigatorId | null;
  readonly action: GameAction;
  readonly timestampMs: number;
  readonly preFeatures: BoardFeatureSnapshot;
  readonly postFeatures: BoardFeatureSnapshot;
}

export interface FinalSupplySnapshot {
  readonly cultistsLeft: number;
  readonly shoggothsLeft: number;
  readonly playerDeckLeft: number;
}

export interface GameTelemetryRecord {
  readonly schemaVersion: typeof TELEMETRY_SCHEMA_VERSION;
  readonly gameId: string;
  readonly startedAt: string;
  readonly finishedAt: string | null;
  readonly durationSeconds: number;
  readonly mode: GameMode;
  readonly difficulty: Difficulty;
  readonly playerCount: PlayerCount;
  readonly seed: number;
  /** Whether rule-safe Undo was enabled in room settings for this run. */
  readonly allowUndo?: boolean;
  /** Whether Winnable Deals Only seed screening was enabled for this run. */
  readonly winnableDealsOnly?: boolean;
  /** Exact SetupConfig passed to `createGame(setup)` for deterministic CI replay. */
  readonly setup: SetupConfig;
  readonly investigators: readonly InvestigatorId[];
  readonly oldOneDeckOrder: readonly OldOneId[];
  readonly outcome: TelemetryOutcome;
  readonly lossReason: LossReason | null;
  readonly turnsPlayed: number;
  readonly totalActions: number;
  readonly gatesSealed: number;
  readonly oldOnesAwakened: number;
  readonly insaneAtEnd: number;
  readonly finalSupply: FinalSupplySnapshot;
  readonly actionCountsByType: Readonly<Record<string, number>>;
  readonly actions: readonly RecordedActionStep[];
  /** Client-local GitHub submission receipt (omitted from submitted JSON payload). */
  readonly githubIssueNumber?: number | null;
  readonly githubIssueUrl?: string | null;
}

export type TelemetryUploadStatus = 'idle' | 'uploading' | 'uploaded' | 'error';

export function isValidTelemetryRecord(raw: unknown): raw is GameTelemetryRecord {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return false;
  }
  const r = raw as Record<string, unknown>;
  if (r.schemaVersion !== TELEMETRY_SCHEMA_VERSION) return false;
  if (typeof r.gameId !== 'string' || r.gameId.length === 0) return false;
  if (typeof r.startedAt !== 'string') return false;
  if (r.finishedAt !== null && typeof r.finishedAt !== 'string') return false;
  if (typeof r.durationSeconds !== 'number' || !Number.isFinite(r.durationSeconds)) return false;
  if (typeof r.mode !== 'string') return false;
  if (r.difficulty !== 'introductory' && r.difficulty !== 'standard' && r.difficulty !== 'expert') {
    return false;
  }
  if (r.playerCount !== 2 && r.playerCount !== 3 && r.playerCount !== 4) return false;
  if (typeof r.seed !== 'number' || !Number.isFinite(r.seed)) return false;
  if (typeof r.setup !== 'object' || r.setup === null) return false;
  if (!Array.isArray(r.investigators) || r.investigators.length !== r.playerCount) return false;
  if (!Array.isArray(r.oldOneDeckOrder) || r.oldOneDeckOrder.length !== 7) return false;
  if (r.outcome !== 'victory' && r.outcome !== 'defeat' && r.outcome !== 'in_progress') {
    return false;
  }
  if (typeof r.turnsPlayed !== 'number' || typeof r.totalActions !== 'number') return false;
  if (typeof r.gatesSealed !== 'number' || typeof r.oldOnesAwakened !== 'number') return false;
  if (typeof r.insaneAtEnd !== 'number') return false;
  if (typeof r.finalSupply !== 'object' || r.finalSupply === null) return false;
  if (typeof r.actionCountsByType !== 'object' || r.actionCountsByType === null) return false;
  if (!Array.isArray(r.actions)) return false;
  return true;
}

/**
 * Strips client-local archive receipt fields before uploading or hashing a record.
 */
export function stripLocalTelemetryReceipt(record: GameTelemetryRecord): GameTelemetryRecord {
  const { githubIssueNumber: _num, githubIssueUrl: _url, ...clean } = record;
  return clean;
}
