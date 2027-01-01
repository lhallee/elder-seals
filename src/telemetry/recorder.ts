/**
 * Deterministic game telemetry recorder & board feature extractor for Elder Seals.
 */

import { LOCATION_IDS, TOWN_IDS } from '../engine/catalog';
import type {
  GameAction,
  GameState,
  PlayerCount,
  SetupConfig,
} from '../engine/types';
import { getActionActorRequirement, getActiveInvestigatorId } from '../net/engineAdapter';
import type { GameMode } from '../net/protocol';
import {
  TELEMETRY_SCHEMA_VERSION,
  type BoardFeatureSnapshot,
  type GameTelemetryRecord,
  type RecordedActionStep,
  type TelemetryOutcome,
} from './types';

function clampPlayerCount(count: number): PlayerCount {
  if (count <= 2) return 2;
  if (count === 3) return 3;
  return 4;
}

/**
 * Extracts compact numeric board features suitable for downstream ML / pandas / DuckDB
 * analysis of winning vs losing trajectories.
 */
export function extractBoardFeatures(state: GameState): BoardFeatureSnapshot {
  let cultistsOnBoard = 0;
  let shoggothsOnBoard = 0;
  for (const locId of LOCATION_IDS) {
    const loc = state.locations[locId];
    cultistsOnBoard += loc.cultists;
    shoggothsOnBoard += loc.shoggoths;
  }

  let gatesSealed = 0;
  for (const townId of TOWN_IDS) {
    if (state.gates[townId].sealed) {
      gatesSealed += 1;
    }
  }

  let oldOnesAwakened = 0;
  for (const slot of state.oldOneTrack) {
    if (slot.revealed) {
      oldOnesAwakened += 1;
    }
  }

  let totalSanity = 0;
  let insaneCount = 0;
  const handSizes: number[] = [];
  for (const inv of state.investigators) {
    totalSanity += inv.sanity;
    if (inv.isInsane) {
      insaneCount += 1;
    }
    handSizes.push(inv.hand.length);
  }

  return {
    cultistsOnBoard,
    shoggothsOnBoard,
    gatesSealed,
    oldOnesAwakened,
    totalSanity,
    insaneCount,
    handSizes,
    deckRemaining: state.playerDeck.length,
    dreadRisingDrawn: state.removedDreadRisingCount,
  };
}

export function deriveSetupFromState(state: GameState): SetupConfig {
  return {
    seed: state.seed,
    difficulty: state.difficulty,
    players: state.investigators.map((inv) => ({
      investigatorId: inv.id,
      displayName: inv.displayName,
    })),
  };
}

export function generateGameId(nowMs: number = Date.now()): string {
  const date = new Date(nowMs);
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, '0');
  const d = String(date.getUTCDate()).padStart(2, '0');
  let suffix = '';
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    suffix = globalThis.crypto.randomUUID().replace(/-/g, '').slice(0, 8);
  } else {
    suffix = Math.floor(Math.random() * 0xffffffff)
      .toString(16)
      .padStart(8, '0');
  }
  return `es_${y}${m}${d}_${suffix}`;
}

function mapOutcome(state: GameState): {
  readonly outcome: TelemetryOutcome;
  readonly lossReason: GameTelemetryRecord['lossReason'];
} {
  if (state.outcome.status === 'won') {
    return { outcome: 'victory', lossReason: null };
  }
  if (state.outcome.status === 'lost') {
    return { outcome: 'defeat', lossReason: state.outcome.reason };
  }
  return { outcome: 'in_progress', lossReason: null };
}

export interface BeginTelemetryParams {
  readonly gameId?: string;
  readonly mode: GameMode;
  readonly initialState: GameState;
  readonly setup?: SetupConfig;
  readonly allowUndo?: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly startedAtMs?: number;
}

export interface RecordActionParams {
  readonly preState: GameState;
  readonly postState: GameState;
  readonly action: GameAction;
  readonly timestampMs?: number;
}

export class GameTelemetryRecorder {
  private gameId: string | null = null;
  private mode: GameMode = 'solo';
  private allowUndo = true;
  private winnableDealsOnly = true;
  private startedAtMs = 0;
  private finishedAtMs: number | null = null;
  private setup: SetupConfig | null = null;
  private latestState: GameState | null = null;
  private actions: RecordedActionStep[] = [];
  private actionCountsByType: Record<string, number> = {};
  private finalized = false;

  isActive(): boolean {
    return this.gameId !== null && this.latestState !== null;
  }

  isFinalized(): boolean {
    return this.finalized;
  }

  getGameId(): string | null {
    return this.gameId;
  }

  getActionCount(): number {
    return this.actions.length;
  }

  beginGame(params: BeginTelemetryParams): void {
    const startMs = params.startedAtMs ?? Date.now();
    this.gameId = params.gameId ?? generateGameId(startMs);
    this.mode = params.mode;
    this.allowUndo = params.allowUndo ?? true;
    this.winnableDealsOnly = params.winnableDealsOnly ?? true;
    this.startedAtMs = startMs;
    this.finishedAtMs = null;
    this.setup = params.setup ?? deriveSetupFromState(params.initialState);
    this.latestState = params.initialState;
    this.actions = [];
    this.actionCountsByType = {};
    this.finalized = false;

    if (params.initialState.outcome.status !== 'ongoing') {
      this.finishedAtMs = startMs;
      this.finalized = true;
    }
  }

  recordAction(params: RecordActionParams): RecordedActionStep | null {
    if (!this.isActive()) {
      return null;
    }
    const timestampMs = params.timestampMs ?? Date.now();
    const actorReq = getActionActorRequirement(params.preState, params.action);
    const actorId = actorReq.requiredInvestigatorId ?? getActiveInvestigatorId(params.preState);

    const step: RecordedActionStep = {
      stepIndex: this.actions.length,
      turn: params.preState.turnNumber,
      phase: params.preState.turnPhase,
      actorId,
      action: params.action,
      timestampMs,
      preFeatures: extractBoardFeatures(params.preState),
      postFeatures: extractBoardFeatures(params.postState),
    };

    this.actions.push(step);
    this.actionCountsByType[params.action.type] =
      (this.actionCountsByType[params.action.type] ?? 0) + 1;
    this.latestState = params.postState;

    if (params.postState.outcome.status !== 'ongoing' && !this.finalized) {
      this.finishedAtMs = timestampMs;
      this.finalized = true;
    }

    return step;
  }

  finalize(finalState: GameState, nowMs: number = Date.now()): GameTelemetryRecord | null {
    if (!this.isActive()) {
      return null;
    }
    this.latestState = finalState;
    if (this.finishedAtMs === null) {
      this.finishedAtMs = nowMs;
    }
    this.finalized = true;
    return this.buildRecord(nowMs);
  }

  buildRecord(nowMs: number = Date.now()): GameTelemetryRecord | null {
    if (!this.gameId || !this.latestState || !this.setup) {
      return null;
    }
    const state = this.latestState;
    const features = extractBoardFeatures(state);
    const { outcome, lossReason } = mapOutcome(state);
    const endMs = this.finishedAtMs ?? nowMs;
    const durationSeconds = Math.max(0, Math.round((endMs - this.startedAtMs) / 1000));

    return {
      schemaVersion: TELEMETRY_SCHEMA_VERSION,
      gameId: this.gameId,
      startedAt: new Date(this.startedAtMs).toISOString(),
      finishedAt: this.finishedAtMs !== null ? new Date(this.finishedAtMs).toISOString() : null,
      durationSeconds,
      mode: this.mode,
      difficulty: state.difficulty,
      playerCount: clampPlayerCount(state.investigators.length),
      seed: state.seed,
      allowUndo: this.allowUndo,
      winnableDealsOnly: this.winnableDealsOnly,
      setup: this.setup,
      investigators: state.investigators.map((inv) => inv.id),
      oldOneDeckOrder: state.oldOneTrack.map((slot) => slot.oldOneId),
      outcome,
      lossReason,
      turnsPlayed: state.turnNumber,
      totalActions: this.actions.length,
      gatesSealed: features.gatesSealed,
      oldOnesAwakened: features.oldOnesAwakened,
      insaneAtEnd: features.insaneCount,
      finalSupply: {
        cultistsLeft: state.cultistSupply,
        shoggothsLeft: state.shoggothSupply,
        playerDeckLeft: state.playerDeck.length,
      },
      actionCountsByType: { ...this.actionCountsByType },
      actions: [...this.actions],
    };
  }

  /**
   * Restores an active or in-progress recorder from an existing record (for
   * example, after a browser refresh or Host Takeover from a mirrored bundle).
   */
  restoreFromRecord(record: GameTelemetryRecord, latestState: GameState): void {
    this.gameId = record.gameId;
    this.mode = record.mode;
    this.allowUndo = record.allowUndo ?? true;
    this.winnableDealsOnly = record.winnableDealsOnly ?? true;
    const parsedStart = Date.parse(record.startedAt);
    this.startedAtMs = Number.isFinite(parsedStart) ? parsedStart : Date.now();
    const parsedEnd = record.finishedAt ? Date.parse(record.finishedAt) : Number.NaN;
    this.finishedAtMs = Number.isFinite(parsedEnd) ? parsedEnd : null;
    this.setup = record.setup;
    this.latestState = latestState;
    this.actions = [...record.actions];
    this.actionCountsByType = { ...record.actionCountsByType };
    this.finalized = record.outcome !== 'in_progress' || latestState.outcome.status !== 'ongoing';
  }

  reset(): void {
    this.gameId = null;
    this.setup = null;
    this.latestState = null;
    this.actions = [];
    this.actionCountsByType = {};
    this.finishedAtMs = null;
    this.finalized = false;
  }
}
