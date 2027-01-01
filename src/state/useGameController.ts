/**
 * React ViewModel controller hook (`useGameController`) uniting:
 * - Passphrase Ward Gate (`src/auth/wardGate.ts`)
 * - Solo / Local Pass-and-Play / PeerJS WebRTC Host-Authoritative transports (`src/net/`)
 * - Paced Event Resolution Theater queue (`src/state/playback.ts`)
 * - Procedural Web Audio sound engine (`src/state/sound.ts`)
 * - Guest Snapshot Mirroring, One-Click "Claim Host & Resume", and Export/Import JSON Save
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  getDefaultStoragePair,
  getGmStatus,
  getStoredGmHashProof,
  getWardStatus,
  lockGmMode as lockGmModeStorage,
  lockWard as lockWardStorage,
  unlockGmMode as unlockGmModeStorage,
  unlockWard as unlockWardStorage,
  type GmStatus,
  type GmUnlockResult,
  type StoragePair,
  type WardStatus,
  type WardUnlockResult,
} from '../auth/wardGate';
import { loadProvenWinnableSeeds } from '../engine';
import { INVESTIGATOR_IDS, INVESTIGATORS } from '../engine/catalog';
import type {
  BlockedActionReason,
  BoardVisualSnapshot,
  Difficulty,
  GameAction,
  GameState,
  InvestigatorId,
  LegalAction,
  LocationId,
  PlayerCount,
  ResolutionEvent,
} from '../engine/types';
import {
  buildGithubIssueSubmission,
  clearGithubUploadToken,
  deleteRecordFromArchive,
  deriveSetupFromState,
  exportArchiveJsonl as serializeArchiveJsonl,
  exportRecordJson as serializeRecordJson,
  GameTelemetryRecorder,
  getGithubUploadToken,
  hasGithubUploadToken,
  loadTelemetryArchive,
  markRecordSubmittedInArchive,
  saveRecordToArchive,
  setGithubUploadToken,
  submitRecordToGithubApi,
  type GameTelemetryRecord,
  type GithubIssueSubmission,
  type TelemetryUploadStatus,
} from '../telemetry';
import {
  canPlayerControlInvestigator,
  clearMirroredSnapshot,
  createBoardVisualSnapshot,
  createSavedGameBundle,
  generateRoomCode,
  getActionActorRequirement,
  getActiveInvestigatorId,
  getPendingPromptOwner,
  isSeatOpenForClaim,
  isValidRoomCode,
  liveEngineAdapter,
  loadMirroredSnapshot,
  loadOrCreatePlayerProfile,
  LocalGameTransport,
  normalizeRoomCode,
  parseInviteFromUrl,
  parseSavedGameBundle,
  PeerJsGuestTransport,
  PeerJsHostTransport,
  resolvePersistentRoomCode,
  savePlayerProfile,
  serializeSavedGameBundle,
  SPECTATOR_ACTION_DENIED,
  syncRoomUrlInBrowser,
  UNDO_BLOCKED_DISABLED,
  UNDO_BLOCKED_EMPTY,
  type ActionLogEntry,
  type BoardPing,
  type ConnectionStatus,
  type EngineAdapter,
  type GameMode,
  type GameTransport,
  type LobbyState,
  type LocalSeatDraft,
  type ParticipantRole,
  type PeerJsConfigOptions,
  type RoomConnectionInfo,
  type SavedGameBundle,
  type SendActionResult,
  type SpectatorPeer,
  type UndoStatus,
} from '../net';
import {
  BOT_THINK_DELAY_MS,
  getNextBotActor,
  loadCoachEnabled,
  loadDefaultCoachScorer,
  pickBotActionAsync,
  saveCoachEnabled,
  type CoachEvaluation,
  type CoachModelSource,
  type CoachScorer,
  type CoachSuggestion,
} from './aiCoach';
import {
  isWebGpuFeatureDetected,
  loadAiEnginePreference,
  saveAiEnginePreference,
  type AiEnginePreference,
  type AiEngineStatus,
  type CoachBackendKind,
} from './aiMode';
import {
  arePlaybackInputsLocked,
  getActiveEventDurationMs,
  isPlaybackPlayingSequence,
  loadPlaybackSpeed,
  PlaybackRunner,
  savePlaybackSpeed,
  type PlaybackSpeed,
  type PlaybackState,
} from './playback';
import { SoundEngine, type SoundEffectId } from './sound';
import {
  ScreenWakeLockController,
  type ScreenWakeLockState,
} from './wakeLock';

export interface PlaybackViewModel {
  readonly speed: PlaybackSpeed;
  readonly activeEventDurationMs: number | null;
  readonly isPaused: boolean;
  readonly isPlayingSequence: boolean;
  readonly inputsLocked: boolean;
  readonly queueLength: number;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly focusedEventSeq: number | null;
  readonly focusedLocations: readonly LocationId[];
  readonly setSpeed: (speed: PlaybackSpeed) => void;
  readonly setPaused: (paused: boolean) => void;
  readonly togglePaused: () => void;
  readonly stepNext: () => void;
  readonly skipRemaining: () => void;
  readonly focusHistoryEvent: (eventSeq: number | null) => void;
  readonly clearFocus: () => void;
}

export interface SoundViewModel {
  readonly muted: boolean;
  readonly volume: number;
  readonly hapticsEnabled: boolean;
  readonly toggleMute: () => void;
  readonly setMuted: (muted: boolean) => void;
  readonly setVolume: (volume: number) => void;
  readonly setHapticsEnabled: (enabled: boolean) => void;
  readonly toggleHaptics: () => void;
  readonly play: (effect: SoundEffectId) => void;
}

export interface SeatControlsViewModel {
  readonly claimSeat: (investigatorId: InvestigatorId) => void;
  readonly stepAwayToSpectate: () => void;
  readonly toggleProxySeat: (investigatorId: InvestigatorId, enable?: boolean) => void;
  readonly releaseAfkSeat: (investigatorId: InvestigatorId) => void;
  readonly assignBotToSeat: (investigatorId: InvestigatorId, enable: boolean) => void;
  readonly canClaimAnySeat: boolean;
  readonly claimableInvestigators: readonly InvestigatorId[];
  readonly proxiedByMeInvestigators: readonly InvestigatorId[];
}

export interface GmViewModel {
  readonly unlocked: boolean;
  readonly controlAllSeats: boolean;
  readonly unlock: (passphrase: string, remember?: boolean) => Promise<GmUnlockResult>;
  readonly lock: () => void;
  readonly swapSeats: (investigatorA: InvestigatorId, investigatorB: InvestigatorId) => void;
  readonly assignSpectatorToSeat: (
    spectatorPlayerId: string,
    investigatorId: InvestigatorId,
  ) => void;
  readonly moveSeatToSpectator: (investigatorId: InvestigatorId) => void;
  readonly setSeatProxy: (investigatorId: InvestigatorId, proxyPlayerId: string | null) => void;
  readonly setSeatBot: (investigatorId: InvestigatorId, isBot: boolean) => void;
  readonly setControlAllSeats: (enabled: boolean) => void;
  readonly setAllowUndo: (allowUndo: boolean) => void;
  readonly becomeHost: () => Promise<TakeOverHostResult>;
}

export interface CoachViewModel {
  readonly enabled: boolean;
  readonly loading: boolean;
  readonly ready: boolean;
  readonly modelSource: CoachModelSource;
  readonly winProb: number | null;
  readonly suggestions: readonly CoachSuggestion[];
  readonly toggleEnabled: () => void;
  readonly applyBestSuggestion: () => Promise<SendActionResult>;
  readonly enginePreference: AiEnginePreference;
  readonly engineStatus: AiEngineStatus;
  readonly engineBackend: CoachBackendKind;
  readonly webGpuSupported: boolean;
  readonly setEnginePreference: (preference: AiEnginePreference) => void;
}

export type TelemetrySubmitResult =
  | {
      readonly ok: true;
      readonly mode: 'api';
      readonly issueNumber: number;
      readonly issueUrl: string;
      readonly alreadyUploaded: boolean;
    }
  | {
      readonly ok: true;
      readonly mode: 'issue_fallback';
      readonly issueUrl: string;
      readonly bodyText: string;
      readonly needsClipboardCopy: boolean;
    }
  | {
      readonly ok: false;
      readonly error: string;
    };

export interface TelemetryViewModel {
  readonly currentActionCount: number;
  readonly lastCompletedRecord: GameTelemetryRecord | null;
  readonly archive: readonly GameTelemetryRecord[];
  readonly uploadStatus: TelemetryUploadStatus;
  readonly lastIssueUrl: string | null;
  readonly lastUploadError: string | null;
  readonly submitToGithub: (record?: GameTelemetryRecord) => Promise<TelemetrySubmitResult>;
  readonly openGithubIssueFallback: (record?: GameTelemetryRecord) => GithubIssueSubmission | null;
  readonly exportCurrentJson: (record?: GameTelemetryRecord) => string | null;
  readonly exportArchiveJsonl: () => string;
  readonly deleteArchivedGame: (gameId: string) => void;
  readonly hasAutoUploadToken: boolean;
  readonly setAutoUploadToken: (token: string) => void;
  readonly clearAutoUploadToken: () => void;
}

export type TakeOverHostResult =
  | { readonly ok: true; readonly roomCode: string; readonly inviteUrl: string | null }
  | { readonly ok: false; readonly reason: string };

export type ImportSaveResult =
  | { readonly ok: true; readonly mode: 'solo' | 'local' | 'online_host'; readonly roomCode: string | null }
  | { readonly ok: false; readonly error: string };

export const BOARD_PING_TTL_MS = 3200;
export const GAME_NOTICE_TTL_MS = 3000;
export const ACTION_IN_FLIGHT_TIMEOUT_MS = 1800;

const EMPTY_TELEMETRY_ARCHIVE: readonly GameTelemetryRecord[] = [];

export type GameNoticeKind = 'info' | 'presence' | 'sync' | 'warning';

export interface GameNotice {
  readonly id: string;
  readonly kind: GameNoticeKind;
  readonly text: string;
  readonly createdAt: number;
}

export interface UseGameControllerOptions {
  readonly engine?: EngineAdapter;
  readonly storage?: StoragePair;
  readonly peerConfig?: PeerJsConfigOptions;
  readonly expectedWardHash?: string;
  readonly expectedGmHash?: string;
  readonly initialInviteSearch?: string;
  readonly autoJoinInvite?: boolean;
  readonly defaultPlaybackSpeed?: PlaybackSpeed;
  readonly coachScorerLoader?: (
    enginePreference?: AiEnginePreference,
  ) => Promise<CoachScorer | null>;
  readonly botThinkDelayMs?: number;
  /**
   * When true (e.g. interactive Tutorial sandboxes), suppresses telemetry
   * recording, archive reads/writes, and GitHub issue/auto-upload submission.
   * Defaults to `false`.
   */
  readonly disableTelemetry?: boolean;
  readonly createTransportOverride?: (params: {
    readonly kind: 'solo' | 'local' | 'online_host' | 'online_guest';
    readonly playerId: string;
    readonly playerName: string;
    readonly roomCode?: string;
    readonly preferredRoomCode?: string;
    readonly asSpectator?: boolean;
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }) => GameTransport;
}

export interface GameControllerViewModel {
  // Ward Gate
  readonly wardUnlocked: boolean;
  readonly wardStatus: WardStatus;
  readonly unlockWard: (passphrase: string, remember?: boolean) => Promise<WardUnlockResult>;
  readonly lockWard: () => void;

  // Room & Mode
  readonly mode: GameMode | null;
  readonly lobby: LobbyState | null;
  readonly localSeats: readonly LocalSeatDraft[];
  readonly roomStatus: RoomConnectionInfo;
  readonly pendingInviteRoomCode: string | null;
  readonly pendingInviteAsSpectator: boolean;
  readonly mirroredSnapshot: SavedGameBundle | null;

  // Spectators (Unlimited), Mid-Game Seat Controls & Keeper/GM Global Override
  readonly isSpectator: boolean;
  readonly spectators: readonly SpectatorPeer[];
  readonly spectatorCount: number;
  readonly setLocalRole: (role: ParticipantRole) => void;
  readonly seatControls: SeatControlsViewModel;
  readonly gm: GmViewModel;

  // Game & Playback State
  readonly liveState: GameState | null;
  readonly displaySnapshot: BoardVisualSnapshot | null;
  readonly activeEvent: ResolutionEvent | null;
  readonly playback: PlaybackViewModel;

  // Player Authority & Legal Actions
  readonly localPlayerId: string;
  readonly playerName: string;
  readonly setPlayerName: (name: string) => void;
  readonly localInvestigatorIds: readonly InvestigatorId[];
  readonly activeInvestigatorId: InvestigatorId | null;
  readonly isMyTurn: boolean;
  readonly canActNow: boolean;
  readonly isActionInFlight: boolean;
  readonly legalActions: readonly LegalAction[];
  readonly blockedReasons: readonly BlockedActionReason[];
  readonly dispatchAction: (action: GameAction) => Promise<SendActionResult>;

  // Rule-Safe Undo, Winnable Deals & Collaborative Map Pings
  readonly allowUndo: boolean;
  readonly winnableDealsOnly: boolean;
  readonly canUndo: boolean;
  readonly undoBlockedReason: string | null;
  readonly undoLastAction: () => Promise<SendActionResult>;
  readonly activePings: readonly BoardPing[];
  readonly sendBoardPing: (locationId: LocationId) => void;

  // Bot Investigators, All-Bot Spectate & AI Strategy Coach
  readonly hasBotSeats: boolean;
  readonly activeBotInvestigatorId: InvestigatorId | 'any' | null;
  readonly addBotSeat: (investigatorId?: InvestigatorId | null) => void;
  readonly removeBotSeat: (playerId: string) => void;
  readonly setSeatBot: (seatIndexOrPlayerId: number | string, isBot: boolean) => void;
  readonly assignBotToSeat: (investigatorId: InvestigatorId, enable: boolean) => void;
  readonly startBotSpectateLobby: (
    countOrOptions?:
      | PlayerCount
      | {
          readonly targetPlayerCount?: PlayerCount;
          readonly difficulty?: Difficulty;
          readonly allowUndo?: boolean;
          readonly winnableDealsOnly?: boolean;
          readonly autoStart?: boolean;
          readonly seed?: number;
        },
  ) => { readonly ok: true } | { readonly ok: false; readonly reason: string };
  readonly coach: CoachViewModel;

  // Lobby & Session Controls
  readonly openSoloLobby: (options?: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }) => void;
  readonly startQuickSoloGame: (options?: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
    readonly seats?: readonly LocalSeatDraft[];
    readonly seed?: number;
  }) => { readonly ok: true } | { readonly ok: false; readonly reason: string };
  readonly openLocalLobby: (options?: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }) => void;
  readonly hostOnlineRoom: (options?: {
    readonly playerName?: string;
    readonly difficulty?: Difficulty;
    readonly roomCode?: string;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }) => void;
  readonly joinOnlineRoom: (
    roomCode: string,
    options?: { readonly playerName?: string; readonly asSpectator?: boolean },
  ) => {
    readonly ok: boolean;
    readonly reason?: string;
  };
  readonly leaveRoom: () => void;
  readonly updateLocalPlayer: (patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly selectedInvestigatorId?: InvestigatorId | null;
  }) => void;
  readonly updateLobbySettings: (patch: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }) => void;
  readonly setLocalSeats: (seats: readonly LocalSeatDraft[]) => void;
  readonly setSoloPartyCount: (count: PlayerCount) => void;
  readonly randomizeLocalSeats: () => void;
  readonly startGame: (options?: { readonly seed?: number; readonly force?: boolean }) =>
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string };
  readonly requestResync: () => void;

  // Resilience: Claim Host & Resume + JSON Save Export/Import
  readonly takeOverHost: (options?: { readonly roomCode?: string }) => Promise<TakeOverHostResult>;
  readonly resumeMirroredSnapshot: (
    mode?: 'solo' | 'local' | 'online_host',
  ) => ImportSaveResult;
  readonly discardMirroredSnapshot: () => void;
  readonly exportSave: () => string | null;
  readonly importSave: (
    json: string,
    options?: { readonly mode?: 'solo' | 'local' | 'online_host'; readonly roomCode?: string },
  ) => ImportSaveResult;

  // Data-Science Telemetry & GitHub DB Archive
  readonly telemetry: TelemetryViewModel;

  // Procedural Web Audio
  readonly sound: SoundViewModel;

  // Screen Wake Lock & Live Presence/Sync Notices
  readonly wakeLockSupported: boolean;
  readonly wakeLockEnabled: boolean;
  readonly wakeLockActive: boolean;
  readonly toggleWakeLock: () => void;
  readonly notifications: readonly GameNotice[];
  readonly dismissNotice: (id: string) => void;

  // Diagnostics
  readonly lastError: string | null;
  readonly clearError: () => void;
}

export interface WakeRecoveryEventTarget {
  addEventListener(type: string, listener: (ev?: unknown) => void): void;
  removeEventListener(type: string, listener: (ev?: unknown) => void): void;
}

export interface WakeRecoveryDocument extends WakeRecoveryEventTarget {
  readonly visibilityState: string;
}

/**
 * Listens for mobile app-switch wake (`visibilitychange` -> `'visible'`),
 * network restore (`'online'`), and bfcache restore (`'pageshow'`), invoking
 * `recoverConnection()` on active online transports without duplicating events.
 */
export function attachMobileWakeRecovery(
  getTransport: () => GameTransport | null,
  targets?: {
    readonly doc?: WakeRecoveryDocument | null;
    readonly win?: WakeRecoveryEventTarget | null;
  },
): () => void {
  const doc =
    targets?.doc !== undefined
      ? targets.doc
      : typeof document !== 'undefined'
        ? (document as unknown as WakeRecoveryDocument)
        : null;
  const win =
    targets?.win !== undefined
      ? targets.win
      : typeof window !== 'undefined'
        ? (window as unknown as WakeRecoveryEventTarget)
        : null;

  const triggerRecover = () => {
    const transport = getTransport();
    if (!transport) return;
    if (transport.mode === 'online_host' || transport.mode === 'online_guest') {
      transport.recoverConnection?.();
    }
  };

  const onVisibilityChange = () => {
    if (doc && doc.visibilityState === 'visible') {
      triggerRecover();
    }
  };

  const onOnline = () => {
    triggerRecover();
  };

  const onPageShow = (ev?: unknown) => {
    const persisted =
      typeof ev === 'object' && ev !== null && (ev as { persisted?: boolean }).persisted === true;
    if (persisted) {
      triggerRecover();
    }
  };

  doc?.addEventListener('visibilitychange', onVisibilityChange);
  win?.addEventListener('online', onOnline);
  win?.addEventListener('pageshow', onPageShow);

  return () => {
    doc?.removeEventListener('visibilitychange', onVisibilityChange);
    win?.removeEventListener('online', onOnline);
    win?.removeEventListener('pageshow', onPageShow);
  };
}

/**
 * Rebuilds a client's telemetry recorder deterministically from the host's
 * authoritative `actionLog` after a mid-game mobile wake or reconnect resync,
 * ensuring Guest records stay 100% complete and match Host `gameId` + actions.
 */
export function syncTelemetryRecorderFromResync(params: {
  readonly recorder: GameTelemetryRecorder;
  readonly engine: EngineAdapter;
  readonly mode: GameMode;
  readonly gameId: string | undefined;
  readonly state: GameState;
  readonly allowUndo: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly actionLog?: readonly ActionLogEntry[];
}): void {
  const { recorder, engine, mode, gameId, state, allowUndo, winnableDealsOnly, actionLog } = params;
  if (actionLog && actionLog.length > 0 && actionLog.length > recorder.getActionCount()) {
    try {
      const setup = deriveSetupFromState(state);
      let cursor = engine.createGame(setup).state;
      recorder.beginGame({
        gameId,
        mode,
        initialState: cursor,
        setup,
        allowUndo,
        winnableDealsOnly,
        startedAtMs: actionLog[0]?.timestampMs,
      });
      for (const entry of actionLog) {
        const next = engine.applyAction(cursor, entry.action).state;
        recorder.recordAction({
          preState: cursor,
          postState: next,
          action: entry.action,
          timestampMs: entry.timestampMs,
        });
        cursor = next;
      }
      return;
    } catch {
      // Fall back cleanly if actionLog cannot be replayed against a custom stub.
    }
  }
  if (!recorder.isActive()) {
    recorder.beginGame({
      gameId,
      mode,
      initialState: state,
      allowUndo,
      winnableDealsOnly,
    });
  }
}

export function isEquivalentRoomConnectionInfo(
  a: RoomConnectionInfo,
  b: RoomConnectionInfo,
): boolean {
  if (
    a.mode !== b.mode ||
    a.status !== b.status ||
    a.roomCode !== b.roomCode ||
    a.isHost !== b.isHost ||
    a.role !== b.role ||
    a.reconnectAttempt !== b.reconnectAttempt ||
    a.errorMessage !== b.errorMessage
  ) {
    return false;
  }
  if (a.latencyMs === null && b.latencyMs === null) {
    return true;
  }
  if (a.latencyMs === null || b.latencyMs === null) {
    return false;
  }
  return Math.abs(a.latencyMs - b.latencyMs) < 25;
}

/**
 * Returns true ONLY when the local browser is an active online Host with at least
 * one connected non-host guest or spectator, guarding against accidental tab close.
 */
export function shouldConfirmBeforeUnload(params: {
  readonly mode: GameMode | null;
  readonly lobby: LobbyState | null;
}): boolean {
  if (params.mode !== 'online_host' || !params.lobby) {
    return false;
  }
  const hasConnectedGuest = params.lobby.players.some(
    (p) => !p.isHost && p.connectionStatus !== 'offline',
  );
  if (hasConnectedGuest) {
    return true;
  }
  return (params.lobby.spectators ?? []).some((s) => !s.isHost && s.connected);
}

/**
 * Derives concise live presence & seat-change toast notices from consecutive
 * authoritative `LobbyState` snapshots (pure and deterministic for testing).
 */
export function deriveLobbyPresenceNotices(
  prevLobby: LobbyState | null,
  nextLobby: LobbyState,
  localPlayerId: string,
): readonly { readonly kind: GameNoticeKind; readonly text: string }[] {
  if (!prevLobby || prevLobby.roomCode !== nextLobby.roomCode) {
    return [];
  }
  const notices: { readonly kind: GameNoticeKind; readonly text: string }[] = [];

  const prevRealPlayers = new Map(
    prevLobby.players
      .filter((p) => !p.playerId.startsWith('vacant_'))
      .map((p) => [p.playerId, p] as const),
  );
  const nextRealPlayers = new Map(
    nextLobby.players
      .filter((p) => !p.playerId.startsWith('vacant_'))
      .map((p) => [p.playerId, p] as const),
  );
  const prevSpecs = new Map((prevLobby.spectators ?? []).map((s) => [s.playerId, s] as const));
  const nextSpecs = new Map((nextLobby.spectators ?? []).map((s) => [s.playerId, s] as const));

  const movedToSpecIds = new Set<string>();
  const claimedSeatIds = new Set<string>();

  // 1. Seated player moved to Spectators (stepped away / released)
  for (const [id, prevP] of prevRealPlayers) {
    if (!nextRealPlayers.has(id) && nextSpecs.has(id)) {
      movedToSpecIds.add(id);
      if (id !== localPlayerId) {
        notices.push({ kind: 'presence', text: `${prevP.name} stepped away` });
      }
    }
  }

  // 2. Spectator promoted / claimed a seat
  for (const [id, nextP] of nextRealPlayers) {
    if (prevSpecs.has(id) && !prevRealPlayers.has(id)) {
      claimedSeatIds.add(id);
      if (id !== localPlayerId) {
        const primaryInv = nextP.assignedInvestigatorIds[0];
        const roleLabel = primaryInv ? INVESTIGATORS[primaryInv]?.name : null;
        notices.push({
          kind: 'presence',
          text: roleLabel ? `${nextP.name} claimed ${roleLabel}` : `${nextP.name} took a seat`,
        });
      }
    }
  }

  // 3. Brand-new seated player joined, or existing player disconnected/reconnected
  for (const [id, nextP] of nextRealPlayers) {
    if (claimedSeatIds.has(id)) continue;
    const prevP = prevRealPlayers.get(id);
    if (!prevP) {
      if (id !== localPlayerId) {
        notices.push({ kind: 'presence', text: `${nextP.name} joined the table` });
      }
      continue;
    }
    if (id !== localPlayerId) {
      if (prevP.connectionStatus !== 'offline' && nextP.connectionStatus === 'offline') {
        notices.push({ kind: 'warning', text: `${nextP.name} disconnected` });
      } else if (prevP.connectionStatus === 'offline' && nextP.connectionStatus === 'connected') {
        notices.push({ kind: 'presence', text: `${nextP.name} reconnected` });
      }
    }
  }

  // 4. Spectators joining or leaving
  for (const [id, nextS] of nextSpecs) {
    if (!prevSpecs.has(id) && !movedToSpecIds.has(id) && id !== localPlayerId) {
      notices.push({ kind: 'presence', text: `${nextS.name} is watching` });
    }
  }
  for (const [id, prevS] of prevSpecs) {
    if (!nextSpecs.has(id) && !claimedSeatIds.has(id) && id !== localPlayerId) {
      notices.push({ kind: 'presence', text: `${prevS.name} stopped watching` });
    }
  }

  // 5. Mid-game seat swap or explicit proxy changes
  if (prevLobby.phase === 'in_game' && nextLobby.phase === 'in_game') {
    let seatsReassigned = false;
    for (const [id, nextP] of nextRealPlayers) {
      const prevP = prevRealPlayers.get(id);
      if (
        prevP &&
        prevP.assignedInvestigatorIds.join(',') !== nextP.assignedInvestigatorIds.join(',')
      ) {
        seatsReassigned = true;
        break;
      }
    }
    if (seatsReassigned) {
      notices.push({ kind: 'info', text: 'Investigator seats updated' });
    }

    for (const nextSeat of nextLobby.players) {
      const primaryInv = nextSeat.assignedInvestigatorIds[0];
      if (!primaryInv) continue;
      const prevSeat = prevLobby.players.find((p) => p.assignedInvestigatorIds.includes(primaryInv));
      if (
        prevSeat &&
        nextSeat.proxyByPlayerId &&
        nextSeat.proxyByPlayerId !== prevSeat.proxyByPlayerId
      ) {
        const proxyName =
          nextLobby.players.find((p) => p.playerId === nextSeat.proxyByPlayerId)?.name ??
          nextLobby.spectators?.find((s) => s.playerId === nextSeat.proxyByPlayerId)?.name ??
          'Teammate';
        const invLabel = INVESTIGATORS[primaryInv]?.name ?? nextSeat.name;
        notices.push({ kind: 'info', text: `${proxyName} is playing for ${invLabel}` });
      }
    }
  }

  return notices;
}

function makeIdleConnectionInfo(localPlayerId: string): RoomConnectionInfo {
  return {
    mode: 'solo',
    status: 'idle',
    roomCode: null,
    inviteUrl: null,
    localPlayerId,
    isHost: false,
    latencyMs: null,
    reconnectAttempt: 0,
    lastSyncedAt: null,
    errorMessage: null,
  };
}

function isPlayerAuthorizedForAction(
  state: GameState,
  lobby: LobbyState | null,
  localPlayerId: string,
  action: GameAction,
): boolean {
  if (!lobby || lobby.mode === 'solo' || lobby.mode === 'local') {
    return true;
  }
  const req = getActionActorRequirement(state, action);
  if (req.allowAnyAssignedPlayer) {
    return (
      lobby.players.some((p) => p.playerId === localPlayerId && p.openForClaim !== true) ||
      lobby.players.some((p) => p.proxyByPlayerId === localPlayerId) ||
      (lobby.gmControlAllPlayerIds?.includes(localPlayerId) ?? false)
    );
  }
  if (!req.requiredInvestigatorId) {
    return false;
  }
  return canPlayerControlInvestigator(lobby, localPlayerId, req.requiredInvestigatorId);
}

export function useGameController(
  options: UseGameControllerOptions = {},
): GameControllerViewModel {
  const {
    engine = liveEngineAdapter,
    peerConfig,
    expectedWardHash,
    expectedGmHash,
    initialInviteSearch,
    autoJoinInvite = true,
    defaultPlaybackSpeed = 'normal',
    coachScorerLoader,
    botThinkDelayMs = BOT_THINK_DELAY_MS,
    disableTelemetry = false,
    createTransportOverride,
  } = options;

  const disableTelemetryRef = useRef<boolean>(disableTelemetry);
  disableTelemetryRef.current = disableTelemetry;

  const storageRef = useRef<StoragePair>(options.storage ?? getDefaultStoragePair());
  const storage = storageRef.current;

  const [wardStatus, setWardStatus] = useState<WardStatus>(() =>
    getWardStatus(storage, expectedWardHash),
  );
  const [gmStatus, setGmStatus] = useState<GmStatus>(() =>
    getGmStatus(storage, expectedGmHash),
  );

  const [profile, setProfile] = useState(() => loadOrCreatePlayerProfile(storage.local));
  const initialParsedInvite = parseInviteFromUrl(initialInviteSearch);
  const [pendingInviteRoomCode, setPendingInviteRoomCode] = useState<string | null>(
    () => initialParsedInvite?.roomCode ?? null,
  );
  const [pendingInviteAsSpectator, setPendingInviteAsSpectator] = useState<boolean>(
    () => initialParsedInvite?.asSpectator ?? false,
  );
  const [mirroredSnapshot, setMirroredSnapshot] = useState<SavedGameBundle | null>(() =>
    loadMirroredSnapshot(undefined, storage.local),
  );

  const [mode, setMode] = useState<GameMode | null>(null);
  const [lobby, setLobby] = useState<LobbyState | null>(null);
  const [localSeats, setLocalSeatsState] = useState<readonly LocalSeatDraft[]>([]);
  const [liveState, setLiveState] = useState<GameState | null>(null);
  const [stateSeq, setStateSeq] = useState<number>(0);
  const [roomStatus, setRoomStatus] = useState<RoomConnectionInfo>(() =>
    makeIdleConnectionInfo(profile.playerId),
  );
  const [lastError, setLastError] = useState<string | null>(null);
  const [undoStatusState, setUndoStatusState] = useState<UndoStatus>({
    canUndo: false,
    undoBlockedReason: UNDO_BLOCKED_EMPTY,
    depth: 0,
  });
  const [activePings, setActivePings] = useState<readonly BoardPing[]>([]);
  const pingTimersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const [notifications, setNotifications] = useState<readonly GameNotice[]>([]);
  const noticeTimersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const noticeCounterRef = useRef<number>(0);
  const prevLobbyForNoticesRef = useRef<LobbyState | null>(null);
  const prevConnStatusRef = useRef<ConnectionStatus>('idle');
  const [isActionInFlight, setIsActionInFlight] = useState<boolean>(false);
  const isActionInFlightRef = useRef<boolean>(false);
  const inFlightTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const prevIsMyTurnRef = useRef<boolean>(false);

  // Lazy AI Coach & Authoritative Bot Loop state
  const [coachEnabled, setCoachEnabledState] = useState<boolean>(() =>
    loadCoachEnabled(storage.local, false),
  );
  const [aiEnginePreference, setAiEnginePreferenceState] = useState<AiEnginePreference>(() =>
    loadAiEnginePreference(storage.local, 'cpu'),
  );
  const [aiEngineStatus, setAiEngineStatus] = useState<AiEngineStatus>('cpu');
  const [coachScorer, setCoachScorer] = useState<CoachScorer | null>(null);
  const [coachLoading, setCoachLoading] = useState<boolean>(false);
  const [asyncCoachEvaluation, setAsyncCoachEvaluation] = useState<CoachEvaluation | null>(null);
  const coachLoadRequestedRef = useRef<boolean>(false);
  const loadedEnginePrefRef = useRef<AiEnginePreference | null>(null);
  const webGpuSupported = useMemo<boolean>(() => isWebGpuFeatureDetected(), []);
  const botTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const botDispatchingRef = useRef<boolean>(false);

  // Telemetry state & recorder
  const telemetryRecorderRef = useRef<GameTelemetryRecorder | null>(null);
  if (!telemetryRecorderRef.current) {
    telemetryRecorderRef.current = new GameTelemetryRecorder();
  }
  const prevLiveStateRef = useRef<GameState | null>(null);
  const finalizedGameIdRef = useRef<string | null>(null);

  const [currentActionCount, setCurrentActionCount] = useState<number>(0);
  const [lastCompletedRecord, setLastCompletedRecord] = useState<GameTelemetryRecord | null>(null);
  const [telemetryArchive, setTelemetryArchive] = useState<readonly GameTelemetryRecord[]>(() =>
    disableTelemetry ? EMPTY_TELEMETRY_ARCHIVE : loadTelemetryArchive(storage.local),
  );
  const [uploadStatus, setUploadStatus] = useState<TelemetryUploadStatus>('idle');
  const [lastIssueUrl, setLastIssueUrl] = useState<string | null>(null);
  const [lastUploadError, setLastUploadError] = useState<string | null>(null);
  const [hasAutoUploadToken, setHasAutoUploadToken] = useState<boolean>(() =>
    disableTelemetry ? false : hasGithubUploadToken(storage.local),
  );

  const soundRef = useRef<SoundEngine | null>(null);
  if (!soundRef.current) {
    soundRef.current = new SoundEngine({ storage: storage.local });
  }
  const [soundMuted, setSoundMutedState] = useState<boolean>(() => soundRef.current!.isMuted());
  const [soundVolume, setSoundVolumeState] = useState<number>(() => soundRef.current!.getVolume());
  const [soundHaptics, setSoundHapticsState] = useState<boolean>(() =>
    soundRef.current!.isHapticsEnabled(),
  );

  const wakeLockRef = useRef<ScreenWakeLockController | null>(null);
  const [wakeLockState, setWakeLockState] = useState<ScreenWakeLockState>(() => {
    const controller = new ScreenWakeLockController({
      storage: storage.local,
      onChange: (next) => setWakeLockState(next),
    });
    wakeLockRef.current = controller;
    return controller.getState();
  });

  const initialPlaybackSpeed = useRef<PlaybackSpeed | null>(null);
  if (initialPlaybackSpeed.current === null) {
    initialPlaybackSpeed.current = loadPlaybackSpeed(storage.local, defaultPlaybackSpeed);
  }

  const [playbackState, setPlaybackState] = useState<PlaybackState>(() => ({
    displaySnapshot: null,
    latestSnapshot: null,
    activeEvent: null,
    queue: [],
    eventHistory: [],
    seenEventSeqs: [],
    speed: initialPlaybackSpeed.current!,
    isPaused: false,
    focusedEventSeq: null,
    focusedLocations: [],
  }));

  const playbackRunnerRef = useRef<PlaybackRunner | null>(null);
  if (!playbackRunnerRef.current) {
    playbackRunnerRef.current = new PlaybackRunner({
      speed: initialPlaybackSpeed.current!,
      onChange: (next) => {
        setPlaybackState(next);
      },
      onEventActivated: (event) => {
        soundRef.current?.playForEvent(event);
      },
    });
  }

  const transportRef = useRef<GameTransport | null>(null);
  const unsubsRef = useRef<(() => void)[]>([]);
  const autoJoinAttemptedRef = useRef(false);

  const clearAllPings = useCallback(() => {
    for (const timer of pingTimersRef.current.values()) {
      clearTimeout(timer);
    }
    pingTimersRef.current.clear();
    setActivePings([]);
  }, []);

  const clearInFlight = useCallback(() => {
    if (inFlightTimerRef.current !== null) {
      clearTimeout(inFlightTimerRef.current);
      inFlightTimerRef.current = null;
    }
    if (isActionInFlightRef.current) {
      isActionInFlightRef.current = false;
      setIsActionInFlight(false);
    }
  }, []);

  const markInFlight = useCallback(() => {
    if (inFlightTimerRef.current !== null) {
      clearTimeout(inFlightTimerRef.current);
    }
    isActionInFlightRef.current = true;
    setIsActionInFlight(true);
    inFlightTimerRef.current = setTimeout(() => {
      inFlightTimerRef.current = null;
      isActionInFlightRef.current = false;
      setIsActionInFlight(false);
    }, ACTION_IN_FLIGHT_TIMEOUT_MS);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    const timer = noticeTimersRef.current.get(id);
    if (timer !== undefined) {
      clearTimeout(timer);
      noticeTimersRef.current.delete(id);
    }
    setNotifications((prev) => prev.filter((n) => n.id !== id));
  }, []);

  const clearAllNotices = useCallback(() => {
    for (const timer of noticeTimersRef.current.values()) {
      clearTimeout(timer);
    }
    noticeTimersRef.current.clear();
    setNotifications([]);
  }, []);

  const pushNotice = useCallback((kind: GameNoticeKind, text: string) => {
    noticeCounterRef.current += 1;
    const id = `notice_${Date.now()}_${noticeCounterRef.current}`;
    const entry: GameNotice = { id, kind, text, createdAt: Date.now() };
    setNotifications((prev) => {
      const next = [...prev, entry];
      return next.length > 4 ? next.slice(next.length - 4) : next;
    });
    const timer = setTimeout(() => {
      noticeTimersRef.current.delete(id);
      setNotifications((prev) => prev.filter((n) => n.id !== id));
    }, GAME_NOTICE_TTL_MS);
    noticeTimersRef.current.set(id, timer);
  }, []);

  const detachTransport = useCallback(() => {
    if (botTimerRef.current !== null) {
      clearTimeout(botTimerRef.current);
      botTimerRef.current = null;
    }
    botDispatchingRef.current = false;
    for (const unsub of unsubsRef.current) {
      unsub();
    }
    unsubsRef.current = [];
    if (transportRef.current) {
      transportRef.current.dispose();
      transportRef.current = null;
    }
    prevLiveStateRef.current = null;
    prevIsMyTurnRef.current = false;
    prevLobbyForNoticesRef.current = null;
    prevConnStatusRef.current = 'idle';
    telemetryRecorderRef.current?.reset();
    setCurrentActionCount(0);
    setUndoStatusState({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_EMPTY,
      depth: 0,
    });
    clearInFlight();
    clearAllPings();
  }, [clearAllPings, clearInFlight]);

  const attachTransport = useCallback(
    (transport: GameTransport) => {
      detachTransport();
      transportRef.current = transport;
      setMode(transport.mode);
      const initialConn = transport.getConnectionInfo();
      prevConnStatusRef.current = initialConn.status;
      setRoomStatus(initialConn);
      const initialLobby = transport.getLobby();
      prevLobbyForNoticesRef.current = initialLobby;
      setLobby(initialLobby);
      setLocalSeatsState(transport.getLocalSeats ? transport.getLocalSeats() : []);
      setLastError(null);

      const unsubLobby = transport.subscribe('lobbyChanged', (nextLobby) => {
        if (transport.mode === 'online_host' || transport.mode === 'online_guest') {
          const derived = deriveLobbyPresenceNotices(
            prevLobbyForNoticesRef.current,
            nextLobby,
            profile.playerId,
          );
          for (const item of derived) {
            pushNotice(item.kind, item.text);
          }
        }
        prevLobbyForNoticesRef.current = nextLobby;
        setLobby(nextLobby);
        if (transport.getLocalSeats) {
          setLocalSeatsState([...transport.getLocalSeats()]);
        }
        if (transport.getUndoStatus) {
          setUndoStatusState(transport.getUndoStatus());
        }
      });

      const unsubState = transport.subscribe('stateUpdated', (payload) => {
        clearInFlight();
        const prevState = prevLiveStateRef.current;

        if (!disableTelemetryRef.current) {
          const recorder = telemetryRecorderRef.current!;
          const authoritativeGameId =
            payload.gameId ?? transport.getLobby()?.gameId ?? undefined;
          const currentAllowUndo = transport.getLobby()?.allowUndo ?? true;
          const currentWinnableDealsOnly = transport.getLobby()?.winnableDealsOnly ?? true;

          if (payload.undoApplied) {
            const snapshot = recorder.buildRecord();
            if (snapshot && snapshot.actions.length > 0) {
              const trimmedActions = snapshot.actions.slice(0, snapshot.actions.length - 1);
              const nextCounts: Record<string, number> = {};
              for (const step of trimmedActions) {
                nextCounts[step.action.type] = (nextCounts[step.action.type] ?? 0) + 1;
              }
              recorder.restoreFromRecord(
                {
                  ...snapshot,
                  actions: trimmedActions,
                  totalActions: trimmedActions.length,
                  actionCountsByType: nextCounts,
                },
                payload.state,
              );
            }
          } else if (payload.stateSeq === 1 && !payload.appliedAction) {
            recorder.beginGame({
              gameId: authoritativeGameId,
              mode: transport.mode,
              initialState: payload.state,
              allowUndo: currentAllowUndo,
              winnableDealsOnly: currentWinnableDealsOnly,
            });
            finalizedGameIdRef.current = null;
            setUploadStatus('idle');
            setLastIssueUrl(null);
            setLastUploadError(null);
          } else if (payload.appliedAction) {
            if (!recorder.isActive() && prevState) {
              recorder.beginGame({
                gameId: authoritativeGameId,
                mode: transport.mode,
                initialState: prevState,
                allowUndo: currentAllowUndo,
                winnableDealsOnly: currentWinnableDealsOnly,
              });
            }
            if (prevState) {
              recorder.recordAction({
                preState: prevState,
                postState: payload.state,
                action: payload.appliedAction,
              });
            }
          } else if (payload.isInitialSync) {
            syncTelemetryRecorderFromResync({
              recorder,
              engine,
              mode: transport.mode,
              gameId: authoritativeGameId,
              state: payload.state,
              allowUndo: currentAllowUndo,
              winnableDealsOnly: currentWinnableDealsOnly,
              actionLog: payload.actionLog,
            });
          }

          setCurrentActionCount(recorder.getActionCount());

          if (
            payload.state.outcome.status !== 'ongoing' &&
            recorder.isActive() &&
            finalizedGameIdRef.current !== recorder.getGameId()
          ) {
            const completed = recorder.finalize(payload.state);
            if (completed) {
              finalizedGameIdRef.current = completed.gameId;
              setLastCompletedRecord(completed);
              const updatedArchive = saveRecordToArchive(completed, storage.local);
              setTelemetryArchive(updatedArchive);

              // Auto-upload finished game when local PAT is configured (works for both
              // Host and Guest; local receipt tracking + GitHub Actions CI dedupe by shared gameId).
              const token = getGithubUploadToken(storage.local);
              if (token) {
                setUploadStatus('uploading');
                setLastUploadError(null);
                void submitRecordToGithubApi(completed, token, { storage: storage.local }).then(
                  (res) => {
                    if (res.ok) {
                      setUploadStatus('uploaded');
                      setLastIssueUrl(res.issueUrl);
                      setLastUploadError(null);
                      const marked = markRecordSubmittedInArchive(
                        completed.gameId,
                        { issueNumber: res.issueNumber, issueUrl: res.issueUrl },
                        storage.local,
                      );
                      setTelemetryArchive(marked);
                      const refreshed = marked.find((r) => r.gameId === completed.gameId) ?? completed;
                      setLastCompletedRecord(refreshed);
                    } else {
                      setUploadStatus('error');
                      setLastUploadError(res.error);
                    }
                  },
                );
              }
            }
          }
        }

        prevLiveStateRef.current = payload.state;

        if (payload.undoStatus) {
          setUndoStatusState(payload.undoStatus);
        } else if (transport.getUndoStatus) {
          setUndoStatusState(transport.getUndoStatus());
        }

        setLiveState(payload.state);
        setStateSeq(payload.stateSeq);
        const latestSnapshot = createBoardVisualSnapshot(payload.state);
        if (payload.isInitialSync || payload.undoApplied) {
          playbackRunnerRef.current?.hydrate(
            latestSnapshot,
            payload.eventHistory ?? transport.getEventHistory(),
          );
        } else {
          playbackRunnerRef.current?.enqueue(payload.events, latestSnapshot);
        }
      });

      const unsubPing = transport.subscribe('boardPing', (ping) => {
        setActivePings((prev) => [...prev.filter((p) => p.id !== ping.id), ping]);
        soundRef.current?.play('map_ping');
        const existingTimer = pingTimersRef.current.get(ping.id);
        if (existingTimer !== undefined) {
          clearTimeout(existingTimer);
        }
        const timer = setTimeout(() => {
          pingTimersRef.current.delete(ping.id);
          setActivePings((prev) => prev.filter((p) => p.id !== ping.id));
        }, BOARD_PING_TTL_MS);
        pingTimersRef.current.set(ping.id, timer);
      });

      const unsubRejected = transport.subscribe('actionRejected', (payload) => {
        clearInFlight();
        if (payload.code === 'stale_state') {
          pushNotice('sync', 'Reconnected and synced');
          return;
        }
        setLastError(payload.reason);
      });

      const unsubConn = transport.subscribe('connectionChanged', (conn) => {
        const prevStatus = prevConnStatusRef.current;
        prevConnStatusRef.current = conn.status;
        if (
          (transport.mode === 'online_host' || transport.mode === 'online_guest') &&
          (prevStatus === 'reconnecting' || prevStatus === 'offline') &&
          conn.status === 'connected'
        ) {
          pushNotice('sync', 'Reconnected and synced');
        }
        setRoomStatus((prev) => (isEquivalentRoomConnectionInfo(prev, conn) ? prev : conn));
        if (conn.errorMessage) {
          setLastError(conn.errorMessage);
        }
      });

      const unsubError = transport.subscribe('error', (err) => {
        setLastError(err.message);
      });

      const unsubMigrated = transport.subscribe('hostMigrated', (payload) => {
        if (payload.newRoomCode) {
          setPendingInviteRoomCode(payload.newRoomCode);
        }
      });

      unsubsRef.current = [
        unsubLobby,
        unsubState,
        unsubPing,
        unsubRejected,
        unsubConn,
        unsubError,
        unsubMigrated,
      ];
    },
    [clearInFlight, detachTransport, engine, profile.playerId, pushNotice, storage.local],
  );

  // Mobile app-switch / network-restore wake recovery for active online rooms
  useEffect(() => {
    return attachMobileWakeRecovery(() => transportRef.current);
  }, []);

  // Quietly hydrate Layer-1 proven-winnable seed bank once Ward Gate unlocks
  useEffect(() => {
    if (wardStatus.unlocked) {
      void loadProvenWinnableSeeds().catch(() => {});
    }
  }, [wardStatus.unlocked]);

  // Keep phone screen awake during active Solo, Local, or Online gameplay
  useEffect(() => {
    const isOngoing = liveState !== null && liveState.outcome.status === 'ongoing';
    const isActiveOnline = mode === 'online_host' || mode === 'online_guest';
    wakeLockRef.current?.setGameActive(isOngoing || isActiveOnline);
  }, [liveState, mode]);

  // Guard against accidental tab swipe-close ONLY when active online Host has connected peers
  useEffect(() => {
    if (typeof window === 'undefined' || !shouldConfirmBeforeUnload({ mode, lobby })) {
      return undefined;
    }
    const onBeforeUnload = (ev: BeforeUnloadEvent) => {
      ev.preventDefault();
      ev.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => {
      window.removeEventListener('beforeunload', onBeforeUnload);
    };
  }, [mode, lobby]);

  useEffect(() => {
    return () => {
      detachTransport();
      clearAllNotices();
      wakeLockRef.current?.dispose();
      playbackRunnerRef.current?.dispose();
      soundRef.current?.dispose();
    };
  }, [clearAllNotices, detachTransport]);

  // -------------------------------------------------------------------------
  // Ward Gate Actions
  // -------------------------------------------------------------------------

  const unlockWard = useCallback(
    async (passphrase: string, remember = false): Promise<WardUnlockResult> => {
      const result = await unlockWardStorage(passphrase, {
        remember,
        storage,
        expectedHash: expectedWardHash,
      });
      setWardStatus(result.status);
      if (result.ok) {
        soundRef.current?.play('ward_unlock');
      }
      return result;
    },
    [storage, expectedWardHash],
  );

  const lockWard = useCallback(() => {
    detachTransport();
    lockWardStorage(storage);
    setWardStatus(getWardStatus(storage, expectedWardHash));
    setMode(null);
    setLobby(null);
    setLiveState(null);
    setStateSeq(0);
    playbackRunnerRef.current?.reset();
    setRoomStatus(makeIdleConnectionInfo(profile.playerId));
  }, [detachTransport, storage, expectedWardHash, profile.playerId]);

  // -------------------------------------------------------------------------
  // Profile & Room Lifecycle
  // -------------------------------------------------------------------------

  const setPlayerName = useCallback(
    (name: string) => {
      const trimmed = name.trim().slice(0, 24) || 'Investigator';
      const updated = { ...profile, name: trimmed };
      setProfile(updated);
      savePlayerProfile(updated, storage.local);
      transportRef.current?.updateLocalPlayer({ name: trimmed });
    },
    [profile, storage.local],
  );

  const openSoloLobby = useCallback(
    (opts?: {
      readonly difficulty?: Difficulty;
      readonly targetPlayerCount?: PlayerCount;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
    }) => {
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
          })
        : new LocalGameTransport({
            mode: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            engine,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
            storage: storage.local,
          });
      attachTransport(transport);
    },
    [attachTransport, createTransportOverride, engine, profile.name, profile.playerId, storage.local],
  );

  const startQuickSoloGame = useCallback(
    (opts?: {
      readonly difficulty?: Difficulty;
      readonly targetPlayerCount?: PlayerCount;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
      readonly seats?: readonly LocalSeatDraft[];
      readonly seed?: number;
    }): { readonly ok: true } | { readonly ok: false; readonly reason: string } => {
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
          })
        : new LocalGameTransport({
            mode: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            engine,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
            storage: storage.local,
          });
      attachTransport(transport);
      if (opts?.seats && transport.setLocalSeats) {
        transport.setLocalSeats(opts.seats);
      }
      const res = transport.startGame({ seed: opts?.seed });
      if (!res.ok) {
        setLastError(res.reason);
      }
      return res;
    },
    [attachTransport, createTransportOverride, engine, profile.name, profile.playerId, storage.local],
  );

  const startBotSpectateLobby = useCallback(
    (
      countOrOptions?:
        | PlayerCount
        | {
            readonly targetPlayerCount?: PlayerCount;
            readonly difficulty?: Difficulty;
            readonly allowUndo?: boolean;
            readonly winnableDealsOnly?: boolean;
            readonly autoStart?: boolean;
            readonly seed?: number;
          },
    ): { readonly ok: true } | { readonly ok: false; readonly reason: string } => {
      const opts =
        typeof countOrOptions === 'number'
          ? { targetPlayerCount: countOrOptions }
          : (countOrOptions ?? {});
      const count: PlayerCount = opts.targetPlayerCount ?? 4;
      const autoStart = opts.autoStart ?? true;
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            difficulty: opts.difficulty,
            targetPlayerCount: count,
            allowUndo: opts.allowUndo,
            winnableDealsOnly: opts.winnableDealsOnly,
          })
        : new LocalGameTransport({
            mode: 'solo',
            playerId: profile.playerId,
            playerName: profile.name,
            engine,
            difficulty: opts.difficulty,
            targetPlayerCount: count,
            allowUndo: opts.allowUndo,
            winnableDealsOnly: opts.winnableDealsOnly,
            storage: storage.local,
          });
      attachTransport(transport);
      const botSeats: LocalSeatDraft[] = Array.from({ length: count }, (_, idx) => ({
        name: `AI Bot #${idx + 1}`,
        investigatorId: null,
        isBot: true,
      }));
      transport.setLocalSeats?.(botSeats);
      if (transport.getLocalSeats) {
        setLocalSeatsState([...transport.getLocalSeats()]);
      }
      if (!autoStart) {
        return { ok: true };
      }
      const res = transport.startGame({ seed: opts.seed });
      if (!res.ok) {
        setLastError(res.reason);
      }
      return res;
    },
    [attachTransport, createTransportOverride, engine, profile.name, profile.playerId, storage.local],
  );

  const openLocalLobby = useCallback(
    (opts?: {
      readonly difficulty?: Difficulty;
      readonly targetPlayerCount?: PlayerCount;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
    }) => {
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'local',
            playerId: profile.playerId,
            playerName: profile.name,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
          })
        : new LocalGameTransport({
            mode: 'local',
            playerId: profile.playerId,
            playerName: profile.name,
            engine,
            difficulty: opts?.difficulty,
            targetPlayerCount: opts?.targetPlayerCount,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
            storage: storage.local,
          });
      attachTransport(transport);
    },
    [attachTransport, createTransportOverride, engine, profile.name, profile.playerId, storage.local],
  );

  const hostOnlineRoom = useCallback(
    (opts?: {
      readonly playerName?: string;
      readonly difficulty?: Difficulty;
      readonly roomCode?: string;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
    }) => {
      const effectiveName = opts?.playerName?.trim() || profile.name.trim() || 'Investigator';
      if (effectiveName !== profile.name) {
        const nextProfile = { ...profile, name: effectiveName };
        setProfile(nextProfile);
        savePlayerProfile(nextProfile, storage.local);
      }
      setLastError(null);
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const code = opts?.roomCode ? normalizeRoomCode(opts.roomCode) : generateRoomCode();
      const preferredRoomCode = opts?.roomCode && isValidRoomCode(code) ? code : undefined;
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'online_host',
            playerId: profile.playerId,
            playerName: effectiveName,
            roomCode: code,
            preferredRoomCode,
            difficulty: opts?.difficulty,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
          })
        : new PeerJsHostTransport({
            playerId: profile.playerId,
            playerName: effectiveName,
            engine,
            roomCode: code,
            preferredRoomCode,
            difficulty: opts?.difficulty,
            allowUndo: opts?.allowUndo,
            winnableDealsOnly: opts?.winnableDealsOnly,
            peerConfig,
            storage: storage.local,
          });
      attachTransport(transport);
      setPendingInviteRoomCode(null);
    },
    [
      attachTransport,
      createTransportOverride,
      engine,
      peerConfig,
      profile,
      storage.local,
    ],
  );

  const joinOnlineRoom = useCallback(
    (
      rawRoomCode: string,
      opts?: { readonly playerName?: string; readonly asSpectator?: boolean },
    ): { readonly ok: boolean; readonly reason?: string } => {
      const normalized = normalizeRoomCode(rawRoomCode);
      if (!isValidRoomCode(normalized)) {
        const reason = 'Enter a valid Maine room code (e.g. CASCO-4821).';
        setLastError(reason);
        return { ok: false, reason };
      }
      const effectiveName = opts?.playerName?.trim() || profile.name.trim() || 'Investigator';
      if (effectiveName !== profile.name) {
        const nextProfile = { ...profile, name: effectiveName };
        setProfile(nextProfile);
        savePlayerProfile(nextProfile, storage.local);
      }
      setLastError(null);
      playbackRunnerRef.current?.reset();
      setLiveState(null);
      setStateSeq(0);
      const asSpectator = opts?.asSpectator ?? false;
      const transport = createTransportOverride
        ? createTransportOverride({
            kind: 'online_guest',
            playerId: profile.playerId,
            playerName: effectiveName,
            roomCode: normalized,
            asSpectator,
          })
        : new PeerJsGuestTransport({
            roomCode: normalized,
            playerId: profile.playerId,
            playerName: effectiveName,
            asSpectator,
            peerConfig,
            storage: storage.local,
          });
      attachTransport(transport);
      setPendingInviteRoomCode(null);
      setPendingInviteAsSpectator(false);
      return { ok: true };
    },
    [attachTransport, createTransportOverride, peerConfig, profile, storage.local],
  );

  // Auto-join `?room=CASCO-4821` (or `?room=CASCO-4821&watch=1`) as soon as Ward Gate unlocks.
  // If this browser is the returning Host with a locally mirrored snapshot for that exact room,
  // stay on the Lobby Resume banner instead of attempting a Guest join against our own dead ID.
  useEffect(() => {
    if (
      autoJoinInvite &&
      wardStatus.unlocked &&
      pendingInviteRoomCode &&
      !autoJoinAttemptedRef.current &&
      transportRef.current === null
    ) {
      const isReturningHost =
        mirroredSnapshot !== null &&
        mirroredSnapshot.roomCode === pendingInviteRoomCode &&
        mirroredSnapshot.lobby.hostPlayerId === profile.playerId &&
        mirroredSnapshot.lobby.mode === 'online_host';
      if (isReturningHost) {
        autoJoinAttemptedRef.current = true;
        return;
      }
      autoJoinAttemptedRef.current = true;
      joinOnlineRoom(pendingInviteRoomCode, { asSpectator: pendingInviteAsSpectator });
    }
  }, [
    autoJoinInvite,
    wardStatus.unlocked,
    pendingInviteRoomCode,
    pendingInviteAsSpectator,
    mirroredSnapshot,
    profile.playerId,
    joinOnlineRoom,
  ]);

  const leaveRoom = useCallback(() => {
    detachTransport();
    prevLiveStateRef.current = null;
    telemetryRecorderRef.current?.reset();
    setCurrentActionCount(0);
    setMode(null);
    setLobby(null);
    setLocalSeatsState([]);
    setLiveState(null);
    setStateSeq(0);
    setLastError(null);
    playbackRunnerRef.current?.reset();
    setRoomStatus(makeIdleConnectionInfo(profile.playerId));
    setMirroredSnapshot(loadMirroredSnapshot(undefined, storage.local));
    syncRoomUrlInBrowser({ roomCode: null });
  }, [detachTransport, profile.playerId, storage.local]);

  const updateLocalPlayer = useCallback(
    (patch: {
      readonly name?: string;
      readonly ready?: boolean;
      readonly selectedInvestigatorId?: InvestigatorId | null;
    }) => {
      if (patch.name) {
        const trimmed = patch.name.trim().slice(0, 24) || profile.name;
        const nextProfile = { ...profile, name: trimmed };
        setProfile(nextProfile);
        savePlayerProfile(nextProfile, storage.local);
      }
      transportRef.current?.updateLocalPlayer(patch);
    },
    [profile, storage.local],
  );

  const updateLobbySettings = useCallback(
    (patch: {
      readonly difficulty?: Difficulty;
      readonly targetPlayerCount?: PlayerCount;
      readonly seed?: number | null;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
    }) => {
      transportRef.current?.updateLobbySettings(patch);
    },
    [],
  );

  const setLocalRole = useCallback((role: ParticipantRole) => {
    transportRef.current?.setLocalRole?.(role);
  }, []);

  const claimSeat = useCallback((investigatorId: InvestigatorId) => {
    transportRef.current?.claimSeat?.(investigatorId);
  }, []);

  const stepAwayToSpectate = useCallback(() => {
    transportRef.current?.stepAwayToSpectate?.();
  }, []);

  const toggleProxySeat = useCallback((investigatorId: InvestigatorId, enable?: boolean) => {
    transportRef.current?.toggleProxySeat?.(investigatorId, enable);
  }, []);

  const releaseAfkSeat = useCallback((investigatorId: InvestigatorId) => {
    transportRef.current?.releaseAfkSeat?.(investigatorId);
  }, []);

  const addBotSeat = useCallback((investigatorId?: InvestigatorId | null) => {
    transportRef.current?.addBotSeat?.(investigatorId);
    if (transportRef.current?.getLocalSeats) {
      setLocalSeatsState([...transportRef.current.getLocalSeats()]);
    }
  }, []);

  const removeBotSeat = useCallback((playerId: string) => {
    transportRef.current?.removeBotSeat?.(playerId);
  }, []);

  const setSeatBot = useCallback((seatIndexOrPlayerId: number | string, isBot: boolean) => {
    transportRef.current?.setSeatBot?.(seatIndexOrPlayerId, isBot);
    if (transportRef.current?.getLocalSeats) {
      setLocalSeatsState([...transportRef.current.getLocalSeats()]);
    }
  }, []);

  const assignBotToSeat = useCallback((investigatorId: InvestigatorId, enable: boolean) => {
    transportRef.current?.assignBotToSeat?.(investigatorId, enable);
  }, []);

  const setLocalSeats = useCallback((seats: readonly LocalSeatDraft[]) => {
    transportRef.current?.setLocalSeats?.(seats);
    if (transportRef.current?.getLocalSeats) {
      setLocalSeatsState([...transportRef.current.getLocalSeats()]);
    }
  }, []);

  const setSoloPartyCount = useCallback(
    (count: PlayerCount) => {
      const current = transportRef.current;
      if (!current || (current.mode !== 'solo' && current.mode !== 'local')) {
        openSoloLobby({ targetPlayerCount: count });
        return;
      }
      current.updateLobbySettings({ targetPlayerCount: count });
      if (current.getLocalSeats) {
        setLocalSeatsState([...current.getLocalSeats()]);
      }
    },
    [openSoloLobby],
  );

  const randomizeLocalSeats = useCallback(() => {
    const current = transportRef.current;
    if (!current || (current.mode !== 'solo' && current.mode !== 'local')) {
      return;
    }
    const existing = current.getLocalSeats ? current.getLocalSeats() : [];
    const targetCount = current.getLobby()?.targetPlayerCount ?? 2;
    const pool = [...INVESTIGATOR_IDS];
    for (let i = pool.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = pool[i]!;
      pool[i] = pool[j]!;
      pool[j] = tmp;
    }
    const nextSeats: LocalSeatDraft[] = Array.from({ length: targetCount }, (_, i) => ({
      name: existing[i]?.name ?? (current.mode === 'solo' ? `${profile.name} #${i + 1}` : `Investigator ${i + 1}`),
      investigatorId: pool[i] ?? null,
    }));
    current.setLocalSeats?.(nextSeats);
    if (current.getLocalSeats) {
      setLocalSeatsState([...current.getLocalSeats()]);
    }
  }, [profile.name]);

  const startGame = useCallback(
    (opts?: { readonly seed?: number; readonly force?: boolean }) => {
      if (!transportRef.current) {
        return { ok: false as const, reason: 'Join or create a room first.' };
      }
      const res = transportRef.current.startGame(opts);
      if (!res.ok) {
        setLastError(res.reason);
      }
      return res;
    },
    [],
  );

  const requestResync = useCallback(() => {
    transportRef.current?.requestResync();
  }, []);

  // -------------------------------------------------------------------------
  // Save Export / Import & One-Click "Claim Host & Resume"
  // -------------------------------------------------------------------------

  const buildCurrentBundle = useCallback((): SavedGameBundle | null => {
    if (liveState && lobby) {
      return createSavedGameBundle({
        roomCode: roomStatus.roomCode ?? lobby.roomCode ?? null,
        stateSeq: Math.max(1, stateSeq),
        lobby,
        state: liveState,
        eventHistory: playbackState.eventHistory,
      });
    }
    return mirroredSnapshot ?? loadMirroredSnapshot(undefined, storage.local);
  }, [liveState, lobby, roomStatus.roomCode, stateSeq, playbackState.eventHistory, mirroredSnapshot, storage.local]);

  const exportSave = useCallback((): string | null => {
    const bundle = buildCurrentBundle();
    if (!bundle) return null;
    return serializeSavedGameBundle(bundle);
  }, [buildCurrentBundle]);

  const restoreBundleIntoTransport = useCallback(
    (
      bundle: SavedGameBundle,
      targetMode: 'solo' | 'local' | 'online_host',
      roomCode?: string,
    ): ImportSaveResult => {
      const persistentCode = resolvePersistentRoomCode(
        [roomCode, bundle.roomCode, bundle.lobby.roomCode],
        bundle.lobby.gameId ?? bundle.state.seed,
      );
      const code = targetMode === 'online_host' ? persistentCode : null;

      const transport = createTransportOverride
        ? createTransportOverride({
            kind: targetMode,
            playerId: profile.playerId,
            playerName: profile.name,
            roomCode: persistentCode,
            preferredRoomCode: targetMode === 'online_host' ? persistentCode : undefined,
            difficulty: bundle.state.difficulty,
          })
        : targetMode === 'online_host'
          ? new PeerJsHostTransport({
              playerId: profile.playerId,
              playerName: profile.name,
              engine,
              roomCode: persistentCode,
              preferredRoomCode: persistentCode,
              difficulty: bundle.state.difficulty,
              peerConfig,
              storage: storage.local,
            })
          : new LocalGameTransport({
              mode: targetMode,
              playerId: profile.playerId,
              playerName: profile.name,
              engine,
              roomCode: persistentCode,
              difficulty: bundle.state.difficulty,
              storage: storage.local,
            });

      attachTransport(transport);
      const restored = transport.restoreFromBundle(bundle);
      if (!restored.ok) {
        setLastError(restored.reason);
        return { ok: false, error: restored.reason };
      }
      return { ok: true, mode: targetMode, roomCode: code };
    },
    [attachTransport, createTransportOverride, engine, peerConfig, profile.name, profile.playerId, storage.local],
  );

  const importSave = useCallback(
    (
      json: string,
      opts?: { readonly mode?: 'solo' | 'local' | 'online_host'; readonly roomCode?: string },
    ): ImportSaveResult => {
      const parsed = parseSavedGameBundle(json);
      if (!parsed.ok) {
        setLastError(parsed.error);
        return parsed;
      }
      const targetMode =
        opts?.mode ??
        (parsed.bundle.lobby.mode === 'online_host' || parsed.bundle.lobby.mode === 'online_guest'
          ? 'online_host'
          : parsed.bundle.lobby.mode);
      return restoreBundleIntoTransport(
        parsed.bundle,
        targetMode,
        opts?.roomCode ?? parsed.bundle.roomCode ?? undefined,
      );
    },
    [restoreBundleIntoTransport],
  );

  const takeOverHost = useCallback(
    async (opts?: { readonly roomCode?: string }): Promise<TakeOverHostResult> => {
      const bundle = buildCurrentBundle();
      if (!bundle) {
        const reason = 'No active or mirrored game snapshot is available to resume.';
        setLastError(reason);
        return { ok: false, reason };
      }
      const preferredCode = opts?.roomCode ?? roomStatus.roomCode ?? bundle.roomCode ?? undefined;
      const result = restoreBundleIntoTransport(bundle, 'online_host', preferredCode);
      if (!result.ok) {
        return { ok: false, reason: result.error };
      }
      const info = transportRef.current?.getConnectionInfo();
      return {
        ok: true,
        roomCode: info?.roomCode ?? result.roomCode ?? '',
        inviteUrl: info?.inviteUrl ?? null,
      };
    },
    [buildCurrentBundle, restoreBundleIntoTransport, roomStatus.roomCode],
  );

  const resumeMirroredSnapshot = useCallback(
    (targetMode?: 'solo' | 'local' | 'online_host'): ImportSaveResult => {
      const bundle = mirroredSnapshot ?? loadMirroredSnapshot(undefined, storage.local);
      if (!bundle) {
        return { ok: false, error: 'No saved snapshot found on this browser.' };
      }
      const resolvedMode =
        targetMode ??
        (bundle.lobby.mode === 'online_host' || bundle.lobby.mode === 'online_guest'
          ? 'online_host'
          : bundle.lobby.mode);
      return restoreBundleIntoTransport(bundle, resolvedMode, bundle.roomCode ?? undefined);
    },
    [mirroredSnapshot, restoreBundleIntoTransport, storage.local],
  );

  const discardMirroredSnapshot = useCallback(() => {
    clearMirroredSnapshot(undefined, storage.local);
    setMirroredSnapshot(null);
  }, [storage.local]);

  // -------------------------------------------------------------------------
  // Spectator State, Turn Authority, Legal Actions, Blocked Reasons, Dispatch
  // -------------------------------------------------------------------------

  const spectators = useMemo<readonly SpectatorPeer[]>(
    () => lobby?.spectators ?? [],
    [lobby],
  );

  const spectatorCount = useMemo<number>(
    () => spectators.filter((s) => s.connected).length,
    [spectators],
  );

  const isSpectator = useMemo<boolean>(() => {
    if (spectators.some((s) => s.playerId === profile.playerId)) {
      return true;
    }
    if (mode === 'solo' || mode === 'local') {
      return false;
    }
    if (lobby?.players.some((p) => p.playerId === profile.playerId)) {
      return false;
    }
    return roomStatus.role === 'spectator';
  }, [mode, spectators, lobby, profile.playerId, roomStatus.role]);

  // Keep `?room=<CODE>` (and `&watch=1` only when spectating) synchronized in the browser URL
  // for active online sessions so refresh / phone tab reopen auto-rejoins seamlessly.
  useEffect(() => {
    const isOnline = mode === 'online_host' || mode === 'online_guest';
    if (isOnline && roomStatus.roomCode && isValidRoomCode(roomStatus.roomCode)) {
      syncRoomUrlInBrowser({
        roomCode: roomStatus.roomCode,
        asSpectator: isSpectator,
      });
    }
  }, [mode, roomStatus.roomCode, isSpectator]);

  const claimableInvestigators = useMemo<readonly InvestigatorId[]>(() => {
    if (
      !lobby ||
      lobby.phase !== 'in_game' ||
      (mode !== 'online_host' && mode !== 'online_guest')
    ) {
      return [];
    }
    const ids: InvestigatorId[] = [];
    for (const seat of lobby.players) {
      if (seat.playerId !== profile.playerId && isSeatOpenForClaim(seat)) {
        for (const invId of seat.assignedInvestigatorIds) {
          if (!ids.includes(invId)) {
            ids.push(invId);
          }
        }
      }
    }
    return ids;
  }, [lobby, mode, profile.playerId]);

  const proxiedByMeInvestigators = useMemo<readonly InvestigatorId[]>(() => {
    if (
      !lobby ||
      lobby.phase !== 'in_game' ||
      (mode !== 'online_host' && mode !== 'online_guest')
    ) {
      return [];
    }
    const ids: InvestigatorId[] = [];
    for (const seat of lobby.players) {
      if (seat.proxyByPlayerId === profile.playerId) {
        for (const invId of seat.assignedInvestigatorIds) {
          if (!ids.includes(invId)) {
            ids.push(invId);
          }
        }
      }
    }
    return ids;
  }, [lobby, mode, profile.playerId]);

  const seatControls = useMemo<SeatControlsViewModel>(
    () => ({
      claimSeat,
      stepAwayToSpectate,
      toggleProxySeat,
      releaseAfkSeat,
      assignBotToSeat,
      canClaimAnySeat: claimableInvestigators.length > 0,
      claimableInvestigators,
      proxiedByMeInvestigators,
    }),
    [
      claimSeat,
      stepAwayToSpectate,
      toggleProxySeat,
      releaseAfkSeat,
      assignBotToSeat,
      claimableInvestigators,
      proxiedByMeInvestigators,
    ],
  );

  // -------------------------------------------------------------------------
  // Keeper / Game Master Global Override Controls
  // -------------------------------------------------------------------------

  const gmHashProof = useMemo<string | null>(
    () => (gmStatus.unlocked ? getStoredGmHashProof(storage, expectedGmHash) : null),
    [gmStatus.unlocked, storage, expectedGmHash],
  );

  const gmControlAllSeats = useMemo<boolean>(
    () =>
      gmStatus.unlocked &&
      (lobby?.gmControlAllPlayerIds?.includes(profile.playerId) ?? false),
    [gmStatus.unlocked, lobby, profile.playerId],
  );

  const unlockGm = useCallback(
    async (passphrase: string, remember = false): Promise<GmUnlockResult> => {
      const result = await unlockGmModeStorage(passphrase, {
        remember,
        storage,
        expectedHash: expectedGmHash,
      });
      setGmStatus(result.status);
      return result;
    },
    [storage, expectedGmHash],
  );

  const lockGm = useCallback(() => {
    const proof = getStoredGmHashProof(storage, expectedGmHash);
    if (proof && gmControlAllSeats) {
      transportRef.current?.sendGmCommand?.(proof, {
        kind: 'set_gm_control_all',
        enabled: false,
      });
    }
    lockGmModeStorage(storage);
    setGmStatus(getGmStatus(storage, expectedGmHash));
  }, [storage, expectedGmHash, gmControlAllSeats]);

  const gmSwapSeats = useCallback(
    (investigatorA: InvestigatorId, investigatorB: InvestigatorId) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'swap_seats',
        investigatorA,
        investigatorB,
      });
    },
    [gmHashProof],
  );

  const gmAssignSpectatorToSeat = useCallback(
    (spectatorPlayerId: string, investigatorId: InvestigatorId) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'assign_spectator_to_seat',
        spectatorPlayerId,
        investigatorId,
      });
    },
    [gmHashProof],
  );

  const gmMoveSeatToSpectator = useCallback(
    (investigatorId: InvestigatorId) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'move_seat_to_spectator',
        investigatorId,
      });
    },
    [gmHashProof],
  );

  const gmSetSeatProxy = useCallback(
    (investigatorId: InvestigatorId, proxyPlayerId: string | null) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'set_seat_proxy',
        investigatorId,
        proxyPlayerId,
      });
    },
    [gmHashProof],
  );

  const gmSetSeatBot = useCallback(
    (investigatorId: InvestigatorId, isBot: boolean) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'set_seat_bot',
        investigatorId,
        isBot,
      });
    },
    [gmHashProof],
  );

  const gmSetControlAllSeats = useCallback(
    (enabled: boolean) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'set_gm_control_all',
        enabled,
      });
    },
    [gmHashProof],
  );

  const gmSetAllowUndo = useCallback(
    (nextAllowUndo: boolean) => {
      if (!gmHashProof) return;
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'set_allow_undo',
        allowUndo: nextAllowUndo,
      });
    },
    [gmHashProof],
  );

  const gmBecomeHost = useCallback(async (): Promise<TakeOverHostResult> => {
    if (!gmStatus.unlocked || !gmHashProof) {
      const reason = 'Unlock Keeper/GM mode before taking over host controls.';
      setLastError(reason);
      return { ok: false, reason };
    }
    if (mode === 'online_host') {
      return {
        ok: true,
        roomCode: roomStatus.roomCode ?? '',
        inviteUrl: roomStatus.inviteUrl ?? null,
      };
    }
    const targetCode =
      roomStatus.roomCode ?? lobby?.roomCode ?? mirroredSnapshot?.roomCode ?? undefined;
    if (mode === 'online_guest' && targetCode) {
      transportRef.current?.sendGmCommand?.(gmHashProof, {
        kind: 'announce_host_handoff',
        newRoomCode: targetCode,
        newHostPlayerId: profile.playerId,
      });
    }
    return takeOverHost({ roomCode: targetCode });
  }, [
    gmStatus.unlocked,
    gmHashProof,
    mode,
    roomStatus.roomCode,
    roomStatus.inviteUrl,
    lobby?.roomCode,
    mirroredSnapshot?.roomCode,
    profile.playerId,
    takeOverHost,
  ]);

  const gm = useMemo<GmViewModel>(
    () => ({
      unlocked: gmStatus.unlocked,
      controlAllSeats: gmControlAllSeats,
      unlock: unlockGm,
      lock: lockGm,
      swapSeats: gmSwapSeats,
      assignSpectatorToSeat: gmAssignSpectatorToSeat,
      moveSeatToSpectator: gmMoveSeatToSpectator,
      setSeatProxy: gmSetSeatProxy,
      setSeatBot: gmSetSeatBot,
      setControlAllSeats: gmSetControlAllSeats,
      setAllowUndo: gmSetAllowUndo,
      becomeHost: gmBecomeHost,
    }),
    [
      gmStatus.unlocked,
      gmControlAllSeats,
      unlockGm,
      lockGm,
      gmSwapSeats,
      gmAssignSpectatorToSeat,
      gmMoveSeatToSpectator,
      gmSetSeatProxy,
      gmSetSeatBot,
      gmSetControlAllSeats,
      gmSetAllowUndo,
      gmBecomeHost,
    ],
  );

  const canControlAnySeat =
    !isSpectator || proxiedByMeInvestigators.length > 0 || gmControlAllSeats;

  const localInvestigatorIds = useMemo<readonly InvestigatorId[]>(() => {
    if (!liveState) return [];
    if (!canControlAnySeat) return [];
    if (!lobby) {
      return liveState.investigators.map((inv) => inv.id);
    }
    const controlled: InvestigatorId[] = [];
    for (const inv of liveState.investigators) {
      if (canPlayerControlInvestigator(lobby, profile.playerId, inv.id)) {
        controlled.push(inv.id);
      }
    }
    return controlled;
  }, [liveState, lobby, canControlAnySeat, profile.playerId]);

  const activeInvestigatorId = useMemo<InvestigatorId | null>(
    () => (liveState ? getActiveInvestigatorId(liveState) : null),
    [liveState],
  );

  const isMyTurn = useMemo<boolean>(() => {
    if (!canControlAnySeat || !liveState || liveState.outcome.status !== 'ongoing') {
      return false;
    }
    if (!lobby) {
      return true;
    }
    const promptOwner = getPendingPromptOwner(liveState);
    if (promptOwner === 'any') {
      if (lobby.mode === 'solo' || lobby.mode === 'local') {
        return !isSpectator;
      }
      return (
        lobby.players.some((p) => p.playerId === profile.playerId && p.openForClaim !== true) ||
        proxiedByMeInvestigators.length > 0 ||
        gmControlAllSeats
      );
    }
    const targetId = promptOwner ?? activeInvestigatorId;
    if (!targetId) return false;
    return canPlayerControlInvestigator(lobby, profile.playerId, targetId);
  }, [
    canControlAnySeat,
    isSpectator,
    liveState,
    lobby,
    profile.playerId,
    proxiedByMeInvestigators.length,
    gmControlAllSeats,
    activeInvestigatorId,
  ]);

  const legalActions = useMemo<readonly LegalAction[]>(() => {
    if (!canControlAnySeat || !liveState || liveState.outcome.status !== 'ongoing') {
      return [];
    }
    const rawLegal = engine.getLegalActions(liveState);
    return rawLegal.filter((entry) =>
      isPlayerAuthorizedForAction(liveState, lobby, profile.playerId, entry.action),
    );
  }, [canControlAnySeat, engine, liveState, lobby, profile.playerId]);

  const blockedReasons = useMemo<readonly BlockedActionReason[]>(() => {
    if (!canControlAnySeat || !liveState) {
      return [];
    }
    const promptOwner = getPendingPromptOwner(liveState);
    const targetActor =
      (promptOwner && promptOwner !== 'any' ? promptOwner : null) ??
      activeInvestigatorId ??
      localInvestigatorIds[0] ??
      liveState.investigators[0]?.id;
    return engine.getBlockedReasons(liveState, targetActor);
  }, [canControlAnySeat, engine, liveState, activeInvestigatorId, localInvestigatorIds]);

  const inputsLocked = arePlaybackInputsLocked(playbackState);
  const canActNow =
    canControlAnySeat &&
    liveState !== null &&
    liveState.outcome.status === 'ongoing' &&
    !inputsLocked &&
    !isActionInFlight &&
    (isMyTurn || legalActions.length > 0);

  const dispatchAction = useCallback(
    async (action: GameAction): Promise<SendActionResult> => {
      if (!canControlAnySeat) {
        return {
          ok: false,
          requestId: 'spectator_blocked',
          code: 'unauthorized_player',
          reason: SPECTATOR_ACTION_DENIED,
        };
      }
      if (!transportRef.current) {
        return {
          ok: false,
          requestId: 'none',
          code: 'not_in_game',
          reason: 'No active game session.',
        };
      }
      if (isActionInFlightRef.current) {
        return {
          ok: false,
          requestId: 'in_flight',
          code: 'illegal_action',
          reason: 'Previous action is still syncing.',
        };
      }
      if (arePlaybackInputsLocked(playbackRunnerRef.current!.getState())) {
        return {
          ok: false,
          requestId: 'locked',
          code: 'illegal_action',
          reason: 'Wait for the current event sequence to finish (or click Skip Remaining).',
        };
      }
      markInFlight();
      try {
        const res = await transportRef.current.sendAction(action);
        if (!res.ok) {
          if (res.code !== 'stale_state') {
            setLastError(res.reason);
          }
        } else {
          setLastError(null);
        }
        return res;
      } finally {
        clearInFlight();
      }
    },
    [canControlAnySeat, clearInFlight, markInFlight],
  );

  // Online "[Your Turn]" brass chime on false -> true transition (seated or proxying players)
  useEffect(() => {
    const isOnline = mode === 'online_host' || mode === 'online_guest';
    const isOngoing = liveState !== null && liveState.outcome.status === 'ongoing';
    if (isOnline && isOngoing && canControlAnySeat) {
      if (!prevIsMyTurnRef.current && isMyTurn) {
        soundRef.current?.play('turn_ready');
      }
      prevIsMyTurnRef.current = isMyTurn;
    } else {
      prevIsMyTurnRef.current = false;
    }
  }, [isMyTurn, canControlAnySeat, mode, liveState]);

  const allowUndo = lobby?.allowUndo ?? true;
  const winnableDealsOnly = lobby?.winnableDealsOnly ?? true;

  const hasBotSeats = useMemo<boolean>(
    () =>
      Boolean(
        lobby?.players.some((p) => p.isBot === true) ||
          localSeats.some((s) => s.isBot === true),
      ),
    [lobby, localSeats],
  );

  const activeBotInvestigatorId = useMemo<InvestigatorId | 'any' | null>(
    () => getNextBotActor(liveState, lobby),
    [liveState, lobby],
  );

  // Lazy-load AI Coach scorer ONLY when Coach is turned ON or any Bot seat is present (0 KB otherwise)
  useEffect(() => {
    if (!coachEnabled && !hasBotSeats) {
      return;
    }
    if (
      coachScorer !== null &&
      loadedEnginePrefRef.current === aiEnginePreference
    ) {
      return;
    }
    if (
      coachLoadRequestedRef.current &&
      loadedEnginePrefRef.current === aiEnginePreference
    ) {
      return;
    }
    coachLoadRequestedRef.current = true;
    loadedEnginePrefRef.current = aiEnginePreference;
    setCoachLoading(true);
    let cancelled = false;
    const loader = coachScorerLoader
      ? () => coachScorerLoader(aiEnginePreference)
      : undefined;
    void loadDefaultCoachScorer(loader, aiEnginePreference).then((loaded) => {
      if (cancelled) return;
      setCoachScorer(loaded);
      setCoachLoading(false);
      const nextStatus: AiEngineStatus =
        loaded.engineStatus ??
        (aiEnginePreference === 'webgpu' ? 'webgpu_unavailable' : 'cpu');
      setAiEngineStatus(nextStatus);
      if (loaded.fallbackNotice) {
        pushNotice('info', loaded.fallbackNotice);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [
    coachEnabled,
    hasBotSeats,
    coachScorer,
    coachScorerLoader,
    aiEnginePreference,
    pushNotice,
  ]);

  // Authoritative Bot Turn Loop (runs ONLY on Solo/Local or Online Host — never Guests/Spectators)
  useEffect(() => {
    if (botTimerRef.current !== null) {
      clearTimeout(botTimerRef.current);
      botTimerRef.current = null;
    }
    const isAuthoritativeOwner =
      mode === 'solo' || mode === 'local' || mode === 'online_host';
    if (
      !isAuthoritativeOwner ||
      !liveState ||
      liveState.outcome.status !== 'ongoing' ||
      !lobby ||
      lobby.phase !== 'in_game' ||
      inputsLocked ||
      playbackState.isPaused ||
      isActionInFlight ||
      !activeBotInvestigatorId ||
      !coachScorer ||
      botDispatchingRef.current
    ) {
      return undefined;
    }

    const timer = setTimeout(() => {
      botTimerRef.current = null;
      const transport = transportRef.current;
      if (
        !transport ||
        botDispatchingRef.current ||
        playbackRunnerRef.current?.getState().isPaused ||
        arePlaybackInputsLocked(playbackRunnerRef.current!.getState())
      ) {
        return;
      }
      botDispatchingRef.current = true;
      void pickBotActionAsync({
        state: liveState,
        lobby,
        eventHistory: playbackRunnerRef.current?.getState().eventHistory ?? [],
        engine,
        scorer: coachScorer,
      })
        .then((picked) => {
          if (!picked || transportRef.current !== transport) {
            return;
          }
          return transport.sendAction(picked.action);
        })
        .finally(() => {
          botDispatchingRef.current = false;
        });
    }, Math.max(0, botThinkDelayMs));

    botTimerRef.current = timer;
    return () => {
      if (botTimerRef.current === timer) {
        clearTimeout(timer);
        botTimerRef.current = null;
      }
    };
  }, [
    mode,
    liveState,
    lobby,
    inputsLocked,
    playbackState.isPaused,
    isActionInFlight,
    activeBotInvestigatorId,
    coachScorer,
    engine,
    botThinkDelayMs,
  ]);

  // Live AI Strategy Coach evaluation (0 recompute while Event Theater is animating!)
  const syncCoachEvaluation = useMemo<CoachEvaluation | null>(() => {
    if (
      !coachEnabled ||
      !coachScorer ||
      !liveState ||
      liveState.outcome.status !== 'ongoing' ||
      inputsLocked
    ) {
      return null;
    }
    const targetLegal =
      !isSpectator && legalActions.length > 0
        ? legalActions
        : engine.getLegalActions(liveState, activeInvestigatorId ?? undefined);
    return coachScorer.score(liveState, playbackState.eventHistory, targetLegal);
  }, [
    coachEnabled,
    coachScorer,
    liveState,
    inputsLocked,
    isSpectator,
    legalActions,
    engine,
    activeInvestigatorId,
    playbackState.eventHistory,
  ]);

  // Async WebGPU Flagship evaluation when opted into WebGPU tier
  useEffect(() => {
    if (
      !coachEnabled ||
      !coachScorer?.scoreAsync ||
      !liveState ||
      liveState.outcome.status !== 'ongoing' ||
      inputsLocked
    ) {
      setAsyncCoachEvaluation(null);
      return undefined;
    }
    let cancelled = false;
    const targetLegal =
      !isSpectator && legalActions.length > 0
        ? legalActions
        : engine.getLegalActions(liveState, activeInvestigatorId ?? undefined);
    void coachScorer
      .scoreAsync(liveState, playbackState.eventHistory, targetLegal)
      .then((res) => {
        if (!cancelled) {
          setAsyncCoachEvaluation(res);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAsyncCoachEvaluation(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    coachEnabled,
    coachScorer,
    liveState,
    inputsLocked,
    isSpectator,
    legalActions,
    engine,
    activeInvestigatorId,
    playbackState.eventHistory,
  ]);

  const coachEvaluation = coachScorer?.scoreAsync
    ? (asyncCoachEvaluation ?? syncCoachEvaluation)
    : syncCoachEvaluation;

  const toggleCoachEnabled = useCallback(() => {
    setCoachEnabledState((prev) => {
      const next = !prev;
      saveCoachEnabled(next, storage.local);
      return next;
    });
  }, [storage.local]);

  const setEnginePreference = useCallback(
    (preference: AiEnginePreference) => {
      saveAiEnginePreference(preference, storage.local);
      setAiEnginePreferenceState(preference);
      if (preference === 'cpu') {
        setAiEngineStatus('cpu');
      }
      if (loadedEnginePrefRef.current !== preference) {
        coachLoadRequestedRef.current = false;
      }
    },
    [storage.local],
  );

  const applyBestSuggestion = useCallback(async (): Promise<SendActionResult> => {
    const best = coachEvaluation?.suggestions[0];
    if (!best) {
      return {
        ok: false,
        requestId: 'coach_empty',
        code: 'illegal_action',
        reason: 'No AI Coach suggestion is currently available.',
      };
    }
    return dispatchAction(best.action);
  }, [coachEvaluation, dispatchAction]);

  const coach = useMemo<CoachViewModel>(
    () => ({
      enabled: coachEnabled,
      loading: coachLoading,
      ready: coachScorer !== null,
      modelSource: coachEvaluation?.modelSource ?? coachScorer?.source ?? 'none',
      winProb: coachEvaluation ? coachEvaluation.winProb : null,
      suggestions: coachEvaluation ? coachEvaluation.suggestions : [],
      toggleEnabled: toggleCoachEnabled,
      applyBestSuggestion,
      enginePreference: aiEnginePreference,
      engineStatus: aiEngineStatus,
      engineBackend: coachScorer?.backend ?? (coachScorer ? 'heuristic' : 'none'),
      webGpuSupported,
      setEnginePreference,
    }),
    [
      coachEnabled,
      coachLoading,
      coachScorer,
      coachEvaluation,
      toggleCoachEnabled,
      applyBestSuggestion,
      aiEnginePreference,
      aiEngineStatus,
      webGpuSupported,
      setEnginePreference,
    ],
  );

  const isOnlineNonActive =
    (mode === 'online_host' || mode === 'online_guest') && !isMyTurn;

  const canUndo =
    canControlAnySeat &&
    allowUndo &&
    liveState !== null &&
    liveState.outcome.status === 'ongoing' &&
    !inputsLocked &&
    !isOnlineNonActive &&
    undoStatusState.canUndo;

  const undoBlockedReason: string | null = useMemo(() => {
    if (canUndo) return null;
    if (!canControlAnySeat) return SPECTATOR_ACTION_DENIED;
    if (!allowUndo) return UNDO_BLOCKED_DISABLED;
    if (!liveState || liveState.outcome.status !== 'ongoing') return UNDO_BLOCKED_EMPTY;
    if (inputsLocked) return 'Wait for current events to finish';
    if (isOnlineNonActive) return 'Only the active investigator can undo';
    return undoStatusState.undoBlockedReason ?? UNDO_BLOCKED_EMPTY;
  }, [
    canUndo,
    canControlAnySeat,
    allowUndo,
    liveState,
    inputsLocked,
    isOnlineNonActive,
    undoStatusState.undoBlockedReason,
  ]);

  const undoLastAction = useCallback(async (): Promise<SendActionResult> => {
    if (!canControlAnySeat) {
      return {
        ok: false,
        requestId: 'undo_spectator',
        code: 'unauthorized_player',
        reason: SPECTATOR_ACTION_DENIED,
      };
    }
    const transport = transportRef.current;
    if (!transport || !transport.sendUndo) {
      return {
        ok: false,
        requestId: 'undo_none',
        code: 'not_in_game',
        reason: 'Undo is not available in this session.',
      };
    }
    if (isActionInFlightRef.current) {
      return {
        ok: false,
        requestId: 'undo_in_flight',
        code: 'illegal_action',
        reason: 'Previous action is still syncing.',
      };
    }
    if (arePlaybackInputsLocked(playbackRunnerRef.current!.getState())) {
      return {
        ok: false,
        requestId: 'undo_locked',
        code: 'illegal_action',
        reason: 'Wait for current events to finish before undoing.',
      };
    }
    markInFlight();
    try {
      const res = await transport.sendUndo();
      if (!res.ok) {
        if (res.code !== 'stale_state') {
          setLastError(res.reason);
        }
      } else {
        setLastError(null);
      }
      return res;
    } finally {
      clearInFlight();
    }
  }, [canControlAnySeat, clearInFlight, markInFlight]);

  const sendBoardPing = useCallback(
    (locationId: LocationId) => {
      const transport = transportRef.current;
      if (!transport || !transport.sendBoardPing) return;
      const investigatorId: InvestigatorId =
        (!canControlAnySeat
          ? 'investigator'
          : mode === 'solo' || mode === 'local'
            ? activeInvestigatorId ?? localInvestigatorIds[0]
            : localInvestigatorIds[0] ?? activeInvestigatorId) ??
        liveState?.investigators[0]?.id ??
        'investigator';
      transport.sendBoardPing(locationId, investigatorId, profile.name, {
        isSpectator: !canControlAnySeat,
      });
    },
    [canControlAnySeat, mode, activeInvestigatorId, localInvestigatorIds, liveState, profile.name],
  );

  // -------------------------------------------------------------------------
  // Data-Science Telemetry & GitHub DB Submission Controls
  // -------------------------------------------------------------------------

  const resolveTelemetryTarget = useCallback(
    (explicit?: GameTelemetryRecord): GameTelemetryRecord | null => {
      if (disableTelemetry) return null;
      if (explicit) return explicit;
      if (lastCompletedRecord) return lastCompletedRecord;
      return telemetryRecorderRef.current?.buildRecord() ?? null;
    },
    [disableTelemetry, lastCompletedRecord],
  );

  const openGithubIssueFallback = useCallback(
    (explicit?: GameTelemetryRecord): GithubIssueSubmission | null => {
      if (disableTelemetry) return null;
      const target = resolveTelemetryTarget(explicit);
      if (!target) return null;
      const submission = buildGithubIssueSubmission(target);
      if (
        submission.needsClipboardCopy &&
        typeof navigator !== 'undefined' &&
        navigator.clipboard?.writeText
      ) {
        void navigator.clipboard.writeText(submission.bodyText).catch(() => {});
      }
      if (typeof window !== 'undefined' && typeof window.open === 'function') {
        window.open(submission.issueUrl, '_blank', 'noopener,noreferrer');
      }
      setLastIssueUrl(submission.issueUrl);
      return submission;
    },
    [disableTelemetry, resolveTelemetryTarget],
  );

  const submitToGithub = useCallback(
    async (explicit?: GameTelemetryRecord): Promise<TelemetrySubmitResult> => {
      if (disableTelemetry) {
        return { ok: false, error: 'Telemetry is disabled for this session.' };
      }
      const target = resolveTelemetryTarget(explicit);
      if (!target) {
        const error = 'No expedition telemetry record is available to submit.';
        setLastUploadError(error);
        setUploadStatus('error');
        return { ok: false, error };
      }

      const token = getGithubUploadToken(storage.local);
      if (!token) {
        const submission = openGithubIssueFallback(target);
        if (!submission) {
          return { ok: false, error: 'Failed to prepare GitHub Issue submission.' };
        }
        return {
          ok: true,
          mode: 'issue_fallback',
          issueUrl: submission.issueUrl,
          bodyText: submission.bodyText,
          needsClipboardCopy: submission.needsClipboardCopy,
        };
      }

      setUploadStatus('uploading');
      setLastUploadError(null);
      const res = await submitRecordToGithubApi(target, token, { storage: storage.local });
      if (!res.ok) {
        setUploadStatus('error');
        setLastUploadError(res.error);
        return { ok: false, error: res.error };
      }

      setUploadStatus('uploaded');
      setLastIssueUrl(res.issueUrl);
      setLastUploadError(null);
      const marked = markRecordSubmittedInArchive(
        target.gameId,
        { issueNumber: res.issueNumber, issueUrl: res.issueUrl },
        storage.local,
      );
      setTelemetryArchive(marked);
      if (lastCompletedRecord && lastCompletedRecord.gameId === target.gameId) {
        const refreshed = marked.find((r) => r.gameId === target.gameId) ?? lastCompletedRecord;
        setLastCompletedRecord(refreshed);
      }

      return {
        ok: true,
        mode: 'api',
        issueNumber: res.issueNumber,
        issueUrl: res.issueUrl,
        alreadyUploaded: res.alreadyUploaded,
      };
    },
    [
      disableTelemetry,
      lastCompletedRecord,
      openGithubIssueFallback,
      resolveTelemetryTarget,
      storage.local,
    ],
  );

  const exportCurrentJson = useCallback(
    (explicit?: GameTelemetryRecord): string | null => {
      const target = resolveTelemetryTarget(explicit);
      return target ? serializeRecordJson(target) : null;
    },
    [resolveTelemetryTarget],
  );

  const exportArchiveJsonl = useCallback((): string => {
    if (disableTelemetry) return '';
    return serializeArchiveJsonl(telemetryArchive);
  }, [disableTelemetry, telemetryArchive]);

  const deleteArchivedGame = useCallback(
    (gameId: string) => {
      if (disableTelemetry) return;
      const next = deleteRecordFromArchive(gameId, storage.local);
      setTelemetryArchive(next);
      if (lastCompletedRecord?.gameId === gameId) {
        setLastCompletedRecord(null);
      }
    },
    [disableTelemetry, lastCompletedRecord, storage.local],
  );

  const setAutoUploadToken = useCallback(
    (token: string) => {
      if (disableTelemetry) return;
      setGithubUploadToken(token, storage.local);
      setHasAutoUploadToken(hasGithubUploadToken(storage.local));
      setLastUploadError(null);
    },
    [disableTelemetry, storage.local],
  );

  const clearAutoUploadToken = useCallback(() => {
    if (disableTelemetry) return;
    clearGithubUploadToken(storage.local);
    setHasAutoUploadToken(false);
    setLastUploadError(null);
  }, [disableTelemetry, storage.local]);

  const telemetry = useMemo<TelemetryViewModel>(
    () => ({
      currentActionCount: disableTelemetry ? 0 : currentActionCount,
      lastCompletedRecord: disableTelemetry ? null : lastCompletedRecord,
      archive: disableTelemetry ? EMPTY_TELEMETRY_ARCHIVE : telemetryArchive,
      uploadStatus: disableTelemetry ? 'idle' : uploadStatus,
      lastIssueUrl: disableTelemetry ? null : lastIssueUrl,
      lastUploadError: disableTelemetry ? null : lastUploadError,
      submitToGithub,
      openGithubIssueFallback,
      exportCurrentJson,
      exportArchiveJsonl,
      deleteArchivedGame,
      hasAutoUploadToken: disableTelemetry ? false : hasAutoUploadToken,
      setAutoUploadToken,
      clearAutoUploadToken,
    }),
    [
      disableTelemetry,
      currentActionCount,
      lastCompletedRecord,
      telemetryArchive,
      uploadStatus,
      lastIssueUrl,
      lastUploadError,
      submitToGithub,
      openGithubIssueFallback,
      exportCurrentJson,
      exportArchiveJsonl,
      deleteArchivedGame,
      hasAutoUploadToken,
      setAutoUploadToken,
      clearAutoUploadToken,
    ],
  );

  // -------------------------------------------------------------------------
  // Playback & Sound ViewModels
  // -------------------------------------------------------------------------

  const playback = useMemo<PlaybackViewModel>(
    () => ({
      speed: playbackState.speed,
      activeEventDurationMs: getActiveEventDurationMs(playbackState),
      isPaused: playbackState.isPaused,
      isPlayingSequence: isPlaybackPlayingSequence(playbackState),
      inputsLocked,
      queueLength: playbackState.queue.length,
      eventHistory: playbackState.eventHistory,
      focusedEventSeq: playbackState.focusedEventSeq,
      focusedLocations: playbackState.focusedLocations,
      setSpeed: (speed) => {
        savePlaybackSpeed(speed, storage.local);
        playbackRunnerRef.current?.setSpeed(speed);
      },
      setPaused: (paused) => playbackRunnerRef.current?.setPaused(paused),
      togglePaused: () => playbackRunnerRef.current?.togglePaused(),
      stepNext: () => playbackRunnerRef.current?.stepNext(),
      skipRemaining: () => playbackRunnerRef.current?.skipRemaining(),
      focusHistoryEvent: (seq) => playbackRunnerRef.current?.focusHistoryEvent(seq),
      clearFocus: () => playbackRunnerRef.current?.focusHistoryEvent(null),
    }),
    [playbackState, inputsLocked, storage.local],
  );

  const sound = useMemo<SoundViewModel>(
    () => ({
      muted: soundMuted,
      volume: soundVolume,
      hapticsEnabled: soundHaptics,
      toggleMute: () => {
        const nextMuted = soundRef.current!.toggleMute();
        setSoundMutedState(nextMuted);
      },
      setMuted: (muted) => {
        soundRef.current!.setMuted(muted);
        setSoundMutedState(muted);
      },
      setVolume: (vol) => {
        soundRef.current!.setVolume(vol);
        setSoundVolumeState(soundRef.current!.getVolume());
      },
      setHapticsEnabled: (enabled) => {
        soundRef.current!.setHapticsEnabled(enabled);
        setSoundHapticsState(enabled);
      },
      toggleHaptics: () => {
        const next = !soundRef.current!.isHapticsEnabled();
        soundRef.current!.setHapticsEnabled(next);
        setSoundHapticsState(next);
      },
      play: (effect) => {
        soundRef.current?.play(effect);
      },
    }),
    [soundMuted, soundVolume, soundHaptics],
  );

  const toggleWakeLock = useCallback(() => {
    const controller = wakeLockRef.current;
    if (!controller) return;
    const nextEnabled = controller.toggle();
    setWakeLockState(controller.getState());
    pushNotice(
      'info',
      nextEnabled ? 'Keep screen awake enabled' : 'Keep screen awake off',
    );
  }, [pushNotice]);

  const clearError = useCallback(() => setLastError(null), []);

  const displaySnapshot = useMemo<BoardVisualSnapshot | null>(() => {
    if (playbackState.displaySnapshot) {
      return playbackState.displaySnapshot;
    }
    return liveState ? createBoardVisualSnapshot(liveState) : null;
  }, [playbackState.displaySnapshot, liveState]);

  return {
    wardUnlocked: wardStatus.unlocked,
    wardStatus,
    unlockWard,
    lockWard,
    mode,
    lobby,
    localSeats,
    roomStatus,
    pendingInviteRoomCode,
    pendingInviteAsSpectator,
    mirroredSnapshot,
    isSpectator,
    spectators,
    spectatorCount,
    setLocalRole,
    seatControls,
    gm,
    liveState,
    displaySnapshot,
    activeEvent: playbackState.activeEvent,
    playback,
    localPlayerId: profile.playerId,
    playerName: profile.name,
    setPlayerName,
    localInvestigatorIds,
    activeInvestigatorId,
    isMyTurn,
    canActNow,
    isActionInFlight,
    legalActions,
    blockedReasons,
    dispatchAction,
    allowUndo,
    winnableDealsOnly,
    canUndo,
    undoBlockedReason,
    undoLastAction,
    activePings,
    sendBoardPing,
    hasBotSeats,
    activeBotInvestigatorId,
    addBotSeat,
    removeBotSeat,
    setSeatBot,
    assignBotToSeat,
    startBotSpectateLobby,
    coach,
    openSoloLobby,
    startQuickSoloGame,
    openLocalLobby,
    hostOnlineRoom,
    joinOnlineRoom,
    leaveRoom,
    updateLocalPlayer,
    updateLobbySettings,
    setLocalSeats,
    setSoloPartyCount,
    randomizeLocalSeats,
    startGame,
    requestResync,
    takeOverHost,
    resumeMirroredSnapshot,
    discardMirroredSnapshot,
    exportSave,
    importSave,
    telemetry,
    sound,
    wakeLockSupported: wakeLockState.supported,
    wakeLockEnabled: wakeLockState.enabled,
    wakeLockActive: wakeLockState.active,
    toggleWakeLock,
    notifications,
    dismissNotice,
    lastError,
    clearError,
  };
}
