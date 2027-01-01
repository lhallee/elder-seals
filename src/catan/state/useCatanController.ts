/**
 * React ViewModel controller hook (`useCatanController`) for Isles of Casco.
 *
 * Unites:
 * - Shared SHA-256 Ward Gate (`src/auth/wardGate.ts`)
 * - Solo / Local Pass-and-Play / PeerJS WebRTC Host-Authoritative transports (`src/catan/net/`)
 * - STRICT per-viewer hidden-hand / hidden-VP redaction (`CatanViewerState`)
 * - Unlimited Spectators, Mid-Game Seat Handoff/Proxy, and hashed GM Console
 * - Bot seats (`3P`/`4P`, 1-click Watch Bots, mid-game Assign Bot) + pluggable AI Coach
 * - Configurable weighted Event Pacing (`slow`/`normal`/`fast`)
 * - Mobile wake recovery (`visibilitychange`/`online`/`pageshow`) + `beforeunload` guard
 * - Guest Encrypted Recovery Mirror + 1-click Claim Host & Resume + Export/Import JSON Save
 * - GitHub Issue Replay Archiving tagged `game: 'catan'` (with `disableTelemetry` for Tutorial Mode)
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
} from '../../auth/wardGate';
import { DEFAULT_PLAYER_COLORS } from '../engine/catalog';
import type {
  BoardLayout,
  CatanAction,
  CatanEvent,
  PlayerColorId,
  PlayerCount,
  PlayerIndex,
} from '../engine/types';
import {
  canPlayerControlCatanSeat,
  CATAN_SPECTATOR_ACTION_DENIED,
  CATAN_UNDO_BLOCKED_DISABLED,
  CATAN_UNDO_BLOCKED_EMPTY,
  CatanLocalGameTransport,
  CatanPeerJsGuestTransport,
  CatanPeerJsHostTransport,
  clearCatanMirroredSnapshot,
  generateCatanRoomCode,
  getCatanActionActorSeat,
  isCatanSeatOpenForClaim,
  isValidCatanRoomCode,
  liveCatanEngineAdapter,
  loadCatanHostRecoveryKey,
  loadCatanMirroredSnapshot,
  loadOrCreateCatanPlayerProfile,
  normalizeCatanRoomCode,
  parseCatanInviteFromUrl,
  parseCatanSavedGameBundle,
  resolvePersistentCatanRoomCode,
  saveCatanPlayerProfile,
  serializeCatanSavedGameBundle,
  syncCatanRoomUrlInBrowser,
  getViewerLegalActions,
  type CatanBoardPing,
  type CatanEngineAdapter,
  type CatanGameMode,
  type CatanGameTransport,
  type CatanLobbyState,
  type CatanLocalSeatDraft,
  type CatanParticipantRole,
  type CatanPeerJsConfigOptions,
  type CatanRoomConnectionInfo,
  type CatanSavedGameBundle,
  type CatanSendActionResult,
  type CatanSpectatorPeer,
  type CatanUndoStatus,
  type CatanViewerPlayerState,
  type CatanViewerState,
} from '../net';
import {
  CATAN_BOT_THINK_DELAY_MS,
  getNextCatanBotSeat,
  loadCatanCoachEnabled,
  loadDefaultCatanCoachScorer,
  pickCatanBotActionAsync,
  saveCatanCoachEnabled,
  type CatanCoachEvaluation,
  type CatanCoachModelSource,
  type CatanCoachScorer,
  type CatanCoachSuggestion,
} from './aiCoach';
import {
  isCatanWebGpuSupported,
  loadCatanAiEnginePreference,
  saveCatanAiEnginePreference,
  type CatanAiEnginePreference,
  type CatanAiEngineStatus,
  type CatanCoachBackendKind,
} from './aiMode';
import {
  CatanPlaybackRunner,
  getActiveCatanEventDurationMs,
  isCatanPlaybackPlaying,
  loadCatanPlaybackSpeed,
  saveCatanPlaybackSpeed,
  type CatanEventFocusTargets,
  type CatanPlaybackSpeed,
  type CatanPlaybackState,
} from './playback';
import { CatanSoundEngine, type CatanSoundEffectId } from './sound';
import {
  buildCatanGithubIssueSubmission,
  CatanTelemetryRecorder,
  clearCatanGithubUploadToken,
  deleteCatanRecordFromArchive,
  exportCatanArchiveJsonl,
  exportCatanRecordJson,
  getCatanGithubUploadToken,
  hasCatanGithubUploadToken,
  loadCatanTelemetryArchive,
  markCatanRecordSubmittedInArchive,
  saveCatanRecordToArchive,
  setCatanGithubUploadToken,
  submitCatanRecordToGithubApi,
  type CatanGithubIssueSubmission,
  type CatanTelemetryRecord,
  type CatanTelemetryUploadStatus,
} from './telemetry';
import {
  CatanScreenWakeLockController,
  type CatanScreenWakeLockState,
} from './wakeLock';

export const CATAN_BOARD_PING_TTL_MS = 3200;
export const CATAN_GAME_NOTICE_TTL_MS = 3000;
export const CATAN_ACTION_IN_FLIGHT_TIMEOUT_MS = 1800;

const EMPTY_CATAN_ARCHIVE: readonly CatanTelemetryRecord[] = [];

export type CatanNoticeKind = 'info' | 'presence' | 'sync' | 'warning';

export interface CatanGameNotice {
  readonly id: string;
  readonly kind: CatanNoticeKind;
  readonly text: string;
  readonly createdAt: number;
}

export interface CatanPlaybackViewModel {
  readonly speed: CatanPlaybackSpeed;
  readonly activeEventDurationMs: number | null;
  readonly isPaused: boolean;
  readonly isPlayingSequence: boolean;
  readonly queueLength: number;
  readonly eventHistory: readonly CatanEvent[];
  readonly focusedEventSeq: number | null;
  readonly focusedTargets: CatanEventFocusTargets;
  readonly setSpeed: (speed: CatanPlaybackSpeed) => void;
  readonly setPaused: (paused: boolean) => void;
  readonly togglePaused: () => void;
  readonly stepNext: () => void;
  readonly skipRemaining: () => void;
  readonly focusHistoryEvent: (eventSeq: number | null) => void;
  readonly clearFocus: () => void;
}

export interface CatanSoundViewModel {
  readonly muted: boolean;
  readonly volume: number;
  readonly hapticsEnabled: boolean;
  readonly toggleMute: () => void;
  readonly setMuted: (muted: boolean) => void;
  readonly setVolume: (volume: number) => void;
  readonly setHapticsEnabled: (enabled: boolean) => void;
  readonly toggleHaptics: () => void;
  readonly play: (effect: CatanSoundEffectId) => void;
}

export interface CatanSeatControlsViewModel {
  readonly claimSeat: (seatIndex: PlayerIndex) => void;
  readonly stepAwayToSpectate: () => void;
  readonly toggleProxySeat: (seatIndex: PlayerIndex, enable?: boolean) => void;
  readonly releaseAfkSeat: (seatIndex: PlayerIndex) => void;
  readonly assignBotToSeat: (seatIndex: PlayerIndex, enable: boolean) => void;
  readonly canClaimAnySeat: boolean;
  readonly claimableSeats: readonly PlayerIndex[];
  readonly proxiedByMeSeats: readonly PlayerIndex[];
}

export interface CatanGmViewModel {
  readonly unlocked: boolean;
  readonly controlAllSeats: boolean;
  readonly unlock: (passphrase: string, remember?: boolean) => Promise<GmUnlockResult>;
  readonly lock: () => void;
  readonly swapSeats: (seatA: PlayerIndex, seatB: PlayerIndex) => void;
  readonly assignSpectatorToSeat: (spectatorPlayerId: string, seatIndex: PlayerIndex) => void;
  readonly moveSeatToSpectator: (seatIndex: PlayerIndex) => void;
  readonly setSeatProxy: (seatIndex: PlayerIndex, proxyPlayerId: string | null) => void;
  readonly setSeatBot: (seatIndex: PlayerIndex, isBot: boolean) => void;
  readonly setControlAllSeats: (enabled: boolean) => void;
  readonly setAllowUndo: (allowUndo: boolean) => void;
  readonly becomeHost: () => Promise<CatanTakeOverHostResult>;
}

export interface CatanCoachViewModel {
  readonly enabled: boolean;
  readonly loading: boolean;
  readonly ready: boolean;
  readonly modelSource: CatanCoachModelSource;
  readonly winProb: number | null;
  readonly winProbsBySeat: readonly number[];
  readonly suggestions: readonly CatanCoachSuggestion[];
  readonly toggleEnabled: () => void;
  readonly applyBestSuggestion: () => Promise<CatanSendActionResult>;
  readonly enginePreference: CatanAiEnginePreference;
  readonly engineStatus: CatanAiEngineStatus;
  readonly engineBackend: CatanCoachBackendKind;
  readonly webGpuSupported: boolean;
  readonly setEnginePreference: (preference: CatanAiEnginePreference) => void;
}

export type CatanTelemetrySubmitResult =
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

export interface CatanTelemetryViewModel {
  readonly currentActionCount: number;
  readonly lastCompletedRecord: CatanTelemetryRecord | null;
  readonly archive: readonly CatanTelemetryRecord[];
  readonly uploadStatus: CatanTelemetryUploadStatus;
  readonly lastIssueUrl: string | null;
  readonly lastUploadError: string | null;
  readonly submitToGithub: (record?: CatanTelemetryRecord) => Promise<CatanTelemetrySubmitResult>;
  readonly openGithubIssueFallback: (
    record?: CatanTelemetryRecord,
  ) => CatanGithubIssueSubmission | null;
  readonly exportCurrentJson: (record?: CatanTelemetryRecord) => string | null;
  readonly exportArchiveJsonl: () => string;
  readonly deleteArchivedGame: (gameId: string) => void;
  readonly hasAutoUploadToken: boolean;
  readonly setAutoUploadToken: (token: string) => void;
  readonly clearAutoUploadToken: () => void;
}

export type CatanTakeOverHostResult =
  | {
      readonly ok: true;
      readonly roomCode: string;
      readonly inviteUrl: string | null;
      readonly reconstructedHiddenHands: boolean;
    }
  | { readonly ok: false; readonly reason: string };

export type CatanImportSaveResult =
  | {
      readonly ok: true;
      readonly mode: 'solo' | 'local' | 'online_host';
      readonly roomCode: string | null;
      readonly reconstructedHiddenHands: boolean;
    }
  | { readonly ok: false; readonly error: string };

export interface UseCatanControllerOptions {
  readonly engine?: CatanEngineAdapter;
  readonly storage?: StoragePair;
  readonly peerConfig?: CatanPeerJsConfigOptions;
  readonly expectedWardHash?: string;
  readonly expectedGmHash?: string;
  readonly initialInviteSearch?: string;
  readonly initialRoomCode?: string | null;
  readonly initialAsSpectator?: boolean;
  readonly autoJoinInvite?: boolean;
  readonly defaultPlaybackSpeed?: CatanPlaybackSpeed;
  readonly coachScorerLoader?: (
    enginePreference: CatanAiEnginePreference,
  ) => Promise<CatanCoachScorer | null>;
  readonly botThinkDelayMs?: number;
  /** Suppresses telemetry recording, archive access, and GitHub uploads (e.g. Tutorial Mode). */
  readonly disableTelemetry?: boolean;
  readonly createTransportOverride?: (params: {
    readonly kind: 'solo' | 'local' | 'online_host' | 'online_guest';
    readonly playerId: string;
    readonly playerName: string;
    readonly roomCode?: string;
    readonly preferredRoomCode?: string;
    readonly asSpectator?: boolean;
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly victoryPointsToWin?: number;
    readonly allowUndo?: boolean;
  }) => CatanGameTransport;
}

export interface CatanControllerViewModel {
  // Ward Gate
  readonly wardUnlocked: boolean;
  readonly wardStatus: WardStatus;
  readonly unlockWard: (passphrase: string, remember?: boolean) => Promise<WardUnlockResult>;
  readonly lockWard: () => void;

  // Room & Mode
  readonly mode: CatanGameMode | null;
  readonly lobby: CatanLobbyState | null;
  readonly localSeats: readonly CatanLocalSeatDraft[];
  readonly roomStatus: CatanRoomConnectionInfo;
  readonly pendingInviteRoomCode: string | null;
  readonly pendingInviteAsSpectator: boolean;
  readonly mirroredSnapshot: CatanSavedGameBundle | null;
  readonly hostRecoveryKey: string | null;

  // Spectators, Mid-Game Seat Controls & Hashed GM Console
  readonly isSpectator: boolean;
  readonly spectators: readonly CatanSpectatorPeer[];
  readonly spectatorCount: number;
  readonly setLocalRole: (role: CatanParticipantRole) => void;
  readonly seatControls: CatanSeatControlsViewModel;
  readonly gm: CatanGmViewModel;

  // Game & Event Pacing
  readonly liveState: CatanViewerState | null;
  readonly activeEvent: CatanEvent | null;
  readonly playback: CatanPlaybackViewModel;

  // Player Authority & Legal Actions
  readonly localPlayerId: string;
  readonly playerName: string;
  readonly setPlayerName: (name: string) => void;
  readonly localSeatIndices: readonly PlayerIndex[];
  readonly mySeatIndex: PlayerIndex | null;
  readonly myPlayer: CatanViewerPlayerState | null;
  readonly actingSeatIndex: PlayerIndex | null;
  readonly activeTurnSeatIndex: PlayerIndex | null;
  readonly isMyTurn: boolean;
  readonly canActNow: boolean;
  readonly isActionInFlight: boolean;
  readonly legalActions: readonly CatanAction[];
  readonly dispatchAction: (action: CatanAction) => Promise<CatanSendActionResult>;

  // Rule-Safe Undo & Collaborative Map Pings
  readonly allowUndo: boolean;
  readonly canUndo: boolean;
  readonly undoBlockedReason: string | null;
  readonly undoLastAction: () => Promise<CatanSendActionResult>;
  readonly activePings: readonly CatanBoardPing[];
  readonly sendBoardPing: (params: {
    readonly hexIndex: number | null;
    readonly vertexIndex: number | null;
  }) => void;

  // Bots & AI Strategy Coach
  readonly hasBotSeats: boolean;
  readonly activeBotSeatIndex: PlayerIndex | null;
  readonly addBotSeat: (preferredColor?: PlayerColorId | null) => void;
  readonly removeBotSeat: (playerId: string) => void;
  readonly setSeatBot: (seatIndexOrPlayerId: number | string, isBot: boolean) => void;
  readonly assignBotToSeat: (seatIndex: PlayerIndex, enable: boolean) => void;
  readonly startBotSpectateLobby: (
    countOrOptions?:
      | PlayerCount
      | {
          readonly targetPlayerCount?: PlayerCount;
          readonly boardLayout?: BoardLayout;
          readonly allowUndo?: boolean;
          readonly autoStart?: boolean;
          readonly seed?: number;
        },
  ) => { readonly ok: true } | { readonly ok: false; readonly reason: string };
  readonly coach: CatanCoachViewModel;

  // Lobby & Session Controls
  readonly openSoloLobby: (options?: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly allowUndo?: boolean;
  }) => void;
  readonly startQuickSoloGame: (options?: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly allowUndo?: boolean;
    readonly seats?: readonly CatanLocalSeatDraft[];
    readonly seed?: number;
  }) => { readonly ok: true } | { readonly ok: false; readonly reason: string };
  readonly openLocalLobby: (options?: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly allowUndo?: boolean;
  }) => void;
  readonly hostOnlineRoom: (options?: {
    readonly playerName?: string;
    readonly roomCode?: string;
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly allowUndo?: boolean;
  }) => void;
  readonly joinOnlineRoom: (
    roomCode: string,
    options?: { readonly playerName?: string; readonly asSpectator?: boolean },
  ) => { readonly ok: boolean; readonly reason?: string };
  readonly leaveRoom: () => void;
  readonly updateLocalPlayer: (patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly preferredColor?: PlayerColorId | null;
  }) => void;
  readonly updateLobbySettings: (patch: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly victoryPointsToWin?: number;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
  }) => void;
  readonly setLocalSeats: (seats: readonly CatanLocalSeatDraft[]) => void;
  readonly setSoloPlayerCount: (count: PlayerCount) => void;
  readonly startGame: (options?: { readonly seed?: number; readonly force?: boolean }) =>
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string };
  readonly requestResync: () => void;

  // Resilience: Claim Host & Resume + JSON Save Export/Import
  readonly takeOverHost: (options?: {
    readonly roomCode?: string;
    readonly recoveryKey?: string;
  }) => Promise<CatanTakeOverHostResult>;
  readonly resumeMirroredSnapshot: (
    mode?: 'solo' | 'local' | 'online_host',
    recoveryKey?: string,
  ) => CatanImportSaveResult;
  readonly discardMirroredSnapshot: () => void;
  readonly exportSave: () => string | null;
  readonly importSave: (
    json: string,
    options?: {
      readonly mode?: 'solo' | 'local' | 'online_host';
      readonly roomCode?: string;
      readonly recoveryKey?: string;
    },
  ) => CatanImportSaveResult;

  // Telemetry, Audio, Wake Lock, Presence & Diagnostics
  readonly telemetry: CatanTelemetryViewModel;
  readonly sound: CatanSoundViewModel;
  readonly wakeLockSupported: boolean;
  readonly wakeLockEnabled: boolean;
  readonly wakeLockActive: boolean;
  readonly toggleWakeLock: () => void;
  readonly notifications: readonly CatanGameNotice[];
  readonly dismissNotice: (id: string) => void;
  readonly lastError: string | null;
  readonly clearError: () => void;
}

// ---------------------------------------------------------------------------
// Pure Resilience & Presence Utilities (Tested directly in Node Vitest)
// ---------------------------------------------------------------------------

export interface CatanWakeEventTarget {
  addEventListener(type: string, listener: (ev?: unknown) => void): void;
  removeEventListener(type: string, listener: (ev?: unknown) => void): void;
}

export interface CatanWakeDocument extends CatanWakeEventTarget {
  readonly visibilityState: string;
}

export function attachCatanMobileWakeRecovery(
  getTransport: () => CatanGameTransport | null,
  targets?: {
    readonly doc?: CatanWakeDocument | null;
    readonly win?: CatanWakeEventTarget | null;
  },
): () => void {
  const doc =
    targets?.doc !== undefined
      ? targets.doc
      : typeof document !== 'undefined'
        ? (document as unknown as CatanWakeDocument)
        : null;
  const win =
    targets?.win !== undefined
      ? targets.win
      : typeof window !== 'undefined'
        ? (window as unknown as CatanWakeEventTarget)
        : null;

  const triggerRecover = () => {
    const t = getTransport();
    if (!t) return;
    if (t.mode === 'online_host' || t.mode === 'online_guest') {
      t.recoverConnection?.();
    }
  };

  const onVis = () => {
    if (doc && doc.visibilityState === 'visible') triggerRecover();
  };
  const onOnline = () => triggerRecover();
  const onPageShow = (ev?: unknown) => {
    if (typeof ev === 'object' && ev !== null && (ev as { persisted?: boolean }).persisted === true) {
      triggerRecover();
    }
  };

  doc?.addEventListener('visibilitychange', onVis);
  win?.addEventListener('online', onOnline);
  win?.addEventListener('pageshow', onPageShow);

  return () => {
    doc?.removeEventListener('visibilitychange', onVis);
    win?.removeEventListener('online', onOnline);
    win?.removeEventListener('pageshow', onPageShow);
  };
}

export function isEquivalentCatanRoomConnectionInfo(
  a: CatanRoomConnectionInfo,
  b: CatanRoomConnectionInfo,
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
  if (a.latencyMs === null && b.latencyMs === null) return true;
  if (a.latencyMs === null || b.latencyMs === null) return false;
  return Math.abs(a.latencyMs - b.latencyMs) < 25;
}

export function shouldConfirmCatanBeforeUnload(params: {
  readonly mode: CatanGameMode | null;
  readonly lobby: CatanLobbyState | null;
}): boolean {
  if (params.mode !== 'online_host' || !params.lobby) return false;
  if (params.lobby.players.some((p) => !p.isHost && !p.isBot && p.connectionStatus !== 'offline')) {
    return true;
  }
  return (params.lobby.spectators ?? []).some((s) => !s.isHost && s.connected);
}

export function deriveCatanLobbyPresenceNotices(
  prevLobby: CatanLobbyState | null,
  nextLobby: CatanLobbyState,
  localPlayerId: string,
): readonly { readonly kind: CatanNoticeKind; readonly text: string }[] {
  if (!prevLobby || prevLobby.roomCode !== nextLobby.roomCode) return [];
  const notices: { readonly kind: CatanNoticeKind; readonly text: string }[] = [];

  const prevPlayers = new Map(
    prevLobby.players.filter((p) => !p.playerId.startsWith('vacant_')).map((p) => [p.playerId, p]),
  );
  const nextPlayers = new Map(
    nextLobby.players.filter((p) => !p.playerId.startsWith('vacant_')).map((p) => [p.playerId, p]),
  );
  const prevSpecs = new Map((prevLobby.spectators ?? []).map((s) => [s.playerId, s]));
  const nextSpecs = new Map((nextLobby.spectators ?? []).map((s) => [s.playerId, s]));

  for (const [id, prevP] of prevPlayers) {
    if (!nextPlayers.has(id) && nextSpecs.has(id) && id !== localPlayerId) {
      notices.push({ kind: 'presence', text: `${prevP.name} stepped away` });
    }
  }
  for (const [id, nextP] of nextPlayers) {
    if (prevSpecs.has(id) && !prevPlayers.has(id) && id !== localPlayerId) {
      const seatLabel = nextP.seatIndex !== null ? `Seat ${nextP.seatIndex + 1}` : 'a seat';
      notices.push({ kind: 'presence', text: `${nextP.name} claimed ${seatLabel}` });
    }
  }
  for (const [id, nextP] of nextPlayers) {
    const prevP = prevPlayers.get(id);
    if (!prevP && !prevSpecs.has(id) && id !== localPlayerId && !nextP.isBot) {
      notices.push({ kind: 'presence', text: `${nextP.name} joined the harbor` });
    } else if (prevP && id !== localPlayerId && !nextP.isBot) {
      if (prevP.connectionStatus !== 'offline' && nextP.connectionStatus === 'offline') {
        notices.push({ kind: 'warning', text: `${nextP.name} disconnected` });
      } else if (prevP.connectionStatus === 'offline' && nextP.connectionStatus === 'connected') {
        notices.push({ kind: 'presence', text: `${nextP.name} reconnected` });
      }
    }
  }
  for (const [id, nextS] of nextSpecs) {
    if (!prevSpecs.has(id) && !prevPlayers.has(id) && id !== localPlayerId) {
      notices.push({ kind: 'presence', text: `${nextS.name} is watching` });
    }
  }
  return notices;
}

function makeIdleConnectionInfo(localPlayerId: string): CatanRoomConnectionInfo {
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

// ---------------------------------------------------------------------------
// Main React Hook
// ---------------------------------------------------------------------------

export function useCatanController(
  options: UseCatanControllerOptions = {},
): CatanControllerViewModel {
  const engine = options.engine ?? liveCatanEngineAdapter;
  const storage = useMemo<StoragePair>(
    () => options.storage ?? getDefaultStoragePair(),
    [options.storage],
  );
  const disableTelemetry = options.disableTelemetry === true;
  const botThinkDelayMs = options.botThinkDelayMs ?? CATAN_BOT_THINK_DELAY_MS;

  // Profile & Auth
  const initialProfile = useMemo(
    () => loadOrCreateCatanPlayerProfile(storage.local),
    [storage.local],
  );
  const [localPlayerId] = useState<string>(initialProfile.playerId);
  const [playerName, setPlayerNameState] = useState<string>(initialProfile.name);
  const [wardStatus, setWardStatus] = useState<WardStatus>(() =>
    getWardStatus(storage, options.expectedWardHash),
  );
  const [gmStatus, setGmStatus] = useState<GmStatus>(() =>
    getGmStatus(storage, options.expectedGmHash),
  );

  // Invite detection
  const initialInvite = useMemo(() => {
    if (options.initialRoomCode && isValidCatanRoomCode(options.initialRoomCode)) {
      return {
        roomCode: normalizeCatanRoomCode(options.initialRoomCode),
        asSpectator: Boolean(options.initialAsSpectator),
      };
    }
    return parseCatanInviteFromUrl(options.initialInviteSearch);
  }, [options.initialAsSpectator, options.initialInviteSearch, options.initialRoomCode]);

  const [pendingInviteRoomCode, setPendingInviteRoomCode] = useState<string | null>(
    initialInvite?.roomCode ?? null,
  );
  const [pendingInviteAsSpectator, setPendingInviteAsSpectator] = useState<boolean>(
    initialInvite?.asSpectator ?? false,
  );

  // Transport & Room State
  const transportRef = useRef<CatanGameTransport | null>(null);
  const unsubsRef = useRef<(() => void)[]>([]);
  const handedOffRecoveryKeyRef = useRef<string | null>(null);
  const [mode, setMode] = useState<CatanGameMode | null>(null);
  const [lobby, setLobby] = useState<CatanLobbyState | null>(null);
  const [localSeats, setLocalSeatsState] = useState<readonly CatanLocalSeatDraft[]>([]);
  const [roomStatus, setRoomStatus] = useState<CatanRoomConnectionInfo>(() =>
    makeIdleConnectionInfo(localPlayerId),
  );
  const [liveState, setLiveState] = useState<CatanViewerState | null>(null);
  const [undoStatus, setUndoStatus] = useState<CatanUndoStatus>({
    canUndo: false,
    undoBlockedReason: CATAN_UNDO_BLOCKED_EMPTY,
    depth: 0,
  });
  const [mirroredSnapshot, setMirroredSnapshot] = useState<CatanSavedGameBundle | null>(() =>
    loadCatanMirroredSnapshot(initialInvite?.roomCode, storage.local),
  );
  const [lastError, setLastError] = useState<string | null>(null);
  const [isActionInFlight, setIsActionInFlight] = useState(false);
  const [activePings, setActivePings] = useState<readonly CatanBoardPing[]>([]);
  const [notifications, setNotifications] = useState<readonly CatanGameNotice[]>([]);
  const noticeCounterRef = useRef(0);
  const prevLobbyRef = useRef<CatanLobbyState | null>(null);
  const prevLiveStateRef = useRef<CatanViewerState | null>(null);

  // Sound, Playback & Wake Lock
  const soundRef = useRef<CatanSoundEngine | null>(null);
  if (!soundRef.current) {
    soundRef.current = new CatanSoundEngine({ storage: storage.local });
  }
  const [soundMuted, setSoundMuted] = useState(() => soundRef.current!.isMuted());
  const [soundVolume, setSoundVolume] = useState(() => soundRef.current!.getVolume());
  const [hapticsEnabled, setHapticsEnabled] = useState(() => soundRef.current!.isHapticsEnabled());

  const [playbackState, setPlaybackState] = useState<CatanPlaybackState>(() =>
    new CatanPlaybackRunner({
      speed: options.defaultPlaybackSpeed ?? loadCatanPlaybackSpeed(storage.local),
    }).getState(),
  );
  const playbackRunnerRef = useRef<CatanPlaybackRunner | null>(null);
  if (!playbackRunnerRef.current) {
    playbackRunnerRef.current = new CatanPlaybackRunner({
      speed: options.defaultPlaybackSpeed ?? loadCatanPlaybackSpeed(storage.local),
      onChange: (next) => setPlaybackState(next),
      onEventActivated: (ev) => {
        soundRef.current?.playForEvent(ev);
      },
    });
  }

  const [wakeLockState, setWakeLockState] = useState<CatanScreenWakeLockState>({
    supported: false,
    enabled: false,
    active: false,
  });
  const wakeLockRef = useRef<CatanScreenWakeLockController | null>(null);
  useEffect(() => {
    const ctrl = new CatanScreenWakeLockController({
      storage: storage.local,
      onChange: setWakeLockState,
    });
    wakeLockRef.current = ctrl;
    setWakeLockState(ctrl.getState());
    return () => {
      ctrl.dispose();
      wakeLockRef.current = null;
    };
  }, [storage.local]);

  useEffect(() => {
    wakeLockRef.current?.setGameActive(liveState !== null && liveState.outcome.status === 'ongoing');
  }, [liveState]);

  // Telemetry
  const recorderRef = useRef<CatanTelemetryRecorder>(new CatanTelemetryRecorder());
  const [telemetryActionCount, setTelemetryActionCount] = useState(0);
  const [lastCompletedRecord, setLastCompletedRecord] = useState<CatanTelemetryRecord | null>(null);
  const [telemetryArchive, setTelemetryArchive] = useState<readonly CatanTelemetryRecord[]>(() =>
    disableTelemetry ? EMPTY_CATAN_ARCHIVE : loadCatanTelemetryArchive(storage.local),
  );
  const [uploadStatus, setUploadStatus] = useState<CatanTelemetryUploadStatus>('idle');
  const [lastIssueUrl, setLastIssueUrl] = useState<string | null>(null);
  const [lastUploadError, setLastUploadError] = useState<string | null>(null);
  const [hasAutoUploadToken, setHasAutoUploadToken] = useState<boolean>(() =>
    disableTelemetry ? false : hasCatanGithubUploadToken(storage.local),
  );

  // AI Coach
  const [coachEnabled, setCoachEnabled] = useState<boolean>(() =>
    loadCatanCoachEnabled(storage.local, false),
  );
  const [enginePreference, setEnginePreferenceState] = useState<CatanAiEnginePreference>(() =>
    loadCatanAiEnginePreference(storage.local, 'cpu'),
  );
  const webGpuSupported = useMemo(() => isCatanWebGpuSupported(), []);
  const [coachLoading, setCoachLoading] = useState(false);
  const [coachScorer, setCoachScorer] = useState<CatanCoachScorer | null>(null);
  const [coachEval, setCoachEval] = useState<CatanCoachEvaluation | null>(null);

  const pushNotice = useCallback((kind: CatanNoticeKind, text: string) => {
    noticeCounterRef.current += 1;
    const id = `ic_notice_${noticeCounterRef.current}`;
    const createdAt = Date.now();
    setNotifications((prev) => [...prev.slice(-4), { id, kind, text, createdAt }]);
    setTimeout(() => {
      setNotifications((prev) => prev.filter((n) => n.id !== id));
    }, CATAN_GAME_NOTICE_TTL_MS);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotifications((prev) => prev.filter((n) => n.id !== id));
  }, []);

  // Mobile wake recovery & beforeunload guard
  useEffect(() => attachCatanMobileWakeRecovery(() => transportRef.current), []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onBeforeUnload = (ev: BeforeUnloadEvent) => {
      if (shouldConfirmCatanBeforeUnload({ mode, lobby })) {
        ev.preventDefault();
        ev.returnValue = '';
      }
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [mode, lobby]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      for (const u of unsubsRef.current) u();
      unsubsRef.current = [];
      transportRef.current?.dispose();
      transportRef.current = null;
      playbackRunnerRef.current?.dispose();
      soundRef.current?.dispose();
    };
  }, []);

  const teardownTransport = useCallback(() => {
    for (const u of unsubsRef.current) u();
    unsubsRef.current = [];
    transportRef.current?.dispose();
    transportRef.current = null;
    prevLobbyRef.current = null;
    prevLiveStateRef.current = null;
    playbackRunnerRef.current?.reset();
    recorderRef.current.reset();
    setTelemetryActionCount(0);
    setLiveState(null);
    setLobby(null);
    setLocalSeatsState([]);
    setActivePings([]);
    setIsActionInFlight(false);
    setUndoStatus({ canUndo: false, undoBlockedReason: CATAN_UNDO_BLOCKED_EMPTY, depth: 0 });
  }, []);

  const attachTransport = useCallback(
    (transport: CatanGameTransport) => {
      teardownTransport();
      transportRef.current = transport;
      setMode(transport.mode);
      const initialConn = transport.getConnectionInfo();
      setRoomStatus(initialConn);
      const initialLobby = transport.getLobby();
      if (initialLobby) {
        setLobby(initialLobby);
        prevLobbyRef.current = initialLobby;
      }
      if (transport.getLocalSeats) {
        setLocalSeatsState(transport.getLocalSeats());
      }
      if (transport.mode === 'online_host' || transport.mode === 'online_guest') {
        syncCatanRoomUrlInBrowser({
          roomCode: initialConn.roomCode,
          asSpectator: initialConn.role === 'spectator',
        });
      }

      const u1 = transport.subscribe('connectionChanged', (info) => {
        setRoomStatus((prev) => (isEquivalentCatanRoomConnectionInfo(prev, info) ? prev : info));
        if (info.mode === 'online_host' || info.mode === 'online_guest') {
          syncCatanRoomUrlInBrowser({
            roomCode: info.roomCode,
            asSpectator: info.role === 'spectator',
          });
        }
      });

      const u2 = transport.subscribe('lobbyChanged', (nextLobby) => {
        const notices = deriveCatanLobbyPresenceNotices(
          prevLobbyRef.current,
          nextLobby,
          localPlayerId,
        );
        for (const n of notices) pushNotice(n.kind, n.text);
        prevLobbyRef.current = nextLobby;
        setLobby(nextLobby);
        if (transport.getLocalSeats) {
          setLocalSeatsState(transport.getLocalSeats());
        }
      });

      const u3 = transport.subscribe('stateUpdated', (payload) => {
        const prevState = prevLiveStateRef.current;
        prevLiveStateRef.current = payload.state;
        setLiveState(payload.state);
        setIsActionInFlight(false);
        if (payload.undoStatus) setUndoStatus(payload.undoStatus);

        if (payload.isInitialSync || payload.undoApplied) {
          playbackRunnerRef.current?.hydrate(payload.eventHistory ?? []);
        } else if (payload.events.length > 0) {
          playbackRunnerRef.current?.enqueue(payload.events);
        }

        // Refresh mirrored snapshot state
        setMirroredSnapshot(
          loadCatanMirroredSnapshot(transport.getConnectionInfo().roomCode ?? undefined, storage.local),
        );

        // Telemetry (strictly skipped when `disableTelemetry: true`)
        if (!disableTelemetry) {
          const rec = recorderRef.current;
          if (!rec.isActive() || (payload.gameId && rec.getGameId() !== payload.gameId)) {
            rec.beginGame({
              gameId: payload.gameId ?? undefined,
              mode: transport.mode,
              initialState: payload.state,
              allowUndo: transport.getLobby()?.allowUndo ?? true,
            });
          } else if (payload.undoApplied) {
            rec.popLastAction(payload.state);
          } else if (payload.appliedAction && prevState) {
            rec.recordAction({
              preState: prevState,
              postState: payload.state,
              action: payload.appliedAction,
            });
          }
          setTelemetryActionCount(rec.getActionCount());

          if (payload.state.outcome.status === 'won' && prevState?.outcome.status !== 'won') {
            const finished = rec.finalize(payload.state);
            if (finished) {
              setLastCompletedRecord(finished);
              setTelemetryArchive(saveCatanRecordToArchive(finished, storage.local));
            }
          }
        }
      });

      const u4 = transport.subscribe('actionRejected', (rej) => {
        setIsActionInFlight(false);
        setLastError(rej.reason);
      });

      const u5 = transport.subscribe('boardPing', (ping) => {
        soundRef.current?.play('map_ping');
        setActivePings((prev) => [...prev.slice(-7), ping]);
        setTimeout(() => {
          setActivePings((prev) => prev.filter((p) => p.id !== ping.id));
        }, CATAN_BOARD_PING_TTL_MS);
      });

      const u6 = transport.subscribe('hostMigrated', (notice) => {
        if (notice.recoveryKey) {
          handedOffRecoveryKeyRef.current = notice.recoveryKey;
        }
        pushNotice('sync', `Host moved to room ${notice.newRoomCode}`);
      });

      const u7 = transport.subscribe('error', (err) => {
        setLastError(err.message);
      });

      unsubsRef.current = [u1, u2, u3, u4, u5, u6, u7];
    },
    [disableTelemetry, localPlayerId, pushNotice, storage.local, teardownTransport],
  );

  // Ward & GM auth
  const unlockWard = useCallback(
    async (passphrase: string, remember = false): Promise<WardUnlockResult> => {
      const res = await unlockWardStorage(passphrase, {
        remember,
        storage,
        expectedHash: options.expectedWardHash,
      });
      setWardStatus(res.status);
      return res;
    },
    [options.expectedWardHash, storage],
  );

  const lockWard = useCallback(() => {
    lockWardStorage(storage);
    setWardStatus(getWardStatus(storage, options.expectedWardHash));
  }, [options.expectedWardHash, storage]);

  const unlockGm = useCallback(
    async (passphrase: string, remember = false): Promise<GmUnlockResult> => {
      const res = await unlockGmModeStorage(passphrase, {
        remember,
        storage,
        expectedHash: options.expectedGmHash,
      });
      setGmStatus(res.status);
      return res;
    },
    [options.expectedGmHash, storage],
  );

  const lockGm = useCallback(() => {
    lockGmModeStorage(storage);
    setGmStatus(getGmStatus(storage, options.expectedGmHash));
  }, [options.expectedGmHash, storage]);

  // Player Profile
  const setPlayerName = useCallback(
    (name: string) => {
      const cleaned = name.trim() || 'Captain';
      setPlayerNameState(cleaned);
      saveCatanPlayerProfile({ playerId: localPlayerId, name: cleaned }, storage.local);
      transportRef.current?.updateLocalPlayer({ name: cleaned });
    },
    [localPlayerId, storage.local],
  );

  // Transport factory helper
  const makeTransport = useCallback(
    (params: {
      readonly kind: 'solo' | 'local' | 'online_host' | 'online_guest';
      readonly playerName?: string;
      readonly roomCode?: string;
      readonly preferredRoomCode?: string;
      readonly asSpectator?: boolean;
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly victoryPointsToWin?: number;
      readonly allowUndo?: boolean;
    }): CatanGameTransport => {
      const activeName = params.playerName?.trim() || playerName;
      if (options.createTransportOverride) {
        return options.createTransportOverride({
          ...params,
          playerId: localPlayerId,
          playerName: activeName,
        });
      }
      if (params.kind === 'solo' || params.kind === 'local') {
        return new CatanLocalGameTransport({
          mode: params.kind,
          playerId: localPlayerId,
          playerName: activeName,
          engine,
          roomCode: params.roomCode,
          targetPlayerCount: params.targetPlayerCount,
          boardLayout: params.boardLayout,
          victoryPointsToWin: params.victoryPointsToWin,
          allowUndo: params.allowUndo,
          expectedGmHash: options.expectedGmHash,
          storage: storage.local,
        });
      }
      if (params.kind === 'online_host') {
        return new CatanPeerJsHostTransport({
          playerId: localPlayerId,
          playerName: activeName,
          engine,
          roomCode: params.roomCode,
          preferredRoomCode: params.preferredRoomCode,
          targetPlayerCount: params.targetPlayerCount,
          boardLayout: params.boardLayout,
          victoryPointsToWin: params.victoryPointsToWin,
          allowUndo: params.allowUndo,
          expectedGmHash: options.expectedGmHash,
          peerConfig: options.peerConfig,
          storage: storage.local,
        });
      }
      return new CatanPeerJsGuestTransport({
        roomCode: params.roomCode ?? '',
        playerId: localPlayerId,
        playerName: activeName,
        asSpectator: params.asSpectator,
        peerConfig: options.peerConfig,
        storage: storage.local,
      });
    },
    [engine, localPlayerId, options, playerName, storage.local],
  );

  // Lobby & Session Openers
  const openSoloLobby = useCallback(
    (opts?: {
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly allowUndo?: boolean;
    }) => {
      setLastError(null);
      const t = makeTransport({
        kind: 'solo',
        targetPlayerCount: opts?.targetPlayerCount ?? 4,
        boardLayout: opts?.boardLayout ?? 'variable',
        allowUndo: opts?.allowUndo ?? true,
      });
      attachTransport(t);
    },
    [attachTransport, makeTransport],
  );

  const openLocalLobby = useCallback(
    (opts?: {
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly allowUndo?: boolean;
    }) => {
      setLastError(null);
      const t = makeTransport({
        kind: 'local',
        targetPlayerCount: opts?.targetPlayerCount ?? 4,
        boardLayout: opts?.boardLayout ?? 'variable',
        allowUndo: opts?.allowUndo ?? true,
      });
      attachTransport(t);
    },
    [attachTransport, makeTransport],
  );

  const startQuickSoloGame = useCallback(
    (opts?: {
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly allowUndo?: boolean;
      readonly seats?: readonly CatanLocalSeatDraft[];
      readonly seed?: number;
    }) => {
      setLastError(null);
      const t = makeTransport({
        kind: 'solo',
        targetPlayerCount: opts?.targetPlayerCount ?? 4,
        boardLayout: opts?.boardLayout ?? 'variable',
        allowUndo: opts?.allowUndo ?? true,
      });
      attachTransport(t);
      if (opts?.seats) {
        t.setLocalSeats?.(opts.seats);
      }
      return t.startGame({ seed: opts?.seed, force: true });
    },
    [attachTransport, makeTransport],
  );

  const startBotSpectateLobby = useCallback(
    (
      countOrOptions?:
        | PlayerCount
        | {
            readonly targetPlayerCount?: PlayerCount;
            readonly boardLayout?: BoardLayout;
            readonly allowUndo?: boolean;
            readonly autoStart?: boolean;
            readonly seed?: number;
          },
    ): { readonly ok: true } | { readonly ok: false; readonly reason: string } => {
      const cfg =
        typeof countOrOptions === 'number'
          ? { targetPlayerCount: countOrOptions, autoStart: true }
          : (countOrOptions ?? {});
      const count: PlayerCount = cfg.targetPlayerCount ?? 4;
      const t = makeTransport({
        kind: 'solo',
        targetPlayerCount: count,
        boardLayout: cfg.boardLayout ?? 'variable',
        allowUndo: cfg.allowUndo ?? false,
      });
      attachTransport(t);
      const allBots: CatanLocalSeatDraft[] = Array.from({ length: count }, (_, i) => ({
        name: `Harbor Bot ${i + 1}`,
        color: DEFAULT_PLAYER_COLORS[i]!,
        isBot: true,
      }));
      t.setLocalSeats?.(allBots);
      if (cfg.autoStart === false) {
        return { ok: true };
      }
      return t.startGame({ seed: cfg.seed, force: true });
    },
    [attachTransport, makeTransport],
  );

  const hostOnlineRoom = useCallback(
    (opts?: {
      readonly playerName?: string;
      readonly roomCode?: string;
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly allowUndo?: boolean;
    }) => {
      setLastError(null);
      if (opts?.playerName) setPlayerName(opts.playerName);
      const t = makeTransport({
        kind: 'online_host',
        playerName: opts?.playerName,
        roomCode: opts?.roomCode,
        targetPlayerCount: opts?.targetPlayerCount ?? 4,
        boardLayout: opts?.boardLayout ?? 'variable',
        allowUndo: opts?.allowUndo ?? true,
      });
      attachTransport(t);
    },
    [attachTransport, makeTransport, setPlayerName],
  );

  const joinOnlineRoom = useCallback(
    (
      roomCode: string,
      opts?: { readonly playerName?: string; readonly asSpectator?: boolean },
    ): { readonly ok: boolean; readonly reason?: string } => {
      const normalized = normalizeCatanRoomCode(roomCode);
      if (!isValidCatanRoomCode(normalized)) {
        const reason = `Invalid Isles of Casco room code "${roomCode}". Expected format IC-XXXX.`;
        setLastError(reason);
        return { ok: false, reason };
      }
      setLastError(null);
      if (opts?.playerName) setPlayerName(opts.playerName);
      setPendingInviteRoomCode(null);
      setPendingInviteAsSpectator(false);
      const t = makeTransport({
        kind: 'online_guest',
        roomCode: normalized,
        playerName: opts?.playerName,
        asSpectator: opts?.asSpectator,
      });
      attachTransport(t);
      return { ok: true };
    },
    [attachTransport, makeTransport, setPlayerName],
  );

  const leaveRoom = useCallback(() => {
    teardownTransport();
    setMode(null);
    setRoomStatus(makeIdleConnectionInfo(localPlayerId));
    syncCatanRoomUrlInBrowser({ roomCode: null });
  }, [localPlayerId, teardownTransport]);

  // Auto-join pending invite once Ward Gate is unlocked
  useEffect(() => {
    if (
      options.autoJoinInvite !== false &&
      wardStatus.unlocked &&
      pendingInviteRoomCode &&
      mode === null
    ) {
      joinOnlineRoom(pendingInviteRoomCode, { asSpectator: pendingInviteAsSpectator });
    }
  }, [
    joinOnlineRoom,
    mode,
    options.autoJoinInvite,
    pendingInviteAsSpectator,
    pendingInviteRoomCode,
    wardStatus.unlocked,
  ]);

  // Derived Authority & Seat Ownership
  const spectators = useMemo<readonly CatanSpectatorPeer[]>(() => lobby?.spectators ?? [], [lobby]);
  const isSpectator = useMemo(
    () =>
      roomStatus.role === 'spectator' ||
      spectators.some((s) => s.playerId === localPlayerId),
    [localPlayerId, roomStatus.role, spectators],
  );

  const localSeatIndices = useMemo<readonly PlayerIndex[]>(() => {
    if (!liveState) return [];
    return liveState.viewerSeats;
  }, [liveState]);

  const mySeatIndex = useMemo<PlayerIndex | null>(() => {
    if (!lobby) return null;
    const owned = lobby.players.find(
      (p) => p.playerId === localPlayerId && !p.isBot && p.openForClaim !== true,
    );
    return owned?.seatIndex ?? null;
  }, [lobby, localPlayerId]);

  const myPlayer = useMemo<CatanViewerPlayerState | null>(() => {
    if (!liveState || mySeatIndex === null) return null;
    return liveState.players[mySeatIndex] ?? null;
  }, [liveState, mySeatIndex]);

  const actingSeatIndex = useMemo<PlayerIndex | null>(
    () => (liveState && liveState.outcome.status === 'ongoing' ? getCatanActionActorSeat(liveState) : null),
    [liveState],
  );
  const activeTurnSeatIndex = liveState?.activePlayerIndex ?? null;

  const isMyTurn = useMemo<boolean>(() => {
    if (!liveState || !lobby || actingSeatIndex === null) return false;
    return canPlayerControlCatanSeat(lobby, localPlayerId, actingSeatIndex);
  }, [actingSeatIndex, liveState, lobby, localPlayerId]);

  const legalActions = useMemo<readonly CatanAction[]>(() => {
    if (!liveState || !isMyTurn) return [];
    return getViewerLegalActions(liveState, { engine });
  }, [engine, isMyTurn, liveState]);

  const canActNow = isMyTurn && !isActionInFlight && legalActions.length > 0;

  // Dispatch & Undo
  const dispatchAction = useCallback(
    async (action: CatanAction): Promise<CatanSendActionResult> => {
      const t = transportRef.current;
      if (!t) {
        return { ok: false, requestId: 'none', code: 'disconnected', reason: 'Not in a room.' };
      }
      if (isSpectator && !(lobby?.gmControlAllPlayerIds?.includes(localPlayerId) ?? false)) {
        const acting = liveState ? getCatanActionActorSeat(liveState) : null;
        const isProxyingActing =
          acting !== null &&
          lobby?.players.some((p) => p.seatIndex === acting && p.proxyByPlayerId === localPlayerId);
        if (!isProxyingActing) {
          setLastError(CATAN_SPECTATOR_ACTION_DENIED);
          return {
            ok: false,
            requestId: 'spec',
            code: 'unauthorized_player',
            reason: CATAN_SPECTATOR_ACTION_DENIED,
          };
        }
      }
      setIsActionInFlight(true);
      const timer = setTimeout(() => setIsActionInFlight(false), CATAN_ACTION_IN_FLIGHT_TIMEOUT_MS);
      try {
        const res = await t.sendAction(action);
        if (!res.ok) setLastError(res.reason);
        return res;
      } finally {
        clearTimeout(timer);
        setIsActionInFlight(false);
      }
    },
    [isSpectator, liveState, lobby, localPlayerId],
  );

  const undoLastAction = useCallback(async (): Promise<CatanSendActionResult> => {
    const t = transportRef.current;
    if (!t?.sendUndo) {
      return { ok: false, requestId: 'none', code: 'illegal_action', reason: CATAN_UNDO_BLOCKED_DISABLED };
    }
    return t.sendUndo();
  }, []);

  // Load AI Coach / Bot Scorer lazily ONLY when enabled OR when bot seats exist
  const hasBotSeats = useMemo(
    () => Boolean(lobby?.players.some((p) => p.isBot)),
    [lobby],
  );
  const activeBotSeatIndex = useMemo<PlayerIndex | null>(
    () => getNextCatanBotSeat(liveState, lobby),
    [liveState, lobby],
  );

  useEffect(() => {
    if (!coachEnabled && !hasBotSeats) return;
    let cancelled = false;
    setCoachLoading(true);
    void loadDefaultCatanCoachScorer(options.coachScorerLoader, enginePreference).then((scorer) => {
      if (!cancelled) {
        setCoachScorer(scorer);
        setCoachLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [coachEnabled, enginePreference, hasBotSeats, options.coachScorerLoader]);

  // Evaluate Coach suggestions on viewer's own state (strictly fair!)
  useEffect(() => {
    if (!coachEnabled || !coachScorer || !liveState || liveState.outcome.status !== 'ongoing') {
      setCoachEval(null);
      return;
    }
    const targetSeat = actingSeatIndex !== null && liveState.viewerSeats.includes(actingSeatIndex)
      ? actingSeatIndex
      : mySeatIndex ?? (0 as PlayerIndex);
    let cancelled = false;
    const run = async () => {
      const ev = coachScorer.scoreAsync
        ? await coachScorer.scoreAsync(liveState, targetSeat, playbackState.eventHistory)
        : coachScorer.score(liveState, targetSeat, playbackState.eventHistory);
      if (!cancelled) setCoachEval(ev);
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [actingSeatIndex, coachEnabled, coachScorer, liveState, mySeatIndex, playbackState.eventHistory]);

  // Authoritative Host Bot execution loop
  useEffect(() => {
    const t = transportRef.current;
    if (
      !t ||
      !roomStatus.isHost ||
      !coachScorer ||
      !lobby ||
      activeBotSeatIndex === null ||
      isActionInFlight
    ) {
      return;
    }
    const authState = t.getAuthoritativeStateForHostBots?.();
    if (!authState || authState.outcome.status !== 'ongoing') return;

    let cancelled = false;
    const timer = setTimeout(() => {
      void pickCatanBotActionAsync({
        state: authState,
        lobby,
        eventHistory: playbackState.eventHistory,
        scorer: coachScorer,
      }).then((picked) => {
        if (!cancelled && picked) {
          void t.sendAction(picked.action);
        }
      });
    }, botThinkDelayMs);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    activeBotSeatIndex,
    botThinkDelayMs,
    coachScorer,
    isActionInFlight,
    lobby,
    playbackState.eventHistory,
    roomStatus.isHost,
  ]);

  // Resilience: Claim Host & Resume + Export/Import Save
  const takeOverHost = useCallback(
    async (opts?: {
      readonly roomCode?: string;
      readonly recoveryKey?: string;
    }): Promise<CatanTakeOverHostResult> => {
      const currentRoom = roomStatus.roomCode ?? undefined;
      const snap =
        transportRef.current?.exportFullSaveBundle?.() ??
        mirroredSnapshot ??
        loadCatanMirroredSnapshot(currentRoom, storage.local);
      if (!snap) {
        return { ok: false, reason: 'No mirrored snapshot available to resume from.' };
      }
      const nextCode = resolvePersistentCatanRoomCode(
        [opts?.roomCode, snap.roomCode, currentRoom],
        snap.lobby.gameId ?? snap.state.seed,
      );
      const recoveryKey =
        opts?.recoveryKey ??
        handedOffRecoveryKeyRef.current ??
        loadCatanHostRecoveryKey(nextCode, storage.local) ??
        undefined;

      const hostTransport = makeTransport({
        kind: 'online_host',
        preferredRoomCode: nextCode,
        targetPlayerCount: snap.lobby.targetPlayerCount,
        boardLayout: snap.lobby.boardLayout,
        victoryPointsToWin: snap.lobby.victoryPointsToWin,
        allowUndo: snap.lobby.allowUndo,
      });
      attachTransport(hostTransport);
      const restored = hostTransport.restoreFromBundle(snap, {
        recoveryKey,
        allowReconstructFallback: true,
      });
      if (!restored.ok) {
        return { ok: false, reason: restored.reason };
      }
      const info = hostTransport.getConnectionInfo();
      return {
        ok: true,
        roomCode: info.roomCode ?? nextCode,
        inviteUrl: info.inviteUrl,
        reconstructedHiddenHands: Boolean(restored.reconstructedHiddenHands),
      };
    },
    [attachTransport, makeTransport, mirroredSnapshot, roomStatus.roomCode, storage.local],
  );

  const importSave = useCallback(
    (
      json: string,
      opts?: {
        readonly mode?: 'solo' | 'local' | 'online_host';
        readonly roomCode?: string;
        readonly recoveryKey?: string;
      },
    ): CatanImportSaveResult => {
      const parsed = parseCatanSavedGameBundle(json);
      if (!parsed.ok) return parsed;
      const targetMode = opts?.mode ?? 'online_host';
      const targetCode = resolvePersistentCatanRoomCode(
        [opts?.roomCode, parsed.bundle.roomCode],
        parsed.bundle.lobby.gameId ?? parsed.bundle.state.seed,
      );
      const t = makeTransport({
        kind: targetMode,
        roomCode: targetCode,
        preferredRoomCode: targetCode,
        targetPlayerCount: parsed.bundle.lobby.targetPlayerCount,
        boardLayout: parsed.bundle.lobby.boardLayout,
        victoryPointsToWin: parsed.bundle.lobby.victoryPointsToWin,
        allowUndo: parsed.bundle.lobby.allowUndo,
      });
      attachTransport(t);
      const restored = t.restoreFromBundle(parsed.bundle, {
        recoveryKey: opts?.recoveryKey ?? loadCatanHostRecoveryKey(targetCode, storage.local),
        allowReconstructFallback: true,
      });
      if (!restored.ok) return { ok: false, error: restored.reason };
      return {
        ok: true,
        mode: targetMode,
        roomCode: t.getConnectionInfo().roomCode,
        reconstructedHiddenHands: Boolean(restored.reconstructedHiddenHands),
      };
    },
    [attachTransport, makeTransport, storage.local],
  );

  const resumeMirroredSnapshot = useCallback(
    (
      targetMode: 'solo' | 'local' | 'online_host' = 'online_host',
      recoveryKey?: string,
    ): CatanImportSaveResult => {
      const snap = mirroredSnapshot ?? loadCatanMirroredSnapshot(undefined, storage.local);
      if (!snap) return { ok: false, error: 'No mirrored snapshot available.' };
      return importSave(serializeCatanSavedGameBundle(snap), {
        mode: targetMode,
        roomCode: snap.roomCode ?? undefined,
        recoveryKey,
      });
    },
    [importSave, mirroredSnapshot, storage.local],
  );

  const discardMirroredSnapshot = useCallback(() => {
    clearCatanMirroredSnapshot(mirroredSnapshot?.roomCode ?? undefined, storage.local);
    setMirroredSnapshot(null);
  }, [mirroredSnapshot?.roomCode, storage.local]);

  const exportSave = useCallback((): string | null => {
    const full = transportRef.current?.exportFullSaveBundle?.();
    if (full) return serializeCatanSavedGameBundle(full);
    if (mirroredSnapshot) return serializeCatanSavedGameBundle(mirroredSnapshot);
    return null;
  }, [mirroredSnapshot]);

  // Seat Controls ViewModel
  const seatControls = useMemo<CatanSeatControlsViewModel>(() => {
    const claimableSeats: PlayerIndex[] = [];
    const proxiedByMeSeats: PlayerIndex[] = [];
    if (lobby && lobby.phase === 'in_game') {
      for (const p of lobby.players) {
        if (p.seatIndex === null) continue;
        if (isCatanSeatOpenForClaim(p) || p.isBot) claimableSeats.push(p.seatIndex);
        if (p.proxyByPlayerId === localPlayerId) proxiedByMeSeats.push(p.seatIndex);
      }
    }
    return {
      claimSeat: (seat) => transportRef.current?.claimSeat?.(seat),
      stepAwayToSpectate: () => transportRef.current?.stepAwayToSpectate?.(),
      toggleProxySeat: (seat, enable) => transportRef.current?.toggleProxySeat?.(seat, enable),
      releaseAfkSeat: (seat) => transportRef.current?.releaseAfkSeat?.(seat),
      assignBotToSeat: (seat, enable) => transportRef.current?.assignBotToSeat?.(seat, enable),
      canClaimAnySeat: claimableSeats.length > 0 && mySeatIndex === null,
      claimableSeats,
      proxiedByMeSeats,
    };
  }, [lobby, localPlayerId, mySeatIndex]);

  // GM Console ViewModel (Hash-only proof, ZERO plaintext passphrases)
  const gm = useMemo<CatanGmViewModel>(() => {
    const dispatchGm = (command: Parameters<NonNullable<CatanGameTransport['sendGmCommand']>>[1]) => {
      const proof = getStoredGmHashProof(storage, options.expectedGmHash);
      if (!proof) {
        setLastError('Unlock Game Master mode first.');
        return;
      }
      transportRef.current?.sendGmCommand?.(proof, command);
    };
    return {
      unlocked: gmStatus.unlocked,
      controlAllSeats: Boolean(lobby?.gmControlAllPlayerIds?.includes(localPlayerId)),
      unlock: unlockGm,
      lock: lockGm,
      swapSeats: (seatA, seatB) => dispatchGm({ kind: 'swap_seats', seatA, seatB }),
      assignSpectatorToSeat: (spectatorPlayerId, seatIndex) =>
        dispatchGm({ kind: 'assign_spectator_to_seat', spectatorPlayerId, seatIndex }),
      moveSeatToSpectator: (seatIndex) =>
        dispatchGm({ kind: 'move_seat_to_spectator', seatIndex }),
      setSeatProxy: (seatIndex, proxyPlayerId) =>
        dispatchGm({ kind: 'set_seat_proxy', seatIndex, proxyPlayerId }),
      setSeatBot: (seatIndex, isBot) => dispatchGm({ kind: 'set_seat_bot', seatIndex, isBot }),
      setControlAllSeats: (enabled) => dispatchGm({ kind: 'set_gm_control_all', enabled }),
      setAllowUndo: (allowUndo) => dispatchGm({ kind: 'set_allow_undo', allowUndo }),
      becomeHost: async () => {
        const proof = getStoredGmHashProof(storage, options.expectedGmHash);
        const targetRoom = roomStatus.roomCode ?? generateCatanRoomCode();
        if (proof && transportRef.current?.mode === 'online_guest') {
          transportRef.current.sendGmCommand?.(proof, {
            kind: 'announce_host_handoff',
            newRoomCode: targetRoom,
            newHostPlayerId: localPlayerId,
          });
        }
        return takeOverHost({ roomCode: targetRoom });
      },
    };
  }, [
    gmStatus.unlocked,
    lobby?.gmControlAllPlayerIds,
    localPlayerId,
    lockGm,
    options.expectedGmHash,
    roomStatus.roomCode,
    storage,
    takeOverHost,
    unlockGm,
  ]);

  // Playback ViewModel
  const playback = useMemo<CatanPlaybackViewModel>(
    () => ({
      speed: playbackState.speed,
      activeEventDurationMs: getActiveCatanEventDurationMs(playbackState),
      isPaused: playbackState.isPaused,
      isPlayingSequence: isCatanPlaybackPlaying(playbackState),
      queueLength: playbackState.queue.length,
      eventHistory: playbackState.eventHistory,
      focusedEventSeq: playbackState.focusedEventSeq,
      focusedTargets: playbackState.focusedTargets,
      setSpeed: (speed) => {
        saveCatanPlaybackSpeed(speed, storage.local);
        playbackRunnerRef.current?.setSpeed(speed);
      },
      setPaused: (paused) => playbackRunnerRef.current?.setPaused(paused),
      togglePaused: () => playbackRunnerRef.current?.togglePaused(),
      stepNext: () => playbackRunnerRef.current?.stepNext(),
      skipRemaining: () => playbackRunnerRef.current?.skipRemaining(),
      focusHistoryEvent: (seq) => playbackRunnerRef.current?.focusHistoryEvent(seq),
      clearFocus: () => playbackRunnerRef.current?.focusHistoryEvent(null),
    }),
    [playbackState, storage.local],
  );

  // Sound ViewModel
  const sound = useMemo<CatanSoundViewModel>(
    () => ({
      muted: soundMuted,
      volume: soundVolume,
      hapticsEnabled,
      toggleMute: () => {
        const next = soundRef.current!.toggleMute();
        setSoundMuted(next);
      },
      setMuted: (m) => {
        soundRef.current!.setMuted(m);
        setSoundMuted(m);
      },
      setVolume: (v) => {
        soundRef.current!.setVolume(v);
        setSoundVolume(soundRef.current!.getVolume());
      },
      setHapticsEnabled: (e) => {
        soundRef.current!.setHapticsEnabled(e);
        setHapticsEnabled(e);
      },
      toggleHaptics: () => {
        const next = !hapticsEnabled;
        soundRef.current!.setHapticsEnabled(next);
        setHapticsEnabled(next);
      },
      play: (effect) => {
        soundRef.current!.play(effect);
      },
    }),
    [hapticsEnabled, soundMuted, soundVolume],
  );

  // Coach ViewModel
  const coach = useMemo<CatanCoachViewModel>(
    () => ({
      enabled: coachEnabled,
      loading: coachLoading,
      ready: coachScorer !== null,
      modelSource: coachScorer?.source ?? 'none',
      winProb: coachEval?.winProb ?? null,
      winProbsBySeat: coachEval?.winProbsBySeat ?? [],
      suggestions: coachEval?.suggestions ?? [],
      toggleEnabled: () => {
        const next = !coachEnabled;
        setCoachEnabled(next);
        saveCatanCoachEnabled(next, storage.local);
      },
      applyBestSuggestion: async () => {
        const best = coachEval?.suggestions[0];
        if (!best) {
          return {
            ok: false,
            requestId: 'coach_none',
            code: 'illegal_action',
            reason: 'No AI Coach recommendation available right now.',
          };
        }
        return dispatchAction(best.action);
      },
      enginePreference,
      engineStatus: coachScorer?.engineStatus ?? (enginePreference === 'webgpu' && !webGpuSupported ? 'webgpu_unavailable' : 'cpu'),
      engineBackend: coachScorer?.backend ?? 'none',
      webGpuSupported,
      setEnginePreference: (pref) => {
        setEnginePreferenceState(pref);
        saveCatanAiEnginePreference(pref, storage.local);
      },
    }),
    [
      coachEnabled,
      coachEval,
      coachLoading,
      coachScorer,
      dispatchAction,
      enginePreference,
      storage.local,
      webGpuSupported,
    ],
  );

  // Telemetry ViewModel (no-op when `disableTelemetry: true`)
  const telemetry = useMemo<CatanTelemetryViewModel>(() => {
    const resolveRecord = (explicit?: CatanTelemetryRecord): CatanTelemetryRecord | null => {
      if (disableTelemetry) return null;
      return explicit ?? lastCompletedRecord ?? recorderRef.current.finalize();
    };
    return {
      currentActionCount: disableTelemetry ? 0 : telemetryActionCount,
      lastCompletedRecord: disableTelemetry ? null : lastCompletedRecord,
      archive: disableTelemetry ? EMPTY_CATAN_ARCHIVE : telemetryArchive,
      uploadStatus,
      lastIssueUrl,
      lastUploadError,
      submitToGithub: async (explicit) => {
        if (disableTelemetry) return { ok: false, error: 'Telemetry is disabled in Tutorial Mode.' };
        const rec = resolveRecord(explicit);
        if (!rec) return { ok: false, error: 'No match record available to upload.' };
        const token = getCatanGithubUploadToken(storage.local);
        if (token) {
          setUploadStatus('uploading');
          setLastUploadError(null);
          const apiRes = await submitCatanRecordToGithubApi(rec, token, { storage: storage.local });
          if (apiRes.ok) {
            setUploadStatus('uploaded');
            setLastIssueUrl(apiRes.issueUrl);
            setTelemetryArchive(
              markCatanRecordSubmittedInArchive(
                rec.gameId,
                { issueNumber: apiRes.issueNumber, issueUrl: apiRes.issueUrl },
                storage.local,
              ),
            );
            return {
              ok: true,
              mode: 'api',
              issueNumber: apiRes.issueNumber,
              issueUrl: apiRes.issueUrl,
              alreadyUploaded: apiRes.alreadyUploaded,
            };
          }
          setUploadStatus('error');
          setLastUploadError(apiRes.error);
          return { ok: false, error: apiRes.error };
        }
        const sub = buildCatanGithubIssueSubmission(rec);
        return {
          ok: true,
          mode: 'issue_fallback',
          issueUrl: sub.issueUrl,
          bodyText: sub.bodyText,
          needsClipboardCopy: sub.needsClipboardCopy,
        };
      },
      openGithubIssueFallback: (explicit) => {
        const rec = resolveRecord(explicit);
        return rec ? buildCatanGithubIssueSubmission(rec) : null;
      },
      exportCurrentJson: (explicit) => {
        const rec = resolveRecord(explicit);
        return rec ? exportCatanRecordJson(rec) : null;
      },
      exportArchiveJsonl: () =>
        disableTelemetry ? '' : exportCatanArchiveJsonl(telemetryArchive),
      deleteArchivedGame: (gameId) => {
        if (disableTelemetry) return;
        setTelemetryArchive(deleteCatanRecordFromArchive(gameId, storage.local));
      },
      hasAutoUploadToken,
      setAutoUploadToken: (token) => {
        if (disableTelemetry) return;
        setCatanGithubUploadToken(token, storage.local);
        setHasAutoUploadToken(hasCatanGithubUploadToken(storage.local));
      },
      clearAutoUploadToken: () => {
        if (disableTelemetry) return;
        clearCatanGithubUploadToken(storage.local);
        setHasAutoUploadToken(false);
      },
    };
  }, [
    disableTelemetry,
    hasAutoUploadToken,
    lastCompletedRecord,
    lastIssueUrl,
    lastUploadError,
    storage.local,
    telemetryActionCount,
    telemetryArchive,
    uploadStatus,
  ]);

  const setSoloPlayerCount = useCallback(
    (count: PlayerCount) => {
      transportRef.current?.updateLobbySettings({ targetPlayerCount: count });
    },
    [],
  );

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
    hostRecoveryKey: transportRef.current?.getHostRecoveryKey?.() ?? null,
    isSpectator,
    spectators,
    spectatorCount: spectators.length,
    setLocalRole: (role) => transportRef.current?.setLocalRole?.(role),
    seatControls,
    gm,
    liveState,
    activeEvent: playbackState.activeEvent,
    playback,
    localPlayerId,
    playerName,
    setPlayerName,
    localSeatIndices,
    mySeatIndex,
    myPlayer,
    actingSeatIndex,
    activeTurnSeatIndex,
    isMyTurn,
    canActNow,
    isActionInFlight,
    legalActions,
    dispatchAction,
    allowUndo: lobby?.allowUndo !== false,
    canUndo: undoStatus.canUndo && isMyTurn,
    undoBlockedReason: undoStatus.undoBlockedReason,
    undoLastAction,
    activePings,
    sendBoardPing: ({ hexIndex, vertexIndex }) =>
      transportRef.current?.sendBoardPing?.({
        hexIndex,
        vertexIndex,
        seatIndex: mySeatIndex,
        senderName: playerName,
        isSpectator,
      }),
    hasBotSeats,
    activeBotSeatIndex,
    addBotSeat: (color) => transportRef.current?.addBotSeat?.(color),
    removeBotSeat: (id) => transportRef.current?.removeBotSeat?.(id),
    setSeatBot: (seatOrId, isBot) => transportRef.current?.setSeatBot?.(seatOrId, isBot),
    assignBotToSeat: (seat, enable) => transportRef.current?.assignBotToSeat?.(seat, enable),
    startBotSpectateLobby,
    coach,
    openSoloLobby,
    startQuickSoloGame,
    openLocalLobby,
    hostOnlineRoom,
    joinOnlineRoom,
    leaveRoom,
    updateLocalPlayer: (patch) => transportRef.current?.updateLocalPlayer(patch),
    updateLobbySettings: (patch) => transportRef.current?.updateLobbySettings(patch),
    setLocalSeats: (seats) => transportRef.current?.setLocalSeats?.(seats),
    setSoloPlayerCount,
    startGame: (opts) =>
      transportRef.current?.startGame(opts) ?? { ok: false, reason: 'No active room.' },
    requestResync: () => transportRef.current?.requestResync(),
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
    toggleWakeLock: () => wakeLockRef.current?.toggle(),
    notifications,
    dismissNotice,
    lastError,
    clearError: () => setLastError(null),
  };
}
