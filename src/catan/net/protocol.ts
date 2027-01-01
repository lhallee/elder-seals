/**
 * Wire protocol types, runtime validators, and versioned save/mirror bundle
 * serialization for Isles of Casco host-authoritative hidden-information
 * multiplayer.
 */

import { EDGE_COUNT, HEX_COUNT, VERTEX_COUNT } from '../engine/persistentIds';
import { normalizeCatanGameState } from '../engine/resolver';
import type {
  BoardLayout,
  CatanAction,
  CatanEvent,
  CatanGameState,
  PlayerColorId,
  PlayerCount,
  PlayerIndex,
} from '../engine/types';
import {
  isEncryptedRecoveryEnvelope,
  type EncryptedRecoveryEnvelope,
} from './recoveryCrypto';
import type { CatanViewerState } from './redaction';
import {
  isValidCatanRoomCode,
  resolvePersistentCatanRoomCode,
} from './roomCodes';

export const CATAN_PROTOCOL_VERSION = 1 as const;
export const CATAN_SAVE_BUNDLE_FORMAT = 'isles_of_casco_save' as const;
export const CATAN_SAVE_SCHEMA_VERSION = 1 as const;

export type CatanGameMode = 'solo' | 'local' | 'online_host' | 'online_guest';

export type CatanConnectionStatus =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'offline'
  | 'error';

export type CatanPeerQuality = 'connected' | 'reconnecting' | 'offline';
export type CatanLobbyPhase = 'lobby' | 'in_game';
export type CatanParticipantRole = 'player' | 'spectator';

export type CatanActionRejectionCode =
  | 'not_in_game'
  | 'stale_sequence'
  | 'stale_state'
  | 'unauthorized_player'
  | 'illegal_action'
  | 'engine_error'
  | 'disconnected';

export interface CatanUndoStatus {
  readonly canUndo: boolean;
  readonly undoBlockedReason: string | null;
  readonly depth: number;
}

export interface CatanBoardPing {
  readonly id: string;
  readonly hexIndex: number | null;
  readonly vertexIndex: number | null;
  readonly seatIndex: PlayerIndex | null;
  readonly isSpectator?: boolean;
  readonly senderName: string;
  readonly senderPlayerId?: string;
  readonly timestampMs: number;
}

export interface CatanSpectatorPeer {
  readonly playerId: string;
  readonly peerId: string | null;
  readonly name: string;
  readonly isHost?: boolean;
  readonly connected: boolean;
  readonly connectedAt: number;
  readonly lastSeenAt: number;
  readonly latencyMs: number | null;
}

export interface CatanLobbyPlayer {
  readonly playerId: string;
  readonly peerId: string | null;
  readonly name: string;
  readonly isHost: boolean;
  readonly ready: boolean;
  readonly seatIndex: PlayerIndex | null;
  readonly preferredColor: PlayerColorId | null;
  readonly connectionStatus: CatanPeerQuality;
  readonly lastSeenAt: number;
  readonly latencyMs: number | null;
  readonly isBot?: boolean;
  readonly proxyByPlayerId?: string | null;
  readonly openForClaim?: boolean;
  readonly lastOwnerPlayerId?: string | null;
}

export interface CatanActionLogEntry {
  readonly action: CatanAction;
  readonly actorSeat: PlayerIndex;
  readonly timestampMs: number;
}

export interface CatanLobbyState {
  readonly roomCode: string;
  readonly hostPlayerId: string;
  readonly mode: CatanGameMode;
  readonly phase: CatanLobbyPhase;
  readonly targetPlayerCount: PlayerCount;
  readonly boardLayout: BoardLayout;
  readonly victoryPointsToWin: number;
  readonly seed: number | null;
  readonly gameId?: string | null;
  readonly allowUndo?: boolean;
  readonly players: readonly CatanLobbyPlayer[];
  readonly spectators?: readonly CatanSpectatorPeer[];
  readonly gmControlAllPlayerIds?: readonly string[];
  readonly updatedAt: number;
}

// ---------------------------------------------------------------------------
// Wire Messages (Guest <-> Host)
// ---------------------------------------------------------------------------

export interface CatanJoinRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'JOIN_REQUEST';
  readonly playerId: string;
  readonly name: string;
  readonly asSpectator?: boolean;
  readonly preferredColor?: PlayerColorId | null;
  readonly resumeStateSeq?: number;
}

export interface CatanSetRoleRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'SET_ROLE_REQUEST';
  readonly playerId: string;
  readonly role: CatanParticipantRole;
}

export interface CatanClaimSeatRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'CLAIM_SEAT_REQUEST';
  readonly playerId: string;
  readonly seatIndex: PlayerIndex;
}

export interface CatanStepAwayRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'STEP_AWAY_REQUEST';
  readonly playerId: string;
}

export interface CatanProxySeatRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'PROXY_SEAT_REQUEST';
  readonly playerId: string;
  readonly seatIndex: PlayerIndex;
  readonly enable: boolean;
}

export interface CatanHostSeatControlRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'HOST_SEAT_CONTROL_REQUEST';
  readonly playerId: string;
  readonly seatIndex: PlayerIndex;
  readonly mode: 'toggle_proxy' | 'release_seat' | 'assign_bot' | 'release_bot';
}

export type CatanGmCommand =
  | {
      readonly kind: 'swap_seats';
      readonly seatA: PlayerIndex;
      readonly seatB: PlayerIndex;
    }
  | {
      readonly kind: 'assign_spectator_to_seat';
      readonly spectatorPlayerId: string;
      readonly seatIndex: PlayerIndex;
    }
  | {
      readonly kind: 'move_seat_to_spectator';
      readonly seatIndex: PlayerIndex;
    }
  | {
      readonly kind: 'set_seat_proxy';
      readonly seatIndex: PlayerIndex;
      readonly proxyPlayerId: string | null;
    }
  | {
      readonly kind: 'set_seat_bot';
      readonly seatIndex: PlayerIndex;
      readonly isBot: boolean;
    }
  | {
      readonly kind: 'set_gm_control_all';
      readonly enabled: boolean;
    }
  | {
      readonly kind: 'set_allow_undo';
      readonly allowUndo: boolean;
    }
  | {
      readonly kind: 'announce_host_handoff';
      readonly newRoomCode: string;
      readonly newHostPlayerId: string;
    };

export interface CatanGmCommandRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'GM_COMMAND_REQUEST';
  readonly playerId: string;
  readonly gmHashProof: string;
  readonly command: CatanGmCommand;
}

export interface CatanLobbyUpdateRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'LOBBY_UPDATE_REQUEST';
  readonly playerId: string;
  readonly name?: string;
  readonly ready?: boolean;
  readonly preferredColor?: PlayerColorId | null;
}

export interface CatanActionRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'ACTION_REQUEST';
  readonly seq: number;
  readonly expectedStateSeq?: number;
  readonly requestId: string;
  readonly playerId: string;
  readonly action: CatanAction;
}

export interface CatanUndoRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'UNDO_REQUEST';
  readonly seq?: number;
  readonly expectedStateSeq?: number;
  readonly requestId?: string;
  readonly playerId: string;
}

export interface CatanBoardPingMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'BOARD_PING';
  readonly hexIndex: number | null;
  readonly vertexIndex: number | null;
  readonly seatIndex?: PlayerIndex | null;
  readonly isSpectator?: boolean;
  readonly senderName: string;
  readonly senderPlayerId?: string;
  readonly timestampMs: number;
}

export interface CatanResyncRequestMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'RESYNC_REQUEST';
  readonly playerId: string;
  readonly lastStateSeq: number;
}

export interface CatanPingMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'PING';
  readonly playerId: string;
  readonly sentAt: number;
  readonly nonce: number;
}

export interface CatanLeaveNoticeMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'LEAVE_NOTICE';
  readonly playerId: string;
}

export interface CatanWelcomeMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'WELCOME';
  readonly roomCode: string;
  readonly hostPlayerId: string;
  readonly assignedPlayerId: string;
  readonly role?: CatanParticipantRole;
  readonly lobby: CatanLobbyState;
  readonly gameId?: string | null;
  readonly stateSeq: number;
  /** Strictly per-viewer redacted projection (ZERO opponent hands or devDeck). */
  readonly state: CatanViewerState | null;
  /** Strictly per-viewer redacted event history. */
  readonly eventHistory: readonly CatanEvent[];
  /** Optional host-key-encrypted recovery envelope (unreadable without host recovery key). */
  readonly encryptedRecovery?: EncryptedRecoveryEnvelope | null;
  readonly undoStatus?: CatanUndoStatus;
}

export interface CatanLobbyStateMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'LOBBY_STATE';
  readonly lobby: CatanLobbyState;
}

export interface CatanStateUpdateMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'STATE_UPDATE';
  readonly gameId?: string | null;
  readonly stateSeq: number;
  /** Strictly per-viewer redacted projection (ZERO opponent hands or devDeck). */
  readonly state: CatanViewerState;
  /** Strictly per-viewer redacted events. */
  readonly events: readonly CatanEvent[];
  /** Optional host-key-encrypted full-state recovery envelope for seamless host takeover. */
  readonly encryptedRecovery?: EncryptedRecoveryEnvelope | null;
  readonly appliedAction?: CatanAction;
  readonly undoApplied?: boolean;
  readonly eventHistoryLength?: number;
  readonly undoStatus?: CatanUndoStatus;
  readonly lastRequestId?: string;
  readonly actedByPlayerId?: string;
}

export interface CatanActionRejectedMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'ACTION_REJECTED';
  readonly requestId: string;
  readonly seq: number;
  readonly code: CatanActionRejectionCode;
  readonly reason: string;
  readonly authoritativeStateSeq: number;
}

export interface CatanPongMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'PONG';
  readonly sentAt: number;
  readonly serverTime: number;
  readonly nonce: number;
}

export interface CatanHostMigrationNoticeMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'HOST_MIGRATION_NOTICE';
  readonly newRoomCode: string;
  readonly newHostPlayerId: string;
  readonly stateSeq: number;
  /** Provided ONLY to the designated new host during an explicit GM handoff. */
  readonly recoveryKey?: string;
}

export interface CatanErrorNoticeMessage {
  readonly protocolVersion: typeof CATAN_PROTOCOL_VERSION;
  readonly type: 'ERROR_NOTICE';
  readonly code: string;
  readonly message: string;
}

export type CatanGuestToHostMessage =
  | CatanJoinRequestMessage
  | CatanSetRoleRequestMessage
  | CatanClaimSeatRequestMessage
  | CatanStepAwayRequestMessage
  | CatanProxySeatRequestMessage
  | CatanHostSeatControlRequestMessage
  | CatanGmCommandRequestMessage
  | CatanLobbyUpdateRequestMessage
  | CatanActionRequestMessage
  | CatanUndoRequestMessage
  | CatanBoardPingMessage
  | CatanResyncRequestMessage
  | CatanPingMessage
  | CatanLeaveNoticeMessage;

export type CatanHostToGuestMessage =
  | CatanWelcomeMessage
  | CatanLobbyStateMessage
  | CatanStateUpdateMessage
  | CatanActionRejectedMessage
  | CatanBoardPingMessage
  | CatanPongMessage
  | CatanHostMigrationNoticeMessage
  | CatanErrorNoticeMessage;

export type CatanNetMessage = CatanGuestToHostMessage | CatanHostToGuestMessage;

// ---------------------------------------------------------------------------
// Saved Game / Host Full & Guest Redacted Mirror Bundle
// ---------------------------------------------------------------------------

export type CatanSaveVisibility = 'full' | 'redacted';

export interface CatanSavedGameBundle {
  readonly format: typeof CATAN_SAVE_BUNDLE_FORMAT;
  readonly schemaVersion: typeof CATAN_SAVE_SCHEMA_VERSION;
  readonly visibility: CatanSaveVisibility;
  readonly savedAt: number;
  readonly roomCode: string | null;
  readonly stateSeq: number;
  readonly lobby: CatanLobbyState;
  readonly state: CatanGameState | CatanViewerState;
  readonly eventHistory: readonly CatanEvent[];
  readonly encryptedRecovery?: EncryptedRecoveryEnvelope | null;
  readonly checksum: string;
}

// ---------------------------------------------------------------------------
// Runtime Validators & Checksums
// ---------------------------------------------------------------------------

const VALID_MODES = new Set<string>(['solo', 'local', 'online_host', 'online_guest']);
const VALID_BOARD_LAYOUTS = new Set<string>(['beginner', 'variable']);
const VALID_COLORS = new Set<string>(['crimson', 'navy', 'ochre', 'ivory']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function isValidSeatIndex(value: unknown): value is PlayerIndex {
  return value === 0 || value === 1 || value === 2 || value === 3;
}

export function isValidPlayerColor(value: unknown): value is PlayerColorId {
  return typeof value === 'string' && VALID_COLORS.has(value);
}

export function computeCatanStateChecksum(
  state: CatanGameState | CatanViewerState,
  stateSeq: number,
): string {
  const payload = `${stateSeq}:${JSON.stringify(state)}`;
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < payload.length; i += 1) {
    const ch = payload.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= (ch + (i & 0xff)) & 0xffff;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

export function validateCatanGameStateShape(raw: unknown): raw is CatanGameState {
  if (!isRecord(raw)) return false;
  if (raw.version !== 1) return false;
  if (
    typeof raw.seed !== 'number' ||
    typeof raw.rngState !== 'number' ||
    typeof raw.boardLayout !== 'string' ||
    !VALID_BOARD_LAYOUTS.has(raw.boardLayout) ||
    (raw.playerCount !== 2 && raw.playerCount !== 3 && raw.playerCount !== 4) ||
    typeof raw.victoryPointsToWin !== 'number' ||
    typeof raw.turnNumber !== 'number' ||
    typeof raw.phase !== 'string' ||
    !isValidSeatIndex(raw.activePlayerIndex) ||
    typeof raw.robberHexIndex !== 'number' ||
    raw.robberHexIndex < 0 ||
    raw.robberHexIndex >= HEX_COUNT ||
    typeof raw.devDeckRemaining !== 'number' ||
    typeof raw.eventSeq !== 'number'
  ) {
    return false;
  }
  if (!Array.isArray(raw.hexes) || raw.hexes.length !== HEX_COUNT) return false;
  if (!Array.isArray(raw.harbors) || raw.harbors.length !== 9) return false;
  if (!Array.isArray(raw.vertices) || raw.vertices.length !== VERTEX_COUNT) return false;
  if (!Array.isArray(raw.edges) || raw.edges.length !== EDGE_COUNT) return false;
  if (!Array.isArray(raw.devDeck)) return false;
  if (!Array.isArray(raw.promptQueue) || !Array.isArray(raw.publicHistory)) return false;
  if (!isRecord(raw.bank) || !isRecord(raw.outcome)) return false;
  if (!Array.isArray(raw.players) || raw.players.length !== raw.playerCount) return false;
  for (const pl of raw.players) {
    if (
      !isRecord(pl) ||
      !isValidSeatIndex(pl.seatIndex) ||
      typeof pl.displayName !== 'string' ||
      !isRecord(pl.resources) ||
      typeof pl.resourceCount !== 'number' ||
      !Array.isArray(pl.unplayedDevCards) ||
      typeof pl.unplayedDevCount !== 'number' ||
      typeof pl.publicVictoryPoints !== 'number'
    ) {
      return false;
    }
  }
  return true;
}

export function validateCatanLobbyStateShape(raw: unknown): raw is CatanLobbyState {
  if (!isRecord(raw)) return false;
  if (
    typeof raw.roomCode !== 'string' ||
    typeof raw.hostPlayerId !== 'string' ||
    typeof raw.mode !== 'string' ||
    !VALID_MODES.has(raw.mode) ||
    (raw.phase !== 'lobby' && raw.phase !== 'in_game') ||
    (raw.targetPlayerCount !== 2 && raw.targetPlayerCount !== 3 && raw.targetPlayerCount !== 4) ||
    typeof raw.boardLayout !== 'string' ||
    !VALID_BOARD_LAYOUTS.has(raw.boardLayout) ||
    typeof raw.victoryPointsToWin !== 'number' ||
    !Array.isArray(raw.players)
  ) {
    return false;
  }
  for (const p of raw.players) {
    if (
      !isRecord(p) ||
      typeof p.playerId !== 'string' ||
      typeof p.name !== 'string' ||
      typeof p.isHost !== 'boolean' ||
      typeof p.ready !== 'boolean'
    ) {
      return false;
    }
  }
  return true;
}

export function isValidCatanGmCommand(raw: unknown): raw is CatanGmCommand {
  if (!isRecord(raw) || typeof raw.kind !== 'string') return false;
  switch (raw.kind) {
    case 'swap_seats':
      return isValidSeatIndex(raw.seatA) && isValidSeatIndex(raw.seatB);
    case 'assign_spectator_to_seat':
      return (
        typeof raw.spectatorPlayerId === 'string' &&
        raw.spectatorPlayerId.length > 0 &&
        isValidSeatIndex(raw.seatIndex)
      );
    case 'move_seat_to_spectator':
      return isValidSeatIndex(raw.seatIndex);
    case 'set_seat_proxy':
      return (
        isValidSeatIndex(raw.seatIndex) &&
        (raw.proxyPlayerId === null ||
          (typeof raw.proxyPlayerId === 'string' && raw.proxyPlayerId.length > 0))
      );
    case 'set_seat_bot':
      return isValidSeatIndex(raw.seatIndex) && typeof raw.isBot === 'boolean';
    case 'set_gm_control_all':
      return typeof raw.enabled === 'boolean';
    case 'set_allow_undo':
      return typeof raw.allowUndo === 'boolean';
    case 'announce_host_handoff':
      return (
        typeof raw.newRoomCode === 'string' &&
        raw.newRoomCode.length > 0 &&
        typeof raw.newHostPlayerId === 'string' &&
        raw.newHostPlayerId.length > 0
      );
    default:
      return false;
  }
}

export function isCatanNetMessage(raw: unknown): raw is CatanNetMessage {
  if (
    !isRecord(raw) ||
    raw.protocolVersion !== CATAN_PROTOCOL_VERSION ||
    typeof raw.type !== 'string'
  ) {
    return false;
  }
  switch (raw.type) {
    case 'JOIN_REQUEST':
      return typeof raw.playerId === 'string' && typeof raw.name === 'string';
    case 'SET_ROLE_REQUEST':
      return typeof raw.playerId === 'string' && (raw.role === 'player' || raw.role === 'spectator');
    case 'CLAIM_SEAT_REQUEST':
      return typeof raw.playerId === 'string' && isValidSeatIndex(raw.seatIndex);
    case 'STEP_AWAY_REQUEST':
      return typeof raw.playerId === 'string';
    case 'PROXY_SEAT_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        isValidSeatIndex(raw.seatIndex) &&
        typeof raw.enable === 'boolean'
      );
    case 'HOST_SEAT_CONTROL_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        isValidSeatIndex(raw.seatIndex) &&
        (raw.mode === 'toggle_proxy' ||
          raw.mode === 'release_seat' ||
          raw.mode === 'assign_bot' ||
          raw.mode === 'release_bot')
      );
    case 'GM_COMMAND_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        typeof raw.gmHashProof === 'string' &&
        isValidCatanGmCommand(raw.command)
      );
    case 'LOBBY_UPDATE_REQUEST':
      return typeof raw.playerId === 'string';
    case 'ACTION_REQUEST':
      return (
        typeof raw.seq === 'number' &&
        (raw.expectedStateSeq === undefined || typeof raw.expectedStateSeq === 'number') &&
        typeof raw.requestId === 'string' &&
        typeof raw.playerId === 'string' &&
        isRecord(raw.action) &&
        typeof raw.action.type === 'string'
      );
    case 'UNDO_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        (raw.seq === undefined || typeof raw.seq === 'number') &&
        (raw.expectedStateSeq === undefined || typeof raw.expectedStateSeq === 'number') &&
        (raw.requestId === undefined || typeof raw.requestId === 'string')
      );
    case 'BOARD_PING':
      return (
        (raw.hexIndex === null || (typeof raw.hexIndex === 'number' && raw.hexIndex >= 0 && raw.hexIndex < HEX_COUNT)) &&
        (raw.vertexIndex === null || (typeof raw.vertexIndex === 'number' && raw.vertexIndex >= 0 && raw.vertexIndex < VERTEX_COUNT)) &&
        typeof raw.senderName === 'string' &&
        typeof raw.timestampMs === 'number'
      );
    case 'RESYNC_REQUEST':
      return typeof raw.playerId === 'string' && typeof raw.lastStateSeq === 'number';
    case 'PING':
      return (
        typeof raw.playerId === 'string' &&
        typeof raw.sentAt === 'number' &&
        typeof raw.nonce === 'number'
      );
    case 'LEAVE_NOTICE':
      return typeof raw.playerId === 'string';
    case 'WELCOME':
      return (
        typeof raw.roomCode === 'string' &&
        typeof raw.hostPlayerId === 'string' &&
        typeof raw.assignedPlayerId === 'string' &&
        validateCatanLobbyStateShape(raw.lobby) &&
        typeof raw.stateSeq === 'number' &&
        (raw.state === null || validateCatanGameStateShape(raw.state)) &&
        Array.isArray(raw.eventHistory) &&
        (raw.encryptedRecovery === undefined ||
          raw.encryptedRecovery === null ||
          isEncryptedRecoveryEnvelope(raw.encryptedRecovery))
      );
    case 'LOBBY_STATE':
      return validateCatanLobbyStateShape(raw.lobby);
    case 'STATE_UPDATE':
      return (
        typeof raw.stateSeq === 'number' &&
        validateCatanGameStateShape(raw.state) &&
        Array.isArray(raw.events) &&
        (raw.encryptedRecovery === undefined ||
          raw.encryptedRecovery === null ||
          isEncryptedRecoveryEnvelope(raw.encryptedRecovery))
      );
    case 'ACTION_REJECTED':
      return (
        typeof raw.requestId === 'string' &&
        typeof raw.seq === 'number' &&
        typeof raw.code === 'string' &&
        typeof raw.reason === 'string' &&
        typeof raw.authoritativeStateSeq === 'number'
      );
    case 'PONG':
      return (
        typeof raw.sentAt === 'number' &&
        typeof raw.serverTime === 'number' &&
        typeof raw.nonce === 'number'
      );
    case 'HOST_MIGRATION_NOTICE':
      return (
        typeof raw.newRoomCode === 'string' &&
        typeof raw.newHostPlayerId === 'string' &&
        typeof raw.stateSeq === 'number'
      );
    case 'ERROR_NOTICE':
      return typeof raw.code === 'string' && typeof raw.message === 'string';
    default:
      return false;
  }
}

export function serializeCatanNetMessage(message: CatanNetMessage): string {
  return JSON.stringify(message);
}

export function parseCatanNetMessage(raw: unknown): CatanNetMessage | null {
  let candidate: unknown = raw;
  if (typeof raw === 'string') {
    try {
      candidate = JSON.parse(raw);
    } catch {
      return null;
    }
  }
  return isCatanNetMessage(candidate) ? candidate : null;
}

export function createCatanSavedGameBundle(params: {
  readonly visibility: CatanSaveVisibility;
  readonly roomCode: string | null;
  readonly stateSeq: number;
  readonly lobby: CatanLobbyState;
  readonly state: CatanGameState | CatanViewerState;
  readonly eventHistory: readonly CatanEvent[];
  readonly encryptedRecovery?: EncryptedRecoveryEnvelope | null;
  readonly savedAt?: number;
}): CatanSavedGameBundle {
  const normalizedState =
    params.visibility === 'full'
      ? normalizeCatanGameState(params.state)
      : params.state;
  const persistentRoomCode = resolvePersistentCatanRoomCode(
    [params.roomCode, params.lobby.roomCode],
    params.lobby.gameId ?? normalizedState.seed,
  );
  const normalizedLobby: CatanLobbyState =
    isValidCatanRoomCode(params.lobby.roomCode) && params.lobby.roomCode === persistentRoomCode
      ? params.lobby
      : { ...params.lobby, roomCode: persistentRoomCode };

  return {
    format: CATAN_SAVE_BUNDLE_FORMAT,
    schemaVersion: CATAN_SAVE_SCHEMA_VERSION,
    visibility: params.visibility,
    savedAt: params.savedAt ?? Date.now(),
    roomCode: persistentRoomCode,
    stateSeq: params.stateSeq,
    lobby: normalizedLobby,
    state: normalizedState,
    eventHistory: params.eventHistory,
    encryptedRecovery: params.encryptedRecovery ?? null,
    checksum: computeCatanStateChecksum(normalizedState, params.stateSeq),
  };
}

export function serializeCatanSavedGameBundle(bundle: CatanSavedGameBundle): string {
  return JSON.stringify(bundle, null, 2);
}

export type ParseCatanSavedGameResult =
  | { readonly ok: true; readonly bundle: CatanSavedGameBundle }
  | { readonly ok: false; readonly error: string };

export function parseCatanSavedGameBundle(json: string): ParseCatanSavedGameResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return { ok: false, error: 'Save file is not valid JSON.' };
  }
  if (!isRecord(parsed)) {
    return { ok: false, error: 'Save file root must be a JSON object.' };
  }
  if (parsed.format !== CATAN_SAVE_BUNDLE_FORMAT) {
    return { ok: false, error: 'Unrecognized save file format (expected Isles of Casco save).' };
  }
  if (parsed.schemaVersion !== CATAN_SAVE_SCHEMA_VERSION) {
    return {
      ok: false,
      error: `Unsupported save schema version: ${String(parsed.schemaVersion)}.`,
    };
  }
  if (parsed.visibility !== 'full' && parsed.visibility !== 'redacted') {
    return { ok: false, error: 'Invalid visibility flag in save file.' };
  }
  if (
    typeof parsed.stateSeq !== 'number' ||
    !Number.isInteger(parsed.stateSeq) ||
    parsed.stateSeq < 0
  ) {
    return { ok: false, error: 'Invalid state sequence number in save file.' };
  }
  if (typeof parsed.savedAt !== 'number') {
    return { ok: false, error: 'Missing save timestamp.' };
  }
  if (parsed.roomCode !== null && typeof parsed.roomCode !== 'string') {
    return { ok: false, error: 'Invalid roomCode in save file.' };
  }
  if (!validateCatanLobbyStateShape(parsed.lobby)) {
    return { ok: false, error: 'Corrupted or incomplete lobby metadata in save file.' };
  }
  if (!validateCatanGameStateShape(parsed.state)) {
    return { ok: false, error: 'Corrupted or incomplete Isles of Casco game state in save file.' };
  }
  if (!Array.isArray(parsed.eventHistory)) {
    return { ok: false, error: 'Missing event history array in save file.' };
  }
  if (typeof parsed.checksum !== 'string') {
    return { ok: false, error: 'Missing state checksum in save file.' };
  }
  if (
    parsed.encryptedRecovery !== undefined &&
    parsed.encryptedRecovery !== null &&
    !isEncryptedRecoveryEnvelope(parsed.encryptedRecovery)
  ) {
    return { ok: false, error: 'Corrupted encrypted recovery envelope in save file.' };
  }
  const expectedChecksum = computeCatanStateChecksum(parsed.state, parsed.stateSeq);
  if (parsed.checksum !== expectedChecksum) {
    return { ok: false, error: 'Save file checksum mismatch (file was altered or truncated).' };
  }
  return { ok: true, bundle: parsed as unknown as CatanSavedGameBundle };
}
