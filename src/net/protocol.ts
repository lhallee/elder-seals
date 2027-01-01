/**
 * Wire protocol types, runtime message validators, and versioned save/mirror
 * bundle serialization for Elder Seals host-authoritative multiplayer.
 */

import { DIFFICULTIES, INVESTIGATOR_IDS, LOCATION_IDS, TOWN_IDS } from '../engine/catalog';
import { normalizeGameState } from '../engine/resolver';
import type {
  Difficulty,
  GameAction,
  GameState,
  InvestigatorId,
  LocationId,
  PlayerCount,
  ResolutionEvent,
} from '../engine/types';
import { isValidRoomCode, resolvePersistentRoomCode } from './roomCodes';

export const PROTOCOL_VERSION = 1 as const;
export const SAVE_BUNDLE_FORMAT = 'elder_seals_save' as const;
export const SAVE_SCHEMA_VERSION = 1 as const;

export type GameMode = 'solo' | 'local' | 'online_host' | 'online_guest';

export type ConnectionStatus =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'offline'
  | 'error';

export type PeerQuality = 'connected' | 'reconnecting' | 'offline';

export type LobbyPhase = 'lobby' | 'in_game';

export type ParticipantRole = 'player' | 'spectator';

export type ActionRejectionCode =
  | 'not_in_game'
  | 'stale_sequence'
  | 'stale_state'
  | 'unauthorized_player'
  | 'illegal_action'
  | 'engine_error'
  | 'disconnected';

export interface UndoStatus {
  readonly canUndo: boolean;
  readonly undoBlockedReason: string | null;
  readonly depth: number;
}

export interface BoardPing {
  readonly id: string;
  readonly locationId: LocationId;
  readonly investigatorId: InvestigatorId;
  readonly isSpectator?: boolean;
  readonly senderName: string;
  readonly senderPlayerId?: string;
  readonly timestampMs: number;
}

export interface SpectatorPeer {
  readonly playerId: string;
  readonly peerId: string | null;
  readonly name: string;
  readonly isHost?: boolean;
  readonly connected: boolean;
  readonly connectedAt: number;
  readonly lastSeenAt: number;
  readonly latencyMs: number | null;
}

export interface LobbyPlayer {
  readonly playerId: string;
  readonly peerId: string | null;
  readonly name: string;
  readonly isHost: boolean;
  readonly ready: boolean;
  /** `null` means Random Investigator until game start. */
  readonly selectedInvestigatorId: InvestigatorId | null;
  readonly assignedInvestigatorIds: readonly InvestigatorId[];
  readonly connectionStatus: PeerQuality;
  readonly lastSeenAt: number;
  readonly latencyMs: number | null;
  /** True when this investigator seat is played autonomously by an AI Bot. */
  readonly isBot?: boolean;
  /** Optional playerId currently proxying/playing for this seat while the owner is away. */
  readonly proxyByPlayerId?: string | null;
  /** True when this seat was released or stepped away from and is open to claim mid-game. */
  readonly openForClaim?: boolean;
  /** Last owner's playerId so returning after stepping away/release rebinds cleanly. */
  readonly lastOwnerPlayerId?: string | null;
}

export interface ActionLogEntry {
  readonly action: GameAction;
  readonly timestampMs: number;
}

export interface LobbyState {
  readonly roomCode: string;
  readonly hostPlayerId: string;
  readonly mode: GameMode;
  readonly phase: LobbyPhase;
  readonly difficulty: Difficulty;
  readonly targetPlayerCount: PlayerCount;
  readonly seed: number | null;
  /** Shared authoritative gameId generated on startGame so host & guests dedupe telemetry cleanly. */
  readonly gameId?: string | null;
  /** Whether rule-safe Undo (before RNG or card reveal) is enabled in this room. Defaults to true. */
  readonly allowUndo?: boolean;
  /** Whether new games screen starting deals for winnable configurations. Defaults to true. */
  readonly winnableDealsOnly?: boolean;
  readonly players: readonly LobbyPlayer[];
  /** Unlimited connected spectators watching this room (both lobby & mid-game late-joiners). */
  readonly spectators?: readonly SpectatorPeer[];
  /** Authenticated Keeper/GM playerIds granted global action/undo control over all active seats. */
  readonly gmControlAllPlayerIds?: readonly string[];
  readonly updatedAt: number;
}

// ---------------------------------------------------------------------------
// Wire Messages (Host <-> Guest)
// ---------------------------------------------------------------------------

export interface JoinRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'JOIN_REQUEST';
  readonly playerId: string;
  readonly name: string;
  readonly asSpectator?: boolean;
  readonly desiredInvestigatorId?: InvestigatorId | null;
  readonly resumeStateSeq?: number;
}

export interface SetRoleRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'SET_ROLE_REQUEST';
  readonly playerId: string;
  readonly role: ParticipantRole;
}

export interface ClaimSeatRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'CLAIM_SEAT_REQUEST';
  readonly playerId: string;
  readonly investigatorId: InvestigatorId;
}

export interface StepAwayRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'STEP_AWAY_REQUEST';
  readonly playerId: string;
}

export interface ProxySeatRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'PROXY_SEAT_REQUEST';
  readonly playerId: string;
  readonly investigatorId: InvestigatorId;
  readonly enable: boolean;
}

export interface HostSeatControlRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'HOST_SEAT_CONTROL_REQUEST';
  readonly playerId: string;
  readonly investigatorId: InvestigatorId;
  readonly mode: 'toggle_proxy' | 'release_seat' | 'assign_bot' | 'release_bot';
}

export type GmCommand =
  | {
      readonly kind: 'swap_seats';
      readonly investigatorA: InvestigatorId;
      readonly investigatorB: InvestigatorId;
    }
  | {
      readonly kind: 'assign_spectator_to_seat';
      readonly spectatorPlayerId: string;
      readonly investigatorId: InvestigatorId;
    }
  | {
      readonly kind: 'move_seat_to_spectator';
      readonly investigatorId: InvestigatorId;
    }
  | {
      readonly kind: 'set_seat_proxy';
      readonly investigatorId: InvestigatorId;
      readonly proxyPlayerId: string | null;
    }
  | {
      readonly kind: 'set_seat_bot';
      readonly investigatorId: InvestigatorId;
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

export interface GmCommandRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'GM_COMMAND_REQUEST';
  readonly playerId: string;
  readonly gmHashProof: string;
  readonly command: GmCommand;
}

export interface LobbyUpdateRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'LOBBY_UPDATE_REQUEST';
  readonly playerId: string;
  readonly name?: string;
  readonly ready?: boolean;
  readonly selectedInvestigatorId?: InvestigatorId | null;
}

export interface ActionRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'ACTION_REQUEST';
  readonly seq: number;
  readonly expectedStateSeq?: number;
  readonly requestId: string;
  readonly playerId: string;
  readonly action: GameAction;
}

export interface UndoRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'UNDO_REQUEST';
  readonly seq?: number;
  readonly expectedStateSeq?: number;
  readonly requestId?: string;
  readonly playerId: string;
}

export interface BoardPingMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'BOARD_PING';
  readonly locationId: LocationId;
  readonly investigatorId?: InvestigatorId | null;
  readonly isSpectator?: boolean;
  readonly senderName: string;
  readonly senderPlayerId?: string;
  readonly timestampMs: number;
}

export interface ResyncRequestMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'RESYNC_REQUEST';
  readonly playerId: string;
  readonly lastStateSeq: number;
}

export interface PingMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'PING';
  readonly playerId: string;
  readonly sentAt: number;
  readonly nonce: number;
}

export interface LeaveNoticeMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'LEAVE_NOTICE';
  readonly playerId: string;
}

export interface WelcomeMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'WELCOME';
  readonly roomCode: string;
  readonly hostPlayerId: string;
  readonly assignedPlayerId: string;
  readonly role?: ParticipantRole;
  readonly lobby: LobbyState;
  readonly gameId?: string | null;
  readonly stateSeq: number;
  readonly state: GameState | null;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly actionLog?: readonly ActionLogEntry[];
  readonly undoStatus?: UndoStatus;
}

export interface LobbyStateMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'LOBBY_STATE';
  readonly lobby: LobbyState;
}

export interface StateUpdateMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'STATE_UPDATE';
  readonly gameId?: string | null;
  readonly stateSeq: number;
  readonly state: GameState;
  readonly events: readonly ResolutionEvent[];
  readonly appliedAction?: GameAction;
  readonly undoApplied?: boolean;
  readonly eventHistoryLength?: number;
  readonly undoStatus?: UndoStatus;
  readonly lastRequestId?: string;
  readonly actedByPlayerId?: string;
}

export interface ActionRejectedMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'ACTION_REJECTED';
  readonly requestId: string;
  readonly seq: number;
  readonly code: ActionRejectionCode;
  readonly reason: string;
  readonly authoritativeStateSeq: number;
}

export interface PongMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'PONG';
  readonly sentAt: number;
  readonly serverTime: number;
  readonly nonce: number;
}

export interface HostMigrationNoticeMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'HOST_MIGRATION_NOTICE';
  readonly newRoomCode: string;
  readonly newHostPlayerId: string;
  readonly stateSeq: number;
}

export interface ErrorNoticeMessage {
  readonly protocolVersion: typeof PROTOCOL_VERSION;
  readonly type: 'ERROR_NOTICE';
  readonly code: string;
  readonly message: string;
}

export type GuestToHostMessage =
  | JoinRequestMessage
  | SetRoleRequestMessage
  | ClaimSeatRequestMessage
  | StepAwayRequestMessage
  | ProxySeatRequestMessage
  | HostSeatControlRequestMessage
  | GmCommandRequestMessage
  | LobbyUpdateRequestMessage
  | ActionRequestMessage
  | UndoRequestMessage
  | BoardPingMessage
  | ResyncRequestMessage
  | PingMessage
  | LeaveNoticeMessage;

export type HostToGuestMessage =
  | WelcomeMessage
  | LobbyStateMessage
  | StateUpdateMessage
  | ActionRejectedMessage
  | BoardPingMessage
  | PongMessage
  | HostMigrationNoticeMessage
  | ErrorNoticeMessage;

export type NetMessage = GuestToHostMessage | HostToGuestMessage;

// ---------------------------------------------------------------------------
// Saved Game / Guest Snapshot Mirror Bundle
// ---------------------------------------------------------------------------

export interface SavedGameBundle {
  readonly format: typeof SAVE_BUNDLE_FORMAT;
  readonly schemaVersion: typeof SAVE_SCHEMA_VERSION;
  readonly savedAt: number;
  readonly roomCode: string | null;
  readonly stateSeq: number;
  readonly lobby: LobbyState;
  readonly state: GameState;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly checksum: string;
}

// ---------------------------------------------------------------------------
// Runtime Validation & Checksums
// ---------------------------------------------------------------------------

const VALID_INVESTIGATORS = new Set<string>(INVESTIGATOR_IDS);
const VALID_LOCATIONS = new Set<string>(LOCATION_IDS);
const VALID_DIFFICULTIES = new Set<string>(Object.keys(DIFFICULTIES));
const VALID_MODES = new Set<string>(['solo', 'local', 'online_host', 'online_guest']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function isValidInvestigatorId(value: unknown): value is InvestigatorId {
  return typeof value === 'string' && VALID_INVESTIGATORS.has(value);
}

export function isValidLocationId(value: unknown): value is LocationId {
  return typeof value === 'string' && VALID_LOCATIONS.has(value);
}

export function isValidDifficulty(value: unknown): value is Difficulty {
  return typeof value === 'string' && VALID_DIFFICULTIES.has(value);
}

/**
 * Deterministic 64-bit FNV-1a (split 2x32) hex checksum for state integrity verification.
 */
export function computeStateChecksum(state: GameState, stateSeq: number): string {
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

export function validateGameStateShape(raw: unknown): raw is GameState {
  if (!isRecord(raw)) {
    return false;
  }
  if (raw.version !== 1) {
    return false;
  }
  if (
    typeof raw.seed !== 'number' ||
    typeof raw.rngState !== 'number' ||
    !isValidDifficulty(raw.difficulty) ||
    typeof raw.turnNumber !== 'number' ||
    typeof raw.activePlayerIndex !== 'number' ||
    typeof raw.turnPhase !== 'string' ||
    typeof raw.actionsRemaining !== 'number' ||
    typeof raw.cultistSupply !== 'number' ||
    typeof raw.shoggothSupply !== 'number' ||
    typeof raw.eventSeq !== 'number'
  ) {
    return false;
  }
  if (!isRecord(raw.locations) || !isRecord(raw.gates) || !isRecord(raw.outcome)) {
    return false;
  }
  for (const locId of LOCATION_IDS) {
    const loc = raw.locations[locId];
    if (
      !isRecord(loc) ||
      loc.id !== locId ||
      typeof loc.cultists !== 'number' ||
      typeof loc.shoggoths !== 'number'
    ) {
      return false;
    }
  }
  for (const townId of TOWN_IDS) {
    const gate = raw.gates[townId];
    if (
      !isRecord(gate) ||
      gate.town !== townId ||
      typeof gate.sealed !== 'boolean' ||
      typeof gate.warded !== 'boolean'
    ) {
      return false;
    }
  }
  if (
    !Array.isArray(raw.investigators) ||
    raw.investigators.length < 2 ||
    raw.investigators.length > 4
  ) {
    return false;
  }
  for (const inv of raw.investigators) {
    if (
      !isRecord(inv) ||
      !isValidInvestigatorId(inv.id) ||
      typeof inv.locationId !== 'string' ||
      typeof inv.sanity !== 'number' ||
      typeof inv.isInsane !== 'boolean' ||
      !Array.isArray(inv.hand)
    ) {
      return false;
    }
  }
  if (
    !Array.isArray(raw.oldOneTrack) ||
    raw.oldOneTrack.length !== 7 ||
    !Array.isArray(raw.playerDeck) ||
    !Array.isArray(raw.playerDiscard) ||
    !Array.isArray(raw.relicReserve) ||
    !Array.isArray(raw.summoningDeck) ||
    !Array.isArray(raw.summoningDiscard) ||
    !Array.isArray(raw.pendingPromptQueue) ||
    !Array.isArray(raw.continuationStack)
  ) {
    return false;
  }
  return true;
}

export function validateLobbyStateShape(raw: unknown): raw is LobbyState {
  if (!isRecord(raw)) {
    return false;
  }
  if (
    typeof raw.roomCode !== 'string' ||
    typeof raw.hostPlayerId !== 'string' ||
    typeof raw.mode !== 'string' ||
    !VALID_MODES.has(raw.mode) ||
    (raw.phase !== 'lobby' && raw.phase !== 'in_game') ||
    !isValidDifficulty(raw.difficulty) ||
    (raw.targetPlayerCount !== 2 && raw.targetPlayerCount !== 3 && raw.targetPlayerCount !== 4) ||
    !Array.isArray(raw.players)
  ) {
    return false;
  }
  for (const player of raw.players) {
    if (
      !isRecord(player) ||
      typeof player.playerId !== 'string' ||
      typeof player.name !== 'string' ||
      typeof player.isHost !== 'boolean' ||
      typeof player.ready !== 'boolean' ||
      !Array.isArray(player.assignedInvestigatorIds)
    ) {
      return false;
    }
  }
  return true;
}

export function isValidGmCommand(raw: unknown): raw is GmCommand {
  if (!isRecord(raw) || typeof raw.kind !== 'string') {
    return false;
  }
  switch (raw.kind) {
    case 'swap_seats':
      return (
        isValidInvestigatorId(raw.investigatorA) &&
        isValidInvestigatorId(raw.investigatorB)
      );
    case 'assign_spectator_to_seat':
      return (
        typeof raw.spectatorPlayerId === 'string' &&
        raw.spectatorPlayerId.length > 0 &&
        isValidInvestigatorId(raw.investigatorId)
      );
    case 'move_seat_to_spectator':
      return isValidInvestigatorId(raw.investigatorId);
    case 'set_seat_proxy':
      return (
        isValidInvestigatorId(raw.investigatorId) &&
        (raw.proxyPlayerId === null ||
          (typeof raw.proxyPlayerId === 'string' && raw.proxyPlayerId.length > 0))
      );
    case 'set_seat_bot':
      return isValidInvestigatorId(raw.investigatorId) && typeof raw.isBot === 'boolean';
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

export function isNetMessage(raw: unknown): raw is NetMessage {
  if (!isRecord(raw) || raw.protocolVersion !== PROTOCOL_VERSION || typeof raw.type !== 'string') {
    return false;
  }
  switch (raw.type) {
    case 'JOIN_REQUEST':
      return typeof raw.playerId === 'string' && typeof raw.name === 'string';
    case 'SET_ROLE_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        (raw.role === 'player' || raw.role === 'spectator')
      );
    case 'CLAIM_SEAT_REQUEST':
      return typeof raw.playerId === 'string' && isValidInvestigatorId(raw.investigatorId);
    case 'STEP_AWAY_REQUEST':
      return typeof raw.playerId === 'string';
    case 'PROXY_SEAT_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        isValidInvestigatorId(raw.investigatorId) &&
        typeof raw.enable === 'boolean'
      );
    case 'HOST_SEAT_CONTROL_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        isValidInvestigatorId(raw.investigatorId) &&
        (raw.mode === 'toggle_proxy' ||
          raw.mode === 'release_seat' ||
          raw.mode === 'assign_bot' ||
          raw.mode === 'release_bot')
      );
    case 'GM_COMMAND_REQUEST':
      return (
        typeof raw.playerId === 'string' &&
        typeof raw.gmHashProof === 'string' &&
        isValidGmCommand(raw.command)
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
        isValidLocationId(raw.locationId) &&
        (raw.investigatorId === undefined ||
          raw.investigatorId === null ||
          isValidInvestigatorId(raw.investigatorId)) &&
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
        validateLobbyStateShape(raw.lobby) &&
        typeof raw.stateSeq === 'number' &&
        (raw.state === null || validateGameStateShape(raw.state)) &&
        Array.isArray(raw.eventHistory)
      );
    case 'LOBBY_STATE':
      return validateLobbyStateShape(raw.lobby);
    case 'STATE_UPDATE':
      return (
        typeof raw.stateSeq === 'number' &&
        validateGameStateShape(raw.state) &&
        Array.isArray(raw.events)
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

export function serializeNetMessage(message: NetMessage): string {
  return JSON.stringify(message);
}

export function parseNetMessage(raw: unknown): NetMessage | null {
  let candidate: unknown = raw;
  if (typeof raw === 'string') {
    try {
      candidate = JSON.parse(raw);
    } catch {
      return null;
    }
  }
  return isNetMessage(candidate) ? candidate : null;
}

export function createSavedGameBundle(params: {
  readonly roomCode: string | null;
  readonly stateSeq: number;
  readonly lobby: LobbyState;
  readonly state: GameState;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly savedAt?: number;
}): SavedGameBundle {
  const normalizedState = normalizeGameState(params.state);
  const persistentRoomCode = resolvePersistentRoomCode(
    [params.roomCode, params.lobby.roomCode],
    params.lobby.gameId ?? normalizedState.seed,
  );
  const normalizedLobby: LobbyState =
    isValidRoomCode(params.lobby.roomCode) && params.lobby.roomCode === persistentRoomCode
      ? params.lobby
      : { ...params.lobby, roomCode: persistentRoomCode };
  return {
    format: SAVE_BUNDLE_FORMAT,
    schemaVersion: SAVE_SCHEMA_VERSION,
    savedAt: params.savedAt ?? Date.now(),
    roomCode: persistentRoomCode,
    stateSeq: params.stateSeq,
    lobby: normalizedLobby,
    state: normalizedState,
    eventHistory: params.eventHistory,
    checksum: computeStateChecksum(normalizedState, params.stateSeq),
  };
}

export function serializeSavedGameBundle(bundle: SavedGameBundle): string {
  return JSON.stringify(bundle, null, 2);
}

export type ParseSavedGameResult =
  | { readonly ok: true; readonly bundle: SavedGameBundle }
  | { readonly ok: false; readonly error: string };

export function parseSavedGameBundle(json: string): ParseSavedGameResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return { ok: false, error: 'Save file is not valid JSON.' };
  }
  if (!isRecord(parsed)) {
    return { ok: false, error: 'Save file root must be a JSON object.' };
  }
  if (parsed.format !== SAVE_BUNDLE_FORMAT) {
    return { ok: false, error: 'Unrecognized save file format (expected Elder Seals save).' };
  }
  if (parsed.schemaVersion !== SAVE_SCHEMA_VERSION) {
    return { ok: false, error: `Unsupported save schema version: ${String(parsed.schemaVersion)}.` };
  }
  if (typeof parsed.stateSeq !== 'number' || !Number.isInteger(parsed.stateSeq) || parsed.stateSeq < 0) {
    return { ok: false, error: 'Invalid state sequence number in save file.' };
  }
  if (typeof parsed.savedAt !== 'number') {
    return { ok: false, error: 'Missing save timestamp.' };
  }
  if (parsed.roomCode !== null && typeof parsed.roomCode !== 'string') {
    return { ok: false, error: 'Invalid roomCode in save file.' };
  }
  if (!validateLobbyStateShape(parsed.lobby)) {
    return { ok: false, error: 'Corrupted or incomplete lobby metadata in save file.' };
  }
  if (!validateGameStateShape(parsed.state)) {
    return { ok: false, error: 'Corrupted or incomplete Elder Seals game state in save file.' };
  }
  if (!Array.isArray(parsed.eventHistory)) {
    return { ok: false, error: 'Missing event history array in save file.' };
  }
  if (typeof parsed.checksum !== 'string') {
    return { ok: false, error: 'Missing state checksum in save file.' };
  }
  const expectedChecksum = computeStateChecksum(parsed.state, parsed.stateSeq);
  if (parsed.checksum !== expectedChecksum) {
    return {
      ok: false,
      error: 'Save file integrity checksum mismatch (file was altered or truncated).',
    };
  }
  const rawBundle = parsed as unknown as SavedGameBundle;
  const normalizedState = normalizeGameState(rawBundle.state);
  const persistentRoomCode = resolvePersistentRoomCode(
    [rawBundle.roomCode, rawBundle.lobby.roomCode],
    rawBundle.lobby.gameId ?? normalizedState.seed,
  );
  const roomChanged =
    rawBundle.roomCode !== persistentRoomCode || rawBundle.lobby.roomCode !== persistentRoomCode;
  const stateChanged = normalizedState !== rawBundle.state;
  const normalizedBundle: SavedGameBundle =
    !roomChanged && !stateChanged
      ? rawBundle
      : {
          ...rawBundle,
          roomCode: persistentRoomCode,
          lobby: roomChanged
            ? {
                ...rawBundle.lobby,
                roomCode: persistentRoomCode,
              }
            : rawBundle.lobby,
          state: normalizedState,
          checksum: stateChanged
            ? computeStateChecksum(normalizedState, rawBundle.stateSeq)
            : rawBundle.checksum,
        };
  return {
    ok: true,
    bundle: normalizedBundle,
  };
}
