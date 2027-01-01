/**
 * Host-Authoritative room, seat, GM override, and hidden-information game state
 * controller for Isles of Casco.
 *
 * Pure and transport-agnostic: drives Solo, Local Pass-and-Play, PeerJS WebRTC
 * hosts, and deterministic in-memory mock transports identically.
 *
 * SECURITY INVARIANT:
 * - Retains the sole unredacted `CatanGameState` (`devDeck`, `rngState`, all
 *   seats' exact `resources` and `unplayedDevCards`) in host memory.
 * - EVERY outgoing `WELCOME` and `STATE_UPDATE` is built per-recipient via
 *   `buildWelcomeForPlayer(playerId)` / `buildStateUpdateForPlayer(playerId)`,
 *   guaranteeing 0-byte hidden-hand / hidden-VP / devDeck / rngState leakage
 *   to opponents and spectators.
 * - Carries an authenticated host-key-encrypted recovery envelope for lossless
 *   host failover without exposing plaintext hidden state to any peer.
 */

import { verifyGmHashProof } from '../../auth/wardGate';
import { DEFAULT_PLAYER_COLORS, VICTORY_POINTS_TO_WIN } from '../engine/catalog';
import type {
  BoardLayout,
  CatanAction,
  CatanEvent,
  CatanGameState,
  CatanSetupConfig,
  PlayerColorId,
  PlayerCount,
  PlayerIndex,
} from '../engine/types';
import { getCatanActionActorSeat, type CatanEngineAdapter } from './engineAdapter';
import {
  decryptRecoveryPayload,
  encryptRecoveryPayload,
  generateRecoveryKey,
  type EncryptedRecoveryEnvelope,
} from './recoveryCrypto';
import {
  generateCsprngSeed,
  reconstructFullStateFromRedacted,
  redactEventsForViewer,
  redactGameStateForViewer,
  stripViewerMetadata,
  type CatanViewerState,
} from './redaction';
import { normalizeCatanRoomCode } from './roomCodes';
import {
  CATAN_PROTOCOL_VERSION,
  createCatanSavedGameBundle,
  validateCatanGameStateShape,
  type CatanActionLogEntry,
  type CatanActionRejectedMessage,
  type CatanActionRejectionCode,
  type CatanActionRequestMessage,
  type CatanClaimSeatRequestMessage,
  type CatanErrorNoticeMessage,
  type CatanGameMode,
  type CatanGmCommandRequestMessage,
  type CatanHostMigrationNoticeMessage,
  type CatanHostSeatControlRequestMessage,
  type CatanJoinRequestMessage,
  type CatanLobbyPlayer,
  type CatanLobbyState,
  type CatanLobbyStateMessage,
  type CatanLobbyUpdateRequestMessage,
  type CatanParticipantRole,
  type CatanPeerQuality,
  type CatanPingMessage,
  type CatanPongMessage,
  type CatanProxySeatRequestMessage,
  type CatanResyncRequestMessage,
  type CatanSavedGameBundle,
  type CatanSetRoleRequestMessage,
  type CatanSpectatorPeer,
  type CatanStateUpdateMessage,
  type CatanStepAwayRequestMessage,
  type CatanUndoRequestMessage,
  type CatanUndoStatus,
  type CatanWelcomeMessage,
} from './protocol';

export const CATAN_MAX_SEATED_PLAYERS = 4;
export const CATAN_RECENT_REQUEST_ID_RING_SIZE = 64;
export const CATAN_UNDO_BLOCKED_AFTER_REVEAL =
  'Locked after dice roll, steal, card draw, Monopoly, or trade';
export const CATAN_UNDO_BLOCKED_EMPTY = 'Nothing to undo this turn';
export const CATAN_UNDO_BLOCKED_DISABLED = 'Undo disabled in room settings';
export const CATAN_SPECTATOR_ACTION_DENIED = 'Spectators cannot perform game actions';

const HIDDEN_OR_RNG_EVENT_TYPES = new Set<CatanEvent['type']>([
  'dice_rolled',
  'robber_moved',
  'robber_stole',
  'dev_card_bought',
  'harbor_monopoly_resolved',
  'trade_proposed',
  'trade_responded',
  'trade_completed',
  'trade_cancelled',
  'resource_discarded',
  'victory',
]);

interface CatanUndoCheckpoint {
  readonly state: CatanGameState;
  readonly eventsCount: number;
  readonly actionLogCount: number;
  readonly actedSeat: PlayerIndex;
  readonly actedByPlayerId: string;
}

export interface CatanLocalSeatDraft {
  readonly name: string;
  readonly color?: PlayerColorId;
  readonly isBot?: boolean;
}

export interface CatanAuthoritativeUpdate {
  readonly gameId: string | null;
  readonly stateSeq: number;
  readonly state: CatanGameState;
  readonly events: readonly CatanEvent[];
  readonly appliedAction?: CatanAction;
  readonly undoApplied?: boolean;
  readonly undoStatus: CatanUndoStatus;
  readonly lastRequestId?: string;
  readonly actedByPlayerId?: string;
  readonly encryptedRecovery: EncryptedRecoveryEnvelope | null;
}

export interface CatanHostAuthorityOptions {
  readonly roomCode: string;
  readonly mode: Extract<CatanGameMode, 'solo' | 'local' | 'online_host'>;
  readonly hostPlayerId: string;
  readonly hostName: string;
  readonly engine: CatanEngineAdapter;
  readonly targetPlayerCount?: PlayerCount;
  readonly boardLayout?: BoardLayout;
  readonly victoryPointsToWin?: number;
  readonly allowUndo?: boolean;
  readonly expectedGmHash?: string;
  readonly recoveryKey?: string;
  readonly now?: () => number;
}

export type CatanJoinHandlingResult =
  | {
      readonly ok: true;
      readonly welcome: CatanWelcomeMessage;
      readonly broadcastLobby: CatanLobbyStateMessage;
    }
  | {
      readonly ok: false;
      readonly error: CatanErrorNoticeMessage;
    };

export type CatanSetRoleHandlingResult =
  | {
      readonly ok: true;
      readonly role: CatanParticipantRole;
      readonly broadcastLobby: CatanLobbyStateMessage;
    }
  | {
      readonly ok: false;
      readonly error: CatanErrorNoticeMessage;
    };

export type CatanSeatMutationResult =
  | {
      readonly ok: true;
      readonly broadcastLobby: CatanLobbyStateMessage;
      /** True when in-game visibility boundaries changed (peers need refreshed redacted state). */
      readonly refreshProjections: boolean;
    }
  | {
      readonly ok: false;
      readonly error: CatanErrorNoticeMessage;
    };

export type CatanGmCommandResult =
  | {
      readonly ok: true;
      readonly broadcastLobby: CatanLobbyStateMessage;
      readonly refreshProjections: boolean;
      readonly hostMigrationNotice?: CatanHostMigrationNoticeMessage;
    }
  | {
      readonly ok: false;
      readonly error: CatanErrorNoticeMessage;
    };

export type CatanStartGameResult =
  | {
      readonly ok: true;
      readonly lobbyMessage: CatanLobbyStateMessage;
      readonly update: CatanAuthoritativeUpdate;
    }
  | {
      readonly ok: false;
      readonly reason: string;
    };

export type CatanActionHandlingResult =
  | {
      readonly ok: true;
      readonly update: CatanAuthoritativeUpdate;
      readonly duplicateAck?: boolean;
    }
  | {
      readonly ok: false;
      readonly rejected: CatanActionRejectedMessage;
    };

function generateAuthoritativeCatanGameId(nowMs: number): string {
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
  return `ic_${y}${m}${d}_${suffix}`;
}

function sanitizePlayerName(raw: string, fallback = 'Captain'): string {
  const cleaned = raw.trim().replace(/\s+/g, ' ').slice(0, 24);
  return cleaned.length > 0 ? cleaned : fallback;
}

function clampCatanPlayerCount(n: number): PlayerCount {
  if (n <= 2) return 2;
  if (n === 3) return 3;
  return 4;
}

function triggersHiddenInfoOrRng(action: CatanAction, events: readonly CatanEvent[]): boolean {
  if (
    action.type === 'roll_dice' ||
    action.type === 'buy_dev_card' ||
    action.type === 'steal_resource' ||
    action.type === 'move_robber' ||
    action.type === 'discard_resource' ||
    action.type === 'play_harbor_monopoly' ||
    action.type === 'propose_trade' ||
    action.type === 'accept_trade' ||
    action.type === 'decline_trade' ||
    action.type === 'counter_trade' ||
    action.type === 'confirm_trade' ||
    action.type === 'cancel_trade'
  ) {
    return true;
  }
  for (const ev of events) {
    if (HIDDEN_OR_RNG_EVENT_TYPES.has(ev.type)) {
      return true;
    }
  }
  return false;
}

export function isCatanSeatOpenForClaim(seat: CatanLobbyPlayer): boolean {
  return seat.connectionStatus !== 'connected' || seat.openForClaim === true;
}

export function isCatanSeatBotControlled(
  lobby: CatanLobbyState | null,
  seatIndex: PlayerIndex | null | undefined,
): boolean {
  if (!lobby || seatIndex === null || seatIndex === undefined) {
    return false;
  }
  const seat = lobby.players.find((p) => p.seatIndex === seatIndex);
  return Boolean(seat?.isBot);
}

/**
 * Competitive hidden-information seat authorization for Isles of Casco:
 * 1. Authenticated GM with `gmControlAll` enabled -> authorized for all active seats.
 * 2. Bot seats -> `false` for normal human UI turns (Bots act via Host Bot loop).
 * 3. Solo/Local non-bot seats -> `true`.
 * 4. Active seat owner (connected and not stepped away / open for claim) -> `true`.
 * 5. Explicit proxy (`seat.proxyByPlayerId === playerId`) -> `true`.
 *
 * NOTE: Unlike cooperative Elder Seals, the Host does NOT silently auto-proxy
 * disconnected opponents so no player can peek into a temporarily offline rival's
 * hidden hand without explicit proxy or GM override!
 */
export function canPlayerControlCatanSeat(
  lobby: CatanLobbyState,
  playerId: string,
  seatIndex: PlayerIndex,
): boolean {
  const seat = lobby.players.find((p) => p.seatIndex === seatIndex);
  if (lobby.gmControlAllPlayerIds?.includes(playerId)) {
    return Boolean(seat);
  }
  if (seat?.isBot) {
    return false;
  }
  if (lobby.mode === 'solo' || lobby.mode === 'local') {
    return true;
  }
  if (!seat) {
    return false;
  }
  if (
    seat.playerId === playerId &&
    seat.openForClaim !== true &&
    seat.connectionStatus !== 'offline'
  ) {
    return true;
  }
  if (seat.proxyByPlayerId === playerId) {
    return true;
  }
  return false;
}

/**
 * Determines the exact set of seats whose private hands & unplayed Dev cards
 * `playerId` is permitted to see in redacted projections.
 * - Online Spectator (not proxying any seat, not GM control-all): `[]` (ZERO hands!)
 * - Online Player: `[ownSeat, ...explicitlyProxiedSeats]`
 * - Authenticated GM with `gmControlAll`: all active seats `[0..N-1]`
 * - Solo vs Bots: ONLY human (non-bot) seats (never peeks at bot hands!)
 * - Watch Bots (all seats are bots): `[]` (fair counts-only spectator view)
 */
export function getAuthorizedViewerSeatsForCatanPlayer(
  lobby: CatanLobbyState,
  playerId: string,
  playerCount: number,
): readonly PlayerIndex[] {
  const allSeats: PlayerIndex[] = [];
  for (let i = 0; i < playerCount; i += 1) {
    allSeats.push(i as PlayerIndex);
  }

  if (lobby.gmControlAllPlayerIds?.includes(playerId)) {
    return allSeats;
  }

  if (lobby.mode === 'solo' || lobby.mode === 'local') {
    const humanSeats: PlayerIndex[] = [];
    for (const seat of lobby.players) {
      if (seat.seatIndex !== null && !seat.isBot) {
        humanSeats.push(seat.seatIndex);
      }
    }
    return humanSeats;
  }

  const allowed: PlayerIndex[] = [];
  for (const seat of lobby.players) {
    if (seat.seatIndex === null) continue;
    const isOwner =
      seat.playerId === playerId &&
      seat.openForClaim !== true &&
      seat.connectionStatus !== 'offline';
    const isProxy = seat.proxyByPlayerId === playerId;
    if (isOwner || isProxy) {
      allowed.push(seat.seatIndex);
    }
  }
  return allowed;
}

export class CatanHostAuthority {
  private readonly engine: CatanEngineAdapter;
  private readonly expectedGmHash?: string;
  private readonly now: () => number;
  private recoveryKey: string;
  private lobby: CatanLobbyState;
  private stateSeq = 0;
  private state: CatanGameState | null = null;
  private gameId: string | null = null;
  private eventHistory: CatanEvent[] = [];
  private actionLog: CatanActionLogEntry[] = [];
  private localSeats: CatanLocalSeatDraft[] = [];
  private undoStack: CatanUndoCheckpoint[] = [];
  private undoLockedReasonForTurn: string | null = null;
  private recentRequestIds: string[] = [];
  private recentRequestIdSet = new Set<string>();
  private botCounter = 0;

  constructor(options: CatanHostAuthorityOptions) {
    this.engine = options.engine;
    this.expectedGmHash = options.expectedGmHash;
    this.now = options.now ?? (() => Date.now());
    this.recoveryKey = options.recoveryKey ?? generateRecoveryKey();

    const timestamp = this.now();
    const hostName = sanitizePlayerName(options.hostName, 'Host');
    const targetCount = options.targetPlayerCount ?? 4;

    const hostPlayer: CatanLobbyPlayer = {
      playerId: options.hostPlayerId,
      peerId: null,
      name: hostName,
      isHost: true,
      ready: true,
      seatIndex: 0,
      preferredColor: DEFAULT_PLAYER_COLORS[0]!,
      connectionStatus: 'connected',
      lastSeenAt: timestamp,
      latencyMs: 0,
    };

    this.lobby = {
      roomCode: normalizeCatanRoomCode(options.roomCode),
      hostPlayerId: options.hostPlayerId,
      mode: options.mode,
      phase: 'lobby',
      targetPlayerCount: targetCount,
      boardLayout: options.boardLayout ?? 'variable',
      victoryPointsToWin: options.victoryPointsToWin ?? VICTORY_POINTS_TO_WIN,
      seed: null,
      gameId: null,
      allowUndo: options.allowUndo ?? true,
      players: [hostPlayer],
      spectators: [],
      gmControlAllPlayerIds: [],
      updatedAt: timestamp,
    };

    if (options.mode === 'solo' || options.mode === 'local') {
      this.localSeats = Array.from({ length: targetCount }, (_, i) => ({
        name:
          options.mode === 'solo'
            ? i === 0
              ? hostName
              : `Harbor Bot ${i}`
            : i === 0
              ? hostName
              : `Captain ${i + 1}`,
        color: DEFAULT_PLAYER_COLORS[i]!,
        isBot: options.mode === 'solo' ? i > 0 : false,
      }));
    }
  }

  getLobby(): CatanLobbyState {
    return this.lobby;
  }

  getFullState(): CatanGameState | null {
    return this.state;
  }

  getStateSeq(): number {
    return this.stateSeq;
  }

  getGameId(): string | null {
    return this.gameId;
  }

  getRecoveryKey(): string {
    return this.recoveryKey;
  }

  getFullEventHistory(): readonly CatanEvent[] {
    return this.eventHistory;
  }

  getActionLog(): readonly CatanActionLogEntry[] {
    return this.actionLog;
  }

  getSpectators(): readonly CatanSpectatorPeer[] {
    return this.lobby.spectators ?? [];
  }

  isSpectator(playerId: string): boolean {
    return this.getSpectators().some((s) => s.playerId === playerId);
  }

  getParticipantRole(playerId: string): CatanParticipantRole | null {
    if (this.lobby.players.some((p) => p.playerId === playerId)) {
      return 'player';
    }
    if (this.isSpectator(playerId)) {
      return 'spectator';
    }
    return null;
  }

  getLocalSeats(): readonly CatanLocalSeatDraft[] {
    return this.localSeats;
  }

  getViewerSeatsForPlayer(playerId: string): readonly PlayerIndex[] {
    if (!this.state) return [];
    return getAuthorizedViewerSeatsForCatanPlayer(this.lobby, playerId, this.state.playerCount);
  }

  getProjectedStateForPlayer(playerId: string): CatanViewerState | null {
    if (!this.state) return null;
    const seats = this.getViewerSeatsForPlayer(playerId);
    return redactGameStateForViewer(this.state, seats);
  }

  getProjectedEventHistoryForPlayer(playerId: string): readonly CatanEvent[] {
    const seats = this.getViewerSeatsForPlayer(playerId);
    const revealSeed = this.state?.outcome.status === 'won';
    return redactEventsForViewer(this.eventHistory, seats, { revealSeed });
  }

  getUndoStatus(): CatanUndoStatus {
    if (this.lobby.allowUndo === false) {
      return { canUndo: false, undoBlockedReason: CATAN_UNDO_BLOCKED_DISABLED, depth: 0 };
    }
    if (!this.state || this.lobby.phase !== 'in_game' || this.state.outcome.status !== 'ongoing') {
      return { canUndo: false, undoBlockedReason: CATAN_UNDO_BLOCKED_EMPTY, depth: 0 };
    }
    if (this.undoStack.length > 0) {
      return { canUndo: true, undoBlockedReason: null, depth: this.undoStack.length };
    }
    if (this.undoLockedReasonForTurn !== null) {
      return { canUndo: false, undoBlockedReason: this.undoLockedReasonForTurn, depth: 0 };
    }
    return { canUndo: false, undoBlockedReason: CATAN_UNDO_BLOCKED_EMPTY, depth: 0 };
  }

  private touchLobby(patch: Partial<CatanLobbyState>): CatanLobbyState {
    this.lobby = {
      ...this.lobby,
      ...patch,
      updatedAt: this.now(),
    };
    return this.lobby;
  }

  private recordHandledRequestId(requestId: string): void {
    if (!requestId || this.recentRequestIdSet.has(requestId)) return;
    this.recentRequestIdSet.add(requestId);
    this.recentRequestIds.push(requestId);
    if (this.recentRequestIds.length > CATAN_RECENT_REQUEST_ID_RING_SIZE) {
      const evicted = this.recentRequestIds.shift();
      if (evicted !== undefined) {
        this.recentRequestIdSet.delete(evicted);
      }
    }
  }

  private buildEncryptedRecovery(): EncryptedRecoveryEnvelope | null {
    if (!this.state) return null;
    const bundle = this.exportFullBundle();
    if (!bundle) return null;
    return encryptRecoveryPayload(JSON.stringify(bundle), this.recoveryKey);
  }

  exportFullBundle(): CatanSavedGameBundle | null {
    if (!this.state) return null;
    return createCatanSavedGameBundle({
      visibility: 'full',
      roomCode: this.lobby.roomCode,
      stateSeq: this.stateSeq,
      lobby: this.lobby,
      state: this.state,
      eventHistory: this.eventHistory,
      savedAt: this.now(),
    });
  }

  /**
   * Returns a safe client-facing `CatanLobbyState` with `seed` redacted to `null`
   * until the match finishes (`outcome.status === 'won'`), preventing any peer
   * from reconstructing the 25-card Dev deck or future Mulberry32 dice rolls.
   */
  getPublicLobby(): CatanLobbyState {
    if (this.state?.outcome.status === 'won') {
      return this.lobby;
    }
    return this.lobby.seed === null ? this.lobby : { ...this.lobby, seed: null };
  }

  buildLobbyMessage(): CatanLobbyStateMessage {
    return {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'LOBBY_STATE',
      lobby: this.getPublicLobby(),
    };
  }

  /**
   * Builds a strictly per-viewer redacted `WELCOME` message for `playerId`.
   */
  buildWelcomeForPlayer(
    playerId: string,
    role?: CatanParticipantRole,
  ): CatanWelcomeMessage {
    const resolvedRole: CatanParticipantRole =
      role ?? (this.isSpectator(playerId) ? 'spectator' : 'player');
    const viewerSeats = this.getViewerSeatsForPlayer(playerId);
    const revealSeed = this.state?.outcome.status === 'won';
    const projectedState = this.state
      ? redactGameStateForViewer(this.state, viewerSeats)
      : null;
    const projectedHistory = redactEventsForViewer(this.eventHistory, viewerSeats, { revealSeed });

    return {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'WELCOME',
      roomCode: this.lobby.roomCode,
      hostPlayerId: this.lobby.hostPlayerId,
      assignedPlayerId: playerId,
      role: resolvedRole,
      lobby: this.getPublicLobby(),
      gameId: this.gameId,
      stateSeq: this.stateSeq,
      state: projectedState,
      eventHistory: projectedHistory,
      encryptedRecovery: this.buildEncryptedRecovery(),
      undoStatus: this.getUndoStatus(),
    };
  }

  /**
   * Projects an authoritative state update strictly for `playerId`, ensuring
   * zero opponent hidden-hand, seed, or private-event leakage on the wire.
   */
  buildStateUpdateForPlayer(
    playerId: string,
    update: CatanAuthoritativeUpdate,
  ): CatanStateUpdateMessage {
    const viewerSeats = getAuthorizedViewerSeatsForCatanPlayer(
      this.lobby,
      playerId,
      update.state.playerCount,
    );
    const revealSeed = update.state.outcome.status === 'won';
    return {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'STATE_UPDATE',
      gameId: update.gameId,
      stateSeq: update.stateSeq,
      state: redactGameStateForViewer(update.state, viewerSeats),
      events: redactEventsForViewer(update.events, viewerSeats, { revealSeed }),
      encryptedRecovery: update.encryptedRecovery,
      appliedAction: update.appliedAction,
      undoApplied: update.undoApplied,
      eventHistoryLength: this.eventHistory.length,
      undoStatus: update.undoStatus,
      lastRequestId: update.lastRequestId,
      actedByPlayerId: update.actedByPlayerId,
    };
  }

  updateRoomCode(roomCode: string): CatanLobbyStateMessage {
    this.touchLobby({ roomCode: normalizeCatanRoomCode(roomCode) });
    return this.buildLobbyMessage();
  }

  private findFirstOpenLobbySeatIndex(): PlayerIndex | null {
    const taken = new Set<number>();
    for (const p of this.lobby.players) {
      if (p.seatIndex !== null) taken.add(p.seatIndex);
    }
    for (let i = 0; i < CATAN_MAX_SEATED_PLAYERS; i += 1) {
      if (!taken.has(i)) return i as PlayerIndex;
    }
    return null;
  }

  private findFirstOpenColor(): PlayerColorId {
    const taken = new Set<PlayerColorId>();
    for (const p of this.lobby.players) {
      if (p.preferredColor) taken.add(p.preferredColor);
    }
    for (const c of DEFAULT_PLAYER_COLORS) {
      if (!taken.has(c)) return c;
    }
    return DEFAULT_PLAYER_COLORS[0]!;
  }

  handleJoin(peerId: string, msg: CatanJoinRequestMessage): CatanJoinHandlingResult {
    const timestamp = this.now();
    const sanitizedName = sanitizePlayerName(msg.name, 'Captain');

    // 1. Existing seated player reconnecting
    const existingIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (existingIdx >= 0) {
      const existing = this.lobby.players[existingIdx]!;
      const updatedPlayer: CatanLobbyPlayer = {
        ...existing,
        peerId,
        name: sanitizedName,
        isBot: false,
        connectionStatus: 'connected',
        openForClaim: false,
        proxyByPlayerId: null,
        lastOwnerPlayerId: msg.playerId,
        lastSeenAt: timestamp,
      };
      const nextPlayers = [...this.lobby.players];
      nextPlayers[existingIdx] = updatedPlayer;
      this.touchLobby({ players: nextPlayers });

      if (this.lobby.phase === 'lobby' && msg.asSpectator === true) {
        const switched = this.handleSetRole({
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'SET_ROLE_REQUEST',
          playerId: msg.playerId,
          role: 'spectator',
        });
        if (switched.ok) {
          return {
            ok: true,
            welcome: this.buildWelcomeForPlayer(msg.playerId, 'spectator'),
            broadcastLobby: switched.broadcastLobby,
          };
        }
      }

      return {
        ok: true,
        welcome: this.buildWelcomeForPlayer(updatedPlayer.playerId, 'player'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    // 2. Existing spectator reconnecting
    const currentSpectators = this.getSpectators();
    const existingSpecIdx = currentSpectators.findIndex((s) => s.playerId === msg.playerId);
    if (existingSpecIdx >= 0) {
      const existingSpec = currentSpectators[existingSpecIdx]!;
      const updatedSpec: CatanSpectatorPeer = {
        ...existingSpec,
        peerId,
        name: sanitizedName,
        connected: true,
        lastSeenAt: timestamp,
      };
      const nextSpectators = [...currentSpectators];
      nextSpectators[existingSpecIdx] = updatedSpec;
      this.touchLobby({ spectators: nextSpectators });

      if (
        this.lobby.phase === 'lobby' &&
        msg.asSpectator === false &&
        this.lobby.players.length < CATAN_MAX_SEATED_PLAYERS
      ) {
        const switched = this.handleSetRole({
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'SET_ROLE_REQUEST',
          playerId: msg.playerId,
          role: 'player',
        });
        if (switched.ok) {
          return {
            ok: true,
            welcome: this.buildWelcomeForPlayer(msg.playerId, 'player'),
            broadcastLobby: switched.broadcastLobby,
          };
        }
      }

      return {
        ok: true,
        welcome: this.buildWelcomeForPlayer(updatedSpec.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    // 3. Mid-game join: reclaim open/disconnected seat if non-spectator, else admit as unlimited Spectator
    if (this.lobby.phase === 'in_game') {
      if (msg.asSpectator !== true) {
        const lowerName = sanitizedName.toLowerCase();
        let reclaimIdx = this.lobby.players.findIndex(
          (p) => isCatanSeatOpenForClaim(p) && p.lastOwnerPlayerId === msg.playerId,
        );
        if (reclaimIdx < 0) {
          reclaimIdx = this.lobby.players.findIndex(
            (p) => !p.isHost && isCatanSeatOpenForClaim(p) && p.name.toLowerCase() === lowerName,
          );
        }
        if (reclaimIdx < 0) {
          reclaimIdx = this.lobby.players.findIndex(
            (p) => !p.isHost && isCatanSeatOpenForClaim(p),
          );
        }
        if (reclaimIdx >= 0) {
          const seat = this.lobby.players[reclaimIdx]!;
          const rebound: CatanLobbyPlayer = {
            ...seat,
            playerId: msg.playerId,
            peerId,
            name: sanitizedName,
            isHost: msg.playerId === this.lobby.hostPlayerId,
            isBot: false,
            connectionStatus: 'connected',
            openForClaim: false,
            proxyByPlayerId: null,
            lastOwnerPlayerId: msg.playerId,
            lastSeenAt: timestamp,
          };
          const nextPlayers = [...this.lobby.players];
          nextPlayers[reclaimIdx] = rebound;
          this.touchLobby({
            players: nextPlayers,
            spectators: currentSpectators.filter((s) => s.playerId !== msg.playerId),
          });
          return {
            ok: true,
            welcome: this.buildWelcomeForPlayer(rebound.playerId, 'player'),
            broadcastLobby: this.buildLobbyMessage(),
          };
        }
      }

      const lateSpectator: CatanSpectatorPeer = {
        playerId: msg.playerId,
        peerId,
        name: sanitizedName,
        isHost: false,
        connected: true,
        connectedAt: timestamp,
        lastSeenAt: timestamp,
        latencyMs: null,
      };
      this.touchLobby({ spectators: [...currentSpectators, lateSpectator] });
      return {
        ok: true,
        welcome: this.buildWelcomeForPlayer(lateSpectator.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    // 4. Lobby phase: admit as Spectator if requested OR all 4 seats full (unlimited!)
    if (msg.asSpectator === true || this.lobby.players.length >= CATAN_MAX_SEATED_PLAYERS) {
      const spectator: CatanSpectatorPeer = {
        playerId: msg.playerId,
        peerId,
        name: sanitizedName,
        isHost: false,
        connected: true,
        connectedAt: timestamp,
        lastSeenAt: timestamp,
        latencyMs: null,
      };
      this.touchLobby({ spectators: [...currentSpectators, spectator] });
      return {
        ok: true,
        welcome: this.buildWelcomeForPlayer(spectator.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    const openSeat = this.findFirstOpenLobbySeatIndex();
    const color =
      msg.preferredColor && !this.lobby.players.some((p) => p.preferredColor === msg.preferredColor)
        ? msg.preferredColor
        : this.findFirstOpenColor();

    const joined: CatanLobbyPlayer = {
      playerId: msg.playerId,
      peerId,
      name: sanitizedName,
      isHost: false,
      ready: false,
      seatIndex: openSeat,
      preferredColor: color,
      connectionStatus: 'connected',
      lastSeenAt: timestamp,
      latencyMs: null,
    };

    const nextPlayers = [...this.lobby.players, joined];
    const nextTargetCount = clampCatanPlayerCount(
      Math.max(this.lobby.targetPlayerCount, nextPlayers.length),
    );
    this.touchLobby({
      players: nextPlayers,
      targetPlayerCount: nextTargetCount,
    });

    return {
      ok: true,
      welcome: this.buildWelcomeForPlayer(joined.playerId, 'player'),
      broadcastLobby: this.buildLobbyMessage(),
    };
  }

  handleSetRole(msg: CatanSetRoleRequestMessage): CatanSetRoleHandlingResult {
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'cannot_change_role_in_game',
          message: 'Roles cannot be switched once the voyage is underway; use Step Away or Claim Seat.',
        },
      };
    }

    const timestamp = this.now();
    const currentSpectators = this.getSpectators();
    const playerIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    const specIdx = currentSpectators.findIndex((s) => s.playerId === msg.playerId);

    if (msg.role === 'spectator') {
      if (specIdx >= 0) {
        return { ok: true, role: 'spectator', broadcastLobby: this.buildLobbyMessage() };
      }
      if (playerIdx < 0) {
        return {
          ok: false,
          error: {
            protocolVersion: CATAN_PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'unknown_participant',
            message: 'Participant not found in this room.',
          },
        };
      }
      const player = this.lobby.players[playerIdx]!;
      const remainingPlayers = this.lobby.players.filter((p) => p.playerId !== msg.playerId);
      const moved: CatanSpectatorPeer = {
        playerId: player.playerId,
        peerId: player.peerId,
        name: player.name,
        isHost: player.isHost,
        connected: player.connectionStatus !== 'offline',
        connectedAt: timestamp,
        lastSeenAt: timestamp,
        latencyMs: player.latencyMs,
      };
      this.touchLobby({
        players: remainingPlayers,
        spectators: [...currentSpectators, moved],
      });
      return { ok: true, role: 'spectator', broadcastLobby: this.buildLobbyMessage() };
    }

    // Switching to 'player'
    if (playerIdx >= 0) {
      return { ok: true, role: 'player', broadcastLobby: this.buildLobbyMessage() };
    }
    if (specIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'unknown_participant',
          message: 'Participant not found in this room.',
        },
      };
    }
    if (this.lobby.players.length >= CATAN_MAX_SEATED_PLAYERS) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seats_full',
          message: 'All 4 player seats are full; stay as Spectator until a seat opens.',
        },
      };
    }

    const spec = currentSpectators[specIdx]!;
    const promoted: CatanLobbyPlayer = {
      playerId: spec.playerId,
      peerId: spec.peerId,
      name: spec.name,
      isHost: Boolean(spec.isHost) || spec.playerId === this.lobby.hostPlayerId,
      ready: Boolean(spec.isHost) || spec.playerId === this.lobby.hostPlayerId,
      seatIndex: this.findFirstOpenLobbySeatIndex(),
      preferredColor: this.findFirstOpenColor(),
      connectionStatus: spec.connected ? 'connected' : 'offline',
      lastSeenAt: timestamp,
      latencyMs: spec.latencyMs,
    };

    const nextPlayers = [...this.lobby.players, promoted];
    this.touchLobby({
      players: nextPlayers,
      spectators: currentSpectators.filter((s) => s.playerId !== msg.playerId),
      targetPlayerCount: clampCatanPlayerCount(
        Math.max(this.lobby.targetPlayerCount, nextPlayers.length),
      ),
    });
    return { ok: true, role: 'player', broadcastLobby: this.buildLobbyMessage() };
  }

  handleLobbyUpdate(msg: CatanLobbyUpdateRequestMessage): CatanLobbyStateMessage | null {
    const idx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (idx < 0) {
      const specs = this.getSpectators();
      const sIdx = specs.findIndex((s) => s.playerId === msg.playerId);
      if (sIdx < 0 || msg.name === undefined) return null;
      const nextSpecs = [...specs];
      nextSpecs[sIdx] = {
        ...nextSpecs[sIdx]!,
        name: sanitizePlayerName(msg.name, nextSpecs[sIdx]!.name),
        lastSeenAt: this.now(),
      };
      this.touchLobby({ spectators: nextSpecs });
      return this.buildLobbyMessage();
    }

    const current = this.lobby.players[idx]!;
    let nextColor = current.preferredColor;
    if (msg.preferredColor !== undefined && this.lobby.phase === 'lobby') {
      if (
        msg.preferredColor === null ||
        !this.lobby.players.some(
          (p) => p.playerId !== msg.playerId && p.preferredColor === msg.preferredColor,
        )
      ) {
        nextColor = msg.preferredColor;
      }
    }

    const updated: CatanLobbyPlayer = {
      ...current,
      name: msg.name !== undefined ? sanitizePlayerName(msg.name, current.name) : current.name,
      ready: msg.ready !== undefined && this.lobby.phase === 'lobby' ? msg.ready : current.ready,
      preferredColor: nextColor,
      lastSeenAt: this.now(),
    };
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = updated;
    this.touchLobby({ players: nextPlayers });
    return this.buildLobbyMessage();
  }

  updateSettings(
    actorPlayerId: string,
    patch: {
      readonly targetPlayerCount?: PlayerCount;
      readonly boardLayout?: BoardLayout;
      readonly victoryPointsToWin?: number;
      readonly seed?: number | null;
      readonly allowUndo?: boolean;
    },
  ): CatanLobbyStateMessage | null {
    if (actorPlayerId !== this.lobby.hostPlayerId) return null;
    const nextCount =
      patch.targetPlayerCount !== undefined && this.lobby.phase === 'lobby'
        ? clampCatanPlayerCount(patch.targetPlayerCount)
        : this.lobby.targetPlayerCount;
    const nextBoardLayout =
      patch.boardLayout !== undefined && this.lobby.phase === 'lobby'
        ? patch.boardLayout
        : this.lobby.boardLayout;
    const nextVp =
      patch.victoryPointsToWin !== undefined && this.lobby.phase === 'lobby'
        ? Math.max(4, Math.min(20, Math.floor(patch.victoryPointsToWin)))
        : this.lobby.victoryPointsToWin;

    if (
      (this.lobby.mode === 'solo' || this.lobby.mode === 'local') &&
      this.lobby.phase === 'lobby' &&
      nextCount !== this.localSeats.length
    ) {
      const hostName = this.lobby.players[0]?.name ?? 'Captain';
      const nextLocal: CatanLocalSeatDraft[] = [];
      for (let i = 0; i < nextCount; i += 1) {
        const prev = this.localSeats[i];
        nextLocal.push(
          prev ?? {
            name: this.lobby.mode === 'solo' ? `Harbor Bot ${i}` : `Captain ${i + 1}`,
            color: DEFAULT_PLAYER_COLORS[i]!,
            isBot: this.lobby.mode === 'solo' ? i > 0 : false,
          },
        );
      }
      if (nextLocal[0] && this.lobby.mode === 'solo' && !nextLocal[0].isBot) {
        nextLocal[0] = { ...nextLocal[0], name: hostName };
      }
      this.localSeats = nextLocal;
    }

    this.touchLobby({
      targetPlayerCount: nextCount,
      boardLayout: nextBoardLayout,
      victoryPointsToWin: nextVp,
      seed: patch.seed !== undefined ? patch.seed : this.lobby.seed,
      allowUndo: patch.allowUndo !== undefined ? patch.allowUndo : this.lobby.allowUndo,
    });
    return this.buildLobbyMessage();
  }

  setLocalSeats(seats: readonly CatanLocalSeatDraft[]): CatanLobbyStateMessage | null {
    if (this.lobby.mode !== 'solo' && this.lobby.mode !== 'local') return null;
    if (this.lobby.phase !== 'lobby') return null;
    const count = clampCatanPlayerCount(seats.length);
    this.localSeats = seats.slice(0, count).map((seat, i) => ({
      name: sanitizePlayerName(seat.name, seat.isBot ? `Harbor Bot ${i + 1}` : `Captain ${i + 1}`),
      color: seat.color ?? DEFAULT_PLAYER_COLORS[i]!,
      isBot: Boolean(seat.isBot),
    }));
    this.touchLobby({ targetPlayerCount: count });
    return this.buildLobbyMessage();
  }

  addBotSeat(actorPlayerId: string, preferredColor?: PlayerColorId | null): CatanSeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the Host can add AI Bot seats.',
        },
      };
    }
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_lobby',
          message: 'Use mid-game seat controls to assign a Bot to an existing seat.',
        },
      };
    }
    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      const idx = this.localSeats.findIndex((s) => !s.isBot && s !== this.localSeats[0]);
      if (idx >= 0) {
        const next = [...this.localSeats];
        next[idx] = { ...next[idx]!, isBot: true, name: `Harbor Bot ${idx + 1}` };
        this.localSeats = next;
        this.touchLobby({ targetPlayerCount: clampCatanPlayerCount(next.length) });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
      }
      if (this.localSeats.length < CATAN_MAX_SEATED_PLAYERS) {
        const nextIdx = this.localSeats.length;
        this.localSeats = [
          ...this.localSeats,
          {
            name: `Harbor Bot ${nextIdx + 1}`,
            color: preferredColor ?? DEFAULT_PLAYER_COLORS[nextIdx]!,
            isBot: true,
          },
        ];
        this.touchLobby({ targetPlayerCount: clampCatanPlayerCount(this.localSeats.length) });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
      }
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seats_full',
          message: 'All 4 seats are already assigned.',
        },
      };
    }

    if (this.lobby.players.length >= CATAN_MAX_SEATED_PLAYERS) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seats_full',
          message: 'All 4 player seats are full.',
        },
      };
    }

    this.botCounter += 1;
    const seatIndex = this.findFirstOpenLobbySeatIndex();
    const color =
      preferredColor && !this.lobby.players.some((p) => p.preferredColor === preferredColor)
        ? preferredColor
        : this.findFirstOpenColor();
    const botPlayer: CatanLobbyPlayer = {
      playerId: `bot_ic_${this.botCounter}`,
      peerId: null,
      name: `Harbor Bot ${this.botCounter}`,
      isHost: false,
      ready: true,
      seatIndex,
      preferredColor: color,
      connectionStatus: 'connected',
      lastSeenAt: this.now(),
      latencyMs: 0,
      isBot: true,
    };
    const nextPlayers = [...this.lobby.players, botPlayer];
    this.touchLobby({
      players: nextPlayers,
      targetPlayerCount: clampCatanPlayerCount(
        Math.max(this.lobby.targetPlayerCount, nextPlayers.length),
      ),
    });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
  }

  removeBotSeat(actorPlayerId: string, botPlayerId: string): CatanSeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the Host can remove AI Bot seats.',
        },
      };
    }
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_lobby',
          message: 'Cannot remove seats mid-game; release Bot control instead.',
        },
      };
    }
    const target = this.lobby.players.find((p) => p.playerId === botPlayerId && p.isBot);
    if (!target) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'bot_not_found',
          message: 'Bot seat not found.',
        },
      };
    }
    const remaining = this.lobby.players.filter((p) => p.playerId !== botPlayerId);
    this.touchLobby({ players: remaining });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
  }

  setSeatBot(
    actorPlayerId: string,
    seatIndexOrPlayerId: number | string,
    isBot: boolean,
  ): CatanSeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the Host can toggle Bot control.',
        },
      };
    }
    if (
      (this.lobby.mode === 'solo' || this.lobby.mode === 'local') &&
      this.lobby.phase === 'lobby' &&
      typeof seatIndexOrPlayerId === 'number'
    ) {
      if (seatIndexOrPlayerId < 0 || seatIndexOrPlayerId >= this.localSeats.length) {
        return {
          ok: false,
          error: {
            protocolVersion: CATAN_PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'invalid_seat',
            message: 'Seat index out of range.',
          },
        };
      }
      const next = [...this.localSeats];
      const cur = next[seatIndexOrPlayerId]!;
      next[seatIndexOrPlayerId] = {
        ...cur,
        isBot,
        name: isBot
          ? cur.name.includes('Bot')
            ? cur.name
            : `Harbor Bot ${seatIndexOrPlayerId + 1}`
          : cur.name.startsWith('Harbor Bot')
            ? `Captain ${seatIndexOrPlayerId + 1}`
            : cur.name,
      };
      this.localSeats = next;
      return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
    }

    const idx =
      typeof seatIndexOrPlayerId === 'number'
        ? this.lobby.players.findIndex((p) => p.seatIndex === seatIndexOrPlayerId)
        : this.lobby.players.findIndex((p) => p.playerId === seatIndexOrPlayerId);
    if (idx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'invalid_seat',
          message: 'Seat not found.',
        },
      };
    }
    const target = this.lobby.players[idx]!;
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = {
      ...target,
      isBot,
      openForClaim: isBot ? false : target.openForClaim,
      proxyByPlayerId: isBot ? null : target.proxyByPlayerId,
    };
    this.touchLobby({ players: nextPlayers });
    return {
      ok: true,
      broadcastLobby: this.buildLobbyMessage(),
      refreshProjections: this.lobby.phase === 'in_game',
    };
  }

  // -------------------------------------------------------------------------
  // Mid-Game Seat Handoff, Step-Away, Proxy & Host Seat Controls
  // -------------------------------------------------------------------------

  handleStepAway(msg: CatanStepAwayRequestMessage): CatanSeatMutationResult {
    if (this.lobby.phase !== 'in_game') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Step Away is only available during an active match.',
        },
      };
    }
    const seatIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (seatIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_seated',
          message: 'Only a seated player can step away.',
        },
      };
    }
    const timestamp = this.now();
    const seat = this.lobby.players[seatIdx]!;
    const seatNum = seat.seatIndex ?? (seatIdx as PlayerIndex);

    const vacantSeat: CatanLobbyPlayer = {
      ...seat,
      playerId: `vacant_seat_${seatNum}`,
      peerId: null,
      isHost: false,
      isBot: false,
      connectionStatus: 'offline',
      openForClaim: true,
      proxyByPlayerId: null,
      lastOwnerPlayerId: msg.playerId,
      lastSeenAt: timestamp,
    };

    const nextPlayers = [...this.lobby.players];
    nextPlayers[seatIdx] = vacantSeat;

    const specs = this.getSpectators().filter((s) => s.playerId !== msg.playerId);
    const movedSpec: CatanSpectatorPeer = {
      playerId: msg.playerId,
      peerId: seat.peerId,
      name: seat.name,
      isHost: msg.playerId === this.lobby.hostPlayerId,
      connected: true,
      connectedAt: timestamp,
      lastSeenAt: timestamp,
      latencyMs: seat.latencyMs,
    };

    this.touchLobby({
      players: nextPlayers,
      spectators: [...specs, movedSpec],
    });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
  }

  handleClaimSeat(msg: CatanClaimSeatRequestMessage): CatanSeatMutationResult {
    if (this.lobby.phase !== 'in_game') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Seats can only be claimed mid-game.',
        },
      };
    }
    const targetIdx = this.lobby.players.findIndex((p) => p.seatIndex === msg.seatIndex);
    if (targetIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: 'Requested seat does not exist.',
        },
      };
    }
    const target = this.lobby.players[targetIdx]!;
    if (!isCatanSeatOpenForClaim(target) && !target.isBot) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_occupied',
          message: 'That seat is already held by an active player.',
        },
      };
    }
    if (this.lobby.players.some((p) => p.playerId === msg.playerId)) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'already_seated',
          message: 'Step away from your current seat before claiming another.',
        },
      };
    }

    const specs = this.getSpectators();
    const spec = specs.find((s) => s.playerId === msg.playerId);
    const timestamp = this.now();
    const claimed: CatanLobbyPlayer = {
      ...target,
      playerId: msg.playerId,
      peerId: spec?.peerId ?? null,
      name: spec?.name ?? target.name,
      isHost: msg.playerId === this.lobby.hostPlayerId,
      isBot: false,
      connectionStatus: 'connected',
      openForClaim: false,
      proxyByPlayerId: null,
      lastOwnerPlayerId: msg.playerId,
      lastSeenAt: timestamp,
      latencyMs: spec?.latencyMs ?? null,
    };

    const nextPlayers = [...this.lobby.players];
    nextPlayers[targetIdx] = claimed;
    this.touchLobby({
      players: nextPlayers,
      spectators: specs.filter((s) => s.playerId !== msg.playerId),
    });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
  }

  handleProxySeat(msg: CatanProxySeatRequestMessage): CatanSeatMutationResult {
    if (this.lobby.phase !== 'in_game') {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Proxy control is only available during an active game.',
        },
      };
    }
    const idx = this.lobby.players.findIndex((p) => p.seatIndex === msg.seatIndex);
    if (idx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: 'Seat not found.',
        },
      };
    }
    const seat = this.lobby.players[idx]!;
    if (msg.enable && !isCatanSeatOpenForClaim(seat)) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_active',
          message: 'You can only proxy a seat whose player stepped away or disconnected.',
        },
      };
    }
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = {
      ...seat,
      isBot: msg.enable ? false : seat.isBot,
      proxyByPlayerId: msg.enable
        ? msg.playerId
        : seat.proxyByPlayerId === msg.playerId
          ? null
          : seat.proxyByPlayerId,
    };
    this.touchLobby({ players: nextPlayers });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
  }

  handleHostSeatControl(msg: CatanHostSeatControlRequestMessage): CatanSeatMutationResult {
    if (msg.playerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the Host may manage other players’ seats.',
        },
      };
    }
    const idx = this.lobby.players.findIndex((p) => p.seatIndex === msg.seatIndex);
    if (idx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: 'Seat not found.',
        },
      };
    }
    const seat = this.lobby.players[idx]!;
    const timestamp = this.now();

    if (msg.mode === 'toggle_proxy') {
      const enabling = seat.proxyByPlayerId !== msg.playerId;
      return this.handleProxySeat({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'PROXY_SEAT_REQUEST',
        playerId: msg.playerId,
        seatIndex: msg.seatIndex,
        enable: enabling,
      });
    }

    if (msg.mode === 'assign_bot' || msg.mode === 'release_bot') {
      const isBot = msg.mode === 'assign_bot';
      const nextPlayers = [...this.lobby.players];
      nextPlayers[idx] = {
        ...seat,
        isBot,
        openForClaim: isBot ? false : seat.playerId.startsWith('vacant_') || seat.openForClaim,
        proxyByPlayerId: isBot ? null : seat.proxyByPlayerId,
        connectionStatus: isBot ? 'connected' : seat.connectionStatus,
      };
      this.touchLobby({ players: nextPlayers });
      return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
    }

    // release_seat: move current occupant to Spectators and open seat for claim
    const prevPlayerId = seat.playerId;
    const isRealOccupant = !prevPlayerId.startsWith('vacant_') && !seat.isBot;
    const vacant: CatanLobbyPlayer = {
      ...seat,
      playerId: `vacant_seat_${msg.seatIndex}`,
      peerId: null,
      isHost: false,
      isBot: false,
      connectionStatus: 'offline',
      openForClaim: true,
      proxyByPlayerId: null,
      lastOwnerPlayerId: isRealOccupant ? prevPlayerId : seat.lastOwnerPlayerId,
      lastSeenAt: timestamp,
    };
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = vacant;

    let nextSpecs = [...this.getSpectators()];
    if (isRealOccupant && !nextSpecs.some((s) => s.playerId === prevPlayerId)) {
      nextSpecs.push({
        playerId: prevPlayerId,
        peerId: seat.peerId,
        name: seat.name,
        isHost: prevPlayerId === this.lobby.hostPlayerId,
        connected: seat.connectionStatus !== 'offline',
        connectedAt: timestamp,
        lastSeenAt: timestamp,
        latencyMs: seat.latencyMs,
      });
    }

    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
  }

  // -------------------------------------------------------------------------
  // Hashed GM Global Override Console (SHA-256 hash proof ONLY)
  // -------------------------------------------------------------------------

  handleGmCommand(msg: CatanGmCommandRequestMessage): CatanGmCommandResult {
    if (!verifyGmHashProof(msg.gmHashProof, this.expectedGmHash)) {
      return {
        ok: false,
        error: {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'gm_unauthorized',
          message: 'Game Master passphrase verification failed.',
        },
      };
    }

    const cmd = msg.command;
    const timestamp = this.now();

    switch (cmd.kind) {
      case 'swap_seats': {
        const idxA = this.lobby.players.findIndex((p) => p.seatIndex === cmd.seatA);
        const idxB = this.lobby.players.findIndex((p) => p.seatIndex === cmd.seatB);
        if (idxA < 0 || idxB < 0 || idxA === idxB) {
          return {
            ok: false,
            error: {
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'gm_invalid_swap',
              message: 'Both seats must exist and be distinct to swap.',
            },
          };
        }
        const a = this.lobby.players[idxA]!;
        const b = this.lobby.players[idxB]!;
        const nextPlayers = [...this.lobby.players];
        nextPlayers[idxA] = { ...a, seatIndex: cmd.seatB };
        nextPlayers[idxB] = { ...b, seatIndex: cmd.seatA };
        this.touchLobby({ players: nextPlayers });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
      }

      case 'assign_spectator_to_seat': {
        const spec = this.getSpectators().find((s) => s.playerId === cmd.spectatorPlayerId);
        const seatIdx = this.lobby.players.findIndex((p) => p.seatIndex === cmd.seatIndex);
        if (!spec || seatIdx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'gm_assign_failed',
              message: 'Spectator or target seat not found.',
            },
          };
        }
        const prev = this.lobby.players[seatIdx]!;
        let nextSpecs = this.getSpectators().filter((s) => s.playerId !== spec.playerId);
        if (!prev.playerId.startsWith('vacant_') && !prev.isBot && prev.playerId !== spec.playerId) {
          nextSpecs = [
            ...nextSpecs,
            {
              playerId: prev.playerId,
              peerId: prev.peerId,
              name: prev.name,
              isHost: prev.playerId === this.lobby.hostPlayerId,
              connected: prev.connectionStatus !== 'offline',
              connectedAt: timestamp,
              lastSeenAt: timestamp,
              latencyMs: prev.latencyMs,
            },
          ];
        }
        const nextPlayers = [...this.lobby.players];
        nextPlayers[seatIdx] = {
          ...prev,
          playerId: spec.playerId,
          peerId: spec.peerId,
          name: spec.name,
          isHost: spec.playerId === this.lobby.hostPlayerId,
          isBot: false,
          connectionStatus: spec.connected ? 'connected' : 'offline',
          openForClaim: false,
          proxyByPlayerId: null,
          lastOwnerPlayerId: spec.playerId,
          lastSeenAt: timestamp,
          latencyMs: spec.latencyMs,
        };
        this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
      }

      case 'move_seat_to_spectator': {
        const res = this.handleHostSeatControl({
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'HOST_SEAT_CONTROL_REQUEST',
          playerId: this.lobby.hostPlayerId,
          seatIndex: cmd.seatIndex,
          mode: 'release_seat',
        });
        return res;
      }

      case 'set_seat_proxy': {
        const idx = this.lobby.players.findIndex((p) => p.seatIndex === cmd.seatIndex);
        if (idx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: 'Seat not found.',
            },
          };
        }
        const nextPlayers = [...this.lobby.players];
        nextPlayers[idx] = {
          ...nextPlayers[idx]!,
          isBot: cmd.proxyPlayerId !== null ? false : nextPlayers[idx]!.isBot,
          proxyByPlayerId: cmd.proxyPlayerId,
        };
        this.touchLobby({ players: nextPlayers });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
      }

      case 'set_seat_bot': {
        const res = this.handleHostSeatControl({
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'HOST_SEAT_CONTROL_REQUEST',
          playerId: this.lobby.hostPlayerId,
          seatIndex: cmd.seatIndex,
          mode: cmd.isBot ? 'assign_bot' : 'release_bot',
        });
        return res;
      }

      case 'set_gm_control_all': {
        const existing = new Set(this.lobby.gmControlAllPlayerIds ?? []);
        if (cmd.enabled) {
          existing.add(msg.playerId);
        } else {
          existing.delete(msg.playerId);
        }
        this.touchLobby({ gmControlAllPlayerIds: [...existing] });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: true };
      }

      case 'set_allow_undo': {
        this.touchLobby({ allowUndo: cmd.allowUndo });
        return { ok: true, broadcastLobby: this.buildLobbyMessage(), refreshProjections: false };
      }

      case 'announce_host_handoff': {
        const notice: CatanHostMigrationNoticeMessage = {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'HOST_MIGRATION_NOTICE',
          newRoomCode: normalizeCatanRoomCode(cmd.newRoomCode),
          newHostPlayerId: cmd.newHostPlayerId,
          stateSeq: this.stateSeq,
          recoveryKey: this.recoveryKey,
        };
        return {
          ok: true,
          broadcastLobby: this.buildLobbyMessage(),
          refreshProjections: false,
          hostMigrationNotice: notice,
        };
      }
    }
  }

  // -------------------------------------------------------------------------
  // Game Start, Action Execution & Rule-Safe Undo
  // -------------------------------------------------------------------------

  startGame(
    actorPlayerId: string,
    options?: { readonly seed?: number; readonly force?: boolean },
  ): CatanStartGameResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return { ok: false, reason: 'Only the Host may start the match.' };
    }

    const seed =
      options?.seed ??
      this.lobby.seed ??
      ((this.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0);

    let seatRoster: CatanLobbyPlayer[];
    let playerCount: PlayerCount;

    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      playerCount = clampCatanPlayerCount(this.localSeats.length || this.lobby.targetPlayerCount);
      const host = this.lobby.players[0]!;
      seatRoster = Array.from({ length: playerCount }, (_, i) => {
        const draft = this.localSeats[i];
        const isBot = Boolean(draft?.isBot);
        return {
          playerId: i === 0 && !isBot ? host.playerId : isBot ? `bot_local_${i}` : `local_seat_${i}`,
          peerId: null,
          name: sanitizePlayerName(
            draft?.name ?? (isBot ? `Harbor Bot ${i + 1}` : `Captain ${i + 1}`),
            `Captain ${i + 1}`,
          ),
          isHost: i === 0 && !isBot,
          ready: true,
          seatIndex: i as PlayerIndex,
          preferredColor: draft?.color ?? DEFAULT_PLAYER_COLORS[i]!,
          connectionStatus: 'connected',
          lastSeenAt: this.now(),
          latencyMs: 0,
          isBot,
        };
      });
    } else {
      const seated = this.lobby.players;
      if (seated.length < 2) {
        return { ok: false, reason: 'Need at least 2 players or bots (3-4 recommended) to start.' };
      }
      if (!options?.force && seated.some((p) => !p.isHost && !p.isBot && !p.ready)) {
        return { ok: false, reason: 'All seated players must mark Ready before starting.' };
      }
      playerCount = clampCatanPlayerCount(seated.length);
      seatRoster = seated.slice(0, playerCount).map((p, i) => ({
        ...p,
        seatIndex: i as PlayerIndex,
        preferredColor: p.preferredColor ?? DEFAULT_PLAYER_COLORS[i]!,
        openForClaim: false,
        proxyByPlayerId: null,
        lastOwnerPlayerId: p.isBot ? null : p.playerId,
      }));
    }

    const setup: CatanSetupConfig = {
      seed,
      playerCount,
      boardLayout: this.lobby.boardLayout,
      victoryPointsToWin: this.lobby.victoryPointsToWin,
      players: seatRoster.map((p, idx) => ({
        seatIndex: idx as PlayerIndex,
        displayName: p.name,
        color: p.preferredColor ?? DEFAULT_PLAYER_COLORS[idx]!,
      })),
    };

    const created = this.engine.createGame(setup);
    this.state = created.state;
    this.stateSeq = 1;
    this.gameId = generateAuthoritativeCatanGameId(this.now());
    this.eventHistory = [...created.events];
    this.actionLog = [];
    this.undoStack = [];
    this.undoLockedReasonForTurn = null;
    this.recentRequestIds = [];
    this.recentRequestIdSet.clear();

    this.touchLobby({
      phase: 'in_game',
      seed,
      gameId: this.gameId,
      targetPlayerCount: playerCount,
      players: seatRoster,
    });

    const update: CatanAuthoritativeUpdate = {
      gameId: this.gameId,
      stateSeq: this.stateSeq,
      state: this.state,
      events: created.events,
      undoStatus: this.getUndoStatus(),
      actedByPlayerId: actorPlayerId,
      encryptedRecovery: this.buildEncryptedRecovery(),
    };

    return {
      ok: true,
      lobbyMessage: this.buildLobbyMessage(),
      update,
    };
  }

  handleActionRequest(msg: CatanActionRequestMessage): CatanActionHandlingResult {
    const reject = (code: CatanActionRejectionCode, reason: string): CatanActionHandlingResult => ({
      ok: false,
      rejected: {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'ACTION_REJECTED',
        requestId: msg.requestId,
        seq: msg.seq,
        code,
        reason,
        authoritativeStateSeq: this.stateSeq,
      },
    });

    if (!this.state || this.lobby.phase !== 'in_game') {
      return reject('not_in_game', 'No active Isles of Casco match is running.');
    }

    if (msg.requestId && this.recentRequestIdSet.has(msg.requestId)) {
      return {
        ok: true,
        duplicateAck: true,
        update: {
          gameId: this.gameId,
          stateSeq: this.stateSeq,
          state: this.state,
          events: [],
          undoStatus: this.getUndoStatus(),
          lastRequestId: msg.requestId,
          actedByPlayerId: msg.playerId,
          encryptedRecovery: this.buildEncryptedRecovery(),
        },
      };
    }

    if (msg.expectedStateSeq !== undefined && msg.expectedStateSeq !== this.stateSeq) {
      return reject(
        'stale_state',
        `State sequence mismatch (client ${msg.expectedStateSeq} vs host ${this.stateSeq}); resyncing.`,
      );
    }

    const actingSeat = getCatanActionActorSeat(this.state);
    const actingSeatRecord = this.lobby.players.find((p) => p.seatIndex === actingSeat);
    const isAuthoritativeHostBotTurn =
      msg.playerId === this.lobby.hostPlayerId && Boolean(actingSeatRecord?.isBot);

    if (!isAuthoritativeHostBotTurn) {
      if (this.isSpectator(msg.playerId) && !this.lobby.gmControlAllPlayerIds?.includes(msg.playerId)) {
        // Check if spectator is explicitly proxying the acting seat
        if (actingSeatRecord?.proxyByPlayerId !== msg.playerId) {
          return reject('unauthorized_player', CATAN_SPECTATOR_ACTION_DENIED);
        }
      } else if (!canPlayerControlCatanSeat(this.lobby, msg.playerId, actingSeat)) {
        return reject(
          'unauthorized_player',
          `Only Seat ${actingSeat + 1} (${actingSeatRecord?.name ?? 'Active Captain'}) may act right now.`,
        );
      }
    }

    const validationError = this.engine.validateAction(this.state, msg.action, actingSeat);
    if (validationError !== null) {
      return reject('illegal_action', validationError);
    }

    const prevState = this.state;
    const prevTurn = prevState.turnNumber;
    const prevEventsLen = this.eventHistory.length;
    const prevActionLogLen = this.actionLog.length;

    let transition;
    try {
      transition = this.engine.applyAction(prevState, msg.action, actingSeat);
    } catch (err) {
      return reject(
        'engine_error',
        err instanceof Error ? err.message : 'Engine rejected action.',
      );
    }

    this.state = transition.state;
    this.stateSeq += 1;
    this.eventHistory = [...this.eventHistory, ...transition.events];
    this.actionLog = [
      ...this.actionLog,
      { action: msg.action, actorSeat: actingSeat, timestampMs: this.now() },
    ];
    this.recordHandledRequestId(msg.requestId);

    // Update rule-safe undo stack (lock on RNG/hidden reveals/Monopoly/trades, and clear on any seat handoff)
    const nextActingSeat =
      transition.state.outcome.status === 'ongoing'
        ? getCatanActionActorSeat(transition.state)
        : null;
    if (transition.state.turnNumber !== prevTurn || transition.state.outcome.status !== 'ongoing') {
      this.undoStack = [];
      this.undoLockedReasonForTurn = null;
    } else if (triggersHiddenInfoOrRng(msg.action, transition.events)) {
      this.undoStack = [];
      this.undoLockedReasonForTurn = CATAN_UNDO_BLOCKED_AFTER_REVEAL;
    } else if (nextActingSeat !== actingSeat) {
      this.undoStack = [];
      this.undoLockedReasonForTurn = null;
    } else if (this.lobby.allowUndo !== false) {
      this.undoStack = [
        ...this.undoStack,
        {
          state: prevState,
          eventsCount: prevEventsLen,
          actionLogCount: prevActionLogLen,
          actedSeat: actingSeat,
          actedByPlayerId: msg.playerId,
        },
      ];
    }

    return {
      ok: true,
      update: {
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: transition.events,
        appliedAction: msg.action,
        undoStatus: this.getUndoStatus(),
        lastRequestId: msg.requestId,
        actedByPlayerId: msg.playerId,
        encryptedRecovery: this.buildEncryptedRecovery(),
      },
    };
  }

  handleUndoRequest(msg: CatanUndoRequestMessage): CatanActionHandlingResult {
    const requestId = msg.requestId ?? `undo_${this.now()}`;
    const reject = (code: CatanActionRejectionCode, reason: string): CatanActionHandlingResult => ({
      ok: false,
      rejected: {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'ACTION_REJECTED',
        requestId,
        seq: msg.seq ?? this.stateSeq,
        code,
        reason,
        authoritativeStateSeq: this.stateSeq,
      },
    });

    if (!this.state || this.lobby.phase !== 'in_game') {
      return reject('not_in_game', 'No active match to undo.');
    }
    if (this.lobby.allowUndo === false) {
      return reject('illegal_action', CATAN_UNDO_BLOCKED_DISABLED);
    }
    if (msg.requestId && this.recentRequestIdSet.has(msg.requestId)) {
      return {
        ok: true,
        duplicateAck: true,
        update: {
          gameId: this.gameId,
          stateSeq: this.stateSeq,
          state: this.state,
          events: [],
          undoApplied: true,
          undoStatus: this.getUndoStatus(),
          lastRequestId: msg.requestId,
          actedByPlayerId: msg.playerId,
          encryptedRecovery: this.buildEncryptedRecovery(),
        },
      };
    }
    if (msg.expectedStateSeq !== undefined && msg.expectedStateSeq !== this.stateSeq) {
      return reject('stale_state', 'State changed before undo; resyncing.');
    }

    const actingSeat = getCatanActionActorSeat(this.state);
    if (!canPlayerControlCatanSeat(this.lobby, msg.playerId, actingSeat)) {
      return reject('unauthorized_player', 'Only the active seat or GM can undo this turn.');
    }

    const checkpoint = this.undoStack[this.undoStack.length - 1];
    if (!checkpoint) {
      return reject(
        'illegal_action',
        this.undoLockedReasonForTurn ?? CATAN_UNDO_BLOCKED_EMPTY,
      );
    }
    if (
      checkpoint.actedSeat !== actingSeat ||
      !canPlayerControlCatanSeat(this.lobby, msg.playerId, checkpoint.actedSeat)
    ) {
      return reject(
        'unauthorized_player',
        'Cannot undo an action performed by another seat.',
      );
    }

    this.undoStack = this.undoStack.slice(0, -1);
    this.state = checkpoint.state;
    this.eventHistory = this.eventHistory.slice(0, checkpoint.eventsCount);
    this.actionLog = this.actionLog.slice(0, checkpoint.actionLogCount);
    this.stateSeq += 1;
    this.recordHandledRequestId(requestId);

    return {
      ok: true,
      update: {
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: [],
        undoApplied: true,
        undoStatus: this.getUndoStatus(),
        lastRequestId: requestId,
        actedByPlayerId: msg.playerId,
        encryptedRecovery: this.buildEncryptedRecovery(),
      },
    };
  }

  // -------------------------------------------------------------------------
  // Heartbeats, Disconnects, Resync & Save Restoration
  // -------------------------------------------------------------------------

  handleResync(msg: CatanResyncRequestMessage): CatanWelcomeMessage | null {
    const role = this.getParticipantRole(msg.playerId);
    if (!role) return null;
    return this.buildWelcomeForPlayer(msg.playerId, role);
  }

  handlePing(msg: CatanPingMessage, peerId: string): CatanPongMessage {
    const now = this.now();
    const pIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (pIdx >= 0) {
      const nextPlayers = [...this.lobby.players];
      nextPlayers[pIdx] = {
        ...nextPlayers[pIdx]!,
        peerId,
        connectionStatus: 'connected',
        lastSeenAt: now,
      };
      this.lobby = { ...this.lobby, players: nextPlayers };
    } else {
      const specs = this.getSpectators();
      const sIdx = specs.findIndex((s) => s.playerId === msg.playerId);
      if (sIdx >= 0) {
        const nextSpecs = [...specs];
        nextSpecs[sIdx] = { ...nextSpecs[sIdx]!, peerId, connected: true, lastSeenAt: now };
        this.lobby = { ...this.lobby, spectators: nextSpecs };
      }
    }
    return {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'PONG',
      sentAt: msg.sentAt,
      serverTime: now,
      nonce: msg.nonce,
    };
  }

  markPeerDisconnected(peerId: string): CatanLobbyStateMessage | null {
    let changed = false;
    const nextPlayers = this.lobby.players.map((p) => {
      if (p.peerId === peerId && p.connectionStatus !== 'offline') {
        changed = true;
        return { ...p, connectionStatus: 'offline' as CatanPeerQuality };
      }
      return p;
    });
    const nextSpecs = this.getSpectators().map((s) => {
      if (s.peerId === peerId && s.connected) {
        changed = true;
        return { ...s, connected: false };
      }
      return s;
    });
    if (!changed) return null;
    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return this.buildLobbyMessage();
  }

  handleLeave(playerId: string): CatanLobbyStateMessage | null {
    const specs = this.getSpectators();
    if (specs.some((s) => s.playerId === playerId)) {
      this.touchLobby({ spectators: specs.filter((s) => s.playerId !== playerId) });
      return this.buildLobbyMessage();
    }
    const pIdx = this.lobby.players.findIndex((p) => p.playerId === playerId);
    if (pIdx < 0) return null;
    if (this.lobby.phase === 'lobby') {
      this.touchLobby({
        players: this.lobby.players.filter((p) => p.playerId !== playerId),
      });
      return this.buildLobbyMessage();
    }
    const nextPlayers = [...this.lobby.players];
    nextPlayers[pIdx] = {
      ...nextPlayers[pIdx]!,
      connectionStatus: 'offline',
      openForClaim: true,
    };
    this.touchLobby({ players: nextPlayers });
    return this.buildLobbyMessage();
  }

  sweepPeerHeartbeats(
    reconnectAfterMs = 15_000,
    offlineAfterMs = 30_000,
  ): CatanLobbyStateMessage | null {
    const now = this.now();
    let changed = false;
    const nextPlayers = this.lobby.players.map((p) => {
      if (p.isHost || p.isBot || p.playerId.startsWith('vacant_')) return p;
      const age = now - p.lastSeenAt;
      const nextStatus: CatanPeerQuality =
        age >= offlineAfterMs
          ? 'offline'
          : age >= reconnectAfterMs
            ? 'reconnecting'
            : p.connectionStatus;
      if (nextStatus !== p.connectionStatus) {
        changed = true;
        return { ...p, connectionStatus: nextStatus };
      }
      return p;
    });
    const nextSpecs = this.getSpectators().map((s) => {
      if (s.isHost) return s;
      const age = now - s.lastSeenAt;
      const nextConnected = age >= offlineAfterMs ? false : s.connected;
      if (nextConnected !== s.connected) {
        changed = true;
        return { ...s, connected: nextConnected };
      }
      return s;
    });
    if (!changed) return null;
    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return this.buildLobbyMessage();
  }

  /**
   * Restores authoritative state from a full JSON save, an encrypted recovery
   * envelope (when `recoveryKey` is supplied), or a redacted guest mirror
   * (using lossless-board fallback reconstruction when `allowReconstructFallback`
   * is enabled).
   */
  restoreFromBundle(
    bundle: CatanSavedGameBundle,
    options: {
      readonly newRoomCode: string;
      readonly newHostPlayerId: string;
      readonly newHostName: string;
      readonly mode: Extract<CatanGameMode, 'solo' | 'local' | 'online_host'>;
      readonly recoveryKey?: string | null;
      readonly allowReconstructFallback?: boolean;
    },
  ):
    | {
        readonly ok: true;
        readonly lobbyMessage: CatanLobbyStateMessage;
        readonly update: CatanAuthoritativeUpdate;
        readonly reconstructedHiddenHands: boolean;
      }
    | { readonly ok: false; readonly reason: string } {
    let resolvedFullState: CatanGameState | null = null;
    let resolvedEvents: readonly CatanEvent[] = bundle.eventHistory;
    let reconstructedHiddenHands = false;

    if (bundle.visibility === 'full') {
      resolvedFullState = this.engine.normalizeState(stripViewerMetadata(bundle.state));
    } else if (options.recoveryKey && bundle.encryptedRecovery) {
      const dec = decryptRecoveryPayload(bundle.encryptedRecovery, options.recoveryKey);
      if (dec.ok) {
        try {
          const inner = JSON.parse(dec.plaintextJson) as Partial<CatanSavedGameBundle>;
          if (inner.state && validateCatanGameStateShape(inner.state)) {
            resolvedFullState = this.engine.normalizeState(stripViewerMetadata(inner.state));
            if (Array.isArray(inner.eventHistory)) {
              resolvedEvents = inner.eventHistory;
            }
          }
        } catch {
          // Fall through to fallback reconstruction check below.
        }
      }
    }

    if (!resolvedFullState) {
      if (options.allowReconstructFallback === false) {
        return {
          ok: false,
          reason:
            'Redacted guest snapshot requires the Host recovery key or a Host JSON save to restore hidden hands.',
        };
      }
      resolvedFullState = this.engine.normalizeState(
        reconstructFullStateFromRedacted(
          bundle.state as CatanViewerState,
          generateCsprngSeed(),
        ),
      );
      reconstructedHiddenHands = true;
    }

    const timestamp = this.now();
    const hostName = sanitizePlayerName(options.newHostName, 'Host');
    const normalizedCode = normalizeCatanRoomCode(options.newRoomCode);
    if (options.recoveryKey) {
      this.recoveryKey = options.recoveryKey;
    }

    const restoredPlayers: CatanLobbyPlayer[] = bundle.lobby.players.map((p) => {
      const isNewHost = p.playerId === options.newHostPlayerId;
      if (isNewHost) {
        return {
          ...p,
          peerId: null,
          name: hostName,
          isHost: true,
          isBot: false,
          connectionStatus: 'connected',
          openForClaim: false,
          proxyByPlayerId: null,
          lastOwnerPlayerId: options.newHostPlayerId,
          lastSeenAt: timestamp,
          latencyMs: 0,
        };
      }
      return {
        ...p,
        peerId: null,
        isHost: false,
        connectionStatus: p.isBot ? 'connected' : options.mode === 'online_host' ? 'offline' : 'connected',
        openForClaim: p.isBot ? false : options.mode === 'online_host' ? true : false,
        proxyByPlayerId: null,
        lastSeenAt: timestamp,
      };
    });

    const hostWasSpectator = !restoredPlayers.some((p) => p.playerId === options.newHostPlayerId);
    const restoredSpecs: CatanSpectatorPeer[] = hostWasSpectator
      ? [
          ...(bundle.lobby.spectators ?? []).filter((s) => s.playerId !== options.newHostPlayerId),
          {
            playerId: options.newHostPlayerId,
            peerId: null,
            name: hostName,
            isHost: true,
            connected: true,
            connectedAt: timestamp,
            lastSeenAt: timestamp,
            latencyMs: 0,
          },
        ]
      : (bundle.lobby.spectators ?? []).filter((s) => s.playerId !== options.newHostPlayerId);

    this.state = resolvedFullState;
    this.stateSeq = Math.max(1, bundle.stateSeq + 1);
    this.gameId = bundle.lobby.gameId ?? generateAuthoritativeCatanGameId(timestamp);
    this.eventHistory = [...resolvedEvents];
    this.actionLog = [];
    this.undoStack = [];
    this.undoLockedReasonForTurn = null;
    this.recentRequestIds = [];
    this.recentRequestIdSet.clear();

    this.lobby = {
      ...bundle.lobby,
      roomCode: normalizedCode,
      hostPlayerId: options.newHostPlayerId,
      mode: options.mode,
      phase: 'in_game',
      gameId: this.gameId,
      players: restoredPlayers,
      spectators: restoredSpecs,
      updatedAt: timestamp,
    };

    return {
      ok: true,
      lobbyMessage: this.buildLobbyMessage(),
      update: {
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: [],
        undoStatus: this.getUndoStatus(),
        actedByPlayerId: options.newHostPlayerId,
        encryptedRecovery: this.buildEncryptedRecovery(),
      },
      reconstructedHiddenHands,
    };
  }
}
