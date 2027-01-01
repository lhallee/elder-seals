/**
 * Host-Authoritative room & game state controller for Elder Seals.
 *
 * Pure and transport-agnostic: drives Local/Solo/Pass-and-Play, PeerJS WebRTC
 * hosts, and deterministic in-memory mock transports identically.
 */

import { verifyGmHashProof } from '../auth/wardGate';
import { INVESTIGATOR_IDS, INVESTIGATORS } from '../engine/catalog';
import type {
  Difficulty,
  GameAction,
  GameState,
  InvestigatorId,
  PlayerCount,
  ResolutionEvent,
  ResolutionEventKind,
  SetupConfig,
  SetupPlayerConfig,
} from '../engine/types';
import {
  getActionActorRequirement,
  getActiveInvestigatorId,
  isActionInLegalList,
  type EngineAdapter,
} from './engineAdapter';
import { normalizeRoomCode, resolvePersistentRoomCode } from './roomCodes';
import {
  PROTOCOL_VERSION,
  type ActionLogEntry,
  type ActionRejectedMessage,
  type ActionRejectionCode,
  type ActionRequestMessage,
  type ClaimSeatRequestMessage,
  type ErrorNoticeMessage,
  type GameMode,
  type GmCommandRequestMessage,
  type HostMigrationNoticeMessage,
  type HostSeatControlRequestMessage,
  type JoinRequestMessage,
  type LobbyPlayer,
  type LobbyState,
  type LobbyStateMessage,
  type LobbyUpdateRequestMessage,
  type ParticipantRole,
  type PeerQuality,
  type PingMessage,
  type PongMessage,
  type ProxySeatRequestMessage,
  type ResyncRequestMessage,
  type SavedGameBundle,
  type SetRoleRequestMessage,
  type SpectatorPeer,
  type StateUpdateMessage,
  type StepAwayRequestMessage,
  type UndoRequestMessage,
  type UndoStatus,
  type WelcomeMessage,
} from './protocol';

const HIDDEN_INFO_OR_RNG_EVENTS = new Set<ResolutionEventKind>([
  'sanity_die_rolled',
  'cards_drawn',
  'dread_rising_triggered',
  'summoning_card_revealed',
  'old_one_awakened',
  'rite_of_awakening',
  'relic_gained',
  'summoning_discard_reshuffled',
]);

export const MAX_SEATED_PLAYERS = 4;
export const RECENT_REQUEST_ID_RING_SIZE = 64;
export const UNDO_BLOCKED_AFTER_REVEAL = 'Locked after Sanity roll or card reveal';
export const UNDO_BLOCKED_EMPTY = 'Nothing to undo this turn';
export const UNDO_BLOCKED_DISABLED = 'Undo disabled in room settings';
export const SPECTATOR_ACTION_DENIED = 'Spectators cannot perform game actions';

interface UndoCheckpoint {
  readonly state: GameState;
  readonly eventsCount: number;
  readonly actionLogCount: number;
}

function generateAuthoritativeGameId(nowMs: number): string {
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

function triggersHiddenInfoOrRng(
  action: GameAction,
  events: readonly ResolutionEvent[],
  nextState: GameState,
): boolean {
  if (action.type === 'play_relic' && action.payload.relicId === 'bowdoin_folio') {
    return true;
  }
  if (nextState.pendingPromptQueue.some((p) => p.kind === 'bowdoin_folio_order')) {
    return true;
  }
  for (const event of events) {
    if (HIDDEN_INFO_OR_RNG_EVENTS.has(event.kind)) {
      return true;
    }
  }
  return false;
}

export interface HostAuthorityOptions {
  readonly roomCode: string;
  readonly mode: Extract<GameMode, 'solo' | 'local' | 'online_host'>;
  readonly hostPlayerId: string;
  readonly hostName: string;
  readonly engine: EngineAdapter;
  readonly difficulty?: Difficulty;
  readonly targetPlayerCount?: PlayerCount;
  readonly allowUndo?: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly expectedGmHash?: string;
  readonly now?: () => number;
}

export interface LocalSeatDraft {
  readonly name: string;
  readonly investigatorId: InvestigatorId | null;
  readonly isBot?: boolean;
}

export type JoinHandlingResult =
  | {
      readonly ok: true;
      readonly welcome: WelcomeMessage;
      readonly broadcastLobby: LobbyStateMessage;
    }
  | {
      readonly ok: false;
      readonly error: ErrorNoticeMessage;
    };

export type SetRoleHandlingResult =
  | {
      readonly ok: true;
      readonly role: ParticipantRole;
      readonly broadcastLobby: LobbyStateMessage;
    }
  | {
      readonly ok: false;
      readonly error: ErrorNoticeMessage;
    };

export type SeatMutationResult =
  | {
      readonly ok: true;
      readonly broadcastLobby: LobbyStateMessage;
    }
  | {
      readonly ok: false;
      readonly error: ErrorNoticeMessage;
    };

export type GmCommandResult =
  | {
      readonly ok: true;
      readonly broadcastLobby: LobbyStateMessage;
      readonly hostMigrationNotice?: HostMigrationNoticeMessage;
    }
  | {
      readonly ok: false;
      readonly error: ErrorNoticeMessage;
    };

export function isSeatOpenForClaim(seat: LobbyPlayer): boolean {
  return seat.connectionStatus !== 'connected' || seat.openForClaim === true;
}

export function isInvestigatorBotControlled(
  lobby: LobbyState | null,
  investigatorId: InvestigatorId | null | undefined,
): boolean {
  if (!lobby || !investigatorId) {
    return false;
  }
  const seat = lobby.players.find((p) => p.assignedInvestigatorIds.includes(investigatorId));
  return Boolean(seat?.isBot);
}

/**
 * Unified authorization check for whether a human `playerId` may control `investigatorId`:
 * 1. Keeper/GM with `controlAllSeats` enabled
 * 2. Bot seats return `false` for normal human UI turns (Bots act via the authoritative Host Bot loop)
 * 3. Solo/Local non-bot seats return `true`
 * 4. Active seat owner (when connected and not stepped away/released)
 * 5. Explicit proxy (`seat.proxyByPlayerId === playerId`)
 * 6. Seated Host fallback auto-proxy on any offline/open non-bot seat without an explicit proxy
 */
export function canPlayerControlInvestigator(
  lobby: LobbyState,
  playerId: string,
  investigatorId: InvestigatorId,
): boolean {
  const seat = lobby.players.find((p) => p.assignedInvestigatorIds.includes(investigatorId));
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
  if (seat.playerId === playerId && seat.openForClaim !== true && seat.connectionStatus !== 'offline') {
    return true;
  }
  if (seat.proxyByPlayerId === playerId) {
    return true;
  }
  const isSeatedHost =
    playerId === lobby.hostPlayerId &&
    lobby.players.some((p) => p.playerId === lobby.hostPlayerId && p.openForClaim !== true);
  if (
    isSeatedHost &&
    (seat.connectionStatus === 'offline' || seat.openForClaim === true) &&
    !seat.proxyByPlayerId
  ) {
    return true;
  }
  return false;
}

export type StartGameResult =
  | {
      readonly ok: true;
      readonly lobbyMessage: LobbyStateMessage;
      readonly stateUpdate: StateUpdateMessage;
    }
  | {
      readonly ok: false;
      readonly reason: string;
    };

export type ActionHandlingResult =
  | {
      readonly ok: true;
      readonly stateUpdate: StateUpdateMessage;
      /** True when an exact duplicate `requestId` was safely deduplicated with no state mutation. */
      readonly duplicateAck?: boolean;
    }
  | {
      readonly ok: false;
      readonly rejected: ActionRejectedMessage;
    };

function sanitizePlayerName(raw: string, fallback = 'Investigator'): string {
  const cleaned = raw.trim().replace(/\s+/g, ' ').slice(0, 24);
  return cleaned.length > 0 ? cleaned : fallback;
}

function clampPlayerCount(n: number): PlayerCount {
  if (n <= 2) return 2;
  if (n === 3) return 3;
  return 4;
}

/**
 * Deterministic mulberry32 helper solely for resolving `null` ("Random")
 * investigator picks in lobby setup from the game seed.
 */
function seededNext(seedBox: { value: number }): number {
  seedBox.value = (seedBox.value + 0x6d2b79f5) >>> 0;
  let t = seedBox.value;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function pickDistinctInvestigators(
  desired: readonly (InvestigatorId | null)[],
  seed: number,
): readonly InvestigatorId[] {
  const used = new Set<InvestigatorId>();
  const resolved: (InvestigatorId | null)[] = desired.map((pick) => {
    if (pick && !used.has(pick)) {
      used.add(pick);
      return pick;
    }
    return null;
  });

  const pool = INVESTIGATOR_IDS.filter((id) => !used.has(id));
  const seedBox = { value: (seed ^ 0x9e3779b9) >>> 0 };
  for (let i = pool.length - 1; i > 0; i -= 1) {
    const j = Math.floor(seededNext(seedBox) * (i + 1));
    const tmp = pool[i]!;
    pool[i] = pool[j]!;
    pool[j] = tmp;
  }

  let poolIdx = 0;
  return resolved.map((pick) => {
    if (pick !== null) {
      return pick;
    }
    const chosen = pool[poolIdx] ?? INVESTIGATOR_IDS[0]!;
    poolIdx += 1;
    return chosen;
  });
}

export class HostAuthority {
  private readonly engine: EngineAdapter;
  private readonly expectedGmHash?: string;
  private readonly now: () => number;
  private lobby: LobbyState;
  private stateSeq = 0;
  private state: GameState | null = null;
  private gameId: string | null = null;
  private eventHistory: ResolutionEvent[] = [];
  private actionLog: ActionLogEntry[] = [];
  private localSeats: LocalSeatDraft[] = [];
  private undoStack: UndoCheckpoint[] = [];
  private undoLockedReasonForTurn: string | null = null;
  private recentRequestIds: string[] = [];
  private recentRequestIdSet = new Set<string>();

  constructor(options: HostAuthorityOptions) {
    this.engine = options.engine;
    this.expectedGmHash = options.expectedGmHash;
    this.now = options.now ?? (() => Date.now());
    const timestamp = this.now();
    const hostName = sanitizePlayerName(options.hostName, 'Host');
    const targetCount = options.targetPlayerCount ?? 2;

    const hostPlayer: LobbyPlayer = {
      playerId: options.hostPlayerId,
      peerId: null,
      name: hostName,
      isHost: true,
      ready: true,
      selectedInvestigatorId: null,
      assignedInvestigatorIds: [],
      connectionStatus: 'connected',
      lastSeenAt: timestamp,
      latencyMs: 0,
    };

    this.lobby = {
      roomCode: options.roomCode,
      hostPlayerId: options.hostPlayerId,
      mode: options.mode,
      phase: 'lobby',
      difficulty: options.difficulty ?? 'standard',
      targetPlayerCount: targetCount,
      seed: null,
      gameId: null,
      allowUndo: options.allowUndo ?? true,
      winnableDealsOnly: options.winnableDealsOnly ?? true,
      players: [hostPlayer],
      spectators: [],
      updatedAt: timestamp,
    };

    if (options.mode === 'solo' || options.mode === 'local') {
      this.localSeats = Array.from({ length: targetCount }, (_, i) => ({
        name: options.mode === 'solo' ? `${hostName} #${i + 1}` : `Investigator ${i + 1}`,
        investigatorId: null,
      }));
    }
  }

  getLobby(): LobbyState {
    return this.lobby;
  }

  getState(): GameState | null {
    return this.state;
  }

  getStateSeq(): number {
    return this.stateSeq;
  }

  getEventHistory(): readonly ResolutionEvent[] {
    return this.eventHistory;
  }

  getGameId(): string | null {
    return this.gameId;
  }

  getActionLog(): readonly ActionLogEntry[] {
    return this.actionLog;
  }

  getSpectators(): readonly SpectatorPeer[] {
    return this.lobby.spectators ?? [];
  }

  isSpectator(playerId: string): boolean {
    return this.getSpectators().some((s) => s.playerId === playerId);
  }

  getParticipantRole(playerId: string): ParticipantRole | null {
    if (this.lobby.players.some((p) => p.playerId === playerId)) {
      return 'player';
    }
    if (this.isSpectator(playerId)) {
      return 'spectator';
    }
    return null;
  }

  getLocalSeats(): readonly LocalSeatDraft[] {
    return this.localSeats;
  }

  getUndoStatus(): UndoStatus {
    if (this.lobby.allowUndo === false) {
      return { canUndo: false, undoBlockedReason: UNDO_BLOCKED_DISABLED, depth: 0 };
    }
    if (!this.state || this.lobby.phase !== 'in_game' || this.state.outcome.status !== 'ongoing') {
      return { canUndo: false, undoBlockedReason: UNDO_BLOCKED_EMPTY, depth: 0 };
    }
    if (this.undoStack.length > 0) {
      return { canUndo: true, undoBlockedReason: null, depth: this.undoStack.length };
    }
    if (this.undoLockedReasonForTurn !== null) {
      return { canUndo: false, undoBlockedReason: this.undoLockedReasonForTurn, depth: 0 };
    }
    if (this.state.turnPhase !== 'actions') {
      return { canUndo: false, undoBlockedReason: UNDO_BLOCKED_AFTER_REVEAL, depth: 0 };
    }
    return { canUndo: false, undoBlockedReason: UNDO_BLOCKED_EMPTY, depth: 0 };
  }

  private touchLobby(patch: Partial<LobbyState>): LobbyState {
    this.lobby = {
      ...this.lobby,
      ...patch,
      updatedAt: this.now(),
    };
    return this.lobby;
  }

  private recordHandledRequestId(requestId: string): void {
    if (!requestId || this.recentRequestIdSet.has(requestId)) {
      return;
    }
    this.recentRequestIdSet.add(requestId);
    this.recentRequestIds.push(requestId);
    if (this.recentRequestIds.length > RECENT_REQUEST_ID_RING_SIZE) {
      const evicted = this.recentRequestIds.shift();
      if (evicted !== undefined) {
        this.recentRequestIdSet.delete(evicted);
      }
    }
  }

  private buildDuplicateAck(requestId: string, actorPlayerId: string): ActionHandlingResult {
    return {
      ok: true,
      duplicateAck: true,
      stateUpdate: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'STATE_UPDATE',
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state!,
        events: [],
        undoStatus: this.getUndoStatus(),
        lastRequestId: requestId,
        actedByPlayerId: actorPlayerId,
      },
    };
  }

  /**
   * Updates the room code in place (e.g. if PeerJS `unavailable-id` retries
   * exhaust and the host falls back to a freshly generated Maine room code).
   */
  updateRoomCode(roomCode: string): LobbyStateMessage {
    const normalized = normalizeRoomCode(roomCode);
    this.touchLobby({ roomCode: normalized });
    return this.buildLobbyMessage();
  }

  handleJoin(peerId: string, msg: JoinRequestMessage): JoinHandlingResult {
    const timestamp = this.now();
    const sanitizedName = sanitizePlayerName(msg.name, 'Guest');
    const existingIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);

    if (existingIdx >= 0) {
      const existing = this.lobby.players[existingIdx]!;
      const updatedPlayer: LobbyPlayer = {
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
          protocolVersion: PROTOCOL_VERSION,
          type: 'SET_ROLE_REQUEST',
          playerId: msg.playerId,
          role: 'spectator',
        });
        if (switched.ok) {
          return {
            ok: true,
            welcome: this.buildWelcome(msg.playerId, 'spectator'),
            broadcastLobby: switched.broadcastLobby,
          };
        }
      }

      return {
        ok: true,
        welcome: this.buildWelcome(updatedPlayer.playerId, 'player'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    const currentSpectators = this.getSpectators();
    const existingSpecIdx = currentSpectators.findIndex((s) => s.playerId === msg.playerId);
    if (existingSpecIdx >= 0) {
      const existingSpec = currentSpectators[existingSpecIdx]!;
      const updatedSpec: SpectatorPeer = {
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
        this.lobby.players.length < MAX_SEATED_PLAYERS
      ) {
        const switched = this.handleSetRole({
          protocolVersion: PROTOCOL_VERSION,
          type: 'SET_ROLE_REQUEST',
          playerId: msg.playerId,
          role: 'player',
        });
        if (switched.ok) {
          return {
            ok: true,
            welcome: this.buildWelcome(msg.playerId, 'player'),
            broadcastLobby: switched.broadcastLobby,
          };
        }
      }

      return {
        ok: true,
        welcome: this.buildWelcome(updatedSpec.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    // If a game is already in progress (e.g. after Host Takeover, browser reload, or
    // importing a JSON save next day), allow non-spectator joiners to reclaim an
    // unclaimed/disconnected non-host seat before falling back to Spectator:
    //   1. Exact playerId match (already handled at top of handleJoin)
    //   2. Exact lastOwnerPlayerId match on any open/disconnected seat (returning after step-away/release)
    //   3. Case-insensitive name match on any disconnected/open non-host seat
    //   4. First remaining disconnected/open non-host seat
    //   5. Once all player seats are actively connected (or asSpectator=true), admit as Spectator
    if (this.lobby.phase === 'in_game') {
      if (msg.asSpectator !== true) {
        const lowerName = sanitizedName.toLowerCase();
        let reclaimIdx = this.lobby.players.findIndex(
          (p) => isSeatOpenForClaim(p) && p.lastOwnerPlayerId === msg.playerId,
        );
        if (reclaimIdx < 0) {
          reclaimIdx = this.lobby.players.findIndex(
            (p) => !p.isHost && isSeatOpenForClaim(p) && p.name.toLowerCase() === lowerName,
          );
        }
        if (reclaimIdx < 0) {
          reclaimIdx = this.lobby.players.findIndex((p) => !p.isHost && isSeatOpenForClaim(p));
        }
        if (reclaimIdx >= 0) {
          const seat = this.lobby.players[reclaimIdx]!;
          const rebound: LobbyPlayer = {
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
            welcome: this.buildWelcome(rebound.playerId, 'player'),
            broadcastLobby: this.buildLobbyMessage(),
          };
        }
      }

      const lateSpectator: SpectatorPeer = {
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
        welcome: this.buildWelcome(lateSpectator.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    // Lobby phase: admit as Spectator if requested OR if all 4 player seats are full (unlimited!).
    if (msg.asSpectator === true || this.lobby.players.length >= MAX_SEATED_PLAYERS) {
      const spectator: SpectatorPeer = {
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
        welcome: this.buildWelcome(spectator.playerId, 'spectator'),
        broadcastLobby: this.buildLobbyMessage(),
      };
    }

    const claimedRoles = new Set(
      this.lobby.players
        .map((p) => p.selectedInvestigatorId)
        .filter((id): id is InvestigatorId => id !== null),
    );
    const desiredRole =
      msg.desiredInvestigatorId && !claimedRoles.has(msg.desiredInvestigatorId)
        ? msg.desiredInvestigatorId
        : null;

    const joined: LobbyPlayer = {
      playerId: msg.playerId,
      peerId,
      name: sanitizedName,
      isHost: false,
      ready: false,
      selectedInvestigatorId: desiredRole,
      assignedInvestigatorIds: [],
      connectionStatus: 'connected',
      lastSeenAt: timestamp,
      latencyMs: null,
    };

    const nextPlayers = [...this.lobby.players, joined];
    const nextTargetCount = clampPlayerCount(Math.max(this.lobby.targetPlayerCount, nextPlayers.length));
    this.touchLobby({
      players: nextPlayers,
      targetPlayerCount: nextTargetCount,
    });

    return {
      ok: true,
      welcome: this.buildWelcome(joined.playerId, 'player'),
      broadcastLobby: this.buildLobbyMessage(),
    };
  }

  handleSetRole(msg: SetRoleRequestMessage): SetRoleHandlingResult {
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'cannot_change_role_in_game',
          message: 'Roles cannot be changed once an expedition is underway.',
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
            protocolVersion: PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'unknown_participant',
            message: 'Participant not found in this room.',
          },
        };
      }
      const player = this.lobby.players[playerIdx]!;
      const remainingPlayers = this.lobby.players.filter((p) => p.playerId !== msg.playerId);
      if (player.isHost && remainingPlayers.length < 2) {
        return {
          ok: false,
          error: {
            protocolVersion: PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'host_spectate_requires_two_players',
            message: 'Host may only switch to Spectator once at least 2 other players are seated.',
          },
        };
      }
      const moved: SpectatorPeer = {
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
        targetPlayerCount: clampPlayerCount(Math.max(2, remainingPlayers.length)),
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
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'unknown_participant',
          message: 'Participant not found in this room.',
        },
      };
    }
    if (this.lobby.players.length >= MAX_SEATED_PLAYERS) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seats_full',
          message: 'All 4 investigator seats are full; remain as Spectator until a seat opens.',
        },
      };
    }
    const spec = currentSpectators[specIdx]!;
    const remainingSpecs = currentSpectators.filter((s) => s.playerId !== msg.playerId);
    const seated: LobbyPlayer = {
      playerId: spec.playerId,
      peerId: spec.peerId,
      name: spec.name,
      isHost: Boolean(spec.isHost),
      ready: Boolean(spec.isHost),
      selectedInvestigatorId: null,
      assignedInvestigatorIds: [],
      connectionStatus: spec.connected ? 'connected' : 'offline',
      lastSeenAt: timestamp,
      latencyMs: spec.latencyMs,
    };
    const nextPlayers = seated.isHost
      ? [seated, ...this.lobby.players]
      : [...this.lobby.players, seated];
    this.touchLobby({
      players: nextPlayers,
      spectators: remainingSpecs,
      targetPlayerCount: clampPlayerCount(Math.max(this.lobby.targetPlayerCount, nextPlayers.length)),
    });
    return { ok: true, role: 'player', broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Mid-game `CLAIM_SEAT_REQUEST`: allows any Spectator OR any seated player
   * (switching seats!) to take over an open/disconnected investigator seat.
   * Automatically clears any active proxy on the claimed seat.
   */
  handleClaimSeat(msg: ClaimSeatRequestMessage): SeatMutationResult {
    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Seats can only be claimed during an active expedition.',
        },
      };
    }

    const timestamp = this.now();
    const targetIdx = this.lobby.players.findIndex((p) =>
      p.assignedInvestigatorIds.includes(msg.investigatorId),
    );
    if (targetIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: `No investigator seat found for ${msg.investigatorId}.`,
        },
      };
    }

    const targetSeat = this.lobby.players[targetIdx]!;
    if (targetSeat.playerId === msg.playerId && targetSeat.openForClaim !== true) {
      return { ok: true, broadcastLobby: this.buildLobbyMessage() };
    }
    if (!isSeatOpenForClaim(targetSeat)) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_occupied',
          message: `${targetSeat.name} is currently active in that seat.`,
        },
      };
    }

    const currentSpecs = this.getSpectators();
    const specIdx = currentSpecs.findIndex((s) => s.playerId === msg.playerId);
    const currentSeatIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);

    if (specIdx < 0 && currentSeatIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'unknown_participant',
          message: 'Join the room before claiming an investigator seat.',
        },
      };
    }

    const nextPlayers = [...this.lobby.players];
    let nextSpecs = [...currentSpecs];

    let claimerName = 'Investigator';
    let claimerPeerId: string | null = null;
    let claimerIsHost = msg.playerId === this.lobby.hostPlayerId;
    let claimerLatency: number | null = claimerIsHost ? 0 : null;

    if (specIdx >= 0) {
      const spec = currentSpecs[specIdx]!;
      claimerName = spec.name;
      claimerPeerId = spec.peerId;
      claimerIsHost = claimerIsHost || Boolean(spec.isHost);
      claimerLatency = spec.latencyMs;
      nextSpecs = currentSpecs.filter((s) => s.playerId !== msg.playerId);
    } else if (currentSeatIdx >= 0) {
      const prevSeat = this.lobby.players[currentSeatIdx]!;
      claimerName = prevSeat.name;
      claimerPeerId = prevSeat.peerId;
      claimerIsHost = claimerIsHost || prevSeat.isHost;
      claimerLatency = prevSeat.latencyMs;
      const prevPrimary = prevSeat.assignedInvestigatorIds[0] ?? 'seat';
      nextPlayers[currentSeatIdx] = {
        ...prevSeat,
        playerId: `vacant_${prevPrimary}_${timestamp}`,
        peerId: null,
        isHost: false,
        connectionStatus: 'offline',
        openForClaim: true,
        proxyByPlayerId: null,
        lastOwnerPlayerId: msg.playerId,
        latencyMs: null,
      };
    }

    nextPlayers[targetIdx] = {
      ...targetSeat,
      playerId: msg.playerId,
      peerId: claimerPeerId,
      name: claimerName,
      isHost: claimerIsHost,
      isBot: false,
      connectionStatus: 'connected',
      openForClaim: false,
      proxyByPlayerId: null,
      lastOwnerPlayerId: msg.playerId,
      lastSeenAt: timestamp,
      latencyMs: claimerLatency,
    };

    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Mid-game `STEP_AWAY_REQUEST`: gracefully releases a seated player's
   * investigator (`offline`, `openForClaim: true`) and transitions them to Spectator.
   */
  handleStepAway(msg: StepAwayRequestMessage): SeatMutationResult {
    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Step Away is only available during an active expedition.',
        },
      };
    }

    const seatIdx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (seatIdx < 0) {
      if (this.isSpectator(msg.playerId)) {
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'unknown_participant',
          message: 'No seated investigator found for this player.',
        },
      };
    }

    const timestamp = this.now();
    const seat = this.lobby.players[seatIdx]!;
    const primaryInv = seat.assignedInvestigatorIds[0] ?? 'seat';

    const nextPlayers = this.lobby.players.map((p, idx) => {
      if (idx === seatIdx) {
        return {
          ...p,
          playerId: `vacant_${primaryInv}_${timestamp}`,
          peerId: null,
          isHost: false,
          connectionStatus: 'offline' as const,
          openForClaim: true,
          proxyByPlayerId: null,
          lastOwnerPlayerId: msg.playerId,
          latencyMs: null,
        };
      }
      if (p.proxyByPlayerId === msg.playerId) {
        return { ...p, proxyByPlayerId: null };
      }
      return p;
    });

    const specEntry: SpectatorPeer = {
      playerId: seat.playerId,
      peerId: seat.peerId,
      name: seat.name,
      isHost: seat.isHost || seat.playerId === this.lobby.hostPlayerId,
      connected: true,
      connectedAt: timestamp,
      lastSeenAt: timestamp,
      latencyMs: seat.latencyMs,
    };

    const nextSpecs = [
      ...this.getSpectators().filter((s) => s.playerId !== seat.playerId),
      specEntry,
    ];

    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Mid-game `PROXY_SEAT_REQUEST`: lets any connected seated player (or Host)
   * toggle playing on behalf of a disconnected/open investigator seat.
   */
  handleProxySeat(msg: ProxySeatRequestMessage): SeatMutationResult {
    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Proxy control is only available during an active expedition.',
        },
      };
    }

    const isHost = msg.playerId === this.lobby.hostPlayerId;
    const isSeatedRequester = this.lobby.players.some(
      (p) => p.playerId === msg.playerId && p.connectionStatus === 'connected' && p.openForClaim !== true,
    );
    if (!isHost && !isSeatedRequester) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'spectator_cannot_proxy',
          message: 'Only seated players (or the host) may proxy a seat; claim the seat directly instead.',
        },
      };
    }

    const seatIdx = this.lobby.players.findIndex((p) =>
      p.assignedInvestigatorIds.includes(msg.investigatorId),
    );
    if (seatIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: `No seat found for ${msg.investigatorId}.`,
        },
      };
    }

    const seat = this.lobby.players[seatIdx]!;
    if (seat.playerId === msg.playerId) {
      return { ok: true, broadcastLobby: this.buildLobbyMessage() };
    }

    if (msg.enable) {
      if (!isHost && !isSeatOpenForClaim(seat)) {
        return {
          ok: false,
          error: {
            protocolVersion: PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'seat_active',
            message: `${seat.name} is currently connected. Ask the host to release or proxy an AFK seat.`,
          },
        };
      }
      const nextPlayers = [...this.lobby.players];
      nextPlayers[seatIdx] = { ...seat, proxyByPlayerId: msg.playerId };
      this.touchLobby({ players: nextPlayers });
      return { ok: true, broadcastLobby: this.buildLobbyMessage() };
    }

    if (seat.proxyByPlayerId !== msg.playerId && !isHost) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_proxy_owner',
          message: 'Only the proxying player or the host can clear proxy control.',
        },
      };
    }
    const nextPlayers = [...this.lobby.players];
    nextPlayers[seatIdx] = { ...seat, proxyByPlayerId: null };
    this.touchLobby({ players: nextPlayers });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Host-only `HOST_SEAT_CONTROL_REQUEST`:
   * - `release_seat`: immediately opens an AFK/stale-tab seat and moves that peer to Spectator.
   * - `toggle_proxy`: lets Host take over / release proxy control of any non-host seat.
   */
  handleHostSeatControl(msg: HostSeatControlRequestMessage): SeatMutationResult {
    if (msg.playerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the room host may use host seat controls.',
        },
      };
    }
    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Host seat controls are only available during an active expedition.',
        },
      };
    }

    const seatIdx = this.lobby.players.findIndex((p) =>
      p.assignedInvestigatorIds.includes(msg.investigatorId),
    );
    if (seatIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: `No seat found for ${msg.investigatorId}.`,
        },
      };
    }

    const seat = this.lobby.players[seatIdx]!;
    if (msg.mode === 'toggle_proxy') {
      const enable = seat.proxyByPlayerId !== msg.playerId;
      return this.handleProxySeat({
        protocolVersion: PROTOCOL_VERSION,
        type: 'PROXY_SEAT_REQUEST',
        playerId: msg.playerId,
        investigatorId: msg.investigatorId,
        enable,
      });
    }

    if (msg.mode === 'assign_bot' || msg.mode === 'release_bot') {
      return this.assignBotToSeatInGame(msg.investigatorId, msg.mode === 'assign_bot');
    }

    // mode === 'release_seat'
    if (seat.playerId === this.lobby.hostPlayerId) {
      return this.handleStepAway({
        protocolVersion: PROTOCOL_VERSION,
        type: 'STEP_AWAY_REQUEST',
        playerId: msg.playerId,
      });
    }

    const timestamp = this.now();
    const primaryInv = seat.assignedInvestigatorIds[0] ?? msg.investigatorId;
    const oldPlayerId = seat.playerId;
    const wasRealParticipant = !oldPlayerId.startsWith('vacant_');

    const nextPlayers = this.lobby.players.map((p, idx) => {
      if (idx === seatIdx) {
        return {
          ...p,
          playerId: `vacant_${primaryInv}_${timestamp}`,
          peerId: null,
          isHost: false,
          connectionStatus: 'offline' as const,
          openForClaim: true,
          proxyByPlayerId: null,
          lastOwnerPlayerId: wasRealParticipant ? oldPlayerId : (p.lastOwnerPlayerId ?? null),
          latencyMs: null,
        };
      }
      if (wasRealParticipant && p.proxyByPlayerId === oldPlayerId) {
        return { ...p, proxyByPlayerId: null };
      }
      return p;
    });

    let nextSpecs = [...this.getSpectators()];
    if (wasRealParticipant && seat.connectionStatus !== 'offline') {
      nextSpecs = [
        ...nextSpecs.filter((s) => s.playerId !== oldPlayerId),
        {
          playerId: oldPlayerId,
          peerId: seat.peerId,
          name: seat.name,
          isHost: false,
          connected: seat.connectionStatus === 'connected',
          connectedAt: timestamp,
          lastSeenAt: seat.lastSeenAt,
          latencyMs: seat.latencyMs,
        },
      ];
    }

    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Authoritative Keeper / Game Master global override handler.
   * Strictly verifies `gmHashProof` against the host's expected GM SHA-256 digest
   * before mutating seats, spectator roles, proxies, global control, undo toggle,
   * or announcing a clean host handoff.
   */
  handleGmCommand(msg: GmCommandRequestMessage): GmCommandResult {
    if (!verifyGmHashProof(msg.gmHashProof, this.expectedGmHash)) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'invalid_gm_proof',
          message: 'Keeper/GM override rejected: invalid authorization.',
        },
      };
    }

    const timestamp = this.now();
    const { command } = msg;

    switch (command.kind) {
      case 'swap_seats': {
        if (command.investigatorA === command.investigatorB) {
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }
        if (this.lobby.phase === 'lobby') {
          const idxA = this.lobby.players.findIndex(
            (p) => p.selectedInvestigatorId === command.investigatorA,
          );
          const idxB = this.lobby.players.findIndex(
            (p) => p.selectedInvestigatorId === command.investigatorB,
          );
          if (idxA < 0 && idxB < 0) {
            return {
              ok: false,
              error: {
                protocolVersion: PROTOCOL_VERSION,
                type: 'ERROR_NOTICE',
                code: 'seat_not_found',
                message: 'Neither investigator is currently selected in the lobby.',
              },
            };
          }
          const nextPlayers = this.lobby.players.map((p, idx) => {
            if (idx === idxA) {
              return { ...p, selectedInvestigatorId: command.investigatorB, lastSeenAt: timestamp };
            }
            if (idx === idxB) {
              return { ...p, selectedInvestigatorId: command.investigatorA, lastSeenAt: timestamp };
            }
            return p;
          });
          this.touchLobby({ players: nextPlayers });
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }

        const idxA = this.lobby.players.findIndex((p) =>
          p.assignedInvestigatorIds.includes(command.investigatorA),
        );
        const idxB = this.lobby.players.findIndex((p) =>
          p.assignedInvestigatorIds.includes(command.investigatorB),
        );
        if (idxA < 0 || idxB < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: 'One or both investigators are not active in this expedition.',
            },
          };
        }
        if (idxA === idxB) {
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }
        const nextPlayers = this.lobby.players.map((p, idx) => {
          if (idx === idxA) {
            const swapped = p.assignedInvestigatorIds.map((id) =>
              id === command.investigatorA ? command.investigatorB : id,
            );
            return {
              ...p,
              selectedInvestigatorId: swapped[0] ?? p.selectedInvestigatorId,
              assignedInvestigatorIds: swapped,
              proxyByPlayerId: null,
            };
          }
          if (idx === idxB) {
            const swapped = p.assignedInvestigatorIds.map((id) =>
              id === command.investigatorB ? command.investigatorA : id,
            );
            return {
              ...p,
              selectedInvestigatorId: swapped[0] ?? p.selectedInvestigatorId,
              assignedInvestigatorIds: swapped,
              proxyByPlayerId: null,
            };
          }
          return p;
        });
        this.touchLobby({ players: nextPlayers });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'assign_spectator_to_seat': {
        const currentSpecs = this.getSpectators();
        const specIdx = currentSpecs.findIndex((s) => s.playerId === command.spectatorPlayerId);
        const existingSeatIdx = this.lobby.players.findIndex(
          (p) => p.playerId === command.spectatorPlayerId,
        );
        if (specIdx < 0 && existingSeatIdx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'unknown_participant',
              message: 'Target spectator/participant is not in this room.',
            },
          };
        }

        if (this.lobby.phase === 'lobby') {
          let nextSpecs = [...currentSpecs];
          let nextPlayers = this.lobby.players.map((p) =>
            p.selectedInvestigatorId === command.investigatorId
              ? { ...p, selectedInvestigatorId: null }
              : p,
          );
          if (specIdx >= 0) {
            const spec = currentSpecs[specIdx]!;
            nextSpecs = currentSpecs.filter((s) => s.playerId !== spec.playerId);
            if (nextPlayers.length >= MAX_SEATED_PLAYERS) {
              const evictIdx = nextPlayers.findIndex((p) => !p.isHost);
              if (evictIdx >= 0) {
                const evicted = nextPlayers[evictIdx]!;
                nextPlayers.splice(evictIdx, 1);
                nextSpecs.push({
                  playerId: evicted.playerId,
                  peerId: evicted.peerId,
                  name: evicted.name,
                  isHost: evicted.isHost,
                  connected: evicted.connectionStatus !== 'offline',
                  connectedAt: timestamp,
                  lastSeenAt: evicted.lastSeenAt,
                  latencyMs: evicted.latencyMs,
                });
              }
            }
            nextPlayers.push({
              playerId: spec.playerId,
              peerId: spec.peerId,
              name: spec.name,
              isHost: Boolean(spec.isHost || spec.playerId === this.lobby.hostPlayerId),
              ready: Boolean(spec.isHost || spec.playerId === this.lobby.hostPlayerId),
              selectedInvestigatorId: command.investigatorId,
              assignedInvestigatorIds: [],
              connectionStatus: spec.connected ? 'connected' : 'offline',
              lastSeenAt: timestamp,
              latencyMs: spec.latencyMs,
            });
          } else if (existingSeatIdx >= 0) {
            nextPlayers[existingSeatIdx] = {
              ...nextPlayers[existingSeatIdx]!,
              selectedInvestigatorId: command.investigatorId,
              lastSeenAt: timestamp,
            };
          }
          this.touchLobby({
            players: nextPlayers,
            spectators: nextSpecs,
            targetPlayerCount: clampPlayerCount(
              Math.max(this.lobby.targetPlayerCount, nextPlayers.length),
            ),
          });
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }

        const targetSeatIdx = this.lobby.players.findIndex((p) =>
          p.assignedInvestigatorIds.includes(command.investigatorId),
        );
        if (targetSeatIdx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: `No investigator seat found for ${command.investigatorId}.`,
            },
          };
        }

        const targetSeat = this.lobby.players[targetSeatIdx]!;
        if (targetSeat.playerId === command.spectatorPlayerId && targetSeat.openForClaim !== true) {
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }

        let assigneeName = 'Investigator';
        let assigneePeerId: string | null = null;
        let assigneeIsHost = command.spectatorPlayerId === this.lobby.hostPlayerId;
        let assigneeConnected = true;
        let assigneeLatency: number | null = assigneeIsHost ? 0 : null;

        let nextSpecs = currentSpecs.filter((s) => s.playerId !== command.spectatorPlayerId);
        const nextPlayers = [...this.lobby.players];

        if (specIdx >= 0) {
          const spec = currentSpecs[specIdx]!;
          assigneeName = spec.name;
          assigneePeerId = spec.peerId;
          assigneeIsHost = assigneeIsHost || Boolean(spec.isHost);
          assigneeConnected = spec.connected;
          assigneeLatency = spec.latencyMs;
        } else if (existingSeatIdx >= 0) {
          const prevSeat = this.lobby.players[existingSeatIdx]!;
          assigneeName = prevSeat.name;
          assigneePeerId = prevSeat.peerId;
          assigneeIsHost = assigneeIsHost || prevSeat.isHost;
          assigneeConnected = prevSeat.connectionStatus !== 'offline';
          assigneeLatency = prevSeat.latencyMs;
          const prevPrimary = prevSeat.assignedInvestigatorIds[0] ?? 'seat';
          nextPlayers[existingSeatIdx] = {
            ...prevSeat,
            playerId: `vacant_${prevPrimary}_${timestamp}`,
            peerId: null,
            isHost: false,
            connectionStatus: 'offline',
            openForClaim: true,
            proxyByPlayerId: null,
            lastOwnerPlayerId: command.spectatorPlayerId,
            latencyMs: null,
          };
        }

        const displacedId = targetSeat.playerId;
        const hadRealOccupant =
          !displacedId.startsWith('vacant_') && displacedId !== command.spectatorPlayerId;
        if (hadRealOccupant) {
          nextSpecs = [
            ...nextSpecs.filter((s) => s.playerId !== displacedId),
            {
              playerId: displacedId,
              peerId: targetSeat.peerId,
              name: targetSeat.name,
              isHost: targetSeat.isHost || displacedId === this.lobby.hostPlayerId,
              connected: targetSeat.connectionStatus !== 'offline',
              connectedAt: timestamp,
              lastSeenAt: targetSeat.lastSeenAt,
              latencyMs: targetSeat.latencyMs,
            },
          ];
          for (let i = 0; i < nextPlayers.length; i += 1) {
            if (nextPlayers[i]!.proxyByPlayerId === displacedId) {
              nextPlayers[i] = { ...nextPlayers[i]!, proxyByPlayerId: null };
            }
          }
        }

        nextPlayers[targetSeatIdx] = {
          ...targetSeat,
          playerId: command.spectatorPlayerId,
          peerId: assigneePeerId,
          name: assigneeName,
          isHost: assigneeIsHost,
          connectionStatus: assigneeConnected ? 'connected' : 'offline',
          openForClaim: false,
          proxyByPlayerId: null,
          lastOwnerPlayerId: command.spectatorPlayerId,
          lastSeenAt: timestamp,
          latencyMs: assigneeLatency,
        };

        this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'move_seat_to_spectator': {
        if (this.lobby.phase === 'lobby') {
          const idx = this.lobby.players.findIndex(
            (p) => p.selectedInvestigatorId === command.investigatorId,
          );
          if (idx < 0) {
            return {
              ok: false,
              error: {
                protocolVersion: PROTOCOL_VERSION,
                type: 'ERROR_NOTICE',
                code: 'seat_not_found',
                message: `No lobby player has selected ${command.investigatorId}.`,
              },
            };
          }
          const seat = this.lobby.players[idx]!;
          const nextPlayers = this.lobby.players.filter((_, i) => i !== idx);
          const nextSpecs: SpectatorPeer[] = [
            ...this.getSpectators().filter((s) => s.playerId !== seat.playerId),
            {
              playerId: seat.playerId,
              peerId: seat.peerId,
              name: seat.name,
              isHost: seat.isHost || seat.playerId === this.lobby.hostPlayerId,
              connected: seat.connectionStatus !== 'offline',
              connectedAt: timestamp,
              lastSeenAt: seat.lastSeenAt,
              latencyMs: seat.latencyMs,
            },
          ];
          this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
          return { ok: true, broadcastLobby: this.buildLobbyMessage() };
        }

        const seatIdx = this.lobby.players.findIndex((p) =>
          p.assignedInvestigatorIds.includes(command.investigatorId),
        );
        if (seatIdx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: `No investigator seat found for ${command.investigatorId}.`,
            },
          };
        }

        const seat = this.lobby.players[seatIdx]!;
        const oldPlayerId = seat.playerId;
        const wasReal = !oldPlayerId.startsWith('vacant_');
        const primaryInv = seat.assignedInvestigatorIds[0] ?? command.investigatorId;

        const nextPlayers = this.lobby.players.map((p, idx) => {
          if (idx === seatIdx) {
            return {
              ...p,
              playerId: `vacant_${primaryInv}_${timestamp}`,
              peerId: null,
              isHost: false,
              connectionStatus: 'offline' as const,
              openForClaim: true,
              proxyByPlayerId: null,
              lastOwnerPlayerId: wasReal ? oldPlayerId : (p.lastOwnerPlayerId ?? null),
              latencyMs: null,
            };
          }
          if (wasReal && p.proxyByPlayerId === oldPlayerId) {
            return { ...p, proxyByPlayerId: null };
          }
          return p;
        });

        let nextSpecs = [...this.getSpectators()];
        if (wasReal) {
          nextSpecs = [
            ...nextSpecs.filter((s) => s.playerId !== oldPlayerId),
            {
              playerId: oldPlayerId,
              peerId: seat.peerId,
              name: seat.name,
              isHost: seat.isHost || oldPlayerId === this.lobby.hostPlayerId,
              connected: seat.connectionStatus !== 'offline',
              connectedAt: timestamp,
              lastSeenAt: seat.lastSeenAt,
              latencyMs: seat.latencyMs,
            },
          ];
        }

        this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'set_seat_proxy': {
        if (this.lobby.phase !== 'in_game' || this.state === null) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'not_in_game',
              message: 'Seat proxy override requires an active expedition.',
            },
          };
        }
        const seatIdx = this.lobby.players.findIndex((p) =>
          p.assignedInvestigatorIds.includes(command.investigatorId),
        );
        if (seatIdx < 0) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: `No investigator seat found for ${command.investigatorId}.`,
            },
          };
        }
        if (command.proxyPlayerId !== null) {
          const isKnown =
            command.proxyPlayerId === this.lobby.hostPlayerId ||
            this.lobby.players.some((p) => p.playerId === command.proxyPlayerId) ||
            this.getSpectators().some((s) => s.playerId === command.proxyPlayerId);
          if (!isKnown) {
            return {
              ok: false,
              error: {
                protocolVersion: PROTOCOL_VERSION,
                type: 'ERROR_NOTICE',
                code: 'unknown_participant',
                message: 'Selected proxy peer is not present in this room.',
              },
            };
          }
        }
        const nextPlayers = [...this.lobby.players];
        nextPlayers[seatIdx] = {
          ...this.lobby.players[seatIdx]!,
          proxyByPlayerId: command.proxyPlayerId,
        };
        this.touchLobby({ players: nextPlayers });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'set_seat_bot': {
        return this.assignBotToSeatInGame(command.investigatorId, command.isBot);
      }

      case 'set_gm_control_all': {
        const existing = this.lobby.gmControlAllPlayerIds ?? [];
        const nextIds = command.enabled
          ? existing.includes(msg.playerId)
            ? existing
            : [...existing, msg.playerId]
          : existing.filter((id) => id !== msg.playerId);
        this.touchLobby({ gmControlAllPlayerIds: nextIds });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'set_allow_undo': {
        if (!command.allowUndo) {
          this.undoStack = [];
          this.undoLockedReasonForTurn = null;
        }
        this.touchLobby({ allowUndo: command.allowUndo });
        return { ok: true, broadcastLobby: this.buildLobbyMessage() };
      }

      case 'announce_host_handoff': {
        const targetCode = normalizeRoomCode(command.newRoomCode);
        return {
          ok: true,
          broadcastLobby: this.buildLobbyMessage(),
          hostMigrationNotice: {
            protocolVersion: PROTOCOL_VERSION,
            type: 'HOST_MIGRATION_NOTICE',
            newRoomCode: targetCode,
            newHostPlayerId: command.newHostPlayerId,
            stateSeq: this.stateSeq,
          },
        };
      }
    }
  }

  /**
   * Mid-game AI Bot seat takeover (`enable=true`) or release (`enable=false`).
   * Keeps `openForClaim: true` and preserves `lastOwnerPlayerId` so a returning
   * friend automatically reclaims their seat on rejoin (or via 1-tap Claim Seat).
   */
  private assignBotToSeatInGame(
    investigatorId: InvestigatorId,
    enable: boolean,
  ): SeatMutationResult {
    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_game',
          message: 'Mid-game bot assignment requires an active expedition.',
        },
      };
    }
    const seatIdx = this.lobby.players.findIndex((p) =>
      p.assignedInvestigatorIds.includes(investigatorId),
    );
    if (seatIdx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: `No investigator seat found for ${investigatorId}.`,
        },
      };
    }
    const timestamp = this.now();
    const seat = this.lobby.players[seatIdx]!;
    const primaryInv = seat.assignedInvestigatorIds[0] ?? investigatorId;
    const invName = INVESTIGATORS[primaryInv]?.name ?? primaryInv;
    const oldPlayerId = seat.playerId;
    const wasRealHuman =
      !seat.isBot && !oldPlayerId.startsWith('vacant_') && !oldPlayerId.startsWith('bot_');

    let nextSpecs = [...this.getSpectators()];
    if (enable && wasRealHuman && seat.connectionStatus !== 'offline') {
      nextSpecs = [
        ...nextSpecs.filter((s) => s.playerId !== oldPlayerId),
        {
          playerId: oldPlayerId,
          peerId: seat.peerId,
          name: seat.name,
          isHost: seat.isHost || oldPlayerId === this.lobby.hostPlayerId,
          connected: seat.connectionStatus === 'connected',
          connectedAt: timestamp,
          lastSeenAt: seat.lastSeenAt,
          latencyMs: seat.latencyMs,
        },
      ];
    }

    const nextPlayers = this.lobby.players.map((p, idx) => {
      if (idx === seatIdx) {
        if (enable) {
          return {
            ...p,
            playerId: `bot_${primaryInv}_${timestamp}`,
            peerId: null,
            name: `Bot · ${invName}`,
            isHost: false,
            isBot: true,
            ready: true,
            connectionStatus: 'connected' as const,
            openForClaim: true,
            proxyByPlayerId: null,
            lastOwnerPlayerId: wasRealHuman ? oldPlayerId : (p.lastOwnerPlayerId ?? null),
            lastSeenAt: timestamp,
            latencyMs: 0,
          };
        }
        return {
          ...p,
          playerId: `vacant_${primaryInv}_${timestamp}`,
          peerId: null,
          name: invName,
          isHost: false,
          isBot: false,
          connectionStatus: 'offline' as const,
          openForClaim: true,
          proxyByPlayerId: null,
          lastOwnerPlayerId: wasRealHuman ? oldPlayerId : (p.lastOwnerPlayerId ?? null),
          latencyMs: null,
        };
      }
      if (enable && wasRealHuman && p.proxyByPlayerId === oldPlayerId) {
        return { ...p, proxyByPlayerId: null };
      }
      return p;
    });

    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Lobby helper: adds an AI Bot teammate seat (online rooms, up to 4 total seats).
   */
  addBotSeat(
    actorPlayerId: string,
    investigatorId?: InvestigatorId | null,
  ): SeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the host can add Bot investigators.',
        },
      };
    }
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_lobby',
          message: 'Add bots in the lobby, or use Assign Bot mid-game.',
        },
      };
    }
    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      if (this.localSeats.length >= MAX_SEATED_PLAYERS) {
        return {
          ok: false,
          error: {
            protocolVersion: PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'seats_full',
            message: 'Maximum of 4 investigators reached.',
          },
        };
      }
      const nextSeats: LocalSeatDraft[] = [
        ...this.localSeats,
        {
          name: investigatorId ? `Bot · ${INVESTIGATORS[investigatorId]?.name ?? investigatorId}` : `AI Bot #${this.localSeats.length + 1}`,
          investigatorId: investigatorId ?? null,
          isBot: true,
        },
      ];
      const msg = this.setLocalSeats(nextSeats);
      return { ok: true, broadcastLobby: msg ?? this.buildLobbyMessage() };
    }
    if (this.lobby.players.length >= MAX_SEATED_PLAYERS) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seats_full',
          message: 'All 4 investigator seats are already filled.',
        },
      };
    }
    const timestamp = this.now();
    const taken = new Set(
      this.lobby.players
        .map((p) => p.selectedInvestigatorId)
        .filter((id): id is InvestigatorId => id !== null),
    );
    const chosenRole =
      investigatorId && !taken.has(investigatorId)
        ? investigatorId
        : (INVESTIGATOR_IDS.find((id) => !taken.has(id)) ?? null);
    const botIndex = this.lobby.players.filter((p) => p.isBot).length + 1;
    const botPlayer: LobbyPlayer = {
      playerId: `bot_lobby_${botIndex}_${timestamp}`,
      peerId: null,
      name: chosenRole ? `Bot · ${INVESTIGATORS[chosenRole].name}` : `AI Bot #${botIndex}`,
      isHost: false,
      isBot: true,
      ready: true,
      selectedInvestigatorId: chosenRole,
      assignedInvestigatorIds: [],
      connectionStatus: 'connected',
      lastSeenAt: timestamp,
      latencyMs: 0,
    };
    const nextPlayers = [...this.lobby.players, botPlayer];
    this.touchLobby({
      players: nextPlayers,
      targetPlayerCount: clampPlayerCount(Math.max(this.lobby.targetPlayerCount, nextPlayers.length)),
    });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Lobby helper: removes a Bot seat cleanly by playerId.
   */
  removeBotSeat(actorPlayerId: string, botPlayerId: string): SeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the host can remove Bot investigators.',
        },
      };
    }
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_lobby',
          message: 'Bot seats can only be removed in the lobby.',
        },
      };
    }
    const target = this.lobby.players.find((p) => p.playerId === botPlayerId && p.isBot);
    if (!target) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: 'Bot seat not found.',
        },
      };
    }
    const nextPlayers = this.lobby.players.filter((p) => p.playerId !== botPlayerId);
    this.touchLobby({
      players: nextPlayers,
      targetPlayerCount: clampPlayerCount(Math.max(2, nextPlayers.length)),
    });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  /**
   * Lobby helper: toggles `isBot` on a Local/Solo seat index or Online `playerId`.
   */
  setSeatBot(
    actorPlayerId: string,
    seatIndexOrPlayerId: number | string,
    isBot: boolean,
  ): SeatMutationResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'host_only',
          message: 'Only the host can configure Bot seats.',
        },
      };
    }
    if (this.lobby.phase !== 'lobby') {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'not_in_lobby',
          message: 'Use Assign Bot mid-game to toggle bots after launch.',
        },
      };
    }
    if (typeof seatIndexOrPlayerId === 'number') {
      if (this.lobby.mode !== 'solo' && this.lobby.mode !== 'local') {
        const target = this.lobby.players[seatIndexOrPlayerId];
        if (!target) {
          return {
            ok: false,
            error: {
              protocolVersion: PROTOCOL_VERSION,
              type: 'ERROR_NOTICE',
              code: 'seat_not_found',
              message: 'Seat index out of bounds.',
            },
          };
        }
        return this.setSeatBot(actorPlayerId, target.playerId, isBot);
      }
      if (seatIndexOrPlayerId < 0 || seatIndexOrPlayerId >= this.localSeats.length) {
        return {
          ok: false,
          error: {
            protocolVersion: PROTOCOL_VERSION,
            type: 'ERROR_NOTICE',
            code: 'seat_not_found',
            message: 'Seat index out of bounds.',
          },
        };
      }
      const nextSeats = this.localSeats.map((s, idx) =>
        idx === seatIndexOrPlayerId
          ? {
              ...s,
              isBot,
              name: isBot
                ? s.name.startsWith('Bot')
                  ? s.name
                  : `Bot · ${s.investigatorId ? INVESTIGATORS[s.investigatorId].name : `Seat ${idx + 1}`}`
                : s.name.startsWith('Bot')
                  ? `Investigator ${idx + 1}`
                  : s.name,
            }
          : s,
      );
      const msg = this.setLocalSeats(nextSeats);
      return { ok: true, broadcastLobby: msg ?? this.buildLobbyMessage() };
    }

    const idx = this.lobby.players.findIndex((p) => p.playerId === seatIndexOrPlayerId);
    if (idx < 0) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'seat_not_found',
          message: 'Seat not found.',
        },
      };
    }
    const current = this.lobby.players[idx]!;
    if (current.isHost && isBot) {
      return {
        ok: false,
        error: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'cannot_bot_host',
          message: 'Switch Host to Spectator and add Bot seats for an all-bot match.',
        },
      };
    }
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = {
      ...current,
      isBot,
      ready: isBot ? true : current.ready,
    };
    this.touchLobby({ players: nextPlayers });
    return { ok: true, broadcastLobby: this.buildLobbyMessage() };
  }

  handleLobbyUpdate(msg: LobbyUpdateRequestMessage): LobbyStateMessage | null {
    if (this.lobby.phase !== 'lobby') {
      return null;
    }
    const idx = this.lobby.players.findIndex((p) => p.playerId === msg.playerId);
    if (idx < 0) {
      // Allow spectators to update their display name cleanly while ignoring seat-only fields.
      const specIdx = this.getSpectators().findIndex((s) => s.playerId === msg.playerId);
      if (specIdx >= 0 && msg.name !== undefined) {
        const currentSpecs = [...this.getSpectators()];
        const current = currentSpecs[specIdx]!;
        currentSpecs[specIdx] = {
          ...current,
          name: sanitizePlayerName(msg.name, current.name),
          lastSeenAt: this.now(),
        };
        this.touchLobby({ spectators: currentSpecs });
        return this.buildLobbyMessage();
      }
      return null;
    }
    const current = this.lobby.players[idx]!;
    let nextSelected = current.selectedInvestigatorId;

    if (msg.selectedInvestigatorId !== undefined) {
      if (msg.selectedInvestigatorId === null) {
        nextSelected = null;
      } else {
        const takenByOther = this.lobby.players.some(
          (p) => p.playerId !== msg.playerId && p.selectedInvestigatorId === msg.selectedInvestigatorId,
        );
        if (!takenByOther) {
          nextSelected = msg.selectedInvestigatorId;
        }
      }
    }

    const updated: LobbyPlayer = {
      ...current,
      name: msg.name !== undefined ? sanitizePlayerName(msg.name, current.name) : current.name,
      ready: msg.ready !== undefined ? (current.isHost ? true : msg.ready) : current.ready,
      selectedInvestigatorId: nextSelected,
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
      readonly difficulty?: Difficulty;
      readonly targetPlayerCount?: PlayerCount;
      readonly seed?: number | null;
      readonly allowUndo?: boolean;
      readonly winnableDealsOnly?: boolean;
    },
  ): LobbyStateMessage | null {
    if (actorPlayerId !== this.lobby.hostPlayerId || this.lobby.phase !== 'lobby') {
      return null;
    }
    const nextCount =
      patch.targetPlayerCount !== undefined
        ? clampPlayerCount(Math.max(patch.targetPlayerCount, this.lobby.players.length))
        : this.lobby.targetPlayerCount;

    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      this.resizeLocalSeats(nextCount);
    }

    this.touchLobby({
      difficulty: patch.difficulty ?? this.lobby.difficulty,
      targetPlayerCount: nextCount,
      seed: patch.seed !== undefined ? patch.seed : this.lobby.seed,
      allowUndo: patch.allowUndo !== undefined ? patch.allowUndo : (this.lobby.allowUndo ?? true),
      winnableDealsOnly:
        patch.winnableDealsOnly !== undefined
          ? patch.winnableDealsOnly
          : (this.lobby.winnableDealsOnly ?? true),
    });
    return this.buildLobbyMessage();
  }

  setLocalSeats(seats: readonly LocalSeatDraft[]): LobbyStateMessage | null {
    if (this.lobby.mode !== 'solo' && this.lobby.mode !== 'local') {
      return null;
    }
    if (this.lobby.phase !== 'lobby') {
      return null;
    }
    const count = clampPlayerCount(seats.length);
    const trimmed: LocalSeatDraft[] = [];
    const seen = new Set<InvestigatorId>();
    for (let i = 0; i < count; i += 1) {
      const seat = seats[i];
      const inv = seat?.investigatorId && !seen.has(seat.investigatorId) ? seat.investigatorId : null;
      if (inv) {
        seen.add(inv);
      }
      trimmed.push({
        name: sanitizePlayerName(seat?.name ?? `Investigator ${i + 1}`, `Investigator ${i + 1}`),
        investigatorId: inv,
        isBot: seat?.isBot,
      });
    }
    this.localSeats = trimmed;
    this.touchLobby({ targetPlayerCount: count });
    return this.buildLobbyMessage();
  }

  private resizeLocalSeats(targetCount: PlayerCount): void {
    const next: LocalSeatDraft[] = [];
    const hostName = this.lobby.players[0]?.name ?? 'Investigator';
    for (let i = 0; i < targetCount; i += 1) {
      const existing = this.localSeats[i];
      if (existing) {
        next.push(existing);
      } else {
        next.push({
          name: this.lobby.mode === 'solo' ? `${hostName} #${i + 1}` : `Investigator ${i + 1}`,
          investigatorId: null,
        });
      }
    }
    this.localSeats = next;
  }

  startGame(
    actorPlayerId: string,
    options: { readonly seed?: number; readonly force?: boolean } = {},
  ): StartGameResult {
    if (actorPlayerId !== this.lobby.hostPlayerId) {
      return { ok: false, reason: 'Only the host can begin the expedition.' };
    }
    if (this.lobby.phase !== 'lobby') {
      return { ok: false, reason: 'A game is already underway in this room.' };
    }

    const explicitSeed = options.seed ?? this.lobby.seed;
    const rawSeed =
      explicitSeed ??
      ((this.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0 || 1926);

    let setupPlayers: SetupPlayerConfig[];
    let nextLobbyPlayers: LobbyPlayer[];
    let nextSpectators: readonly SpectatorPeer[] = this.getSpectators();
    let chosenIds: readonly InvestigatorId[];

    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      const count = this.lobby.targetPlayerCount;
      if (this.localSeats.length !== count) {
        this.resizeLocalSeats(count);
      }
      chosenIds = pickDistinctInvestigators(
        this.localSeats.map((s) => s.investigatorId),
        rawSeed,
      );
      const anyBots = this.localSeats.some((s) => s.isBot === true);
      setupPlayers = chosenIds.map((investigatorId, idx) => {
        const draft = this.localSeats[idx];
        const fallbackName = draft?.isBot
          ? `Bot · ${INVESTIGATORS[investigatorId].name}`
          : `Investigator ${idx + 1}`;
        return {
          investigatorId,
          displayName: draft?.name ?? fallbackName,
        };
      });
      const host = this.lobby.players[0]!;
      if (!anyBots) {
        nextLobbyPlayers = [
          {
            ...host,
            ready: true,
            assignedInvestigatorIds: chosenIds,
          },
        ];
      } else {
        const timestamp = this.now();
        const humanIds: InvestigatorId[] = [];
        const botPlayers: LobbyPlayer[] = [];
        chosenIds.forEach((invId, idx) => {
          const draft = this.localSeats[idx];
          if (draft?.isBot) {
            botPlayers.push({
              playerId: `bot_${idx}_${invId}`,
              peerId: null,
              name: draft.name || `Bot · ${INVESTIGATORS[invId].name}`,
              isHost: false,
              isBot: true,
              ready: true,
              selectedInvestigatorId: invId,
              assignedInvestigatorIds: [invId],
              connectionStatus: 'connected',
              lastSeenAt: timestamp,
              latencyMs: 0,
            });
          } else {
            humanIds.push(invId);
          }
        });
        if (humanIds.length > 0) {
          nextLobbyPlayers = [
            {
              ...host,
              ready: true,
              isBot: false,
              assignedInvestigatorIds: humanIds,
            },
            ...botPlayers,
          ];
        } else {
          // All-Bot Spectate Match: local user watches live as Host Spectator while Bots play all seats!
          nextLobbyPlayers = botPlayers;
          nextSpectators = [
            ...nextSpectators.filter((s) => s.playerId !== host.playerId),
            {
              playerId: host.playerId,
              peerId: null,
              name: host.name,
              isHost: true,
              connected: true,
              connectedAt: timestamp,
              lastSeenAt: timestamp,
              latencyMs: 0,
            },
          ];
        }
      }
    } else {
      const connectedPlayers = this.lobby.players.filter((p) => p.connectionStatus !== 'offline');
      if (connectedPlayers.length < 2) {
        return {
          ok: false,
          reason: 'At least 2 connected players (or Bot teammates) are required for an online room (or choose Solo mode).',
        };
      }
      if (!options.force) {
        const unready = connectedPlayers.filter((p) => !p.isHost && !p.isBot && !p.ready);
        if (unready.length > 0) {
          return {
            ok: false,
            reason: `Waiting for ${unready.map((p) => p.name).join(', ')} to mark ready.`,
          };
        }
      }

      const investigatorCount = clampPlayerCount(
        Math.max(connectedPlayers.length, this.lobby.targetPlayerCount),
      );
      const desiredSlots: (InvestigatorId | null)[] = [];
      for (let i = 0; i < investigatorCount; i += 1) {
        const owner = connectedPlayers[i];
        desiredSlots.push(owner ? owner.selectedInvestigatorId : null);
      }
      chosenIds = pickDistinctInvestigators(desiredSlots, rawSeed);
      const assignmentsByPlayer = new Map<string, InvestigatorId[]>();
      for (const p of connectedPlayers) {
        assignmentsByPlayer.set(p.playerId, []);
      }

      setupPlayers = chosenIds.map((investigatorId, idx) => {
        const owner = connectedPlayers[idx % connectedPlayers.length]!;
        assignmentsByPlayer.get(owner.playerId)!.push(investigatorId);
        const multiCount = assignmentsByPlayer.get(owner.playerId)!.length;
        const displayName =
          investigatorCount > connectedPlayers.length && multiCount > 1
            ? `${owner.name} (${multiCount})`
            : owner.name;
        return { investigatorId, displayName };
      });

      nextLobbyPlayers = connectedPlayers.map((p) => ({
        ...p,
        assignedInvestigatorIds: assignmentsByPlayer.get(p.playerId) ?? [],
      }));
    }

    const seed =
      explicitSeed !== null
        ? explicitSeed
        : this.lobby.winnableDealsOnly !== false && this.engine.pickWinnableSeed
          ? this.engine.pickWinnableSeed({
              difficulty: this.lobby.difficulty,
              playerCount: clampPlayerCount(chosenIds.length),
              investigators: chosenIds,
              baseSeed: rawSeed,
            })
          : rawSeed;

    const setupConfig: SetupConfig = {
      seed,
      difficulty: this.lobby.difficulty,
      players: setupPlayers,
    };

    const stepResult = this.engine.createGame(setupConfig);
    this.state = stepResult.state;
    this.stateSeq = 1;
    this.gameId = generateAuthoritativeGameId(this.now());
    this.eventHistory = [...stepResult.events];
    this.actionLog = [];
    this.undoStack = [];
    this.undoLockedReasonForTurn = null;
    this.recentRequestIds = [];
    this.recentRequestIdSet.clear();

    this.touchLobby({
      phase: 'in_game',
      seed,
      gameId: this.gameId,
      players: nextLobbyPlayers,
      spectators: nextSpectators,
    });

    return {
      ok: true,
      lobbyMessage: this.buildLobbyMessage(),
      stateUpdate: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'STATE_UPDATE',
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: stepResult.events,
        undoStatus: this.getUndoStatus(),
        actedByPlayerId: actorPlayerId,
      },
    };
  }

  handleActionRequest(msg: ActionRequestMessage): ActionHandlingResult {
    const reject = (code: ActionRejectionCode, reason: string): ActionHandlingResult => ({
      ok: false,
      rejected: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'ACTION_REJECTED',
        requestId: msg.requestId,
        seq: msg.seq,
        code,
        reason,
        authoritativeStateSeq: this.stateSeq,
      },
    });

    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return reject('not_in_game', 'No active game is currently in progress.');
    }

    // Exact duplicate requestId within recent ring buffer -> idempotent silent ack (zero double move!).
    if (msg.requestId && this.recentRequestIdSet.has(msg.requestId)) {
      return this.buildDuplicateAck(msg.requestId, msg.playerId);
    }

    if (msg.expectedStateSeq !== undefined && msg.expectedStateSeq < this.stateSeq) {
      return reject(
        'stale_state',
        `Action expected state #${msg.expectedStateSeq}, but host is at state #${this.stateSeq}. Resyncing.`,
      );
    }

    if (msg.seq !== this.stateSeq) {
      return reject(
        'stale_sequence',
        `Action targeted state #${msg.seq}, but host is at state #${this.stateSeq}.`,
      );
    }

    const senderPlayer = this.lobby.players.find((p) => p.playerId === msg.playerId);
    const isHostSender = msg.playerId === this.lobby.hostPlayerId;
    const isGmControlAll = (this.lobby.gmControlAllPlayerIds ?? []).includes(msg.playerId);
    const isSpectatorSender = this.isSpectator(msg.playerId);
    if (!senderPlayer && !isHostSender && !isGmControlAll) {
      if (isSpectatorSender) {
        return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
      }
      return reject('unauthorized_player', 'Unknown player cannot submit actions in this room.');
    }

    const actorReq = getActionActorRequirement(this.state, msg.action);

    if (this.lobby.mode === 'online_host') {
      if (actorReq.allowAnyAssignedPlayer) {
        // Collective team allocations (Shudde M'ell, Tsathoggua): any seated player, explicit proxy, GM control-all, or Host driving Bot seats
        const hasExplicitProxy = this.lobby.players.some((p) => p.proxyByPlayerId === msg.playerId);
        const hostDrivingBot = isHostSender && this.lobby.players.some((p) => p.isBot === true);
        if (!senderPlayer && !hasExplicitProxy && !isGmControlAll && !hostDrivingBot) {
          return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
        }
      } else {
        const requiredId = actorReq.requiredInvestigatorId;
        const botControlled = isInvestigatorBotControlled(this.lobby, requiredId);
        if (requiredId) {
          if (botControlled) {
            if (!isHostSender && !isGmControlAll) {
              return reject(
                'unauthorized_player',
                `${requiredId} is currently controlled by an AI Bot.`,
              );
            }
          } else if (!canPlayerControlInvestigator(this.lobby, msg.playerId, requiredId)) {
            if (isSpectatorSender && !senderPlayer) {
              return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
            }
            return reject(
              'unauthorized_player',
              `Action belongs to ${requiredId}, which is controlled by another investigator.`,
            );
          }
        }
      }
    }

    if (this.engine.validateAction) {
      const validationError = this.engine.validateAction(this.state, msg.action);
      if (validationError !== null) {
        return reject('illegal_action', validationError);
      }
    } else {
      const legalActorId = actorReq.requiredInvestigatorId ?? undefined;
      const legalActions = this.engine.getLegalActions(this.state, legalActorId);
      if (legalActions.length > 0 && !isActionInLegalList(msg.action, legalActions)) {
        return reject(
          'illegal_action',
          `Action '${msg.action.type}' is not currently legal under the Elder Seals rules.`,
        );
      }
    }

    try {
      const preState = this.state;
      const preEventsCount = this.eventHistory.length;
      const preActionLogCount = this.actionLog.length;
      const eligibleToCheckpoint =
        preState.turnPhase === 'actions' &&
        preState.pendingPromptQueue.length === 0 &&
        preState.outcome.status === 'ongoing';

      const result = this.engine.applyAction(preState, msg.action);
      this.state = result.state;
      this.stateSeq += 1;
      this.recordHandledRequestId(msg.requestId);
      if (result.events.length > 0) {
        this.eventHistory.push(...result.events);
      }
      this.actionLog.push({ action: msg.action, timestampMs: this.now() });

      const revealedOrRolled = triggersHiddenInfoOrRng(msg.action, result.events, result.state);
      const turnChanged =
        result.state.activePlayerIndex !== preState.activePlayerIndex ||
        result.state.turnNumber !== preState.turnNumber;
      const phaseExited = result.state.turnPhase !== 'actions';
      const promptOpened = result.state.pendingPromptQueue.length > 0;
      const gameEnded = result.state.outcome.status !== 'ongoing';

      if (this.lobby.allowUndo === false) {
        this.undoStack = [];
        this.undoLockedReasonForTurn = null;
      } else if (revealedOrRolled) {
        this.undoStack = [];
        this.undoLockedReasonForTurn = turnChanged || gameEnded ? null : UNDO_BLOCKED_AFTER_REVEAL;
      } else if (turnChanged || gameEnded) {
        this.undoStack = [];
        this.undoLockedReasonForTurn = null;
      } else if (!eligibleToCheckpoint || phaseExited || promptOpened) {
        this.undoStack = [];
        if (phaseExited) {
          this.undoLockedReasonForTurn = UNDO_BLOCKED_AFTER_REVEAL;
        }
      } else {
        this.undoStack.push({
          state: preState,
          eventsCount: preEventsCount,
          actionLogCount: preActionLogCount,
        });
      }

      return {
        ok: true,
        stateUpdate: {
          protocolVersion: PROTOCOL_VERSION,
          type: 'STATE_UPDATE',
          gameId: this.gameId,
          stateSeq: this.stateSeq,
          state: this.state,
          events: result.events,
          appliedAction: msg.action,
          undoStatus: this.getUndoStatus(),
          lastRequestId: msg.requestId,
          actedByPlayerId: msg.playerId,
        },
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Engine rejected action.';
      return reject('engine_error', message);
    }
  }

  handleUndoRequest(msg: UndoRequestMessage): ActionHandlingResult {
    const requestId = msg.requestId ?? `undo_${this.stateSeq}`;
    const seq = msg.seq ?? this.stateSeq;
    const reject = (code: ActionRejectionCode, reason: string): ActionHandlingResult => ({
      ok: false,
      rejected: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'ACTION_REJECTED',
        requestId,
        seq,
        code,
        reason,
        authoritativeStateSeq: this.stateSeq,
      },
    });

    if (this.lobby.allowUndo === false) {
      return reject('illegal_action', UNDO_BLOCKED_DISABLED);
    }

    if (this.lobby.phase !== 'in_game' || this.state === null) {
      return reject('not_in_game', 'No active game is currently in progress.');
    }

    if (msg.requestId && this.recentRequestIdSet.has(msg.requestId)) {
      return this.buildDuplicateAck(msg.requestId, msg.playerId);
    }

    if (msg.expectedStateSeq !== undefined && msg.expectedStateSeq < this.stateSeq) {
      return reject(
        'stale_state',
        `Undo expected state #${msg.expectedStateSeq}, but host is at state #${this.stateSeq}. Resyncing.`,
      );
    }

    if (msg.seq !== undefined && msg.seq !== this.stateSeq) {
      return reject(
        'stale_sequence',
        `Undo targeted state #${msg.seq}, but host is at state #${this.stateSeq}.`,
      );
    }

    const senderPlayer = this.lobby.players.find((p) => p.playerId === msg.playerId);
    const isHostSender = msg.playerId === this.lobby.hostPlayerId;
    const isGmControlAll = (this.lobby.gmControlAllPlayerIds ?? []).includes(msg.playerId);
    const isSpectatorSender = this.isSpectator(msg.playerId);
    if (!senderPlayer && !isHostSender && !isGmControlAll) {
      if (isSpectatorSender) {
        return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
      }
      return reject('unauthorized_player', 'Unknown player cannot undo in this room.');
    }

    if (this.lobby.mode === 'online_host') {
      const activeId = getActiveInvestigatorId(this.state);
      if (activeId && !canPlayerControlInvestigator(this.lobby, msg.playerId, activeId)) {
        if (isSpectatorSender && !senderPlayer) {
          return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
        }
        return reject(
          'unauthorized_player',
          'Only the active investigator (or their active proxy) may undo actions this turn.',
        );
      }
    }

    const checkpoint = this.undoStack.pop();
    if (!checkpoint) {
      const status = this.getUndoStatus();
      return reject('illegal_action', status.undoBlockedReason ?? UNDO_BLOCKED_EMPTY);
    }

    this.state = checkpoint.state;
    this.eventHistory = this.eventHistory.slice(0, checkpoint.eventsCount);
    this.actionLog = this.actionLog.slice(0, checkpoint.actionLogCount);
    this.stateSeq += 1;
    if (msg.requestId) {
      this.recordHandledRequestId(msg.requestId);
    }

    return {
      ok: true,
      stateUpdate: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'STATE_UPDATE',
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: [],
        undoApplied: true,
        eventHistoryLength: checkpoint.eventsCount,
        undoStatus: this.getUndoStatus(),
        lastRequestId: requestId,
        actedByPlayerId: msg.playerId,
      },
    };
  }

  handleResync(msg: ResyncRequestMessage): WelcomeMessage | null {
    const player = this.lobby.players.find((p) => p.playerId === msg.playerId);
    if (player) {
      return this.buildWelcome(player.playerId, 'player');
    }
    const spectator = this.getSpectators().find((s) => s.playerId === msg.playerId);
    if (spectator) {
      return this.buildWelcome(spectator.playerId, 'spectator');
    }
    return null;
  }

  handlePing(msg: PingMessage, peerId?: string): PongMessage {
    const now = this.now();
    const idx = this.lobby.players.findIndex(
      (p) => p.playerId === msg.playerId || (peerId !== undefined && p.peerId === peerId),
    );
    if (idx >= 0) {
      const current = this.lobby.players[idx]!;
      const nextPlayers = [...this.lobby.players];
      nextPlayers[idx] = {
        ...current,
        lastSeenAt: now,
        connectionStatus: 'connected',
      };
      this.lobby = { ...this.lobby, players: nextPlayers };
    } else {
      const specs = this.getSpectators();
      const specIdx = specs.findIndex(
        (s) => s.playerId === msg.playerId || (peerId !== undefined && s.peerId === peerId),
      );
      if (specIdx >= 0) {
        const current = specs[specIdx]!;
        const nextSpecs = [...specs];
        nextSpecs[specIdx] = {
          ...current,
          lastSeenAt: now,
          connected: true,
        };
        this.lobby = { ...this.lobby, spectators: nextSpecs };
      }
    }
    return {
      protocolVersion: PROTOCOL_VERSION,
      type: 'PONG',
      sentAt: msg.sentAt,
      serverTime: now,
      nonce: msg.nonce,
    };
  }

  handleLeave(playerId: string): LobbyStateMessage | null {
    const specs = this.getSpectators();
    if (specs.some((s) => s.playerId === playerId)) {
      this.touchLobby({ spectators: specs.filter((s) => s.playerId !== playerId) });
      return this.buildLobbyMessage();
    }
    const idx = this.lobby.players.findIndex((p) => p.playerId === playerId);
    if (idx < 0) {
      return null;
    }
    if (this.lobby.phase === 'lobby') {
      const remaining = this.lobby.players.filter((p) => p.playerId !== playerId);
      this.touchLobby({ players: remaining });
      return this.buildLobbyMessage();
    }
    return this.markPlayerConnectionStatus(playerId, 'offline');
  }

  markPeerDisconnected(peerId: string): LobbyStateMessage | null {
    const player = this.lobby.players.find((p) => p.peerId === peerId);
    if (player) {
      return this.markPlayerConnectionStatus(player.playerId, 'reconnecting');
    }
    const specs = this.getSpectators();
    const spec = specs.find((s) => s.peerId === peerId);
    if (spec) {
      // Remove disconnected non-host spectators cleanly without disrupting gameplay.
      this.touchLobby({ spectators: specs.filter((s) => s.peerId !== peerId) });
      return this.buildLobbyMessage();
    }
    return null;
  }

  markPlayerConnectionStatus(playerId: string, status: PeerQuality): LobbyStateMessage | null {
    const specs = this.getSpectators();
    const specIdx = specs.findIndex((s) => s.playerId === playerId);
    if (specIdx >= 0) {
      if (status === 'offline') {
        const target = specs[specIdx]!;
        if (!target.isHost) {
          this.touchLobby({ spectators: specs.filter((s) => s.playerId !== playerId) });
          return this.buildLobbyMessage();
        }
      }
      const current = specs[specIdx]!;
      const nextConnected = status === 'connected';
      if (current.connected === nextConnected) return null;
      const nextSpecs = [...specs];
      nextSpecs[specIdx] = {
        ...current,
        connected: nextConnected,
        peerId: nextConnected ? current.peerId : null,
      };
      this.touchLobby({ spectators: nextSpecs });
      return this.buildLobbyMessage();
    }

    const idx = this.lobby.players.findIndex((p) => p.playerId === playerId);
    if (idx < 0) {
      return null;
    }
    const current = this.lobby.players[idx]!;
    if (current.connectionStatus === status) {
      return null;
    }
    const nextPlayers = [...this.lobby.players];
    nextPlayers[idx] = {
      ...current,
      connectionStatus: status,
      peerId: status === 'offline' ? null : current.peerId,
    };
    this.touchLobby({ players: nextPlayers });
    return this.buildLobbyMessage();
  }

  sweepPeerHeartbeats(reconnectAfterMs = 11000, offlineAfterMs = 24000): LobbyStateMessage | null {
    const now = this.now();
    let changed = false;
    const nextPlayers = this.lobby.players.map((p) => {
      if (p.isHost || p.isBot) {
        return p;
      }
      const age = now - p.lastSeenAt;
      let targetStatus: PeerQuality = p.connectionStatus;
      if (age >= offlineAfterMs) {
        targetStatus = 'offline';
      } else if (age >= reconnectAfterMs && p.connectionStatus === 'connected') {
        targetStatus = 'reconnecting';
      }
      if (targetStatus !== p.connectionStatus) {
        changed = true;
        return {
          ...p,
          connectionStatus: targetStatus,
          peerId: targetStatus === 'offline' ? null : p.peerId,
        };
      }
      return p;
    });

    const currentSpecs = this.getSpectators();
    const nextSpecs: SpectatorPeer[] = [];
    for (const s of currentSpecs) {
      if (s.isHost) {
        nextSpecs.push(s);
        continue;
      }
      const age = now - s.lastSeenAt;
      if (age >= offlineAfterMs) {
        changed = true;
        continue;
      }
      const nextConnected = age < reconnectAfterMs;
      if (nextConnected !== s.connected) {
        changed = true;
        nextSpecs.push({ ...s, connected: nextConnected });
      } else {
        nextSpecs.push(s);
      }
    }

    if (!changed) {
      return null;
    }
    this.touchLobby({ players: nextPlayers, spectators: nextSpecs });
    return this.buildLobbyMessage();
  }

  /**
   * Restores authoritative state from a `SavedGameBundle` (used for both JSON
   * Save Import and One-Click "Claim Host & Resume" takeover).
   */
  restoreFromBundle(
    bundle: SavedGameBundle,
    options: {
      readonly newRoomCode?: string;
      readonly newHostPlayerId: string;
      readonly newHostName: string;
      readonly mode: Extract<GameMode, 'solo' | 'local' | 'online_host'>;
    },
  ): { readonly lobbyMessage: LobbyStateMessage; readonly stateUpdate: StateUpdateMessage } {
    const timestamp = this.now();
    const resolvedRoomCode = resolvePersistentRoomCode(
      [options.newRoomCode, bundle.roomCode, bundle.lobby.roomCode, this.lobby.roomCode],
      bundle.lobby.gameId ?? bundle.state.seed,
    );
    const hostName = sanitizePlayerName(options.newHostName, 'Host');
    const allInvestigatorIds = bundle.state.investigators.map((inv) => inv.id);

    let nextPlayers: LobbyPlayer[];
    if (options.mode === 'solo' || options.mode === 'local') {
      nextPlayers = [
        {
          playerId: options.newHostPlayerId,
          peerId: null,
          name: hostName,
          isHost: true,
          ready: true,
          selectedInvestigatorId: allInvestigatorIds[0] ?? null,
          assignedInvestigatorIds: allInvestigatorIds,
          connectionStatus: 'connected',
          lastSeenAt: timestamp,
          latencyMs: 0,
        },
      ];
    } else {
      const existingIdx = bundle.lobby.players.findIndex(
        (p) => p.playerId === options.newHostPlayerId,
      );
      if (
        bundle.lobby.players.length <= 1 &&
        bundle.state.investigators.length > 1
      ) {
        // Promoting a Solo/Local save into an Online room: split investigators into
        // individual seats so friends joining the room can each claim one!
        nextPlayers = bundle.state.investigators.map((inv, idx) =>
          idx === 0
            ? {
                playerId: options.newHostPlayerId,
                peerId: null,
                name: hostName,
                isHost: true,
                ready: true,
                selectedInvestigatorId: inv.id,
                assignedInvestigatorIds: [inv.id],
                connectionStatus: 'connected' as const,
                lastSeenAt: timestamp,
                latencyMs: 0,
              }
            : {
                playerId: `seat_${idx}_${inv.id}`,
                peerId: null,
                name: inv.displayName || `Investigator ${idx + 1}`,
                isHost: false,
                ready: true,
                selectedInvestigatorId: inv.id,
                assignedInvestigatorIds: [inv.id],
                connectionStatus: 'offline' as const,
                lastSeenAt: timestamp,
                latencyMs: null,
              },
        );
      } else if (existingIdx >= 0) {
        nextPlayers = bundle.lobby.players.map((p, idx) =>
          idx === existingIdx
            ? {
                ...p,
                name: hostName,
                isHost: true,
                ready: true,
                peerId: null,
                connectionStatus: 'connected' as const,
                lastSeenAt: timestamp,
                latencyMs: 0,
              }
            : {
                ...p,
                isHost: false,
                peerId: null,
                connectionStatus: 'offline' as const,
                latencyMs: null,
              },
        );
      } else if (bundle.lobby.players.length > 0) {
        // Take over the original host's seat when importing onto a fresh browser identity.
        const hostIdx = Math.max(
          0,
          bundle.lobby.players.findIndex((p) => p.isHost),
        );
        nextPlayers = bundle.lobby.players.map((p, idx) =>
          idx === hostIdx
            ? {
                ...p,
                playerId: options.newHostPlayerId,
                name: hostName,
                isHost: true,
                ready: true,
                peerId: null,
                connectionStatus: 'connected' as const,
                lastSeenAt: timestamp,
                latencyMs: 0,
              }
            : {
                ...p,
                isHost: false,
                peerId: null,
                connectionStatus: 'offline' as const,
                latencyMs: null,
              },
        );
      } else {
        nextPlayers = [
          {
            playerId: options.newHostPlayerId,
            peerId: null,
            name: hostName,
            isHost: true,
            ready: true,
            selectedInvestigatorId: allInvestigatorIds[0] ?? null,
            assignedInvestigatorIds: allInvestigatorIds,
            connectionStatus: 'connected',
            lastSeenAt: timestamp,
            latencyMs: 0,
          },
        ];
      }
    }

    this.state = bundle.state;
    this.stateSeq = Math.max(1, bundle.stateSeq);
    this.gameId = bundle.lobby.gameId ?? generateAuthoritativeGameId(timestamp);
    this.eventHistory = [...bundle.eventHistory];
    this.actionLog = [];
    this.undoStack = [];
    this.undoLockedReasonForTurn = null;
    this.recentRequestIds = [];
    this.recentRequestIdSet.clear();

    this.lobby = {
      roomCode: resolvedRoomCode,
      hostPlayerId: options.newHostPlayerId,
      mode: options.mode,
      phase: 'in_game',
      difficulty: bundle.state.difficulty,
      targetPlayerCount: clampPlayerCount(bundle.state.investigators.length),
      seed: bundle.state.seed,
      gameId: this.gameId,
      allowUndo: bundle.lobby.allowUndo ?? true,
      winnableDealsOnly: bundle.lobby.winnableDealsOnly ?? true,
      players: nextPlayers,
      spectators: [],
      updatedAt: timestamp,
    };

    return {
      lobbyMessage: this.buildLobbyMessage(),
      stateUpdate: {
        protocolVersion: PROTOCOL_VERSION,
        type: 'STATE_UPDATE',
        gameId: this.gameId,
        stateSeq: this.stateSeq,
        state: this.state,
        events: [],
        undoStatus: this.getUndoStatus(),
        actedByPlayerId: options.newHostPlayerId,
      },
    };
  }

  buildWelcome(assignedPlayerId: string, role?: ParticipantRole): WelcomeMessage {
    const resolvedRole: ParticipantRole =
      role ?? (this.isSpectator(assignedPlayerId) ? 'spectator' : 'player');
    return {
      protocolVersion: PROTOCOL_VERSION,
      type: 'WELCOME',
      roomCode: this.lobby.roomCode,
      hostPlayerId: this.lobby.hostPlayerId,
      assignedPlayerId,
      role: resolvedRole,
      lobby: this.lobby,
      gameId: this.gameId,
      stateSeq: this.stateSeq,
      state: this.state,
      eventHistory: this.eventHistory,
      actionLog: [...this.actionLog],
      undoStatus: this.getUndoStatus(),
    };
  }

  buildLobbyMessage(): LobbyStateMessage {
    return {
      protocolVersion: PROTOCOL_VERSION,
      type: 'LOBBY_STATE',
      lobby: this.lobby,
    };
  }
}
