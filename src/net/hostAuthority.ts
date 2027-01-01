/**
 * Host-Authoritative room & game state controller for Elder Seals.
 *
 * Pure and transport-agnostic: drives Local/Solo/Pass-and-Play, PeerJS WebRTC
 * hosts, and deterministic in-memory mock transports identically.
 */

import { INVESTIGATOR_IDS } from '../engine/catalog';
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
import {
  PROTOCOL_VERSION,
  type ActionLogEntry,
  type ActionRejectedMessage,
  type ActionRejectionCode,
  type ActionRequestMessage,
  type ErrorNoticeMessage,
  type GameMode,
  type JoinRequestMessage,
  type LobbyPlayer,
  type LobbyState,
  type LobbyStateMessage,
  type LobbyUpdateRequestMessage,
  type ParticipantRole,
  type PeerQuality,
  type PingMessage,
  type PongMessage,
  type ResyncRequestMessage,
  type SavedGameBundle,
  type SetRoleRequestMessage,
  type SpectatorPeer,
  type StateUpdateMessage,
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
  readonly now?: () => number;
}

export interface LocalSeatDraft {
  readonly name: string;
  readonly investigatorId: InvestigatorId | null;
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

  constructor(options: HostAuthorityOptions) {
    this.engine = options.engine;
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
        connectionStatus: 'connected',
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
    //   2. Case-insensitive name match on any disconnected/reconnecting non-host seat
    //   3. First remaining disconnected/reconnecting non-host seat
    //   4. Once all player seats are actively connected (or asSpectator=true), admit as Spectator
    if (this.lobby.phase === 'in_game') {
      if (msg.asSpectator !== true) {
        const lowerName = sanitizedName.toLowerCase();
        let reclaimIdx = this.lobby.players.findIndex(
          (p) =>
            !p.isHost &&
            p.connectionStatus !== 'connected' &&
            p.name.toLowerCase() === lowerName,
        );
        if (reclaimIdx < 0) {
          reclaimIdx = this.lobby.players.findIndex(
            (p) => !p.isHost && p.connectionStatus !== 'connected',
          );
        }
        if (reclaimIdx >= 0) {
          const seat = this.lobby.players[reclaimIdx]!;
          const rebound: LobbyPlayer = {
            ...seat,
            playerId: msg.playerId,
            peerId,
            name: sanitizedName,
            connectionStatus: 'connected',
            lastSeenAt: timestamp,
          };
          const nextPlayers = [...this.lobby.players];
          nextPlayers[reclaimIdx] = rebound;
          this.touchLobby({ players: nextPlayers });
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

    const seed =
      options.seed ??
      this.lobby.seed ??
      ((this.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0 || 1926);

    let setupPlayers: SetupPlayerConfig[];
    let nextLobbyPlayers: LobbyPlayer[];

    if (this.lobby.mode === 'solo' || this.lobby.mode === 'local') {
      const count = this.lobby.targetPlayerCount;
      if (this.localSeats.length !== count) {
        this.resizeLocalSeats(count);
      }
      const chosenIds = pickDistinctInvestigators(
        this.localSeats.map((s) => s.investigatorId),
        seed,
      );
      setupPlayers = chosenIds.map((investigatorId, idx) => ({
        investigatorId,
        displayName: this.localSeats[idx]?.name ?? `Investigator ${idx + 1}`,
      }));
      const host = this.lobby.players[0]!;
      nextLobbyPlayers = [
        {
          ...host,
          ready: true,
          assignedInvestigatorIds: chosenIds,
        },
      ];
    } else {
      const connectedPlayers = this.lobby.players.filter((p) => p.connectionStatus !== 'offline');
      if (connectedPlayers.length < 2) {
        return {
          ok: false,
          reason: 'At least 2 connected players are required for an online room (or choose Solo mode).',
        };
      }
      if (!options.force) {
        const unready = connectedPlayers.filter((p) => !p.isHost && !p.ready);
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
      const chosenIds = pickDistinctInvestigators(desiredSlots, seed);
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

    this.touchLobby({
      phase: 'in_game',
      seed,
      gameId: this.gameId,
      players: nextLobbyPlayers,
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

    if (msg.seq !== this.stateSeq) {
      return reject(
        'stale_sequence',
        `Action targeted state #${msg.seq}, but host is at state #${this.stateSeq}.`,
      );
    }

    const sender = this.lobby.players.find((p) => p.playerId === msg.playerId);
    if (!sender) {
      if (this.isSpectator(msg.playerId)) {
        return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
      }
      return reject('unauthorized_player', 'Unknown player cannot submit actions in this room.');
    }

    const actorReq = getActionActorRequirement(this.state, msg.action);

    if (this.lobby.mode === 'online_host' && !actorReq.allowAnyAssignedPlayer) {
      const requiredId = actorReq.requiredInvestigatorId;
      if (requiredId && !sender.assignedInvestigatorIds.includes(requiredId)) {
        // Allow host to step in ONLY if the owning peer is currently offline so a dropped
        // teammate cannot permanently deadlock a cooperative session.
        const seatOwner = this.lobby.players.find((p) =>
          p.assignedInvestigatorIds.includes(requiredId),
        );
        const hostProxyAllowed =
          sender.isHost && (!seatOwner || seatOwner.connectionStatus === 'offline');
        if (!hostProxyAllowed) {
          return reject(
            'unauthorized_player',
            `Action belongs to ${requiredId}, which is controlled by another investigator.`,
          );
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

    if (msg.seq !== undefined && msg.seq !== this.stateSeq) {
      return reject(
        'stale_sequence',
        `Undo targeted state #${msg.seq}, but host is at state #${this.stateSeq}.`,
      );
    }

    const sender = this.lobby.players.find((p) => p.playerId === msg.playerId);
    if (!sender) {
      if (this.isSpectator(msg.playerId)) {
        return reject('unauthorized_player', SPECTATOR_ACTION_DENIED);
      }
      return reject('unauthorized_player', 'Unknown player cannot undo in this room.');
    }

    if (this.lobby.mode === 'online_host') {
      const activeId = getActiveInvestigatorId(this.state);
      if (activeId && !sender.assignedInvestigatorIds.includes(activeId)) {
        const seatOwner = this.lobby.players.find((p) =>
          p.assignedInvestigatorIds.includes(activeId),
        );
        const hostProxyAllowed =
          sender.isHost && (!seatOwner || seatOwner.connectionStatus === 'offline');
        if (!hostProxyAllowed) {
          return reject(
            'unauthorized_player',
            'Only the active investigator may undo actions this turn.',
          );
        }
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
      if (p.isHost) {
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
      readonly newRoomCode: string;
      readonly newHostPlayerId: string;
      readonly newHostName: string;
      readonly mode: Extract<GameMode, 'solo' | 'local' | 'online_host'>;
    },
  ): { readonly lobbyMessage: LobbyStateMessage; readonly stateUpdate: StateUpdateMessage } {
    const timestamp = this.now();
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

    this.lobby = {
      roomCode: options.newRoomCode,
      hostPlayerId: options.newHostPlayerId,
      mode: options.mode,
      phase: 'in_game',
      difficulty: bundle.state.difficulty,
      targetPlayerCount: clampPlayerCount(bundle.state.investigators.length),
      seed: bundle.state.seed,
      gameId: this.gameId,
      allowUndo: bundle.lobby.allowUndo ?? true,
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
