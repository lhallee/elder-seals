/**
 * Unified `GameTransport` abstraction and `LocalGameTransport` for Solo
 * (2-4 multi-hand) and Local Pass-and-Play games.
 */

import type { StorageLike } from '../auth/wardGate';
import type {
  Difficulty,
  GameAction,
  GameState,
  InvestigatorId,
  LocationId,
  PlayerCount,
  ResolutionEvent,
} from '../engine/types';
import type { EngineAdapter } from './engineAdapter';
import { HostAuthority, type LocalSeatDraft } from './hostAuthority';
import {
  createSavedGameBundle,
  PROTOCOL_VERSION,
  type ActionLogEntry,
  type ActionRejectionCode,
  type BoardPing,
  type ConnectionStatus,
  type GameMode,
  type GmCommand,
  type LobbyState,
  type ParticipantRole,
  type SavedGameBundle,
  type UndoStatus,
} from './protocol';
import { resolvePersistentRoomCode } from './roomCodes';
import { saveMirroredSnapshot } from './storage';

export interface RoomConnectionInfo {
  readonly mode: GameMode;
  readonly status: ConnectionStatus;
  readonly roomCode: string | null;
  readonly inviteUrl: string | null;
  readonly watchInviteUrl?: string | null;
  readonly localPlayerId: string;
  readonly isHost: boolean;
  readonly role?: ParticipantRole;
  readonly latencyMs: number | null;
  readonly reconnectAttempt: number;
  readonly lastSyncedAt: number | null;
  readonly errorMessage: string | null;
}

export interface StateUpdatedEvent {
  readonly gameId?: string | null;
  readonly stateSeq: number;
  readonly state: GameState;
  readonly events: readonly ResolutionEvent[];
  readonly eventHistory?: readonly ResolutionEvent[];
  readonly actionLog?: readonly ActionLogEntry[];
  readonly isInitialSync: boolean;
  readonly appliedAction?: GameAction;
  readonly undoApplied?: boolean;
  readonly undoStatus?: UndoStatus;
  readonly actedByPlayerId?: string;
}

export interface ActionRejectedEvent {
  readonly requestId: string;
  readonly code: ActionRejectionCode;
  readonly reason: string;
  readonly authoritativeStateSeq: number;
}

export interface TransportEventMap {
  lobbyChanged: (lobby: LobbyState) => void;
  stateUpdated: (payload: StateUpdatedEvent) => void;
  actionRejected: (payload: ActionRejectedEvent) => void;
  boardPing: (ping: BoardPing) => void;
  connectionChanged: (status: RoomConnectionInfo) => void;
  hostMigrated: (payload: {
    readonly newRoomCode: string;
    readonly newHostPlayerId: string;
    readonly stateSeq: number;
  }) => void;
  error: (error: { readonly code: string; readonly message: string }) => void;
}

export type SendActionResult =
  | { readonly ok: true; readonly requestId: string }
  | {
      readonly ok: false;
      readonly requestId: string;
      readonly code: ActionRejectionCode;
      readonly reason: string;
    };

export interface GameTransport {
  readonly mode: GameMode;
  getConnectionInfo(): RoomConnectionInfo;
  getLobby(): LobbyState | null;
  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null;
  getEventHistory(): readonly ResolutionEvent[];
  getUndoStatus?(): UndoStatus;
  subscribe<K extends keyof TransportEventMap>(
    event: K,
    listener: TransportEventMap[K],
  ): () => void;

  updateLocalPlayer(patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly selectedInvestigatorId?: InvestigatorId | null;
  }): void;

  updateLobbySettings(patch: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }): void;

  setLocalRole?(role: ParticipantRole): void;

  /** Mid-game seat handoff, step-away, proxy, AFK release, and Bot seat controls. */
  claimSeat?(investigatorId: InvestigatorId): void;
  stepAwayToSpectate?(): void;
  toggleProxySeat?(investigatorId: InvestigatorId, enable?: boolean): void;
  releaseAfkSeat?(investigatorId: InvestigatorId): void;
  addBotSeat?(investigatorId?: InvestigatorId | null): void;
  removeBotSeat?(playerId: string): void;
  setSeatBot?(seatIndexOrPlayerId: number | string, isBot: boolean): void;
  assignBotToSeat?(investigatorId: InvestigatorId, enable: boolean): void;

  /** Authenticated Keeper/GM global override command dispatch. */
  sendGmCommand?(gmHashProof: string, command: GmCommand): void;

  setLocalSeats?(seats: readonly LocalSeatDraft[]): void;
  getLocalSeats?(): readonly LocalSeatDraft[];

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string };

  sendAction(action: GameAction): Promise<SendActionResult>;
  sendUndo?(): Promise<SendActionResult>;
  sendBoardPing?(
    locationId: LocationId,
    investigatorId: InvestigatorId,
    senderName: string,
    options?: { readonly isSpectator?: boolean },
  ): void;
  requestResync(): void;
  /** Invoked on mobile app-switch wake (`visibilitychange`) or network `'online'` events. */
  recoverConnection?(): void;
  restoreFromBundle(bundle: SavedGameBundle):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string };
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Lightweight Typed Event Bus
// ---------------------------------------------------------------------------

export class TypedTransportEmitter {
  private readonly listeners = new Map<
    keyof TransportEventMap,
    Set<(...args: unknown[]) => void>
  >();

  subscribe<K extends keyof TransportEventMap>(
    event: K,
    listener: TransportEventMap[K],
  ): () => void {
    let bucket = this.listeners.get(event);
    if (!bucket) {
      bucket = new Set();
      this.listeners.set(event, bucket);
    }
    const fn = listener as (...args: unknown[]) => void;
    bucket.add(fn);
    return () => {
      bucket?.delete(fn);
    };
  }

  emit<K extends keyof TransportEventMap>(
    event: K,
    ...args: Parameters<TransportEventMap[K]>
  ): void {
    const bucket = this.listeners.get(event);
    if (!bucket) {
      return;
    }
    for (const listener of [...bucket]) {
      listener(...args);
    }
  }

  clear(): void {
    this.listeners.clear();
  }
}

// ---------------------------------------------------------------------------
// Local / Solo / Pass-and-Play Transport
// ---------------------------------------------------------------------------

export interface LocalTransportOptions {
  readonly mode: 'solo' | 'local';
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: EngineAdapter;
  readonly roomCode?: string;
  readonly difficulty?: Difficulty;
  readonly targetPlayerCount?: PlayerCount;
  readonly allowUndo?: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly expectedGmHash?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class LocalGameTransport implements GameTransport {
  readonly mode: 'solo' | 'local';
  private readonly emitter = new TypedTransportEmitter();
  private readonly authority: HostAuthority;
  private readonly localPlayerId: string;
  private roomCode: string;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private requestCounter = 0;
  private lastSyncedAt: number;
  private disposed = false;

  constructor(options: LocalTransportOptions) {
    this.mode = options.mode;
    this.localPlayerId = options.playerId;
    this.roomCode = resolvePersistentRoomCode([options.roomCode]);
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());
    this.lastSyncedAt = this.now();

    this.authority = new HostAuthority({
      roomCode: this.roomCode,
      mode: options.mode,
      hostPlayerId: options.playerId,
      hostName: options.playerName,
      engine: options.engine,
      difficulty: options.difficulty,
      targetPlayerCount: options.targetPlayerCount,
      allowUndo: options.allowUndo,
      winnableDealsOnly: options.winnableDealsOnly,
      expectedGmHash: options.expectedGmHash,
      now: this.now,
    });
  }

  getConnectionInfo(): RoomConnectionInfo {
    return {
      mode: this.mode,
      status: this.disposed ? 'offline' : 'connected',
      roomCode: null,
      inviteUrl: null,
      watchInviteUrl: null,
      localPlayerId: this.localPlayerId,
      isHost: true,
      role: 'player',
      latencyMs: 0,
      reconnectAttempt: 0,
      lastSyncedAt: this.lastSyncedAt,
      errorMessage: null,
    };
  }

  getLobby(): LobbyState {
    return this.authority.getLobby();
  }

  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null {
    const state = this.authority.getState();
    if (!state) {
      return null;
    }
    return { stateSeq: this.authority.getStateSeq(), state };
  }

  getEventHistory(): readonly ResolutionEvent[] {
    return this.authority.getEventHistory();
  }

  getUndoStatus(): UndoStatus {
    return this.authority.getUndoStatus();
  }

  getLocalSeats(): readonly LocalSeatDraft[] {
    return this.authority.getLocalSeats();
  }

  subscribe<K extends keyof TransportEventMap>(
    event: K,
    listener: TransportEventMap[K],
  ): () => void {
    return this.emitter.subscribe(event, listener);
  }

  updateLocalPlayer(patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly selectedInvestigatorId?: InvestigatorId | null;
  }): void {
    if (this.disposed) return;
    const msg = this.authority.handleLobbyUpdate({
      protocolVersion: PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  updateLobbySettings(patch: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }): void {
    if (this.disposed) return;
    const msg = this.authority.updateSettings(this.localPlayerId, patch);
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  addBotSeat(investigatorId?: InvestigatorId | null): void {
    if (this.disposed) return;
    const res = this.authority.addBotSeat(this.localPlayerId, investigatorId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setSeatBot(seatIndexOrPlayerId: number | string, isBot: boolean): void {
    if (this.disposed) return;
    const res = this.authority.setSeatBot(this.localPlayerId, seatIndexOrPlayerId, isBot);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  assignBotToSeat(investigatorId: InvestigatorId, enable: boolean): void {
    if (this.disposed) return;
    const res = this.authority.handleHostSeatControl({
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: enable ? 'assign_bot' : 'release_bot',
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setLocalSeats(seats: readonly LocalSeatDraft[]): void {
    if (this.disposed) return;
    const msg = this.authority.setLocalSeats(seats);
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  sendGmCommand(gmHashProof: string, command: GmCommand): void {
    if (this.disposed) return;
    const res = this.authority.handleGmCommand({
      protocolVersion: PROTOCOL_VERSION,
      type: 'GM_COMMAND_REQUEST',
      playerId: this.localPlayerId,
      gmHashProof,
      command,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) {
      return { ok: false, reason: 'Transport has been closed.' };
    }
    const result = this.authority.startGame(this.localPlayerId, options);
    if (!result.ok) {
      return result;
    }
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.emitter.emit('lobbyChanged', result.lobbyMessage.lobby);
    this.emitter.emit('stateUpdated', {
      gameId: result.stateUpdate.gameId,
      stateSeq: result.stateUpdate.stateSeq,
      state: result.stateUpdate.state,
      events: result.stateUpdate.events,
      eventHistory: this.authority.getEventHistory(),
      isInitialSync: false,
      undoStatus: result.stateUpdate.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true };
  }

  async sendAction(action: GameAction): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `loc_${this.requestCounter}`;
    if (this.disposed) {
      return {
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Local session is closed.',
      };
    }

    const handled = this.authority.handleActionRequest({
      protocolVersion: PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
      action,
    });

    if (!handled.ok) {
      this.emitter.emit('actionRejected', {
        requestId: handled.rejected.requestId,
        code: handled.rejected.code,
        reason: handled.rejected.reason,
        authoritativeStateSeq: handled.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: handled.rejected.code,
        reason: handled.rejected.reason,
      };
    }

    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.emitter.emit('stateUpdated', {
      gameId: handled.stateUpdate.gameId,
      stateSeq: handled.stateUpdate.stateSeq,
      state: handled.stateUpdate.state,
      events: handled.stateUpdate.events,
      eventHistory: this.authority.getEventHistory(),
      isInitialSync: false,
      appliedAction: handled.stateUpdate.appliedAction,
      undoStatus: handled.stateUpdate.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true, requestId };
  }

  async sendUndo(): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `loc_undo_${this.requestCounter}`;
    if (this.disposed) {
      return {
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Local session is closed.',
      };
    }
    const handled = this.authority.handleUndoRequest({
      protocolVersion: PROTOCOL_VERSION,
      type: 'UNDO_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
    });
    if (!handled.ok) {
      this.emitter.emit('actionRejected', {
        requestId: handled.rejected.requestId,
        code: handled.rejected.code,
        reason: handled.rejected.reason,
        authoritativeStateSeq: handled.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: handled.rejected.code,
        reason: handled.rejected.reason,
      };
    }
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.emitter.emit('stateUpdated', {
      gameId: handled.stateUpdate.gameId,
      stateSeq: handled.stateUpdate.stateSeq,
      state: handled.stateUpdate.state,
      events: [],
      eventHistory: this.authority.getEventHistory(),
      isInitialSync: false,
      undoApplied: true,
      undoStatus: handled.stateUpdate.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true, requestId };
  }

  sendBoardPing(
    locationId: LocationId,
    investigatorId: InvestigatorId,
    senderName: string,
    options?: { readonly isSpectator?: boolean },
  ): void {
    if (this.disposed) return;
    const timestampMs = this.now();
    this.requestCounter += 1;
    this.emitter.emit('boardPing', {
      id: `ping_loc_${timestampMs}_${this.requestCounter}`,
      locationId,
      investigatorId,
      isSpectator: options?.isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    const latest = this.getLatestState();
    this.emitter.emit('lobbyChanged', this.authority.getLobby());
    if (latest) {
      this.emitter.emit('stateUpdated', {
        gameId: this.authority.getGameId(),
        stateSeq: latest.stateSeq,
        state: latest.state,
        events: [],
        eventHistory: this.authority.getEventHistory(),
        actionLog: this.authority.getActionLog(),
        isInitialSync: true,
        undoStatus: this.authority.getUndoStatus(),
      });
    }
  }

  recoverConnection(): void {
    // Local sessions stay in-memory and never lose transport connectivity.
  }

  restoreFromBundle(bundle: SavedGameBundle):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) {
      return { ok: false, reason: 'Transport is closed.' };
    }
    const hostName = this.authority.getLobby().players[0]?.name ?? 'Investigator';
    this.roomCode = resolvePersistentRoomCode(
      [bundle.roomCode, bundle.lobby.roomCode, this.roomCode],
      bundle.lobby.gameId ?? bundle.state.seed,
    );
    const restored = this.authority.restoreFromBundle(bundle, {
      newRoomCode: this.roomCode,
      newHostPlayerId: this.localPlayerId,
      newHostName: hostName,
      mode: this.mode,
    });
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.emitter.emit('lobbyChanged', restored.lobbyMessage.lobby);
    this.emitter.emit('stateUpdated', {
      stateSeq: restored.stateUpdate.stateSeq,
      state: restored.stateUpdate.state,
      events: [],
      eventHistory: this.authority.getEventHistory(),
      isInitialSync: true,
      undoStatus: restored.stateUpdate.undoStatus,
    });
    return { ok: true };
  }

  private mirrorSnapshot(): void {
    const state = this.authority.getState();
    if (!state) return;
    const bundle = createSavedGameBundle({
      roomCode: this.roomCode,
      stateSeq: this.authority.getStateSeq(),
      lobby: this.authority.getLobby(),
      state,
      eventHistory: this.authority.getEventHistory(),
      savedAt: this.now(),
    });
    saveMirroredSnapshot(bundle, this.storage);
  }

  dispose(): void {
    this.disposed = true;
    this.emitter.clear();
  }
}
