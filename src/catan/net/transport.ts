/**
 * Unified `CatanGameTransport` abstraction and `CatanLocalGameTransport`
 * for Solo (vs Bots / Watch Bots) and Local Pass-and-Play Isles of Casco matches.
 */

import type { StorageLike } from '../../auth/wardGate';
import type {
  BoardLayout,
  CatanAction,
  CatanEvent,
  PlayerColorId,
  PlayerCount,
  PlayerIndex,
} from '../engine/types';
import type { CatanEngineAdapter } from './engineAdapter';
import {
  CatanHostAuthority,
  type CatanLocalSeatDraft,
} from './hostAuthority';
import {
  CATAN_PROTOCOL_VERSION,
  type CatanActionLogEntry,
  type CatanActionRejectionCode,
  type CatanBoardPing,
  type CatanConnectionStatus,
  type CatanGameMode,
  type CatanGmCommand,
  type CatanLobbyState,
  type CatanParticipantRole,
  type CatanSavedGameBundle,
  type CatanUndoStatus,
} from './protocol';
import type { CatanViewerState } from './redaction';
import { resolvePersistentCatanRoomCode } from './roomCodes';
import { saveCatanMirroredSnapshot } from './storage';

export interface CatanRoomConnectionInfo {
  readonly mode: CatanGameMode;
  readonly status: CatanConnectionStatus;
  readonly roomCode: string | null;
  readonly inviteUrl: string | null;
  readonly watchInviteUrl?: string | null;
  readonly localPlayerId: string;
  readonly isHost: boolean;
  readonly role?: CatanParticipantRole;
  readonly latencyMs: number | null;
  readonly reconnectAttempt: number;
  readonly lastSyncedAt: number | null;
  readonly errorMessage: string | null;
}

export interface CatanStateUpdatedEvent {
  readonly gameId?: string | null;
  readonly stateSeq: number;
  /** Strictly viewer-redacted state for the local participant. */
  readonly state: CatanViewerState;
  /** Strictly viewer-redacted events for the local participant. */
  readonly events: readonly CatanEvent[];
  readonly eventHistory?: readonly CatanEvent[];
  readonly actionLog?: readonly CatanActionLogEntry[];
  readonly isInitialSync: boolean;
  readonly appliedAction?: CatanAction;
  readonly undoApplied?: boolean;
  readonly undoStatus?: CatanUndoStatus;
  readonly actedByPlayerId?: string;
}

export interface CatanActionRejectedEvent {
  readonly requestId: string;
  readonly code: CatanActionRejectionCode;
  readonly reason: string;
  readonly authoritativeStateSeq: number;
}

export interface CatanTransportEventMap {
  lobbyChanged: (lobby: CatanLobbyState) => void;
  stateUpdated: (payload: CatanStateUpdatedEvent) => void;
  actionRejected: (payload: CatanActionRejectedEvent) => void;
  boardPing: (ping: CatanBoardPing) => void;
  connectionChanged: (status: CatanRoomConnectionInfo) => void;
  hostMigrated: (payload: {
    readonly newRoomCode: string;
    readonly newHostPlayerId: string;
    readonly stateSeq: number;
    readonly recoveryKey?: string;
  }) => void;
  error: (error: { readonly code: string; readonly message: string }) => void;
}

export type CatanSendActionResult =
  | { readonly ok: true; readonly requestId: string }
  | {
      readonly ok: false;
      readonly requestId: string;
      readonly code: CatanActionRejectionCode;
      readonly reason: string;
    };

export interface CatanGameTransport {
  readonly mode: CatanGameMode;
  getConnectionInfo(): CatanRoomConnectionInfo;
  getLobby(): CatanLobbyState | null;
  getLatestState(): { readonly stateSeq: number; readonly state: CatanViewerState } | null;
  getEventHistory(): readonly CatanEvent[];
  getUndoStatus?(): CatanUndoStatus;
  /** Host-only: returns the full unredacted Save Bundle (null on non-host Guests). */
  exportFullSaveBundle?(): CatanSavedGameBundle | null;
  /** Host-only: returns the session recovery key (null on non-host Guests). */
  getHostRecoveryKey?(): string | null;
  /** Host-only: authoritative unredacted state strictly for the Host Bot execution loop. */
  getAuthoritativeStateForHostBots?(): import('../engine/types').CatanGameState | null;

  subscribe<K extends keyof CatanTransportEventMap>(
    event: K,
    listener: CatanTransportEventMap[K],
  ): () => void;

  updateLocalPlayer(patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly preferredColor?: PlayerColorId | null;
  }): void;

  updateLobbySettings(patch: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly victoryPointsToWin?: number;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
  }): void;

  setLocalRole?(role: CatanParticipantRole): void;

  claimSeat?(seatIndex: PlayerIndex): void;
  stepAwayToSpectate?(): void;
  toggleProxySeat?(seatIndex: PlayerIndex, enable?: boolean): void;
  releaseAfkSeat?(seatIndex: PlayerIndex): void;
  addBotSeat?(preferredColor?: PlayerColorId | null): void;
  removeBotSeat?(playerId: string): void;
  setSeatBot?(seatIndexOrPlayerId: number | string, isBot: boolean): void;
  assignBotToSeat?(seatIndex: PlayerIndex, enable: boolean): void;

  sendGmCommand?(gmHashProof: string, command: CatanGmCommand): void;

  setLocalSeats?(seats: readonly CatanLocalSeatDraft[]): void;
  getLocalSeats?(): readonly CatanLocalSeatDraft[];

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string };

  sendAction(action: CatanAction): Promise<CatanSendActionResult>;
  sendUndo?(): Promise<CatanSendActionResult>;
  sendBoardPing?(params: {
    readonly hexIndex: number | null;
    readonly vertexIndex: number | null;
    readonly seatIndex?: PlayerIndex | null;
    readonly senderName: string;
    readonly isSpectator?: boolean;
  }): void;
  requestResync(): void;
  recoverConnection?(): void;
  restoreFromBundle(
    bundle: CatanSavedGameBundle,
    options?: { readonly recoveryKey?: string | null; readonly allowReconstructFallback?: boolean },
  ):
    | { readonly ok: true; readonly reconstructedHiddenHands?: boolean }
    | { readonly ok: false; readonly reason: string };
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Lightweight Typed Event Bus
// ---------------------------------------------------------------------------

export class CatanTypedTransportEmitter {
  private readonly listeners = new Map<
    keyof CatanTransportEventMap,
    Set<(...args: unknown[]) => void>
  >();

  subscribe<K extends keyof CatanTransportEventMap>(
    event: K,
    listener: CatanTransportEventMap[K],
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

  emit<K extends keyof CatanTransportEventMap>(
    event: K,
    ...args: Parameters<CatanTransportEventMap[K]>
  ): void {
    const bucket = this.listeners.get(event);
    if (!bucket) return;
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

export interface CatanLocalTransportOptions {
  readonly mode: 'solo' | 'local';
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: CatanEngineAdapter;
  readonly roomCode?: string;
  readonly targetPlayerCount?: PlayerCount;
  readonly boardLayout?: BoardLayout;
  readonly victoryPointsToWin?: number;
  readonly allowUndo?: boolean;
  readonly expectedGmHash?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class CatanLocalGameTransport implements CatanGameTransport {
  readonly mode: 'solo' | 'local';
  private readonly emitter = new CatanTypedTransportEmitter();
  private readonly authority: CatanHostAuthority;
  private readonly localPlayerId: string;
  private roomCode: string;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private requestCounter = 0;
  private lastSyncedAt: number;
  private disposed = false;

  constructor(options: CatanLocalTransportOptions) {
    this.mode = options.mode;
    this.localPlayerId = options.playerId;
    this.roomCode = resolvePersistentCatanRoomCode([options.roomCode]);
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());
    this.lastSyncedAt = this.now();

    this.authority = new CatanHostAuthority({
      roomCode: this.roomCode,
      mode: options.mode,
      hostPlayerId: options.playerId,
      hostName: options.playerName,
      engine: options.engine,
      targetPlayerCount: options.targetPlayerCount,
      boardLayout: options.boardLayout,
      victoryPointsToWin: options.victoryPointsToWin,
      allowUndo: options.allowUndo,
      expectedGmHash: options.expectedGmHash,
      now: this.now,
    });
  }

  getConnectionInfo(): CatanRoomConnectionInfo {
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

  getLobby(): CatanLobbyState {
    return this.authority.getPublicLobby();
  }

  getLatestState(): { readonly stateSeq: number; readonly state: CatanViewerState } | null {
    const projected = this.authority.getProjectedStateForPlayer(this.localPlayerId);
    if (!projected) return null;
    return { stateSeq: this.authority.getStateSeq(), state: projected };
  }

  getEventHistory(): readonly CatanEvent[] {
    return this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId);
  }

  getUndoStatus(): CatanUndoStatus {
    return this.authority.getUndoStatus();
  }

  exportFullSaveBundle(): CatanSavedGameBundle | null {
    return this.authority.exportFullBundle();
  }

  getHostRecoveryKey(): string | null {
    return this.authority.getRecoveryKey();
  }

  getAuthoritativeStateForHostBots() {
    return this.authority.getFullState();
  }

  getLocalSeats(): readonly CatanLocalSeatDraft[] {
    return this.authority.getLocalSeats();
  }

  subscribe<K extends keyof CatanTransportEventMap>(
    event: K,
    listener: CatanTransportEventMap[K],
  ): () => void {
    return this.emitter.subscribe(event, listener);
  }

  updateLocalPlayer(patch: {
    readonly name?: string;
    readonly ready?: boolean;
    readonly preferredColor?: PlayerColorId | null;
  }): void {
    if (this.disposed) return;
    const msg = this.authority.handleLobbyUpdate({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  updateLobbySettings(patch: {
    readonly targetPlayerCount?: PlayerCount;
    readonly boardLayout?: BoardLayout;
    readonly victoryPointsToWin?: number;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
  }): void {
    if (this.disposed) return;
    const msg = this.authority.updateSettings(this.localPlayerId, patch);
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  setLocalSeats(seats: readonly CatanLocalSeatDraft[]): void {
    if (this.disposed) return;
    const msg = this.authority.setLocalSeats(seats);
    if (msg) {
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  addBotSeat(preferredColor?: PlayerColorId | null): void {
    if (this.disposed) return;
    const res = this.authority.addBotSeat(this.localPlayerId, preferredColor);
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
    if (res.refreshProjections) {
      this.emitLocalProjectionRefresh();
    }
  }

  assignBotToSeat(seatIndex: PlayerIndex, enable: boolean): void {
    if (this.disposed) return;
    const res = this.authority.handleHostSeatControl({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
      mode: enable ? 'assign_bot' : 'release_bot',
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) {
      this.emitLocalProjectionRefresh();
    }
  }

  sendGmCommand(gmHashProof: string, command: CatanGmCommand): void {
    if (this.disposed) return;
    const res = this.authority.handleGmCommand({
      protocolVersion: CATAN_PROTOCOL_VERSION,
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
    if (res.refreshProjections) {
      this.emitLocalProjectionRefresh();
    }
  }

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) return { ok: false, reason: 'Transport has been closed.' };
    const result = this.authority.startGame(this.localPlayerId, options);
    if (!result.ok) return result;
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    const projected = this.authority.buildStateUpdateForPlayer(this.localPlayerId, result.update);
    this.emitter.emit('lobbyChanged', result.lobbyMessage.lobby);
    this.emitter.emit('stateUpdated', {
      gameId: projected.gameId,
      stateSeq: projected.stateSeq,
      state: projected.state,
      events: projected.events,
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: false,
      undoStatus: projected.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true };
  }

  async sendAction(action: CatanAction): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_loc_${this.requestCounter}`;
    if (this.disposed) {
      return { ok: false, requestId, code: 'disconnected', reason: 'Local session is closed.' };
    }
    const handled = this.authority.handleActionRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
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
    const projected = this.authority.buildStateUpdateForPlayer(this.localPlayerId, handled.update);
    this.emitter.emit('stateUpdated', {
      gameId: projected.gameId,
      stateSeq: projected.stateSeq,
      state: projected.state,
      events: projected.events,
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: false,
      appliedAction: projected.appliedAction,
      undoStatus: projected.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true, requestId };
  }

  async sendUndo(): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_loc_undo_${this.requestCounter}`;
    if (this.disposed) {
      return { ok: false, requestId, code: 'disconnected', reason: 'Local session is closed.' };
    }
    const handled = this.authority.handleUndoRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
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
    const projected = this.authority.buildStateUpdateForPlayer(this.localPlayerId, handled.update);
    this.emitter.emit('stateUpdated', {
      gameId: projected.gameId,
      stateSeq: projected.stateSeq,
      state: projected.state,
      events: [],
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: false,
      undoApplied: true,
      undoStatus: projected.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true, requestId };
  }

  sendBoardPing(params: {
    readonly hexIndex: number | null;
    readonly vertexIndex: number | null;
    readonly seatIndex?: PlayerIndex | null;
    readonly senderName: string;
    readonly isSpectator?: boolean;
  }): void {
    if (this.disposed) return;
    const timestampMs = this.now();
    this.requestCounter += 1;
    this.emitter.emit('boardPing', {
      id: `ic_ping_loc_${timestampMs}_${this.requestCounter}`,
      hexIndex: params.hexIndex,
      vertexIndex: params.vertexIndex,
      seatIndex: params.seatIndex ?? null,
      isSpectator: params.isSpectator,
      senderName: params.senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    this.emitter.emit('lobbyChanged', this.authority.getPublicLobby());
    this.emitLocalProjectionRefresh();
  }

  recoverConnection(): void {
    // Local sessions never drop transport connectivity.
  }

  restoreFromBundle(
    bundle: CatanSavedGameBundle,
    options?: { readonly recoveryKey?: string | null; readonly allowReconstructFallback?: boolean },
  ):
    | { readonly ok: true; readonly reconstructedHiddenHands?: boolean }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) return { ok: false, reason: 'Transport is closed.' };
    const hostName = this.authority.getLobby().players[0]?.name ?? 'Captain';
    this.roomCode = resolvePersistentCatanRoomCode(
      [bundle.roomCode, bundle.lobby.roomCode, this.roomCode],
      bundle.lobby.gameId ?? bundle.state.seed,
    );
    const restored = this.authority.restoreFromBundle(bundle, {
      newRoomCode: this.roomCode,
      newHostPlayerId: this.localPlayerId,
      newHostName: hostName,
      mode: this.mode,
      recoveryKey: options?.recoveryKey,
      allowReconstructFallback: options?.allowReconstructFallback,
    });
    if (!restored.ok) return restored;

    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    const projected = this.authority.buildStateUpdateForPlayer(this.localPlayerId, restored.update);
    this.emitter.emit('lobbyChanged', restored.lobbyMessage.lobby);
    this.emitter.emit('stateUpdated', {
      gameId: projected.gameId,
      stateSeq: projected.stateSeq,
      state: projected.state,
      events: [],
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: true,
      undoStatus: projected.undoStatus,
    });
    return { ok: true, reconstructedHiddenHands: restored.reconstructedHiddenHands };
  }

  private emitLocalProjectionRefresh(): void {
    const projected = this.authority.getProjectedStateForPlayer(this.localPlayerId);
    if (!projected) return;
    this.emitter.emit('stateUpdated', {
      gameId: this.authority.getGameId(),
      stateSeq: this.authority.getStateSeq(),
      state: projected,
      events: [],
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      actionLog: this.authority.getActionLog(),
      isInitialSync: true,
      undoStatus: this.authority.getUndoStatus(),
    });
  }

  private mirrorSnapshot(): void {
    const bundle = this.authority.exportFullBundle();
    if (!bundle) return;
    saveCatanMirroredSnapshot(bundle, this.storage);
  }

  dispose(): void {
    this.disposed = true;
    this.emitter.clear();
  }
}
