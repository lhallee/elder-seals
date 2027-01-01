/**
 * PeerJS WebRTC Host-Authoritative and Guest Transports for Elder Seals.
 *
 * Features:
 * - Deterministic Maine room codes mapped to PeerJS peer IDs (`elder-seals-v1-casco-4821`)
 * - Automatic heartbeat PING/PONG latency measurement and peer quality monitoring
 * - Automatic capped exponential-backoff reconnection on transient drops + auto-resync
 * - Continuous Guest Snapshot Mirroring to `localStorage` on every `STATE_UPDATE`
 * - Host Takeover support via `restoreFromBundle`
 */

import { Peer, type DataConnection, type PeerOptions } from 'peerjs';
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
import { HostAuthority, UNDO_BLOCKED_EMPTY } from './hostAuthority';
import {
  createSavedGameBundle,
  parseNetMessage,
  PROTOCOL_VERSION,
  type ActionRejectionCode,
  type BoardPingMessage,
  type ConnectionStatus,
  type GmCommand,
  type LobbyState,
  type NetMessage,
  type ParticipantRole,
  type SavedGameBundle,
  type UndoStatus,
} from './protocol';
import {
  buildInviteUrl,
  buildWatchInviteUrl,
  generateRoomCode,
  isValidRoomCode,
  normalizeRoomCode,
  roomCodeToPeerId,
} from './roomCodes';
import { saveMirroredSnapshot } from './storage';
import {
  TypedTransportEmitter,
  type GameTransport,
  type RoomConnectionInfo,
  type SendActionResult,
  type TransportEventMap,
} from './transport';

export const DEFAULT_WEBRTC_ICE_SERVERS: RTCIceServer[] = [
  { urls: 'stun:stun.l.google.com:19302' },
  { urls: 'stun:stun1.l.google.com:19302' },
  { urls: 'stun:stun2.l.google.com:19302' },
  { urls: 'stun:stun.cloudflare.com:3478' },
];

export const DEFAULT_HEARTBEAT_INTERVAL_MS = 5000;
export const DEFAULT_LATENCY_EMIT_DELTA_MS = 25;
export const DEFAULT_RECONNECT_BASE_MS = 1200;
export const DEFAULT_MAX_RECONNECT_ATTEMPTS = 6;
export const DEFAULT_ACTION_TIMEOUT_MS = 10000;
export const DEFAULT_UNAVAILABLE_ID_MAX_RETRIES = 2;
export const DEFAULT_UNAVAILABLE_ID_RETRY_DELAY_MS = 1200;
export const SPECTATOR_BACKPRESSURE_LIMIT_BYTES = 512_000;

export function isConnectionBackpressured(
  conn: { readonly dataChannel?: { readonly bufferedAmount?: number } } | null | undefined,
  limitBytes = SPECTATOR_BACKPRESSURE_LIMIT_BYTES,
): boolean {
  const buffered = conn?.dataChannel?.bufferedAmount;
  return typeof buffered === 'number' && buffered > limitBytes;
}

export interface PeerLike {
  readonly destroyed: boolean;
  readonly disconnected: boolean;
  on(event: 'open', cb: () => void): unknown;
  on(event: 'connection', cb: (conn: DataConnection) => void): unknown;
  on(event: 'disconnected', cb: () => void): unknown;
  on(
    event: 'error',
    cb: (err: { readonly message?: string; readonly type?: string }) => void,
  ): unknown;
  reconnect(): void;
  destroy(): void;
}

export interface PeerJsConfigOptions {
  readonly host?: string;
  readonly port?: number;
  readonly path?: string;
  readonly secure?: boolean;
  readonly iceServers?: RTCIceServer[];
}

function buildPeerOptions(cfg?: PeerJsConfigOptions): PeerOptions {
  const opts: PeerOptions = {
    debug: 0,
    config: {
      iceServers: cfg?.iceServers ?? DEFAULT_WEBRTC_ICE_SERVERS,
    },
  };
  if (cfg?.host) opts.host = cfg.host;
  if (cfg?.port !== undefined) opts.port = cfg.port;
  if (cfg?.path) opts.path = cfg.path;
  if (cfg?.secure !== undefined) opts.secure = cfg.secure;
  return opts;
}

// ---------------------------------------------------------------------------
// PeerJS Host Transport
// ---------------------------------------------------------------------------

export interface PeerHostTransportOptions {
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: EngineAdapter;
  readonly roomCode?: string;
  /** Persistent Maine room code to claim first (retries on `unavailable-id` before fallback). */
  readonly preferredRoomCode?: string;
  readonly unavailableIdMaxRetries?: number;
  readonly unavailableIdRetryDelayMs?: number;
  readonly peerFactory?: (peerId: string, options: PeerOptions) => PeerLike;
  readonly difficulty?: Difficulty;
  readonly targetPlayerCount?: PlayerCount;
  readonly allowUndo?: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly expectedGmHash?: string;
  readonly peerConfig?: PeerJsConfigOptions;
  readonly baseUrl?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class PeerJsHostTransport implements GameTransport {
  readonly mode = 'online_host' as const;
  private readonly emitter = new TypedTransportEmitter();
  private readonly authority: HostAuthority;
  private readonly localPlayerId: string;
  private readonly baseUrl?: string;
  private roomCode: string;
  private inviteUrl: string;
  private watchInviteUrl: string;
  private hasPreferredRoomCode: boolean;
  private readonly unavailableIdMaxRetries: number;
  private readonly unavailableIdRetryDelayMs: number;
  private readonly peerFactory?: (peerId: string, options: PeerOptions) => PeerLike;
  private readonly peerConfig?: PeerJsConfigOptions;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;

  private peer: PeerLike | null = null;
  private readonly connectionsByPeerId = new Map<string, DataConnection>();
  private readonly peerIdToPlayerId = new Map<string, string>();
  private status: ConnectionStatus = 'connecting';
  private reconnectAttempt = 0;
  private unavailableIdRetries = 0;
  private fallbackCodeAttempts = 0;
  private lastSyncedAt: number | null = null;
  private errorMessage: string | null = null;
  private sweepTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private unavailableIdTimer: ReturnType<typeof setTimeout> | null = null;
  private requestCounter = 0;
  private disposed = false;

  constructor(options: PeerHostTransportOptions) {
    this.localPlayerId = options.playerId;
    this.baseUrl = options.baseUrl;
    const requestedCode = options.preferredRoomCode ?? options.roomCode;
    const normalizedRequested =
      typeof requestedCode === 'string' && requestedCode.trim().length > 0
        ? normalizeRoomCode(requestedCode)
        : null;
    this.hasPreferredRoomCode =
      normalizedRequested !== null && isValidRoomCode(normalizedRequested);
    this.roomCode = this.hasPreferredRoomCode ? normalizedRequested! : generateRoomCode();
    this.inviteUrl = buildInviteUrl(this.roomCode, this.baseUrl);
    this.watchInviteUrl = buildWatchInviteUrl(this.roomCode, this.baseUrl);
    this.unavailableIdMaxRetries =
      options.unavailableIdMaxRetries ?? DEFAULT_UNAVAILABLE_ID_MAX_RETRIES;
    this.unavailableIdRetryDelayMs =
      options.unavailableIdRetryDelayMs ?? DEFAULT_UNAVAILABLE_ID_RETRY_DELAY_MS;
    this.peerFactory = options.peerFactory;
    this.peerConfig = options.peerConfig;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.authority = new HostAuthority({
      roomCode: this.roomCode,
      mode: 'online_host',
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

    this.openPeer(options.peerConfig);
    this.sweepTimer = setInterval(() => {
      if (this.disposed) return;
      const lobbyMsg = this.authority.sweepPeerHeartbeats();
      if (lobbyMsg) {
        this.broadcast(lobbyMsg);
        this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
      }
    }, DEFAULT_HEARTBEAT_INTERVAL_MS);
  }

  private openPeer(peerConfig?: PeerJsConfigOptions): void {
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore teardown error before re-registering peer ID.
      }
    }
    const peerId = roomCodeToPeerId(this.roomCode);
    const peerOptions = buildPeerOptions(peerConfig);
    const peer: PeerLike = this.peerFactory
      ? this.peerFactory(peerId, peerOptions)
      : (new Peer(peerId, peerOptions) as unknown as PeerLike);
    this.peer = peer;

    peer.on('open', () => {
      if (this.disposed || this.peer !== peer) return;
      this.status = 'connected';
      this.reconnectAttempt = 0;
      this.unavailableIdRetries = 0;
      this.fallbackCodeAttempts = 0;
      this.errorMessage = null;
      this.lastSyncedAt = this.now();
      this.emitConnectionChanged();
      this.emitter.emit('lobbyChanged', this.authority.getLobby());
    });

    peer.on('connection', (conn: DataConnection) => {
      if (this.disposed || this.peer !== peer) {
        conn.close();
        return;
      }
      this.attachConnection(conn);
    });

    peer.on('disconnected', () => {
      if (this.disposed || this.peer !== peer) return;
      // Active WebRTC DataConnections survive signaling server hiccups; keep status
      // connected if peers are still open and reconnect signaling quietly.
      const hasOpenPeers = [...this.connectionsByPeerId.values()].some((c) => c.open);
      if (!hasOpenPeers) {
        this.status = 'reconnecting';
        this.emitConnectionChanged();
      }
      this.scheduleSignalingReconnect();
    });

    peer.on('error', (err) => {
      if (this.disposed || this.peer !== peer) return;
      const errType = (err as { type?: string }).type ?? 'peer_error';
      if (errType === 'unavailable-id') {
        try {
          if (!peer.destroyed) {
            peer.destroy();
          }
        } catch {
          // Ignore destroy errors.
        }
        if (this.peer === peer) {
          this.peer = null;
        }
        // Retry preferredRoomCode briefly first (e.g. after fast browser refresh while the
        // previous PeerJS signaling socket finishes releasing the room ID).
        if (this.hasPreferredRoomCode && this.unavailableIdRetries < this.unavailableIdMaxRetries) {
          this.unavailableIdRetries += 1;
          this.status = 'reconnecting';
          this.errorMessage = null;
          this.emitConnectionChanged();
          if (this.unavailableIdTimer !== null) {
            clearTimeout(this.unavailableIdTimer);
          }
          this.unavailableIdTimer = setTimeout(() => {
            this.unavailableIdTimer = null;
            if (!this.disposed) {
              this.openPeer(this.peerConfig);
            }
          }, this.unavailableIdRetryDelayMs);
          return;
        }

        // Retries exhausted: gracefully fall back to a freshly generated Maine room code.
        if (this.fallbackCodeAttempts < 3) {
          this.fallbackCodeAttempts += 1;
          this.hasPreferredRoomCode = false;
          this.unavailableIdRetries = 0;
          let fallback = generateRoomCode();
          while (fallback === this.roomCode) {
            fallback = generateRoomCode();
          }
          this.roomCode = fallback;
          this.inviteUrl = buildInviteUrl(this.roomCode, this.baseUrl);
          this.watchInviteUrl = buildWatchInviteUrl(this.roomCode, this.baseUrl);
          const lobbyMsg = this.authority.updateRoomCode(this.roomCode);
          this.mirrorSnapshot();
          this.status = 'connecting';
          this.errorMessage = null;
          this.emitConnectionChanged();
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
          this.openPeer(this.peerConfig);
          return;
        }

        this.status = 'error';
        this.errorMessage = `Room code ${this.roomCode} is currently in use. Create a fresh room.`;
        this.emitConnectionChanged();
        this.emitter.emit('error', { code: errType, message: this.errorMessage });
        return;
      }
      this.errorMessage = err.message || 'Signaling error occurred.';
      if (this.status !== 'connected') {
        this.status = 'reconnecting';
        this.scheduleSignalingReconnect();
      }
      this.emitConnectionChanged();
      this.emitter.emit('error', { code: errType, message: this.errorMessage });
    });
  }

  private scheduleSignalingReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    if (this.reconnectAttempt >= DEFAULT_MAX_RECONNECT_ATTEMPTS) {
      this.status = 'offline';
      this.errorMessage = 'Lost connection to signaling server.';
      this.emitConnectionChanged();
      return;
    }
    const delay = DEFAULT_RECONNECT_BASE_MS * Math.pow(2, Math.min(this.reconnectAttempt, 3));
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed || !this.peer || this.peer.destroyed) return;
      try {
        if (this.peer.disconnected) {
          this.peer.reconnect();
        }
      } catch {
        this.scheduleSignalingReconnect();
      }
    }, delay);
  }

  private attachConnection(conn: DataConnection): void {
    this.connectionsByPeerId.set(conn.peer, conn);

    conn.on('data', (raw: unknown) => {
      if (this.disposed) return;
      const msg = parseNetMessage(raw);
      if (!msg) return;
      this.handleGuestMessage(conn, msg);
    });

    conn.on('close', () => {
      this.connectionsByPeerId.delete(conn.peer);
      this.peerIdToPlayerId.delete(conn.peer);
      if (!this.disposed) {
        // Match strictly by conn.peer so a late-closing old socket after a browser
        // reload can NEVER clobber the player's newly rebound peerId connection.
        const lobbyMsg = this.authority.markPeerDisconnected(conn.peer);
        if (lobbyMsg) {
          this.broadcast(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
      }
    });

    conn.on('error', () => {
      if (this.disposed) return;
      const lobbyMsg = this.authority.markPeerDisconnected(conn.peer);
      if (lobbyMsg) {
        this.broadcast(lobbyMsg);
        this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
      }
    });
  }

  private handleGuestMessage(conn: DataConnection, msg: NetMessage): void {
    switch (msg.type) {
      case 'JOIN_REQUEST': {
        const result = this.authority.handleJoin(conn.peer, msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        // Evict any stale peerId previously mapped to this reloaded playerId
        for (const [oldPeerId, mappedPlayerId] of [...this.peerIdToPlayerId]) {
          if (mappedPlayerId === result.welcome.assignedPlayerId && oldPeerId !== conn.peer) {
            this.peerIdToPlayerId.delete(oldPeerId);
            const oldConn = this.connectionsByPeerId.get(oldPeerId);
            this.connectionsByPeerId.delete(oldPeerId);
            try {
              oldConn?.close();
            } catch {
              // Ignore teardown error on stale socket.
            }
          }
        }
        this.peerIdToPlayerId.set(conn.peer, result.welcome.assignedPlayerId);
        this.sendTo(conn, result.welcome);
        this.broadcast(result.broadcastLobby, conn.peer);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'SET_ROLE_REQUEST': {
        const result = this.authority.handleSetRole(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'CLAIM_SEAT_REQUEST': {
        const result = this.authority.handleClaimSeat(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'STEP_AWAY_REQUEST': {
        const result = this.authority.handleStepAway(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'PROXY_SEAT_REQUEST': {
        const result = this.authority.handleProxySeat(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'HOST_SEAT_CONTROL_REQUEST': {
        const result = this.authority.handleHostSeatControl(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'GM_COMMAND_REQUEST': {
        const result = this.authority.handleGmCommand(msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.hostMigrationNotice) {
          this.broadcast(result.hostMigrationNotice);
          this.emitter.emit('hostMigrated', {
            newRoomCode: result.hostMigrationNotice.newRoomCode,
            newHostPlayerId: result.hostMigrationNotice.newHostPlayerId,
            stateSeq: result.hostMigrationNotice.stateSeq,
          });
          // Cleanly release our PeerJS host ID if another peer is taking over the same room code.
          if (
            result.hostMigrationNotice.newRoomCode === this.roomCode &&
            result.hostMigrationNotice.newHostPlayerId !== this.localPlayerId &&
            this.peer &&
            !this.peer.destroyed
          ) {
            try {
              this.peer.destroy();
            } catch {
              // Ignore teardown error during GM host handoff.
            }
          }
        }
        break;
      }
      case 'LOBBY_UPDATE_REQUEST': {
        const lobbyMsg = this.authority.handleLobbyUpdate(msg);
        if (lobbyMsg) {
          this.broadcast(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
        break;
      }
      case 'ACTION_REQUEST': {
        const result = this.authority.handleActionRequest(msg);
        if (!result.ok) {
          this.sendTo(conn, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq,
            });
            if (welcome) {
              this.sendTo(conn, welcome);
            }
          }
          return;
        }
        if (result.duplicateAck) {
          this.sendTo(conn, result.stateUpdate);
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorSnapshot();
        this.broadcast(result.stateUpdate);
        this.emitter.emit('stateUpdated', {
          gameId: result.stateUpdate.gameId,
          stateSeq: result.stateUpdate.stateSeq,
          state: result.stateUpdate.state,
          events: result.stateUpdate.events,
          eventHistory: this.authority.getEventHistory(),
          isInitialSync: false,
          appliedAction: result.stateUpdate.appliedAction,
          undoStatus: result.stateUpdate.undoStatus,
          actedByPlayerId: result.stateUpdate.actedByPlayerId,
        });
        break;
      }
      case 'UNDO_REQUEST': {
        const result = this.authority.handleUndoRequest(msg);
        if (!result.ok) {
          this.sendTo(conn, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq ?? 0,
            });
            if (welcome) {
              this.sendTo(conn, welcome);
            }
          }
          return;
        }
        if (result.duplicateAck) {
          this.sendTo(conn, result.stateUpdate);
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorSnapshot();
        this.broadcast(result.stateUpdate);
        this.emitter.emit('stateUpdated', {
          gameId: result.stateUpdate.gameId,
          stateSeq: result.stateUpdate.stateSeq,
          state: result.stateUpdate.state,
          events: [],
          eventHistory: this.authority.getEventHistory(),
          isInitialSync: false,
          undoApplied: true,
          undoStatus: result.stateUpdate.undoStatus,
          actedByPlayerId: result.stateUpdate.actedByPlayerId,
        });
        break;
      }
      case 'BOARD_PING': {
        const normalizedPing: BoardPingMessage = {
          ...msg,
          investigatorId: msg.investigatorId ?? 'investigator',
          isSpectator:
            msg.isSpectator ??
            (msg.senderPlayerId ? this.authority.isSpectator(msg.senderPlayerId) : false),
        };
        this.broadcast(normalizedPing, conn.peer);
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ping_p_${normalizedPing.timestampMs}_${this.requestCounter}`,
          locationId: normalizedPing.locationId,
          investigatorId: normalizedPing.investigatorId ?? 'investigator',
          isSpectator: normalizedPing.isSpectator,
          senderName: normalizedPing.senderName,
          senderPlayerId: normalizedPing.senderPlayerId,
          timestampMs: normalizedPing.timestampMs,
        });
        break;
      }
      case 'RESYNC_REQUEST': {
        const welcome = this.authority.handleResync(msg);
        if (welcome) {
          this.sendTo(conn, welcome);
        }
        break;
      }
      case 'PING': {
        const pong = this.authority.handlePing(msg, conn.peer);
        this.sendTo(conn, pong);
        break;
      }
      case 'LEAVE_NOTICE': {
        const lobbyMsg = this.authority.handleLeave(msg.playerId);
        if (lobbyMsg) {
          this.broadcast(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
        break;
      }
      default:
        break;
    }
  }

  private sendTo(conn: DataConnection, message: NetMessage): void {
    const transmit = () => {
      if (this.disposed) return;
      try {
        conn.send(message);
      } catch {
        // Transient send failure will trigger heartbeat / close recovery.
      }
    };
    if (conn.open) {
      transmit();
    } else {
      conn.once('open', transmit);
    }
  }

  private broadcast(message: NetMessage, excludePeerId?: string): void {
    // Isolate each peer send and enforce WebRTC DataChannel backpressure for spectators
    // so one stalled cellular watcher never backs up host memory or delays seated players.
    for (const [peerId, conn] of [...this.connectionsByPeerId]) {
      if (excludePeerId && peerId === excludePeerId) continue;
      const mappedPlayerId = this.peerIdToPlayerId.get(peerId);
      if (
        mappedPlayerId &&
        this.authority.isSpectator(mappedPlayerId) &&
        isConnectionBackpressured(
          conn as unknown as { dataChannel?: { bufferedAmount?: number } },
        )
      ) {
        continue;
      }
      try {
        this.sendTo(conn, message);
      } catch {
        // Ignore isolated peer failure; close/heartbeat sweep handles cleanup.
      }
    }
  }

  private emitConnectionChanged(): void {
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  getConnectionInfo(): RoomConnectionInfo {
    const hostRole: ParticipantRole = this.authority.isSpectator(this.localPlayerId)
      ? 'spectator'
      : 'player';
    return {
      mode: this.mode,
      status: this.disposed ? 'offline' : this.status,
      roomCode: this.roomCode,
      inviteUrl: this.inviteUrl,
      watchInviteUrl: this.watchInviteUrl,
      localPlayerId: this.localPlayerId,
      isHost: true,
      role: hostRole,
      latencyMs: 0,
      reconnectAttempt: this.reconnectAttempt,
      lastSyncedAt: this.lastSyncedAt,
      errorMessage: this.errorMessage,
    };
  }

  getLobby(): LobbyState {
    return this.authority.getLobby();
  }

  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null {
    const state = this.authority.getState();
    if (!state) return null;
    return { stateSeq: this.authority.getStateSeq(), state };
  }

  getEventHistory(): readonly ResolutionEvent[] {
    return this.authority.getEventHistory();
  }

  getUndoStatus(): UndoStatus {
    return this.authority.getUndoStatus();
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
      this.broadcast(msg);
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
      this.broadcast(msg);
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
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  removeBotSeat(playerId: string): void {
    if (this.disposed) return;
    const res = this.authority.removeBotSeat(this.localPlayerId, playerId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setSeatBot(seatIndexOrPlayerId: number | string, isBot: boolean): void {
    if (this.disposed) return;
    const res = this.authority.setSeatBot(this.localPlayerId, seatIndexOrPlayerId, isBot);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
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
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setLocalRole(role: ParticipantRole): void {
    if (this.disposed) return;
    const res = this.authority.handleSetRole({
      protocolVersion: PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  claimSeat(investigatorId: InvestigatorId): void {
    if (this.disposed) return;
    const res = this.authority.handleClaimSeat({
      protocolVersion: PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  stepAwayToSpectate(): void {
    if (this.disposed) return;
    const res = this.authority.handleStepAway({
      protocolVersion: PROTOCOL_VERSION,
      type: 'STEP_AWAY_REQUEST',
      playerId: this.localPlayerId,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  toggleProxySeat(investigatorId: InvestigatorId, enable?: boolean): void {
    if (this.disposed) return;
    const res =
      enable === undefined
        ? this.authority.handleHostSeatControl({
            protocolVersion: PROTOCOL_VERSION,
            type: 'HOST_SEAT_CONTROL_REQUEST',
            playerId: this.localPlayerId,
            investigatorId,
            mode: 'toggle_proxy',
          })
        : this.authority.handleProxySeat({
            protocolVersion: PROTOCOL_VERSION,
            type: 'PROXY_SEAT_REQUEST',
            playerId: this.localPlayerId,
            investigatorId,
            enable,
          });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  releaseAfkSeat(investigatorId: InvestigatorId): void {
    if (this.disposed) return;
    const res = this.authority.handleHostSeatControl({
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: 'release_seat',
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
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
    this.broadcast(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.hostMigrationNotice) {
      this.broadcast(res.hostMigrationNotice);
      this.emitter.emit('hostMigrated', {
        newRoomCode: res.hostMigrationNotice.newRoomCode,
        newHostPlayerId: res.hostMigrationNotice.newHostPlayerId,
        stateSeq: res.hostMigrationNotice.stateSeq,
      });
    }
  }

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) {
      return { ok: false, reason: 'Room is closed.' };
    }
    const result = this.authority.startGame(this.localPlayerId, options);
    if (!result.ok) {
      return result;
    }
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.broadcast(result.lobbyMessage);
    this.broadcast(result.stateUpdate);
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
    const requestId = `host_${this.requestCounter}`;
    if (this.disposed) {
      return {
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Host transport is closed.',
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
    this.broadcast(handled.stateUpdate);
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
    const requestId = `host_undo_${this.requestCounter}`;
    if (this.disposed) {
      return {
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Host transport is closed.',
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
    this.broadcast(handled.stateUpdate);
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
    const isSpectator = options?.isSpectator ?? this.authority.isSpectator(this.localPlayerId);
    const msg: BoardPingMessage = {
      protocolVersion: PROTOCOL_VERSION,
      type: 'BOARD_PING',
      locationId,
      investigatorId,
      isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    };
    this.broadcast(msg);
    this.requestCounter += 1;
    this.emitter.emit('boardPing', {
      id: `ping_h_${timestampMs}_${this.requestCounter}`,
      locationId,
      investigatorId,
      isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    const lobbyMsg = this.authority.buildLobbyMessage();
    this.broadcast(lobbyMsg);
    this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
    const state = this.authority.getState();
    if (state) {
      this.emitter.emit('stateUpdated', {
        gameId: this.authority.getGameId(),
        stateSeq: this.authority.getStateSeq(),
        state,
        events: [],
        eventHistory: this.authority.getEventHistory(),
        actionLog: this.authority.getActionLog(),
        isInitialSync: true,
        undoStatus: this.authority.getUndoStatus(),
      });
    }
  }

  /**
   * Mobile wake / network recovery: silently restores PeerJS signaling if dropped
   * during background sleep while keeping active WebRTC DataConnections intact.
   */
  recoverConnection(): void {
    if (this.disposed) return;
    this.reconnectAttempt = 0;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (!this.peer || this.peer.destroyed) {
      this.openPeer(this.peerConfig);
    } else if (this.peer.disconnected) {
      try {
        this.peer.reconnect();
      } catch {
        this.scheduleSignalingReconnect();
      }
    }
    const lobbyMsg = this.authority.sweepPeerHeartbeats();
    if (lobbyMsg) {
      this.broadcast(lobbyMsg);
      this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
    } else {
      this.broadcast(this.authority.buildLobbyMessage());
    }
  }

  restoreFromBundle(bundle: SavedGameBundle):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) {
      return { ok: false, reason: 'Room is closed.' };
    }
    const hostName = this.authority.getLobby().players[0]?.name ?? 'Host';
    const restored = this.authority.restoreFromBundle(bundle, {
      newRoomCode: this.roomCode,
      newHostPlayerId: this.localPlayerId,
      newHostName: hostName,
      mode: 'online_host',
    });
    this.lastSyncedAt = this.now();
    this.mirrorSnapshot();
    this.broadcast(restored.lobbyMessage);
    this.broadcast(restored.stateUpdate);
    this.emitter.emit('lobbyChanged', restored.lobbyMessage.lobby);
    this.emitter.emit('stateUpdated', {
      stateSeq: restored.stateUpdate.stateSeq,
      state: restored.stateUpdate.state,
      events: [],
      eventHistory: this.authority.getEventHistory(),
      isInitialSync: true,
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
    if (this.sweepTimer !== null) {
      clearInterval(this.sweepTimer);
      this.sweepTimer = null;
    }
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.unavailableIdTimer !== null) {
      clearTimeout(this.unavailableIdTimer);
      this.unavailableIdTimer = null;
    }
    for (const conn of this.connectionsByPeerId.values()) {
      try {
        conn.close();
      } catch {
        // Ignore close errors during teardown.
      }
    }
    this.connectionsByPeerId.clear();
    this.peerIdToPlayerId.clear();
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore destroy errors.
      }
    }
    this.peer = null;
    this.emitter.clear();
  }
}

// ---------------------------------------------------------------------------
// PeerJS Guest Transport
// ---------------------------------------------------------------------------

export interface PeerGuestTransportOptions {
  readonly roomCode: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly asSpectator?: boolean;
  readonly peerConfig?: PeerJsConfigOptions;
  readonly baseUrl?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

interface PendingActionPromise {
  readonly resolve: (res: SendActionResult) => void;
  readonly timer: ReturnType<typeof setTimeout>;
}

export class PeerJsGuestTransport implements GameTransport {
  readonly mode = 'online_guest' as const;
  private readonly emitter = new TypedTransportEmitter();
  private readonly localPlayerId: string;
  private playerName: string;
  private readonly roomCode: string;
  private readonly hostPeerId: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly peerConfig?: PeerJsConfigOptions;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private asSpectator: boolean;
  private role: ParticipantRole;

  private peer: Peer | null = null;
  private hostConn: DataConnection | null = null;
  private lobby: LobbyState | null = null;
  private stateSeq = 0;
  private state: GameState | null = null;
  private eventHistory: ResolutionEvent[] = [];
  private undoStatus: UndoStatus = {
    canUndo: false,
    undoBlockedReason: UNDO_BLOCKED_EMPTY,
    depth: 0,
  };
  private status: ConnectionStatus = 'connecting';
  private latencyMs: number | null = null;
  private lastEmittedLatencyMs: number | null = null;
  private reconnectAttempt = 0;
  private lastSyncedAt: number | null = null;
  private errorMessage: string | null = null;
  private lastPongAt = 0;
  private pingNonce = 0;
  private requestCounter = 0;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly pendingRequests = new Map<string, PendingActionPromise>();
  private disposed = false;

  constructor(options: PeerGuestTransportOptions) {
    this.localPlayerId = options.playerId;
    this.playerName = options.playerName;
    this.roomCode = normalizeRoomCode(options.roomCode);
    this.hostPeerId = roomCodeToPeerId(this.roomCode);
    this.inviteUrl = buildInviteUrl(this.roomCode, options.baseUrl);
    this.watchInviteUrl = buildWatchInviteUrl(this.roomCode, options.baseUrl);
    this.asSpectator = options.asSpectator ?? false;
    this.role = this.asSpectator ? 'spectator' : 'player';
    this.peerConfig = options.peerConfig;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.initPeer();
  }

  private initPeer(): void {
    const peer = new Peer(buildPeerOptions(this.peerConfig));
    this.peer = peer;

    peer.on('open', () => {
      if (this.disposed) return;
      if (!this.hostConn || !this.hostConn.open) {
        this.connectToHost();
      }
    });

    peer.on('disconnected', () => {
      if (this.disposed) return;
      // Existing P2P DataChannel to host survives signaling hiccups; only reconnect
      // signaling silently without tearing down an open game channel.
      if (this.hostConn && this.hostConn.open) {
        this.scheduleSignalingOnlyReconnect();
        return;
      }
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.scheduleReconnect();
    });

    peer.on('error', (err) => {
      if (this.disposed) return;
      const errType = (err as { type?: string }).type ?? 'peer_error';
      if (errType === 'peer-unavailable') {
        this.errorMessage = `Room ${this.roomCode} was not found or the host is offline. Check the code or tap Host New Table.`;
      } else {
        this.errorMessage = err.message || 'Connection error with host.';
      }
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.emitter.emit('error', { code: errType, message: this.errorMessage });
      this.scheduleReconnect();
    });
  }

  private connectToHost(): void {
    if (this.disposed || !this.peer || this.peer.destroyed) return;
    if (this.hostConn) {
      try {
        this.hostConn.close();
      } catch {
        // Ignore.
      }
    }

    const conn = this.peer.connect(this.hostPeerId, { reliable: true });
    this.hostConn = conn;

    conn.on('open', () => {
      if (this.disposed) return;
      this.reconnectAttempt = 0;
      this.errorMessage = null;
      this.lastPongAt = this.now();
      this.send({
        protocolVersion: PROTOCOL_VERSION,
        type: 'JOIN_REQUEST',
        playerId: this.localPlayerId,
        name: this.playerName,
        asSpectator: this.asSpectator,
        resumeStateSeq: this.stateSeq > 0 ? this.stateSeq : undefined,
      });
      this.startHeartbeat();
    });

    conn.on('data', (raw: unknown) => {
      if (this.disposed) return;
      const msg = parseNetMessage(raw);
      if (!msg) return;
      this.handleHostMessage(msg);
    });

    conn.on('close', () => {
      if (this.disposed) return;
      this.stopHeartbeat();
      this.rejectAllPending('disconnected', 'Connection to host closed.');
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.scheduleReconnect();
    });

    conn.on('error', () => {
      if (this.disposed) return;
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.scheduleReconnect();
    });
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      if (this.disposed) return;
      const now = this.now();
      if (this.lastPongAt > 0 && now - this.lastPongAt > DEFAULT_HEARTBEAT_INTERVAL_MS * 3.5) {
        this.status = 'reconnecting';
        this.emitConnectionChanged();
        this.scheduleReconnect();
        return;
      }
      this.pingNonce += 1;
      this.send({
        protocolVersion: PROTOCOL_VERSION,
        type: 'PING',
        playerId: this.localPlayerId,
        sentAt: now,
        nonce: this.pingNonce,
      });
    }, DEFAULT_HEARTBEAT_INTERVAL_MS);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private scheduleSignalingOnlyReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed || !this.peer || this.peer.destroyed) return;
      try {
        if (this.peer.disconnected) {
          this.peer.reconnect();
        }
      } catch {
        // Ignore; P2P channel remains active.
      }
    }, DEFAULT_RECONNECT_BASE_MS);
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    if (this.reconnectAttempt >= DEFAULT_MAX_RECONNECT_ATTEMPTS) {
      this.status = 'offline';
      this.errorMessage =
        'Host appears offline. You can Claim Host & Resume from your local mirrored snapshot.';
      this.emitConnectionChanged();
      return;
    }
    const delay = DEFAULT_RECONNECT_BASE_MS * Math.pow(2, Math.min(this.reconnectAttempt, 3));
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed || !this.peer || this.peer.destroyed) return;
      try {
        if (this.peer.disconnected) {
          this.peer.reconnect();
        } else {
          this.connectToHost();
        }
      } catch {
        this.scheduleReconnect();
      }
    }, delay);
  }

  private handleHostMessage(msg: NetMessage): void {
    const now = this.now();
    switch (msg.type) {
      case 'WELCOME': {
        this.status = 'connected';
        this.lastSyncedAt = now;
        this.lastPongAt = now;
        this.errorMessage = null;
        this.lobby = msg.lobby;
        this.role =
          msg.role ??
          ((msg.lobby.spectators ?? []).some((s) => s.playerId === this.localPlayerId)
            ? 'spectator'
            : 'player');
        this.asSpectator = this.role === 'spectator';
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', msg.lobby);
        if (msg.undoStatus) {
          this.undoStatus = msg.undoStatus;
        }
        if (msg.state !== null) {
          const alreadyUpToDate = this.state !== null && msg.stateSeq === this.stateSeq;
          this.state = msg.state;
          this.stateSeq = msg.stateSeq;
          this.eventHistory = [...msg.eventHistory];
          this.mirrorSnapshot();
          if (!alreadyUpToDate) {
            this.emitter.emit('stateUpdated', {
              gameId: msg.gameId ?? msg.lobby.gameId,
              stateSeq: msg.stateSeq,
              state: msg.state,
              events: [],
              eventHistory: this.eventHistory,
              actionLog: msg.actionLog,
              isInitialSync: true,
              undoStatus: this.undoStatus,
            });
          }
        }
        break;
      }
      case 'LOBBY_STATE': {
        this.lobby = msg.lobby;
        const nextRole: ParticipantRole = (msg.lobby.spectators ?? []).some(
          (s) => s.playerId === this.localPlayerId,
        )
          ? 'spectator'
          : 'player';
        if (nextRole !== this.role) {
          this.role = nextRole;
          this.asSpectator = nextRole === 'spectator';
          this.emitConnectionChanged();
        }
        this.emitter.emit('lobbyChanged', msg.lobby);
        break;
      }
      case 'STATE_UPDATE': {
        if (msg.stateSeq < this.stateSeq) {
          return;
        }
        this.state = msg.state;
        this.stateSeq = msg.stateSeq;
        if (msg.undoApplied && typeof msg.eventHistoryLength === 'number') {
          this.eventHistory = this.eventHistory.slice(0, msg.eventHistoryLength);
        } else if (msg.events.length > 0) {
          this.eventHistory.push(...msg.events);
        }
        if (msg.undoStatus) {
          this.undoStatus = msg.undoStatus;
        }
        this.lastSyncedAt = now;
        this.mirrorSnapshot();
        if (msg.lastRequestId) {
          this.resolvePending(msg.lastRequestId, { ok: true, requestId: msg.lastRequestId });
        }
        this.emitter.emit('stateUpdated', {
          gameId: msg.gameId ?? this.lobby?.gameId,
          stateSeq: msg.stateSeq,
          state: msg.state,
          events: msg.events,
          eventHistory: this.eventHistory,
          isInitialSync: false,
          appliedAction: msg.appliedAction,
          undoApplied: msg.undoApplied,
          undoStatus: this.undoStatus,
          actedByPlayerId: msg.actedByPlayerId,
        });
        break;
      }
      case 'BOARD_PING': {
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ping_g_${msg.timestampMs}_${this.requestCounter}`,
          locationId: msg.locationId,
          investigatorId: msg.investigatorId ?? 'investigator',
          isSpectator: msg.isSpectator,
          senderName: msg.senderName,
          senderPlayerId: msg.senderPlayerId,
          timestampMs: msg.timestampMs,
        });
        break;
      }
      case 'ACTION_REJECTED': {
        this.resolvePending(msg.requestId, {
          ok: false,
          requestId: msg.requestId,
          code: msg.code,
          reason: msg.reason,
        });
        this.emitter.emit('actionRejected', {
          requestId: msg.requestId,
          code: msg.code,
          reason: msg.reason,
          authoritativeStateSeq: msg.authoritativeStateSeq,
        });
        if (
          (msg.code === 'stale_sequence' || msg.code === 'stale_state') &&
          msg.authoritativeStateSeq > this.stateSeq
        ) {
          this.requestResync();
        }
        break;
      }
      case 'PONG': {
        this.lastPongAt = now;
        const nextLatency = Math.max(0, now - msg.sentAt);
        const statusChanged = this.status !== 'connected';
        this.latencyMs = nextLatency;
        if (statusChanged) {
          this.status = 'connected';
        }
        const latencyShifted =
          this.lastEmittedLatencyMs === null ||
          Math.abs(nextLatency - this.lastEmittedLatencyMs) >= DEFAULT_LATENCY_EMIT_DELTA_MS;
        if (statusChanged || latencyShifted) {
          this.emitConnectionChanged();
        }
        break;
      }
      case 'HOST_MIGRATION_NOTICE': {
        this.emitter.emit('hostMigrated', {
          newRoomCode: msg.newRoomCode,
          newHostPlayerId: msg.newHostPlayerId,
          stateSeq: msg.stateSeq,
        });
        break;
      }
      case 'ERROR_NOTICE': {
        this.errorMessage = msg.message;
        this.emitConnectionChanged();
        this.emitter.emit('error', { code: msg.code, message: msg.message });
        break;
      }
      default:
        break;
    }
  }

  private send(message: NetMessage): boolean {
    if (!this.hostConn || !this.hostConn.open) {
      return false;
    }
    try {
      this.hostConn.send(message);
      return true;
    } catch {
      return false;
    }
  }

  private resolvePending(requestId: string, result: SendActionResult): void {
    const entry = this.pendingRequests.get(requestId);
    if (!entry) return;
    clearTimeout(entry.timer);
    this.pendingRequests.delete(requestId);
    entry.resolve(result);
  }

  private rejectAllPending(code: ActionRejectionCode, reason: string): void {
    for (const [requestId, entry] of this.pendingRequests) {
      clearTimeout(entry.timer);
      entry.resolve({ ok: false, requestId, code, reason });
    }
    this.pendingRequests.clear();
  }

  private emitConnectionChanged(): void {
    this.lastEmittedLatencyMs = this.latencyMs;
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  getConnectionInfo(): RoomConnectionInfo {
    return {
      mode: this.mode,
      status: this.disposed ? 'offline' : this.status,
      roomCode: this.roomCode,
      inviteUrl: this.inviteUrl,
      watchInviteUrl: this.watchInviteUrl,
      localPlayerId: this.localPlayerId,
      isHost: false,
      role: this.role,
      latencyMs: this.latencyMs,
      reconnectAttempt: this.reconnectAttempt,
      lastSyncedAt: this.lastSyncedAt,
      errorMessage: this.errorMessage,
    };
  }

  getLobby(): LobbyState | null {
    return this.lobby;
  }

  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null {
    if (!this.state) return null;
    return { stateSeq: this.stateSeq, state: this.state };
  }

  getEventHistory(): readonly ResolutionEvent[] {
    return this.eventHistory;
  }

  getUndoStatus(): UndoStatus {
    return this.undoStatus;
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
    if (patch.name) {
      this.playerName = patch.name;
    }
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
  }

  updateLobbySettings(_patch: {
    readonly difficulty?: Difficulty;
    readonly targetPlayerCount?: PlayerCount;
    readonly seed?: number | null;
    readonly allowUndo?: boolean;
    readonly winnableDealsOnly?: boolean;
  }): void {
    // Only the host may mutate lobby settings; guests ignore cleanly.
  }

  setLocalRole(role: ParticipantRole): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
  }

  claimSeat(investigatorId: InvestigatorId): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
    });
  }

  stepAwayToSpectate(): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'STEP_AWAY_REQUEST',
      playerId: this.localPlayerId,
    });
  }

  toggleProxySeat(investigatorId: InvestigatorId, enable?: boolean): void {
    const seat = this.lobby?.players.find((p) =>
      p.assignedInvestigatorIds.includes(investigatorId),
    );
    const nextEnable = enable ?? seat?.proxyByPlayerId !== this.localPlayerId;
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'PROXY_SEAT_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      enable: nextEnable,
    });
  }

  releaseAfkSeat(investigatorId: InvestigatorId): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: 'release_seat',
    });
  }

  assignBotToSeat(investigatorId: InvestigatorId, enable: boolean): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: enable ? 'assign_bot' : 'release_bot',
    });
  }

  sendGmCommand(gmHashProof: string, command: GmCommand): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'GM_COMMAND_REQUEST',
      playerId: this.localPlayerId,
      gmHashProof,
      command,
    });
  }

  startGame(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Only the room host can start the expedition.' };
  }

  sendAction(action: GameAction): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `gst_${this.localPlayerId}_${this.requestCounter}`;
    if (this.disposed || this.status !== 'connected') {
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Not connected to the room host.',
      });
    }

    const sent = this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: this.stateSeq,
      expectedStateSeq: this.stateSeq,
      requestId,
      playerId: this.localPlayerId,
      action,
    });

    if (!sent) {
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Failed to transmit action to host.',
      });
    }

    return new Promise<SendActionResult>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Timed out waiting for host confirmation.',
        });
      }, DEFAULT_ACTION_TIMEOUT_MS);
      this.pendingRequests.set(requestId, { resolve, timer });
    });
  }

  sendUndo(): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `gst_undo_${this.localPlayerId}_${this.requestCounter}`;
    if (this.disposed || this.status !== 'connected') {
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Not connected to the room host.',
      });
    }
    const sent = this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'UNDO_REQUEST',
      seq: this.stateSeq,
      expectedStateSeq: this.stateSeq,
      requestId,
      playerId: this.localPlayerId,
    });
    if (!sent) {
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Failed to transmit undo request to host.',
      });
    }
    return new Promise<SendActionResult>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Timed out waiting for host undo confirmation.',
        });
      }, DEFAULT_ACTION_TIMEOUT_MS);
      this.pendingRequests.set(requestId, { resolve, timer });
    });
  }

  sendBoardPing(
    locationId: LocationId,
    investigatorId: InvestigatorId,
    senderName: string,
    options?: { readonly isSpectator?: boolean },
  ): void {
    if (this.disposed) return;
    const timestampMs = this.now();
    const isSpectator = options?.isSpectator ?? this.role === 'spectator';
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'BOARD_PING',
      locationId,
      investigatorId,
      isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
    this.requestCounter += 1;
    this.emitter.emit('boardPing', {
      id: `ping_gloc_${timestampMs}_${this.requestCounter}`,
      locationId,
      investigatorId,
      isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'RESYNC_REQUEST',
      playerId: this.localPlayerId,
      lastStateSeq: this.stateSeq,
    });
  }

  /**
   * Mobile wake / network recovery: resets reconnect backoff and immediately
   * verifies host link health or reconnects + resyncs without duplicating events.
   */
  recoverConnection(): void {
    if (this.disposed) return;
    this.reconnectAttempt = 0;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (!this.peer || this.peer.destroyed) {
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.initPeer();
      return;
    }
    if (this.peer.disconnected) {
      try {
        this.peer.reconnect();
      } catch {
        this.scheduleReconnect();
      }
    }
    if (!this.hostConn || !this.hostConn.open) {
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.connectToHost();
      return;
    }
    // Channel appears open after background sleep: probe with PING + RESYNC_REQUEST.
    this.pingNonce += 1;
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'PING',
      playerId: this.localPlayerId,
      sentAt: this.now(),
      nonce: this.pingNonce,
    });
    this.requestResync();
  }

  restoreFromBundle(): { readonly ok: false; readonly reason: string } {
    return {
      ok: false,
      reason: 'Claim Host & Resume first to restore a saved snapshot.',
    };
  }

  private mirrorSnapshot(): void {
    if (!this.state || !this.lobby) return;
    const bundle = createSavedGameBundle({
      roomCode: this.roomCode,
      stateSeq: this.stateSeq,
      lobby: this.lobby,
      state: this.state,
      eventHistory: this.eventHistory,
      savedAt: this.now(),
    });
    saveMirroredSnapshot(bundle, this.storage);
  }

  dispose(): void {
    this.disposed = true;
    this.stopHeartbeat();
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.send({
      protocolVersion: PROTOCOL_VERSION,
      type: 'LEAVE_NOTICE',
      playerId: this.localPlayerId,
    });
    this.rejectAllPending('disconnected', 'Left the room.');
    if (this.hostConn) {
      try {
        this.hostConn.close();
      } catch {
        // Ignore.
      }
      this.hostConn = null;
    }
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore.
      }
    }
    this.peer = null;
    this.emitter.clear();
  }
}
