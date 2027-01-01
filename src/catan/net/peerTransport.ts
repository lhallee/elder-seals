/**
 * PeerJS WebRTC Host-Authoritative and Guest Transports for Isles of Casco.
 *
 * Features:
 * - Persistent `IC-XXXX` room codes mapped to `isles-of-casco-v1-ic-xxxx` PeerJS IDs
 * - Multi-STUN ICE servers (Google + Cloudflare) for reliable NAT traversal
 * - STRICT per-peer hidden-hand / hidden-VP / devDeck redaction on every
 *   `WELCOME` and `STATE_UPDATE`
 * - Host-key-encrypted recovery envelope mirrored on guests + full host mirror
 * - Spectator DataChannel backpressure guard (512 KB)
 * - Automatic heartbeat PING/PONG, exponential backoff reconnect, and mobile
 *   `visibilitychange` / `online` wake recovery (`recoverConnection()`)
 */

import { Peer, type DataConnection, type PeerOptions } from 'peerjs';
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
  CATAN_UNDO_BLOCKED_EMPTY,
  CatanHostAuthority,
  type CatanAuthoritativeUpdate,
} from './hostAuthority';
import {
  CATAN_PROTOCOL_VERSION,
  createCatanSavedGameBundle,
  parseCatanNetMessage,
  type CatanActionRejectionCode,
  type CatanBoardPingMessage,
  type CatanConnectionStatus,
  type CatanGmCommand,
  type CatanHostMigrationNoticeMessage,
  type CatanLobbyState,
  type CatanNetMessage,
  type CatanParticipantRole,
  type CatanSavedGameBundle,
  type CatanUndoStatus,
} from './protocol';
import type { EncryptedRecoveryEnvelope } from './recoveryCrypto';
import type { CatanViewerState } from './redaction';
import {
  buildCatanInviteUrl,
  buildCatanWatchInviteUrl,
  catanRoomCodeToPeerId,
  generateCatanRoomCode,
  isValidCatanRoomCode,
  normalizeCatanRoomCode,
} from './roomCodes';
import {
  saveCatanHostRecoveryKey,
  saveCatanMirroredSnapshot,
} from './storage';
import {
  CatanTypedTransportEmitter,
  type CatanGameTransport,
  type CatanRoomConnectionInfo,
  type CatanSendActionResult,
  type CatanTransportEventMap,
} from './transport';

export const CATAN_WEBRTC_ICE_SERVERS: RTCIceServer[] = [
  { urls: 'stun:stun.l.google.com:19302' },
  { urls: 'stun:stun1.l.google.com:19302' },
  { urls: 'stun:stun2.l.google.com:19302' },
  { urls: 'stun:stun.cloudflare.com:3478' },
];

export const CATAN_HEARTBEAT_INTERVAL_MS = 5000;
export const CATAN_RECONNECT_BASE_MS = 1200;
export const CATAN_MAX_RECONNECT_ATTEMPTS = 6;
export const CATAN_ACTION_TIMEOUT_MS = 10000;
export const CATAN_UNAVAILABLE_ID_MAX_RETRIES = 2;
export const CATAN_UNAVAILABLE_ID_RETRY_DELAY_MS = 1200;
export const CATAN_SPECTATOR_BACKPRESSURE_LIMIT_BYTES = 512_000;

export function isCatanConnectionBackpressured(
  conn: { readonly dataChannel?: { readonly bufferedAmount?: number } } | null | undefined,
  limitBytes = CATAN_SPECTATOR_BACKPRESSURE_LIMIT_BYTES,
): boolean {
  const buffered = conn?.dataChannel?.bufferedAmount;
  return typeof buffered === 'number' && buffered > limitBytes;
}

export interface CatanPeerLike {
  readonly destroyed: boolean;
  readonly disconnected: boolean;
  on(event: 'open', cb: () => void): unknown;
  on(event: 'connection', cb: (conn: DataConnection) => void): unknown;
  on(event: 'disconnected', cb: () => void): unknown;
  on(
    event: 'error',
    cb: (err: { readonly message?: string; readonly type?: string }) => void,
  ): unknown;
  connect?(peerId: string, options?: { reliable?: boolean; serialization?: string }): DataConnection;
  reconnect(): void;
  destroy(): void;
}

export interface CatanPeerJsConfigOptions {
  readonly host?: string;
  readonly port?: number;
  readonly path?: string;
  readonly secure?: boolean;
  readonly iceServers?: RTCIceServer[];
}

function buildPeerOptions(cfg?: CatanPeerJsConfigOptions): PeerOptions {
  const opts: PeerOptions = {
    debug: 0,
    config: {
      iceServers: cfg?.iceServers ?? CATAN_WEBRTC_ICE_SERVERS,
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

export interface CatanPeerHostTransportOptions {
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: CatanEngineAdapter;
  readonly roomCode?: string;
  readonly preferredRoomCode?: string;
  readonly unavailableIdMaxRetries?: number;
  readonly unavailableIdRetryDelayMs?: number;
  readonly peerFactory?: (peerId: string, options: PeerOptions) => CatanPeerLike;
  readonly targetPlayerCount?: PlayerCount;
  readonly boardLayout?: BoardLayout;
  readonly victoryPointsToWin?: number;
  readonly allowUndo?: boolean;
  readonly expectedGmHash?: string;
  readonly recoveryKey?: string;
  readonly peerConfig?: CatanPeerJsConfigOptions;
  readonly baseUrl?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class CatanPeerJsHostTransport implements CatanGameTransport {
  readonly mode = 'online_host' as const;
  private readonly emitter = new CatanTypedTransportEmitter();
  private readonly authority: CatanHostAuthority;
  private readonly localPlayerId: string;
  private readonly baseUrl?: string;
  private roomCode: string;
  private inviteUrl: string;
  private watchInviteUrl: string;
  private hasPreferredRoomCode: boolean;
  private readonly unavailableIdMaxRetries: number;
  private readonly unavailableIdRetryDelayMs: number;
  private readonly peerFactory?: (peerId: string, options: PeerOptions) => CatanPeerLike;
  private readonly peerConfig?: CatanPeerJsConfigOptions;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;

  private peer: CatanPeerLike | null = null;
  private readonly connectionsByPeerId = new Map<string, DataConnection>();
  private readonly peerIdToPlayerId = new Map<string, string>();
  private status: CatanConnectionStatus = 'connecting';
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

  constructor(options: CatanPeerHostTransportOptions) {
    this.localPlayerId = options.playerId;
    this.baseUrl = options.baseUrl;
    const requestedCode = options.preferredRoomCode ?? options.roomCode;
    const normalizedRequested =
      typeof requestedCode === 'string' && requestedCode.trim().length > 0
        ? normalizeCatanRoomCode(requestedCode)
        : null;
    this.hasPreferredRoomCode =
      normalizedRequested !== null && isValidCatanRoomCode(normalizedRequested);
    this.roomCode = this.hasPreferredRoomCode ? normalizedRequested! : generateCatanRoomCode();
    this.inviteUrl = buildCatanInviteUrl(this.roomCode, this.baseUrl);
    this.watchInviteUrl = buildCatanWatchInviteUrl(this.roomCode, this.baseUrl);
    this.unavailableIdMaxRetries =
      options.unavailableIdMaxRetries ?? CATAN_UNAVAILABLE_ID_MAX_RETRIES;
    this.unavailableIdRetryDelayMs =
      options.unavailableIdRetryDelayMs ?? CATAN_UNAVAILABLE_ID_RETRY_DELAY_MS;
    this.peerFactory = options.peerFactory;
    this.peerConfig = options.peerConfig;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.authority = new CatanHostAuthority({
      roomCode: this.roomCode,
      mode: 'online_host',
      hostPlayerId: options.playerId,
      hostName: options.playerName,
      engine: options.engine,
      targetPlayerCount: options.targetPlayerCount,
      boardLayout: options.boardLayout,
      victoryPointsToWin: options.victoryPointsToWin,
      allowUndo: options.allowUndo,
      expectedGmHash: options.expectedGmHash,
      recoveryKey: options.recoveryKey,
      now: this.now,
    });

    saveCatanHostRecoveryKey(this.roomCode, this.authority.getRecoveryKey(), this.storage);
    this.openPeer(options.peerConfig);
    this.sweepTimer = setInterval(() => {
      if (this.disposed) return;
      const lobbyMsg = this.authority.sweepPeerHeartbeats();
      if (lobbyMsg) {
        this.broadcastPublic(lobbyMsg);
        this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
      }
    }, CATAN_HEARTBEAT_INTERVAL_MS);
  }

  private openPeer(peerConfig?: CatanPeerJsConfigOptions): void {
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore teardown error.
      }
    }
    const peerId = catanRoomCodeToPeerId(this.roomCode);
    const peerOptions = buildPeerOptions(peerConfig);
    const peer: CatanPeerLike = this.peerFactory
      ? this.peerFactory(peerId, peerOptions)
      : (new Peer(peerId, peerOptions) as unknown as CatanPeerLike);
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
      this.emitter.emit('lobbyChanged', this.authority.getPublicLobby());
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
      const hasOpenPeers = [...this.connectionsByPeerId.values()].some((c) => c.open);
      if (!hasOpenPeers) {
        this.status = 'reconnecting';
        this.emitConnectionChanged();
      }
      this.scheduleSignalingReconnect();
    });

    peer.on('error', (err) => {
      if (this.disposed || this.peer !== peer) return;
      const errType = err.type ?? 'peer_error';
      if (errType === 'unavailable-id') {
        try {
          if (!peer.destroyed) peer.destroy();
        } catch {
          // Ignore destroy error.
        }
        if (this.peer === peer) this.peer = null;

        if (this.hasPreferredRoomCode && this.unavailableIdRetries < this.unavailableIdMaxRetries) {
          this.unavailableIdRetries += 1;
          this.status = 'reconnecting';
          this.errorMessage = null;
          this.emitConnectionChanged();
          if (this.unavailableIdTimer !== null) clearTimeout(this.unavailableIdTimer);
          this.unavailableIdTimer = setTimeout(() => {
            this.unavailableIdTimer = null;
            if (!this.disposed) this.openPeer(this.peerConfig);
          }, this.unavailableIdRetryDelayMs);
          return;
        }

        if (this.fallbackCodeAttempts < 3) {
          this.fallbackCodeAttempts += 1;
          this.hasPreferredRoomCode = false;
          this.unavailableIdRetries = 0;
          let fallback = generateCatanRoomCode();
          while (fallback === this.roomCode) {
            fallback = generateCatanRoomCode();
          }
          this.roomCode = fallback;
          this.inviteUrl = buildCatanInviteUrl(this.roomCode, this.baseUrl);
          this.watchInviteUrl = buildCatanWatchInviteUrl(this.roomCode, this.baseUrl);
          saveCatanHostRecoveryKey(this.roomCode, this.authority.getRecoveryKey(), this.storage);
          const lobbyMsg = this.authority.updateRoomCode(this.roomCode);
          this.mirrorHostSnapshot();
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
    if (this.reconnectAttempt >= CATAN_MAX_RECONNECT_ATTEMPTS) {
      this.status = 'offline';
      this.errorMessage = 'Lost connection to signaling server.';
      this.emitConnectionChanged();
      return;
    }
    const delay = CATAN_RECONNECT_BASE_MS * Math.pow(2, Math.min(this.reconnectAttempt, 3));
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed || !this.peer || this.peer.destroyed) return;
      try {
        if (this.peer.disconnected) this.peer.reconnect();
      } catch {
        this.scheduleSignalingReconnect();
      }
    }, delay);
  }

  private attachConnection(conn: DataConnection): void {
    this.connectionsByPeerId.set(conn.peer, conn);

    conn.on('data', (raw: unknown) => {
      if (this.disposed) return;
      const msg = parseCatanNetMessage(raw);
      if (!msg) return;
      this.handleGuestMessage(conn, msg);
    });

    conn.on('close', () => {
      this.connectionsByPeerId.delete(conn.peer);
      this.peerIdToPlayerId.delete(conn.peer);
      if (!this.disposed) {
        const lobbyMsg = this.authority.markPeerDisconnected(conn.peer);
        if (lobbyMsg) {
          this.broadcastPublic(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
      }
    });

    conn.on('error', () => {
      if (this.disposed) return;
      const lobbyMsg = this.authority.markPeerDisconnected(conn.peer);
      if (lobbyMsg) {
        this.broadcastPublic(lobbyMsg);
        this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
      }
    });
  }

  private verifyBoundGuestSender(conn: DataConnection, msg: CatanNetMessage): string | null {
    const boundPlayerId = this.peerIdToPlayerId.get(conn.peer);
    if (msg.type === 'JOIN_REQUEST') {
      if (msg.playerId === this.localPlayerId) {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'spoofed_player_id',
          message: 'Guests cannot join using the Host playerId.',
        });
        return null;
      }
      if (boundPlayerId && boundPlayerId !== msg.playerId) {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'spoofed_player_id',
          message: 'Sender peer does not match bound playerId.',
        });
        return null;
      }
      return msg.playerId;
    }

    if (!boundPlayerId) {
      if (msg.type === 'ACTION_REQUEST' || msg.type === 'UNDO_REQUEST') {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ACTION_REJECTED',
          requestId: msg.requestId ?? 'unauth',
          seq: msg.seq ?? this.authority.getStateSeq(),
          code: 'unauthorized_player',
          reason: 'Peer must complete JOIN_REQUEST before sending actions.',
          authoritativeStateSeq: this.authority.getStateSeq(),
        });
      } else {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'peer_not_authenticated',
          message: 'Peer must complete JOIN_REQUEST first.',
        });
      }
      return null;
    }

    const claimedPlayerId =
      msg.type === 'BOARD_PING'
        ? msg.senderPlayerId ?? boundPlayerId
        : 'playerId' in msg
          ? msg.playerId
          : null;

    if (claimedPlayerId !== boundPlayerId) {
      if (msg.type === 'ACTION_REQUEST' || msg.type === 'UNDO_REQUEST') {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ACTION_REJECTED',
          requestId: msg.requestId ?? 'spoof',
          seq: msg.seq ?? this.authority.getStateSeq(),
          code: 'unauthorized_player',
          reason: 'Sender peer does not match claimed playerId.',
          authoritativeStateSeq: this.authority.getStateSeq(),
        });
      } else {
        this.sendTo(conn, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'spoofed_player_id',
          message: 'Sender peer does not match claimed playerId.',
        });
      }
      return null;
    }
    return boundPlayerId;
  }

  private handleGuestMessage(conn: DataConnection, msg: CatanNetMessage): void {
    const verifiedPlayerId = this.verifyBoundGuestSender(conn, msg);
    if (!verifiedPlayerId) {
      return;
    }
    switch (msg.type) {
      case 'JOIN_REQUEST': {
        const result = this.authority.handleJoin(conn.peer, msg);
        if (!result.ok) {
          this.sendTo(conn, result.error);
          return;
        }
        for (const [oldPeerId, mappedPlayerId] of [...this.peerIdToPlayerId]) {
          if (mappedPlayerId === result.welcome.assignedPlayerId && oldPeerId !== conn.peer) {
            this.peerIdToPlayerId.delete(oldPeerId);
            const oldConn = this.connectionsByPeerId.get(oldPeerId);
            this.connectionsByPeerId.delete(oldPeerId);
            try {
              oldConn?.close();
            } catch {
              // Ignore teardown error.
            }
          }
        }
        this.peerIdToPlayerId.set(conn.peer, result.welcome.assignedPlayerId);
        this.sendTo(conn, result.welcome);
        this.broadcastPublic(result.broadcastLobby, conn.peer);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'SET_ROLE_REQUEST': {
        const res = this.authority.handleSetRole(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        break;
      }
      case 'CLAIM_SEAT_REQUEST': {
        const res = this.authority.handleClaimSeat(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        if (res.refreshProjections) this.refreshAllPeerProjections();
        break;
      }
      case 'STEP_AWAY_REQUEST': {
        const res = this.authority.handleStepAway(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        if (res.refreshProjections) this.refreshAllPeerProjections();
        break;
      }
      case 'PROXY_SEAT_REQUEST': {
        const res = this.authority.handleProxySeat(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        if (res.refreshProjections) this.refreshAllPeerProjections();
        break;
      }
      case 'HOST_SEAT_CONTROL_REQUEST': {
        const res = this.authority.handleHostSeatControl(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        if (res.refreshProjections) this.refreshAllPeerProjections();
        break;
      }
      case 'GM_COMMAND_REQUEST': {
        const res = this.authority.handleGmCommand(msg);
        if (!res.ok) {
          this.sendTo(conn, res.error);
          return;
        }
        this.broadcastPublic(res.broadcastLobby);
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
        if (res.refreshProjections) this.refreshAllPeerProjections();
        if (res.hostMigrationNotice) {
          this.broadcastHostMigration(res.hostMigrationNotice);
          if (
            res.hostMigrationNotice.newRoomCode === this.roomCode &&
            res.hostMigrationNotice.newHostPlayerId !== this.localPlayerId &&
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
          this.broadcastPublic(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
        break;
      }
      case 'ACTION_REQUEST': {
        const res = this.authority.handleActionRequest(msg);
        if (!res.ok) {
          this.sendTo(conn, res.rejected);
          if (res.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq,
            });
            if (welcome) this.sendTo(conn, welcome);
          }
          return;
        }
        if (res.duplicateAck) {
          this.sendTo(conn, this.authority.buildStateUpdateForPlayer(msg.playerId, res.update));
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorHostSnapshot();
        this.broadcastAuthoritativeUpdate(res.update);
        break;
      }
      case 'UNDO_REQUEST': {
        const res = this.authority.handleUndoRequest(msg);
        if (!res.ok) {
          this.sendTo(conn, res.rejected);
          if (res.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq ?? 0,
            });
            if (welcome) this.sendTo(conn, welcome);
          }
          return;
        }
        if (res.duplicateAck) {
          this.sendTo(conn, this.authority.buildStateUpdateForPlayer(msg.playerId, res.update));
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorHostSnapshot();
        this.broadcastAuthoritativeUpdate(res.update);
        break;
      }
      case 'BOARD_PING': {
        const normalized: CatanBoardPingMessage = {
          ...msg,
          senderPlayerId: verifiedPlayerId,
          isSpectator: msg.isSpectator ?? this.authority.isSpectator(verifiedPlayerId),
        };
        this.broadcastPublic(normalized, conn.peer);
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ic_ping_p_${normalized.timestampMs}_${this.requestCounter}`,
          hexIndex: normalized.hexIndex,
          vertexIndex: normalized.vertexIndex,
          seatIndex: normalized.seatIndex ?? null,
          isSpectator: normalized.isSpectator,
          senderName: normalized.senderName,
          senderPlayerId: normalized.senderPlayerId,
          timestampMs: normalized.timestampMs,
        });
        break;
      }
      case 'RESYNC_REQUEST': {
        const welcome = this.authority.handleResync(msg);
        if (welcome) this.sendTo(conn, welcome);
        break;
      }
      case 'PING': {
        this.sendTo(conn, this.authority.handlePing(msg, conn.peer));
        break;
      }
      case 'LEAVE_NOTICE': {
        const lobbyMsg = this.authority.handleLeave(msg.playerId);
        if (lobbyMsg) {
          this.broadcastPublic(lobbyMsg);
          this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
        }
        break;
      }
      default:
        break;
    }
  }

  private sendTo(conn: DataConnection, message: CatanNetMessage): void {
    const transmit = () => {
      if (this.disposed) return;
      try {
        conn.send(message);
      } catch {
        // Handled by heartbeat / close recovery.
      }
    };
    if (conn.open) {
      transmit();
    } else {
      conn.once('open', transmit);
    }
  }

  private isBackpressuredSpectator(peerId: string, conn: DataConnection): boolean {
    const mappedPlayerId = this.peerIdToPlayerId.get(peerId);
    return Boolean(
      mappedPlayerId &&
        this.authority.isSpectator(mappedPlayerId) &&
        isCatanConnectionBackpressured(
          conn as unknown as { dataChannel?: { bufferedAmount?: number } },
        ),
    );
  }

  private broadcastPublic(message: CatanNetMessage, excludePeerId?: string): void {
    for (const [peerId, conn] of [...this.connectionsByPeerId]) {
      if (excludePeerId && peerId === excludePeerId) continue;
      if (this.isBackpressuredSpectator(peerId, conn)) continue;
      this.sendTo(conn, message);
    }
  }

  private broadcastAuthoritativeUpdate(update: CatanAuthoritativeUpdate): void {
    for (const [peerId, conn] of [...this.connectionsByPeerId]) {
      const playerId = this.peerIdToPlayerId.get(peerId);
      if (!playerId) continue;
      if (this.isBackpressuredSpectator(peerId, conn)) continue;
      const projectedMsg = this.authority.buildStateUpdateForPlayer(playerId, update);
      this.sendTo(conn, projectedMsg);
    }

    const hostMsg = this.authority.buildStateUpdateForPlayer(this.localPlayerId, update);
    this.emitter.emit('stateUpdated', {
      gameId: hostMsg.gameId,
      stateSeq: hostMsg.stateSeq,
      state: hostMsg.state,
      events: hostMsg.events,
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: false,
      appliedAction: hostMsg.appliedAction,
      undoApplied: hostMsg.undoApplied,
      undoStatus: hostMsg.undoStatus,
      actedByPlayerId: hostMsg.actedByPlayerId,
    });
  }

  private refreshAllPeerProjections(): void {
    if (!this.authority.getFullState()) return;
    for (const [peerId, conn] of [...this.connectionsByPeerId]) {
      const playerId = this.peerIdToPlayerId.get(peerId);
      if (!playerId || this.isBackpressuredSpectator(peerId, conn)) continue;
      this.sendTo(conn, this.authority.buildWelcomeForPlayer(playerId));
    }
    const hostState = this.authority.getProjectedStateForPlayer(this.localPlayerId);
    if (hostState) {
      this.emitter.emit('stateUpdated', {
        gameId: this.authority.getGameId(),
        stateSeq: this.authority.getStateSeq(),
        state: hostState,
        events: [],
        eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
        isInitialSync: true,
        undoStatus: this.authority.getUndoStatus(),
      });
    }
  }

  private broadcastHostMigration(notice: CatanHostMigrationNoticeMessage): void {
    const publicNotice: CatanHostMigrationNoticeMessage = {
      protocolVersion: notice.protocolVersion,
      type: 'HOST_MIGRATION_NOTICE',
      newRoomCode: notice.newRoomCode,
      newHostPlayerId: notice.newHostPlayerId,
      stateSeq: notice.stateSeq,
    };
    for (const [peerId, conn] of [...this.connectionsByPeerId]) {
      const playerId = this.peerIdToPlayerId.get(peerId);
      const payload = playerId === notice.newHostPlayerId ? notice : publicNotice;
      this.sendTo(conn, payload);
    }
    this.emitter.emit('hostMigrated', {
      newRoomCode: notice.newRoomCode,
      newHostPlayerId: notice.newHostPlayerId,
      stateSeq: notice.stateSeq,
      recoveryKey:
        this.localPlayerId === notice.newHostPlayerId ? notice.recoveryKey : undefined,
    });
  }

  private emitConnectionChanged(): void {
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  getConnectionInfo(): CatanRoomConnectionInfo {
    const hostRole: CatanParticipantRole = this.authority.isSpectator(this.localPlayerId)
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

  getLobby(): CatanLobbyState {
    return this.authority.getPublicLobby();
  }

  getLatestState(): { readonly stateSeq: number; readonly state: CatanViewerState } | null {
    const state = this.authority.getProjectedStateForPlayer(this.localPlayerId);
    return state ? { stateSeq: this.authority.getStateSeq(), state } : null;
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
      this.broadcastPublic(msg);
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
      this.broadcastPublic(msg);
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
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  removeBotSeat(playerId: string): void {
    if (this.disposed) return;
    const res = this.authority.removeBotSeat(this.localPlayerId, playerId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setSeatBot(seatIndexOrPlayerId: number | string, isBot: boolean): void {
    if (this.disposed) return;
    const res = this.authority.setSeatBot(this.localPlayerId, seatIndexOrPlayerId, isBot);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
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
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  setLocalRole(role: CatanParticipantRole): void {
    if (this.disposed) return;
    const res = this.authority.handleSetRole({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  claimSeat(seatIndex: PlayerIndex): void {
    if (this.disposed) return;
    const res = this.authority.handleClaimSeat({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  stepAwayToSpectate(): void {
    if (this.disposed) return;
    const res = this.authority.handleStepAway({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'STEP_AWAY_REQUEST',
      playerId: this.localPlayerId,
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  toggleProxySeat(seatIndex: PlayerIndex, enable?: boolean): void {
    if (this.disposed) return;
    const res =
      enable === undefined
        ? this.authority.handleHostSeatControl({
            protocolVersion: CATAN_PROTOCOL_VERSION,
            type: 'HOST_SEAT_CONTROL_REQUEST',
            playerId: this.localPlayerId,
            seatIndex,
            mode: 'toggle_proxy',
          })
        : this.authority.handleProxySeat({
            protocolVersion: CATAN_PROTOCOL_VERSION,
            type: 'PROXY_SEAT_REQUEST',
            playerId: this.localPlayerId,
            seatIndex,
            enable,
          });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  releaseAfkSeat(seatIndex: PlayerIndex): void {
    if (this.disposed) return;
    const res = this.authority.handleHostSeatControl({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
      mode: 'release_seat',
    });
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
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
    this.broadcastPublic(res.broadcastLobby);
    this.emitConnectionChanged();
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
    if (res.hostMigrationNotice) this.broadcastHostMigration(res.hostMigrationNotice);
  }

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) return { ok: false, reason: 'Host transport is closed.' };
    const result = this.authority.startGame(this.localPlayerId, options);
    if (!result.ok) return result;
    this.lastSyncedAt = this.now();
    this.mirrorHostSnapshot();
    this.broadcastPublic(result.lobbyMessage);
    this.emitter.emit('lobbyChanged', result.lobbyMessage.lobby);
    this.broadcastAuthoritativeUpdate(result.update);
    return { ok: true };
  }

  async sendAction(action: CatanAction): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_host_${this.requestCounter}`;
    if (this.disposed) {
      return { ok: false, requestId, code: 'disconnected', reason: 'Host session is closed.' };
    }
    const res = this.authority.handleActionRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
      action,
    });
    if (!res.ok) {
      this.emitter.emit('actionRejected', {
        requestId: res.rejected.requestId,
        code: res.rejected.code,
        reason: res.rejected.reason,
        authoritativeStateSeq: res.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: res.rejected.code,
        reason: res.rejected.reason,
      };
    }
    this.lastSyncedAt = this.now();
    this.mirrorHostSnapshot();
    this.broadcastAuthoritativeUpdate(res.update);
    return { ok: true, requestId };
  }

  async sendUndo(): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_host_undo_${this.requestCounter}`;
    if (this.disposed) {
      return { ok: false, requestId, code: 'disconnected', reason: 'Host session is closed.' };
    }
    const res = this.authority.handleUndoRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'UNDO_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
    });
    if (!res.ok) {
      this.emitter.emit('actionRejected', {
        requestId: res.rejected.requestId,
        code: res.rejected.code,
        reason: res.rejected.reason,
        authoritativeStateSeq: res.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: res.rejected.code,
        reason: res.rejected.reason,
      };
    }
    this.lastSyncedAt = this.now();
    this.mirrorHostSnapshot();
    this.broadcastAuthoritativeUpdate(res.update);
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
    const isSpectator = params.isSpectator ?? this.authority.isSpectator(this.localPlayerId);
    const msg: CatanBoardPingMessage = {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'BOARD_PING',
      hexIndex: params.hexIndex,
      vertexIndex: params.vertexIndex,
      seatIndex: params.seatIndex ?? null,
      isSpectator,
      senderName: params.senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    };
    this.broadcastPublic(msg);
    this.requestCounter += 1;
    this.emitter.emit('boardPing', {
      id: `ic_ping_hloc_${timestampMs}_${this.requestCounter}`,
      hexIndex: params.hexIndex,
      vertexIndex: params.vertexIndex,
      seatIndex: params.seatIndex ?? null,
      isSpectator,
      senderName: params.senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    const lobbyMsg = this.authority.buildLobbyMessage();
    this.broadcastPublic(lobbyMsg);
    this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
    this.refreshAllPeerProjections();
  }

  recoverConnection(): void {
    if (this.disposed) return;
    if (this.peer && !this.peer.destroyed && this.peer.disconnected) {
      try {
        this.peer.reconnect();
      } catch {
        this.scheduleSignalingReconnect();
      }
    } else if (!this.peer || this.peer.destroyed) {
      this.openPeer(this.peerConfig);
    }
    this.broadcastPublic(this.authority.buildLobbyMessage());
  }

  restoreFromBundle(
    bundle: CatanSavedGameBundle,
    options?: { readonly recoveryKey?: string | null; readonly allowReconstructFallback?: boolean },
  ):
    | { readonly ok: true; readonly reconstructedHiddenHands?: boolean }
    | { readonly ok: false; readonly reason: string } {
    if (this.disposed) return { ok: false, reason: 'Host transport is closed.' };
    const hostName = this.authority.getLobby().players[0]?.name ?? 'Host';
    const restored = this.authority.restoreFromBundle(bundle, {
      newRoomCode: this.roomCode,
      newHostPlayerId: this.localPlayerId,
      newHostName: hostName,
      mode: 'online_host',
      recoveryKey: options?.recoveryKey,
      allowReconstructFallback: options?.allowReconstructFallback,
    });
    if (!restored.ok) return restored;
    this.lastSyncedAt = this.now();
    saveCatanHostRecoveryKey(this.roomCode, this.authority.getRecoveryKey(), this.storage);
    this.mirrorHostSnapshot();
    this.broadcastPublic(restored.lobbyMessage);
    this.emitter.emit('lobbyChanged', restored.lobbyMessage.lobby);
    this.refreshAllPeerProjections();
    return { ok: true, reconstructedHiddenHands: restored.reconstructedHiddenHands };
  }

  private mirrorHostSnapshot(): void {
    const bundle = this.authority.exportFullBundle();
    if (!bundle) return;
    saveCatanMirroredSnapshot(bundle, this.storage);
  }

  dispose(): void {
    this.disposed = true;
    if (this.sweepTimer !== null) clearInterval(this.sweepTimer);
    if (this.reconnectTimer !== null) clearTimeout(this.reconnectTimer);
    if (this.unavailableIdTimer !== null) clearTimeout(this.unavailableIdTimer);
    for (const conn of this.connectionsByPeerId.values()) {
      try {
        conn.close();
      } catch {
        // Ignore close error.
      }
    }
    this.connectionsByPeerId.clear();
    this.peerIdToPlayerId.clear();
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore destroy error.
      }
    }
    this.peer = null;
    this.emitter.clear();
  }
}

// ---------------------------------------------------------------------------
// PeerJS Guest Transport
// ---------------------------------------------------------------------------

export interface CatanPeerGuestTransportOptions {
  readonly roomCode: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly asSpectator?: boolean;
  readonly peerConfig?: CatanPeerJsConfigOptions;
  readonly peerFactory?: (options: PeerOptions) => CatanPeerLike;
  readonly baseUrl?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class CatanPeerJsGuestTransport implements CatanGameTransport {
  readonly mode = 'online_guest' as const;
  private readonly emitter = new CatanTypedTransportEmitter();
  private readonly roomCode: string;
  private readonly localPlayerId: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly peerConfig?: CatanPeerJsConfigOptions;
  private readonly peerFactory?: (options: PeerOptions) => CatanPeerLike;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;

  private playerName: string;
  private role: CatanParticipantRole;
  private peer: CatanPeerLike | null = null;
  private conn: DataConnection | null = null;
  private status: CatanConnectionStatus = 'connecting';
  private lobby: CatanLobbyState | null = null;
  private stateSeq = 0;
  private state: CatanViewerState | null = null;
  private eventHistory: CatanEvent[] = [];
  private encryptedRecovery: EncryptedRecoveryEnvelope | null = null;
  private undoStatus: CatanUndoStatus = {
    canUndo: false,
    undoBlockedReason: CATAN_UNDO_BLOCKED_EMPTY,
    depth: 0,
  };
  private latencyMs: number | null = null;
  private reconnectAttempt = 0;
  private lastSyncedAt: number | null = null;
  private errorMessage: string | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingNonce = 0;
  private requestCounter = 0;
  private pendingRequests = new Map<
    string,
    {
      readonly resolve: (res: CatanSendActionResult) => void;
      readonly timer: ReturnType<typeof setTimeout>;
    }
  >();
  private disposed = false;

  constructor(options: CatanPeerGuestTransportOptions) {
    this.roomCode = normalizeCatanRoomCode(options.roomCode);
    this.localPlayerId = options.playerId;
    this.playerName = options.playerName;
    this.role = options.asSpectator ? 'spectator' : 'player';
    this.inviteUrl = buildCatanInviteUrl(this.roomCode, options.baseUrl);
    this.watchInviteUrl = buildCatanWatchInviteUrl(this.roomCode, options.baseUrl);
    this.peerConfig = options.peerConfig;
    this.peerFactory = options.peerFactory;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.initPeer();
  }

  private initPeer(): void {
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore teardown error.
      }
    }
    const opts = buildPeerOptions(this.peerConfig);
    const peer: CatanPeerLike = this.peerFactory
      ? this.peerFactory(opts)
      : (new Peer(opts) as unknown as CatanPeerLike);
    this.peer = peer;

    peer.on('open', () => {
      if (this.disposed || this.peer !== peer) return;
      this.dialHost();
    });

    peer.on('disconnected', () => {
      if (this.disposed || this.peer !== peer) return;
      if (!this.conn?.open) {
        this.status = 'reconnecting';
        this.emitConnectionChanged();
        this.scheduleReconnect();
      }
    });

    peer.on('error', (err) => {
      if (this.disposed || this.peer !== peer) return;
      const errType = err.type ?? 'peer_error';
      if (errType === 'peer-unavailable') {
        this.errorMessage = `Host room ${this.roomCode} not found or offline.`;
      } else {
        this.errorMessage = err.message || 'Connection error with Host.';
      }
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.emitter.emit('error', { code: errType, message: this.errorMessage });
      this.scheduleReconnect();
    });
  }

  private dialHost(): void {
    if (this.disposed || !this.peer || this.peer.destroyed || !this.peer.connect) return;
    const hostPeerId = catanRoomCodeToPeerId(this.roomCode);
    const conn = this.peer.connect(hostPeerId, { reliable: true, serialization: 'json' });
    this.conn = conn;

    conn.on('open', () => {
      if (this.disposed || this.conn !== conn) return;
      this.reconnectAttempt = 0;
      this.errorMessage = null;
      this.send({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'JOIN_REQUEST',
        playerId: this.localPlayerId,
        name: this.playerName,
        asSpectator: this.role === 'spectator',
        resumeStateSeq: this.stateSeq,
      });
      this.startHeartbeat();
    });

    conn.on('data', (raw: unknown) => {
      if (this.disposed || this.conn !== conn) return;
      const msg = parseCatanNetMessage(raw);
      if (!msg) return;
      this.handleHostMessage(msg);
    });

    conn.on('close', () => {
      if (this.disposed || this.conn !== conn) return;
      this.stopHeartbeat();
      this.failPendingRequests('disconnected', 'Lost connection to Host.');
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.scheduleReconnect();
    });

    conn.on('error', () => {
      if (this.disposed || this.conn !== conn) return;
      this.status = 'reconnecting';
      this.emitConnectionChanged();
      this.scheduleReconnect();
    });
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.pingTimer = setInterval(() => {
      if (this.disposed || !this.conn?.open) return;
      this.pingNonce += 1;
      this.send({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'PING',
        playerId: this.localPlayerId,
        sentAt: this.now(),
        nonce: this.pingNonce,
      });
    }, CATAN_HEARTBEAT_INTERVAL_MS);
  }

  private stopHeartbeat(): void {
    if (this.pingTimer !== null) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    if (this.reconnectAttempt >= CATAN_MAX_RECONNECT_ATTEMPTS) {
      this.status = 'offline';
      this.errorMessage = 'Could not reconnect to Host. You can Claim Host & Resume from your local mirror.';
      this.emitConnectionChanged();
      return;
    }
    const delay = CATAN_RECONNECT_BASE_MS * Math.pow(2, Math.min(this.reconnectAttempt, 3));
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed) return;
      if (!this.peer || this.peer.destroyed) {
        this.initPeer();
      } else if (this.peer.disconnected) {
        try {
          this.peer.reconnect();
        } catch {
          this.initPeer();
        }
      } else {
        this.dialHost();
      }
    }, delay);
  }

  private send(msg: CatanNetMessage): boolean {
    if (this.disposed || !this.conn?.open) return false;
    try {
      this.conn.send(msg);
      return true;
    } catch {
      return false;
    }
  }

  private handleHostMessage(msg: CatanNetMessage): void {
    switch (msg.type) {
      case 'WELCOME': {
        this.status = 'connected';
        this.errorMessage = null;
        this.role =
          msg.role ??
          (msg.lobby.spectators?.some((s) => s.playerId === this.localPlayerId)
            ? 'spectator'
            : 'player');
        this.lobby = msg.lobby;
        this.stateSeq = msg.stateSeq;
        this.state = msg.state;
        this.eventHistory = [...msg.eventHistory];
        this.encryptedRecovery = msg.encryptedRecovery ?? null;
        if (msg.undoStatus) this.undoStatus = msg.undoStatus;
        this.lastSyncedAt = this.now();
        this.mirrorGuestSnapshot();
        this.emitConnectionChanged();
        this.emitter.emit('lobbyChanged', msg.lobby);
        if (msg.state) {
          this.emitter.emit('stateUpdated', {
            gameId: msg.gameId,
            stateSeq: msg.stateSeq,
            state: msg.state,
            events: [],
            eventHistory: this.eventHistory,
            isInitialSync: true,
            undoStatus: this.undoStatus,
          });
        }
        break;
      }
      case 'LOBBY_STATE': {
        this.lobby = msg.lobby;
        const isSpec = msg.lobby.spectators?.some((s) => s.playerId === this.localPlayerId) ?? false;
        const nextRole: CatanParticipantRole = isSpec ? 'spectator' : 'player';
        if (nextRole !== this.role) {
          this.role = nextRole;
          this.emitConnectionChanged();
        }
        this.emitter.emit('lobbyChanged', msg.lobby);
        break;
      }
      case 'STATE_UPDATE': {
        if (msg.stateSeq < this.stateSeq && !msg.undoApplied) return;
        this.stateSeq = msg.stateSeq;
        this.state = msg.state;
        this.encryptedRecovery = msg.encryptedRecovery ?? this.encryptedRecovery;
        if (msg.undoApplied) {
          this.eventHistory =
            msg.eventHistoryLength !== undefined
              ? this.eventHistory.slice(0, msg.eventHistoryLength)
              : this.eventHistory;
        } else if (msg.events.length > 0) {
          const seen = new Set(this.eventHistory.map((e) => e.seq));
          for (const ev of msg.events) {
            if (!seen.has(ev.seq)) this.eventHistory.push(ev);
          }
        }
        if (msg.undoStatus) this.undoStatus = msg.undoStatus;
        this.lastSyncedAt = this.now();
        this.mirrorGuestSnapshot();

        if (msg.lastRequestId) {
          const pending = this.pendingRequests.get(msg.lastRequestId);
          if (pending) {
            clearTimeout(pending.timer);
            this.pendingRequests.delete(msg.lastRequestId);
            pending.resolve({ ok: true, requestId: msg.lastRequestId });
          }
        }

        this.emitter.emit('stateUpdated', {
          gameId: msg.gameId,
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
      case 'ACTION_REJECTED': {
        const pending = this.pendingRequests.get(msg.requestId);
        if (pending) {
          clearTimeout(pending.timer);
          this.pendingRequests.delete(msg.requestId);
          pending.resolve({
            ok: false,
            requestId: msg.requestId,
            code: msg.code,
            reason: msg.reason,
          });
        }
        this.emitter.emit('actionRejected', {
          requestId: msg.requestId,
          code: msg.code,
          reason: msg.reason,
          authoritativeStateSeq: msg.authoritativeStateSeq,
        });
        break;
      }
      case 'BOARD_PING': {
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ic_ping_pg_${msg.timestampMs}_${this.requestCounter}`,
          hexIndex: msg.hexIndex,
          vertexIndex: msg.vertexIndex,
          seatIndex: msg.seatIndex ?? null,
          isSpectator: msg.isSpectator,
          senderName: msg.senderName,
          senderPlayerId: msg.senderPlayerId,
          timestampMs: msg.timestampMs,
        });
        break;
      }
      case 'PONG': {
        const nextLatency = Math.max(1, this.now() - msg.sentAt);
        const prev = this.latencyMs;
        this.latencyMs = nextLatency;
        if (prev === null || Math.abs(nextLatency - prev) >= 25) {
          this.emitConnectionChanged();
        }
        break;
      }
      case 'HOST_MIGRATION_NOTICE': {
        this.emitter.emit('hostMigrated', {
          newRoomCode: msg.newRoomCode,
          newHostPlayerId: msg.newHostPlayerId,
          stateSeq: msg.stateSeq,
          recoveryKey: msg.recoveryKey,
        });
        break;
      }
      case 'ERROR_NOTICE': {
        this.errorMessage = msg.message;
        this.emitter.emit('error', { code: msg.code, message: msg.message });
        break;
      }
      default:
        break;
    }
  }

  private failPendingRequests(code: CatanActionRejectionCode, reason: string): void {
    for (const [reqId, entry] of this.pendingRequests) {
      clearTimeout(entry.timer);
      entry.resolve({ ok: false, requestId: reqId, code, reason });
    }
    this.pendingRequests.clear();
  }

  private emitConnectionChanged(): void {
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  getConnectionInfo(): CatanRoomConnectionInfo {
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

  getLobby(): CatanLobbyState | null {
    return this.lobby;
  }

  getLatestState(): { readonly stateSeq: number; readonly state: CatanViewerState } | null {
    return this.state ? { stateSeq: this.stateSeq, state: this.state } : null;
  }

  getEventHistory(): readonly CatanEvent[] {
    return this.eventHistory;
  }

  getUndoStatus(): CatanUndoStatus {
    return this.undoStatus;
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
    if (patch.name) this.playerName = patch.name;
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
  }

  updateLobbySettings(): void {
    // Only the Host updates settings.
  }

  setLocalRole(role: CatanParticipantRole): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
  }

  claimSeat(seatIndex: PlayerIndex): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
    });
  }

  stepAwayToSpectate(): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'STEP_AWAY_REQUEST',
      playerId: this.localPlayerId,
    });
  }

  toggleProxySeat(seatIndex: PlayerIndex, enable = true): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'PROXY_SEAT_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
      enable,
    });
  }

  sendGmCommand(gmHashProof: string, command: CatanGmCommand): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'GM_COMMAND_REQUEST',
      playerId: this.localPlayerId,
      gmHashProof,
      command,
    });
  }

  startGame(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Only the Host may start the match.' };
  }

  sendAction(action: CatanAction): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_pg_${this.localPlayerId}_${this.requestCounter}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Timed out waiting for Host acknowledgement.',
        });
      }, CATAN_ACTION_TIMEOUT_MS);
      this.pendingRequests.set(requestId, { resolve, timer });
      const sent = this.send({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'ACTION_REQUEST',
        seq: this.stateSeq,
        expectedStateSeq: this.stateSeq,
        requestId,
        playerId: this.localPlayerId,
        action,
      });
      if (!sent) {
        clearTimeout(timer);
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Not connected to Host.',
        });
      }
    });
  }

  sendUndo(): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_pg_undo_${this.localPlayerId}_${this.requestCounter}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Timed out waiting for Host undo.',
        });
      }, CATAN_ACTION_TIMEOUT_MS);
      this.pendingRequests.set(requestId, { resolve, timer });
      const sent = this.send({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'UNDO_REQUEST',
        seq: this.stateSeq,
        expectedStateSeq: this.stateSeq,
        requestId,
        playerId: this.localPlayerId,
      });
      if (!sent) {
        clearTimeout(timer);
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Not connected to Host.',
        });
      }
    });
  }

  sendBoardPing(params: {
    readonly hexIndex: number | null;
    readonly vertexIndex: number | null;
    readonly seatIndex?: PlayerIndex | null;
    readonly senderName: string;
    readonly isSpectator?: boolean;
  }): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'BOARD_PING',
      hexIndex: params.hexIndex,
      vertexIndex: params.vertexIndex,
      seatIndex: params.seatIndex ?? null,
      isSpectator: params.isSpectator ?? this.role === 'spectator',
      senderName: params.senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs: this.now(),
    });
  }

  requestResync(): void {
    this.send({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'RESYNC_REQUEST',
      playerId: this.localPlayerId,
      lastStateSeq: this.stateSeq,
    });
  }

  recoverConnection(): void {
    if (this.disposed) return;
    if (this.conn?.open) {
      this.requestResync();
      return;
    }
    this.reconnectAttempt = 0;
    if (!this.peer || this.peer.destroyed) {
      this.initPeer();
    } else if (this.peer.disconnected) {
      try {
        this.peer.reconnect();
      } catch {
        this.initPeer();
      }
    } else {
      this.dialHost();
    }
  }

  restoreFromBundle(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Claim Host before restoring a saved game.' };
  }

  private mirrorGuestSnapshot(): void {
    if (!this.state || !this.lobby) return;
    const bundle = createCatanSavedGameBundle({
      visibility: 'redacted',
      roomCode: this.roomCode,
      stateSeq: this.stateSeq,
      lobby: this.lobby,
      state: this.state,
      eventHistory: this.eventHistory,
      encryptedRecovery: this.encryptedRecovery,
      savedAt: this.now(),
    });
    saveCatanMirroredSnapshot(bundle, this.storage);
  }

  dispose(): void {
    if (!this.disposed && this.conn?.open) {
      this.send({
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'LEAVE_NOTICE',
        playerId: this.localPlayerId,
      });
    }
    this.disposed = true;
    this.stopHeartbeat();
    if (this.reconnectTimer !== null) clearTimeout(this.reconnectTimer);
    this.failPendingRequests('disconnected', 'Session closed.');
    try {
      this.conn?.close();
    } catch {
      // Ignore close error.
    }
    this.conn = null;
    if (this.peer && !this.peer.destroyed) {
      try {
        this.peer.destroy();
      } catch {
        // Ignore destroy error.
      }
    }
    this.peer = null;
    this.emitter.clear();
  }
}
