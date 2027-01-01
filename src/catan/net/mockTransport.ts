/**
 * Deterministic in-memory Mock WebRTC Network Bus & Transports for Isles of Casco
 * automated 3-4 player Host/Guest/Spectator sync, zero-leakage wire inspection,
 * trade-proposal sync, GM override, and Host Takeover tests.
 *
 * Uses full JSON wire serialization (`serializeCatanNetMessage` / `parseCatanNetMessage`)
 * and per-peer redacted broadcast through `CatanHostAuthority`.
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
  CATAN_UNDO_BLOCKED_EMPTY,
  CatanHostAuthority,
  type CatanAuthoritativeUpdate,
} from './hostAuthority';
import {
  CATAN_PROTOCOL_VERSION,
  createCatanSavedGameBundle,
  parseCatanNetMessage,
  serializeCatanNetMessage,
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

export class CatanMockNetworkBus {
  private readonly hosts = new Map<string, CatanMockHostTransport>();
  private readonly guests = new Map<string, CatanMockGuestTransport>();
  private readonly disconnectedLinks = new Set<string>();
  public readonly wireLog: {
    readonly from: string;
    readonly to: string;
    readonly payload: string;
  }[] = [];

  registerHost(roomCode: string, host: CatanMockHostTransport): void {
    this.hosts.set(normalizeCatanRoomCode(roomCode), host);
  }

  unregisterHost(roomCode: string): void {
    this.hosts.delete(normalizeCatanRoomCode(roomCode));
  }

  registerGuest(peerId: string, guest: CatanMockGuestTransport): void {
    this.guests.set(peerId, guest);
  }

  unregisterGuest(peerId: string): void {
    this.guests.delete(peerId);
  }

  setLinkDisconnected(guestPeerId: string, disconnected: boolean): void {
    if (disconnected) {
      this.disconnectedLinks.add(guestPeerId);
    } else {
      this.disconnectedLinks.delete(guestPeerId);
    }
  }

  sendToHost(roomCode: string, fromGuestPeerId: string, msg: CatanNetMessage): boolean {
    if (this.disconnectedLinks.has(fromGuestPeerId)) return false;
    const normalized = normalizeCatanRoomCode(roomCode);
    const host = this.hosts.get(normalized);
    if (!host) return false;
    const wire = serializeCatanNetMessage(msg);
    this.wireLog.push({ from: fromGuestPeerId, to: normalized, payload: wire });
    const parsed = parseCatanNetMessage(wire);
    if (!parsed) return false;
    host.receiveWireMessage(fromGuestPeerId, parsed);
    return true;
  }

  sendToGuest(fromRoomCode: string, toGuestPeerId: string, msg: CatanNetMessage): boolean {
    if (this.disconnectedLinks.has(toGuestPeerId)) return false;
    const guest = this.guests.get(toGuestPeerId);
    if (!guest) return false;
    const wire = serializeCatanNetMessage(msg);
    this.wireLog.push({ from: fromRoomCode, to: toGuestPeerId, payload: wire });
    const parsed = parseCatanNetMessage(wire);
    if (!parsed) return false;
    guest.receiveWireMessage(parsed);
    return true;
  }
}

export interface CatanMockHostOptions {
  readonly bus: CatanMockNetworkBus;
  readonly roomCode: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: CatanEngineAdapter;
  readonly targetPlayerCount?: PlayerCount;
  readonly boardLayout?: BoardLayout;
  readonly victoryPointsToWin?: number;
  readonly allowUndo?: boolean;
  readonly expectedGmHash?: string;
  readonly recoveryKey?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class CatanMockHostTransport implements CatanGameTransport {
  readonly mode = 'online_host' as const;
  private readonly bus: CatanMockNetworkBus;
  private readonly roomCode: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly localPlayerId: string;
  private readonly authority: CatanHostAuthority;
  private readonly emitter = new CatanTypedTransportEmitter();
  private readonly peerIdToPlayerId = new Map<string, string>();
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private requestCounter = 0;
  private lastSyncedAt: number;
  private disposed = false;

  constructor(options: CatanMockHostOptions) {
    this.bus = options.bus;
    this.roomCode = normalizeCatanRoomCode(options.roomCode);
    this.inviteUrl = buildCatanInviteUrl(this.roomCode);
    this.watchInviteUrl = buildCatanWatchInviteUrl(this.roomCode);
    this.localPlayerId = options.playerId;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());
    this.lastSyncedAt = this.now();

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
    this.bus.registerHost(this.roomCode, this);
  }

  private verifyBoundGuestSender(fromPeerId: string, msg: CatanNetMessage): string | null {
    const boundPlayerId = this.peerIdToPlayerId.get(fromPeerId);
    if (msg.type === 'JOIN_REQUEST') {
      if (msg.playerId === this.localPlayerId) {
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ERROR_NOTICE',
          code: 'spoofed_player_id',
          message: 'Guests cannot join using the Host playerId.',
        });
        return null;
      }
      if (boundPlayerId && boundPlayerId !== msg.playerId) {
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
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
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ACTION_REJECTED',
          requestId: msg.requestId ?? 'unauth',
          seq: msg.seq ?? this.authority.getStateSeq(),
          code: 'unauthorized_player',
          reason: 'Peer must complete JOIN_REQUEST before sending actions.',
          authoritativeStateSeq: this.authority.getStateSeq(),
        });
      } else {
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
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
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
          protocolVersion: CATAN_PROTOCOL_VERSION,
          type: 'ACTION_REJECTED',
          requestId: msg.requestId ?? 'spoof',
          seq: msg.seq ?? this.authority.getStateSeq(),
          code: 'unauthorized_player',
          reason: 'Sender peer does not match claimed playerId.',
          authoritativeStateSeq: this.authority.getStateSeq(),
        });
      } else {
        this.bus.sendToGuest(this.roomCode, fromPeerId, {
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

  receiveWireMessage(fromPeerId: string, msg: CatanNetMessage): void {
    if (this.disposed) return;
    const verifiedPlayerId = this.verifyBoundGuestSender(fromPeerId, msg);
    if (!verifiedPlayerId) {
      return;
    }
    switch (msg.type) {
      case 'JOIN_REQUEST': {
        const result = this.authority.handleJoin(fromPeerId, msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.peerIdToPlayerId.set(fromPeerId, result.welcome.assignedPlayerId);
        this.bus.sendToGuest(this.roomCode, fromPeerId, result.welcome);
        this.broadcastPublic(result.broadcastLobby, fromPeerId);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'SET_ROLE_REQUEST': {
        const result = this.authority.handleSetRole(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'CLAIM_SEAT_REQUEST': {
        const result = this.authority.handleClaimSeat(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.refreshProjections) {
          this.refreshAllPeerProjections();
        }
        break;
      }
      case 'STEP_AWAY_REQUEST': {
        const result = this.authority.handleStepAway(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.refreshProjections) {
          this.refreshAllPeerProjections();
        }
        break;
      }
      case 'PROXY_SEAT_REQUEST': {
        const result = this.authority.handleProxySeat(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.refreshProjections) {
          this.refreshAllPeerProjections();
        }
        break;
      }
      case 'HOST_SEAT_CONTROL_REQUEST': {
        const result = this.authority.handleHostSeatControl(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.refreshProjections) {
          this.refreshAllPeerProjections();
        }
        break;
      }
      case 'GM_COMMAND_REQUEST': {
        const result = this.authority.handleGmCommand(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcastPublic(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.refreshProjections) {
          this.refreshAllPeerProjections();
        }
        if (result.hostMigrationNotice) {
          this.broadcastHostMigration(result.hostMigrationNotice);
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
        const result = this.authority.handleActionRequest(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq,
            });
            if (welcome) {
              this.bus.sendToGuest(this.roomCode, fromPeerId, welcome);
            }
          }
          return;
        }
        if (result.duplicateAck) {
          const dupMsg = this.authority.buildStateUpdateForPlayer(msg.playerId, result.update);
          this.bus.sendToGuest(this.roomCode, fromPeerId, dupMsg);
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorHostSnapshot();
        this.broadcastAuthoritativeUpdate(result.update);
        break;
      }
      case 'UNDO_REQUEST': {
        const result = this.authority.handleUndoRequest(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: CATAN_PROTOCOL_VERSION,
              type: 'RESYNC_REQUEST',
              playerId: msg.playerId,
              lastStateSeq: msg.expectedStateSeq ?? msg.seq ?? 0,
            });
            if (welcome) {
              this.bus.sendToGuest(this.roomCode, fromPeerId, welcome);
            }
          }
          return;
        }
        if (result.duplicateAck) {
          const dupMsg = this.authority.buildStateUpdateForPlayer(msg.playerId, result.update);
          this.bus.sendToGuest(this.roomCode, fromPeerId, dupMsg);
          return;
        }
        this.lastSyncedAt = this.now();
        this.mirrorHostSnapshot();
        this.broadcastAuthoritativeUpdate(result.update);
        break;
      }
      case 'BOARD_PING': {
        const normalized: CatanBoardPingMessage = {
          ...msg,
          senderPlayerId: verifiedPlayerId,
          isSpectator: msg.isSpectator ?? this.authority.isSpectator(verifiedPlayerId),
        };
        this.broadcastPublic(normalized, fromPeerId);
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ic_ping_mh_${normalized.timestampMs}_${this.requestCounter}`,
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
        if (welcome) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, welcome);
        }
        break;
      }
      case 'PING': {
        const pong = this.authority.handlePing(msg, fromPeerId);
        this.bus.sendToGuest(this.roomCode, fromPeerId, pong);
        break;
      }
      case 'LEAVE_NOTICE': {
        this.peerIdToPlayerId.delete(fromPeerId);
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

  private broadcastPublic(msg: CatanNetMessage, excludePeerId?: string): void {
    for (const peerId of this.peerIdToPlayerId.keys()) {
      if (excludePeerId && peerId === excludePeerId) continue;
      this.bus.sendToGuest(this.roomCode, peerId, msg);
    }
  }

  /**
   * CRITICAL: Sends each connected peer its OWN strictly redacted projection!
   */
  private broadcastAuthoritativeUpdate(update: CatanAuthoritativeUpdate): void {
    for (const [peerId, playerId] of this.peerIdToPlayerId) {
      const projectedMsg = this.authority.buildStateUpdateForPlayer(playerId, update);
      this.bus.sendToGuest(this.roomCode, peerId, projectedMsg);
    }
    const hostProjected = this.authority.buildStateUpdateForPlayer(this.localPlayerId, update);
    this.emitter.emit('stateUpdated', {
      gameId: hostProjected.gameId,
      stateSeq: hostProjected.stateSeq,
      state: hostProjected.state,
      events: hostProjected.events,
      eventHistory: this.authority.getProjectedEventHistoryForPlayer(this.localPlayerId),
      isInitialSync: false,
      appliedAction: hostProjected.appliedAction,
      undoApplied: hostProjected.undoApplied,
      undoStatus: hostProjected.undoStatus,
      actedByPlayerId: hostProjected.actedByPlayerId,
    });
  }

  private refreshAllPeerProjections(): void {
    if (!this.authority.getFullState()) return;
    for (const [peerId, playerId] of this.peerIdToPlayerId) {
      const welcome = this.authority.buildWelcomeForPlayer(playerId);
      this.bus.sendToGuest(this.roomCode, peerId, welcome);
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

  /**
   * Delivers `recoveryKey` ONLY to the designated `newHostPlayerId`; strips it
   * from every other peer/spectator notice so hidden hands remain protected.
   */
  private broadcastHostMigration(notice: CatanHostMigrationNoticeMessage): void {
    const publicNotice: CatanHostMigrationNoticeMessage = {
      protocolVersion: notice.protocolVersion,
      type: 'HOST_MIGRATION_NOTICE',
      newRoomCode: notice.newRoomCode,
      newHostPlayerId: notice.newHostPlayerId,
      stateSeq: notice.stateSeq,
    };
    for (const [peerId, playerId] of this.peerIdToPlayerId) {
      const payload = playerId === notice.newHostPlayerId ? notice : publicNotice;
      this.bus.sendToGuest(this.roomCode, peerId, payload);
    }
    this.emitter.emit('hostMigrated', {
      newRoomCode: notice.newRoomCode,
      newHostPlayerId: notice.newHostPlayerId,
      stateSeq: notice.stateSeq,
      recoveryKey:
        this.localPlayerId === notice.newHostPlayerId ? notice.recoveryKey : undefined,
    });
  }

  simulatePeerHeartbeatSweep(reconnectAfterMs?: number, offlineAfterMs?: number): void {
    const lobbyMsg = this.authority.sweepPeerHeartbeats(reconnectAfterMs, offlineAfterMs);
    if (lobbyMsg) {
      this.broadcastPublic(lobbyMsg);
      this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
    }
  }

  getConnectionInfo(): CatanRoomConnectionInfo {
    const role: CatanParticipantRole = this.authority.isSpectator(this.localPlayerId)
      ? 'spectator'
      : 'player';
    return {
      mode: this.mode,
      status: this.disposed ? 'offline' : 'connected',
      roomCode: this.roomCode,
      inviteUrl: this.inviteUrl,
      watchInviteUrl: this.watchInviteUrl,
      localPlayerId: this.localPlayerId,
      isHost: true,
      role,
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
    const msg = this.authority.updateSettings(this.localPlayerId, patch);
    if (msg) {
      this.broadcastPublic(msg);
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  addBotSeat(preferredColor?: PlayerColorId | null): void {
    const res = this.authority.addBotSeat(this.localPlayerId, preferredColor);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  removeBotSeat(playerId: string): void {
    const res = this.authority.removeBotSeat(this.localPlayerId, playerId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcastPublic(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setSeatBot(seatIndexOrPlayerId: number | string, isBot: boolean): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  claimSeat(seatIndex: PlayerIndex): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  stepAwayToSpectate(): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  toggleProxySeat(seatIndex: PlayerIndex, enable?: boolean): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
  }

  sendGmCommand(gmHashProof: string, command: CatanGmCommand): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
    if (res.refreshProjections) this.refreshAllPeerProjections();
    if (res.hostMigrationNotice) this.broadcastHostMigration(res.hostMigrationNotice);
  }

  startGame(options?: { readonly seed?: number; readonly force?: boolean }):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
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
    const requestId = `ic_mhost_${this.requestCounter}`;
    const result = this.authority.handleActionRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
      action,
    });
    if (!result.ok) {
      this.emitter.emit('actionRejected', {
        requestId: result.rejected.requestId,
        code: result.rejected.code,
        reason: result.rejected.reason,
        authoritativeStateSeq: result.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: result.rejected.code,
        reason: result.rejected.reason,
      };
    }
    this.lastSyncedAt = this.now();
    this.mirrorHostSnapshot();
    this.broadcastAuthoritativeUpdate(result.update);
    return { ok: true, requestId };
  }

  async sendUndo(): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_mhost_undo_${this.requestCounter}`;
    const result = this.authority.handleUndoRequest({
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'UNDO_REQUEST',
      seq: this.authority.getStateSeq(),
      requestId,
      playerId: this.localPlayerId,
    });
    if (!result.ok) {
      this.emitter.emit('actionRejected', {
        requestId: result.rejected.requestId,
        code: result.rejected.code,
        reason: result.rejected.reason,
        authoritativeStateSeq: result.rejected.authoritativeStateSeq,
      });
      return {
        ok: false,
        requestId,
        code: result.rejected.code,
        reason: result.rejected.reason,
      };
    }
    this.lastSyncedAt = this.now();
    this.mirrorHostSnapshot();
    this.broadcastAuthoritativeUpdate(result.update);
    return { ok: true, requestId };
  }

  sendBoardPing(params: {
    readonly hexIndex: number | null;
    readonly vertexIndex: number | null;
    readonly seatIndex?: PlayerIndex | null;
    readonly senderName: string;
    readonly isSpectator?: boolean;
  }): void {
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
      id: `ic_ping_mhloc_${timestampMs}_${this.requestCounter}`,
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
    this.broadcastPublic(this.authority.buildLobbyMessage());
  }

  restoreFromBundle(
    bundle: CatanSavedGameBundle,
    options?: { readonly recoveryKey?: string | null; readonly allowReconstructFallback?: boolean },
  ):
    | { readonly ok: true; readonly reconstructedHiddenHands?: boolean }
    | { readonly ok: false; readonly reason: string } {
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
    this.bus.unregisterHost(this.roomCode);
    this.emitter.clear();
  }
}

// ---------------------------------------------------------------------------
// Mock Guest Transport
// ---------------------------------------------------------------------------

export interface CatanMockGuestOptions {
  readonly bus: CatanMockNetworkBus;
  readonly roomCode: string;
  readonly peerId: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly asSpectator?: boolean;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class CatanMockGuestTransport implements CatanGameTransport {
  readonly mode = 'online_guest' as const;
  private readonly bus: CatanMockNetworkBus;
  private readonly roomCode: string;
  private readonly peerId: string;
  private readonly localPlayerId: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private readonly emitter = new CatanTypedTransportEmitter();

  private playerName: string;
  private status: CatanConnectionStatus = 'connecting';
  private role: CatanParticipantRole;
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
  private latencyMs: number | null = 5;
  private lastSyncedAt: number | null = null;
  private errorMessage: string | null = null;
  private requestCounter = 0;
  private pendingRequests = new Map<string, (res: CatanSendActionResult) => void>();
  private disposed = false;

  constructor(options: CatanMockGuestOptions) {
    this.bus = options.bus;
    this.roomCode = normalizeCatanRoomCode(options.roomCode);
    this.peerId = options.peerId;
    this.localPlayerId = options.playerId;
    this.playerName = options.playerName;
    this.role = options.asSpectator ? 'spectator' : 'player';
    this.inviteUrl = buildCatanInviteUrl(this.roomCode);
    this.watchInviteUrl = buildCatanWatchInviteUrl(this.roomCode);
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.bus.registerGuest(this.peerId, this);
    this.connect();
  }

  connect(): void {
    if (this.disposed) return;
    this.status = 'connecting';
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'JOIN_REQUEST',
      playerId: this.localPlayerId,
      name: this.playerName,
      asSpectator: this.role === 'spectator',
      resumeStateSeq: this.stateSeq,
    });
  }

  receiveWireMessage(msg: CatanNetMessage): void {
    if (this.disposed) return;
    switch (msg.type) {
      case 'WELCOME': {
        this.status = 'connected';
        this.errorMessage = null;
        this.role = msg.role ?? (msg.lobby.spectators?.some((s) => s.playerId === this.localPlayerId) ? 'spectator' : 'player');
        this.lobby = msg.lobby;
        this.stateSeq = msg.stateSeq;
        this.state = msg.state;
        this.eventHistory = [...msg.eventHistory];
        this.encryptedRecovery = msg.encryptedRecovery ?? null;
        if (msg.undoStatus) this.undoStatus = msg.undoStatus;
        this.lastSyncedAt = this.now();
        this.mirrorGuestSnapshot();
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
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
          this.emitter.emit('connectionChanged', this.getConnectionInfo());
        }
        this.emitter.emit('lobbyChanged', msg.lobby);
        break;
      }
      case 'STATE_UPDATE': {
        if (msg.stateSeq < this.stateSeq && !msg.undoApplied) {
          return;
        }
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
            if (!seen.has(ev.seq)) {
              this.eventHistory.push(ev);
            }
          }
        }
        if (msg.undoStatus) this.undoStatus = msg.undoStatus;
        this.lastSyncedAt = this.now();
        this.mirrorGuestSnapshot();

        if (msg.lastRequestId) {
          const resolve = this.pendingRequests.get(msg.lastRequestId);
          if (resolve) {
            this.pendingRequests.delete(msg.lastRequestId);
            resolve({ ok: true, requestId: msg.lastRequestId });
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
        const resolve = this.pendingRequests.get(msg.requestId);
        if (resolve) {
          this.pendingRequests.delete(msg.requestId);
          resolve({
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
          id: `ic_ping_mg_${msg.timestampMs}_${this.requestCounter}`,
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
        this.latencyMs = Math.max(1, this.now() - msg.sentAt);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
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
      reconnectAttempt: 0,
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
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
  }

  updateLobbySettings(): void {
    // Only the Host mutates room settings.
  }

  setLocalRole(role: CatanParticipantRole): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
  }

  claimSeat(seatIndex: PlayerIndex): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
    });
  }

  stepAwayToSpectate(): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'STEP_AWAY_REQUEST',
      playerId: this.localPlayerId,
    });
  }

  toggleProxySeat(seatIndex: PlayerIndex, enable = true): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'PROXY_SEAT_REQUEST',
      playerId: this.localPlayerId,
      seatIndex,
      enable,
    });
  }

  sendGmCommand(gmHashProof: string, command: CatanGmCommand): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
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
    const requestId = `ic_mg_${this.localPlayerId}_${this.requestCounter}`;
    return new Promise((resolve) => {
      this.pendingRequests.set(requestId, resolve);
      const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'ACTION_REQUEST',
        seq: this.stateSeq,
        expectedStateSeq: this.stateSeq,
        requestId,
        playerId: this.localPlayerId,
        action,
      });
      if (!sent) {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Disconnected from Host.',
        });
      }
    });
  }

  /** Sends an explicit request with custom `requestId` / `expectedStateSeq` for idempotency & resync tests. */
  sendRawActionRequest(params: {
    readonly action: CatanAction;
    readonly requestId: string;
    readonly expectedStateSeq?: number;
  }): Promise<CatanSendActionResult> {
    return new Promise((resolve) => {
      this.pendingRequests.set(params.requestId, resolve);
      const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'ACTION_REQUEST',
        seq: params.expectedStateSeq ?? this.stateSeq,
        expectedStateSeq: params.expectedStateSeq,
        requestId: params.requestId,
        playerId: this.localPlayerId,
        action: params.action,
      });
      if (!sent) {
        this.pendingRequests.delete(params.requestId);
        resolve({
          ok: false,
          requestId: params.requestId,
          code: 'disconnected',
          reason: 'Disconnected from Host.',
        });
      }
    });
  }

  sendUndo(): Promise<CatanSendActionResult> {
    this.requestCounter += 1;
    const requestId = `ic_mg_undo_${this.localPlayerId}_${this.requestCounter}`;
    return new Promise((resolve) => {
      this.pendingRequests.set(requestId, resolve);
      const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'UNDO_REQUEST',
        seq: this.stateSeq,
        expectedStateSeq: this.stateSeq,
        requestId,
        playerId: this.localPlayerId,
      });
      if (!sent) {
        this.pendingRequests.delete(requestId);
        resolve({
          ok: false,
          requestId,
          code: 'disconnected',
          reason: 'Disconnected from Host.',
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
    this.bus.sendToHost(this.roomCode, this.peerId, {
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
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: CATAN_PROTOCOL_VERSION,
      type: 'RESYNC_REQUEST',
      playerId: this.localPlayerId,
      lastStateSeq: this.stateSeq,
    });
  }

  recoverConnection(): void {
    if (this.disposed) return;
    this.requestResync();
  }

  restoreFromBundle(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Claim Host before restoring a saved game.' };
  }

  /**
   * Guest mirror stores ONLY the guest's redacted `CatanViewerState` plus the
   * opaque `encryptedRecovery` envelope (ZERO plaintext opponent hands in localStorage).
   */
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
    if (!this.disposed) {
      this.bus.sendToHost(this.roomCode, this.peerId, {
        protocolVersion: CATAN_PROTOCOL_VERSION,
        type: 'LEAVE_NOTICE',
        playerId: this.localPlayerId,
      });
    }
    this.disposed = true;
    this.bus.unregisterGuest(this.peerId);
    for (const [reqId, resolve] of this.pendingRequests) {
      resolve({ ok: false, requestId: reqId, code: 'disconnected', reason: 'Connection closed.' });
    }
    this.pendingRequests.clear();
    this.emitter.clear();
  }
}
