/**
 * Deterministic in-memory Mock WebRTC Network Bus & Transports for automated
 * 2-4 player Host/Guest sync, rejection, reconnect, and Host Takeover tests.
 *
 * Uses full JSON wire serialization (`serializeNetMessage` / `parseNetMessage`)
 * and `HostAuthority` so tests verify exact wire fidelity.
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
import { HostAuthority, UNDO_BLOCKED_EMPTY } from './hostAuthority';
import {
  createSavedGameBundle,
  parseNetMessage,
  PROTOCOL_VERSION,
  serializeNetMessage,
  type BoardPingMessage,
  type ConnectionStatus,
  type GmCommand,
  type LobbyState,
  type NetMessage,
  type ParticipantRole,
  type SavedGameBundle,
  type UndoStatus,
} from './protocol';
import { buildInviteUrl, buildWatchInviteUrl, normalizeRoomCode } from './roomCodes';
import { saveMirroredSnapshot } from './storage';
import {
  TypedTransportEmitter,
  type GameTransport,
  type RoomConnectionInfo,
  type SendActionResult,
  type TransportEventMap,
} from './transport';

export class MockNetworkBus {
  private readonly hosts = new Map<string, MockHostTransport>();
  private readonly guests = new Map<string, MockGuestTransport>();
  private readonly disconnectedLinks = new Set<string>();
  public readonly wireLog: { readonly from: string; readonly to: string; readonly payload: string }[] = [];

  registerHost(roomCode: string, host: MockHostTransport): void {
    this.hosts.set(normalizeRoomCode(roomCode), host);
  }

  unregisterHost(roomCode: string): void {
    this.hosts.delete(normalizeRoomCode(roomCode));
  }

  registerGuest(peerId: string, guest: MockGuestTransport): void {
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

  sendToHost(roomCode: string, fromGuestPeerId: string, msg: NetMessage): boolean {
    if (this.disconnectedLinks.has(fromGuestPeerId)) {
      return false;
    }
    const normalized = normalizeRoomCode(roomCode);
    const host = this.hosts.get(normalized);
    if (!host) {
      return false;
    }
    const wire = serializeNetMessage(msg);
    this.wireLog.push({ from: fromGuestPeerId, to: normalized, payload: wire });
    const parsed = parseNetMessage(wire);
    if (!parsed) {
      return false;
    }
    host.receiveWireMessage(fromGuestPeerId, parsed);
    return true;
  }

  sendToGuest(fromRoomCode: string, toGuestPeerId: string, msg: NetMessage): boolean {
    if (this.disconnectedLinks.has(toGuestPeerId)) {
      return false;
    }
    const guest = this.guests.get(toGuestPeerId);
    if (!guest) {
      return false;
    }
    const wire = serializeNetMessage(msg);
    this.wireLog.push({ from: fromRoomCode, to: toGuestPeerId, payload: wire });
    const parsed = parseNetMessage(wire);
    if (!parsed) {
      return false;
    }
    guest.receiveWireMessage(parsed);
    return true;
  }
}

export interface MockHostOptions {
  readonly bus: MockNetworkBus;
  readonly roomCode: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly engine: EngineAdapter;
  readonly difficulty?: Difficulty;
  readonly targetPlayerCount?: PlayerCount;
  readonly allowUndo?: boolean;
  readonly winnableDealsOnly?: boolean;
  readonly expectedGmHash?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class MockHostTransport implements GameTransport {
  readonly mode = 'online_host' as const;
  private readonly bus: MockNetworkBus;
  private readonly roomCode: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly localPlayerId: string;
  private readonly authority: HostAuthority;
  private readonly emitter = new TypedTransportEmitter();
  private readonly connectedGuestPeerIds = new Set<string>();
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private requestCounter = 0;
  private lastSyncedAt: number;
  private disposed = false;

  constructor(options: MockHostOptions) {
    this.bus = options.bus;
    this.roomCode = normalizeRoomCode(options.roomCode);
    this.inviteUrl = buildInviteUrl(this.roomCode);
    this.watchInviteUrl = buildWatchInviteUrl(this.roomCode);
    this.localPlayerId = options.playerId;
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());
    this.lastSyncedAt = this.now();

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

    this.bus.registerHost(this.roomCode, this);
  }

  receiveWireMessage(fromPeerId: string, msg: NetMessage): void {
    if (this.disposed) return;
    switch (msg.type) {
      case 'JOIN_REQUEST': {
        const result = this.authority.handleJoin(fromPeerId, msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.connectedGuestPeerIds.add(fromPeerId);
        this.bus.sendToGuest(this.roomCode, fromPeerId, result.welcome);
        this.broadcast(result.broadcastLobby, fromPeerId);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'SET_ROLE_REQUEST': {
        const result = this.authority.handleSetRole(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'CLAIM_SEAT_REQUEST': {
        const result = this.authority.handleClaimSeat(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'STEP_AWAY_REQUEST': {
        const result = this.authority.handleStepAway(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'PROXY_SEAT_REQUEST': {
        const result = this.authority.handleProxySeat(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'HOST_SEAT_CONTROL_REQUEST': {
        const result = this.authority.handleHostSeatControl(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        break;
      }
      case 'GM_COMMAND_REQUEST': {
        const result = this.authority.handleGmCommand(msg);
        if (!result.ok) {
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.error);
          return;
        }
        this.broadcast(result.broadcastLobby);
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
        this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
        if (result.hostMigrationNotice) {
          this.broadcast(result.hostMigrationNotice);
          this.emitter.emit('hostMigrated', {
            newRoomCode: result.hostMigrationNotice.newRoomCode,
            newHostPlayerId: result.hostMigrationNotice.newHostPlayerId,
            stateSeq: result.hostMigrationNotice.stateSeq,
          });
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
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: PROTOCOL_VERSION,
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
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.stateUpdate);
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
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.rejected);
          if (result.rejected.code === 'stale_state') {
            const welcome = this.authority.handleResync({
              protocolVersion: PROTOCOL_VERSION,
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
          this.bus.sendToGuest(this.roomCode, fromPeerId, result.stateUpdate);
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
        this.broadcast(normalizedPing, fromPeerId);
        this.requestCounter += 1;
        this.emitter.emit('boardPing', {
          id: `ping_mh_${normalizedPing.timestampMs}_${this.requestCounter}`,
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
        this.connectedGuestPeerIds.delete(fromPeerId);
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

  simulatePeerHeartbeatSweep(reconnectAfterMs?: number, offlineAfterMs?: number): void {
    const lobbyMsg = this.authority.sweepPeerHeartbeats(reconnectAfterMs, offlineAfterMs);
    if (lobbyMsg) {
      this.broadcast(lobbyMsg);
      this.emitter.emit('lobbyChanged', lobbyMsg.lobby);
    }
  }

  private broadcast(msg: NetMessage, excludePeerId?: string): void {
    for (const peerId of this.connectedGuestPeerIds) {
      if (excludePeerId && peerId === excludePeerId) continue;
      this.bus.sendToGuest(this.roomCode, peerId, msg);
    }
  }

  getConnectionInfo(): RoomConnectionInfo {
    const role: ParticipantRole = this.authority.isSpectator(this.localPlayerId)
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

  getLobby(): LobbyState {
    return this.authority.getLobby();
  }

  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null {
    const state = this.authority.getState();
    return state ? { stateSeq: this.authority.getStateSeq(), state } : null;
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
    const msg = this.authority.updateSettings(this.localPlayerId, patch);
    if (msg) {
      this.broadcast(msg);
      this.emitter.emit('lobbyChanged', msg.lobby);
    }
  }

  addBotSeat(investigatorId?: InvestigatorId | null): void {
    const res = this.authority.addBotSeat(this.localPlayerId, investigatorId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  removeBotSeat(playerId: string): void {
    const res = this.authority.removeBotSeat(this.localPlayerId, playerId);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setSeatBot(seatIndexOrPlayerId: number | string, isBot: boolean): void {
    const res = this.authority.setSeatBot(this.localPlayerId, seatIndexOrPlayerId, isBot);
    if (!res.ok) {
      this.emitter.emit('error', { code: res.error.code, message: res.error.message });
      return;
    }
    this.broadcast(res.broadcastLobby);
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  assignBotToSeat(investigatorId: InvestigatorId, enable: boolean): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  setLocalRole(role: ParticipantRole): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  claimSeat(investigatorId: InvestigatorId): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  stepAwayToSpectate(): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  toggleProxySeat(investigatorId: InvestigatorId, enable?: boolean): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
    this.emitter.emit('lobbyChanged', res.broadcastLobby.lobby);
  }

  sendGmCommand(gmHashProof: string, command: GmCommand): void {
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
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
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
      appliedAction: result.stateUpdate.appliedAction,
      undoStatus: result.stateUpdate.undoStatus,
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true };
  }

  async sendAction(action: GameAction): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `mhost_${this.requestCounter}`;
    const result = this.authority.handleActionRequest({
      protocolVersion: PROTOCOL_VERSION,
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
      actedByPlayerId: this.localPlayerId,
    });
    return { ok: true, requestId };
  }

  async sendUndo(): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = `mhost_undo_${this.requestCounter}`;
    const result = this.authority.handleUndoRequest({
      protocolVersion: PROTOCOL_VERSION,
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
      id: `ping_mhloc_${timestampMs}_${this.requestCounter}`,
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
  }

  recoverConnection(): void {
    if (this.disposed) return;
    this.broadcast(this.authority.buildLobbyMessage());
  }

  restoreFromBundle(bundle: SavedGameBundle):
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: string } {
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
    this.bus.unregisterHost(this.roomCode);
    this.connectedGuestPeerIds.clear();
    this.emitter.clear();
  }
}

export interface MockGuestOptions {
  readonly bus: MockNetworkBus;
  readonly roomCode: string;
  readonly playerId: string;
  readonly playerName: string;
  readonly asSpectator?: boolean;
  readonly peerId?: string;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

export class MockGuestTransport implements GameTransport {
  readonly mode = 'online_guest' as const;
  private readonly bus: MockNetworkBus;
  private readonly roomCode: string;
  private readonly inviteUrl: string;
  private readonly watchInviteUrl: string;
  private readonly localPlayerId: string;
  private readonly peerId: string;
  private playerName: string;
  private asSpectator: boolean;
  private role: ParticipantRole;
  private readonly storage: StorageLike | null | undefined;
  private readonly now: () => number;
  private readonly emitter = new TypedTransportEmitter();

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
  private lastSyncedAt: number | null = null;
  private errorMessage: string | null = null;
  private requestCounter = 0;
  private readonly pending = new Map<string, (res: SendActionResult) => void>();
  private disposed = false;

  constructor(options: MockGuestOptions) {
    this.bus = options.bus;
    this.roomCode = normalizeRoomCode(options.roomCode);
    this.inviteUrl = buildInviteUrl(this.roomCode);
    this.watchInviteUrl = buildWatchInviteUrl(this.roomCode);
    this.localPlayerId = options.playerId;
    this.peerId = options.peerId ?? `mock_peer_${options.playerId}`;
    this.playerName = options.playerName;
    this.asSpectator = options.asSpectator ?? false;
    this.role = this.asSpectator ? 'spectator' : 'player';
    this.storage = options.storage;
    this.now = options.now ?? (() => Date.now());

    this.bus.registerGuest(this.peerId, this);
    this.connect();
  }

  getPeerId(): string {
    return this.peerId;
  }

  connect(): void {
    const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'JOIN_REQUEST',
      playerId: this.localPlayerId,
      name: this.playerName,
      asSpectator: this.asSpectator,
      resumeStateSeq: this.stateSeq > 0 ? this.stateSeq : undefined,
    });
    if (!sent) {
      this.status = 'offline';
      this.errorMessage = `Room ${this.roomCode} unavailable.`;
      this.emitter.emit('connectionChanged', this.getConnectionInfo());
    }
  }

  sendPing(nonce = 1): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'PING',
      playerId: this.localPlayerId,
      sentAt: this.now(),
      nonce,
    });
  }

  receiveWireMessage(msg: NetMessage): void {
    if (this.disposed) return;
    const now = this.now();
    switch (msg.type) {
      case 'WELCOME': {
        this.status = 'connected';
        this.lastSyncedAt = now;
        this.errorMessage = null;
        this.lobby = msg.lobby;
        this.role =
          msg.role ??
          ((msg.lobby.spectators ?? []).some((s) => s.playerId === this.localPlayerId)
            ? 'spectator'
            : 'player');
        this.asSpectator = this.role === 'spectator';
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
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
          this.emitter.emit('connectionChanged', this.getConnectionInfo());
        }
        this.emitter.emit('lobbyChanged', msg.lobby);
        break;
      }
      case 'STATE_UPDATE': {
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
          const resolver = this.pending.get(msg.lastRequestId);
          if (resolver) {
            this.pending.delete(msg.lastRequestId);
            resolver({ ok: true, requestId: msg.lastRequestId });
          }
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
          id: `ping_mg_${msg.timestampMs}_${this.requestCounter}`,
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
        const resolver = this.pending.get(msg.requestId);
        if (resolver) {
          this.pending.delete(msg.requestId);
          resolver({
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
      case 'PONG': {
        this.latencyMs = Math.max(0, now - msg.sentAt);
        this.status = 'connected';
        this.emitter.emit('connectionChanged', this.getConnectionInfo());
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
        this.emitter.emit('error', { code: msg.code, message: msg.message });
        break;
      }
      default:
        break;
    }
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
      reconnectAttempt: 0,
      lastSyncedAt: this.lastSyncedAt,
      errorMessage: this.errorMessage,
    };
  }

  getLobby(): LobbyState | null {
    return this.lobby;
  }

  getLatestState(): { readonly stateSeq: number; readonly state: GameState } | null {
    return this.state ? { stateSeq: this.stateSeq, state: this.state } : null;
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
    if (patch.name) this.playerName = patch.name;
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'LOBBY_UPDATE_REQUEST',
      playerId: this.localPlayerId,
      ...patch,
    });
  }

  updateLobbySettings(): void {
    // Guests cannot edit host settings.
  }

  setLocalRole(role: ParticipantRole): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: this.localPlayerId,
      role,
    });
  }

  claimSeat(investigatorId: InvestigatorId): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'CLAIM_SEAT_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
    });
  }

  stepAwayToSpectate(): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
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
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'PROXY_SEAT_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      enable: nextEnable,
    });
  }

  releaseAfkSeat(investigatorId: InvestigatorId): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: 'release_seat',
    });
  }

  assignBotToSeat(investigatorId: InvestigatorId, enable: boolean): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'HOST_SEAT_CONTROL_REQUEST',
      playerId: this.localPlayerId,
      investigatorId,
      mode: enable ? 'assign_bot' : 'release_bot',
    });
  }

  sendGmCommand(gmHashProof: string, command: GmCommand): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'GM_COMMAND_REQUEST',
      playerId: this.localPlayerId,
      gmHashProof,
      command,
    });
  }

  startGame(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Only the host can start the expedition.' };
  }

  sendAction(
    action: GameAction,
    overrideSeq?: number,
    options?: { readonly requestId?: string; readonly expectedStateSeq?: number },
  ): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId = options?.requestId ?? `mgst_${this.localPlayerId}_${this.requestCounter}`;
    let immediateResult: SendActionResult | null = null;
    this.pending.set(requestId, (res) => {
      immediateResult = res;
    });

    const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'ACTION_REQUEST',
      seq: overrideSeq ?? this.stateSeq,
      expectedStateSeq: options?.expectedStateSeq,
      requestId,
      playerId: this.localPlayerId,
      action,
    });

    if (!sent) {
      this.pending.delete(requestId);
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Host unreachable.',
      });
    }

    if (immediateResult !== null) {
      return Promise.resolve(immediateResult);
    }

    return new Promise<SendActionResult>((resolve) => {
      this.pending.set(requestId, resolve);
    });
  }

  sendUndo(
    overrideSeq?: number,
    options?: { readonly requestId?: string; readonly expectedStateSeq?: number },
  ): Promise<SendActionResult> {
    this.requestCounter += 1;
    const requestId =
      options?.requestId ?? `mgst_undo_${this.localPlayerId}_${this.requestCounter}`;
    let immediateResult: SendActionResult | null = null;
    this.pending.set(requestId, (res) => {
      immediateResult = res;
    });

    const sent = this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'UNDO_REQUEST',
      seq: overrideSeq ?? this.stateSeq,
      expectedStateSeq: options?.expectedStateSeq,
      requestId,
      playerId: this.localPlayerId,
    });

    if (!sent) {
      this.pending.delete(requestId);
      return Promise.resolve({
        ok: false,
        requestId,
        code: 'disconnected',
        reason: 'Host unreachable.',
      });
    }

    if (immediateResult !== null) {
      return Promise.resolve(immediateResult);
    }

    return new Promise<SendActionResult>((resolve) => {
      this.pending.set(requestId, resolve);
    });
  }

  sendBoardPing(
    locationId: LocationId,
    investigatorId: InvestigatorId,
    senderName: string,
    options?: { readonly isSpectator?: boolean },
  ): void {
    const timestampMs = this.now();
    const isSpectator = options?.isSpectator ?? this.role === 'spectator';
    this.bus.sendToHost(this.roomCode, this.peerId, {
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
      id: `ping_mgloc_${timestampMs}_${this.requestCounter}`,
      locationId,
      investigatorId,
      isSpectator,
      senderName,
      senderPlayerId: this.localPlayerId,
      timestampMs,
    });
  }

  requestResync(): void {
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'RESYNC_REQUEST',
      playerId: this.localPlayerId,
      lastStateSeq: this.stateSeq,
    });
  }

  recoverConnection(): void {
    if (this.disposed) return;
    if (this.status !== 'connected') {
      this.connect();
      return;
    }
    this.sendPing(this.requestCounter + 1);
    this.requestResync();
  }

  restoreFromBundle(): { readonly ok: false; readonly reason: string } {
    return { ok: false, reason: 'Claim Host & Resume first.' };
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
    this.bus.sendToHost(this.roomCode, this.peerId, {
      protocolVersion: PROTOCOL_VERSION,
      type: 'LEAVE_NOTICE',
      playerId: this.localPlayerId,
    });
    this.bus.unregisterGuest(this.peerId);
    this.emitter.clear();
  }
}
