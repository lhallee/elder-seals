/**
 * Serves one verified engine fixture through the normal transport contract, so
 * `?fixture=` runs the live table, the live prompts and the live rules. The same
 * goes for a room with no one else in it, so the lobby can be looked over too.
 */
import { validateAction } from '../engine/actions';
import { FIXTURE_TRACES, GAME_FIXTURES, type FixtureId } from '../engine/fixtures';
import { applyAction } from '../engine/resolver';
import type { Difficulty, GameAction, GameState, InvestigatorId, LocationId, PlayerCount, ResolutionEvent } from '../engine/types';
import {
  TypedTransportEmitter, buildInviteUrl, buildWatchInviteUrl,
  type GameTransport, type LobbyPlayer, type LobbyState, type ParticipantRole, type RoomConnectionInfo, type SendActionResult, type SpectatorPeer, type TransportEventMap,
} from '../net';
import type { StoragePair } from '../auth/wardGate';

/** Keeps inspection sessions out of the player's own saves and ward session. */
export function memoryStorage(): StoragePair {
  const area = () => {
    const items = new Map<string, string>();
    return {
      getItem: (key: string) => items.get(key) ?? null,
      setItem: (key: string, value: string) => { items.set(key, value); },
      removeItem: (key: string) => { items.delete(key); },
    };
  };
  return { session: area(), local: area() };
}

export const SAMPLE_ROOM = 'CASCO-4821';

const WATCHER_NAMES = ['Beatrix', 'Silas Thaxter', 'Winifred', 'Old Tom', 'Cordelia Frost', 'Ned', 'Prudence Oakes', 'Jonah', 'Harriet Pike', 'Ezra', 'Mabel', 'Captain Alden', 'Theodora', 'Gus', 'Lavinia Coffin', 'Abel', 'Rosalind', 'Enoch', 'Dot', 'Phineas Marsh', 'Ida', 'Bartholomew'];

/** Sample watchers, of whom every seventh has lost the line. */
function sampleWatchers(count: number): readonly SpectatorPeer[] {
  return Array.from({ length: count }, (_, i) => ({ playerId: `watcher-${i}`, peerId: `peer-${i}`, name: WATCHER_NAMES[i % WATCHER_NAMES.length]!, connected: i % 7 !== 6, connectedAt: i, lastSeenAt: i, latencyMs: 40 + i }));
}

const localWatcher = (playerId: string, name: string): SpectatorPeer => ({ playerId, peerId: null, name, connected: true, connectedAt: 0, lastSeenAt: 0, latencyMs: 24 });

const sampleConnection = (mode: RoomConnectionInfo['mode'], localPlayerId: string, role: ParticipantRole): RoomConnectionInfo => ({
  mode, status: 'connected', roomCode: SAMPLE_ROOM, inviteUrl: buildInviteUrl(SAMPLE_ROOM), watchInviteUrl: buildWatchInviteUrl(SAMPLE_ROOM), localPlayerId, isHost: mode === 'online_host', role, latencyMs: 24, reconnectAttempt: 0, lastSyncedAt: null, errorMessage: null,
});

const samplePlayer = (playerId: string, name: string, patch: Partial<LobbyPlayer> = {}): LobbyPlayer => ({
  playerId, peerId: null, name, isHost: false, ready: true, selectedInvestigatorId: null, assignedInvestigatorIds: [], connectionStatus: 'connected', lastSeenAt: 0, latencyMs: 24, ...patch,
});

export interface FixtureAudience {
  /** Sample watchers in the gallery. */
  readonly watchers: number;
  /** Set to look on as a watcher oneself, in a room where others hold every seat. */
  readonly self?: { readonly playerId: string; readonly name: string };
}

export class FixtureTransport implements GameTransport {
  readonly mode: 'solo' | 'online_guest';
  private readonly emitter = new TypedTransportEmitter();
  private readonly playTrace: boolean;
  private readonly trace: readonly ResolutionEvent[];
  private readonly audience: FixtureAudience;
  private state: GameState;
  private history: readonly ResolutionEvent[];
  private seq = 1;

  constructor(id: FixtureId, playTrace: boolean, audience: FixtureAudience = { watchers: 0 }) {
    this.playTrace = playTrace;
    this.audience = audience;
    this.mode = audience.self ? 'online_guest' : 'solo';
    this.trace = FIXTURE_TRACES[id];
    // Some traces preview what follows the fixture. Counting on from the last one keeps
    // live events from reusing a number the theater has already played.
    const { state } = GAME_FIXTURES[id];
    this.state = { ...state, eventSeq: Math.max(state.eventSeq, ...this.trace.map((e) => e.seq)) };
    this.history = this.trace;
  }

  getConnectionInfo(): RoomConnectionInfo {
    if (this.audience.self) return sampleConnection('online_guest', this.audience.self.playerId, 'spectator');
    return { mode: 'solo', status: 'connected', roomCode: null, inviteUrl: null, localPlayerId: 'fixture', isHost: true, latencyMs: 0, reconnectAttempt: 0, lastSyncedAt: null, errorMessage: null };
  }

  getLobby(): LobbyState {
    const { self, watchers } = this.audience;
    const { investigators } = this.state;
    return {
      roomCode: self ? SAMPLE_ROOM : 'FIXTURE', hostPlayerId: self ? 'seat-0' : 'fixture', mode: this.mode, phase: 'in_game', difficulty: this.state.difficulty,
      targetPlayerCount: investigators.length === 4 ? 4 : investigators.length === 3 ? 3 : 2, seed: this.state.seed, updatedAt: 0,
      players: self ? investigators.map((inv, i) => samplePlayer(`seat-${i}`, inv.displayName, { isHost: i === 0, assignedInvestigatorIds: [inv.id] })) : [samplePlayer('fixture', 'Fixture', { isHost: true, assignedInvestigatorIds: investigators.map((i) => i.id) })],
      spectators: [...(self ? [localWatcher(self.playerId, self.name)] : []), ...sampleWatchers(watchers)],
    };
  }

  getLatestState() { return { stateSeq: this.seq, state: this.state }; }
  getEventHistory() { return this.history; }
  subscribe<K extends keyof TransportEventMap>(event: K, listener: TransportEventMap[K]) { return this.emitter.subscribe(event, listener); }

  startGame() {
    this.emitter.emit('stateUpdated', { stateSeq: this.seq, state: this.state, events: this.trace, eventHistory: this.trace, isInitialSync: !this.playTrace });
    return { ok: true as const };
  }

  async sendAction(action: GameAction): Promise<SendActionResult> {
    const requestId = `fixture-${this.seq}`;
    const reason = validateAction(this.state, action);
    if (reason !== null) return { ok: false, requestId, code: 'illegal_action', reason };
    const step = applyAction(this.state, action);
    this.state = step.state;
    this.history = [...this.history, ...step.events];
    this.seq += 1;
    this.emitter.emit('stateUpdated', { stateSeq: this.seq, state: step.state, events: step.events, isInitialSync: false });
    return { ok: true, requestId };
  }

  sendBoardPing(locationId: LocationId, investigatorId: InvestigatorId, senderName: string, options?: { readonly isSpectator?: boolean }) {
    const timestampMs = Date.now();
    this.emitter.emit('boardPing', { id: `fixture-ping-${timestampMs}-${senderName}`, locationId, investigatorId, senderName, isSpectator: options?.isSpectator, timestampMs });
  }

  /** A ping from someone in the gallery. */
  pingFromGallery(locationId: LocationId) { this.sendBoardPing(locationId, 'investigator', WATCHER_NAMES[0]!, { isSpectator: true }); }

  updateLocalPlayer() { /* A fixture has no lobby to edit. */ }
  updateLobbySettings() { /* A fixture has no lobby to edit. */ }
  requestResync() { /* A fixture is always in sync. */ }
  restoreFromBundle() { return { ok: false as const, reason: 'Leave fixture mode before loading a save.' }; }
  dispose() { this.emitter.clear(); }
}

/** A room as its host, a seated guest or a watcher finds it, with sample company. */
export class FixtureLobbyTransport implements GameTransport {
  readonly mode: 'online_host' | 'online_guest';
  private readonly emitter = new TypedTransportEmitter();
  private readonly playerId: string;
  private lobby: LobbyState;

  constructor({ playerId, name, as, others, watchers }: { playerId: string; name: string; as: 'host' | 'guest' | 'spectator'; others: number; watchers: number }) {
    this.mode = as === 'host' ? 'online_host' : 'online_guest';
    this.playerId = playerId;
    const company = ['Arthur', 'Clara', 'Evelyn', 'Miriam'].slice(0, others).map((n, i) => samplePlayer(`seat-${i}`, n, { isHost: as !== 'host' && i === 0, selectedInvestigatorId: (['investigator', 'physician', 'slayer', null] as const)[i] }));
    const self = samplePlayer(playerId, name, { isHost: as === 'host' });
    this.lobby = {
      roomCode: SAMPLE_ROOM, hostPlayerId: as === 'host' ? playerId : 'seat-0', mode: this.mode, phase: 'lobby', difficulty: 'standard', targetPlayerCount: 4, seed: null, allowUndo: true, updatedAt: 0,
      players: as === 'spectator' ? company : as === 'host' ? [self, ...company] : [...company, self],
      spectators: [...(as === 'spectator' ? [localWatcher(playerId, name)] : []), ...sampleWatchers(watchers)],
    };
  }

  private change(patch: Partial<LobbyState>) {
    this.lobby = { ...this.lobby, ...patch };
    this.emitter.emit('lobbyChanged', this.lobby);
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  getConnectionInfo() { return sampleConnection(this.mode, this.playerId, this.lobby.players.some((p) => p.playerId === this.playerId) ? 'player' : 'spectator'); }
  getLobby() { return this.lobby; }
  getLatestState() { return null; }
  getEventHistory() { return []; }
  subscribe<K extends keyof TransportEventMap>(event: K, listener: TransportEventMap[K]) { return this.emitter.subscribe(event, listener); }

  setLocalRole(role: ParticipantRole) {
    const { players, spectators = [] } = this.lobby;
    const isHost = this.mode === 'online_host';
    const name = [...players, ...spectators].find((p) => p.playerId === this.playerId)!.name;
    const [seats, gallery] = [players.filter((p) => p.playerId !== this.playerId), spectators.filter((s) => s.playerId !== this.playerId)];
    if (role === 'spectator') this.change({ players: seats, spectators: [...gallery, { ...localWatcher(this.playerId, name), isHost }] });
    else if (seats.length < 4) this.change({ players: [...seats, samplePlayer(this.playerId, name, { isHost, ready: isHost })], spectators: gallery });
  }

  updateLocalPlayer(patch: { readonly name?: string; readonly ready?: boolean; readonly selectedInvestigatorId?: InvestigatorId | null }) { this.change({ players: this.lobby.players.map((p) => (p.playerId === this.playerId ? { ...p, ...patch } : p)) }); }
  updateLobbySettings(patch: { readonly difficulty?: Difficulty; readonly targetPlayerCount?: PlayerCount; readonly allowUndo?: boolean }) { this.change(patch); }
  startGame() { return { ok: false as const, reason: 'This is a sample room. Host a real one to play.' }; }
  async sendAction(): Promise<SendActionResult> { return { ok: false, requestId: 'fixture', code: 'not_in_game', reason: 'No game is under way in a sample room.' }; }
  requestResync() { /* A fixture is always in sync. */ }
  restoreFromBundle() { return { ok: false as const, reason: 'Leave fixture mode before loading a save.' }; }
  dispose() { this.emitter.clear(); }
}
