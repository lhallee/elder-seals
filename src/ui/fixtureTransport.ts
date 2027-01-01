/**
 * Serves one verified engine fixture through the normal transport contract, so
 * `?fixture=` runs the live table, the live prompts and the live rules. The same
 * goes for a room with no one else in it, so the lobby can be looked over too.
 */
import { getLegalActions, validateAction } from '../engine/actions';
import { INVESTIGATORS, INVESTIGATOR_IDS } from '../engine/catalog';
import { FIXTURE_TRACES, GAME_FIXTURES, type FixtureId } from '../engine/fixtures';
import { applyAction } from '../engine/resolver';
import type { Difficulty, GameAction, GameState, InvestigatorId, LocationId, PlayerCount, ResolutionEvent } from '../engine/types';
import {
  HostAuthority, PROTOCOL_VERSION, TypedTransportEmitter, buildInviteUrl, buildWatchInviteUrl, createSavedGameBundle, liveEngineAdapter,
  type GameTransport, type GmCommand, type LobbyPlayer, type LobbyState, type ParticipantRole, type RoomConnectionInfo, type SavedGameBundle, type SendActionResult, type SpectatorPeer, type TransportEventMap,
} from '../net';
import { GM_STORAGE_KEY, verifyGmHashProof, type StorageLike, type StoragePair } from '../auth/wardGate';

/** The tab's own session storage, where a browser allows one. */
function tabSession(): StorageLike | null {
  try { return window.sessionStorage; } catch { return null; }
}

/**
 * Keeps inspection sessions out of the player's own saves and ward session. Only the Keeper's unlock is read from
 * the tab, and written back to it, so an inspected table opens to a Keeper exactly when a real one would.
 */
export function memoryStorage(): StoragePair {
  const area = (keeper: StorageLike | null = null) => {
    const items = new Map<string, string>();
    const memory: StorageLike = {
      getItem: (key) => items.get(key) ?? null,
      setItem: (key, value) => { items.set(key, value); },
      removeItem: (key) => { items.delete(key); },
    };
    const store = (key: string) => (keeper && key === GM_STORAGE_KEY ? keeper : memory);
    return {
      getItem: (key: string) => store(key).getItem(key),
      setItem: (key: string, value: string) => store(key).setItem(key, value),
      removeItem: (key: string) => store(key).removeItem(key),
    };
  };
  return { session: area(tabSession()), local: area() };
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
  /** Set to sit in a sample room: looking on while others hold every seat, or in the first seat as its host, or in the second as a guest. */
  readonly self?: { readonly playerId: string; readonly name: string; readonly as: 'host' | 'guest' | 'spectator' };
  /** A seat whose player has stepped away. Anything that names no one in play means the first seat past the host and oneself. */
  readonly away?: string | null;
  /** The same, with the seat played for by oneself, or by the host while one only looks on. */
  readonly proxy?: string | null;
  /** A line gone slow, or one dropped and being sought again. */
  readonly line?: 'slow' | 'reconnecting' | null;
  /** This many of a sample room's last seats are played by Bots. */
  readonly bots?: number;
}

/** Seats a fixture's party in a sample room. The room's own rules then answer every change of seat, as they would online. */
function openRoom(state: GameState, history: readonly ResolutionEvent[], { watchers, self, away, proxy, bots = 0 }: FixtureAudience & { readonly self: NonNullable<FixtureAudience['self']> }): HostAuthority {
  const { investigators } = state;
  const own = self.as === 'host' ? 0 : self.as === 'guest' ? 1 : -1;
  const idOf = (i: number) => (i === own ? self.playerId : `seat-${i}`);
  const host = { playerId: idOf(0), name: investigators[0]!.displayName };
  const lobby: LobbyState = {
    roomCode: SAMPLE_ROOM, hostPlayerId: host.playerId, mode: 'online_host', phase: 'in_game', difficulty: state.difficulty, targetPlayerCount: investigators.length === 4 ? 4 : investigators.length === 3 ? 3 : 2, seed: state.seed, updatedAt: 0,
    players: investigators.map((inv, i) => samplePlayer(idOf(i), inv.displayName, { isHost: i === 0, selectedInvestigatorId: inv.id, assignedInvestigatorIds: [inv.id] })),
  };
  const room = new HostAuthority({ roomCode: SAMPLE_ROOM, mode: 'online_host', hostPlayerId: host.playerId, hostName: host.name, engine: liveEngineAdapter });
  room.restoreFromBundle(createSavedGameBundle({ roomCode: SAMPLE_ROOM, stateSeq: 1, lobby, state, eventHistory: history }), { newHostPlayerId: host.playerId, newHostName: host.name, mode: 'online_host' });
  const seatOf = (asked: string | null | undefined): InvestigatorId | undefined => (asked ? (investigators.find((i) => i.id === asked) ?? investigators.find((_, i) => i !== 0 && i !== own))?.id : undefined);
  const [left, played] = [seatOf(away), seatOf(proxy)];
  for (const investigatorId of new Set([left, played])) if (investigatorId) room.handleHostSeatControl({ protocolVersion: PROTOCOL_VERSION, type: 'HOST_SEAT_CONTROL_REQUEST', playerId: host.playerId, investigatorId, mode: 'release_seat' });
  reconnect(room);
  for (const inv of bots > 0 ? investigators.filter((_, i) => i !== 0 && i !== own).slice(-bots) : []) room.handleHostSeatControl({ protocolVersion: PROTOCOL_VERSION, type: 'HOST_SEAT_CONTROL_REQUEST', playerId: host.playerId, investigatorId: inv.id, mode: 'assign_bot' });
  const gallery =[...(self.as === 'spectator' ? [localWatcher(self.playerId, self.name)] : []), ...sampleWatchers(watchers)];
  for (const w of gallery) {
    room.handleJoin(w.peerId ?? w.playerId, { protocolVersion: PROTOCOL_VERSION, type: 'JOIN_REQUEST', playerId: w.playerId, name: w.name, asSpectator: true });
    if (!w.connected) room.markPlayerConnectionStatus(w.playerId, 'reconnecting');
  }
  if (played) room.handleProxySeat({ protocolVersion: PROTOCOL_VERSION, type: 'PROXY_SEAT_REQUEST', playerId: self.as === 'spectator' ? host.playerId : self.playerId, investigatorId: played, enable: true });
  return room;
}

/** A restored room waits for its players to return. Here they all do at once, save for those who stepped away. */
function reconnect(room: HostAuthority) {
  for (const p of room.getLobby().players) if (p.openForClaim !== true) room.markPlayerConnectionStatus(p.playerId, 'connected');
}

export class FixtureTransport implements GameTransport {
  readonly mode: 'solo' | 'online_host' | 'online_guest';
  private readonly emitter = new TypedTransportEmitter();
  /** Keeps the seats of a sample room. A solo fixture has none. */
  private readonly room: HostAuthority | null;
  private readonly playTrace: boolean;
  private readonly trace: readonly ResolutionEvent[];
  private readonly audience: FixtureAudience;
  private state: GameState;
  private history: readonly ResolutionEvent[];
  private seq = 1;

  constructor(id: FixtureId, playTrace: boolean, audience: FixtureAudience = { watchers: 0 }) {
    this.playTrace = playTrace;
    this.audience = audience;
    this.mode = !audience.self ? 'solo' : audience.self.as === 'host' ? 'online_host' : 'online_guest';
    this.trace = FIXTURE_TRACES[id];
    // Some traces preview what follows the fixture. Counting on from the last one keeps
    // live events from reusing a number the theater has already played.
    const { state } = GAME_FIXTURES[id];
    this.state = { ...state, eventSeq: Math.max(state.eventSeq, ...this.trace.map((e) => e.seq)) };
    this.history = this.trace;
    this.room = audience.self ? openRoom(this.state, this.trace, { ...audience, self: audience.self }) : null;
  }

  getConnectionInfo(): RoomConnectionInfo {
    if (this.audience.self && this.room) {
      const sound = sampleConnection(this.mode, this.audience.self.playerId, this.room.getParticipantRole(this.audience.self.playerId) ?? 'spectator');
      return this.audience.line === 'slow' ? { ...sound, latencyMs: 620 } : this.audience.line === 'reconnecting' ? { ...sound, status: 'reconnecting', latencyMs: null, reconnectAttempt: 1 } : sound;
    }
    return { mode: 'solo', status: 'connected', roomCode: null, inviteUrl: null, localPlayerId: 'fixture', isHost: true, latencyMs: 0, reconnectAttempt: 0, lastSyncedAt: null, errorMessage: null };
  }

  getLobby(): LobbyState {
    if (this.room) return this.room.getLobby();
    const { investigators } = this.state;
    return {
      roomCode: 'FIXTURE', hostPlayerId: 'fixture', mode: this.mode, phase: 'in_game', difficulty: this.state.difficulty,
      targetPlayerCount: investigators.length === 4 ? 4 : investigators.length === 3 ? 3 : 2, seed: this.state.seed, updatedAt: 0,
      players: [samplePlayer('fixture', 'Fixture', { isHost: true, assignedInvestigatorIds: investigators.map((i) => i.id) })],
      spectators: sampleWatchers(this.audience.watchers),
    };
  }

  /** Puts one change of seat to the room, and tells the table how it came out. */
  private reseat(change: (room: HostAuthority, playerId: string) => ReturnType<HostAuthority['handleGmCommand']>) {
    if (!this.room || !this.audience.self) return;
    const result = change(this.room, this.audience.self.playerId);
    if (!result.ok) { this.emitter.emit('error', { code: result.error.code, message: result.error.message }); return; }
    this.emitter.emit('lobbyChanged', result.broadcastLobby.lobby);
    this.emitter.emit('connectionChanged', this.getConnectionInfo());
  }

  claimSeat(investigatorId: InvestigatorId) { this.reseat((room, playerId) => room.handleClaimSeat({ protocolVersion: PROTOCOL_VERSION, type: 'CLAIM_SEAT_REQUEST', playerId, investigatorId })); }
  stepAwayToSpectate() { this.reseat((room, playerId) => room.handleStepAway({ protocolVersion: PROTOCOL_VERSION, type: 'STEP_AWAY_REQUEST', playerId })); }
  toggleProxySeat(investigatorId: InvestigatorId, enable?: boolean) {
    this.reseat((room, playerId) => room.handleProxySeat({ protocolVersion: PROTOCOL_VERSION, type: 'PROXY_SEAT_REQUEST', playerId, investigatorId, enable: enable ?? room.getLobby().players.find((p) => p.assignedInvestigatorIds.includes(investigatorId))?.proxyByPlayerId !== playerId }));
  }
  releaseAfkSeat(investigatorId: InvestigatorId) { this.reseat((room, playerId) => room.handleHostSeatControl({ protocolVersion: PROTOCOL_VERSION, type: 'HOST_SEAT_CONTROL_REQUEST', playerId, investigatorId, mode: 'release_seat' })); }
  assignBotToSeat(investigatorId: InvestigatorId, enable: boolean) { this.reseat((room, playerId) => room.handleHostSeatControl({ protocolVersion: PROTOCOL_VERSION, type: 'HOST_SEAT_CONTROL_REQUEST', playerId, investigatorId, mode: enable ? 'assign_bot' : 'release_bot' })); }
  // These belong to a lobby, and the room says so itself when they are tried at a table.
  addBotSeat(investigatorId?: InvestigatorId | null) { this.reseat((room, playerId) => room.addBotSeat(playerId, investigatorId)); }
  removeBotSeat(botPlayerId: string) { this.reseat((room, playerId) => room.removeBotSeat(playerId, botPlayerId)); }
  setSeatBot(seat: number | string, isBot: boolean) { this.reseat((room, playerId) => room.setSeatBot(playerId, seat, isBot)); }
  /** The room checks the proof itself, against the same digest a real host would. */
  sendGmCommand(gmHashProof: string, command: GmCommand) { this.reseat((room, playerId) => room.handleGmCommand({ protocolVersion: PROTOCOL_VERSION, type: 'GM_COMMAND_REQUEST', playerId, gmHashProof, command })); }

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

  /**
   * Plays a real move onto a Shoggoth whose Sanity roll comes up Ambush, and opens the theater on the first Cultist it
   * brings. The die is the engine's own. Only the seed it is thrown from is looked for.
   */
  stageAmbush(): boolean {
    for (let rngState = 1; rngState <= 4000; rngState += 1) {
      const trial = { ...this.state, rngState };
      for (const { action } of getLegalActions(trial)) {
        if ((action.type !== 'walk' && action.type !== 'take_bus') || trial.locations[action.to].shoggoths === 0) continue;
        const step = applyAction(trial, action);
        const first = step.events.findIndex((e) => e.kind === 'cultist_placed' && e.title.includes('Ambush'));
        if (first < 0) continue;
        this.state = step.state;
        this.history = [...this.history, ...step.events.slice(0, first)];
        this.seq += 1;
        this.emitter.emit('stateUpdated', { stateSeq: this.seq, state: this.state, events: [], eventHistory: this.history, isInitialSync: true });
        this.history = [...this.history, ...step.events.slice(first)];
        this.seq += 1;
        this.emitter.emit('stateUpdated', { stateSeq: this.seq, state: this.state, events: step.events.slice(first), isInitialSync: false });
        return true;
      }
    }
    return false;
  }

  /** A ping from someone in the gallery. */
  pingFromGallery(locationId: LocationId) { this.sendBoardPing(locationId, 'investigator', WATCHER_NAMES[0]!, { isSpectator: true }); }

  updateLocalPlayer() { /* A fixture has no lobby to edit. */ }
  updateLobbySettings() { /* A fixture has no lobby to edit. */ }
  requestResync() { /* A fixture is always in sync. */ }
  /** Hosting can pass to this table with the game where it stood. Nothing else may be loaded over a fixture. */
  restoreFromBundle(bundle: SavedGameBundle) {
    const { self } = this.audience;
    if (!this.room || self?.as !== 'host') return { ok: false as const, reason: 'Leave fixture mode before loading a save.' };
    this.room.restoreFromBundle(bundle, { newHostPlayerId: self.playerId, newHostName: self.name, mode: 'online_host' });
    reconnect(this.room);
    this.state = bundle.state;
    this.history = bundle.eventHistory;
    this.seq = bundle.stateSeq;
    this.emitter.emit('lobbyChanged', this.room.getLobby());
    this.emitter.emit('stateUpdated', { stateSeq: this.seq, state: this.state, events: [], eventHistory: this.history, isInitialSync: true });
    return { ok: true as const };
  }
  dispose() { this.emitter.clear(); }
}

/** A room as its host, a seated guest or a watcher finds it, with sample company. */
export class FixtureLobbyTransport implements GameTransport {
  readonly mode: 'online_host' | 'online_guest';
  private readonly emitter = new TypedTransportEmitter();
  private readonly playerId: string;
  private lobby: LobbyState;

  constructor({ playerId, name, as, others, watchers, bots = 0 }: { playerId: string; name: string; as: 'host' | 'guest' | 'spectator'; others: number; watchers: number; bots?: number }) {
    this.mode = as === 'host' ? 'online_host' : 'online_guest';
    this.playerId = playerId;
    const company = ['Arthur', 'Clara', 'Evelyn', 'Miriam'].slice(0, others).map((n, i) => samplePlayer(`seat-${i}`, n, { isHost: as !== 'host' && i === 0, selectedInvestigatorId: (['investigator', 'physician', 'slayer', null] as const)[i] }));
    const self = samplePlayer(playerId, name, { isHost: as === 'host' });
    this.lobby = {
      roomCode: SAMPLE_ROOM, hostPlayerId: as === 'host' ? playerId : 'seat-0', mode: this.mode, phase: 'lobby', difficulty: 'standard', targetPlayerCount: 4, seed: null, allowUndo: true, winnableDealsOnly: true, updatedAt: 0,
      players: as === 'spectator' ? company : as === 'host' ? [self, ...company] : [...company, self],
      spectators: [...(as === 'spectator' ? [localWatcher(playerId, name)] : []), ...sampleWatchers(watchers)],
    };
    for (let i = 0; i < bots; i += 1) this.addBotSeat();
  }

  private botsSeated = 0;

  addBotSeat(investigatorId?: InvestigatorId | null) {
    const { players } = this.lobby;
    if (players.length >= 4) { this.emitter.emit('error', { code: 'seats_full', message: 'All 4 investigator seats are already filled.' }); return; }
    const free = (id: InvestigatorId) => players.every((p) => p.selectedInvestigatorId !== id);
    const role = investigatorId && free(investigatorId) ? investigatorId : INVESTIGATOR_IDS.find(free)!;
    this.botsSeated += 1;
    this.change({ players: [...players, samplePlayer(`bot-${this.botsSeated}`, `Bot · ${INVESTIGATORS[role].name}`, { isBot: true, selectedInvestigatorId: role })] });
  }
  removeBotSeat(playerId: string) { this.change({ players: this.lobby.players.filter((p) => p.playerId !== playerId || !p.isBot) }); }
  setSeatBot(seat: number | string, isBot: boolean) { this.change({ players: this.lobby.players.map((p, i) => ((seat === i || seat === p.playerId) && !p.isHost ? { ...p, isBot, ready: isBot || p.ready } : p)) }); }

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

  /** The Keeper's hand on a room still gathering. The proof is checked here, as a host would check it. */
  sendGmCommand(gmHashProof: string, command: GmCommand) {
    const refuse = (code: string, message: string) => this.emitter.emit('error', { code, message });
    if (!verifyGmHashProof(gmHashProof)) { refuse('invalid_gm_proof', 'Keeper/GM override rejected: invalid authorization.'); return; }
    const { players, spectators = [], gmControlAllPlayerIds = [] } = this.lobby;
    const holder = (id: InvestigatorId) => players.find((p) => p.selectedInvestigatorId === id);
    const give = (who: LobbyPlayer | undefined, id: InvestigatorId | null) => (p: LobbyPlayer) => (p.playerId === who?.playerId ? { ...p, selectedInvestigatorId: id } : p);
    switch (command.kind) {
      case 'swap_seats': {
        const [a, b] = [holder(command.investigatorA), holder(command.investigatorB)];
        if (!a && !b) { refuse('seat_not_found', 'Neither investigator is currently selected in the lobby.'); return; }
        this.change({ players: players.map((p) => (p.playerId === a?.playerId ? give(a, command.investigatorB)(p) : give(b, command.investigatorA)(p))) });
        return;
      }
      case 'assign_spectator_to_seat': {
        const spec = spectators.find((s) => s.playerId === command.spectatorPlayerId);
        if (!spec || players.length >= 4) { refuse('seat_not_found', spec ? 'Every seat in this sample room is taken.' : 'Target spectator/participant is not in this room.'); return; }
        this.change({ players: [...players.map(give(holder(command.investigatorId), null)), samplePlayer(spec.playerId, spec.name, { isHost: spec.isHost ?? false, ready: spec.isHost ?? false, selectedInvestigatorId: command.investigatorId })], spectators: spectators.filter((s) => s !== spec) });
        return;
      }
      case 'move_seat_to_spectator': {
        const seat = holder(command.investigatorId);
        if (!seat) { refuse('seat_not_found', `No lobby player has selected ${command.investigatorId}.`); return; }
        this.change({ players: players.filter((p) => p !== seat), spectators: [...spectators, { ...localWatcher(seat.playerId, seat.name), isHost: seat.isHost }] });
        return;
      }
      case 'set_gm_control_all': this.change({ gmControlAllPlayerIds: [...gmControlAllPlayerIds.filter((id) => id !== this.playerId), ...(command.enabled ? [this.playerId] : [])] }); return;
      case 'set_allow_undo': this.change({ allowUndo: command.allowUndo }); return;
      default: refuse('not_in_game', 'No game is under way in a sample room.');
    }
  }

  updateLocalPlayer(patch: { readonly name?: string; readonly ready?: boolean; readonly selectedInvestigatorId?: InvestigatorId | null }) { this.change({ players: this.lobby.players.map((p) => (p.playerId === this.playerId ? { ...p, ...patch } : p)) }); }
  updateLobbySettings(patch: { readonly difficulty?: Difficulty; readonly targetPlayerCount?: PlayerCount; readonly allowUndo?: boolean; readonly winnableDealsOnly?: boolean }) { this.change(patch); }
  startGame() { return { ok: false as const, reason: 'This is a sample room. Host a real one to play.' }; }
  async sendAction(): Promise<SendActionResult> { return { ok: false, requestId: 'fixture', code: 'not_in_game', reason: 'No game is under way in a sample room.' }; }
  requestResync() { /* A fixture is always in sync. */ }
  restoreFromBundle() { return { ok: false as const, reason: 'Leave fixture mode before loading a save.' }; }
  dispose() { this.emitter.clear(); }
}
