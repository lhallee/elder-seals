/**
 * Serves one verified engine fixture through the normal transport contract, so
 * `?fixture=` runs the live table, the live prompts and the live rules.
 */
import { validateAction } from '../engine/actions';
import { FIXTURE_TRACES, GAME_FIXTURES, type FixtureId } from '../engine/fixtures';
import { applyAction } from '../engine/resolver';
import type { GameAction, GameState, InvestigatorId, LocationId, ResolutionEvent } from '../engine/types';
import { TypedTransportEmitter, type GameTransport, type LobbyState, type RoomConnectionInfo, type SendActionResult, type TransportEventMap } from '../net';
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

export class FixtureTransport implements GameTransport {
  readonly mode = 'solo' as const;
  private readonly emitter = new TypedTransportEmitter();
  private readonly playTrace: boolean;
  private readonly trace: readonly ResolutionEvent[];
  private state: GameState;
  private history: readonly ResolutionEvent[];
  private seq = 1;

  constructor(id: FixtureId, playTrace: boolean) {
    this.playTrace = playTrace;
    this.trace = FIXTURE_TRACES[id];
    // Some traces preview what follows the fixture. Counting on from the last one keeps
    // live events from reusing a number the theater has already played.
    const { state } = GAME_FIXTURES[id];
    this.state = { ...state, eventSeq: Math.max(state.eventSeq, ...this.trace.map((e) => e.seq)) };
    this.history = this.trace;
  }

  getConnectionInfo(): RoomConnectionInfo {
    return { mode: 'solo', status: 'connected', roomCode: null, inviteUrl: null, localPlayerId: 'fixture', isHost: true, latencyMs: 0, reconnectAttempt: 0, lastSyncedAt: null, errorMessage: null };
  }

  getLobby(): LobbyState {
    return {
      roomCode: 'FIXTURE', hostPlayerId: 'fixture', mode: 'solo', phase: 'in_game', difficulty: this.state.difficulty,
      targetPlayerCount: this.state.investigators.length === 4 ? 4 : this.state.investigators.length === 3 ? 3 : 2, seed: this.state.seed, updatedAt: 0,
      players: [{ playerId: 'fixture', peerId: null, name: 'Fixture', isHost: true, ready: true, selectedInvestigatorId: null, assignedInvestigatorIds: this.state.investigators.map((i) => i.id), connectionStatus: 'connected', lastSeenAt: 0, latencyMs: 0 }],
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

  sendBoardPing(locationId: LocationId, investigatorId: InvestigatorId, senderName: string) {
    const timestampMs = Date.now();
    this.emitter.emit('boardPing', { id: `fixture-ping-${timestampMs}`, locationId, investigatorId, senderName, timestampMs });
  }

  updateLocalPlayer() { /* A fixture has no lobby to edit. */ }
  updateLobbySettings() { /* A fixture has no lobby to edit. */ }
  requestResync() { /* A fixture is always in sync. */ }
  restoreFromBundle() { return { ok: false as const, reason: 'Leave fixture mode before loading a save.' }; }
  dispose() { this.emitter.clear(); }
}
