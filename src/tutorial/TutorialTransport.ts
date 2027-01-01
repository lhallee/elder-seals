/**
 * Runs one tutorial board through the normal transport contract. A private solo table underneath keeps the real
 * rules, the real undo and the real pings. This wraps it with a script, a sample beat and a way back. It lives in
 * memory alone: it opens no connection, and the storage it is given never reaches the browser's own.
 */
import { LOCATIONS } from '../engine/catalog';
import { buildTutorialScenario, type TutorialScenario, type TutorialScenarioId } from '../engine/tutorialScenarios';
import type { GameAction, GameState, HandCard, InvestigatorId, LocationId, ResolutionEvent } from '../engine/types';
import type { StorageLike } from '../auth/wardGate';
import { LocalGameTransport, TypedTransportEmitter, createSavedGameBundle, liveEngineAdapter, type GameTransport, type SendActionResult, type TransportEventMap } from '../net';
import { PLAYBACK_SPEED_STORAGE_KEY, SOUND_HAPTICS_KEY, SOUND_MUTED_KEY, SOUND_VOLUME_KEY } from '../state';

/** How the player likes the table. A lesson starts from these, and changes made inside it stay inside it. */
const PREFERENCES = [SOUND_MUTED_KEY, SOUND_VOLUME_KEY, SOUND_HAPTICS_KEY, PLAYBACK_SPEED_STORAGE_KEY];

/** Storage that is gone when the lesson closes. `from` is read once for the player's preferences, and never written. */
export function tutorialMemoryStorage(from: StorageLike | null = null): { readonly session: StorageLike; readonly local: StorageLike } {
  const area = (): StorageLike => {
    const items = new Map<string, string>();
    return { getItem: (key) => items.get(key) ?? null, setItem: (key, value) => { items.set(key, value); }, removeItem: (key) => { items.delete(key); } };
  };
  const pair = { session: area(), local: area() };
  for (const key of PREFERENCES) {
    try {
      const value = from?.getItem(key);
      if (value != null) pair.local.setItem(key, value);
    } catch { /* A browser that refuses storage has no preferences to carry over. */ }
  }
  return pair;
}

const cardIn = (state: GameState, uid: string): HandCard | undefined => state.investigators.flatMap((i) => i.hand).find((c) => c.uid === uid);

/** Whether an action is the one the script waits for. Cards of one town are interchangeable, and so is any choice a prompt leaves open. */
export function matchesScript(expected: GameAction, action: GameAction, state: GameState): boolean {
  if (expected.type !== action.type) return false;
  if (expected.type === 'walk' && action.type === 'walk') return expected.to === action.to;
  if (expected.type === 'use_gate' && action.type === 'use_gate') return expected.to === action.to;
  if (expected.type === 'take_bus' && action.type === 'take_bus') {
    const [asked, spent] = [cardIn(state, expected.discardCardUid), cardIn(state, action.discardCardUid)];
    return expected.to === action.to && asked?.kind === 'clue' && spent?.kind === 'clue' && asked.town === spent.town;
  }
  if (expected.type === 'take_clue' && action.type === 'take_clue') return expected.fromInvestigatorId === action.fromInvestigatorId;
  if (expected.type === 'play_relic' && action.type === 'play_relic') return expected.payload.relicId === action.payload.relicId;
  return true;
}

/** Null lets every legal action through. An empty script lets none through, for steps that only look around. */
export type TutorialScript = readonly GameAction[] | null;

export type TutorialSignal =
  | { readonly kind: 'loaded' | 'undone' | 'rewound' | 'previewed' }
  /** A legal action the step is not ready for was held back. */
  | { readonly kind: 'held' }
  /** `part` is its place in the script, or null outside one. */
  | { readonly kind: 'acted'; readonly action: GameAction; readonly part: number | null }
  | { readonly kind: 'pinged'; readonly at: LocationId };

interface Checkpoint { readonly state: GameState; readonly history: readonly ResolutionEvent[]; readonly played: readonly number[] }

/** Sample beats are numbered from here, clear of every event a board will ever number for itself. */
const PREVIEW_SEQ = 90_000;

export interface TutorialTransportOptions {
  readonly playerId: string;
  readonly playerName: string;
  readonly scenarioId: TutorialScenarioId;
  readonly storage: StorageLike;
}

export class TutorialTransport implements GameTransport {
  readonly mode = 'solo' as const;
  /** Why an action was held back. The table shows it on the stage rather than as an error. */
  static readonly HELD = 'This step asks for something else first.';

  private readonly emitter = new TypedTransportEmitter();
  private readonly table: LocalGameTransport;
  private readonly listeners = new Set<(signal: TutorialSignal) => void>();
  private scenario: TutorialScenario;
  private script: TutorialScript = null;
  private anyOrder = false;
  private exploring = false;
  /** Places in the script already played, in the order they were. */
  private played: readonly number[] = [];
  private checkpoints: readonly Checkpoint[] = [];
  private previewing = false;
  /** A move now on its way to the table. */
  private sending: { readonly action: GameAction; readonly part: number | null; readonly before: Checkpoint } | null = null;

  constructor({ playerId, playerName, scenarioId, storage }: TutorialTransportOptions) {
    this.scenario = buildTutorialScenario(scenarioId);
    this.table = new LocalGameTransport({ mode: 'solo', playerId, playerName, engine: liveEngineAdapter, storage, allowUndo: true });
    const pass = <K extends keyof TransportEventMap>(event: K) => this.table.subscribe(event, ((...args: Parameters<TransportEventMap[K]>) => this.emitter.emit(event, ...args)) as TransportEventMap[K]);
    pass('lobbyChanged');
    pass('actionRejected');
    pass('boardPing');
    // The lesson hears of a move before the table shows it, so what the coach last said still speaks for the board as it was.
    this.table.subscribe('stateUpdated', (update) => {
      if (this.sending && update.appliedAction) {
        const { action, part, before } = this.sending;
        this.sending = null;
        this.checkpoints = [...this.checkpoints, before];
        if (part !== null) this.played = [...this.played, part];
        this.tell({ kind: 'acted', action, part });
      }
      this.emitter.emit('stateUpdated', update);
    });
    this.table.subscribe('boardPing', (ping) => this.tell({ kind: 'pinged', at: ping.locationId }));
  }

  /* ---------------------------------- The lesson's own controls ---------------------------------- */

  /** Hears what the lesson needs to know and the table does not say. */
  onSignal(listener: (signal: TutorialSignal) => void): () => void {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }

  /** Lays out a step. A board left exactly as the last step found it is kept, so a tour of one board never flickers. */
  present(scenarioId: TutorialScenarioId, script: 'scenario' | TutorialScript, options: { readonly anyOrder?: boolean } = {}): void {
    const untouched = this.scenario.id === scenarioId && this.checkpoints.length === 0 && this.getLatestState() !== null;
    if (!untouched) {
      if (this.scenario.id !== scenarioId) this.scenario = buildTutorialScenario(scenarioId);
      this.restore({ state: this.scenario.state, history: this.scenario.initialEvents, played: [] });
    }
    this.script = script === 'scenario' ? this.scenario.expectedScriptedActions ?? [] : script;
    this.anyOrder = options.anyOrder ?? false;
    this.exploring = false;
    this.checkpoints = [];
    this.played = [];
    this.tell({ kind: 'loaded' });
  }

  /** Puts the board back as the step began, rolls and decks included. */
  resetStep(): void {
    this.restore({ state: this.scenario.state, history: this.scenario.initialEvents, played: [] });
    this.exploring = false;
    this.checkpoints = [];
    this.tell({ kind: 'loaded' });
  }

  /** Lifts the script without losing the place in it. */
  setExploring(on: boolean): void { this.exploring = on; }

  /** The turn the board opens on, from which a drill counts. */
  get openingTurn(): number { return this.scenario.state.turnNumber; }

  get canRewind(): boolean { return this.checkpoints.length > 0; }

  /** Takes back the last action even past a roll or a card, so another line can be tried against the same luck. */
  rewindDrillStep(): boolean {
    const last = this.checkpoints.at(-1);
    if (!last) return false;
    this.checkpoints = this.checkpoints.slice(0, -1);
    this.restore(last);
    this.tell({ kind: 'rewound' });
    return true;
  }

  /** Plays the board's sample beat in the live theater. Nothing on the board comes of it. */
  triggerPreviewBeat(): boolean {
    const now = this.getLatestState();
    const sample = this.scenario.previewEvents;
    if (!now || !sample?.length || this.previewing) return false;
    this.previewing = true;
    this.emitter.emit('stateUpdated', { stateSeq: now.stateSeq, state: now.state, events: sample.map((e, i) => ({ ...e, seq: PREVIEW_SEQ + i })), isInitialSync: false });
    return true;
  }

  /** Called once the sample has been watched or skipped. The Chronicle forgets it, since it never happened. */
  settlePreview(): void {
    if (!this.previewing) return;
    this.previewing = false;
    this.table.requestResync();
    this.tell({ kind: 'previewed' });
  }

  private tell(signal: TutorialSignal) { for (const listener of [...this.listeners]) listener(signal); }

  private restore({ state, history, played }: Checkpoint) {
    this.previewing = false;
    this.played = played;
    // With nobody named in the lobby, the table seats the whole party with this player.
    const lobby = { ...this.table.getLobby(), players: [], spectators: [], gameId: undefined };
    this.table.restoreFromBundle(createSavedGameBundle({ roomCode: lobby.roomCode, stateSeq: (this.table.getLatestState()?.stateSeq ?? 0) + 1, lobby, state, eventHistory: history }));
  }

  /** The place in the script an action fills, null where no script holds, or 'held' when it must wait. */
  private placeOf(action: GameAction, state: GameState): number | null | 'held' {
    if (this.script === null) return null;
    const left = this.script.map((expected, i) => ({ expected, i })).filter(({ i }) => !this.played.includes(i));
    const part = (this.anyOrder ? left : left.slice(0, 1)).find(({ expected }) => matchesScript(expected, action, state))?.i;
    if (part !== undefined) return part;
    return this.exploring || (this.script.length > 0 && left.length === 0) ? null : 'held';
  }

  /* -------------------------------------- The table's contract -------------------------------------- */

  startGame() {
    this.resetStep();
    return { ok: true as const };
  }

  async sendAction(action: GameAction): Promise<SendActionResult> {
    const now = this.getLatestState();
    if (!now) return { ok: false, requestId: 'tutorial', code: 'not_in_game', reason: 'No lesson is open.' };
    const part = this.placeOf(action, now.state);
    if (part === 'held') {
      this.tell({ kind: 'held' });
      return { ok: false, requestId: 'tutorial', code: 'illegal_action', reason: TutorialTransport.HELD };
    }
    this.sending = { action, part, before: { state: now.state, history: this.getEventHistory(), played: this.played } };
    const result = await this.table.sendAction(action);
    this.sending = null;
    return result;
  }

  async sendUndo(): Promise<SendActionResult> {
    const result = await this.table.sendUndo();
    if (result.ok) {
      this.played = this.checkpoints.at(-1)?.played ?? [];
      this.checkpoints = this.checkpoints.slice(0, -1);
      this.tell({ kind: 'undone' });
    }
    return result;
  }

  sendBoardPing(locationId: LocationId, investigatorId: InvestigatorId, senderName: string) {
    if (LOCATIONS[locationId]) this.table.sendBoardPing(locationId, investigatorId, senderName);
  }

  getConnectionInfo() { return this.table.getConnectionInfo(); }
  getLobby() { return this.table.getLobby(); }
  getLatestState() { return this.table.getLatestState(); }
  getEventHistory() { return this.table.getEventHistory(); }
  getUndoStatus() { return this.table.getUndoStatus(); }
  subscribe<K extends keyof TransportEventMap>(event: K, listener: TransportEventMap[K]) { return this.emitter.subscribe(event, listener); }
  requestResync() { this.table.requestResync(); }
  updateLocalPlayer() { /* A lesson has no lobby to edit. */ }
  updateLobbySettings() { /* A lesson has no lobby to edit. */ }
  restoreFromBundle() { return { ok: false as const, reason: 'Leave the tutorial before loading a save.' }; }
  dispose() {
    this.table.dispose();
    this.emitter.clear();
  }
}
