/**
 * Pure Paced Event Playback Queue ("Event Resolution Theater") for Elder Seals.
 *
 * Advances `displaySnapshot` step-by-step through incoming `ResolutionEvent[]`
 * using each event's `before` / `after` snapshots at configurable speeds
 * (`slow` 5800ms, `normal` 3800ms, `fast` 1800ms) with Pause, Step Next,
 * Skip Remaining, and scrollable history inspection with location focus.
 */

import type { StorageLike } from '../auth/wardGate';
import { LOCATION_IDS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type {
  BoardVisualSnapshot,
  GateState,
  LocationId,
  LocationState,
  ResolutionEvent,
  ResolutionEventKind,
  TownId,
} from '../engine/types';
import { safeStorageSetItem } from '../net/storage';

export const PLAYBACK_FULL_SNAPSHOT_TAIL = 40;

const COMPACT_EMPTY_LOCATIONS: Readonly<Record<LocationId, LocationState>> = Object.freeze(
  LOCATION_IDS.reduce<Record<LocationId, LocationState>>(
    (acc, id) => {
      acc[id] = Object.freeze({ id, cultists: 0, shoggoths: 0 });
      return acc;
    },
    {} as Record<LocationId, LocationState>,
  ),
);

const COMPACT_EMPTY_GATES: Readonly<Record<TownId, GateState>> = Object.freeze(
  TOWN_IDS.reduce<Record<TownId, GateState>>(
    (acc, town) => {
      acc[town] = Object.freeze({
        town,
        locationId: TOWNS[town].gateLocationId,
        sealed: false,
        warded: false,
      });
      return acc;
    },
    {} as Record<TownId, GateState>,
  ),
);

const COMPACT_EMPTY_INVESTIGATORS = Object.freeze({});

function compactBoardSnapshotShell(snap: BoardVisualSnapshot): BoardVisualSnapshot {
  if (
    snap.locations === COMPACT_EMPTY_LOCATIONS &&
    snap.gates === COMPACT_EMPTY_GATES &&
    snap.investigators === COMPACT_EMPTY_INVESTIGATORS
  ) {
    return snap;
  }
  return {
    locations: COMPACT_EMPTY_LOCATIONS,
    gates: COMPACT_EMPTY_GATES,
    investigators: COMPACT_EMPTY_INVESTIGATORS,
    cultistSupply: snap.cultistSupply,
    shoggothSupply: snap.shoggothSupply,
    revealedOldOnesCount: snap.revealedOldOnesCount,
    summoningRate: snap.summoningRate,
    actionsRemaining: snap.actionsRemaining,
    turnPhase: snap.turnPhase,
    outcome: snap.outcome,
  };
}

/**
 * Keeps full `before`/`after` visual snapshots on the newest `keepTail` events
 * (and `game_setup` for the Summoning Ledger) while replacing older heavy nested
 * location/gate/investigator maps with one shared frozen empty shell so long
 * 30+ turn sessions stay tiny in RAM on mobile phones without losing Chronicle
 * narratives or scalar stats (`cultistSupply`, `turnPhase`, etc.).
 */
export function compactEventHistoryForMemory(
  history: readonly ResolutionEvent[],
  keepTail = PLAYBACK_FULL_SNAPSHOT_TAIL,
): readonly ResolutionEvent[] {
  if (history.length <= keepTail) {
    return history;
  }
  const cutoff = history.length - keepTail;
  let mutated = false;
  const compacted = history.map((event, idx) => {
    if (idx >= cutoff || event.kind === 'game_setup') {
      return event;
    }
    const nextBefore = compactBoardSnapshotShell(event.before);
    const nextAfter = compactBoardSnapshotShell(event.after);
    if (nextBefore === event.before && nextAfter === event.after) {
      return event;
    }
    mutated = true;
    return {
      ...event,
      before: nextBefore,
      after: nextAfter,
    };
  });
  return mutated ? compacted : history;
}

export type PlaybackSpeed = 'slow' | 'normal' | 'fast';

export const PLAYBACK_SPEED_STORAGE_KEY = 'elder_seals.playback_speed.v1';

export const PLAYBACK_SPEED_MS: Readonly<Record<PlaybackSpeed, number>> = {
  slow: 5800,
  normal: 3800,
  fast: 1800,
};

export const PLAYBACK_WEIGHT_MULTIPLIERS = {
  dramatic: 1.45,
  spawnOrReveal: 1.15,
  standard: 1.0,
  routine: 0.48,
} as const;

export function isPlaybackSpeed(value: unknown): value is PlaybackSpeed {
  return value === 'slow' || value === 'normal' || value === 'fast';
}

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadPlaybackSpeed(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback: PlaybackSpeed = 'normal',
): PlaybackSpeed {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(PLAYBACK_SPEED_STORAGE_KEY);
    return isPlaybackSpeed(raw) ? raw : fallback;
  } catch {
    return fallback;
  }
}

export function savePlaybackSpeed(
  speed: PlaybackSpeed,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeStorageSetItem(storage, PLAYBACK_SPEED_STORAGE_KEY, speed);
}

/**
 * Per-event importance weight so dramatic twists stay readable while routine
 * player actions stay snappy. Exhaustive across every `ResolutionEventKind`.
 */
export function getEventPacingMultiplier(kind: ResolutionEventKind): number {
  switch (kind) {
    case 'dread_rising_triggered':
    case 'rite_of_awakening':
    case 'old_one_awakened':
    case 'sanity_die_rolled':
    case 'investigator_insane':
    case 'gate_sealed':
    case 'game_won':
    case 'game_lost':
      return PLAYBACK_WEIGHT_MULTIPLIERS.dramatic;

    case 'game_setup':
    case 'turn_started':
    case 'investigator_moved':
    case 'cultist_defeated':
    case 'shoggoth_defeated':
    case 'card_traded':
      return PLAYBACK_WEIGHT_MULTIPLIERS.routine;

    case 'cultist_placed':
    case 'shoggoth_placed':
    case 'summoning_card_revealed':
    case 'shoggoth_moved':
    case 'cards_drawn':
    case 'relic_played':
    case 'relic_gained':
    case 'summoning_discard_reshuffled':
    case 'ward_blocked_spawn':
      return PLAYBACK_WEIGHT_MULTIPLIERS.spawnOrReveal;

    case 'card_discarded':
    case 'cultist_moved':
    case 'summoning_step_skipped':
    case 'old_one_canceled':
    case 'sanity_changed':
    case 'investigator_cured':
    case 'prompt_opened':
      return PLAYBACK_WEIGHT_MULTIPLIERS.standard;
  }
}

export function getEventDurationMs(
  event: Pick<ResolutionEvent, 'kind'>,
  speed: PlaybackSpeed,
): number {
  return Math.round(PLAYBACK_SPEED_MS[speed] * getEventPacingMultiplier(event.kind));
}

export function getActiveEventDurationMs(state: PlaybackState): number | null {
  return state.activeEvent ? getEventDurationMs(state.activeEvent, state.speed) : null;
}

export interface PlaybackState {
  readonly displaySnapshot: BoardVisualSnapshot | null;
  readonly latestSnapshot: BoardVisualSnapshot | null;
  readonly activeEvent: ResolutionEvent | null;
  readonly queue: readonly ResolutionEvent[];
  readonly eventHistory: readonly ResolutionEvent[];
  readonly seenEventSeqs: readonly number[];
  readonly speed: PlaybackSpeed;
  readonly isPaused: boolean;
  readonly focusedEventSeq: number | null;
  readonly focusedLocations: readonly LocationId[];
}

export interface CreatePlaybackOptions {
  readonly speed?: PlaybackSpeed;
  readonly isPaused?: boolean;
  readonly initialSnapshot?: BoardVisualSnapshot | null;
  readonly initialHistory?: readonly ResolutionEvent[];
}

export function createPlaybackState(options: CreatePlaybackOptions = {}): PlaybackState {
  const history = options.initialHistory ? [...options.initialHistory] : [];
  const seen = history.map((e) => e.seq);
  const snapshot =
    options.initialSnapshot ?? (history.length > 0 ? history[history.length - 1]!.after : null);

  return {
    displaySnapshot: snapshot,
    latestSnapshot: snapshot,
    activeEvent: null,
    queue: [],
    eventHistory: history,
    seenEventSeqs: seen,
    speed: options.speed ?? 'normal',
    isPaused: options.isPaused ?? false,
    focusedEventSeq: null,
    focusedLocations: [],
  };
}

export function getPlaybackDurationMs(
  speed: PlaybackSpeed,
  event?: Pick<ResolutionEvent, 'kind'>,
): number {
  return event ? getEventDurationMs(event, speed) : PLAYBACK_SPEED_MS[speed];
}

export function isPlaybackPlayingSequence(state: PlaybackState): boolean {
  return state.activeEvent !== null || state.queue.length > 0;
}

/**
 * Locks player move inputs while an automatic event sequence is playing
 * (until all events finish or the player hits Skip Remaining).
 */
export function arePlaybackInputsLocked(state: PlaybackState): boolean {
  return isPlaybackPlayingSequence(state);
}

/**
 * Hydrates directly into a snapshot + historical log without replaying past
 * events (used on reconnect resync, load save, or Host Takeover).
 */
export function hydratePlaybackState(
  state: PlaybackState,
  snapshot: BoardVisualSnapshot,
  history: readonly ResolutionEvent[],
): PlaybackState {
  const dedupedHistory: ResolutionEvent[] = [];
  const seenSet = new Set<number>();
  for (const event of history) {
    if (!seenSet.has(event.seq)) {
      seenSet.add(event.seq);
      dedupedHistory.push(event);
    }
  }
  return {
    ...state,
    displaySnapshot: snapshot,
    latestSnapshot: snapshot,
    activeEvent: null,
    queue: [],
    eventHistory: compactEventHistoryForMemory(dedupedHistory),
    seenEventSeqs: [...seenSet],
    focusedEventSeq: null,
    focusedLocations: [],
  };
}

/**
 * Enqueues a batch of incoming `ResolutionEvent`s in lockstep order, deduplicating
 * by `event.seq`. If no event is currently active, immediately spotlights the
 * first new event and advances `displaySnapshot` to its `after` snapshot.
 */
export function enqueuePlaybackEvents(
  state: PlaybackState,
  events: readonly ResolutionEvent[],
  latestSnapshot?: BoardVisualSnapshot,
): PlaybackState {
  const seenSet = new Set<number>(state.seenEventSeqs);
  const freshEvents: ResolutionEvent[] = [];

  for (const event of events) {
    if (!seenSet.has(event.seq)) {
      seenSet.add(event.seq);
      freshEvents.push(event);
    }
  }

  const nextLatest =
    latestSnapshot ??
    (freshEvents.length > 0 ? freshEvents[freshEvents.length - 1]!.after : state.latestSnapshot);

  if (freshEvents.length === 0) {
    if (!isPlaybackPlayingSequence(state) && nextLatest !== state.displaySnapshot) {
      return {
        ...state,
        displaySnapshot: nextLatest,
        latestSnapshot: nextLatest,
      };
    }
    return nextLatest !== state.latestSnapshot
      ? { ...state, latestSnapshot: nextLatest }
      : state;
  }

  const nextSeen = [...seenSet];

  if (state.activeEvent === null) {
    const [first, ...rest] = freshEvents;
    return {
      ...state,
      displaySnapshot: first!.after,
      latestSnapshot: nextLatest,
      activeEvent: first!,
      queue: [...state.queue, ...rest],
      eventHistory: appendUniqueHistory(state.eventHistory, [first!]),
      seenEventSeqs: nextSeen,
    };
  }

  return {
    ...state,
    latestSnapshot: nextLatest,
    queue: [...state.queue, ...freshEvents],
    seenEventSeqs: nextSeen,
  };
}

/**
 * Advances playback by one event (`Step Next` or timer tick).
 * When the final active event finishes, clears `activeEvent`, settles
 * `displaySnapshot` onto `latestSnapshot`, and unlocks player inputs.
 */
export function stepPlaybackNext(state: PlaybackState): PlaybackState {
  if (state.queue.length > 0) {
    const [next, ...rest] = state.queue;
    return {
      ...state,
      displaySnapshot: next!.after,
      activeEvent: next!,
      queue: rest,
      eventHistory: appendUniqueHistory(state.eventHistory, [next!]),
    };
  }
  if (state.activeEvent !== null) {
    const finalSnapshot = state.latestSnapshot ?? state.activeEvent.after;
    return {
      ...state,
      displaySnapshot: finalSnapshot,
      activeEvent: null,
      queue: [],
    };
  }
  return state;
}

/**
 * Immediately flushes all remaining queued events into `eventHistory`, snaps
 * `displaySnapshot` to the latest authoritative snapshot, and unlocks inputs.
 */
export function skipRemainingPlayback(state: PlaybackState): PlaybackState {
  if (!isPlaybackPlayingSequence(state)) {
    return state;
  }
  const lastQueued = state.queue.length > 0 ? state.queue[state.queue.length - 1] : undefined;
  const finalSnapshot =
    state.latestSnapshot ?? lastQueued?.after ?? state.activeEvent?.after ?? state.displaySnapshot;

  return {
    ...state,
    displaySnapshot: finalSnapshot,
    activeEvent: null,
    queue: [],
    eventHistory: appendUniqueHistory(state.eventHistory, state.queue),
  };
}

export function setPlaybackSpeed(state: PlaybackState, speed: PlaybackSpeed): PlaybackState {
  if (state.speed === speed) return state;
  return { ...state, speed };
}

export function setPlaybackPaused(state: PlaybackState, isPaused: boolean): PlaybackState {
  if (state.isPaused === isPaused) return state;
  return { ...state, isPaused };
}

export function togglePlaybackPaused(state: PlaybackState): PlaybackState {
  return setPlaybackPaused(state, !state.isPaused);
}

export function focusPlaybackHistoryEvent(
  state: PlaybackState,
  eventSeq: number | null,
): PlaybackState {
  if (eventSeq === null) {
    if (state.focusedEventSeq === null && state.focusedLocations.length === 0) {
      return state;
    }
    return {
      ...state,
      focusedEventSeq: null,
      focusedLocations: [],
    };
  }
  const target =
    (state.activeEvent?.seq === eventSeq ? state.activeEvent : undefined) ??
    state.eventHistory.find((e) => e.seq === eventSeq);
  if (!target) {
    return {
      ...state,
      focusedEventSeq: null,
      focusedLocations: [],
    };
  }
  return {
    ...state,
    focusedEventSeq: target.seq,
    focusedLocations: target.affectedLocations,
  };
}

function appendUniqueHistory(
  history: readonly ResolutionEvent[],
  incoming: readonly ResolutionEvent[],
): readonly ResolutionEvent[] {
  if (incoming.length === 0) return history;
  const existingSeqs = new Set(history.map((e) => e.seq));
  const additions = incoming.filter((e) => !existingSeqs.has(e.seq));
  if (additions.length === 0) return history;
  return compactEventHistoryForMemory([...history, ...additions]);
}

// ---------------------------------------------------------------------------
// Timer-Driven Playback Runner (framework-agnostic, injectable timers for tests)
// ---------------------------------------------------------------------------

export type TimerHandle = ReturnType<typeof setTimeout>;

export interface PlaybackRunnerOptions extends CreatePlaybackOptions {
  readonly onChange?: (state: PlaybackState) => void;
  readonly onEventActivated?: (event: ResolutionEvent) => void;
  readonly setTimeoutFn?: (fn: () => void, ms: number) => TimerHandle;
  readonly clearTimeoutFn?: (handle: TimerHandle) => void;
}

export class PlaybackRunner {
  private state: PlaybackState;
  private timer: TimerHandle | null = null;
  private readonly onChange?: (state: PlaybackState) => void;
  private readonly onEventActivated?: (event: ResolutionEvent) => void;
  private readonly setTimeoutFn: (fn: () => void, ms: number) => TimerHandle;
  private readonly clearTimeoutFn: (handle: TimerHandle) => void;

  constructor(options: PlaybackRunnerOptions = {}) {
    this.state = createPlaybackState(options);
    this.onChange = options.onChange;
    this.onEventActivated = options.onEventActivated;
    this.setTimeoutFn = options.setTimeoutFn ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimeoutFn = options.clearTimeoutFn ?? ((h) => clearTimeout(h));
  }

  getState(): PlaybackState {
    return this.state;
  }

  hydrate(snapshot: BoardVisualSnapshot, history: readonly ResolutionEvent[]): void {
    this.clearTimer();
    this.applyState(hydratePlaybackState(this.state, snapshot, history));
  }

  enqueue(events: readonly ResolutionEvent[], latestSnapshot?: BoardVisualSnapshot): void {
    const prevActiveSeq = this.state.activeEvent?.seq ?? null;
    const next = enqueuePlaybackEvents(this.state, events, latestSnapshot);
    this.applyState(next, prevActiveSeq);
    this.syncTimer();
  }

  stepNext(): void {
    this.clearTimer();
    const prevActiveSeq = this.state.activeEvent?.seq ?? null;
    const next = stepPlaybackNext(this.state);
    this.applyState(next, prevActiveSeq);
    this.syncTimer();
  }

  skipRemaining(): void {
    this.clearTimer();
    const next = skipRemainingPlayback(this.state);
    this.applyState(next);
  }

  setSpeed(speed: PlaybackSpeed): void {
    const next = setPlaybackSpeed(this.state, speed);
    if (next === this.state) return;
    this.applyState(next);
    if (this.timer !== null) {
      this.clearTimer();
      this.syncTimer();
    }
  }

  setPaused(isPaused: boolean): void {
    const next = setPlaybackPaused(this.state, isPaused);
    if (next === this.state) return;
    this.applyState(next);
    if (isPaused) {
      this.clearTimer();
    } else {
      this.syncTimer();
    }
  }

  togglePaused(): void {
    this.setPaused(!this.state.isPaused);
  }

  focusHistoryEvent(eventSeq: number | null): void {
    const next = focusPlaybackHistoryEvent(this.state, eventSeq);
    if (next === this.state) return;
    this.applyState(next);
  }

  reset(speed?: PlaybackSpeed): void {
    this.clearTimer();
    this.applyState(createPlaybackState({ speed: speed ?? this.state.speed }));
  }

  dispose(): void {
    this.clearTimer();
  }

  private applyState(next: PlaybackState, prevActiveSeq?: number | null): void {
    const previousSeq = prevActiveSeq !== undefined ? prevActiveSeq : (this.state.activeEvent?.seq ?? null);
    this.state = next;
    this.onChange?.(next);
    if (next.activeEvent && next.activeEvent.seq !== previousSeq) {
      this.onEventActivated?.(next.activeEvent);
    }
  }

  private syncTimer(): void {
    if (this.state.isPaused || this.state.activeEvent === null) {
      this.clearTimer();
      return;
    }
    if (this.timer !== null) {
      return;
    }
    const duration = getEventDurationMs(this.state.activeEvent, this.state.speed);
    this.timer = this.setTimeoutFn(() => {
      this.timer = null;
      this.stepNext();
    }, duration);
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      this.clearTimeoutFn(this.timer);
      this.timer = null;
    }
  }
}
