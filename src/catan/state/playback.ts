/**
 * Pure Paced Event Playback Queue ("Event Resolution Theater") for Isles of Casco.
 *
 * Advances `activeEvent` step-by-step through incoming `CatanEvent[]` with
 * configurable speeds (`slow`, `normal`, `fast`) and per-event importance
 * weights (dramatic robber raids, award transfers, and victory stay readable;
 * routine setup and turn-end ticks stay snappy), plus Pause, Step Next, Skip
 * Remaining, and History Focus mapping events to affected hexes/vertices/edges.
 */

import type { StorageLike } from '../../auth/wardGate';
import type { CatanEvent } from '../engine/types';
import { safeCatanStorageSetItem } from '../net/storage';

export type CatanPlaybackSpeed = 'slow' | 'normal' | 'fast';

export const CATAN_PLAYBACK_SPEED_KEY = 'isles_of_casco.playback_speed.v1';
export const CATAN_MAX_HISTORY_EVENTS = 400;

export const CATAN_PLAYBACK_SPEED_MS: Readonly<Record<CatanPlaybackSpeed, number>> = {
  slow: 3600,
  normal: 2100,
  fast: 950,
};

export const CATAN_PLAYBACK_WEIGHTS = {
  dramatic: 1.5,
  harvestOrMajor: 1.15,
  standard: 0.9,
  routine: 0.45,
} as const;

export interface CatanEventFocusTargets {
  readonly hexIndices: readonly number[];
  readonly vertexIndices: readonly number[];
  readonly edgeIndices: readonly number[];
}

export function isCatanPlaybackSpeed(value: unknown): value is CatanPlaybackSpeed {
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

export function loadCatanPlaybackSpeed(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback: CatanPlaybackSpeed = 'normal',
): CatanPlaybackSpeed {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(CATAN_PLAYBACK_SPEED_KEY);
    return isCatanPlaybackSpeed(raw) ? raw : fallback;
  } catch {
    return fallback;
  }
}

export function saveCatanPlaybackSpeed(
  speed: CatanPlaybackSpeed,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeCatanStorageSetItem(storage, CATAN_PLAYBACK_SPEED_KEY, speed);
}

/**
 * Exhaustive per-event pacing multiplier across every `CatanEvent['type']`.
 */
export function getCatanEventPacingMultiplier(type: CatanEvent['type']): number {
  switch (type) {
    case 'seven_rolled':
    case 'robber_stole':
    case 'harbor_monopoly_resolved':
    case 'longest_road_changed':
    case 'largest_army_changed':
    case 'victory':
      return CATAN_PLAYBACK_WEIGHTS.dramatic;

    case 'dice_rolled':
    case 'resources_produced':
    case 'outpost_built':
    case 'city_built':
    case 'trade_completed':
    case 'dev_card_played':
      return CATAN_PLAYBACK_WEIGHTS.harvestOrMajor;

    case 'robber_moved':
    case 'maritime_trade_completed':
    case 'trade_proposed':
    case 'dev_card_bought':
    case 'year_of_plenty_taken':
      return CATAN_PLAYBACK_WEIGHTS.standard;

    case 'game_started':
    case 'setup_outpost_placed':
    case 'setup_road_placed':
    case 'resource_discarded':
    case 'trade_responded':
    case 'trade_cancelled':
    case 'road_built':
    case 'turn_ended':
      return CATAN_PLAYBACK_WEIGHTS.routine;
  }
}

export function getCatanEventDurationMs(
  event: Pick<CatanEvent, 'type'>,
  speed: CatanPlaybackSpeed,
): number {
  return Math.round(CATAN_PLAYBACK_SPEED_MS[speed] * getCatanEventPacingMultiplier(event.type));
}

export function extractCatanEventFocusTargets(event: CatanEvent): CatanEventFocusTargets {
  switch (event.type) {
    case 'game_started':
      return { hexIndices: [event.robberHexIndex], vertexIndices: [], edgeIndices: [] };
    case 'setup_outpost_placed':
    case 'outpost_built':
    case 'city_built':
      return { hexIndices: [], vertexIndices: [event.vertexIndex], edgeIndices: [] };
    case 'setup_road_placed':
    case 'road_built':
      return { hexIndices: [], vertexIndices: [], edgeIndices: [event.edgeIndex] };
    case 'resources_produced':
      return {
        hexIndices: event.perHex.map((h) => h.hexIndex),
        vertexIndices: event.perHex.flatMap((h) => h.payouts.map((p) => p.vertexIndex)),
        edgeIndices: [],
      };
    case 'robber_moved':
      return {
        hexIndices: [event.fromHexIndex, event.toHexIndex],
        vertexIndices: [],
        edgeIndices: [],
      };
    case 'robber_stole':
      return { hexIndices: [event.hexIndex], vertexIndices: [], edgeIndices: [] };
    default:
      return { hexIndices: [], vertexIndices: [], edgeIndices: [] };
  }
}

export interface CatanPlaybackState {
  readonly activeEvent: CatanEvent | null;
  readonly queue: readonly CatanEvent[];
  readonly eventHistory: readonly CatanEvent[];
  readonly seenEventSeqs: readonly number[];
  readonly speed: CatanPlaybackSpeed;
  readonly isPaused: boolean;
  readonly focusedEventSeq: number | null;
  readonly focusedTargets: CatanEventFocusTargets;
}

const EMPTY_FOCUS: CatanEventFocusTargets = Object.freeze({
  hexIndices: Object.freeze([]),
  vertexIndices: Object.freeze([]),
  edgeIndices: Object.freeze([]),
});

export interface CreateCatanPlaybackOptions {
  readonly speed?: CatanPlaybackSpeed;
  readonly isPaused?: boolean;
  readonly initialHistory?: readonly CatanEvent[];
}

export function createCatanPlaybackState(
  options: CreateCatanPlaybackOptions = {},
): CatanPlaybackState {
  const history = options.initialHistory
    ? options.initialHistory.slice(-CATAN_MAX_HISTORY_EVENTS)
    : [];
  return {
    activeEvent: null,
    queue: [],
    eventHistory: history,
    seenEventSeqs: history.map((e) => e.seq),
    speed: options.speed ?? 'normal',
    isPaused: options.isPaused ?? false,
    focusedEventSeq: null,
    focusedTargets: EMPTY_FOCUS,
  };
}

export function getActiveCatanEventDurationMs(state: CatanPlaybackState): number | null {
  return state.activeEvent ? getCatanEventDurationMs(state.activeEvent, state.speed) : null;
}

export function isCatanPlaybackPlaying(state: CatanPlaybackState): boolean {
  return state.activeEvent !== null || state.queue.length > 0;
}

function appendUniqueCatanHistory(
  history: readonly CatanEvent[],
  incoming: readonly CatanEvent[],
): readonly CatanEvent[] {
  if (incoming.length === 0) return history;
  const seen = new Set(history.map((e) => e.seq));
  const additions = incoming.filter((e) => !seen.has(e.seq));
  if (additions.length === 0) return history;
  const combined = [...history, ...additions];
  return combined.length > CATAN_MAX_HISTORY_EVENTS
    ? combined.slice(-CATAN_MAX_HISTORY_EVENTS)
    : combined;
}

export function hydrateCatanPlaybackState(
  state: CatanPlaybackState,
  history: readonly CatanEvent[],
): CatanPlaybackState {
  const seen = new Set<number>();
  const deduped: CatanEvent[] = [];
  for (const ev of history) {
    if (!seen.has(ev.seq)) {
      seen.add(ev.seq);
      deduped.push(ev);
    }
  }
  const trimmed =
    deduped.length > CATAN_MAX_HISTORY_EVENTS
      ? deduped.slice(-CATAN_MAX_HISTORY_EVENTS)
      : deduped;
  return {
    ...state,
    activeEvent: null,
    queue: [],
    eventHistory: trimmed,
    seenEventSeqs: [...seen],
    focusedEventSeq: null,
    focusedTargets: EMPTY_FOCUS,
  };
}

export function enqueueCatanPlaybackEvents(
  state: CatanPlaybackState,
  events: readonly CatanEvent[],
): CatanPlaybackState {
  const seenSet = new Set<number>(state.seenEventSeqs);
  const fresh: CatanEvent[] = [];
  for (const ev of events) {
    if (!seenSet.has(ev.seq)) {
      seenSet.add(ev.seq);
      fresh.push(ev);
    }
  }
  if (fresh.length === 0) return state;

  const nextSeen = [...seenSet];
  if (state.activeEvent === null) {
    const [first, ...rest] = fresh;
    return {
      ...state,
      activeEvent: first!,
      queue: [...state.queue, ...rest],
      eventHistory: appendUniqueCatanHistory(state.eventHistory, [first!]),
      seenEventSeqs: nextSeen,
    };
  }
  return {
    ...state,
    queue: [...state.queue, ...fresh],
    seenEventSeqs: nextSeen,
  };
}

export function stepCatanPlaybackNext(state: CatanPlaybackState): CatanPlaybackState {
  if (state.queue.length > 0) {
    const [next, ...rest] = state.queue;
    return {
      ...state,
      activeEvent: next!,
      queue: rest,
      eventHistory: appendUniqueCatanHistory(state.eventHistory, [next!]),
    };
  }
  if (state.activeEvent !== null) {
    return {
      ...state,
      activeEvent: null,
      queue: [],
    };
  }
  return state;
}

export function skipCatanPlaybackRemaining(state: CatanPlaybackState): CatanPlaybackState {
  if (!isCatanPlaybackPlaying(state)) return state;
  return {
    ...state,
    activeEvent: null,
    queue: [],
    eventHistory: appendUniqueCatanHistory(state.eventHistory, state.queue),
  };
}

export function focusCatanHistoryEvent(
  state: CatanPlaybackState,
  eventSeq: number | null,
): CatanPlaybackState {
  if (eventSeq === null) {
    if (state.focusedEventSeq === null) return state;
    return { ...state, focusedEventSeq: null, focusedTargets: EMPTY_FOCUS };
  }
  const target =
    (state.activeEvent?.seq === eventSeq ? state.activeEvent : undefined) ??
    state.eventHistory.find((e) => e.seq === eventSeq);
  if (!target) {
    return { ...state, focusedEventSeq: null, focusedTargets: EMPTY_FOCUS };
  }
  return {
    ...state,
    focusedEventSeq: target.seq,
    focusedTargets: extractCatanEventFocusTargets(target),
  };
}

// ---------------------------------------------------------------------------
// Timer-Driven Playback Runner (Injectable timers for instant tests)
// ---------------------------------------------------------------------------

export type CatanTimerHandle = ReturnType<typeof setTimeout>;

export interface CatanPlaybackRunnerOptions extends CreateCatanPlaybackOptions {
  readonly onChange?: (state: CatanPlaybackState) => void;
  readonly onEventActivated?: (event: CatanEvent) => void;
  readonly setTimeoutFn?: (fn: () => void, ms: number) => CatanTimerHandle;
  readonly clearTimeoutFn?: (handle: CatanTimerHandle) => void;
}

export class CatanPlaybackRunner {
  private state: CatanPlaybackState;
  private timer: CatanTimerHandle | null = null;
  private readonly onChange?: (state: CatanPlaybackState) => void;
  private readonly onEventActivated?: (event: CatanEvent) => void;
  private readonly setTimeoutFn: (fn: () => void, ms: number) => CatanTimerHandle;
  private readonly clearTimeoutFn: (handle: CatanTimerHandle) => void;

  constructor(options: CatanPlaybackRunnerOptions = {}) {
    this.state = createCatanPlaybackState(options);
    this.onChange = options.onChange;
    this.onEventActivated = options.onEventActivated;
    this.setTimeoutFn = options.setTimeoutFn ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimeoutFn = options.clearTimeoutFn ?? ((h) => clearTimeout(h));
  }

  getState(): CatanPlaybackState {
    return this.state;
  }

  hydrate(history: readonly CatanEvent[]): void {
    this.clearTimer();
    this.applyState(hydrateCatanPlaybackState(this.state, history));
  }

  enqueue(events: readonly CatanEvent[]): void {
    const prevSeq = this.state.activeEvent?.seq ?? null;
    this.applyState(enqueueCatanPlaybackEvents(this.state, events), prevSeq);
    this.syncTimer();
  }

  stepNext(): void {
    this.clearTimer();
    const prevSeq = this.state.activeEvent?.seq ?? null;
    this.applyState(stepCatanPlaybackNext(this.state), prevSeq);
    this.syncTimer();
  }

  skipRemaining(): void {
    this.clearTimer();
    this.applyState(skipCatanPlaybackRemaining(this.state));
  }

  setSpeed(speed: CatanPlaybackSpeed): void {
    if (this.state.speed === speed) return;
    this.applyState({ ...this.state, speed });
    if (this.timer !== null) {
      this.clearTimer();
      this.syncTimer();
    }
  }

  setPaused(isPaused: boolean): void {
    if (this.state.isPaused === isPaused) return;
    this.applyState({ ...this.state, isPaused });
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
    const next = focusCatanHistoryEvent(this.state, eventSeq);
    if (next !== this.state) {
      this.applyState(next);
    }
  }

  reset(speed?: CatanPlaybackSpeed): void {
    this.clearTimer();
    this.applyState(createCatanPlaybackState({ speed: speed ?? this.state.speed }));
  }

  dispose(): void {
    this.clearTimer();
  }

  private applyState(next: CatanPlaybackState, prevSeq?: number | null): void {
    const previous = prevSeq !== undefined ? prevSeq : (this.state.activeEvent?.seq ?? null);
    this.state = next;
    this.onChange?.(next);
    if (next.activeEvent && next.activeEvent.seq !== previous) {
      this.onEventActivated?.(next.activeEvent);
    }
  }

  private syncTimer(): void {
    if (this.state.isPaused || this.state.activeEvent === null) {
      this.clearTimer();
      return;
    }
    if (this.timer !== null) return;
    const duration = getCatanEventDurationMs(this.state.activeEvent, this.state.speed);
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
