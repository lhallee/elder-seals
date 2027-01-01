import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  BoardVisualSnapshot,
  LocationId,
  ResolutionEvent,
  ResolutionEventKind,
} from '../../src/engine/types';
import { createBoardVisualSnapshot } from '../../src/net/engineAdapter';
import {
  arePlaybackInputsLocked,
  createPlaybackState,
  enqueuePlaybackEvents,
  focusPlaybackHistoryEvent,
  getActiveEventDurationMs,
  getEventDurationMs,
  getEventPacingMultiplier,
  hydratePlaybackState,
  isPlaybackPlayingSequence,
  loadPlaybackSpeed,
  PLAYBACK_SPEED_MS,
  PLAYBACK_SPEED_STORAGE_KEY,
  PLAYBACK_WEIGHT_MULTIPLIERS,
  PlaybackRunner,
  savePlaybackSpeed,
  skipRemainingPlayback,
  stepPlaybackNext,
} from '../../src/state/playback';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

function makeSnapshot(cultistsAtBog: number, actionsRemaining: number): BoardVisualSnapshot {
  const engine = createStubEngineAdapter();
  const { state } = engine.createGame({
    seed: 1926,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Arthur' },
      { investigatorId: 'physician', displayName: 'Clara' },
    ],
  });
  return createBoardVisualSnapshot({
    ...state,
    actionsRemaining,
    locations: {
      ...state.locations,
      caribou_bog: {
        ...state.locations.caribou_bog,
        cultists: cultistsAtBog,
      },
    },
  });
}

function makeEvent(
  seq: number,
  before: BoardVisualSnapshot,
  after: BoardVisualSnapshot,
  locations: readonly LocationId[],
  kind: ResolutionEventKind = 'cultist_placed',
): ResolutionEvent {
  return {
    seq,
    kind,
    severity: 'warning',
    title: `Event #${seq}`,
    narrative: `Resolution step ${seq}.`,
    affectedLocations: locations,
    before,
    after,
  };
}

describe('Paced Event Playback Queue (playback.ts)', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('defines readable slow (5800ms), normal (3800ms), and fast (1800ms) base timings with weighted event multipliers', () => {
    expect(PLAYBACK_SPEED_MS.slow).toBe(5800);
    expect(PLAYBACK_SPEED_MS.normal).toBe(3800);
    expect(PLAYBACK_SPEED_MS.fast).toBe(1800);

    expect(PLAYBACK_WEIGHT_MULTIPLIERS.dramatic).toBe(1.45);
    expect(PLAYBACK_WEIGHT_MULTIPLIERS.spawnOrReveal).toBe(1.15);
    expect(PLAYBACK_WEIGHT_MULTIPLIERS.standard).toBe(1.0);
    expect(PLAYBACK_WEIGHT_MULTIPLIERS.routine).toBe(0.48);

    // Dramatic beats: 5.51s at Normal, 8.41s at Slow, 2.61s at Fast
    for (const kind of [
      'dread_rising_triggered',
      'old_one_awakened',
      'rite_of_awakening',
      'sanity_die_rolled',
      'investigator_insane',
      'gate_sealed',
      'game_won',
      'game_lost',
    ] as const) {
      expect(getEventPacingMultiplier(kind)).toBe(1.45);
      expect(getEventDurationMs({ kind }, 'normal')).toBe(5510);
      expect(getEventDurationMs({ kind }, 'slow')).toBe(8410);
      expect(getEventDurationMs({ kind }, 'fast')).toBe(2610);
    }

    // Spawns & card reveals: 4.37s at Normal, 6.67s at Slow, 2.07s at Fast
    for (const kind of [
      'cultist_placed',
      'shoggoth_placed',
      'summoning_card_revealed',
      'shoggoth_moved',
      'cards_drawn',
      'relic_played',
      'relic_gained',
      'summoning_discard_reshuffled',
      'ward_blocked_spawn',
    ] as const) {
      expect(getEventPacingMultiplier(kind)).toBe(1.15);
      expect(getEventDurationMs({ kind }, 'normal')).toBe(4370);
      expect(getEventDurationMs({ kind }, 'slow')).toBe(6670);
      expect(getEventDurationMs({ kind }, 'fast')).toBe(2070);
    }

    // Other standard events: 3.8s at Normal, 5.8s at Slow, 1.8s at Fast
    for (const kind of [
      'card_discarded',
      'sanity_changed',
      'investigator_cured',
      'prompt_opened',
    ] as const) {
      expect(getEventPacingMultiplier(kind)).toBe(1.0);
      expect(getEventDurationMs({ kind }, 'normal')).toBe(3800);
      expect(getEventDurationMs({ kind }, 'slow')).toBe(5800);
      expect(getEventDurationMs({ kind }, 'fast')).toBe(1800);
    }

    // Routine player actions: 1.824s at Normal, 2.784s at Slow, 0.864s at Fast
    for (const kind of [
      'game_setup',
      'investigator_moved',
      'cultist_defeated',
      'shoggoth_defeated',
      'card_traded',
      'turn_started',
    ] as const) {
      expect(getEventPacingMultiplier(kind)).toBe(0.48);
      expect(getEventDurationMs({ kind }, 'normal')).toBe(1824);
      expect(getEventDurationMs({ kind }, 'slow')).toBe(2784);
      expect(getEventDurationMs({ kind }, 'fast')).toBe(864);
    }
  });

  it('persists playbackSpeed preference in localStorage with safe fallback', () => {
    const storage = new MemoryStorage();
    expect(loadPlaybackSpeed(storage)).toBe('normal');
    expect(loadPlaybackSpeed(storage, 'slow')).toBe('slow');

    savePlaybackSpeed('slow', storage);
    expect(storage.getItem(PLAYBACK_SPEED_STORAGE_KEY)).toBe('slow');
    expect(loadPlaybackSpeed(storage)).toBe('slow');

    savePlaybackSpeed('fast', storage);
    expect(loadPlaybackSpeed(storage)).toBe('fast');

    // Corrupted stored value falls back cleanly
    storage.setItem(PLAYBACK_SPEED_STORAGE_KEY, 'ludicrous');
    expect(loadPlaybackSpeed(storage, 'normal')).toBe('normal');
  });

  it('advances displaySnapshot using per-event weighted durations, exposes activeEventDurationMs, and unlocks inputs when done', () => {
    vi.useFakeTimers();

    const s0 = makeSnapshot(0, 4);
    const s1 = makeSnapshot(1, 3);
    const s2 = makeSnapshot(2, 3);
    const s3 = makeSnapshot(3, 3);
    const events = [
      makeEvent(1, s0, s1, ['caribou_bog'], 'investigator_moved'), // routine: 1824ms @ normal
      makeEvent(2, s1, s2, ['portland_head_light'], 'cultist_placed'), // spawnOrReveal: 4370ms @ normal
      makeEvent(3, s2, s3, ['caribou_bog'], 'old_one_awakened'), // dramatic: 5510ms @ normal, 2610ms @ fast
    ];

    const activatedSeqs: number[] = [];
    const runner = new PlaybackRunner({
      speed: 'normal',
      initialSnapshot: s0,
      onEventActivated: (e) => activatedSeqs.push(e.seq),
    });

    expect(isPlaybackPlayingSequence(runner.getState())).toBe(false);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(false);
    expect(getActiveEventDurationMs(runner.getState())).toBeNull();

    runner.enqueue(events, s3);

    // Event 1 (routine investigator_moved): 1824ms @ normal
    expect(runner.getState().activeEvent?.seq).toBe(1);
    expect(getActiveEventDurationMs(runner.getState())).toBe(1824);
    expect(runner.getState().queue.map((e) => e.seq)).toEqual([2, 3]);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(1);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(true);
    expect(activatedSeqs).toEqual([1]);

    vi.advanceTimersByTime(1823);
    expect(runner.getState().activeEvent?.seq).toBe(1);
    vi.advanceTimersByTime(1);

    // Event 2 (spawnOrReveal cultist_placed): 4370ms @ normal
    expect(runner.getState().activeEvent?.seq).toBe(2);
    expect(getActiveEventDurationMs(runner.getState())).toBe(4370);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(2);
    expect(activatedSeqs).toEqual([1, 2]);

    vi.advanceTimersByTime(4369);
    expect(runner.getState().activeEvent?.seq).toBe(2);
    vi.advanceTimersByTime(1);

    // Event 3 (dramatic old_one_awakened): 5510ms @ normal -> switch speed to fast -> 2610ms
    expect(runner.getState().activeEvent?.seq).toBe(3);
    expect(getActiveEventDurationMs(runner.getState())).toBe(5510);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(3);
    expect(activatedSeqs).toEqual([1, 2, 3]);

    runner.setSpeed('fast');
    expect(getActiveEventDurationMs(runner.getState())).toBe(2610);
    vi.advanceTimersByTime(2609);
    expect(runner.getState().activeEvent?.seq).toBe(3);
    vi.advanceTimersByTime(1);

    // Completes sequence and unlocks inputs
    expect(runner.getState().activeEvent).toBeNull();
    expect(getActiveEventDurationMs(runner.getState())).toBeNull();
    expect(runner.getState().queue).toHaveLength(0);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(false);
    expect(runner.getState().eventHistory.map((e) => e.seq)).toEqual([1, 2, 3]);

    runner.dispose();
  });

  it('supports instant Pause, Step Next, Resume, and Skip Remaining cleanly', () => {
    vi.useFakeTimers();

    const s0 = makeSnapshot(0, 4);
    const s1 = makeSnapshot(1, 3);
    const s2 = makeSnapshot(2, 2);
    const s3 = makeSnapshot(3, 1);
    const events = [
      makeEvent(10, s0, s1, ['caribou_bog'], 'dread_rising_triggered'),
      makeEvent(11, s1, s2, ['union_station'], 'sanity_die_rolled'),
      makeEvent(12, s2, s3, ['sawmill_ruins'], 'cultist_placed'),
    ];

    const runner = new PlaybackRunner({ speed: 'slow', initialSnapshot: s0 });
    runner.enqueue(events, s3);
    expect(getActiveEventDurationMs(runner.getState())).toBe(8410);

    // Pause freezes timer indefinitely
    runner.setPaused(true);
    vi.advanceTimersByTime(30000);
    expect(runner.getState().activeEvent?.seq).toBe(10);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(true);

    // Step Next advances instantly even while paused
    runner.stepNext();
    expect(runner.getState().activeEvent?.seq).toBe(11);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(2);
    vi.advanceTimersByTime(30000);
    expect(runner.getState().activeEvent?.seq).toBe(11);

    // Skip Remaining drains event 12 instantly into history, snaps to s3, unlocks inputs
    runner.skipRemaining();
    expect(runner.getState().activeEvent).toBeNull();
    expect(getActiveEventDurationMs(runner.getState())).toBeNull();
    expect(runner.getState().queue).toHaveLength(0);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(3);
    expect(runner.getState().eventHistory.map((e) => e.seq)).toEqual([10, 11, 12]);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(false);

    runner.dispose();
  });

  it('deduplicates replayed event seqs, preserves FIFO ordering, and supports history location focus', () => {
    const s0 = makeSnapshot(0, 4);
    const s1 = makeSnapshot(1, 3);
    const s2 = makeSnapshot(2, 2);
    const e1 = makeEvent(1, s0, s1, ['caribou_bog'], 'cultist_placed');
    const e2 = makeEvent(2, s1, s2, ['bass_harbor_light', 'thunder_hole_wharf'], 'sanity_die_rolled');

    let st = createPlaybackState({ initialSnapshot: s0 });
    st = enqueuePlaybackEvents(st, [e1], s1);
    // Duplicate delivery of e1 alongside new e2
    st = enqueuePlaybackEvents(st, [e1, e2], s2);

    expect(st.activeEvent?.seq).toBe(1);
    expect(st.queue.map((e) => e.seq)).toEqual([2]);

    st = stepPlaybackNext(st);
    expect(st.activeEvent?.seq).toBe(2);

    st = skipRemainingPlayback(st);
    expect(st.eventHistory.map((e) => e.seq)).toEqual([1, 2]);

    // Focus history event highlights its affected locations
    st = focusPlaybackHistoryEvent(st, 2);
    expect(st.focusedEventSeq).toBe(2);
    expect(st.focusedLocations).toEqual(['bass_harbor_light', 'thunder_hole_wharf']);

    st = focusPlaybackHistoryEvent(st, null);
    expect(st.focusedEventSeq).toBeNull();
    expect(st.focusedLocations).toEqual([]);

    // Hydrating snapshot jumps directly without replaying historical events
    const hydrated = hydratePlaybackState(st, s2, [e1, e2]);
    expect(hydrated.activeEvent).toBeNull();
    expect(hydrated.queue).toHaveLength(0);
    expect(hydrated.displaySnapshot).toBe(s2);
    expect(hydrated.eventHistory).toHaveLength(2);
  });
});
