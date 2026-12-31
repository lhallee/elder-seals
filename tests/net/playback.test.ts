import { afterEach, describe, expect, it, vi } from 'vitest';
import type { BoardVisualSnapshot, LocationId, ResolutionEvent } from '../../src/engine/types';
import { createBoardVisualSnapshot } from '../../src/net/engineAdapter';
import {
  arePlaybackInputsLocked,
  createPlaybackState,
  enqueuePlaybackEvents,
  focusPlaybackHistoryEvent,
  hydratePlaybackState,
  isPlaybackPlayingSequence,
  PLAYBACK_SPEED_MS,
  PlaybackRunner,
  skipRemainingPlayback,
  stepPlaybackNext,
} from '../../src/state/playback';
import { createStubEngineAdapter } from './testHelpers';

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
): ResolutionEvent {
  return {
    seq,
    kind: seq === 2 ? 'sanity_die_rolled' : 'cultist_placed',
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

  it('defines exact slow (2400ms), normal (1400ms), and fast (650ms) timings', () => {
    expect(PLAYBACK_SPEED_MS.slow).toBe(2400);
    expect(PLAYBACK_SPEED_MS.normal).toBe(1400);
    expect(PLAYBACK_SPEED_MS.fast).toBe(650);
  });

  it('advances displaySnapshot step-by-step on configured timers and unlocks inputs when done', () => {
    vi.useFakeTimers();

    const s0 = makeSnapshot(0, 4);
    const s1 = makeSnapshot(1, 3);
    const s2 = makeSnapshot(2, 3);
    const s3 = makeSnapshot(3, 3);
    const events = [
      makeEvent(1, s0, s1, ['caribou_bog']),
      makeEvent(2, s1, s2, ['portland_head_light']),
      makeEvent(3, s2, s3, ['caribou_bog']),
    ];

    const activatedSeqs: number[] = [];
    const runner = new PlaybackRunner({
      speed: 'normal',
      initialSnapshot: s0,
      onEventActivated: (e) => activatedSeqs.push(e.seq),
    });

    expect(isPlaybackPlayingSequence(runner.getState())).toBe(false);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(false);

    runner.enqueue(events, s3);

    // Immediately spotlights event 1, locks inputs, queues events 2 & 3
    expect(runner.getState().activeEvent?.seq).toBe(1);
    expect(runner.getState().queue.map((e) => e.seq)).toEqual([2, 3]);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(1);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(true);
    expect(activatedSeqs).toEqual([1]);

    // Still on event 1 at 1399ms
    vi.advanceTimersByTime(1399);
    expect(runner.getState().activeEvent?.seq).toBe(1);

    // Advances to event 2 at 1400ms
    vi.advanceTimersByTime(1);
    expect(runner.getState().activeEvent?.seq).toBe(2);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(2);
    expect(activatedSeqs).toEqual([1, 2]);

    // Change speed mid-sequence to fast (650ms)
    runner.setSpeed('fast');
    vi.advanceTimersByTime(649);
    expect(runner.getState().activeEvent?.seq).toBe(2);
    vi.advanceTimersByTime(1);
    expect(runner.getState().activeEvent?.seq).toBe(3);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(3);
    expect(activatedSeqs).toEqual([1, 2, 3]);

    // Completes sequence after final 650ms and unlocks inputs
    vi.advanceTimersByTime(650);
    expect(runner.getState().activeEvent).toBeNull();
    expect(runner.getState().queue).toHaveLength(0);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(false);
    expect(runner.getState().eventHistory.map((e) => e.seq)).toEqual([1, 2, 3]);

    runner.dispose();
  });

  it('supports Pause, Step Next, Resume, and Skip Remaining cleanly', () => {
    vi.useFakeTimers();

    const s0 = makeSnapshot(0, 4);
    const s1 = makeSnapshot(1, 3);
    const s2 = makeSnapshot(2, 2);
    const s3 = makeSnapshot(3, 1);
    const events = [
      makeEvent(10, s0, s1, ['caribou_bog']),
      makeEvent(11, s1, s2, ['union_station']),
      makeEvent(12, s2, s3, ['sawmill_ruins']),
    ];

    const runner = new PlaybackRunner({ speed: 'slow', initialSnapshot: s0 });
    runner.enqueue(events, s3);

    // Pause freezes timer
    runner.setPaused(true);
    vi.advanceTimersByTime(10000);
    expect(runner.getState().activeEvent?.seq).toBe(10);
    expect(arePlaybackInputsLocked(runner.getState())).toBe(true);

    // Step Next advances manually to event 11 while staying paused
    runner.stepNext();
    expect(runner.getState().activeEvent?.seq).toBe(11);
    expect(runner.getState().displaySnapshot?.locations.caribou_bog.cultists).toBe(2);
    vi.advanceTimersByTime(10000);
    expect(runner.getState().activeEvent?.seq).toBe(11);

    // Skip Remaining drains event 12 immediately into history, snaps to s3, unlocks inputs
    runner.skipRemaining();
    expect(runner.getState().activeEvent).toBeNull();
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
    const e1 = makeEvent(1, s0, s1, ['caribou_bog']);
    const e2 = makeEvent(2, s1, s2, ['bass_harbor_light', 'thunder_hole_wharf']);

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
