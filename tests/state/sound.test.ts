import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ResolutionEvent, SanityDieFace } from '../../src/engine/types';
import { createBoardVisualSnapshot } from '../../src/net';
import {
  mapEventToSoundEffect,
  SoundEngine,
  type SoundEffectId,
  type SoundVisibilityDocumentLike,
} from '../../src/state/sound';
import { parseStrategyDeck } from '../../src/tutorial/strategyDeck';
import { createStubEngineAdapter, MemoryStorage } from '../net/testHelpers';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../..');

interface RecordedAudioActivity {
  oscStarts: number;
  noiseStarts: number;
  filterCount: number;
  disconnectCount: number;
  scheduledSources: { onended: (() => void) | null }[];
  suspendCount: number;
  resumeCount: number;
  closeCount: number;
}

function installFakeAudioContext(
  initialState: 'running' | 'suspended' = 'running',
  options?: { readonly allowAutoResume?: boolean },
): {
  activity: RecordedAudioActivity;
  setState: (next: 'running' | 'suspended') => void;
  setAllowAutoResume: (allow: boolean) => void;
  restore: () => void;
} {
  let state = initialState;
  let allowAutoResume = options?.allowAutoResume ?? true;
  const activity: RecordedAudioActivity = {
    oscStarts: 0,
    noiseStarts: 0,
    filterCount: 0,
    disconnectCount: 0,
    scheduledSources: [],
    suspendCount: 0,
    resumeCount: 0,
    closeCount: 0,
  };

  const origAC = (globalThis as unknown as { AudioContext?: unknown }).AudioContext;
  (globalThis as unknown as { AudioContext?: unknown }).AudioContext = class RichFakeAudioContext {
    get state() {
      return state;
    }
    currentTime = 0;
    sampleRate = 44100;
    destination = {};
    suspend = async () => {
      activity.suspendCount += 1;
      state = 'suspended';
    };
    resume = async () => {
      activity.resumeCount += 1;
      await Promise.resolve();
      if (allowAutoResume) {
        state = 'running';
      }
    };
    close = async () => {
      activity.closeCount += 1;
    };
    createOscillator() {
      const node = {
        type: 'sine',
        frequency: {
          setValueAtTime() {},
          exponentialRampToValueAtTime() {},
          linearRampToValueAtTime() {},
        },
        connect() {},
        disconnect() {
          activity.disconnectCount += 1;
        },
        start() {
          activity.oscStarts += 1;
        },
        stop() {},
        onended: null as (() => void) | null,
      };
      activity.scheduledSources.push(node);
      return node;
    }
    createGain() {
      return {
        gain: {
          setValueAtTime() {},
          linearRampToValueAtTime() {},
          exponentialRampToValueAtTime() {},
        },
        connect() {},
        disconnect() {
          activity.disconnectCount += 1;
        },
      };
    }
    createBiquadFilter() {
      activity.filterCount += 1;
      return {
        type: 'lowpass',
        Q: { value: 1 },
        frequency: {
          setValueAtTime() {},
          exponentialRampToValueAtTime() {},
          linearRampToValueAtTime() {},
        },
        connect() {},
        disconnect() {
          activity.disconnectCount += 1;
        },
      };
    }
    createBuffer(_channels: number, length: number, sampleRate: number) {
      const data = new Float32Array(length);
      return {
        sampleRate,
        length,
        getChannelData: () => data,
      };
    }
    createBufferSource() {
      const src = {
        buffer: null as unknown,
        connect() {},
        disconnect() {
          activity.disconnectCount += 1;
        },
        start() {
          activity.noiseStarts += 1;
        },
        stop() {},
        onended: null as (() => void) | null,
      };
      activity.scheduledSources.push(src);
      return src;
    }
  };

  return {
    activity,
    setState(next) {
      state = next;
    },
    setAllowAutoResume(allow) {
      allowAutoResume = allow;
    },
    restore() {
      (globalThis as unknown as { AudioContext?: unknown }).AudioContext = origAC;
    },
  };
}

function makeBaseEvent(): ResolutionEvent {
  const engine = createStubEngineAdapter();
  const state = engine.createGame({
    seed: 1926,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Detective' },
      { investigatorId: 'slayer', displayName: 'Harpooner' },
    ],
  }).state;
  const snap = createBoardVisualSnapshot(state);
  return {
    seq: 1,
    kind: 'investigator_moved',
    severity: 'info',
    title: 'Detective Walks to Observatory Hill',
    narrative: 'Detective walks from Union Station to Observatory Hill.',
    affectedLocations: ['union_station', 'observatory_hill'],
    before: snap,
    after: snap,
  };
}

describe('Elder Seals 1920s Maine Procedural Web Audio SFX & Strategy Cards Deck', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('maps every major ResolutionEvent kind (including movement method variants) to its signature SoundEffectId', () => {
    const base = makeBaseEvent();

    expect(mapEventToSoundEffect({ ...base, kind: 'cultist_defeated' })).toBe('cultist_slash');
    expect(mapEventToSoundEffect({ ...base, kind: 'shoggoth_defeated' })).toBe('shoggoth_slay');
    expect(mapEventToSoundEffect({ ...base, kind: 'shoggoth_moved' })).toBe('shoggoth_move');
    expect(mapEventToSoundEffect({ ...base, kind: 'shoggoth_placed' })).toBe('shoggoth_move');

    // Movement variants: walk, bus, correspondent bus hop, gate traverse, Silver Harbor Key teleport
    expect(mapEventToSoundEffect({ ...base, kind: 'investigator_moved' })).toBe('move_click');
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Detective Rides Bus to Penobscot Inn',
      }),
    ).toBe('bus_whistle');
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Correspondent Hops Bus Stop to Bar Harbor Pier',
      }),
    ).toBe('bus_whistle');
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Detective Traverses Gate to Sawmill Ruins',
        narrative: 'Detective steps through the open threshold from Portland Head Light to Sawmill Ruins.',
      }),
    ).toBe('gate_traverse');
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Detective Teleports to Acadia Ridge',
        affectedRelic: 'silver_harbor_key',
      }),
    ).toBe('gate_traverse');

    // Explicit `method` field support
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Moved',
        narrative: 'Moved',
        method: 'bus',
      } as ResolutionEvent),
    ).toBe('bus_whistle');
    expect(
      mapEventToSoundEffect({
        ...base,
        kind: 'investigator_moved',
        title: 'Moved',
        narrative: 'Moved',
        method: 'gate',
      } as ResolutionEvent),
    ).toBe('gate_traverse');

    expect(mapEventToSoundEffect({ ...base, kind: 'relic_played' })).toBe('relic_arcane');
    expect(mapEventToSoundEffect({ ...base, kind: 'relic_gained' })).toBe('relic_gained');
    expect(mapEventToSoundEffect({ ...base, kind: 'investigator_cured' })).toBe('sanity_cured');
    expect(mapEventToSoundEffect({ ...base, kind: 'ward_blocked_spawn' })).toBe('ward_chime');
    expect(mapEventToSoundEffect({ ...base, kind: 'old_one_canceled' })).toBe('ward_chime');
    expect(mapEventToSoundEffect({ ...base, kind: 'sanity_die_rolled' })).toBe('sanity_die');
    expect(mapEventToSoundEffect({ ...base, kind: 'old_one_awakened' })).toBe('old_one_roar');
    expect(mapEventToSoundEffect({ ...base, kind: 'dread_rising_triggered' })).toBe('old_one_roar');
    expect(mapEventToSoundEffect({ ...base, kind: 'rite_of_awakening' })).toBe('old_one_roar');
    expect(mapEventToSoundEffect({ ...base, kind: 'gate_sealed' })).toBe('gate_seal');
    expect(mapEventToSoundEffect({ ...base, kind: 'game_won' })).toBe('victory_fanfare');
    expect(mapEventToSoundEffect({ ...base, kind: 'game_lost' })).toBe('defeat_cinema');
    expect(mapEventToSoundEffect({ ...base, kind: 'investigator_insane' })).toBe('insanity_sting');
    expect(mapEventToSoundEffect({ ...base, kind: 'cultist_placed' })).toBe('cultist_spawn');
    expect(mapEventToSoundEffect({ ...base, kind: 'cards_drawn' })).toBe('card_flick');
    expect(mapEventToSoundEffect({ ...base, kind: 'game_setup' })).toBeNull();
  });

  it('synthesizes every single SoundEffectId cleanly with proper node cleanup onended', () => {
    const fake = installFakeAudioContext('running');
    try {
      const sound = new SoundEngine({ storage: new MemoryStorage(), document: null });
      const allEffects: readonly SoundEffectId[] = [
        'card_flick',
        'sanity_die',
        'cultist_slash',
        'shoggoth_slay',
        'shoggoth_move',
        'bus_whistle',
        'gate_traverse',
        'relic_arcane',
        'relic_gained',
        'sanity_cured',
        'ward_chime',
        'old_one_roar',
        'eldritch_gong',
        'gate_seal',
        'victory_fanfare',
        'defeat_cinema',
        'defeat_toll',
        'move_click',
        'cultist_spawn',
        'insanity_sting',
        'ward_unlock',
        'map_ping',
        'turn_ready',
      ];

      for (const fx of allEffects) {
        const beforeOsc = fake.activity.oscStarts;
        const beforeNoise = fake.activity.noiseStarts;
        expect(sound.play(fx)).toBe(true);
        expect(
          fake.activity.oscStarts - beforeOsc + (fake.activity.noiseStarts - beforeNoise),
        ).toBeGreaterThan(0);
      }

      // Trigger onended for every scheduled source and confirm nodes disconnect cleanly
      const totalScheduled = fake.activity.scheduledSources.length;
      expect(totalScheduled).toBeGreaterThan(50);
      for (const src of fake.activity.scheduledSources) {
        expect(typeof src.onended).toBe('function');
        src.onended?.();
      }
      expect(fake.activity.disconnectCount).toBeGreaterThanOrEqual(totalScheduled * 2);

      sound.dispose();
      expect(fake.activity.closeCount).toBe(1);
    } finally {
      fake.restore();
    }
  });

  it('plays outcome-specific Sanity Die tails for blank, lose_1_sanity, lose_2_sanity, and spawn_2_cultists', () => {
    const fake = installFakeAudioContext('running');
    try {
      const base = makeBaseEvent();
      const sound = new SoundEngine({ storage: new MemoryStorage(), document: null });

      const counts: Record<SanityDieFace, { osc: number; noise: number }> = {
        blank: { osc: 0, noise: 0 },
        lose_1_sanity: { osc: 0, noise: 0 },
        lose_2_sanity: { osc: 0, noise: 0 },
        spawn_2_cultists: { osc: 0, noise: 0 },
      };

      for (const face of Object.keys(counts) as SanityDieFace[]) {
        const osc0 = fake.activity.oscStarts;
        const noise0 = fake.activity.noiseStarts;
        expect(
          sound.playForEvent({
            ...base,
            kind: 'sanity_die_rolled',
            sanityDieRoll: face,
          }),
        ).toBe(true);
        counts[face] = {
          osc: fake.activity.oscStarts - osc0,
          noise: fake.activity.noiseStarts - noise0,
        };
      }

      // 4 wooden die bounces + outcome tail oscillators
      expect(counts.blank.osc).toBe(6);
      expect(counts.lose_1_sanity.osc).toBe(6);
      expect(counts.lose_2_sanity.osc).toBe(7);
      expect(counts.spawn_2_cultists.osc).toBe(8);
      expect(counts.spawn_2_cultists.noise).toBe(2);

      sound.dispose();
    } finally {
      fake.restore();
    }
  });

  it('enforces gesture gating on haptics, background tab suspension, and mute/volume controls', () => {
    const fake = installFakeAudioContext('suspended', { allowAutoResume: false });
    const listeners = new Map<string, Set<() => void>>();
    let visState = 'visible';
    const mockDoc: SoundVisibilityDocumentLike = {
      get visibilityState() {
        return visState;
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, new Set());
        listeners.get(type)!.add(fn);
      },
      removeEventListener(type, fn) {
        listeners.get(type)?.delete(fn);
      },
    };
    const vibrateSpy = vi.fn(() => true);
    vi.stubGlobal('navigator', {
      vibrate: vibrateSpy,
      userActivation: { hasBeenActive: false },
    });

    try {
      const sound = new SoundEngine({ storage: new MemoryStorage(), document: mockDoc });
      // Suspended AudioContext bails cleanly (zero burst queueing)
      expect(sound.play('old_one_roar')).toBe(false);
      expect(fake.activity.oscStarts).toBe(0);
      expect(vibrateSpy).not.toHaveBeenCalled();

      // First user gesture unlocks AudioContext + haptics
      fake.setAllowAutoResume(true);
      for (const fn of listeners.get('pointerdown') ?? []) fn();
      fake.setState('running');
      expect(sound.play('old_one_roar')).toBe(true);
      expect(fake.activity.oscStarts).toBeGreaterThan(3);
      expect(vibrateSpy).toHaveBeenCalledTimes(1);

      // Hidden tab suspends context & blocks playback
      visState = 'hidden';
      for (const fn of listeners.get('visibilitychange') ?? []) fn();
      expect(fake.activity.suspendCount).toBe(1);
      expect(sound.play('victory_fanfare')).toBe(false);

      // Muting blocks all audio and haptics
      visState = 'visible';
      for (const fn of listeners.get('visibilitychange') ?? []) fn();
      fake.setState('running');
      sound.setMuted(true);
      expect(sound.play('shoggoth_slay')).toBe(false);
      expect(sound.vibrate(30)).toBe(false);

      sound.dispose();
    } finally {
      fake.restore();
    }
  });

  it('publishes a valid public/ai/strategy_cards.json matching StrategyCardDeckV2 across all 2P/3P/4P verdicts', () => {
    const raw = readFileSync(join(REPO_ROOT, 'public', 'ai', 'strategy_cards.json'), 'utf8');
    const parsed = parseStrategyDeck(JSON.parse(raw));
    expect(parsed).not.toBeNull();
    expect(parsed!.schemaVersion).toBe(1);
    expect(parsed!.cards).toHaveLength(27);
    for (const pc of [2, 3, 4] as const) {
      for (const verdict of ['wins', 'risky', 'dooms'] as const) {
        expect(
          parsed!.cards.filter((c) => c.playerCount === pc && c.verdict === verdict).length,
        ).toBe(3);
      }
    }
  });
});
