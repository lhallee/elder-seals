/**
 * Zero-asset 19th-Century Maritime procedural Web Audio API sound synthesizer
 * for Isles of Casco.
 *
 * Synthesizes 17 unmistakable coastal Maine tabletop & maritime sound effects
 * with zero external MP3 bloat, strict user-gesture gating, background-tab
 * suspension, persistent mute/volume/haptics toggles, and Node/headless safety:
 * - `dice_roll_2d6`          multi-bounce wooden 2d6 clatter
 * - `resource_harvest`       warm sparkling marimba/chime harvest burst
 * - `robber_seven_horn`      ominous Gulf of Maine brigand foghorn + brass swell
 * - `robber_steal_snatch`    sharp leather/canvas snatch sweep + low thud
 * - `build_road_wood`        crisp double-plank timber road knock
 * - `build_outpost_wood`     warm timber frame knock + harbor settlement chime
 * - `build_city_stone`       resonant red-granite masonry thud + port brass triad
 * - `trade_coins_bell`       merchant ship's brass bell + bright silver coin clinks
 * - `dev_buy_flick`          crisp parchment card flick + subtle mystery shimmer
 * - `dev_coast_guard_bugle`  heroic coastal watch brass bugle call
 * - `dev_road_works`         brisk double-hammer timber construction cadence
 * - `dev_bountiful_harp`     warm ascending acoustic harp arpeggio
 * - `dev_monopoly_bell`      commanding harbor exchange bell + deep resonance
 * - `award_fanfare`          Longest Trade Route / Largest Watch brass & bell fanfare
 * - `victory_harbor_fanfare` grand 19th-century harbor victory brass & bell celebration
 * - `turn_ready`             soft brass desk/ship bell chime + light haptic
 * - `map_ping`               resonant wooden compass tap
 */

import type { StorageLike } from '../../auth/wardGate';
import type { CatanEvent } from '../engine/types';

export type CatanSoundEffectId =
  | 'dice_roll_2d6'
  | 'resource_harvest'
  | 'robber_seven_horn'
  | 'robber_steal_snatch'
  | 'build_road_wood'
  | 'build_outpost_wood'
  | 'build_city_stone'
  | 'trade_coins_bell'
  | 'dev_buy_flick'
  | 'dev_coast_guard_bugle'
  | 'dev_road_works'
  | 'dev_bountiful_harp'
  | 'dev_monopoly_bell'
  | 'award_fanfare'
  | 'victory_harbor_fanfare'
  | 'turn_ready'
  | 'map_ping';

export const CATAN_SOUND_EFFECT_IDS: readonly CatanSoundEffectId[] = Object.freeze([
  'dice_roll_2d6',
  'resource_harvest',
  'robber_seven_horn',
  'robber_steal_snatch',
  'build_road_wood',
  'build_outpost_wood',
  'build_city_stone',
  'trade_coins_bell',
  'dev_buy_flick',
  'dev_coast_guard_bugle',
  'dev_road_works',
  'dev_bountiful_harp',
  'dev_monopoly_bell',
  'award_fanfare',
  'victory_harbor_fanfare',
  'turn_ready',
  'map_ping',
]);

export const CATAN_SOUND_MUTED_KEY = 'isles_of_casco.sound_muted.v1';
export const CATAN_SOUND_VOLUME_KEY = 'isles_of_casco.sound_volume.v1';
export const CATAN_SOUND_HAPTICS_KEY = 'isles_of_casco.haptics.v1';

export interface CatanSoundDocumentLike {
  readonly visibilityState: string;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export interface CatanSoundEngineOptions {
  readonly storage?: StorageLike | null;
  readonly defaultMuted?: boolean;
  readonly defaultVolume?: number;
  readonly defaultHaptics?: boolean;
  readonly document?: CatanSoundDocumentLike | null;
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

function getAudioContextConstructor(): (new () => AudioContext) | null {
  if (typeof globalThis === 'undefined') return null;
  const g = globalThis as unknown as {
    AudioContext?: new () => AudioContext;
    webkitAudioContext?: new () => AudioContext;
  };
  return g.AudioContext ?? g.webkitAudioContext ?? null;
}

function clampVolume(v: number): number {
  if (!Number.isFinite(v)) return 0.45;
  return Math.max(0, Math.min(1, v));
}

function safeSet(storage: StorageLike | null, key: string, value: string): void {
  if (!storage) return;
  try {
    storage.setItem(key, value);
  } catch {
    // Ignore storage errors.
  }
}

/**
 * Maps a full `CatanEvent` to its signature 19th-Century Maritime sound cue,
 * differentiating each Development Card play, Brigand raid vs steal, and each
 * building material (timber road, outpost, granite port city).
 */
export function mapCatanEventToSoundEffect(event: CatanEvent): CatanSoundEffectId | null {
  switch (event.type) {
    case 'dice_rolled':
      return 'dice_roll_2d6';
    case 'resources_produced':
      return 'resource_harvest';
    case 'seven_rolled':
    case 'robber_moved':
      return 'robber_seven_horn';
    case 'robber_stole':
      return 'robber_steal_snatch';
    case 'resource_discarded':
      return 'dev_buy_flick';
    case 'road_built':
    case 'setup_road_placed':
      return 'build_road_wood';
    case 'outpost_built':
    case 'setup_outpost_placed':
      return 'build_outpost_wood';
    case 'city_built':
      return 'build_city_stone';
    case 'maritime_trade_completed':
    case 'trade_proposed':
    case 'trade_completed':
      return 'trade_coins_bell';
    case 'dev_card_bought':
      return 'dev_buy_flick';
    case 'dev_card_played':
      switch (event.cardType) {
        case 'coast_guard':
          return 'dev_coast_guard_bugle';
        case 'road_works':
          return 'dev_road_works';
        case 'bountiful_catch':
          return 'dev_bountiful_harp';
        case 'harbor_monopoly':
          return 'dev_monopoly_bell';
      }
      return 'dev_buy_flick';
    case 'year_of_plenty_taken':
      return 'dev_bountiful_harp';
    case 'harbor_monopoly_resolved':
      return 'dev_monopoly_bell';
    case 'longest_road_changed':
    case 'largest_army_changed':
      return 'award_fanfare';
    case 'victory':
      return 'victory_harbor_fanfare';
    case 'game_started':
    case 'trade_responded':
    case 'trade_cancelled':
    case 'turn_ended':
      return null;
  }
}

/**
 * String-kind fallback mapper for lightweight event-kind triggers.
 */
export function mapCatanEventKindToSound(eventKind: string): CatanSoundEffectId | null {
  switch (eventKind) {
    case 'dice_rolled':
      return 'dice_roll_2d6';
    case 'resources_produced':
      return 'resource_harvest';
    case 'seven_rolled':
    case 'robber_moved':
      return 'robber_seven_horn';
    case 'robber_stole':
      return 'robber_steal_snatch';
    case 'resource_discarded':
    case 'dev_card_bought':
    case 'dev_card_played':
      return 'dev_buy_flick';
    case 'road_built':
    case 'setup_road_placed':
      return 'build_road_wood';
    case 'outpost_built':
    case 'setup_outpost_placed':
      return 'build_outpost_wood';
    case 'city_built':
      return 'build_city_stone';
    case 'maritime_trade_completed':
    case 'trade_proposed':
    case 'trade_completed':
      return 'trade_coins_bell';
    case 'year_of_plenty_taken':
      return 'dev_bountiful_harp';
    case 'harbor_monopoly_resolved':
      return 'dev_monopoly_bell';
    case 'longest_road_changed':
    case 'largest_army_changed':
      return 'award_fanfare';
    case 'victory':
      return 'victory_harbor_fanfare';
    default:
      return null;
  }
}

export class CatanSoundEngine {
  private readonly storage: StorageLike | null;
  private readonly doc: CatanSoundDocumentLike | null;
  private muted: boolean;
  private volume: number;
  private hapticsEnabled: boolean;
  private hasUserGesture = false;
  private ctx: AudioContext | null = null;
  private noiseBuffer: AudioBuffer | null = null;

  private readonly onVisibilityChange = () => {
    if (!this.doc || !this.ctx) return;
    if (this.doc.visibilityState === 'hidden') {
      if (this.ctx.state === 'running' && typeof this.ctx.suspend === 'function') {
        void this.ctx.suspend().catch(() => {});
      }
    } else if (this.doc.visibilityState === 'visible') {
      if (!this.muted && this.ctx.state === 'suspended' && typeof this.ctx.resume === 'function') {
        void this.ctx.resume().catch(() => {});
      }
    }
  };

  private readonly onFirstUserGesture = () => {
    this.hasUserGesture = true;
    if (this.ctx && this.ctx.state === 'suspended' && typeof this.ctx.resume === 'function') {
      void this.ctx.resume().catch(() => {});
    }
  };

  constructor(options: CatanSoundEngineOptions = {}) {
    this.storage = options.storage !== undefined ? options.storage : getDefaultStorage();
    this.doc =
      options.document !== undefined
        ? options.document
        : typeof document !== 'undefined'
          ? (document as unknown as CatanSoundDocumentLike)
          : null;
    this.muted = this.readBool(CATAN_SOUND_MUTED_KEY, options.defaultMuted ?? false);
    this.volume = this.readVolume(options.defaultVolume ?? 0.45);
    this.hapticsEnabled = this.readBool(CATAN_SOUND_HAPTICS_KEY, options.defaultHaptics ?? true);
    this.doc?.addEventListener('visibilitychange', this.onVisibilityChange);
    this.doc?.addEventListener('pointerdown', this.onFirstUserGesture);
    this.doc?.addEventListener('keydown', this.onFirstUserGesture);
  }

  private readBool(key: string, fallback: boolean): boolean {
    if (!this.storage) return fallback;
    try {
      const raw = this.storage.getItem(key);
      if (raw === 'true') return true;
      if (raw === 'false') return false;
      return fallback;
    } catch {
      return fallback;
    }
  }

  private readVolume(fallback: number): number {
    if (!this.storage) return clampVolume(fallback);
    try {
      const raw = this.storage.getItem(CATAN_SOUND_VOLUME_KEY);
      if (raw !== null) {
        const parsed = Number.parseFloat(raw);
        if (Number.isFinite(parsed)) return clampVolume(parsed);
      }
      return clampVolume(fallback);
    } catch {
      return clampVolume(fallback);
    }
  }

  isMuted(): boolean {
    return this.muted;
  }

  getVolume(): number {
    return this.volume;
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    safeSet(this.storage, CATAN_SOUND_MUTED_KEY, String(muted));
    if (muted && this.ctx && this.ctx.state === 'running' && typeof this.ctx.suspend === 'function') {
      void this.ctx.suspend().catch(() => {});
    }
  }

  toggleMute(): boolean {
    this.setMuted(!this.muted);
    return this.muted;
  }

  setVolume(volume: number): void {
    this.volume = clampVolume(volume);
    safeSet(this.storage, CATAN_SOUND_VOLUME_KEY, String(this.volume));
  }

  isHapticsEnabled(): boolean {
    return this.hapticsEnabled;
  }

  setHapticsEnabled(enabled: boolean): void {
    this.hapticsEnabled = enabled;
    safeSet(this.storage, CATAN_SOUND_HAPTICS_KEY, String(enabled));
  }

  vibrate(pattern: number | readonly number[] = [16, 28, 16]): boolean {
    if (this.muted || !this.hapticsEnabled) return false;
    try {
      if (typeof navigator === 'undefined' || typeof navigator.vibrate !== 'function') {
        return false;
      }
      const userActivation = (
        navigator as unknown as { userActivation?: { readonly hasBeenActive?: boolean } }
      ).userActivation;
      if (!this.hasUserGesture && userActivation?.hasBeenActive !== true) {
        return false;
      }
      return navigator.vibrate(Array.isArray(pattern) ? [...pattern] : (pattern as number));
    } catch {
      return false;
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.ctx) {
      if (this.ctx.state === 'suspended' && typeof this.ctx.resume === 'function') {
        void this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }
    const Ctor = getAudioContextConstructor();
    if (!Ctor) return null;
    try {
      this.ctx = new Ctor();
      if (this.ctx.state === 'suspended' && typeof this.ctx.resume === 'function') {
        void this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    } catch {
      return null;
    }
  }

  private scheduleDisconnect(source: AudioScheduledSourceNode, ...nodes: AudioNode[]): void {
    source.onended = () => {
      try {
        source.disconnect();
      } catch {
        // Ignore already disconnected.
      }
      for (const n of nodes) {
        try {
          n.disconnect();
        } catch {
          // Ignore already disconnected.
        }
      }
    };
  }

  private getNoiseBuffer(ctx: AudioContext): AudioBuffer {
    if (this.noiseBuffer && this.noiseBuffer.sampleRate === ctx.sampleRate) {
      return this.noiseBuffer;
    }
    const length = Math.floor(ctx.sampleRate * 0.45);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i += 1) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buffer;
    return buffer;
  }

  play(effect: CatanSoundEffectId): boolean {
    if (this.muted || this.volume <= 0) return false;
    if (this.doc && this.doc.visibilityState === 'hidden') return false;
    const ctx = this.ensureContext();
    if (!ctx || (ctx.state && ctx.state !== 'running')) return false;

    const now = ctx.currentTime;
    const vol = this.volume;

    try {
      switch (effect) {
        case 'dice_roll_2d6':
          this.playDiceRoll2d6(ctx, now, vol);
          break;
        case 'resource_harvest':
          this.playResourceHarvest(ctx, now, vol);
          break;
        case 'robber_seven_horn':
          this.playRobberSevenHorn(ctx, now, vol);
          this.vibrate([32, 42, 32]);
          break;
        case 'robber_steal_snatch':
          this.playRobberStealSnatch(ctx, now, vol);
          break;
        case 'build_road_wood':
          this.playBuildRoadWood(ctx, now, vol);
          break;
        case 'build_outpost_wood':
          this.playBuildOutpostWood(ctx, now, vol);
          break;
        case 'build_city_stone':
          this.playBuildCityStone(ctx, now, vol);
          break;
        case 'trade_coins_bell':
          this.playTradeCoinsBell(ctx, now, vol);
          break;
        case 'dev_buy_flick':
          this.playDevBuyFlick(ctx, now, vol);
          break;
        case 'dev_coast_guard_bugle':
          this.playCoastGuardBugle(ctx, now, vol);
          break;
        case 'dev_road_works':
          this.playRoadWorks(ctx, now, vol);
          break;
        case 'dev_bountiful_harp':
          this.playBountifulHarp(ctx, now, vol);
          break;
        case 'dev_monopoly_bell':
          this.playMonopolyBell(ctx, now, vol);
          this.vibrate([22, 30, 22]);
          break;
        case 'award_fanfare':
          this.playAwardFanfare(ctx, now, vol);
          this.vibrate([20, 28, 25]);
          break;
        case 'victory_harbor_fanfare':
          this.playVictoryHarborFanfare(ctx, now, vol);
          this.vibrate([25, 35, 25, 35, 50]);
          break;
        case 'turn_ready':
          this.playTurnReady(ctx, now, vol);
          this.vibrate([16, 26, 16]);
          break;
        case 'map_ping':
          this.playMapPing(ctx, now, vol);
          break;
      }
      return true;
    } catch {
      return false;
    }
  }

  playForEvent(event: CatanEvent): boolean {
    const cue = mapCatanEventToSoundEffect(event);
    return cue ? this.play(cue) : false;
  }

  playForEventKind(eventKind: string): boolean {
    const cue = mapCatanEventKindToSound(eventKind);
    return cue ? this.play(cue) : false;
  }

  // -------------------------------------------------------------------------
  // 19th-Century Coastal Maine Procedural Synthesis Voices
  // -------------------------------------------------------------------------

  private playTone(
    ctx: AudioContext,
    startSec: number,
    freq: number,
    endFreq: number,
    type: OscillatorType,
    peakGain: number,
    attackSec: number,
    decaySec: number,
    lowpassHz?: number,
  ): void {
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, startSec);
    if (endFreq !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), startSec + decaySec);
    }
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startSec);
    gain.gain.linearRampToValueAtTime(Math.max(0.0002, peakGain), startSec + attackSec);
    gain.gain.exponentialRampToValueAtTime(0.0001, startSec + decaySec);

    if (lowpassHz !== undefined) {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(lowpassHz, startSec);
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, filter, gain);
    } else {
      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
    }
    osc.start(startSec);
    osc.stop(startSec + decaySec + 0.03);
  }

  private playFilteredNoise(
    ctx: AudioContext,
    startSec: number,
    startFreq: number,
    endFreq: number,
    q: number,
    peakGain: number,
    durSec: number,
  ): void {
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(startFreq, startSec);
    filter.frequency.exponentialRampToValueAtTime(Math.max(80, endFreq), startSec + durSec);
    filter.Q.value = q;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startSec);
    gain.gain.linearRampToValueAtTime(Math.max(0.0002, peakGain), startSec + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, startSec + durSec);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    this.scheduleDisconnect(src, filter, gain);
    src.start(startSec);
    src.stop(startSec + durSec + 0.02);
  }

  /** Multi-bounce wooden 2d6 dice clatter on a harbor oak table. */
  private playDiceRoll2d6(ctx: AudioContext, now: number, vol: number): void {
    const bounces = [
      { t: 0.0, f: 560, a: 0.2 },
      { t: 0.048, f: 680, a: 0.17 },
      { t: 0.105, f: 490, a: 0.18 },
      { t: 0.165, f: 630, a: 0.14 },
      { t: 0.228, f: 440, a: 0.12 },
      { t: 0.295, f: 530, a: 0.08 },
    ];
    for (const b of bounces) {
      this.playTone(ctx, now + b.t, b.f, b.f * 0.42, 'triangle', b.a * vol, 0.003, 0.04);
    }
    this.playFilteredNoise(ctx, now, 1800, 900, 2.2, 0.12 * vol, 0.14);
  }

  /** Warm sparkling marimba/bell resource harvest burst. */
  private playResourceHarvest(ctx: AudioContext, now: number, vol: number): void {
    const notes = [523.25, 659.25, 783.99, 1046.5];
    for (let i = 0; i < notes.length; i += 1) {
      const t = now + i * 0.048;
      this.playTone(ctx, t, notes[i]!, notes[i]!, 'sine', 0.14 * vol, 0.008, 0.34);
      this.playTone(ctx, t, notes[i]! * 2, notes[i]! * 2, 'triangle', 0.035 * vol, 0.005, 0.16);
    }
  }

  /** Ominous Gulf of Maine foghorn + low brass swell on 7 / Brigand raid. */
  private playRobberSevenHorn(ctx: AudioContext, now: number, vol: number): void {
    const partials = [
      { freq: 92.5, amp: 0.18, decay: 1.05 },
      { freq: 138.59, amp: 0.13, decay: 0.95 },
      { freq: 185.0, amp: 0.07, decay: 0.85 },
    ];
    for (const p of partials) {
      this.playTone(ctx, now, p.freq, p.freq * 0.95, 'sawtooth', p.amp * vol, 0.09, p.decay, 310);
    }
    this.playFilteredNoise(ctx, now + 0.04, 240, 140, 1.4, 0.08 * vol, 0.45);
  }

  /** Quick leather/canvas card snatch + low thud when Brigand steals a card. */
  private playRobberStealSnatch(ctx: AudioContext, now: number, vol: number): void {
    this.playFilteredNoise(ctx, now, 2200, 620, 2.0, 0.24 * vol, 0.11);
    this.playTone(ctx, now + 0.04, 260, 110, 'triangle', 0.18 * vol, 0.008, 0.14);
  }

  /** Double-plank timber road placement knock. */
  private playBuildRoadWood(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 340, 145, 'sine', 0.22 * vol, 0.004, 0.055);
    this.playTone(ctx, now + 0.06, 410, 180, 'triangle', 0.16 * vol, 0.004, 0.05);
  }

  /** Warm timber framing knock + coastal outpost settlement chime. */
  private playBuildOutpostWood(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 380, 170, 'triangle', 0.2 * vol, 0.005, 0.06);
    this.playTone(ctx, now + 0.045, 440.0, 440.0, 'sine', 0.14 * vol, 0.012, 0.34);
    this.playTone(ctx, now + 0.105, 659.25, 659.25, 'sine', 0.13 * vol, 0.012, 0.42);
  }

  /** Resonant red-granite masonry thud + triumphant Port City brass triad. */
  private playBuildCityStone(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 155, 64, 'triangle', 0.25 * vol, 0.008, 0.18);
    const triad = [392.0, 493.88, 587.33, 783.99];
    for (let i = 0; i < triad.length; i += 1) {
      this.playTone(
        ctx,
        now + 0.05 + i * 0.055,
        triad[i]!,
        triad[i]!,
        'sawtooth',
        0.09 * vol,
        0.02,
        0.48,
        1300,
      );
    }
  }

  /** Merchant ship's brass bell + crisp silver trade coin clinks. */
  private playTradeCoinsBell(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 783.99, 783.99, 'sine', 0.15 * vol, 0.008, 0.55);
    this.playTone(ctx, now, 1567.98, 1567.98, 'sine', 0.05 * vol, 0.005, 0.32);
    this.playTone(ctx, now + 0.075, 2489.0, 2637.0, 'sine', 0.08 * vol, 0.004, 0.12);
    this.playTone(ctx, now + 0.13, 2793.8, 2960.0, 'sine', 0.07 * vol, 0.004, 0.14);
  }

  /** Crisp parchment Dev card draw flick + warm discovery shimmer. */
  private playDevBuyFlick(ctx: AudioContext, now: number, vol: number): void {
    this.playFilteredNoise(ctx, now, 1750, 760, 1.8, 0.22 * vol, 0.095);
    this.playTone(ctx, now + 0.05, 659.25, 659.25, 'sine', 0.09 * vol, 0.012, 0.28);
  }

  /** Heroic Coast Guard (Knight) maritime brass bugle call (G4 -> C5 -> E5 -> G5). */
  private playCoastGuardBugle(ctx: AudioContext, now: number, vol: number): void {
    const call = [
      { t: 0.0, f: 392.0, d: 0.13 },
      { t: 0.11, f: 523.25, d: 0.13 },
      { t: 0.22, f: 659.25, d: 0.14 },
      { t: 0.34, f: 783.99, d: 0.42 },
    ];
    for (const n of call) {
      this.playTone(ctx, now + n.t, n.f, n.f, 'sawtooth', 0.11 * vol, 0.018, n.d, 1500);
    }
  }

  /** Brisk double-hammer timber cadence for Road Works. */
  private playRoadWorks(ctx: AudioContext, now: number, vol: number): void {
    const hits = [0.0, 0.08, 0.2, 0.28];
    for (let i = 0; i < hits.length; i += 1) {
      this.playTone(ctx, now + hits[i]!, 360 + i * 35, 160, 'triangle', 0.19 * vol, 0.004, 0.06);
    }
  }

  /** Warm ascending coastal harp arpeggio for Bountiful Catch (Year of Plenty). */
  private playBountifulHarp(ctx: AudioContext, now: number, vol: number): void {
    const arpeggio = [392.0, 493.88, 587.33, 783.99, 987.77];
    for (let i = 0; i < arpeggio.length; i += 1) {
      this.playTone(ctx, now + i * 0.052, arpeggio[i]!, arpeggio[i]!, 'triangle', 0.13 * vol, 0.006, 0.42);
    }
  }

  /** Commanding harbor exchange bell + deep resonance for Harbor Monopoly. */
  private playMonopolyBell(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 220.0, 220.0, 'sine', 0.2 * vol, 0.01, 0.95);
    this.playTone(ctx, now, 440.0, 440.0, 'sine', 0.14 * vol, 0.01, 0.8);
    this.playTone(ctx, now, 880.0, 880.0, 'triangle', 0.08 * vol, 0.008, 0.55);
    this.playTone(ctx, now + 0.14, 659.25, 659.25, 'sine', 0.12 * vol, 0.01, 0.72);
  }

  /** Longest Trade Route / Largest Watch brass & bell award fanfare. */
  private playAwardFanfare(ctx: AudioContext, now: number, vol: number): void {
    const notes = [
      { t: 0.0, f: 440.0, d: 0.22 },
      { t: 0.09, f: 554.37, d: 0.24 },
      { t: 0.18, f: 659.25, d: 0.28 },
      { t: 0.28, f: 880.0, d: 0.65 },
    ];
    for (const n of notes) {
      this.playTone(ctx, now + n.t, n.f, n.f, 'sawtooth', 0.09 * vol, 0.018, n.d, 1650);
      this.playTone(ctx, now + n.t, n.f, n.f, 'sine', 0.09 * vol, 0.012, n.d + 0.12);
    }
  }

  /** Grand 19th-century harbor victory celebration brass & ship's bell chord. */
  private playVictoryHarborFanfare(ctx: AudioContext, now: number, vol: number): void {
    const melody = [
      { t: 0.0, f: 523.25, d: 0.22 },
      { t: 0.11, f: 659.25, d: 0.22 },
      { t: 0.22, f: 783.99, d: 0.25 },
      { t: 0.34, f: 1046.5, d: 1.1 },
    ];
    for (const n of melody) {
      this.playTone(ctx, now + n.t, n.f, n.f, 'sawtooth', 0.09 * vol, 0.02, n.d, 1800);
      this.playTone(ctx, now + n.t, n.f, n.f, 'sine', 0.11 * vol, 0.015, n.d + 0.15);
    }
    // Supporting warm C-major harbor bell chord
    this.playTone(ctx, now + 0.34, 261.63, 261.63, 'sine', 0.15 * vol, 0.03, 1.2);
    this.playTone(ctx, now + 0.34, 659.25, 659.25, 'sine', 0.1 * vol, 0.03, 1.15);
    this.playTone(ctx, now + 0.34, 783.99, 783.99, 'sine', 0.1 * vol, 0.03, 1.15);
  }

  /** Soft brass ship's bell chime for "[Your Turn]" handoff. */
  private playTurnReady(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 659.25, 659.25, 'sine', 0.13 * vol, 0.012, 0.55);
    this.playTone(ctx, now + 0.1, 987.77, 987.77, 'sine', 0.11 * vol, 0.012, 0.65);
    this.playTone(ctx, now + 0.1, 1975.53, 1975.53, 'sine', 0.03 * vol, 0.008, 0.35);
  }

  /** Subtle resonant wooden compass tap on collaborative board ping. */
  private playMapPing(ctx: AudioContext, now: number, vol: number): void {
    this.playTone(ctx, now, 620, 290, 'triangle', 0.16 * vol, 0.004, 0.048);
    this.playTone(ctx, now + 0.042, 760, 420, 'triangle', 0.09 * vol, 0.004, 0.038);
  }

  dispose(): void {
    this.doc?.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.doc?.removeEventListener('pointerdown', this.onFirstUserGesture);
    this.doc?.removeEventListener('keydown', this.onFirstUserGesture);
    if (this.ctx) {
      if (typeof this.ctx.close === 'function') {
        void this.ctx.close().catch(() => {});
      }
      this.ctx = null;
    }
    this.noiseBuffer = null;
  }
}
