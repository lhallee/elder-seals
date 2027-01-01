/**
 * Zero-asset 1920s Maine Lovecraftian procedural Web Audio API sound synthesizer
 * for Elder Seals.
 *
 * Synthesizes distinct, atmospheric tabletop & coastal horror cues — maritime
 * foghorns, kettle-drum booms, wooden sanity die clatters with outcome-specific
 * tails, harpoon/shoggoth impacts, 1920s bus/ferry whistles, eldritch portal
 * sweeps, arcane brass shimmers, granite seals, lighthouse bells, and victory /
 * defeat cinema scores — with persistent Mute/Volume/Haptics controls, strict
 * user-gesture gating, background-tab suspension, and full node cleanup.
 * Safely no-ops in headless/Node environments.
 */

import type { StorageLike } from '../auth/wardGate';
import type { ResolutionEvent, SanityDieFace } from '../engine/types';
import { safeStorageSetItem } from '../net/storage';

export type SoundEffectId =
  | 'card_flick'
  | 'sanity_die'
  | 'cultist_slash'
  | 'shoggoth_slay'
  | 'shoggoth_move'
  | 'bus_whistle'
  | 'gate_traverse'
  | 'relic_arcane'
  | 'relic_gained'
  | 'sanity_cured'
  | 'ward_chime'
  | 'old_one_roar'
  | 'eldritch_gong'
  | 'gate_seal'
  | 'victory_fanfare'
  | 'defeat_cinema'
  | 'defeat_toll'
  | 'move_click'
  | 'cultist_spawn'
  | 'insanity_sting'
  | 'ward_unlock'
  | 'map_ping'
  | 'turn_ready';

export interface SoundPlayOptions {
  readonly sanityDieRoll?: SanityDieFace;
}

export const SOUND_MUTED_KEY = 'elder_seals.sound_muted.v1';
export const SOUND_VOLUME_KEY = 'elder_seals.sound_volume.v1';
export const SOUND_HAPTICS_KEY = 'elder_seals.haptics.v1';

export interface SoundVisibilityDocumentLike {
  readonly visibilityState: string;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export interface SoundEngineOptions {
  readonly storage?: StorageLike | null;
  readonly defaultMuted?: boolean;
  readonly defaultVolume?: number;
  readonly defaultHaptics?: boolean;
  readonly document?: SoundVisibilityDocumentLike | null;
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

function classifyInvestigatorMoveSound(event: ResolutionEvent): SoundEffectId {
  const method = (event as { readonly method?: string }).method;
  if (method === 'bus' || method === 'take_bus' || method === 'correspondent_bus_hop') {
    return 'bus_whistle';
  }
  if (method === 'gate' || method === 'use_gate' || method === 'teleport') {
    return 'gate_traverse';
  }
  if (
    /\b(rides?\s+bus|hops?\s+bus|bus\s+stop)\b/i.test(event.title) ||
    /\b(rides?\s+bus|bus\s+stop)\b/i.test(event.narrative)
  ) {
    return 'bus_whistle';
  }
  if (
    event.affectedRelic === 'silver_harbor_key' ||
    /\b(traverses?\s+gate|teleports?)\b/i.test(event.title) ||
    /\bthrough\s+the\s+open\s+threshold\b/i.test(event.narrative)
  ) {
    return 'gate_traverse';
  }
  return 'move_click';
}

export function mapEventToSoundEffect(event: ResolutionEvent): SoundEffectId | null {
  switch (event.kind) {
    case 'cultist_defeated':
      return 'cultist_slash';
    case 'shoggoth_defeated':
      return 'shoggoth_slay';
    case 'shoggoth_moved':
    case 'shoggoth_placed':
      return 'shoggoth_move';
    case 'investigator_moved':
      return classifyInvestigatorMoveSound(event);
    case 'relic_played':
      return 'relic_arcane';
    case 'relic_gained':
      return 'relic_gained';
    case 'investigator_cured':
      return 'sanity_cured';
    case 'ward_blocked_spawn':
    case 'old_one_canceled':
      return 'ward_chime';
    case 'sanity_die_rolled':
      return 'sanity_die';
    case 'old_one_awakened':
    case 'dread_rising_triggered':
    case 'rite_of_awakening':
      return 'old_one_roar';
    case 'gate_sealed':
      return 'gate_seal';
    case 'game_won':
      return 'victory_fanfare';
    case 'game_lost':
      return 'defeat_cinema';
    case 'investigator_insane':
      return 'insanity_sting';
    case 'cultist_placed':
      return 'cultist_spawn';
    case 'cultist_moved':
      return 'move_click';
    case 'cards_drawn':
    case 'card_traded':
    case 'card_discarded':
    case 'summoning_card_revealed':
    case 'summoning_discard_reshuffled':
      return 'card_flick';
    default:
      return null;
  }
}

export class SoundEngine {
  private readonly storage: StorageLike | null;
  private readonly doc: SoundVisibilityDocumentLike | null;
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

  constructor(options: SoundEngineOptions = {}) {
    this.storage = options.storage !== undefined ? options.storage : getDefaultStorage();
    this.doc =
      options.document !== undefined
        ? options.document
        : typeof document !== 'undefined'
          ? (document as unknown as SoundVisibilityDocumentLike)
          : null;
    this.muted = this.readMuted(options.defaultMuted ?? false);
    this.volume = this.readVolume(options.defaultVolume ?? 0.45);
    this.hapticsEnabled = this.readHaptics(options.defaultHaptics ?? true);
    this.doc?.addEventListener('visibilitychange', this.onVisibilityChange);
    this.doc?.addEventListener('pointerdown', this.onFirstUserGesture);
    this.doc?.addEventListener('keydown', this.onFirstUserGesture);
  }

  private readHaptics(fallback: boolean): boolean {
    if (!this.storage) return fallback;
    try {
      const raw = this.storage.getItem(SOUND_HAPTICS_KEY);
      if (raw === 'true') return true;
      if (raw === 'false') return false;
      return fallback;
    } catch {
      return fallback;
    }
  }

  private readMuted(fallback: boolean): boolean {
    if (!this.storage) return fallback;
    try {
      const raw = this.storage.getItem(SOUND_MUTED_KEY);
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
      const raw = this.storage.getItem(SOUND_VOLUME_KEY);
      if (raw !== null) {
        const parsed = Number.parseFloat(raw);
        if (Number.isFinite(parsed)) {
          return clampVolume(parsed);
        }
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
    safeStorageSetItem(this.storage, SOUND_MUTED_KEY, String(muted));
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
    safeStorageSetItem(this.storage, SOUND_VOLUME_KEY, String(this.volume));
  }

  isHapticsEnabled(): boolean {
    return this.hapticsEnabled;
  }

  setHapticsEnabled(enabled: boolean): void {
    this.hapticsEnabled = enabled;
    safeStorageSetItem(this.storage, SOUND_HAPTICS_KEY, String(enabled));
  }

  vibrate(pattern: number | readonly number[] = [18, 30, 18]): boolean {
    if (this.muted || !this.hapticsEnabled) {
      return false;
    }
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
      // Ignore unsupported or blocked haptics errors.
    }
    return false;
  }

  private ensureContext(): AudioContext | null {
    if (this.ctx) {
      if (this.ctx.state === 'suspended' && typeof this.ctx.resume === 'function') {
        void this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }
    const Ctor = getAudioContextConstructor();
    if (!Ctor) {
      return null;
    }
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

  private scheduleDisconnect(
    source: AudioScheduledSourceNode,
    ...nodes: AudioNode[]
  ): void {
    source.onended = () => {
      try {
        source.disconnect();
      } catch {
        // Ignore already-disconnected nodes.
      }
      for (const node of nodes) {
        try {
          node.disconnect();
        } catch {
          // Ignore already-disconnected nodes.
        }
      }
    };
  }

  private getNoiseBuffer(ctx: AudioContext): AudioBuffer | null {
    if (
      typeof ctx.createBuffer !== 'function' ||
      typeof ctx.createBufferSource !== 'function'
    ) {
      return null;
    }
    if (this.noiseBuffer && this.noiseBuffer.sampleRate === ctx.sampleRate) {
      return this.noiseBuffer;
    }
    const length = Math.floor(ctx.sampleRate * 2.5);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    // Warm pink-tinted noise for richer surf, steam, and stone textures
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    for (let i = 0; i < length; i += 1) {
      const white = Math.random() * 2 - 1;
      b0 = 0.997 * b0 + white * 0.029;
      b1 = 0.985 * b1 + white * 0.032;
      b2 = 0.95 * b2 + white * 0.048;
      data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + white * 0.32) * 1.15));
    }
    this.noiseBuffer = buffer;
    return buffer;
  }

  private playFilteredNoise(
    ctx: AudioContext,
    startTime: number,
    duration: number,
    peakGain: number,
    filterType: BiquadFilterType,
    freqStart: number,
    freqEnd: number,
    q = 1.2,
    attack = 0.015,
  ): void {
    const buffer = this.getNoiseBuffer(ctx);
    if (!buffer) return;
    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(Math.max(0.0002, peakGain), startTime + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    if (typeof ctx.createBiquadFilter === 'function') {
      const filter = ctx.createBiquadFilter();
      filter.type = filterType;
      filter.frequency.setValueAtTime(freqStart, startTime);
      filter.frequency.exponentialRampToValueAtTime(
        Math.max(20, freqEnd),
        startTime + duration,
      );
      if (filter.Q) {
        filter.Q.value = q;
      }
      src.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(src, filter, gain);
    } else {
      src.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(src, gain);
    }

    src.start(startTime);
    src.stop(startTime + duration + 0.03);
  }

  private playTone(
    ctx: AudioContext,
    opts: {
      readonly type: OscillatorType;
      readonly start: number;
      readonly duration: number;
      readonly freqStart: number;
      readonly freqEnd?: number;
      readonly ramp?: 'exp' | 'linear';
      readonly attack?: number;
      readonly peakGain: number;
      readonly lowpassHz?: number;
      readonly lowpassEndHz?: number;
      readonly bandpassHz?: number;
      readonly q?: number;
    },
  ): void {
    const osc = ctx.createOscillator();
    osc.type = opts.type;
    osc.frequency.setValueAtTime(opts.freqStart, opts.start);
    if (opts.freqEnd !== undefined && opts.freqEnd !== opts.freqStart) {
      if (opts.ramp === 'linear') {
        osc.frequency.linearRampToValueAtTime(opts.freqEnd, opts.start + opts.duration);
      } else {
        osc.frequency.exponentialRampToValueAtTime(
          Math.max(15, opts.freqEnd),
          opts.start + opts.duration,
        );
      }
    }

    const attack = opts.attack ?? 0.012;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, opts.start);
    gain.gain.linearRampToValueAtTime(
      Math.max(0.0002, opts.peakGain),
      opts.start + Math.min(attack, opts.duration * 0.5),
    );
    gain.gain.exponentialRampToValueAtTime(0.0001, opts.start + opts.duration);

    if (
      (opts.lowpassHz !== undefined || opts.bandpassHz !== undefined) &&
      typeof ctx.createBiquadFilter === 'function'
    ) {
      const filter = ctx.createBiquadFilter();
      if (opts.bandpassHz !== undefined) {
        filter.type = 'bandpass';
        filter.frequency.setValueAtTime(opts.bandpassHz, opts.start);
      } else {
        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(opts.lowpassHz!, opts.start);
        if (opts.lowpassEndHz !== undefined) {
          filter.frequency.exponentialRampToValueAtTime(
            Math.max(30, opts.lowpassEndHz),
            opts.start + opts.duration,
          );
        }
      }
      if (opts.q !== undefined && filter.Q) {
        filter.Q.value = opts.q;
      }
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, filter, gain);
    } else {
      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
    }

    osc.start(opts.start);
    osc.stop(opts.start + opts.duration + 0.04);
  }

  play(effect: SoundEffectId, options: SoundPlayOptions = {}): boolean {
    if (this.muted || this.volume <= 0) {
      return false;
    }
    if (this.doc && this.doc.visibilityState === 'hidden') {
      return false;
    }
    const ctx = this.ensureContext();
    if (!ctx) {
      return false;
    }
    // Bail if AudioContext is still suspended (pre-gesture or backgrounded on iOS)
    // so oscillators never queue at t=0 and burst simultaneously on the next tap.
    if (ctx.state && ctx.state !== 'running') {
      return false;
    }

    const now = ctx.currentTime;
    const gainScale = this.volume;

    try {
      switch (effect) {
        case 'card_flick':
          this.playCardFlick(ctx, now, gainScale);
          break;
        case 'sanity_die':
          this.playSanityDie(ctx, now, gainScale, options.sanityDieRoll);
          break;
        case 'cultist_slash':
          this.playCultistSlash(ctx, now, gainScale);
          break;
        case 'shoggoth_slay':
          this.playShoggothSlay(ctx, now, gainScale);
          this.vibrate([28, 35, 45]);
          break;
        case 'shoggoth_move':
          this.playShoggothMove(ctx, now, gainScale);
          this.vibrate([24, 38, 24]);
          break;
        case 'bus_whistle':
          this.playBusWhistle(ctx, now, gainScale);
          break;
        case 'gate_traverse':
          this.playGateTraverse(ctx, now, gainScale);
          break;
        case 'relic_arcane':
          this.playRelicArcane(ctx, now, gainScale);
          break;
        case 'relic_gained':
          this.playRelicGained(ctx, now, gainScale);
          break;
        case 'sanity_cured':
          this.playSanityCured(ctx, now, gainScale);
          break;
        case 'ward_chime':
          this.playWardChime(ctx, now, gainScale);
          break;
        case 'old_one_roar':
        case 'eldritch_gong':
          this.playOldOneRoar(ctx, now, gainScale);
          this.vibrate([40, 45, 40]);
          break;
        case 'gate_seal':
          this.playGateSeal(ctx, now, gainScale);
          this.vibrate([24, 30, 24]);
          break;
        case 'victory_fanfare':
          this.playVictoryFanfare(ctx, now, gainScale);
          this.vibrate([20, 40, 20, 40, 50]);
          break;
        case 'defeat_cinema':
        case 'defeat_toll':
          this.playDefeatCinema(ctx, now, gainScale);
          this.vibrate([60, 50, 80]);
          break;
        case 'move_click':
          this.playMoveClick(ctx, now, gainScale);
          break;
        case 'cultist_spawn':
          this.playCultistSpawn(ctx, now, gainScale);
          break;
        case 'insanity_sting':
          this.playInsanitySting(ctx, now, gainScale);
          this.vibrate([25, 40, 25]);
          break;
        case 'ward_unlock':
          this.playWardUnlock(ctx, now, gainScale);
          break;
        case 'map_ping':
          this.playMapPing(ctx, now, gainScale);
          break;
        case 'turn_ready':
          this.playTurnReady(ctx, now, gainScale);
          this.vibrate([18, 30, 18]);
          break;
      }
      return true;
    } catch {
      return false;
    }
  }

  playForEvent(event: ResolutionEvent): boolean {
    const cue = mapEventToSoundEffect(event);
    if (!cue) return false;
    return this.play(cue, { sanityDieRoll: event.sanityDieRoll });
  }

  // -------------------------------------------------------------------------
  // 1920s Maine Lovecraftian Procedural Voices
  // -------------------------------------------------------------------------

  private playCardFlick(ctx: AudioContext, now: number, vol: number): void {
    this.playFilteredNoise(ctx, now, 0.095, 0.24 * vol, 'bandpass', 1650, 720, 1.8, 0.01);
  }

  private playMoveClick(ctx: AudioContext, now: number, vol: number): void {
    // Tactile wooden pawn footstep knock (two-step subtle cadence, zero filter dependency)
    const steps = [
      { offset: 0, startHz: 390, endHz: 135, amp: 0.19, dur: 0.038 },
      { offset: 0.072, startHz: 340, endHz: 120, amp: 0.14, dur: 0.036 },
    ];
    for (const s of steps) {
      const t = now + s.offset;
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(s.startHz, t);
      osc.frequency.exponentialRampToValueAtTime(s.endHz, t + s.dur);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(s.amp * vol, t + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + s.dur + 0.006);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(t);
      osc.stop(t + s.dur + 0.012);
    }
  }

  private playCultistSlash(ctx: AudioContext, now: number, vol: number): void {
    // Crisp metallic slash whoosh + dark muffled impact thud + faint steel ring
    this.playFilteredNoise(ctx, now, 0.125, 0.28 * vol, 'bandpass', 3200, 780, 2.4, 0.008);
    this.playTone(ctx, {
      type: 'triangle',
      start: now + 0.025,
      duration: 0.14,
      freqStart: 175,
      freqEnd: 54,
      attack: 0.006,
      peakGain: 0.26 * vol,
    });
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.012,
      duration: 0.19,
      freqStart: 1380,
      freqEnd: 1120,
      attack: 0.005,
      peakGain: 0.075 * vol,
    });
  }

  private playShoggothSlay(ctx: AudioContext, now: number, vol: number): void {
    // 1. Heavy harpoon steel-and-flesh impact
    this.playFilteredNoise(ctx, now, 0.18, 0.3 * vol, 'bandpass', 1900, 320, 1.5, 0.006);
    this.playTone(ctx, {
      type: 'triangle',
      start: now,
      duration: 0.26,
      freqStart: 145,
      freqEnd: 36,
      attack: 0.008,
      peakGain: 0.34 * vol,
    });
    this.playTone(ctx, {
      type: 'sawtooth',
      start: now + 0.01,
      duration: 0.14,
      freqStart: 760,
      freqEnd: 290,
      attack: 0.005,
      peakGain: 0.1 * vol,
      lowpassHz: 1400,
    });

    // 2. Monstrous sub-bass dissolve
    this.playTone(ctx, {
      type: 'sawtooth',
      start: now + 0.08,
      duration: 0.68,
      freqStart: 86,
      freqEnd: 30,
      attack: 0.04,
      peakGain: 0.2 * vol,
      lowpassHz: 280,
      lowpassEndHz: 75,
    });
    this.playFilteredNoise(ctx, now + 0.11, 0.55, 0.16 * vol, 'lowpass', 560, 110, 1.8, 0.04);

    // 3. Bronze triumph chord (D4 - A4 - D5)
    const chord = [
      { freq: 293.66, offset: 0.24, amp: 0.14, dur: 0.95 },
      { freq: 440.0, offset: 0.31, amp: 0.13, dur: 1.0 },
      { freq: 587.33, offset: 0.38, amp: 0.12, dur: 1.1 },
    ];
    for (const note of chord) {
      this.playTone(ctx, {
        type: 'triangle',
        start: now + note.offset,
        duration: note.dur,
        freqStart: note.freq,
        attack: 0.025,
        peakGain: note.amp * vol,
        lowpassHz: 1650,
      });
    }
  }

  private playShoggothMove(ctx: AudioContext, now: number, vol: number): void {
    // Eerie slithering sub-bass groan + distant low foghorn pulse ("MOVE THAT SHOGGOTH!")
    this.playTone(ctx, {
      type: 'sawtooth',
      start: now,
      duration: 0.72,
      freqStart: 56,
      freqEnd: 41,
      ramp: 'linear',
      attack: 0.09,
      peakGain: 0.2 * vol,
      lowpassHz: 230,
      lowpassEndHz: 95,
    });
    this.playTone(ctx, {
      type: 'sawtooth',
      start: now + 0.02,
      duration: 0.7,
      freqStart: 58.6,
      freqEnd: 44.5,
      ramp: 'linear',
      attack: 0.1,
      peakGain: 0.16 * vol,
      lowpassHz: 210,
      lowpassEndHz: 90,
    });
    // Wet slither texture
    this.playFilteredNoise(ctx, now + 0.03, 0.56, 0.15 * vol, 'bandpass', 420, 160, 3.2, 0.08);
    // Low coastal foghorn warning pulse
    this.playTone(ctx, {
      type: 'triangle',
      start: now + 0.16,
      duration: 0.62,
      freqStart: 98.0,
      freqEnd: 94.5,
      ramp: 'linear',
      attack: 0.08,
      peakGain: 0.14 * vol,
      lowpassHz: 320,
    });
  }

  private playBusWhistle(ctx: AudioContext, now: number, vol: number): void {
    // Warm vintage 1920s Maine brass steam/ferry chime whistle (two short toots)
    const toots = [
      { offset: 0, dur: 0.16, amp: 1.0 },
      { offset: 0.21, dur: 0.26, amp: 0.92 },
    ];
    const partials = [
      { freq: 523.25, weight: 0.11 }, // C5
      { freq: 659.25, weight: 0.095 }, // E5
      { freq: 783.99, weight: 0.075 }, // G5
      { freq: 1046.5, weight: 0.032 }, // C6 brass air shimmer
    ];
    for (const toot of toots) {
      const t = now + toot.offset;
      this.playFilteredNoise(
        ctx,
        t,
        toot.dur,
        0.095 * toot.amp * vol,
        'bandpass',
        2100,
        1450,
        2.6,
        0.02,
      );
      for (const p of partials) {
        this.playTone(ctx, {
          type: 'triangle',
          start: t,
          duration: toot.dur,
          freqStart: p.freq * 0.975,
          freqEnd: p.freq,
          ramp: 'linear',
          attack: 0.025,
          peakGain: p.weight * toot.amp * vol,
          lowpassHz: 2200,
        });
      }
    }
  }

  private playGateTraverse(ctx: AudioContext, now: number, vol: number): void {
    // Swirling eldritch void portal sweep (contrary-motion tritone + filtered void rush)
    this.playFilteredNoise(ctx, now, 0.62, 0.2 * vol, 'bandpass', 260, 1450, 3.0, 0.16);
    this.playTone(ctx, {
      type: 'sine',
      start: now,
      duration: 0.66,
      freqStart: 220.0,
      freqEnd: 587.33,
      attack: 0.12,
      peakGain: 0.14 * vol,
    });
    this.playTone(ctx, {
      type: 'triangle',
      start: now + 0.04,
      duration: 0.64,
      freqStart: 311.13, // Eb4 tritone-tinged overtone
      freqEnd: 155.56,
      attack: 0.1,
      peakGain: 0.12 * vol,
      lowpassHz: 900,
    });
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.28,
      duration: 0.42,
      freqStart: 587.33,
      freqEnd: 293.66,
      attack: 0.04,
      peakGain: 0.09 * vol,
    });
  }

  private playRelicArcane(ctx: AudioContext, now: number, vol: number): void {
    // Resonant arcane brass & bell shimmer
    const shimmer = [
      { freq: 220.0, offset: 0, amp: 0.11, dur: 0.85, type: 'triangle' as const },
      { freq: 440.0, offset: 0.02, amp: 0.12, dur: 0.78, type: 'sine' as const },
      { freq: 659.25, offset: 0.06, amp: 0.11, dur: 0.82, type: 'sine' as const },
      { freq: 987.77, offset: 0.11, amp: 0.085, dur: 0.86, type: 'sine' as const },
      { freq: 1479.98, offset: 0.16, amp: 0.055, dur: 0.72, type: 'sine' as const },
    ];
    for (const s of shimmer) {
      this.playTone(ctx, {
        type: s.type,
        start: now + s.offset,
        duration: s.dur,
        freqStart: s.freq,
        freqEnd: s.freq * 1.006,
        ramp: 'linear',
        attack: 0.018,
        peakGain: s.amp * vol,
      });
    }
  }

  private playRelicGained(ctx: AudioContext, now: number, vol: number): void {
    // Warm nautical discovery chime (G4 - B4 - D5 - G5)
    const notes = [
      { freq: 392.0, offset: 0, amp: 0.13, dur: 0.55 },
      { freq: 493.88, offset: 0.075, amp: 0.13, dur: 0.6 },
      { freq: 587.33, offset: 0.15, amp: 0.13, dur: 0.68 },
      { freq: 783.99, offset: 0.225, amp: 0.12, dur: 0.85 },
    ];
    for (const n of notes) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + n.offset,
        duration: n.dur,
        freqStart: n.freq,
        attack: 0.014,
        peakGain: n.amp * vol,
      });
    }
  }

  private playSanityCured(ctx: AudioContext, now: number, vol: number): void {
    // Warm resolving Maine lighthouse sanctuary bell chord (D major 9)
    const chord = [
      { freq: 293.66, offset: 0, amp: 0.13, dur: 1.15 },
      { freq: 369.99, offset: 0.06, amp: 0.12, dur: 1.15 },
      { freq: 440.0, offset: 0.12, amp: 0.12, dur: 1.2 },
      { freq: 554.37, offset: 0.18, amp: 0.09, dur: 1.1 },
      { freq: 587.33, offset: 0.24, amp: 0.11, dur: 1.3 },
    ];
    for (const n of chord) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + n.offset,
        duration: n.dur,
        freqStart: n.freq,
        attack: 0.028,
        peakGain: n.amp * vol,
      });
    }
  }

  private playWardChime(ctx: AudioContext, now: number, vol: number): void {
    // Crisp granite shield thud + clear defensive ward bell ring
    this.playTone(ctx, {
      type: 'triangle',
      start: now,
      duration: 0.12,
      freqStart: 220,
      freqEnd: 96,
      attack: 0.005,
      peakGain: 0.22 * vol,
    });
    const bell = [
      { freq: 880.0, amp: 0.13, dur: 0.72 },
      { freq: 1318.51, amp: 0.09, dur: 0.62 },
      { freq: 1760.0, amp: 0.05, dur: 0.48 },
    ];
    for (const b of bell) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + 0.015,
        duration: b.dur,
        freqStart: b.freq,
        attack: 0.008,
        peakGain: b.amp * vol,
      });
    }
  }

  private playSanityDie(
    ctx: AudioContext,
    now: number,
    vol: number,
    face?: SanityDieFace,
  ): void {
    // Crisp 4-bounce wooden Sanity Die clatter
    const taps = [
      { offset: 0, freq: 540, amp: 0.23 },
      { offset: 0.062, freq: 660, amp: 0.19 },
      { offset: 0.135, freq: 480, amp: 0.16 },
      { offset: 0.21, freq: 590, amp: 0.13 },
    ];
    for (const tap of taps) {
      const t = now + tap.offset;
      this.playTone(ctx, {
        type: 'triangle',
        start: t,
        duration: 0.046,
        freqStart: tap.freq,
        freqEnd: tap.freq * 0.44,
        attack: 0.004,
        peakGain: tap.amp * vol,
      });
    }

    // Outcome-specific emotional tail once the die settles
    const tailStart = now + 0.275;
    if (face === 'blank') {
      // Gentle relief breath (C5 -> E5 soft resolution)
      this.playTone(ctx, {
        type: 'sine',
        start: tailStart,
        duration: 0.34,
        freqStart: 523.25,
        attack: 0.02,
        peakGain: 0.095 * vol,
      });
      this.playTone(ctx, {
        type: 'sine',
        start: tailStart + 0.075,
        duration: 0.42,
        freqStart: 659.25,
        attack: 0.02,
        peakGain: 0.09 * vol,
      });
    } else if (face === 'lose_1_sanity') {
      // Eerie minor sting
      this.playTone(ctx, {
        type: 'sine',
        start: tailStart,
        duration: 0.48,
        freqStart: 392.0,
        freqEnd: 369.99,
        ramp: 'linear',
        attack: 0.02,
        peakGain: 0.12 * vol,
      });
      this.playTone(ctx, {
        type: 'triangle',
        start: tailStart + 0.03,
        duration: 0.48,
        freqStart: 293.66,
        freqEnd: 277.18,
        ramp: 'linear',
        attack: 0.025,
        peakGain: 0.095 * vol,
        lowpassHz: 900,
      });
    } else if (face === 'lose_2_sanity') {
      // Heavier tritone dread sting + low thump
      this.playTone(ctx, {
        type: 'triangle',
        start: tailStart,
        duration: 0.28,
        freqStart: 110,
        freqEnd: 58,
        attack: 0.01,
        peakGain: 0.2 * vol,
      });
      this.playTone(ctx, {
        type: 'sine',
        start: tailStart + 0.015,
        duration: 0.65,
        freqStart: 293.66,
        freqEnd: 274.0,
        ramp: 'linear',
        attack: 0.02,
        peakGain: 0.13 * vol,
      });
      this.playTone(ctx, {
        type: 'sine',
        start: tailStart + 0.025,
        duration: 0.65,
        freqStart: 415.3,
        freqEnd: 386.0,
        ramp: 'linear',
        attack: 0.02,
        peakGain: 0.12 * vol,
      });
      this.vibrate([22, 35, 22]);
    } else if (face === 'spawn_2_cultists') {
      // Sharp urgent ambush double-pulse!
      for (const offset of [0, 0.13]) {
        const t = tailStart + offset;
        this.playFilteredNoise(ctx, t, 0.075, 0.2 * vol, 'bandpass', 1700, 620, 2.0, 0.005);
        this.playTone(ctx, {
          type: 'sawtooth',
          start: t,
          duration: 0.11,
          freqStart: 207.65,
          freqEnd: 174.61,
          attack: 0.006,
          peakGain: 0.16 * vol,
          lowpassHz: 750,
        });
        this.playTone(ctx, {
          type: 'triangle',
          start: t,
          duration: 0.11,
          freqStart: 293.66,
          freqEnd: 277.18,
          attack: 0.006,
          peakGain: 0.13 * vol,
        });
      }
      this.vibrate([28, 30, 28]);
    }
  }

  private playOldOneRoar(ctx: AudioContext, now: number, vol: number): void {
    // Ominous Maine coastal foghorn + deep kettle-drum boom + dissonant brass swell ("OH @#$%!")
    // 1. Kettle-drum sub-boom
    this.playTone(ctx, {
      type: 'sine',
      start: now,
      duration: 0.72,
      freqStart: 108,
      freqEnd: 38,
      attack: 0.01,
      peakGain: 0.34 * vol,
    });
    this.playFilteredNoise(ctx, now, 0.28, 0.22 * vol, 'lowpass', 380, 90, 1.0, 0.008);

    // 2. Detuned coastal foghorn pair (C2 + C#2 ominous beat)
    const foghorn = [
      { freq: 65.41, end: 62.5, amp: 0.24, decay: 1.75, type: 'sawtooth' as const },
      { freq: 69.3, end: 66.0, amp: 0.15, decay: 1.65, type: 'sawtooth' as const },
      { freq: 130.81, end: 125.0, amp: 0.14, decay: 1.5, type: 'triangle' as const },
    ];
    for (const f of foghorn) {
      this.playTone(ctx, {
        type: f.type,
        start: now + 0.03,
        duration: f.decay,
        freqStart: f.freq,
        freqEnd: f.end,
        ramp: 'linear',
        attack: 0.08,
        peakGain: f.amp * vol,
        lowpassHz: 360,
        lowpassEndHz: 120,
      });
    }

    // 3. Dissonant brass minor-9th swell (G3 + Ab3)
    this.playTone(ctx, {
      type: 'sawtooth',
      start: now + 0.12,
      duration: 1.35,
      freqStart: 196.0,
      freqEnd: 188.0,
      ramp: 'linear',
      attack: 0.16,
      peakGain: 0.095 * vol,
      lowpassHz: 520,
      lowpassEndHz: 180,
    });
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.14,
      duration: 1.3,
      freqStart: 207.65,
      freqEnd: 198.0,
      ramp: 'linear',
      attack: 0.18,
      peakGain: 0.085 * vol,
    });
  }

  private playGateSeal(ctx: AudioContext, now: number, vol: number): void {
    // Heavy granite lock slam + rich harmonic triad lock-in
    this.playFilteredNoise(ctx, now, 0.14, 0.24 * vol, 'lowpass', 620, 140, 1.4, 0.008);
    this.playTone(ctx, {
      type: 'triangle',
      start: now,
      duration: 0.22,
      freqStart: 145,
      freqEnd: 46,
      attack: 0.006,
      peakGain: 0.28 * vol,
    });

    const notes = [
      { freq: 392.0, offset: 0.07, amp: 0.16, decay: 1.05 },
      { freq: 493.88, offset: 0.14, amp: 0.14, decay: 1.1 },
      { freq: 587.33, offset: 0.21, amp: 0.15, decay: 1.15 },
      { freq: 783.99, offset: 0.28, amp: 0.13, decay: 1.3 },
    ];
    for (const note of notes) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + note.offset,
        duration: note.decay,
        freqStart: note.freq,
        attack: 0.02,
        peakGain: note.amp * vol,
      });
    }
  }

  private playVictoryFanfare(ctx: AudioContext, now: number, vol: number): void {
    // Uplifting 1920s Maine maritime brass & harbor bell fanfare ("THE FOUR THRESHOLDS HOLD!")
    // Warm bass foundation (D3 -> G3 -> D3)
    this.playTone(ctx, {
      type: 'triangle',
      start: now,
      duration: 1.8,
      freqStart: 146.83,
      attack: 0.06,
      peakGain: 0.16 * vol,
      lowpassHz: 600,
    });

    // Maritime horn melody (D4 - F#4 - A4 - D5)
    const melody = [
      { freq: 293.66, offset: 0, dur: 0.55, amp: 0.15 },
      { freq: 369.99, offset: 0.18, dur: 0.55, amp: 0.15 },
      { freq: 440.0, offset: 0.36, dur: 0.65, amp: 0.16 },
      { freq: 587.33, offset: 0.54, dur: 1.45, amp: 0.18 },
    ];
    for (const m of melody) {
      this.playTone(ctx, {
        type: 'sawtooth',
        start: now + m.offset,
        duration: m.dur,
        freqStart: m.freq,
        attack: 0.035,
        peakGain: m.amp * vol,
        lowpassHz: 1500,
        lowpassEndHz: 950,
      });
    }

    // Ship's bell celebratory shimmer on the crest
    const bells = [
      { freq: 880.0, offset: 0.54, dur: 1.35, amp: 0.11 },
      { freq: 1174.66, offset: 0.62, dur: 1.45, amp: 0.1 },
      { freq: 1760.0, offset: 0.7, dur: 1.1, amp: 0.045 },
    ];
    for (const b of bells) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + b.offset,
        duration: b.dur,
        freqStart: b.freq,
        attack: 0.015,
        peakGain: b.amp * vol,
      });
    }
  }

  private playDefeatCinema(ctx: AudioContext, now: number, vol: number): void {
    // Dramatic thunderous abyssal roar + crashing Maine Atlantic surf + deep funeral toll
    // 1. Crashing surf & storm swell
    this.playFilteredNoise(ctx, now, 2.15, 0.28 * vol, 'bandpass', 180, 620, 0.9, 0.35);
    this.playFilteredNoise(ctx, now + 0.45, 1.85, 0.22 * vol, 'lowpass', 520, 95, 1.1, 0.18);

    // 2. Abyssal sub-brass roar (E1 + A1 + Bb1 tritone/minor-2nd dread)
    const abyss = [
      { freq: 41.2, end: 36.7, amp: 0.22, dur: 2.15 },
      { freq: 55.0, end: 49.0, amp: 0.18, dur: 2.1 },
      { freq: 58.27, end: 52.0, amp: 0.14, dur: 2.0 },
    ];
    for (const a of abyss) {
      this.playTone(ctx, {
        type: 'sawtooth',
        start: now,
        duration: a.dur,
        freqStart: a.freq,
        freqEnd: a.end,
        ramp: 'linear',
        attack: 0.14,
        peakGain: a.amp * vol,
        lowpassHz: 250,
        lowpassEndHz: 85,
      });
    }

    // 3. Deep coastal lighthouse funeral bell toll
    const bell = [
      { freq: 110.0, offset: 0.18, amp: 0.17, dur: 2.2 },
      { freq: 164.81, offset: 0.18, amp: 0.1, dur: 1.9 },
      { freq: 233.08, offset: 0.2, amp: 0.08, dur: 1.65 }, // Bb3 eerie tritone partial
    ];
    for (const b of bell) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + b.offset,
        duration: b.dur,
        freqStart: b.freq,
        freqEnd: b.freq * 0.985,
        ramp: 'linear',
        attack: 0.025,
        peakGain: b.amp * vol,
      });
    }
  }

  private playCultistSpawn(ctx: AudioContext, now: number, vol: number): void {
    // Hooded wooden piece drop + subtle dark chant drop
    this.playTone(ctx, {
      type: 'triangle',
      start: now,
      duration: 0.18,
      freqStart: 155,
      freqEnd: 70,
      attack: 0.012,
      peakGain: 0.22 * vol,
    });
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.03,
      duration: 0.22,
      freqStart: 116.54,
      freqEnd: 98.0,
      ramp: 'linear',
      attack: 0.02,
      peakGain: 0.11 * vol,
    });
  }

  private playInsanitySting(ctx: AudioContext, now: number, vol: number): void {
    // Haunting dissonant tritone shatter + brittle air shiver
    this.playFilteredNoise(ctx, now, 0.34, 0.14 * vol, 'bandpass', 2400, 900, 3.2, 0.015);
    const freqs = [293.66, 415.3, 622.25]; // D4 + Ab4 + Eb5
    for (const freq of freqs) {
      this.playTone(ctx, {
        type: 'sine',
        start: now,
        duration: 0.72,
        freqStart: freq,
        freqEnd: freq * 0.965,
        ramp: 'linear',
        attack: 0.022,
        peakGain: 0.12 * vol,
      });
    }
  }

  private playWardUnlock(ctx: AudioContext, now: number, vol: number): void {
    this.playMoveClick(ctx, now, vol);
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.06,
      duration: 0.45,
      freqStart: 329.63,
      attack: 0.018,
      peakGain: 0.14 * vol,
    });
    this.playTone(ctx, {
      type: 'sine',
      start: now + 0.15,
      duration: 0.52,
      freqStart: 493.88,
      attack: 0.018,
      peakGain: 0.14 * vol,
    });
  }

  private playMapPing(ctx: AudioContext, now: number, vol: number): void {
    // Subtle resonant wooden compass-tap on collaborative map ping
    const taps = [
      { offset: 0, freq: 620, endFreq: 290, amp: 0.16, dur: 0.048 },
      { offset: 0.042, freq: 760, endFreq: 420, amp: 0.09, dur: 0.036 },
    ];
    for (const tap of taps) {
      this.playTone(ctx, {
        type: 'triangle',
        start: now + tap.offset,
        duration: tap.dur,
        freqStart: tap.freq,
        freqEnd: tap.endFreq,
        attack: 0.004,
        peakGain: tap.amp * vol,
      });
    }
  }

  private playTurnReady(ctx: AudioContext, now: number, vol: number): void {
    // Soft 1920s brass ship's bell / desk chime for online "[Your Turn]" handoff
    const tones = [
      { offset: 0, freq: 659.25, amp: 0.14, decay: 0.65 },
      { offset: 0.11, freq: 987.77, amp: 0.12, decay: 0.75 },
      { offset: 0.11, freq: 1975.53, amp: 0.035, decay: 0.45 },
    ];
    for (const tone of tones) {
      this.playTone(ctx, {
        type: 'sine',
        start: now + tone.offset,
        duration: tone.decay,
        freqStart: tone.freq,
        attack: 0.015,
        peakGain: tone.amp * vol,
      });
    }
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
