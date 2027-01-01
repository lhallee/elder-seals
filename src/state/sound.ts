/**
 * Zero-asset procedural Web Audio API sound synthesizer for Elder Seals.
 *
 * Synthesizes subtle 1920s tabletop & Lovecraftian cues (parchment card flick,
 * wooden sanity die clatter, muffled eldritch gong, resonant gate-seal chime,
 * tactile wooden pawn move click) with persistent Mute toggle and lazy
 * AudioContext unlock. Safely no-ops in headless/Node environments.
 */

import type { StorageLike } from '../auth/wardGate';
import type { ResolutionEvent } from '../engine/types';
import { safeStorageSetItem } from '../net/storage';

export type SoundEffectId =
  | 'card_flick'
  | 'sanity_die'
  | 'eldritch_gong'
  | 'gate_seal'
  | 'move_click'
  | 'cultist_spawn'
  | 'insanity_sting'
  | 'defeat_toll'
  | 'ward_unlock'
  | 'map_ping'
  | 'turn_ready';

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

export function mapEventToSoundEffect(event: ResolutionEvent): SoundEffectId | null {
  switch (event.kind) {
    case 'gate_sealed':
    case 'game_won':
      return 'gate_seal';
    case 'game_lost':
      return 'defeat_toll';
    case 'old_one_awakened':
    case 'dread_rising_triggered':
    case 'rite_of_awakening':
      return 'eldritch_gong';
    case 'sanity_die_rolled':
      return 'sanity_die';
    case 'investigator_insane':
      return 'insanity_sting';
    case 'cards_drawn':
    case 'card_traded':
    case 'card_discarded':
    case 'summoning_card_revealed':
    case 'summoning_discard_reshuffled':
    case 'relic_played':
    case 'relic_gained':
      return 'card_flick';
    case 'cultist_placed':
    case 'shoggoth_placed':
    case 'shoggoth_moved':
      return 'cultist_spawn';
    case 'investigator_moved':
    case 'cultist_defeated':
    case 'shoggoth_defeated':
    case 'cultist_moved':
    case 'investigator_cured':
    case 'old_one_canceled':
    case 'ward_blocked_spawn':
      return 'move_click';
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

  private getNoiseBuffer(ctx: AudioContext): AudioBuffer {
    if (this.noiseBuffer && this.noiseBuffer.sampleRate === ctx.sampleRate) {
      return this.noiseBuffer;
    }
    const length = Math.floor(ctx.sampleRate * 0.5);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i += 1) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buffer;
    return buffer;
  }

  play(effect: SoundEffectId): boolean {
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
          this.playSanityDie(ctx, now, gainScale);
          break;
        case 'eldritch_gong':
          this.playEldritchGong(ctx, now, gainScale);
          this.vibrate([35, 45, 35]);
          break;
        case 'gate_seal':
          this.playGateSeal(ctx, now, gainScale);
          break;
        case 'move_click':
          this.playMoveClick(ctx, now, gainScale);
          break;
        case 'cultist_spawn':
          this.playCultistSpawn(ctx, now, gainScale);
          break;
        case 'insanity_sting':
          this.playInsanitySting(ctx, now, gainScale);
          break;
        case 'defeat_toll':
          this.playDefeatToll(ctx, now, gainScale);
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
    return cue ? this.play(cue) : false;
  }

  private playCardFlick(ctx: AudioContext, now: number, vol: number): void {
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1600, now);
    filter.frequency.exponentialRampToValueAtTime(750, now + 0.085);
    filter.Q.value = 1.8;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.24 * vol, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    this.scheduleDisconnect(src, filter, gain);
    src.start(now);
    src.stop(now + 0.11);
  }

  private playSanityDie(ctx: AudioContext, now: number, vol: number): void {
    const taps = [
      { offset: 0, freq: 520, amp: 0.22 },
      { offset: 0.065, freq: 640, amp: 0.18 },
      { offset: 0.145, freq: 470, amp: 0.15 },
      { offset: 0.23, freq: 580, amp: 0.11 },
    ];
    for (const tap of taps) {
      const t = now + tap.offset;
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(tap.freq, t);
      osc.frequency.exponentialRampToValueAtTime(tap.freq * 0.45, t + 0.042);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(tap.amp * vol, t + 0.005);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.048);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(t);
      osc.stop(t + 0.055);
    }
  }

  private playEldritchGong(ctx: AudioContext, now: number, vol: number): void {
    const partials = [
      { freq: 65.4, type: 'sine' as const, amp: 0.34, decay: 1.65 },
      { freq: 98.0, type: 'triangle' as const, amp: 0.16, decay: 1.35 },
      { freq: 141.5, type: 'sine' as const, amp: 0.11, decay: 1.15 },
      { freq: 207.2, type: 'sine' as const, amp: 0.06, decay: 0.9 },
    ];
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(420, now);
    filter.frequency.exponentialRampToValueAtTime(140, now + 1.5);
    filter.connect(ctx.destination);

    for (let idx = 0; idx < partials.length; idx += 1) {
      const p = partials[idx]!;
      const osc = ctx.createOscillator();
      osc.type = p.type;
      osc.frequency.setValueAtTime(p.freq, now);
      osc.frequency.linearRampToValueAtTime(p.freq * 0.96, now + p.decay);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(p.amp * vol, now + 0.05);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + p.decay);

      osc.connect(gain);
      gain.connect(filter);
      if (idx === 0) {
        this.scheduleDisconnect(osc, gain, filter);
      } else {
        this.scheduleDisconnect(osc, gain);
      }
      osc.start(now);
      osc.stop(now + p.decay + 0.05);
    }
  }

  private playGateSeal(ctx: AudioContext, now: number, vol: number): void {
    const notes = [
      { freq: 392.0, offset: 0, amp: 0.18, decay: 1.0 },
      { freq: 587.33, offset: 0.09, amp: 0.16, decay: 1.05 },
      { freq: 783.99, offset: 0.18, amp: 0.14, decay: 1.2 },
    ];
    for (const note of notes) {
      const t = now + note.offset;
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(note.freq, t);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(note.amp * vol, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + note.decay);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(t);
      osc.stop(t + note.decay + 0.04);
    }
  }

  private playMoveClick(ctx: AudioContext, now: number, vol: number): void {
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(380, now);
    osc.frequency.exponentialRampToValueAtTime(130, now + 0.036);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.2 * vol, now + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.042);

    osc.connect(gain);
    gain.connect(ctx.destination);
    this.scheduleDisconnect(osc, gain);
    osc.start(now);
    osc.stop(now + 0.048);
  }

  private playCultistSpawn(ctx: AudioContext, now: number, vol: number): void {
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(145, now);
    osc.frequency.exponentialRampToValueAtTime(72, now + 0.16);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.22 * vol, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);

    osc.connect(gain);
    gain.connect(ctx.destination);
    this.scheduleDisconnect(osc, gain);
    osc.start(now);
    osc.stop(now + 0.2);
  }

  private playInsanitySting(ctx: AudioContext, now: number, vol: number): void {
    const freqs = [293.66, 415.3]; // D4 + Ab4 tritone
    for (const freq of freqs) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.linearRampToValueAtTime(freq * 0.97, now + 0.65);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.14 * vol, now + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.7);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(now);
      osc.stop(now + 0.74);
    }
  }

  private playDefeatToll(ctx: AudioContext, now: number, vol: number): void {
    const freqs = [55.0, 82.41, 116.54];
    for (const freq of freqs) {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.linearRampToValueAtTime(freq * 0.94, now + 1.8);

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(260, now);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.12 * vol, now + 0.14);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.9);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, filter, gain);
      osc.start(now);
      osc.stop(now + 1.95);
    }
  }

  private playWardUnlock(ctx: AudioContext, now: number, vol: number): void {
    this.playMoveClick(ctx, now, vol);
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(329.63, now + 0.05);
    osc.frequency.setValueAtTime(493.88, now + 0.14);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now + 0.05);
    gain.gain.linearRampToValueAtTime(0.15 * vol, now + 0.07);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.55);

    osc.connect(gain);
    gain.connect(ctx.destination);
    this.scheduleDisconnect(osc, gain);
    osc.start(now + 0.05);
    osc.stop(now + 0.6);
  }

  private playMapPing(ctx: AudioContext, now: number, vol: number): void {
    // Subtle resonant wooden compass-tap on collaborative map ping
    const taps = [
      { offset: 0, freq: 620, endFreq: 290, amp: 0.16, dur: 0.048 },
      { offset: 0.042, freq: 760, endFreq: 420, amp: 0.09, dur: 0.036 },
    ];
    for (const tap of taps) {
      const t = now + tap.offset;
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(tap.freq, t);
      osc.frequency.exponentialRampToValueAtTime(tap.endFreq, t + tap.dur);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(tap.amp * vol, t + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + tap.dur + 0.01);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(t);
      osc.stop(t + tap.dur + 0.02);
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
      const t = now + tone.offset;
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(tone.freq, t);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(tone.amp * vol, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + tone.decay);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.scheduleDisconnect(osc, gain);
      osc.start(t);
      osc.stop(t + tone.decay + 0.04);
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
