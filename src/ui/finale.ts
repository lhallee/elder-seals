/** When the closing cinema plays. The cinema itself is heavy with artwork, so it is fetched on its own. */
import { useEffect, useRef, useState } from 'react';
import type { GameOutcome, LossReason } from '../engine/types';

export type CinemaKind = 'defeat' | 'victory';

export const LOSS_TITLE: Readonly<Record<LossReason, string>> = {
  cthulhu_awakened: 'The Sleeper Wakes',
  no_cultists_in_supply: 'The Coast Belongs to the Cult',
  no_shoggoths_in_supply: 'The Tide Comes Up Alive',
  player_deck_exhausted: 'The Trail Goes Cold',
  all_investigators_insane: 'No Sane Hand Remains',
};

/** A cinema asked for by name, for looking over. */
export interface CinemaPreview {
  readonly kind: CinemaKind;
  /** Holds the picture still at `atMs`, or at its fullest when that is null. */
  readonly frozen: boolean;
  readonly atMs: number | null;
}

/** Runs whose ending has been shown on this page. Coming back to the same table does not show it again. */
const shown = new Set<string>();

export interface FinaleOptions {
  /** Names this run among all those played on this page. */
  readonly runKey: string;
  readonly outcome: GameOutcome;
  /** The last event has been told, and the ending may follow. */
  readonly ended: boolean;
  /** Fun Animations are on. */
  readonly enabled: boolean;
  readonly preview: CinemaPreview | null;
}

export interface Finale {
  /** Set while the cinema is on the screen. */
  readonly playing: { readonly kind: CinemaKind; readonly subtitle: string | null; readonly frozen: boolean; readonly atMs: number | null; readonly take: number } | null;
  /** The epilogue may stand, whether the cinema is over or still fading out above it. */
  readonly settled: boolean;
  /** The cinema's last moments, in which the epilogue takes its place beneath. */
  readonly settle: () => void;
  readonly finish: () => void;
  readonly replay: () => void;
}

type Act = 'waiting' | 'playing' | 'settling' | 'done';

export function useFinale({ runKey, outcome, ended, enabled, preview }: FinaleOptions): Finale {
  const [act, setAct] = useState<Act>(preview ? 'playing' : 'waiting');
  const asked = useRef(preview);
  const [take, setTake] = useState(0);
  // Settled in the same pass the last event ends, so the epilogue never shows for a frame ahead of the cinema.
  const now: Act = act !== 'waiting' || !ended ? act : enabled && !shown.has(runKey) ? 'playing' : 'done';
  useEffect(() => {
    if (now !== act) setAct(now);
    if (now !== 'waiting' && ended) shown.add(runKey);
  }, [now, act, ended, runKey]);
  // An ending taken back, or a new expedition at the same table, waits for its own.
  useEffect(() => {
    if (ended || asked.current !== null) return;
    setAct('waiting');
    shown.delete(runKey);
  }, [ended, runKey]);

  const kind: CinemaKind = asked.current?.kind ?? (outcome.status === 'won' ? 'victory' : 'defeat');
  const finish = () => { asked.current = null; setAct(ended ? 'done' : 'waiting'); };
  return {
    playing: now === 'playing' || now === 'settling' ? { kind, subtitle: outcome.status === 'lost' ? LOSS_TITLE[outcome.reason] : null, frozen: asked.current?.frozen ?? false, atMs: asked.current?.atMs ?? null, take } : null,
    settled: now === 'settling' || now === 'done',
    settle: () => setAct((a) => (a === 'playing' ? 'settling' : a)),
    finish,
    replay: () => { asked.current = null; setTake((n) => n + 1); setAct('playing'); },
  };
}
