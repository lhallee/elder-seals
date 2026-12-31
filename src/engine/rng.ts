/**
 * Deterministic, JSON-serializable Mulberry32 PRNG utilities for Elder Seals.
 *
 * Every function is pure and returns both the sampled result and the updated
 * 32-bit unsigned `rngState` so replays from `(seed, actionLog)` are bit-identical.
 */

import { SANITY_DIE_FACES_6 } from './catalog';
import type { SanityDieFace } from './types';

const UINT32_RANGE = 0x100000000;

/**
 * Coerce any finite numeric seed into a well-mixed unsigned 32-bit initial state.
 */
export function normalizeSeed(seed: number): number {
  if (!Number.isFinite(seed)) {
    throw new Error(`PRNG seed must be a finite number, received: ${String(seed)}`);
  }
  let x = (Math.trunc(seed) >>> 0);
  // One SplitMix32 avalanche step so adjacent small seeds (0, 1, 2) diverge immediately.
  x = (x + 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

/**
 * Advance Mulberry32 by one step and return a uniform unsigned 32-bit integer.
 */
export function nextUint32(rngState: number): { readonly rngState: number; readonly value: number } {
  const nextState = ((rngState >>> 0) + 0x6d2b79f5) >>> 0;
  let t = Math.imul(nextState ^ (nextState >>> 15), 1 | nextState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  const value = (t ^ (t >>> 14)) >>> 0;
  return { rngState: nextState, value };
}

/**
 * Sample an unbiased integer uniformly from `[0, maxExclusive)`.
 */
export function nextInt(
  rngState: number,
  maxExclusive: number,
): { readonly rngState: number; readonly value: number } {
  if (!Number.isInteger(maxExclusive) || maxExclusive <= 0 || maxExclusive > UINT32_RANGE) {
    throw new Error(`nextInt requires an integer maxExclusive in [1, 2^32], received: ${String(maxExclusive)}`);
  }
  if (maxExclusive === 1) {
    return { rngState: rngState >>> 0, value: 0 };
  }
  const limit = Math.floor(UINT32_RANGE / maxExclusive) * maxExclusive;
  let state = rngState >>> 0;
  while (true) {
    const step = nextUint32(state);
    state = step.rngState;
    if (step.value < limit) {
      return { rngState: state, value: step.value % maxExclusive };
    }
  }
}

/**
 * Return a deterministically shuffled copy of `items` using Fisher-Yates.
 */
export function shuffle<T>(
  items: readonly T[],
  rngState: number,
): { readonly items: readonly T[]; readonly rngState: number } {
  const copy = [...items];
  let state = rngState >>> 0;
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const draw = nextInt(state, i + 1);
    state = draw.rngState;
    const j = draw.value;
    const tmp = copy[i]!;
    copy[i] = copy[j]!;
    copy[j] = tmp;
  }
  return { items: copy, rngState: state };
}

/**
 * Roll the official 6-sided Sanity Die (2 Steady, 2 Fractured, 1 Shattered, 1 Ambush).
 */
export function rollSanityDie(
  rngState: number,
): { readonly face: SanityDieFace; readonly rngState: number } {
  const draw = nextInt(rngState, SANITY_DIE_FACES_6.length);
  const face = SANITY_DIE_FACES_6[draw.value]!;
  return { face, rngState: draw.rngState };
}
