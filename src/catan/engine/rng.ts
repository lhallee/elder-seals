/**
 * Deterministic, JSON-serializable Mulberry32 PRNG utilities for Isles of Casco.
 *
 * Uses the exact SplitMix32 seed mixer and Mulberry32 rejection-sampled `nextInt`
 * algorithm shared with `src/engine/rng.ts` and the Numba RL simulator so replays
 * from `(seed, actionLog)` and TS <-> Python transitions are 100% bit-identical.
 */

const UINT32_RANGE = 0x100000000;

export type DieFace = 1 | 2 | 3 | 4 | 5 | 6;

/**
 * Coerce any finite numeric seed into a well-mixed unsigned 32-bit initial state.
 */
export function normalizeSeed(seed: number): number {
  if (!Number.isFinite(seed)) {
    throw new Error(`PRNG seed must be a finite number, received: ${String(seed)}`);
  }
  let x = Math.trunc(seed) >>> 0;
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
    throw new Error(
      `nextInt requires an integer maxExclusive in [1, 2^32], received: ${String(maxExclusive)}`,
    );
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
 * Roll a single fair 6-sided die in `{1, 2, 3, 4, 5, 6}`.
 */
export function rollDie6(rngState: number): { readonly value: DieFace; readonly rngState: number } {
  const draw = nextInt(rngState, 6);
  return { value: (draw.value + 1) as DieFace, rngState: draw.rngState };
}

/**
 * Roll two independent fair 6-sided dice (`2d6`) in deterministic order `(die1, die2)`.
 */
export function roll2d6(rngState: number): {
  readonly die1: DieFace;
  readonly die2: DieFace;
  readonly sum: number;
  readonly rngState: number;
} {
  const d1 = rollDie6(rngState);
  const d2 = rollDie6(d1.rngState);
  return {
    die1: d1.value,
    die2: d2.value,
    sum: d1.value + d2.value,
    rngState: d2.rngState,
  };
}
