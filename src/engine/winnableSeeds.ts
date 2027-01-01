/**
 * Two-layer "Winnable Deals Only" starting-deal selector for Elder Seals.
 *
 * Layer 1 (Proven-Winnable Seed Bank): selects deterministically from a curated
 *   bank of RL-verified seeds proven winnable by a 100% legal playthrough.
 * Layer 2 (Instant < 5ms Fair-Start Screener): when using custom investigator
 *   rosters or before a proven bank is populated for a bucket, deterministically
 *   screens candidate seeds via `createInitialState` to reject pathological
 *   dead-on-arrival setups while preserving 100% honest RNG once play begins.
 */

import { INVESTIGATORS, START_LOCATION_ID, TOWN_IDS } from './catalog';
import { createInitialState, pickRandomInvestigators } from './resolver';
import { normalizeSeed } from './rng';
import type {
  Difficulty,
  GameState,
  InvestigatorId,
  PlayerCount,
  SetupPlayerConfig,
  TownId,
} from './types';

export type WinnableSeedTuple = readonly [
  seed: number,
  roles: readonly InvestigatorId[],
  winningTurns: number,
];

export type PlayerCountBucketKey = `${PlayerCount}p`;

export type ProvenWinnableSeedBank = Readonly<
  Partial<
    Record<
      Difficulty,
      Readonly<Partial<Record<PlayerCountBucketKey, readonly WinnableSeedTuple[]>>>
    >
  >
>;

export interface DealFairnessReport {
  readonly fair: boolean;
  readonly reasons: readonly string[];
}

export interface PickWinnableSeedOptions {
  readonly difficulty: Difficulty;
  readonly playerCount: PlayerCount;
  readonly investigators?: readonly InvestigatorId[];
  readonly baseSeed: number;
  readonly provenSeeds?: ProvenWinnableSeedBank | null;
  readonly maxScreenAttempts?: number;
}

export interface PickedWinnableSeedResult {
  readonly seed: number;
  readonly source: 'proven_bank' | 'fair_screened' | 'fallback';
  readonly attempts: number;
  readonly rejectedReasons: readonly string[];
  readonly winningTurns?: number;
}

/**
 * Built-in proven-winnable seed bank (populated once RL seed generation exports
 * `winnable_seeds.json` or overridden via `loadProvenWinnableSeeds` / `provenSeeds`).
 */
export const DEFAULT_PROVEN_WINNABLE_SEEDS: ProvenWinnableSeedBank = {};

let cachedRemoteSeedBank: ProvenWinnableSeedBank | null = null;
let pendingSeedBankPromise: Promise<ProvenWinnableSeedBank | null> | null = null;

function resolveDefaultAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai`;
}

/**
 * Parse either the full JSON report from `rl/export/generate_winnable_seeds.py`
 * (`{ seeds: { standard: { "4p": [{ seed, roles, turns }] } } }`) or the compact
 * tuple map (`{ standard: { "4p": [[seed, roles, turns]] } }`).
 */
export function parseProvenWinnableSeedBank(raw: unknown): ProvenWinnableSeedBank {
  if (!raw || typeof raw !== 'object') {
    return {};
  }
  const root =
    'seeds' in raw && (raw as { seeds?: unknown }).seeds && typeof (raw as { seeds?: unknown }).seeds === 'object'
      ? ((raw as { seeds: Record<string, unknown> }).seeds)
      : (raw as Record<string, unknown>);

  const parsed: Partial<
    Record<Difficulty, Partial<Record<PlayerCountBucketKey, WinnableSeedTuple[]>>>
  > = {};

  for (const diff of ['introductory', 'standard', 'expert'] as const) {
    const diffObj = root[diff];
    if (!diffObj || typeof diffObj !== 'object') continue;
    const byPc: Partial<Record<PlayerCountBucketKey, WinnableSeedTuple[]>> = {};
    for (const pKey of ['2p', '3p', '4p'] as const) {
      const list = (diffObj as Record<string, unknown>)[pKey];
      if (!Array.isArray(list)) continue;
      const entries: WinnableSeedTuple[] = [];
      for (const item of list) {
        if (Array.isArray(item) && item.length >= 3) {
          const [seed, roles, turns] = item;
          if (
            typeof seed === 'number' &&
            Number.isFinite(seed) &&
            Array.isArray(roles) &&
            roles.every((r) => typeof r === 'string' && r in INVESTIGATORS) &&
            typeof turns === 'number'
          ) {
            entries.push([seed, roles as InvestigatorId[], turns]);
          }
        } else if (item && typeof item === 'object') {
          const rec = item as { seed?: unknown; roles?: unknown; turns?: unknown };
          if (
            typeof rec.seed === 'number' &&
            Number.isFinite(rec.seed) &&
            Array.isArray(rec.roles) &&
            rec.roles.every((r) => typeof r === 'string' && r in INVESTIGATORS) &&
            typeof rec.turns === 'number'
          ) {
            entries.push([rec.seed, rec.roles as InvestigatorId[], rec.turns]);
          }
        }
      }
      if (entries.length > 0) {
        byPc[pKey] = entries;
      }
    }
    if (Object.keys(byPc).length > 0) {
      parsed[diff] = byPc;
    }
  }
  return parsed;
}

export function getCachedProvenWinnableSeeds(): ProvenWinnableSeedBank | null {
  return cachedRemoteSeedBank;
}

export function clearProvenWinnableSeedsCache(): void {
  cachedRemoteSeedBank = null;
  pendingSeedBankPromise = null;
}

/**
 * Lazy-fetch `winnable_seeds.json` once from `public/ai/` and cache it in memory.
 * Returns `null` gracefully if not present (Layer 2 fair-start screening still runs).
 */
export async function loadProvenWinnableSeeds(
  baseUrl?: string,
  fetchFn: typeof fetch = globalThis.fetch,
): Promise<ProvenWinnableSeedBank | null> {
  if (cachedRemoteSeedBank !== null) {
    return cachedRemoteSeedBank;
  }
  if (pendingSeedBankPromise !== null) {
    return pendingSeedBankPromise;
  }
  if (typeof fetchFn !== 'function') {
    return null;
  }
  const cleanBase = (baseUrl ?? resolveDefaultAiBaseUrl()).replace(/\/+$/, '');
  const url = `${cleanBase}/winnable_seeds.json`;

  pendingSeedBankPromise = (async () => {
    try {
      const resp = await fetchFn(url);
      if (!resp.ok) {
        return null;
      }
      const json: unknown = await resp.json();
      const bank = parseProvenWinnableSeedBank(json);
      if (Object.keys(bank).length > 0) {
        cachedRemoteSeedBank = bank;
        return bank;
      }
      return null;
    } catch {
      return null;
    } finally {
      pendingSeedBankPromise = null;
    }
  })();

  return pendingSeedBankPromise;
}

/**
 * Screen an initial `GameState` for pathological dead-on-arrival setups while
 * leaving 100% of in-game RNG untouched:
 * 1. Rejects Turn-0 Shoggoth at Union Station (or setup-triggered Old One / damage / prompt).
 * 2. Rejects >= 2 Dread Rising cards within 3 positions of each other in `playerDeck`.
 * 3. Rejects severe Clue burial in the bottom 8 cards of `playerDeck`
 *    (>= 4 Clues of any town on Expert, >= 5 on Standard, >= 6 on Introductory).
 */
export function screenDealFairness(state: GameState): DealFairnessReport {
  const reasons: string[] = [];

  // Criterion 1: No Turn-0 Shoggoth at Union Station (or immediate setup hazard)
  if (state.locations[START_LOCATION_ID].shoggoths > 0) {
    reasons.push('turn0_shoggoth_at_union_station');
  }
  if (
    state.outcome.status !== 'ongoing' ||
    state.pendingPromptQueue.length > 0 ||
    state.oldOneTrack.some((s) => s.revealed)
  ) {
    reasons.push('turn0_setup_awakening_or_hazard');
  }

  // Criterion 2: No >= 2 Dread Rising cards within 3 positions of each other
  const dreadPositions: number[] = [];
  for (let i = 0; i < state.playerDeck.length; i += 1) {
    if (state.playerDeck[i]!.kind === 'dread_rising') {
      dreadPositions.push(i);
    }
  }
  for (let i = 0; i + 1 < dreadPositions.length; i += 1) {
    if (dreadPositions[i + 1]! - dreadPositions[i]! <= 3) {
      reasons.push('clustered_dread_rising');
      break;
    }
  }

  // Criterion 3: No town with excessive Clues trapped in the bottom 8 cards of Player Deck
  const bottomStart = Math.max(0, state.playerDeck.length - 8);
  const bottomClues: Record<TownId, number> = {
    portland: 0,
    bangor: 0,
    eastport: 0,
    bar_harbor: 0,
  };
  for (let i = bottomStart; i < state.playerDeck.length; i += 1) {
    const card = state.playerDeck[i]!;
    if (card.kind === 'clue') {
      bottomClues[card.town] += 1;
    }
  }
  const buryLimit =
    state.difficulty === 'expert' ? 4 : state.difficulty === 'standard' ? 5 : 6;
  for (const town of TOWN_IDS) {
    if (bottomClues[town] >= buryLimit) {
      reasons.push(`buried_clues_${town}`);
      break;
    }
  }

  return { fair: reasons.length === 0, reasons };
}

function rostersMatch(
  entryRoles: readonly InvestigatorId[],
  requested: readonly InvestigatorId[],
): boolean {
  if (entryRoles.length !== requested.length) {
    return false;
  }
  for (let i = 0; i < requested.length; i += 1) {
    if (entryRoles[i] !== requested[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Pick a deterministic winnable/fair starting seed for a new game.
 *
 * Checks Layer 1 (proven RL-verified seed bank) first when available and matching
 * the requested roster, then falls back seamlessly to Layer 2 (instant `< 5 ms`
 * deterministic fair-start screening via `createInitialState`).
 */
export function pickWinnableSeed(
  options: PickWinnableSeedOptions,
): PickedWinnableSeedResult {
  const {
    difficulty,
    playerCount,
    investigators,
    baseSeed,
    provenSeeds,
    maxScreenAttempts = 64,
  } = options;

  const normalizedBase = normalizeSeed(baseSeed);
  const bucketKey: PlayerCountBucketKey = `${playerCount}p`;
  const effectiveBank =
    provenSeeds !== undefined
      ? provenSeeds
      : (cachedRemoteSeedBank ?? DEFAULT_PROVEN_WINNABLE_SEEDS);

  // Layer 1: Proven-Winnable Seed Bank
  const bucket = effectiveBank?.[difficulty]?.[bucketKey];
  if (bucket && bucket.length > 0) {
    const candidates =
      investigators && investigators.length === playerCount
        ? bucket.filter((entry) => rostersMatch(entry[1], investigators))
        : bucket;
    if (candidates.length > 0) {
      const chosen = candidates[normalizedBase % candidates.length]!;
      return {
        seed: chosen[0],
        source: 'proven_bank',
        attempts: 1,
        rejectedReasons: [],
        winningTurns: chosen[2],
      };
    }
  }

  // Layer 2: Instant Deterministic Fair-Start Screener (< 5 ms)
  const rejectedReasons: string[] = [];
  const cap = Math.max(1, maxScreenAttempts);

  for (let attempt = 0; attempt < cap; attempt += 1) {
    const candidateSeed = ((Math.trunc(baseSeed) + attempt) >>> 0);
    const roles =
      investigators && investigators.length === playerCount
        ? investigators
        : pickRandomInvestigators(playerCount, candidateSeed);
    const players: SetupPlayerConfig[] = roles.map((id) => ({
      investigatorId: id,
      displayName: INVESTIGATORS[id].personaName,
    }));
    const initial = createInitialState({
      seed: candidateSeed,
      difficulty,
      players,
    });
    const report = screenDealFairness(initial);
    if (report.fair) {
      return {
        seed: candidateSeed,
        source: 'fair_screened',
        attempts: attempt + 1,
        rejectedReasons,
      };
    }
    for (const reason of report.reasons) {
      if (!rejectedReasons.includes(reason)) {
        rejectedReasons.push(reason);
      }
    }
  }

  return {
    seed: Math.trunc(baseSeed) >>> 0,
    source: 'fallback',
    attempts: cap,
    rejectedReasons,
  };
}
