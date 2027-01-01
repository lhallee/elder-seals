/**
 * Official Base 3-4 Player 5th Edition numeric constants, build costs,
 * deck compositions, and pure resource-bundle helpers for Isles of Casco.
 */

import { RESOURCE_IDS } from './persistentIds';
import type {
  DevCardType,
  HarborType,
  OfficialPlayerCount,
  PlayerColorId,
  ResourceCounts,
  ResourceId,
  TerrainId,
} from './types';

// ---------------------------------------------------------------------------
// Core Numeric Rules Constants
// ---------------------------------------------------------------------------

export const OFFICIAL_PLAYER_COUNTS: readonly OfficialPlayerCount[] = Object.freeze([3, 4]);

export const BANK_SUPPLY_PER_RESOURCE = 19 as const;
export const TOTAL_BANK_RESOURCE_CARDS = 95 as const;

export const MAX_ROADS_PER_PLAYER = 15 as const;
export const MAX_OUTPOSTS_PER_PLAYER = 5 as const;
export const MAX_CITIES_PER_PLAYER = 4 as const;

export const DEV_DECK_SIZE = 25 as const;
export const VICTORY_POINTS_TO_WIN = 10 as const;
export const SEVEN_DISCARD_THRESHOLD = 7 as const;

export const LONGEST_ROAD_MIN_LENGTH = 5 as const;
export const LONGEST_ROAD_VICTORY_POINTS = 2 as const;

export const LARGEST_ARMY_MIN_KNIGHTS = 3 as const;
export const LARGEST_ARMY_VICTORY_POINTS = 2 as const;

export const MAX_DOMESTIC_TRADE_OFFERS_PER_TURN = 4 as const;

export const BASE_MARITIME_TRADE_RATE = 4 as const;
export const GENERIC_HARBOR_TRADE_RATE = 3 as const;
export const SPECIFIC_HARBOR_TRADE_RATE = 2 as const;

export const MAX_PUBLIC_HISTORY_ENTRIES = 64 as const;

export const DEFAULT_PLAYER_COLORS: readonly PlayerColorId[] = Object.freeze([
  'crimson',
  'navy',
  'ochre',
  'ivory',
]);

// ---------------------------------------------------------------------------
// Build & Development Costs
// ---------------------------------------------------------------------------

export const BUILD_COSTS: Readonly<{
  readonly road: ResourceCounts;
  readonly outpost: ResourceCounts;
  readonly port_city: ResourceCounts;
  readonly dev_card: ResourceCounts;
}> = Object.freeze({
  road: Object.freeze({ timber: 1, granite: 1, wool: 0, wheat: 0, iron: 0 }),
  outpost: Object.freeze({ timber: 1, granite: 1, wool: 1, wheat: 1, iron: 0 }),
  port_city: Object.freeze({ timber: 0, granite: 0, wool: 0, wheat: 2, iron: 3 }),
  dev_card: Object.freeze({ timber: 0, granite: 0, wool: 1, wheat: 1, iron: 1 }),
});

// ---------------------------------------------------------------------------
// Board Tile, Harbor, Token & Development Card Distributions
// ---------------------------------------------------------------------------

export const TERRAIN_COUNTS: Readonly<Record<TerrainId, number>> = Object.freeze({
  timber: 4,
  granite: 3,
  wool: 4,
  wheat: 4,
  iron: 3,
  barren: 1,
});

export const TERRAIN_TILE_POOL: readonly TerrainId[] = Object.freeze([
  'timber', 'timber', 'timber', 'timber',
  'granite', 'granite', 'granite',
  'wool', 'wool', 'wool', 'wool',
  'wheat', 'wheat', 'wheat', 'wheat',
  'iron', 'iron', 'iron',
  'barren',
]);

export const HARBOR_COUNTS: Readonly<Record<HarborType, number>> = Object.freeze({
  generic: 4,
  timber: 1,
  granite: 1,
  wool: 1,
  wheat: 1,
  iron: 1,
});

export const HARBOR_TYPE_POOL: readonly HarborType[] = Object.freeze([
  'generic', 'generic', 'generic', 'generic',
  'timber',
  'granite',
  'wool',
  'wheat',
  'iron',
]);

export const NUMBER_TOKEN_COUNTS: Readonly<Record<number, number>> = Object.freeze({
  2: 1,
  3: 2,
  4: 2,
  5: 2,
  6: 2,
  8: 2,
  9: 2,
  10: 2,
  11: 2,
  12: 1,
});

export const NUMBER_TOKEN_PIPS: Readonly<Record<number, number>> = Object.freeze({
  2: 1,
  3: 2,
  4: 3,
  5: 4,
  6: 5,
  8: 5,
  9: 4,
  10: 3,
  11: 2,
  12: 1,
});

/** Official 5th Edition A..R alphabetical counter-clockwise spiral token sequence. */
export const SPIRAL_ALPHABETICAL_TOKENS: readonly number[] = Object.freeze([
  5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11,
]);

export const DEV_CARD_DECK_COUNTS: Readonly<Record<DevCardType, number>> = Object.freeze({
  coast_guard: 14,
  maritime_charter: 5,
  road_works: 2,
  bountiful_catch: 2,
  harbor_monopoly: 2,
});

export const FULL_DEV_CARD_POOL: readonly DevCardType[] = Object.freeze([
  'coast_guard', 'coast_guard', 'coast_guard', 'coast_guard', 'coast_guard',
  'coast_guard', 'coast_guard', 'coast_guard', 'coast_guard', 'coast_guard',
  'coast_guard', 'coast_guard', 'coast_guard', 'coast_guard',
  'maritime_charter', 'maritime_charter', 'maritime_charter', 'maritime_charter', 'maritime_charter',
  'road_works', 'road_works',
  'bountiful_catch', 'bountiful_catch',
  'harbor_monopoly', 'harbor_monopoly',
]);

// ---------------------------------------------------------------------------
// Pure Resource Bundle Utilities
// ---------------------------------------------------------------------------

export const EMPTY_RESOURCES: ResourceCounts = Object.freeze({
  timber: 0,
  granite: 0,
  wool: 0,
  wheat: 0,
  iron: 0,
});

export const FULL_BANK_RESOURCES: ResourceCounts = Object.freeze({
  timber: BANK_SUPPLY_PER_RESOURCE,
  granite: BANK_SUPPLY_PER_RESOURCE,
  wool: BANK_SUPPLY_PER_RESOURCE,
  wheat: BANK_SUPPLY_PER_RESOURCE,
  iron: BANK_SUPPLY_PER_RESOURCE,
});

export function createResourceCounts(partial?: Partial<ResourceCounts>): ResourceCounts {
  return {
    timber: partial?.timber ?? 0,
    granite: partial?.granite ?? 0,
    wool: partial?.wool ?? 0,
    wheat: partial?.wheat ?? 0,
    iron: partial?.iron ?? 0,
  };
}

export function singleResourceBundle(resource: ResourceId, amount = 1): ResourceCounts {
  return {
    timber: resource === 'timber' ? amount : 0,
    granite: resource === 'granite' ? amount : 0,
    wool: resource === 'wool' ? amount : 0,
    wheat: resource === 'wheat' ? amount : 0,
    iron: resource === 'iron' ? amount : 0,
  };
}

export function totalResources(bundle: ResourceCounts): number {
  return bundle.timber + bundle.granite + bundle.wool + bundle.wheat + bundle.iron;
}

export function isValidNonNegativeBundle(bundle: ResourceCounts): boolean {
  for (const r of RESOURCE_IDS) {
    const val = bundle[r];
    if (!Number.isInteger(val) || val < 0) {
      return false;
    }
  }
  return true;
}

export function hasResources(hand: ResourceCounts, cost: ResourceCounts): boolean {
  return (
    hand.timber >= cost.timber &&
    hand.granite >= cost.granite &&
    hand.wool >= cost.wool &&
    hand.wheat >= cost.wheat &&
    hand.iron >= cost.iron
  );
}

export function addResources(a: ResourceCounts, b: ResourceCounts): ResourceCounts {
  return {
    timber: a.timber + b.timber,
    granite: a.granite + b.granite,
    wool: a.wool + b.wool,
    wheat: a.wheat + b.wheat,
    iron: a.iron + b.iron,
  };
}

export function subtractResources(a: ResourceCounts, b: ResourceCounts): ResourceCounts {
  return {
    timber: a.timber - b.timber,
    granite: a.granite - b.granite,
    wool: a.wool - b.wool,
    wheat: a.wheat - b.wheat,
    iron: a.iron - b.iron,
  };
}

export function addSingleResource(
  bundle: ResourceCounts,
  resource: ResourceId,
  delta: number,
): ResourceCounts {
  return {
    ...bundle,
    [resource]: bundle[resource] + delta,
  };
}

export function areDisjointResources(a: ResourceCounts, b: ResourceCounts): boolean {
  return (
    !(a.timber > 0 && b.timber > 0) &&
    !(a.granite > 0 && b.granite > 0) &&
    !(a.wool > 0 && b.wool > 0) &&
    !(a.wheat > 0 && b.wheat > 0) &&
    !(a.iron > 0 && b.iron > 0)
  );
}

export function resourceCountsEqual(a: ResourceCounts, b: ResourceCounts): boolean {
  return (
    a.timber === b.timber &&
    a.granite === b.granite &&
    a.wool === b.wool &&
    a.wheat === b.wheat &&
    a.iron === b.iron
  );
}

export function getNumberTokenPips(numberToken: number | null): number {
  if (numberToken === null) {
    return 0;
  }
  return NUMBER_TOKEN_PIPS[numberToken] ?? 0;
}

export function isRedNumberToken(numberToken: number | null): boolean {
  return numberToken === 6 || numberToken === 8;
}
