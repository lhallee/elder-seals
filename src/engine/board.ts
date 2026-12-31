/**
 * Pure board graph topology, movement reachability, and Shoggoth shortest-path
 * BFS solver for Elder Seals — The Four Thresholds of Maine.
 */

import {
  BOARD_ADJACENCY,
  BUS_STOP_LOCATIONS,
  LOCATION_IDS,
  LOCATIONS,
  TOWN_IDS,
  TOWNS,
} from './catalog';
import type { GateState, LocationId, LocationState, TownId } from './types';

export type WalkStepMode = 'one' | 'one_or_two' | 'exactly_two';

export interface WalkOption {
  readonly to: LocationId;
  readonly via?: LocationId;
}

export interface ShoggothPathAnalysis {
  readonly onOpenGate: boolean;
  readonly distance: number;
  readonly optimalNextLocations: readonly LocationId[];
}

const LOCATION_ORDER_INDEX: Readonly<Record<LocationId, number>> = LOCATION_IDS.reduce(
  (acc, id, idx) => {
    acc[id] = idx;
    return acc;
  },
  {} as Record<LocationId, number>,
);

export function getAdjacentLocations(locationId: LocationId): readonly LocationId[] {
  return BOARD_ADJACENCY[locationId];
}

export function areAdjacent(a: LocationId, b: LocationId): boolean {
  return BOARD_ADJACENCY[a].includes(b);
}

export function getTownLocations(townId: TownId): readonly LocationId[] {
  return LOCATION_IDS.filter((id) => LOCATIONS[id].town === townId);
}

export function isBusStop(locationId: LocationId): boolean {
  return LOCATIONS[locationId].isBusStop;
}

export function getOtherBusStops(from: LocationId): readonly LocationId[] {
  return BUS_STOP_LOCATIONS.filter((id) => id !== from);
}

export function areTownsConnected(townA: TownId, townB: TownId): boolean {
  return TOWNS[townA].connectedTowns.includes(townB);
}

export function isOpenGate(
  gates: Readonly<Record<TownId, GateState>>,
  locationId: LocationId,
): boolean {
  const loc = LOCATIONS[locationId];
  return loc.isGate && !gates[loc.town].sealed;
}

export function getOpenGateLocations(
  gates: Readonly<Record<TownId, GateState>>,
): readonly LocationId[] {
  const open: LocationId[] = [];
  for (const town of TOWN_IDS) {
    if (!gates[town].sealed) {
      open.push(gates[town].locationId);
    }
  }
  return open;
}

export function getOtherOpenGates(
  gates: Readonly<Record<TownId, GateState>>,
  from: LocationId,
): readonly LocationId[] {
  return getOpenGateLocations(gates).filter((gateLoc) => gateLoc !== from);
}

/**
 * Strictly validate a Walk step `(from -> to)` or `(from -> via -> to)` under
 * the investigator's walk mode (normal 1-step, Sane Driver 1-or-2, Insane Driver exact-2).
 */
export function isValidWalkPath(
  from: LocationId,
  to: LocationId,
  via: LocationId | undefined,
  mode: WalkStepMode,
): boolean {
  if (via === undefined) {
    if (mode === 'exactly_two') {
      return false;
    }
    return areAdjacent(from, to);
  }
  if (mode === 'one') {
    return false;
  }
  return areAdjacent(from, via) && areAdjacent(via, to);
}

/**
 * Enumerate canonical walk destinations (1 representative `via` per 2-step target)
 * for UI rendering and legal-action generation.
 */
export function getWalkOptions(from: LocationId, mode: WalkStepMode): readonly WalkOption[] {
  const results: WalkOption[] = [];
  const seenTargets = new Set<LocationId>();

  if (mode === 'one' || mode === 'one_or_two') {
    for (const next of BOARD_ADJACENCY[from]) {
      seenTargets.add(next);
      results.push({ to: next });
    }
  }

  if (mode === 'one_or_two') {
    for (const mid of BOARD_ADJACENCY[from]) {
      for (const dest of BOARD_ADJACENCY[mid]) {
        if (dest === from || seenTargets.has(dest)) {
          continue;
        }
        seenTargets.add(dest);
        results.push({ to: dest, via: mid });
      }
    }
  } else if (mode === 'exactly_two') {
    for (const mid of BOARD_ADJACENCY[from]) {
      for (const dest of BOARD_ADJACENCY[mid]) {
        if (seenTargets.has(dest)) {
          continue;
        }
        seenTargets.add(dest);
        results.push({ to: dest, via: mid });
      }
    }
  }

  return results;
}

/**
 * Compute unweighted shortest-path edge distance between two locations.
 */
export function computeShortestDistance(from: LocationId, to: LocationId): number {
  if (from === to) {
    return 0;
  }
  const dist = new Map<LocationId, number>([[from, 0]]);
  const queue: LocationId[] = [from];
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++]!;
    const curDist = dist.get(cur)!;
    for (const next of BOARD_ADJACENCY[cur]) {
      if (next === to) {
        return curDist + 1;
      }
      if (!dist.has(next)) {
        dist.set(next, curDist + 1);
        queue.push(next);
      }
    }
  }
  return Infinity;
}

/**
 * Multi-source BFS computing exact shortest-path distance from every board
 * location to the nearest currently OPEN (unsealed) Gate.
 */
export function computeDistancesToOpenGates(
  gates: Readonly<Record<TownId, GateState>>,
): Readonly<Record<LocationId, number>> {
  const distances = {} as Record<LocationId, number>;
  for (const id of LOCATION_IDS) {
    distances[id] = Infinity;
  }

  const queue: LocationId[] = [];
  for (const gateLoc of getOpenGateLocations(gates)) {
    distances[gateLoc] = 0;
    queue.push(gateLoc);
  }

  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++]!;
    const nextDist = distances[cur] + 1;
    for (const neighbor of BOARD_ADJACENCY[cur]) {
      if (nextDist < distances[neighbor]) {
        distances[neighbor] = nextDist;
        queue.push(neighbor);
      }
    }
  }

  return distances;
}

/**
 * Determine whether a Shoggoth at `from` is already on an open Gate, or compute
 * all equidistant optimal next-step neighbors reducing distance to the nearest
 * open Gate by exactly 1.
 */
export function getShoggothNextSteps(
  from: LocationId,
  gates: Readonly<Record<TownId, GateState>>,
): ShoggothPathAnalysis {
  const distances = computeDistancesToOpenGates(gates);
  const distFrom = distances[from];
  if (distFrom === 0) {
    return { onOpenGate: true, distance: 0, optimalNextLocations: [] };
  }
  if (!Number.isFinite(distFrom)) {
    return { onOpenGate: false, distance: Infinity, optimalNextLocations: [] };
  }

  const optimal = BOARD_ADJACENCY[from]
    .filter((neighbor) => distances[neighbor] === distFrom - 1)
    .sort((a, b) => LOCATION_ORDER_INDEX[a] - LOCATION_ORDER_INDEX[b]);

  return {
    onOpenGate: false,
    distance: distFrom,
    optimalNextLocations: optimal,
  };
}

/**
 * Return every individual Shoggoth's current location in deterministic canonical
 * `LOCATION_IDS` order (repeating a location if multiple Shoggoths share it).
 */
export function getShoggothLocationsInOrder(
  locations: Readonly<Record<LocationId, LocationState>>,
): readonly LocationId[] {
  const result: LocationId[] = [];
  for (const id of LOCATION_IDS) {
    const count = locations[id].shoggoths;
    for (let i = 0; i < count; i += 1) {
      result.push(id);
    }
  }
  return result;
}

/**
 * Enumerate canonical 1- or 2-step connected moves for Lighthouse Keeper's
 * Sane cultist-repositioning action (excluding self-loops).
 */
export function getCultistTwoStepMoves(from: LocationId): readonly WalkOption[] {
  return getWalkOptions(from, 'one_or_two');
}
