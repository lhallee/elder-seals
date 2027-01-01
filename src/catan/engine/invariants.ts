/**
 * Rules query helpers and strict `assertInvariants(state)` verification for
 * Isles of Casco.
 *
 * Every transition in `resolver.ts` is required to preserve exact Bank+Hand
 * conservation (19 per resource = 95), exact 25-card Development deck
 * conservation, exact piece counts (15/5/4), Distance Rule, non-adjacent 6/8
 * tokens, and exact Longest Trade Route / Largest Watch / VP sync.
 */

import {
  CATAN_BOARD_TOPOLOGY,
  evaluateLongestRoadAward,
  hasAdjacentRedTokens,
} from './board';
import {
  BANK_SUPPLY_PER_RESOURCE,
  BASE_MARITIME_TRADE_RATE,
  BUILD_COSTS,
  DEV_CARD_DECK_COUNTS,
  DEV_DECK_SIZE,
  GENERIC_HARBOR_TRADE_RATE,
  hasResources,
  LARGEST_ARMY_MIN_KNIGHTS,
  LARGEST_ARMY_VICTORY_POINTS,
  LONGEST_ROAD_MIN_LENGTH,
  LONGEST_ROAD_VICTORY_POINTS,
  MAX_CITIES_PER_PLAYER,
  MAX_OUTPOSTS_PER_PLAYER,
  MAX_ROADS_PER_PLAYER,
  SPECIFIC_HARBOR_TRADE_RATE,
  totalResources,
} from './catalog';
import {
  DEV_CARD_TYPES,
  EDGE_COUNT,
  HARBOR_COUNT,
  HARBOR_TYPES,
  HEX_COUNT,
  PLAYER_PERSISTENT_IDS,
  RESOURCE_IDS,
  VERTEX_COUNT,
} from './persistentIds';
import type {
  CatanGameState,
  DevCardType,
  HarborState,
  HarborType,
  PlayerIndex,
  ResourceId,
  VertexBuilding,
} from './types';

// ---------------------------------------------------------------------------
// Derived Scoring & Harbor Helpers
// ---------------------------------------------------------------------------

export function getPlayerHarbors(
  vertices: readonly (VertexBuilding | null)[],
  harbors: readonly HarborState[],
  playerIndex: PlayerIndex,
): readonly HarborType[] {
  const owned = new Set<HarborType>();
  for (const harbor of harbors) {
    const [v0, v1] = harbor.vertices;
    if (vertices[v0]?.owner === playerIndex || vertices[v1]?.owner === playerIndex) {
      owned.add(harbor.type);
    }
  }
  return HARBOR_TYPES.filter((t) => owned.has(t));
}

export function getMaritimeTradeRate(
  state: CatanGameState,
  playerIndex: PlayerIndex,
  giveResource: ResourceId,
): 2 | 3 | 4 {
  const player = state.players[playerIndex];
  if (player === undefined) {
    return BASE_MARITIME_TRADE_RATE;
  }
  if (player.harbors.includes(giveResource)) {
    return SPECIFIC_HARBOR_TRADE_RATE;
  }
  if (player.harbors.includes('generic')) {
    return GENERIC_HARBOR_TRADE_RATE;
  }
  return BASE_MARITIME_TRADE_RATE;
}

export function countPlayerVpDevCards(state: CatanGameState, playerIndex: PlayerIndex): number {
  const player = state.players[playerIndex];
  if (player === undefined) {
    return 0;
  }
  let count = 0;
  for (const card of player.unplayedDevCards) {
    if (card.type === 'maritime_charter') {
      count += 1;
    }
  }
  return count;
}

export function computePublicVictoryPoints(
  outpostsBuilt: number,
  citiesBuilt: number,
  hasLongestRoad: boolean,
  hasLargestArmy: boolean,
): number {
  return (
    outpostsBuilt +
    citiesBuilt * 2 +
    (hasLongestRoad ? LONGEST_ROAD_VICTORY_POINTS : 0) +
    (hasLargestArmy ? LARGEST_ARMY_VICTORY_POINTS : 0)
  );
}

export function computeTotalVictoryPoints(state: CatanGameState, playerIndex: PlayerIndex): number {
  const player = state.players[playerIndex];
  if (player === undefined) {
    return 0;
  }
  return (
    computePublicVictoryPoints(
      player.outpostsBuilt,
      player.citiesBuilt,
      player.hasLongestRoad,
      player.hasLargestArmy,
    ) + countPlayerVpDevCards(state, playerIndex)
  );
}

// ---------------------------------------------------------------------------
// Spatial Placement Rules (Distance Rule & Road Connectivity)
// ---------------------------------------------------------------------------

export function obeysDistanceRule(
  vertices: readonly (VertexBuilding | null)[],
  vertexIndex: number,
): boolean {
  if (!Number.isInteger(vertexIndex) || vertexIndex < 0 || vertexIndex >= VERTEX_COUNT) {
    return false;
  }
  if (vertices[vertexIndex] !== null) {
    return false;
  }
  const topo = CATAN_BOARD_TOPOLOGY.vertices[vertexIndex]!;
  for (const adjV of topo.adjacentVertexIndices) {
    if (vertices[adjV] !== null) {
      return false;
    }
  }
  return true;
}

export function canPlaceSetupOutpost(state: CatanGameState, vertexIndex: number): boolean {
  return obeysDistanceRule(state.vertices, vertexIndex);
}

export function canPlaceSetupRoad(
  state: CatanGameState,
  edgeIndex: number,
  anchorVertex: number,
): boolean {
  if (!Number.isInteger(edgeIndex) || edgeIndex < 0 || edgeIndex >= EDGE_COUNT) {
    return false;
  }
  if (state.edges[edgeIndex] !== null) {
    return false;
  }
  const [v0, v1] = CATAN_BOARD_TOPOLOGY.edges[edgeIndex]!.vertices;
  return v0 === anchorVertex || v1 === anchorVertex;
}

/**
 * Road connectivity rule (Official 5e):
 * Edge must be unoccupied and at least one endpoint `v` must either:
 * - hold `playerIndex`'s own building, OR
 * - NOT hold an opponent's building AND have an incident road owned by `playerIndex`.
 */
export function isRoadEdgeConnectedForPlayer(
  vertices: readonly (VertexBuilding | null)[],
  edges: readonly (PlayerIndex | null)[],
  playerIndex: PlayerIndex,
  edgeIndex: number,
): boolean {
  if (!Number.isInteger(edgeIndex) || edgeIndex < 0 || edgeIndex >= EDGE_COUNT) {
    return false;
  }
  if (edges[edgeIndex] !== null) {
    return false;
  }
  const [v0, v1] = CATAN_BOARD_TOPOLOGY.edges[edgeIndex]!.vertices;
  for (const v of [v0, v1]) {
    const bld = vertices[v];
    if (bld !== null && bld !== undefined) {
      if (bld.owner === playerIndex) {
        return true;
      }
      // Opponent building strictly blocks road extension through `v`
      continue;
    }
    const vTopo = CATAN_BOARD_TOPOLOGY.vertices[v]!;
    for (const incEdge of vTopo.incidentEdgeIndices) {
      if (edges[incEdge] === playerIndex) {
        return true;
      }
    }
  }
  return false;
}

export function getLegalRoadEdges(
  state: CatanGameState,
  playerIndex: PlayerIndex,
): readonly number[] {
  const player = state.players[playerIndex];
  if (player === undefined || player.roadsBuilt >= MAX_ROADS_PER_PLAYER) {
    return [];
  }
  const result: number[] = [];
  for (let e = 0; e < EDGE_COUNT; e += 1) {
    if (isRoadEdgeConnectedForPlayer(state.vertices, state.edges, playerIndex, e)) {
      result.push(e);
    }
  }
  return result;
}

export function canBuildOutpostAt(
  state: CatanGameState,
  playerIndex: PlayerIndex,
  vertexIndex: number,
): boolean {
  const player = state.players[playerIndex];
  if (player === undefined || player.outpostsBuilt >= MAX_OUTPOSTS_PER_PLAYER) {
    return false;
  }
  if (!obeysDistanceRule(state.vertices, vertexIndex)) {
    return false;
  }
  const vTopo = CATAN_BOARD_TOPOLOGY.vertices[vertexIndex]!;
  for (const incEdge of vTopo.incidentEdgeIndices) {
    if (state.edges[incEdge] === playerIndex) {
      return true;
    }
  }
  return false;
}

export function getLegalOutpostVertices(
  state: CatanGameState,
  playerIndex: PlayerIndex,
): readonly number[] {
  const player = state.players[playerIndex];
  if (
    player === undefined ||
    player.outpostsBuilt >= MAX_OUTPOSTS_PER_PLAYER ||
    !hasResources(player.resources, BUILD_COSTS.outpost)
  ) {
    return [];
  }
  const result: number[] = [];
  for (let v = 0; v < VERTEX_COUNT; v += 1) {
    if (canBuildOutpostAt(state, playerIndex, v)) {
      result.push(v);
    }
  }
  return result;
}

export function canBuildCityAt(
  state: CatanGameState,
  playerIndex: PlayerIndex,
  vertexIndex: number,
): boolean {
  const player = state.players[playerIndex];
  if (player === undefined || player.citiesBuilt >= MAX_CITIES_PER_PLAYER) {
    return false;
  }
  if (!Number.isInteger(vertexIndex) || vertexIndex < 0 || vertexIndex >= VERTEX_COUNT) {
    return false;
  }
  const bld = state.vertices[vertexIndex];
  return bld !== null && bld !== undefined && bld.owner === playerIndex && bld.kind === 'outpost';
}

export function getLegalCityVertices(
  state: CatanGameState,
  playerIndex: PlayerIndex,
): readonly number[] {
  const player = state.players[playerIndex];
  if (
    player === undefined ||
    player.citiesBuilt >= MAX_CITIES_PER_PLAYER ||
    !hasResources(player.resources, BUILD_COSTS.port_city)
  ) {
    return [];
  }
  const result: number[] = [];
  for (let v = 0; v < VERTEX_COUNT; v += 1) {
    if (canBuildCityAt(state, playerIndex, v)) {
      result.push(v);
    }
  }
  return result;
}

/**
 * Returns eligible steal targets on `hexIndex` per Official 5e Almanac p. 8:
 * - Collects all distinct opponents (`!== thiefIndex`) with a building on `hexIndex`.
 * - If NO adjacent opponent holds any resource cards (`resourceCount >= 1`),
 *   returns `[]` so the robber move finishes cleanly with 0 stolen.
 * - If at least one adjacent opponent holds `>= 1` card, returns ALL adjacent
 *   opponents (including any 0-card opponent, whom the active player may legally
 *   choose to rob for nothing).
 */
export function getEligibleRobberVictims(
  state: CatanGameState,
  hexIndex: number,
  thiefIndex: PlayerIndex,
): readonly PlayerIndex[] {
  const hexTopo = CATAN_BOARD_TOPOLOGY.hexes[hexIndex];
  if (hexTopo === undefined) {
    return [];
  }
  const found = new Set<PlayerIndex>();
  let anyHasCards = false;
  for (const vIdx of hexTopo.vertexIndices) {
    const bld = state.vertices[vIdx];
    if (bld !== null && bld !== undefined && bld.owner !== thiefIndex) {
      found.add(bld.owner);
      const opp = state.players[bld.owner];
      if (opp !== undefined && opp.resourceCount > 0) {
        anyHasCards = true;
      }
    }
  }
  if (!anyHasCards) {
    return [];
  }
  return Array.from(found).sort((a, b) => a - b);
}

// ---------------------------------------------------------------------------
// Strict Runtime Invariant Assertion
// ---------------------------------------------------------------------------

function invariant(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`Catan state invariant violation: ${message}`);
  }
}

export function assertInvariants(state: CatanGameState): void {
  // 1. Structural sizes
  invariant(
    state.playerCount === 2 || state.playerCount === 3 || state.playerCount === 4,
    `Invalid playerCount: ${String(state.playerCount)}`,
  );
  invariant(
    state.players.length === state.playerCount,
    `players.length (${String(state.players.length)}) !== playerCount (${String(state.playerCount)})`,
  );
  invariant(state.hexes.length === HEX_COUNT, `Expected ${String(HEX_COUNT)} hexes`);
  invariant(state.harbors.length === HARBOR_COUNT, `Expected ${String(HARBOR_COUNT)} harbors`);
  invariant(state.vertices.length === VERTEX_COUNT, `Expected ${String(VERTEX_COUNT)} vertices`);
  invariant(state.edges.length === EDGE_COUNT, `Expected ${String(EDGE_COUNT)} edges`);
  invariant(
    Number.isInteger(state.robberHexIndex) &&
      state.robberHexIndex >= 0 &&
      state.robberHexIndex < HEX_COUNT,
    `Invalid robberHexIndex: ${String(state.robberHexIndex)}`,
  );
  invariant(
    state.activePlayerIndex >= 0 && state.activePlayerIndex < state.playerCount,
    `Invalid activePlayerIndex: ${String(state.activePlayerIndex)}`,
  );
  invariant(!hasAdjacentRedTokens(state.hexes), 'Adjacent 6/8 red tokens detected on board');

  // 2. Exact Resource Conservation (19 per resource across Bank + all players)
  for (const res of RESOURCE_IDS) {
    const bankAmt = state.bank[res];
    invariant(
      Number.isInteger(bankAmt) && bankAmt >= 0 && bankAmt <= BANK_SUPPLY_PER_RESOURCE,
      `Invalid bank[${res}] = ${String(bankAmt)}`,
    );
    let total = bankAmt;
    for (let p = 0; p < state.playerCount; p += 1) {
      const amt = state.players[p]!.resources[res];
      invariant(
        Number.isInteger(amt) && amt >= 0,
        `Negative or non-integer players[${String(p)}].resources[${res}] = ${String(amt)}`,
      );
      total += amt;
    }
    invariant(
      total === BANK_SUPPLY_PER_RESOURCE,
      `Resource conservation broken for ${res}: total=${String(total)} (expected ${String(BANK_SUPPLY_PER_RESOURCE)})`,
    );
  }

  // 3. Exact Development Card Conservation (25 total, [14, 5, 2, 2, 2])
  invariant(
    state.devDeckRemaining === state.devDeck.length,
    `devDeckRemaining (${String(state.devDeckRemaining)}) !== devDeck.length (${String(state.devDeck.length)})`,
  );
  const devCounts: Record<DevCardType, number> = {
    coast_guard: 0,
    maritime_charter: 0,
    road_works: 0,
    bountiful_catch: 0,
    harbor_monopoly: 0,
  };
  for (const c of state.devDeck) {
    devCounts[c] += 1;
  }
  let totalDevCards = state.devDeck.length;
  for (let p = 0; p < state.playerCount; p += 1) {
    const pl = state.players[p]!;
    invariant(
      pl.unplayedDevCount === pl.unplayedDevCards.length,
      `players[${String(p)}].unplayedDevCount mismatch`,
    );
    for (const c of pl.unplayedDevCards) {
      devCounts[c.type] += 1;
      totalDevCards += 1;
    }
    let playedCoastGuards = 0;
    for (const c of pl.playedDevCards) {
      devCounts[c] += 1;
      totalDevCards += 1;
      if (c === 'coast_guard') {
        playedCoastGuards += 1;
      }
    }
    invariant(
      playedCoastGuards === pl.playedKnights,
      `players[${String(p)}].playedKnights (${String(pl.playedKnights)}) !== played coast_guard count (${String(playedCoastGuards)})`,
    );
  }
  invariant(
    totalDevCards === DEV_DECK_SIZE,
    `Total dev cards = ${String(totalDevCards)} (expected ${String(DEV_DECK_SIZE)})`,
  );
  for (const dt of DEV_CARD_TYPES) {
    invariant(
      devCounts[dt] === DEV_CARD_DECK_COUNTS[dt],
      `Dev card type ${dt} count = ${String(devCounts[dt])} (expected ${String(DEV_CARD_DECK_COUNTS[dt])})`,
    );
  }

  // 4. Piece counts, board occupancy sync, and Distance Rule
  const boardOutposts = Array.from({ length: state.playerCount }, () => 0);
  const boardCities = Array.from({ length: state.playerCount }, () => 0);
  const boardRoads = Array.from({ length: state.playerCount }, () => 0);

  for (let v = 0; v < VERTEX_COUNT; v += 1) {
    const bld = state.vertices[v];
    if (bld !== null && bld !== undefined) {
      invariant(
        bld.owner >= 0 && bld.owner < state.playerCount,
        `Vertex ${String(v)} has invalid owner ${String(bld.owner)}`,
      );
      if (bld.kind === 'outpost') {
        boardOutposts[bld.owner]! += 1;
      } else {
        boardCities[bld.owner]! += 1;
      }
      const topo = CATAN_BOARD_TOPOLOGY.vertices[v]!;
      for (const adjV of topo.adjacentVertexIndices) {
        invariant(
          state.vertices[adjV] === null,
          `Distance rule violated between vertices V${String(v).padStart(2, '0')} and V${String(adjV).padStart(2, '0')}`,
        );
      }
    }
  }

  for (let e = 0; e < EDGE_COUNT; e += 1) {
    const owner = state.edges[e];
    if (owner !== null && owner !== undefined) {
      invariant(
        owner >= 0 && owner < state.playerCount,
        `Edge ${String(e)} has invalid owner ${String(owner)}`,
      );
      boardRoads[owner]! += 1;
    }
  }

  // 5. Recompute Longest Road & check Largest Army / Player Derived Caches
  const lrEval = evaluateLongestRoadAward(
    state.vertices,
    state.edges,
    state.playerCount,
    state.longestRoadOwner,
  );
  invariant(
    lrEval.owner === state.longestRoadOwner && lrEval.length === state.longestRoadLength,
    `Longest Road state (${String(state.longestRoadOwner)}, ${String(state.longestRoadLength)}) disagrees with exact DFS (${String(lrEval.owner)}, ${String(lrEval.length)})`,
  );
  if (state.longestRoadOwner === null) {
    invariant(state.longestRoadLength === 0, 'Unowned Longest Road must have length 0');
  } else {
    invariant(
      state.longestRoadLength >= LONGEST_ROAD_MIN_LENGTH,
      'Owned Longest Road must have length >= 5',
    );
  }

  if (state.largestArmyOwner === null) {
    invariant(state.largestArmySize === 0, 'Unowned Largest Army must have size 0');
    for (let p = 0; p < state.playerCount; p += 1) {
      invariant(
        state.players[p]!.playedKnights < LARGEST_ARMY_MIN_KNIGHTS,
        `Player ${String(p)} has >= ${String(LARGEST_ARMY_MIN_KNIGHTS)} knights but largestArmyOwner is null`,
      );
    }
  } else {
    const holder = state.players[state.largestArmyOwner]!;
    invariant(
      holder.playedKnights >= LARGEST_ARMY_MIN_KNIGHTS &&
        holder.playedKnights === state.largestArmySize,
      'Largest Army size mismatch with holder playedKnights',
    );
    for (let p = 0; p < state.playerCount; p += 1) {
      invariant(
        state.players[p]!.playedKnights <= state.largestArmySize,
        `Player ${String(p)} has more knights than Largest Army holder`,
      );
    }
  }

  for (let p = 0; p < state.playerCount; p += 1) {
    const pl = state.players[p]!;
    invariant(pl.seatIndex === p, `Player ${String(p)} seatIndex mismatch`);
    invariant(
      pl.persistentId === PLAYER_PERSISTENT_IDS[p],
      `Player ${String(p)} persistentId mismatch`,
    );
    invariant(
      pl.resourceCount === totalResources(pl.resources),
      `Player ${String(p)} resourceCount cache mismatch`,
    );
    invariant(
      pl.outpostsBuilt === boardOutposts[p] &&
        pl.outpostsBuilt >= 0 &&
        pl.outpostsBuilt <= MAX_OUTPOSTS_PER_PLAYER,
      `Player ${String(p)} outpostsBuilt (${String(pl.outpostsBuilt)}) vs board (${String(boardOutposts[p])})`,
    );
    invariant(
      pl.citiesBuilt === boardCities[p] &&
        pl.citiesBuilt >= 0 &&
        pl.citiesBuilt <= MAX_CITIES_PER_PLAYER,
      `Player ${String(p)} citiesBuilt (${String(pl.citiesBuilt)}) vs board (${String(boardCities[p])})`,
    );
    invariant(
      pl.roadsBuilt === boardRoads[p] &&
        pl.roadsBuilt >= 0 &&
        pl.roadsBuilt <= MAX_ROADS_PER_PLAYER,
      `Player ${String(p)} roadsBuilt (${String(pl.roadsBuilt)}) vs board (${String(boardRoads[p])})`,
    );
    invariant(
      pl.longestRoadLength === lrEval.lengthsByPlayer[p],
      `Player ${String(p)} longestRoadLength cache mismatch`,
    );
    invariant(
      pl.hasLongestRoad === (state.longestRoadOwner === p),
      `Player ${String(p)} hasLongestRoad flag mismatch`,
    );
    invariant(
      pl.hasLargestArmy === (state.largestArmyOwner === p),
      `Player ${String(p)} hasLargestArmy flag mismatch`,
    );
    const expectedHarbors = getPlayerHarbors(state.vertices, state.harbors, p as PlayerIndex);
    invariant(
      pl.harbors.length === expectedHarbors.length &&
        pl.harbors.every((h, idx) => h === expectedHarbors[idx]),
      `Player ${String(p)} harbors cache mismatch`,
    );
    const expectedPubVp = computePublicVictoryPoints(
      pl.outpostsBuilt,
      pl.citiesBuilt,
      pl.hasLongestRoad,
      pl.hasLargestArmy,
    );
    invariant(
      pl.publicVictoryPoints === expectedPubVp,
      `Player ${String(p)} publicVictoryPoints (${String(pl.publicVictoryPoints)}) !== expected (${String(expectedPubVp)})`,
    );
  }

  // 6. Phase & outcome consistency
  if (state.phase === 'finished') {
    invariant(state.outcome.status === 'won', 'Finished phase must have won outcome');
    invariant(state.promptQueue.length === 0, 'Finished phase must have empty promptQueue');
  } else {
    invariant(state.outcome.status === 'ongoing', 'Non-finished phase must have ongoing outcome');
  }
}
