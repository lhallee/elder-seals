/**
 * Exact 19-hex, 54-vertex, 72-edge, 9-harbor pointy-top planar board topology,
 * Beginner & Variable (`A..R` spiral) board generators, and exact simple-edge
 * trail Longest Trade Route DFS for Isles of Casco.
 *
 * All indices and coordinates match `docs/catan/CATAN_RULES_SPEC.md` and
 * `tests/catan/canonical-catan-5e.json` 1:1.
 */

import {
  HARBOR_TYPE_POOL,
  isRedNumberToken,
  LONGEST_ROAD_MIN_LENGTH,
  SPIRAL_ALPHABETICAL_TOKENS,
  TERRAIN_TILE_POOL,
} from './catalog';
import {
  getEdgePersistentId,
  getHarborPersistentId,
  getHexPersistentId,
  getVertexPersistentId,
} from './persistentIds';
import { nextInt, shuffle } from './rng';
import type {
  BoardLayout,
  CatanBoardTopology,
  HarborState,
  HarborType,
  HexSide,
  HexState,
  PlayerCount,
  PlayerIndex,
  StaticEdgeTopology,
  StaticHarborTopology,
  StaticHexTopology,
  StaticVertexTopology,
  TerrainId,
  VertexBuilding,
} from './types';

const SQRT3 = Math.sqrt(3);

// Six corners clockwise from North in exact integer lattice deltas relative to (2q+r, 3r)
const CORNER_LATTICE_DELTAS: readonly (readonly [number, number])[] = [
  [0, -2],  // 0: N
  [1, -1],  // 1: NE
  [1, 1],   // 2: SE
  [0, 2],   // 3: S
  [-1, 1],  // 4: SW
  [-1, -1], // 5: NW
];

// Six neighbor axial deltas clockwise from NE
const NEIGHBOR_AXIAL_DELTAS: readonly (readonly [number, number])[] = [
  [1, -1],  // 0: NE
  [1, 0],   // 1: E
  [0, 1],   // 2: SE
  [-1, 1],  // 3: SW
  [-1, 0],  // 4: W
  [0, -1],  // 5: NW
];

const SIDE_NAMES: readonly HexSide[] = ['NE', 'E', 'SE', 'SW', 'W', 'NW'];

interface HarborSpecSeed {
  readonly hexIndex: number;
  readonly sideIndex: 0 | 1 | 2 | 3 | 4 | 5;
  readonly seaHex: readonly [number, number];
  readonly beginnerType: HarborType;
}

const HARBOR_SEEDS: readonly HarborSpecSeed[] = [
  { hexIndex: 0, sideIndex: 5, seaHex: [0, -3], beginnerType: 'generic' },  // P0: H00 NW
  { hexIndex: 1, sideIndex: 0, seaHex: [2, -3], beginnerType: 'wheat' },    // P1: H01 NE
  { hexIndex: 6, sideIndex: 0, seaHex: [3, -2], beginnerType: 'iron' },     // P2: H06 NE
  { hexIndex: 11, sideIndex: 1, seaHex: [3, 0], beginnerType: 'generic' },  // P3: H11 E
  { hexIndex: 15, sideIndex: 2, seaHex: [1, 2], beginnerType: 'wool' },     // P4: H15 SE
  { hexIndex: 17, sideIndex: 2, seaHex: [-1, 3], beginnerType: 'generic' }, // P5: H17 SE
  { hexIndex: 16, sideIndex: 3, seaHex: [-3, 3], beginnerType: 'generic' }, // P6: H16 SW
  { hexIndex: 12, sideIndex: 4, seaHex: [-3, 1], beginnerType: 'granite' }, // P7: H12 W
  { hexIndex: 3, sideIndex: 4, seaHex: [-2, -1], beginnerType: 'timber' },  // P8: H03 W
];

/** Official 6 counter-clockwise inward spirals starting from the 6 outer corners. */
export const SPIRAL_HEX_ORDERS: readonly (readonly number[])[] = Object.freeze([
  Object.freeze([0, 3, 7, 12, 16, 17, 18, 15, 11, 6, 2, 1, 4, 8, 13, 14, 10, 5, 9]),
  Object.freeze([7, 12, 16, 17, 18, 15, 11, 6, 2, 1, 0, 3, 8, 13, 14, 10, 5, 4, 9]),
  Object.freeze([16, 17, 18, 15, 11, 6, 2, 1, 0, 3, 7, 12, 13, 14, 10, 5, 4, 8, 9]),
  Object.freeze([18, 15, 11, 6, 2, 1, 0, 3, 7, 12, 16, 17, 14, 10, 5, 4, 8, 13, 9]),
  Object.freeze([11, 6, 2, 1, 0, 3, 7, 12, 16, 17, 18, 15, 10, 5, 4, 8, 13, 14, 9]),
  Object.freeze([2, 1, 0, 3, 7, 12, 16, 17, 18, 15, 11, 6, 5, 4, 8, 13, 14, 10, 9]),
]);

function buildBoardTopology(): {
  readonly topology: CatanBoardTopology;
  readonly edgeByVertexPair: Readonly<Record<string, number>>;
  readonly hexDistanceMatrix: readonly (readonly number[])[];
} {
  // 1. Enumerate 19 axial hexes sorted by (r, q) ascending
  const axialCoords: { readonly q: number; readonly r: number; readonly s: number }[] = [];
  for (let r = -2; r <= 2; r += 1) {
    for (let q = -2; q <= 2; q += 1) {
      const rawS = -q - r;
      const s = rawS === 0 ? 0 : rawS;
      if (s >= -2 && s <= 2) {
        axialCoords.push({ q, r, s });
      }
    }
  }
  const axialToHexIdx = new Map<string, number>();
  axialCoords.forEach((c, idx) => {
    axialToHexIdx.set(`${String(c.q)},${String(c.r)}`, idx);
  });

  // 2. Deduplicate 54 vertices via exact integer lattice (vx, vy), sorted by (vy, vx)
  const vertexKeySet = new Set<string>();
  const rawVertices: { readonly lx: number; readonly ly: number; readonly key: string }[] = [];
  for (const { q, r } of axialCoords) {
    const cx = 2 * q + r;
    const cy = 3 * r;
    for (const [dx, dy] of CORNER_LATTICE_DELTAS) {
      const lx = cx + dx;
      const ly = cy + dy;
      const key = `${String(lx)},${String(ly)}`;
      if (!vertexKeySet.has(key)) {
        vertexKeySet.add(key);
        rawVertices.push({ lx, ly, key });
      }
    }
  }
  rawVertices.sort((a, b) => (a.ly !== b.ly ? a.ly - b.ly : a.lx - b.lx));

  const vertexKeyToIndex = new Map<string, number>();
  rawVertices.forEach((v, idx) => {
    vertexKeyToIndex.set(v.key, idx);
  });

  // 3. Collect hex corners and unique edges sorted by (vMin, vMax)
  const hexCorners: [number, number, number, number, number, number][] = [];
  const edgePairSet = new Set<string>();
  const rawEdgePairs: [number, number][] = [];

  for (const { q, r } of axialCoords) {
    const cx = 2 * q + r;
    const cy = 3 * r;
    const corners = CORNER_LATTICE_DELTAS.map(([dx, dy]) => {
      const idx = vertexKeyToIndex.get(`${String(cx + dx)},${String(cy + dy)}`);
      if (idx === undefined) {
        throw new Error('Internal topology error: missing vertex lattice key');
      }
      return idx;
    }) as [number, number, number, number, number, number];
    hexCorners.push(corners);

    for (let side = 0; side < 6; side += 1) {
      const a = corners[side]!;
      const b = corners[(side + 1) % 6]!;
      const v0 = Math.min(a, b);
      const v1 = Math.max(a, b);
      const pairKey = `${String(v0)}:${String(v1)}`;
      if (!edgePairSet.has(pairKey)) {
        edgePairSet.add(pairKey);
        rawEdgePairs.push([v0, v1]);
      }
    }
  }
  rawEdgePairs.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));

  const edgeByVertexPair: Record<string, number> = {};
  rawEdgePairs.forEach(([v0, v1], idx) => {
    edgeByVertexPair[`${String(v0)}:${String(v1)}`] = idx;
    edgeByVertexPair[`${String(v1)}:${String(v0)}`] = idx;
  });

  // 4. Build incidence lists
  const vertexAdjVerts: number[][] = Array.from({ length: rawVertices.length }, () => []);
  const vertexIncEdges: number[][] = Array.from({ length: rawVertices.length }, () => []);
  const vertexAdjHexes: number[][] = Array.from({ length: rawVertices.length }, () => []);
  const edgeAdjHexes: number[][] = Array.from({ length: rawEdgePairs.length }, () => []);
  const hexEdgeLists: [number, number, number, number, number, number][] = [];

  rawEdgePairs.forEach(([v0, v1], eIdx) => {
    vertexAdjVerts[v0]!.push(v1);
    vertexAdjVerts[v1]!.push(v0);
    vertexIncEdges[v0]!.push(eIdx);
    vertexIncEdges[v1]!.push(eIdx);
  });

  hexCorners.forEach((corners, hIdx) => {
    for (const vIdx of corners) {
      vertexAdjHexes[vIdx]!.push(hIdx);
    }
    const hEdges: number[] = [];
    for (let side = 0; side < 6; side += 1) {
      const a = corners[side]!;
      const b = corners[(side + 1) % 6]!;
      const eIdx = edgeByVertexPair[`${String(a)}:${String(b)}`]!;
      hEdges.push(eIdx);
      edgeAdjHexes[eIdx]!.push(hIdx);
    }
    hexEdgeLists.push(hEdges as [number, number, number, number, number, number]);
  });

  // 5. Build 9 coastal harbors and mark harborIndex on vertices & edges
  const vertexHarborIdx: (number | null)[] = Array.from({ length: rawVertices.length }, () => null);
  const edgeHarborIdx: (number | null)[] = Array.from({ length: rawEdgePairs.length }, () => null);

  const harbors: StaticHarborTopology[] = HARBOR_SEEDS.map((seed, harborIdx) => {
    const eIdx = hexEdgeLists[seed.hexIndex]![seed.sideIndex]!;
    const [v0, v1] = rawEdgePairs[eIdx]!;
    vertexHarborIdx[v0] = harborIdx;
    vertexHarborIdx[v1] = harborIdx;
    edgeHarborIdx[eIdx] = harborIdx;
    return Object.freeze({
      index: harborIdx,
      persistentId: getHarborPersistentId(harborIdx),
      hexIndex: seed.hexIndex,
      side: SIDE_NAMES[seed.sideIndex]!,
      edgeIndex: eIdx,
      vertices: Object.freeze([v0, v1] as const),
      seaHex: Object.freeze([seed.seaHex[0], seed.seaHex[1]] as const),
      beginnerType: seed.beginnerType,
    });
  });

  // 6. Finalize frozen Hex, Vertex, and Edge topology records
  const hexes: StaticHexTopology[] = axialCoords.map((coord, hIdx) => {
    const neighbors: number[] = [];
    for (const [dq, dr] of NEIGHBOR_AXIAL_DELTAS) {
      const nIdx = axialToHexIdx.get(`${String(coord.q + dq)},${String(coord.r + dr)}`);
      if (nIdx !== undefined) {
        neighbors.push(nIdx);
      }
    }
    return Object.freeze({
      index: hIdx,
      persistentId: getHexPersistentId(hIdx),
      q: coord.q,
      r: coord.r,
      s: coord.s,
      pixelX: SQRT3 * (coord.q + coord.r / 2),
      pixelY: 1.5 * coord.r,
      vertexIndices: Object.freeze([...hexCorners[hIdx]!] as [
        number,
        number,
        number,
        number,
        number,
        number,
      ]),
      edgeIndices: Object.freeze([...hexEdgeLists[hIdx]!] as [
        number,
        number,
        number,
        number,
        number,
        number,
      ]),
      neighborHexIndices: Object.freeze(neighbors),
    });
  });

  const vertices: StaticVertexTopology[] = rawVertices.map((v, vIdx) => {
    const adjV = [...vertexAdjVerts[vIdx]!].sort((a, b) => a - b);
    const incE = [...vertexIncEdges[vIdx]!].sort((a, b) => a - b);
    const adjH = [...vertexAdjHexes[vIdx]!].sort((a, b) => a - b);
    return Object.freeze({
      index: vIdx,
      persistentId: getVertexPersistentId(vIdx),
      latticeX: v.lx,
      latticeY: v.ly,
      pixelX: v.lx * (SQRT3 / 2),
      pixelY: v.ly * 0.5,
      adjacentVertexIndices: Object.freeze(adjV),
      incidentEdgeIndices: Object.freeze(incE),
      adjacentHexIndices: Object.freeze(adjH),
      harborIndex: vertexHarborIdx[vIdx]!,
    });
  });

  const edges: StaticEdgeTopology[] = rawEdgePairs.map(([v0, v1], eIdx) => {
    const adjH = [...edgeAdjHexes[eIdx]!].sort((a, b) => a - b);
    return Object.freeze({
      index: eIdx,
      persistentId: getEdgePersistentId(eIdx),
      vertices: Object.freeze([v0, v1] as const),
      adjacentHexIndices: Object.freeze(adjH),
      isCoastal: adjH.length === 1,
      harborIndex: edgeHarborIdx[eIdx]!,
    });
  });

  // 7. Precompute 19x19 hex axial cube distance matrix
  const hexDistanceMatrix: readonly (readonly number[])[] = Object.freeze(
    hexes.map((a) =>
      Object.freeze(
        hexes.map((b) => (Math.abs(a.q - b.q) + Math.abs(a.r - b.r) + Math.abs(a.s - b.s)) / 2),
      ),
    ),
  );

  return {
    topology: Object.freeze({
      orientation: 'pointy_top' as const,
      hexes: Object.freeze(hexes),
      vertices: Object.freeze(vertices),
      edges: Object.freeze(edges),
      harbors: Object.freeze(harbors),
      spiralOrders: SPIRAL_HEX_ORDERS,
    }),
    edgeByVertexPair: Object.freeze(edgeByVertexPair),
    hexDistanceMatrix,
  };
}

const BUILT_TOPOLOGY = buildBoardTopology();

export const CATAN_BOARD_TOPOLOGY: CatanBoardTopology = BUILT_TOPOLOGY.topology;
export const HEX_DISTANCE_MATRIX: readonly (readonly number[])[] = BUILT_TOPOLOGY.hexDistanceMatrix;

export function getEdgeIndexBetweenVertices(v0: number, v1: number): number | null {
  const idx = BUILT_TOPOLOGY.edgeByVertexPair[`${String(v0)}:${String(v1)}`];
  return idx === undefined ? null : idx;
}

export function getOtherEdgeEndpoint(edgeIndex: number, vertexIndex: number): number {
  const edge = CATAN_BOARD_TOPOLOGY.edges[edgeIndex];
  if (edge === undefined) {
    throw new Error(`Invalid edgeIndex: ${String(edgeIndex)}`);
  }
  const [v0, v1] = edge.vertices;
  if (vertexIndex === v0) return v1;
  if (vertexIndex === v1) return v0;
  throw new Error(
    `Vertex ${String(vertexIndex)} is not an endpoint of edge ${String(edgeIndex)} (${String(v0)}, ${String(v1)})`,
  );
}

// ---------------------------------------------------------------------------
// Beginner Fixed Board & Variable Spiral Board Generation
// ---------------------------------------------------------------------------

export const BEGINNER_ROBBER_HEX_INDEX = 9 as const;

export const BEGINNER_BOARD_HEXES: readonly {
  readonly terrain: TerrainId;
  readonly numberToken: number | null;
}[] = Object.freeze([
  Object.freeze({ terrain: 'iron', numberToken: 10 }),    // H00
  Object.freeze({ terrain: 'wool', numberToken: 2 }),     // H01
  Object.freeze({ terrain: 'timber', numberToken: 9 }),   // H02
  Object.freeze({ terrain: 'wheat', numberToken: 12 }),   // H03
  Object.freeze({ terrain: 'granite', numberToken: 6 }),  // H04
  Object.freeze({ terrain: 'wool', numberToken: 4 }),     // H05
  Object.freeze({ terrain: 'granite', numberToken: 10 }), // H06
  Object.freeze({ terrain: 'wheat', numberToken: 9 }),    // H07
  Object.freeze({ terrain: 'timber', numberToken: 11 }),  // H08
  Object.freeze({ terrain: 'barren', numberToken: null }),// H09
  Object.freeze({ terrain: 'timber', numberToken: 3 }),   // H10
  Object.freeze({ terrain: 'iron', numberToken: 8 }),     // H11
  Object.freeze({ terrain: 'timber', numberToken: 8 }),   // H12
  Object.freeze({ terrain: 'iron', numberToken: 3 }),     // H13
  Object.freeze({ terrain: 'wheat', numberToken: 4 }),    // H14
  Object.freeze({ terrain: 'wool', numberToken: 5 }),     // H15
  Object.freeze({ terrain: 'granite', numberToken: 5 }),  // H16
  Object.freeze({ terrain: 'wheat', numberToken: 6 }),    // H17
  Object.freeze({ terrain: 'wool', numberToken: 11 }),    // H18
]);

export const BEGINNER_HARBOR_TYPES: readonly HarborType[] = Object.freeze(
  CATAN_BOARD_TOPOLOGY.harbors.map((h) => h.beginnerType),
);

export function createBeginnerBoard(): {
  readonly hexes: readonly HexState[];
  readonly harbors: readonly HarborState[];
  readonly robberHexIndex: number;
} {
  const hexes: HexState[] = BEGINNER_BOARD_HEXES.map((spec, idx) => ({
    index: idx,
    persistentId: getHexPersistentId(idx),
    terrain: spec.terrain,
    numberToken: spec.numberToken,
  }));
  const harbors: HarborState[] = CATAN_BOARD_TOPOLOGY.harbors.map((h) => ({
    index: h.index,
    persistentId: h.persistentId,
    type: h.beginnerType,
    hexIndex: h.hexIndex,
    side: h.side,
    edgeIndex: h.edgeIndex,
    vertices: h.vertices,
    seaHex: h.seaHex,
  }));
  return { hexes, harbors, robberHexIndex: BEGINNER_ROBBER_HEX_INDEX };
}

/**
 * Generate either the official Beginner fixed board or a Variable balanced
 * board using Mulberry32 Fisher-Yates terrain/harbor shuffles and the official
 * A..R counter-clockwise spiral (provably zero adjacent 6/8 tokens across all
 * 6 x 19 = 114 configurations).
 */
export function generateBoardLayout(
  boardLayout: BoardLayout,
  rngState: number,
): {
  readonly hexes: readonly HexState[];
  readonly harbors: readonly HarborState[];
  readonly robberHexIndex: number;
  readonly rngState: number;
} {
  if (boardLayout === 'beginner') {
    const beginner = createBeginnerBoard();
    return { ...beginner, rngState: rngState >>> 0 };
  }

  // 1. Shuffle 19 terrain tiles
  const terrainDraw = shuffle(TERRAIN_TILE_POOL, rngState);
  let nextRng = terrainDraw.rngState;
  const terrains = terrainDraw.items;

  // 2. Shuffle 9 harbor types
  const harborDraw = shuffle(HARBOR_TYPE_POOL, nextRng);
  nextRng = harborDraw.rngState;
  const harborTypes = harborDraw.items;

  // 3. Pick one of 6 outer spiral corners and assign A..R skipping the barren hex
  const cornerDraw = nextInt(nextRng, SPIRAL_HEX_ORDERS.length);
  nextRng = cornerDraw.rngState;
  const spiralOrder = SPIRAL_HEX_ORDERS[cornerDraw.value]!;

  const tokens: (number | null)[] = Array.from({ length: 19 }, () => null);
  let tokenCursor = 0;
  let robberHexIndex = -1;
  for (const hexIdx of spiralOrder) {
    if (terrains[hexIdx] === 'barren') {
      tokens[hexIdx] = null;
      robberHexIndex = hexIdx;
    } else {
      tokens[hexIdx] = SPIRAL_ALPHABETICAL_TOKENS[tokenCursor]!;
      tokenCursor += 1;
    }
  }
  if (robberHexIndex < 0 || tokenCursor !== SPIRAL_ALPHABETICAL_TOKENS.length) {
    throw new Error('Internal board generation error: barren hex or token count mismatch');
  }

  const hexes: HexState[] = terrains.map((terrain, idx) => ({
    index: idx,
    persistentId: getHexPersistentId(idx),
    terrain,
    numberToken: tokens[idx]!,
  }));

  // Verify non-adjacent 6/8 invariant unconditionally
  if (hasAdjacentRedTokens(hexes)) {
    throw new Error('Internal board generation error: adjacent 6/8 tokens detected');
  }

  const harbors: HarborState[] = CATAN_BOARD_TOPOLOGY.harbors.map((h, idx) => ({
    index: h.index,
    persistentId: h.persistentId,
    type: harborTypes[idx]!,
    hexIndex: h.hexIndex,
    side: h.side,
    edgeIndex: h.edgeIndex,
    vertices: h.vertices,
    seaHex: h.seaHex,
  }));

  return { hexes, harbors, robberHexIndex, rngState: nextRng };
}

export function hasAdjacentRedTokens(hexes: readonly HexState[]): boolean {
  for (const hex of hexes) {
    if (!isRedNumberToken(hex.numberToken)) {
      continue;
    }
    const topo = CATAN_BOARD_TOPOLOGY.hexes[hex.index]!;
    for (const neighborIdx of topo.neighborHexIndices) {
      const neighbor = hexes[neighborIdx]!;
      if (isRedNumberToken(neighbor.numberToken)) {
        return true;
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Exact Simple-Edge Trail Longest Trade Route DFS & Almanac Ownership Rules
// ---------------------------------------------------------------------------

/**
 * Compute the exact length of `playerIndex`'s longest continuous trade route.
 *
 * Rules (Official 5e Almanac):
 * - Simple-edge trail: no road edge may be traversed twice.
 * - Vertices MAY be revisited (e.g., 6-edge cycle + 1-edge tail = length 7).
 * - An opponent's Outpost or Port City at an INTERIOR vertex strictly splits
 *   the road (cannot traverse through it), though it may sit at a trail's
 *   starting or ending endpoint.
 */
export function computePlayerLongestRoad(
  vertices: readonly (VertexBuilding | null)[],
  edges: readonly (PlayerIndex | null)[],
  playerIndex: PlayerIndex,
): number {
  // Gather player's road edges with compact local edge indices 0..k-1 (k <= 15)
  const playerEdges: number[] = [];
  for (let e = 0; e < edges.length; e += 1) {
    if (edges[e] === playerIndex) {
      playerEdges.push(e);
    }
  }
  if (playerEdges.length === 0) {
    return 0;
  }

  // Adjacency per vertex: list of [neighborVertex, localEdgeBit]
  const adj = new Map<number, [number, number][]>();
  for (let localIdx = 0; localIdx < playerEdges.length; localIdx += 1) {
    const edgeIdx = playerEdges[localIdx]!;
    const bit = 1 << localIdx;
    const [v0, v1] = CATAN_BOARD_TOPOLOGY.edges[edgeIdx]!.vertices;
    let list0 = adj.get(v0);
    if (list0 === undefined) {
      list0 = [];
      adj.set(v0, list0);
    }
    list0.push([v1, bit]);

    let list1 = adj.get(v1);
    if (list1 === undefined) {
      list1 = [];
      adj.set(v1, list1);
    }
    list1.push([v0, bit]);
  }

  let best = 0;

  function dfs(currentVertex: number, usedMask: number, depth: number): void {
    if (depth > best) {
      best = depth;
    }
    // Opponent building on an interior vertex strictly terminates traversal
    const bld = vertices[currentVertex];
    if (bld !== null && bld !== undefined && bld.owner !== playerIndex) {
      return;
    }
    const neighbors = adj.get(currentVertex);
    if (neighbors === undefined) {
      return;
    }
    for (let i = 0; i < neighbors.length; i += 1) {
      const [nextVertex, bit] = neighbors[i]!;
      if ((usedMask & bit) === 0) {
        dfs(nextVertex, usedMask | bit, depth + 1);
      }
    }
  }

  for (const neighbors of adj.values()) {
    for (let i = 0; i < neighbors.length; i += 1) {
      const [nextVertex, bit] = neighbors[i]!;
      dfs(nextVertex, bit, 1);
    }
    // If we already matched the maximum possible length (all owned edges), stop early
    if (best === playerEdges.length) {
      return best;
    }
  }

  return best;
}

export interface LongestRoadEvaluation {
  readonly lengthsByPlayer: readonly number[];
  readonly owner: PlayerIndex | null;
  readonly length: number;
}

/**
 * Unified Official 5th Edition Longest Road ownership / split / tie evaluation:
 * 1. `maxLen < 5` -> unowned (`null`, `0`).
 * 2. Unique leader (`leaders.length === 1`) -> immediate transfer to that leader.
 * 3. Tie at `maxLen >= 5` (`leaders.length >= 2`):
 *    - If `prevOwner` is tied at `maxLen`, `prevOwner` KEEPS Longest Trade Route.
 *    - Otherwise, returns to UNOWNED (`null`, `0`) until a unique leader emerges.
 */
export function evaluateLongestRoadAward(
  vertices: readonly (VertexBuilding | null)[],
  edges: readonly (PlayerIndex | null)[],
  playerCount: PlayerCount,
  previousOwner: PlayerIndex | null,
): LongestRoadEvaluation {
  const lengthsByPlayer: number[] = [];
  let maxLen = 0;
  for (let p = 0; p < playerCount; p += 1) {
    const len = computePlayerLongestRoad(vertices, edges, p as PlayerIndex);
    lengthsByPlayer.push(len);
    if (len > maxLen) {
      maxLen = len;
    }
  }

  if (maxLen < LONGEST_ROAD_MIN_LENGTH) {
    return { lengthsByPlayer, owner: null, length: 0 };
  }

  const leaders: PlayerIndex[] = [];
  for (let p = 0; p < playerCount; p += 1) {
    if (lengthsByPlayer[p] === maxLen) {
      leaders.push(p as PlayerIndex);
    }
  }

  if (leaders.length === 1) {
    return { lengthsByPlayer, owner: leaders[0]!, length: maxLen };
  }

  if (previousOwner !== null && lengthsByPlayer[previousOwner] === maxLen) {
    return { lengthsByPlayer, owner: previousOwner, length: maxLen };
  }

  return { lengthsByPlayer, owner: null, length: 0 };
}
