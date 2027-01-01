/**
 * Primary-source formal rules conformance suite for Isles of Casco <->
 * Base 3-4 Player 5th Edition.
 *
 * Drives 100% of static topology/catalog checks and all 78 declarative
 * state-machine transition cases directly from `tests/catan/canonical-catan-5e.json`
 * (shared identically with `rl_catan/tests/test_catan_conformance.py`).
 */

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  BANK_SUPPLY_PER_RESOURCE,
  BASE_MARITIME_TRADE_RATE,
  BEGINNER_BOARD_HEXES,
  BEGINNER_HARBOR_TYPES,
  BEGINNER_ROBBER_HEX_INDEX,
  BUILD_COSTS,
  CATAN_BOARD_TOPOLOGY,
  computePublicVictoryPoints,
  computeTotalVictoryPoints,
  createCatanGame,
  createResourceCounts,
  DEV_CARD_DECK_COUNTS,
  DEV_CARD_PERSISTENT_IDS,
  DEV_CARD_TYPES,
  DEV_DECK_SIZE,
  evaluateLongestRoadAward,
  FULL_DEV_CARD_POOL,
  generateBoardLayout,
  GENERIC_HARBOR_TRADE_RATE,
  getPlayerHarbors,
  HARBOR_COUNTS,
  hasAdjacentRedTokens,
  LARGEST_ARMY_MIN_KNIGHTS,
  LARGEST_ARMY_VICTORY_POINTS,
  LONGEST_ROAD_MIN_LENGTH,
  LONGEST_ROAD_VICTORY_POINTS,
  MAX_CITIES_PER_PLAYER,
  MAX_DOMESTIC_TRADE_OFFERS_PER_TURN,
  MAX_OUTPOSTS_PER_PLAYER,
  MAX_ROADS_PER_PLAYER,
  NUMBER_TOKEN_COUNTS,
  NUMBER_TOKEN_PIPS,
  OFFICIAL_PLAYER_COUNTS,
  PERSISTENT_ID_SCHEMA_VERSION,
  PLAYER_PERSISTENT_IDS,
  RESOURCE_IDS,
  RESOURCE_PERSISTENT_IDS,
  SEVEN_DISCARD_THRESHOLD,
  SPECIFIC_HARBOR_TRADE_RATE,
  SPIRAL_ALPHABETICAL_TOKENS,
  SPIRAL_HEX_ORDERS,
  subtractResources,
  TERRAIN_COUNTS,
  TOTAL_BANK_RESOURCE_CARDS,
  totalResources,
  validateAction,
  VICTORY_POINTS_TO_WIN,
} from '../../../src/catan/engine';
import type {
  CatanAction,
  CatanDevCard,
  CatanGameState,
  CatanPhase,
  DevCardType,
  HarborType,
  HexState,
  PlayableDevCardType,
  PlayerCount,
  PlayerIndex,
  ResourceCounts,
  ResourceId,
  TerrainId,
  VertexBuilding,
} from '../../../src/catan/engine';

// ---------------------------------------------------------------------------
// Load Declarative Spec (`tests/catan/canonical-catan-5e.json`)
// ---------------------------------------------------------------------------

interface CanonicalCaseGiven {
  readonly playerCount: PlayerCount;
  readonly phase: CatanPhase;
  readonly activePlayerIndex?: PlayerIndex;
  readonly turnNumber?: number;
  readonly robberHexIndex?: number;
  readonly domesticTradeOffersThisTurn?: number;
  readonly rngState?: number;
  readonly diceSequence?: readonly (readonly [number, number])[];
  readonly outposts?: Readonly<Record<string, readonly number[]>>;
  readonly cities?: Readonly<Record<string, readonly number[]>>;
  readonly roads?: Readonly<Record<string, readonly number[]>>;
  readonly hands?: Readonly<Record<string, Partial<ResourceCounts>>>;
  readonly unplayedDevCards?: Readonly<
    Record<string, readonly { readonly type: DevCardType; readonly boughtTurn: number }[]>
  >;
  readonly playedKnights?: Readonly<Record<string, number>>;
  readonly devDeckTop?: readonly DevCardType[];
  readonly longestRoadOwner?: PlayerIndex | null;
  readonly largestArmyOwner?: PlayerIndex | null;
}

interface CanonicalCaseStep {
  readonly action: CatanAction;
  readonly actorIndex?: PlayerIndex;
  readonly expectIllegal?: boolean;
}

interface CanonicalPlayerExpect {
  readonly resources?: ResourceCounts;
  readonly outpostsBuilt?: number;
  readonly citiesBuilt?: number;
  readonly roadsBuilt?: number;
  readonly playedKnights?: number;
  readonly unplayedDevCount?: number;
  readonly longestRoadLength?: number;
  readonly hasLongestRoad?: boolean;
  readonly hasLargestArmy?: boolean;
  readonly publicVictoryPoints?: number;
  readonly totalVictoryPoints?: number;
  readonly harborsInclude?: readonly HarborType[];
}

interface CanonicalCaseExpect {
  readonly phase?: CatanPhase;
  readonly activePlayerIndex?: PlayerIndex;
  readonly turnNumber?: number;
  readonly robberHexIndex?: number;
  readonly promptQueueLength?: number;
  readonly topPromptKind?: string;
  readonly devCardPlayedThisTurn?: boolean;
  readonly devDeckRemaining?: number;
  readonly longestRoadOwner?: PlayerIndex | null;
  readonly longestRoadLength?: number;
  readonly largestArmyOwner?: PlayerIndex | null;
  readonly largestArmySize?: number;
  readonly outcomeStatus?: 'ongoing' | 'won';
  readonly winnerIndex?: PlayerIndex;
  readonly bank?: ResourceCounts;
  readonly players?: Readonly<Record<string, CanonicalPlayerExpect>>;
}

interface CanonicalCase {
  readonly id: string;
  readonly category: string;
  readonly source: string;
  readonly given: CanonicalCaseGiven;
  readonly steps: readonly CanonicalCaseStep[];
  readonly expect: CanonicalCaseExpect;
}

interface CanonicalSpec {
  readonly schemaVersion: number;
  readonly persistentIdSchemaVersion: number;
  readonly setup: {
    readonly supportedOfficialPlayerCounts: readonly number[];
    readonly bankSupplyPerResource: number;
    readonly totalBankResourceCards: number;
    readonly maxRoadsPerPlayer: number;
    readonly maxOutpostsPerPlayer: number;
    readonly maxCitiesPerPlayer: number;
    readonly devDeckSize: number;
    readonly victoryPointsToWin: number;
    readonly sevenDiscardThreshold: number;
    readonly longestRoadMinLength: number;
    readonly longestRoadVictoryPoints: number;
    readonly largestArmyMinKnights: number;
    readonly largestArmyVictoryPoints: number;
    readonly maxDomesticTradeOffersPerTurn: number;
    readonly baseMaritimeTradeRate: number;
    readonly genericHarborTradeRate: number;
    readonly specificHarborTradeRate: number;
    readonly buildCosts: Readonly<Record<string, ResourceCounts>>;
    readonly terrainCounts: Readonly<Record<TerrainId, number>>;
    readonly harborCounts: Readonly<Record<HarborType, number>>;
    readonly numberTokenCounts: Readonly<Record<string, number>>;
    readonly numberTokenPips: Readonly<Record<string, number>>;
    readonly spiralAlphabeticalTokens: readonly number[];
  };
  readonly resources: readonly {
    readonly index: number;
    readonly persistentId: string;
    readonly id: ResourceId;
    readonly hexCount: number;
    readonly bankSupply: number;
  }[];
  readonly devCardTypes: readonly {
    readonly index: number;
    readonly persistentId: string;
    readonly id: DevCardType;
    readonly count: number;
  }[];
  readonly playerSlots: readonly { readonly index: number; readonly persistentId: string }[];
  readonly topology: {
    readonly orientation: 'pointy_top';
    readonly expectedInvariants: {
      readonly hexCount: number;
      readonly vertexCount: number;
      readonly edgeCount: number;
      readonly harborCount: number;
      readonly coastalEdgeCount: number;
      readonly interiorEdgeCount: number;
      readonly harborVertexCount: number;
      readonly vertexDegreeDistribution: Readonly<Record<string, number>>;
      readonly vertexHexCountDistribution: Readonly<Record<string, number>>;
    };
    readonly hexes: readonly {
      readonly index: number;
      readonly persistentId: string;
      readonly q: number;
      readonly r: number;
      readonly s: number;
      readonly vertexIndices: readonly number[];
      readonly edgeIndices: readonly number[];
      readonly neighborHexIndices: readonly number[];
    }[];
    readonly vertices: readonly {
      readonly index: number;
      readonly persistentId: string;
      readonly latticeX: number;
      readonly latticeY: number;
      readonly adjacentVertexIndices: readonly number[];
      readonly incidentEdgeIndices: readonly number[];
      readonly adjacentHexIndices: readonly number[];
      readonly harborIndex: number | null;
    }[];
    readonly edges: readonly {
      readonly index: number;
      readonly persistentId: string;
      readonly vertices: readonly [number, number];
      readonly adjacentHexIndices: readonly number[];
      readonly isCoastal: boolean;
      readonly harborIndex: number | null;
    }[];
    readonly harbors: readonly {
      readonly index: number;
      readonly persistentId: string;
      readonly hexIndex: number;
      readonly side: string;
      readonly edgeIndex: number;
      readonly vertices: readonly [number, number];
      readonly seaHex: readonly [number, number];
      readonly beginnerType: HarborType;
    }[];
    readonly spiralOrders: readonly (readonly number[])[];
  };
  readonly beginnerBoard: {
    readonly robberHexIndex: number;
    readonly hexes: readonly {
      readonly hexIndex: number;
      readonly terrain: TerrainId;
      readonly numberToken: number | null;
    }[];
    readonly harborTypes: readonly HarborType[];
  };
  readonly cases: readonly CanonicalCase[];
}

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const SPEC_PATH = join(THIS_DIR, '..', 'canonical-catan-5e.json');
const SPEC: CanonicalSpec = JSON.parse(readFileSync(SPEC_PATH, 'utf8')) as CanonicalSpec;

// ---------------------------------------------------------------------------
// Fixture Builder Implementing `fixtureContract`
// ---------------------------------------------------------------------------

function buildStateFromGiven(given: CanonicalCaseGiven): CatanGameState {
  const base = createCatanGame({
    seed: 42,
    playerCount: given.playerCount,
    boardLayout: 'beginner',
  }).state;

  const vertices: (VertexBuilding | null)[] = Array.from({ length: 54 }, () => null);
  const edges: (PlayerIndex | null)[] = Array.from({ length: 72 }, () => null);

  for (let p = 0; p < given.playerCount; p += 1) {
    const key = String(p);
    const seat = p as PlayerIndex;
    for (const v of given.outposts?.[key] ?? []) {
      vertices[v] = { owner: seat, kind: 'outpost' };
    }
    for (const v of given.cities?.[key] ?? []) {
      vertices[v] = { owner: seat, kind: 'port_city' };
    }
    for (const e of given.roads?.[key] ?? []) {
      edges[e] = seat;
    }
  }

  let bank = createResourceCounts({
    timber: BANK_SUPPLY_PER_RESOURCE,
    granite: BANK_SUPPLY_PER_RESOURCE,
    wool: BANK_SUPPLY_PER_RESOURCE,
    wheat: BANK_SUPPLY_PER_RESOURCE,
    iron: BANK_SUPPLY_PER_RESOURCE,
  });
  const hands: ResourceCounts[] = [];
  for (let p = 0; p < given.playerCount; p += 1) {
    const h = createResourceCounts(given.hands?.[String(p)]);
    hands.push(h);
    bank = subtractResources(bank, h);
  }

  const pool = [...FULL_DEV_CARD_POOL];
  const takeFromPool = (dt: DevCardType): void => {
    const idx = pool.indexOf(dt);
    if (idx < 0) {
      throw new Error(`Conformance fixture exceeded 25-card pool for ${dt}`);
    }
    pool.splice(idx, 1);
  };

  let serial = 1;
  const unplayedByPlayer: CatanDevCard[][] = [];
  const playedByPlayer: PlayableDevCardType[][] = [];

  for (let p = 0; p < given.playerCount; p += 1) {
    const key = String(p);
    const unplayed: CatanDevCard[] = [];
    for (const item of given.unplayedDevCards?.[key] ?? []) {
      takeFromPool(item.type);
      unplayed.push({ id: `fix_dev_${String(serial)}`, type: item.type, boughtTurn: item.boughtTurn });
      serial += 1;
    }
    unplayedByPlayer.push(unplayed);

    const knights = given.playedKnights?.[key] ?? 0;
    const played: PlayableDevCardType[] = [];
    for (let k = 0; k < knights; k += 1) {
      takeFromPool('coast_guard');
      played.push('coast_guard');
    }
    playedByPlayer.push(played);
  }

  const topDeck: DevCardType[] = [];
  for (const dt of given.devDeckTop ?? []) {
    takeFromPool(dt);
    topDeck.push(dt);
  }
  const devDeck: readonly DevCardType[] = [...topDeck, ...pool];

  // Recompute Longest Road respecting `given.longestRoadOwner` as prior holder
  const lrEval = evaluateLongestRoadAward(
    vertices,
    edges,
    given.playerCount,
    given.longestRoadOwner ?? null,
  );

  // Largest Army from `given.largestArmyOwner` or inferred from `playedKnights >= 3`
  let largestArmyOwner: PlayerIndex | null = given.largestArmyOwner ?? null;
  let largestArmySize = 0;
  if (largestArmyOwner !== null) {
    largestArmySize = playedByPlayer[largestArmyOwner]!.length;
  } else {
    let bestK = LARGEST_ARMY_MIN_KNIGHTS - 1;
    for (let p = 0; p < given.playerCount; p += 1) {
      const k = playedByPlayer[p]!.length;
      if (k > bestK) {
        bestK = k;
        largestArmyOwner = p as PlayerIndex;
        largestArmySize = k;
      }
    }
  }

  const players = base.players.map((pl, idx) => {
    const seat = idx as PlayerIndex;
    const outpostsBuilt = vertices.filter((b) => b?.owner === seat && b.kind === 'outpost').length;
    const citiesBuilt = vertices.filter((b) => b?.owner === seat && b.kind === 'port_city').length;
    const roadsBuilt = edges.filter((e) => e === seat).length;
    const hasLongestRoad = lrEval.owner === seat;
    const hasLargestArmy = largestArmyOwner === seat;
    const harbors = getPlayerHarbors(vertices, base.harbors, seat);
    const res = hands[idx]!;
    const unplayed = unplayedByPlayer[idx]!;
    const played = playedByPlayer[idx]!;
    return {
      ...pl,
      resources: res,
      resourceCount: totalResources(res),
      unplayedDevCards: unplayed,
      unplayedDevCount: unplayed.length,
      playedDevCards: played,
      playedKnights: played.length,
      roadsBuilt,
      outpostsBuilt,
      citiesBuilt,
      longestRoadLength: lrEval.lengthsByPlayer[idx]!,
      hasLongestRoad,
      hasLargestArmy,
      harbors,
      publicVictoryPoints: computePublicVictoryPoints(
        outpostsBuilt,
        citiesBuilt,
        hasLongestRoad,
        hasLargestArmy,
      ),
    };
  });

  const activePlayerIndex = given.activePlayerIndex ?? 0;
  const isSetup = given.phase === 'setup_round_1' || given.phase === 'setup_round_2';
  const defaultTurnNumber = isSetup ? 0 : 5;

  const state: CatanGameState = {
    ...base,
    rngState: given.rngState ?? base.rngState,
    turnNumber: given.turnNumber ?? defaultTurnNumber,
    phase: given.phase,
    activePlayerIndex,
    vertices,
    edges,
    robberHexIndex: given.robberHexIndex ?? base.robberHexIndex,
    bank,
    devDeck,
    devDeckRemaining: devDeck.length,
    nextDevCardSerial: serial,
    players,
    longestRoadOwner: lrEval.owner,
    longestRoadLength: lrEval.length,
    largestArmyOwner,
    largestArmySize,
    domesticTradeOffersThisTurn: given.domesticTradeOffersThisTurn ?? 0,
    promptQueue: isSetup ? [{ kind: 'setup_outpost', playerIndex: activePlayerIndex }] : [],
  };

  assertInvariants(state);
  return state;
}

// ---------------------------------------------------------------------------
// 1. Static Tables, Persistent IDs & Exact Planar Topology Verification
// ---------------------------------------------------------------------------

describe('Canonical Base 3-4P 5th Edition Static Tables & Topology', () => {
  it('matches every numeric setup constant, cost, and deck distribution', () => {
    expect(SPEC.schemaVersion).toBe(1);
    expect(PERSISTENT_ID_SCHEMA_VERSION).toBe(SPEC.persistentIdSchemaVersion);
    expect(OFFICIAL_PLAYER_COUNTS).toEqual(SPEC.setup.supportedOfficialPlayerCounts);
    expect(BANK_SUPPLY_PER_RESOURCE).toBe(SPEC.setup.bankSupplyPerResource);
    expect(TOTAL_BANK_RESOURCE_CARDS).toBe(SPEC.setup.totalBankResourceCards);
    expect(MAX_ROADS_PER_PLAYER).toBe(SPEC.setup.maxRoadsPerPlayer);
    expect(MAX_OUTPOSTS_PER_PLAYER).toBe(SPEC.setup.maxOutpostsPerPlayer);
    expect(MAX_CITIES_PER_PLAYER).toBe(SPEC.setup.maxCitiesPerPlayer);
    expect(DEV_DECK_SIZE).toBe(SPEC.setup.devDeckSize);
    expect(VICTORY_POINTS_TO_WIN).toBe(SPEC.setup.victoryPointsToWin);
    expect(SEVEN_DISCARD_THRESHOLD).toBe(SPEC.setup.sevenDiscardThreshold);
    expect(LONGEST_ROAD_MIN_LENGTH).toBe(SPEC.setup.longestRoadMinLength);
    expect(LONGEST_ROAD_VICTORY_POINTS).toBe(SPEC.setup.longestRoadVictoryPoints);
    expect(LARGEST_ARMY_MIN_KNIGHTS).toBe(SPEC.setup.largestArmyMinKnights);
    expect(LARGEST_ARMY_VICTORY_POINTS).toBe(SPEC.setup.largestArmyVictoryPoints);
    expect(MAX_DOMESTIC_TRADE_OFFERS_PER_TURN).toBe(SPEC.setup.maxDomesticTradeOffersPerTurn);
    expect(BASE_MARITIME_TRADE_RATE).toBe(SPEC.setup.baseMaritimeTradeRate);
    expect(GENERIC_HARBOR_TRADE_RATE).toBe(SPEC.setup.genericHarborTradeRate);
    expect(SPECIFIC_HARBOR_TRADE_RATE).toBe(SPEC.setup.specificHarborTradeRate);

    expect(BUILD_COSTS).toEqual(SPEC.setup.buildCosts);
    expect(TERRAIN_COUNTS).toEqual(SPEC.setup.terrainCounts);
    expect(HARBOR_COUNTS).toEqual(SPEC.setup.harborCounts);
    expect(SPIRAL_ALPHABETICAL_TOKENS).toEqual(SPEC.setup.spiralAlphabeticalTokens);

    for (const [k, v] of Object.entries(SPEC.setup.numberTokenCounts)) {
      expect(NUMBER_TOKEN_COUNTS[Number(k)]).toBe(v);
    }
    for (const [k, v] of Object.entries(SPEC.setup.numberTokenPips)) {
      expect(NUMBER_TOKEN_PIPS[Number(k)]).toBe(v);
    }

    SPEC.resources.forEach((res) => {
      expect(RESOURCE_IDS[res.index]).toBe(res.id);
      expect(RESOURCE_PERSISTENT_IDS[res.id]).toBe(res.persistentId);
    });
    SPEC.devCardTypes.forEach((dt) => {
      expect(DEV_CARD_TYPES[dt.index]).toBe(dt.id);
      expect(DEV_CARD_PERSISTENT_IDS[dt.id]).toBe(dt.persistentId);
      expect(DEV_CARD_DECK_COUNTS[dt.id]).toBe(dt.count);
    });
    SPEC.playerSlots.forEach((slot) => {
      expect(PLAYER_PERSISTENT_IDS[slot.index]).toBe(slot.persistentId);
    });
  });

  it('matches all 19 hexes, 54 vertices, 72 edges, 9 harbors, and 6 spirals 1:1', () => {
    const topo = CATAN_BOARD_TOPOLOGY;
    const inv = SPEC.topology.expectedInvariants;
    expect(topo.orientation).toBe(SPEC.topology.orientation);
    expect(topo.hexes).toHaveLength(inv.hexCount);
    expect(topo.vertices).toHaveLength(inv.vertexCount);
    expect(topo.edges).toHaveLength(inv.edgeCount);
    expect(topo.harbors).toHaveLength(inv.harborCount);
    expect(topo.edges.filter((e) => e.isCoastal)).toHaveLength(inv.coastalEdgeCount);
    expect(topo.edges.filter((e) => !e.isCoastal)).toHaveLength(inv.interiorEdgeCount);
    expect(topo.vertices.filter((v) => v.harborIndex !== null)).toHaveLength(inv.harborVertexCount);

    // Degree & hex-touch distributions
    const degDist: Record<string, number> = {};
    const hexTouchDist: Record<string, number> = {};
    for (const v of topo.vertices) {
      const d = String(v.adjacentVertexIndices.length);
      degDist[d] = (degDist[d] ?? 0) + 1;
      const h = String(v.adjacentHexIndices.length);
      hexTouchDist[h] = (hexTouchDist[h] ?? 0) + 1;
    }
    expect(degDist).toEqual(inv.vertexDegreeDistribution);
    expect(hexTouchDist).toEqual(inv.vertexHexCountDistribution);

    // Exact element-by-element match on hexes, vertices, edges, harbors, spirals
    SPEC.topology.hexes.forEach((sh, i) => {
      const h = topo.hexes[i]!;
      expect(h.index).toBe(sh.index);
      expect(h.persistentId).toBe(sh.persistentId);
      expect([h.q, h.r, h.s]).toEqual([sh.q, sh.r, sh.s]);
      expect(h.vertexIndices).toEqual(sh.vertexIndices);
      expect(h.edgeIndices).toEqual(sh.edgeIndices);
      expect(h.neighborHexIndices).toEqual(sh.neighborHexIndices);
    });

    SPEC.topology.vertices.forEach((sv, i) => {
      const v = topo.vertices[i]!;
      expect(v.index).toBe(sv.index);
      expect(v.persistentId).toBe(sv.persistentId);
      expect([v.latticeX, v.latticeY]).toEqual([sv.latticeX, sv.latticeY]);
      expect(v.adjacentVertexIndices).toEqual(sv.adjacentVertexIndices);
      expect(v.incidentEdgeIndices).toEqual(sv.incidentEdgeIndices);
      expect(v.adjacentHexIndices).toEqual(sv.adjacentHexIndices);
      expect(v.harborIndex).toBe(sv.harborIndex);
    });

    SPEC.topology.edges.forEach((se, i) => {
      const e = topo.edges[i]!;
      expect(e.index).toBe(se.index);
      expect(e.persistentId).toBe(se.persistentId);
      expect(e.vertices).toEqual(se.vertices);
      expect(e.adjacentHexIndices).toEqual(se.adjacentHexIndices);
      expect(e.isCoastal).toBe(se.isCoastal);
      expect(e.harborIndex).toBe(se.harborIndex);
    });

    SPEC.topology.harbors.forEach((sp, i) => {
      const p = topo.harbors[i]!;
      expect(p.index).toBe(sp.index);
      expect(p.persistentId).toBe(sp.persistentId);
      expect(p.hexIndex).toBe(sp.hexIndex);
      expect(p.side).toBe(sp.side);
      expect(p.edgeIndex).toBe(sp.edgeIndex);
      expect(p.vertices).toEqual(sp.vertices);
      expect(p.seaHex).toEqual(sp.seaHex);
      expect(p.beginnerType).toBe(sp.beginnerType);
    });

    expect(SPIRAL_HEX_ORDERS).toEqual(SPEC.topology.spiralOrders);
  });

  it('matches Beginner Board layout and proves zero adjacent 6/8 across all 6x19=114 variable spiral configs', () => {
    expect(BEGINNER_ROBBER_HEX_INDEX).toBe(SPEC.beginnerBoard.robberHexIndex);
    expect(BEGINNER_HARBOR_TYPES).toEqual(SPEC.beginnerBoard.harborTypes);
    SPEC.beginnerBoard.hexes.forEach((sh) => {
      const b = BEGINNER_BOARD_HEXES[sh.hexIndex]!;
      expect(b.terrain).toBe(sh.terrain);
      expect(b.numberToken).toBe(sh.numberToken);
    });

    // Exhaustive mathematical verification over all 6 corners x 19 barren positions = 114 configs
    let checked = 0;
    for (const spiral of SPIRAL_HEX_ORDERS) {
      for (let barrenIdx = 0; barrenIdx < 19; barrenIdx += 1) {
        const hexes: HexState[] = Array.from({ length: 19 }, (_, idx) => ({
          index: idx,
          persistentId: CATAN_BOARD_TOPOLOGY.hexes[idx]!.persistentId,
          terrain: idx === barrenIdx ? 'barren' : 'timber',
          numberToken: null,
        }));
        let cursor = 0;
        for (const hIdx of spiral) {
          if (hIdx !== barrenIdx) {
            hexes[hIdx] = { ...hexes[hIdx]!, numberToken: SPIRAL_ALPHABETICAL_TOKENS[cursor]! };
            cursor += 1;
          }
        }
        expect(cursor).toBe(18);
        expect(hasAdjacentRedTokens(hexes)).toBe(false);
        checked += 1;
      }
    }
    expect(checked).toBe(114);

    // Also verify 50 seeded Variable boards directly via generateBoardLayout
    for (let seed = 1; seed <= 50; seed += 1) {
      const board = generateBoardLayout('variable', seed);
      expect(hasAdjacentRedTokens(board.hexes)).toBe(false);
      expect(board.hexes[board.robberHexIndex]!.terrain).toBe('barren');
      expect(board.hexes[board.robberHexIndex]!.numberToken).toBeNull();
    }
  });
});

// ---------------------------------------------------------------------------
// 2. All 78 Declarative Edge-Case Transition Tests
// ---------------------------------------------------------------------------

describe(`Canonical Base 3-4P 5th Edition Conformance Cases (${String(SPEC.cases.length)} cases)`, () => {
  for (const testCase of SPEC.cases) {
    it(`[${testCase.category}] ${testCase.id}`, () => {
      let state = buildStateFromGiven(testCase.given);

      for (const step of testCase.steps) {
        if (step.expectIllegal) {
          const err = validateAction(state, step.action, step.actorIndex);
          expect(
            err,
            `Expected action ${JSON.stringify(step.action)} (actor=${String(step.actorIndex)}) to be ILLEGAL in ${testCase.id}`,
          ).not.toBeNull();
          expect(() => applyAction(state, step.action, step.actorIndex)).toThrow();
        } else {
          const err = validateAction(state, step.action, step.actorIndex);
          expect(
            err,
            `Expected action ${JSON.stringify(step.action)} to be LEGAL in ${testCase.id}, got: ${String(err)}`,
          ).toBeNull();
          const res = applyAction(state, step.action, step.actorIndex);
          state = res.state;
          assertInvariants(state);
        }
      }

      const exp = testCase.expect;
      if (exp.phase !== undefined) expect(state.phase).toBe(exp.phase);
      if (exp.activePlayerIndex !== undefined) {
        expect(state.activePlayerIndex).toBe(exp.activePlayerIndex);
      }
      if (exp.turnNumber !== undefined) expect(state.turnNumber).toBe(exp.turnNumber);
      if (exp.robberHexIndex !== undefined) expect(state.robberHexIndex).toBe(exp.robberHexIndex);
      if (exp.promptQueueLength !== undefined) {
        expect(state.promptQueue).toHaveLength(exp.promptQueueLength);
      }
      if (exp.topPromptKind !== undefined) {
        expect(state.promptQueue[0]?.kind).toBe(exp.topPromptKind);
      }
      if (exp.devCardPlayedThisTurn !== undefined) {
        expect(state.devCardPlayedThisTurn).toBe(exp.devCardPlayedThisTurn);
      }
      if (exp.devDeckRemaining !== undefined) {
        expect(state.devDeckRemaining).toBe(exp.devDeckRemaining);
      }
      if (exp.longestRoadOwner !== undefined) {
        expect(state.longestRoadOwner).toBe(exp.longestRoadOwner);
      }
      if (exp.longestRoadLength !== undefined) {
        expect(state.longestRoadLength).toBe(exp.longestRoadLength);
      }
      if (exp.largestArmyOwner !== undefined) {
        expect(state.largestArmyOwner).toBe(exp.largestArmyOwner);
      }
      if (exp.largestArmySize !== undefined) {
        expect(state.largestArmySize).toBe(exp.largestArmySize);
      }
      if (exp.outcomeStatus !== undefined) {
        expect(state.outcome.status).toBe(exp.outcomeStatus);
      }
      if (exp.winnerIndex !== undefined) {
        expect(state.outcome.status === 'won' ? state.outcome.winnerIndex : null).toBe(
          exp.winnerIndex,
        );
      }
      if (exp.bank !== undefined) {
        expect(state.bank).toEqual(exp.bank);
      }
      if (exp.players !== undefined) {
        for (const [seatStr, pExp] of Object.entries(exp.players)) {
          const seat = Number(seatStr) as PlayerIndex;
          const pl = state.players[seat]!;
          if (pExp.resources !== undefined) expect(pl.resources).toEqual(pExp.resources);
          if (pExp.outpostsBuilt !== undefined) expect(pl.outpostsBuilt).toBe(pExp.outpostsBuilt);
          if (pExp.citiesBuilt !== undefined) expect(pl.citiesBuilt).toBe(pExp.citiesBuilt);
          if (pExp.roadsBuilt !== undefined) expect(pl.roadsBuilt).toBe(pExp.roadsBuilt);
          if (pExp.playedKnights !== undefined) expect(pl.playedKnights).toBe(pExp.playedKnights);
          if (pExp.unplayedDevCount !== undefined) {
            expect(pl.unplayedDevCount).toBe(pExp.unplayedDevCount);
          }
          if (pExp.longestRoadLength !== undefined) {
            expect(pl.longestRoadLength).toBe(pExp.longestRoadLength);
          }
          if (pExp.hasLongestRoad !== undefined) {
            expect(pl.hasLongestRoad).toBe(pExp.hasLongestRoad);
          }
          if (pExp.hasLargestArmy !== undefined) {
            expect(pl.hasLargestArmy).toBe(pExp.hasLargestArmy);
          }
          if (pExp.publicVictoryPoints !== undefined) {
            expect(pl.publicVictoryPoints).toBe(pExp.publicVictoryPoints);
          }
          if (pExp.totalVictoryPoints !== undefined) {
            expect(computeTotalVictoryPoints(state, seat)).toBe(pExp.totalVictoryPoints);
          }
          if (pExp.harborsInclude !== undefined) {
            for (const h of pExp.harborsInclude) {
              expect(pl.harbors).toContain(h);
            }
          }
        }
      }
    });
  }
});
