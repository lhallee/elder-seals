/**
 * Complete Public-Info Ego-Centric Featurizer for Isles of Casco (Catan 5e).
 *
 * Exact zero-dependency TypeScript mirror of `rl_catan/sim/featurizer.py`
 * (`featurize_public_row` + `reconstruct_public_beliefs_row`) and static graph
 * topology exports (`HEX_DIST`, `HEX_ADJ_MATRIX`, `VERTEX_ALL_PAIRS_DIST`,
 * `VERTEX_ADJ_MATRIX`) for Graphormer shortest-path attention bias.
 *
 * STRICT 0.0 HIDDEN-INFORMATION LEAKAGE GUARANTEE:
 * - NEVER reads opponent hands (`players[p].resources` for `p !== ego`),
 *   opponent hidden Dev/VP cards (`players[p].unplayedDevCards` for `p !== ego`),
 *   `state.devDeck` (exact deck order), `state.seed`, or `state.rngState`.
 * - For opponents, reads ONLY public counts (`resourceCount`, `unplayedDevCount`,
 *   `playedKnights`, `playedDevCards`, `roadsBuilt`, `outpostsBuilt`, `citiesBuilt`,
 *   `longestRoadLength`, `hasLongestRoad`, `hasLargestArmy`, `harbors`,
 *   `publicVictoryPoints`) plus strictly-public card-counting beliefs reconstructed
 *   deterministically from `state.publicHistory`, `state.bank`, and `resourceCount`.
 * - For ego (`ego = getActingPlayerIndex(state)`), reads own exact `resources` and
 *   own exact `unplayedDevCards` (split by `boughtTurn < turnNumber`).
 */

import { getActingPlayerIndex, getLegalActions } from '../engine/actions';
import { CATAN_BOARD_TOPOLOGY, HEX_DISTANCE_MATRIX } from '../engine/board';
import {
  BANK_SUPPLY_PER_RESOURCE,
  BUILD_COSTS,
  DEV_DECK_SIZE,
  getNumberTokenPips,
  hasResources,
} from '../engine/catalog';
import {
  getMaritimeTradeRate,
  isRoadEdgeConnectedForPlayer,
  obeysDistanceRule,
} from '../engine/invariants';
import {
  DEV_CARD_TYPES,
  EDGE_COUNT,
  HARBOR_TYPES,
  HEX_COUNT,
  RESOURCE_IDS,
  VERTEX_COUNT,
} from '../engine/persistentIds';
import type {
  CatanAction,
  CatanActionType,
  CatanGameState,
  CatanPhase,
  CatanPendingPrompt,
  DevCardType,
  HarborType,
  PlayerIndex,
  ResourceCounts,
  ResourceId,
  TerrainId,
  VertexBuilding,
} from '../engine/types';

// ---------------------------------------------------------------------------
// Locked Schema Constants & Vocabularies (1:1 with rl_catan/sim/featurizer.py)
// ---------------------------------------------------------------------------

export const NUM_HEXES = 19;
export const NUM_VERTICES = 54;
export const NUM_EDGES = 72;
export const NUM_RESOURCES = 5;
export const NUM_TERRAINS = 6;
export const NUM_DEV_TYPES = 5;
export const MAX_PLAYERS = 4;

export const HEX_PAD = 19;
export const VERTEX_PAD = 54;
export const EDGE_PAD = 72;
export const RES_PAD = 5;
export const DEV_PAD = 5;
export const HARBOR_NONE = 6;
export const PLAYER_REL_PAD = 4;
export const NUM_ACTION_TYPES = 24;
export const ACTION_TYPE_PAD = 24;
export const NUM_PROMPT_KINDS = 10;
export const NUM_HIST_KINDS = 14;

export const HEX_CAT_DIM = 4;
export const HEX_CAT_VOCABS: readonly number[] = [19, 6, 13, 2];
export const HEX_DENSE_DIM = 14;

export const VTX_CAT_DIM = 5;
export const VTX_CAT_VOCABS: readonly number[] = [54, 5, 3, 7, 2];
export const VTX_DENSE_DIM = 16;

export const EDGE_CAT_DIM = 4;
export const EDGE_CAT_VOCABS: readonly number[] = [72, 5, 2, 2];
export const EDGE_DENSE_DIM = 8;

export const PLAYER_CAT_DIM = 4;
export const PLAYER_CAT_VOCABS: readonly number[] = [5, 2, 2, 2];
export const PLAYER_DENSE_DIM = 34;

export const HIST_MAX_LEN = 32;
export const HIST_CAT_DIM = 4;
export const HIST_CAT_VOCABS: readonly number[] = [14, 5, 6, 73];
export const HIST_DENSE_DIM = 8;

export const GLOBAL_CAT_DIM = 5;
export const GLOBAL_CAT_VOCABS: readonly number[] = [2, 2, 5, 10, 5];
export const GLOBAL_DENSE_DIM = 52;

export const ACT_CAT_DIM = 7;
export const ACT_CAT_VOCABS: readonly number[] = [25, 20, 55, 73, 6, 6, 5];
export const ACT_DENSE_DIM = 20;

export const PUBLIC_OBS_KEYS = [
  'hex_cat',
  'hex_dense',
  'vtx_cat',
  'vtx_dense',
  'edge_cat',
  'edge_dense',
  'player_cat',
  'player_dense',
  'hist_cat',
  'hist_dense',
  'hist_mask',
  'global_cat',
  'global_dense',
  'act_cat',
  'act_dense',
  'legal_mask',
] as const;

// ---------------------------------------------------------------------------
// Canonical Index Lookups
// ---------------------------------------------------------------------------

const RESOURCE_TO_IDX: Readonly<Record<ResourceId, number>> = {
  timber: 0,
  granite: 1,
  wool: 2,
  wheat: 3,
  iron: 4,
};

const TERRAIN_TO_IDX: Readonly<Record<TerrainId, number>> = {
  timber: 0,
  granite: 1,
  wool: 2,
  wheat: 3,
  iron: 4,
  barren: 5,
};

const HARBOR_TYPE_TO_IDX: Readonly<Record<HarborType, number>> = {
  generic: 0,
  timber: 1,
  granite: 2,
  wool: 3,
  wheat: 4,
  iron: 5,
};

const DEV_TYPE_TO_IDX: Readonly<Record<DevCardType, number>> = {
  coast_guard: 0,
  maritime_charter: 1,
  road_works: 2,
  bountiful_catch: 3,
  harbor_monopoly: 4,
};

const PHASE_TO_IDX: Readonly<Record<CatanPhase, number>> = {
  setup_round_1: 0,
  setup_round_2: 1,
  pre_roll: 2,
  main: 3,
  finished: 4,
};

const PROMPT_KIND_TO_IDX: Readonly<Record<CatanPendingPrompt['kind'], number>> = {
  setup_outpost: 1,
  setup_road: 2,
  discard_seven: 3,
  move_robber: 4,
  steal_resource: 5,
  road_building: 6,
  year_of_plenty: 7,
  trade_response: 8,
  trade_confirm: 9,
};

const ACTION_TYPE_TO_IDX: Readonly<Record<CatanActionType, number>> = {
  place_setup_outpost: 0,
  place_setup_road: 1,
  roll_dice: 2,
  discard_resource: 3,
  move_robber: 4,
  steal_resource: 5,
  maritime_trade: 6,
  propose_trade: 7,
  accept_trade: 8,
  decline_trade: 9,
  counter_trade: 10,
  confirm_trade: 11,
  cancel_trade: 12,
  build_road: 13,
  build_outpost: 14,
  build_city: 15,
  buy_dev_card: 16,
  play_coast_guard: 17,
  play_road_works: 18,
  place_road_building_road: 19,
  play_bountiful_catch: 20,
  take_year_of_plenty_resource: 21,
  play_harbor_monopoly: 22,
  end_turn: 23,
};

const COST_VECS: Readonly<{
  readonly road: readonly number[];
  readonly outpost: readonly number[];
  readonly port_city: readonly number[];
  readonly dev_card: readonly number[];
}> = {
  road: [1, 1, 0, 0, 0],
  outpost: [1, 1, 1, 1, 0],
  port_city: [0, 0, 0, 2, 3],
  dev_card: [0, 0, 1, 1, 1],
};

// ---------------------------------------------------------------------------
// Precomputed Static Graph Topology Matrices (Graphormer Attention Bias)
// ---------------------------------------------------------------------------

function buildStaticGraphMatrices(): {
  readonly hexDist: Int32Array;
  readonly hexAdjMatrix: Int32Array;
  readonly vertexAllPairsDist: Int32Array;
  readonly vertexAdjMatrix: Int32Array;
  readonly edgeAdjEdges: readonly (readonly number[])[];
} {
  const hexDist = new Int32Array(NUM_HEXES * NUM_HEXES);
  const hexAdjMatrix = new Int32Array(NUM_HEXES * NUM_HEXES);
  for (let i = 0; i < NUM_HEXES; i += 1) {
    for (let j = 0; j < NUM_HEXES; j += 1) {
      const d = HEX_DISTANCE_MATRIX[i]![j]!;
      hexDist[i * NUM_HEXES + j] = d;
      hexAdjMatrix[i * NUM_HEXES + j] = d === 1 ? 1 : 0;
    }
  }

  const vertexAllPairsDist = new Int32Array(NUM_VERTICES * NUM_VERTICES);
  vertexAllPairsDist.fill(99);
  const vertexAdjMatrix = new Int32Array(NUM_VERTICES * NUM_VERTICES);

  for (let src = 0; src < NUM_VERTICES; src += 1) {
    vertexAllPairsDist[src * NUM_VERTICES + src] = 0;
    const queue: number[] = [src];
    let head = 0;
    while (head < queue.length) {
      const cur = queue[head]!;
      head += 1;
      const cd = vertexAllPairsDist[src * NUM_VERTICES + cur]!;
      for (const nb of CATAN_BOARD_TOPOLOGY.vertices[cur]!.adjacentVertexIndices) {
        if (cur === src) {
          vertexAdjMatrix[src * NUM_VERTICES + nb] = 1;
        }
        if (vertexAllPairsDist[src * NUM_VERTICES + nb]! > cd + 1) {
          vertexAllPairsDist[src * NUM_VERTICES + nb] = cd + 1;
          queue.push(nb);
        }
      }
    }
  }

  const edgeAdjEdges: number[][] = [];
  for (let e = 0; e < NUM_EDGES; e += 1) {
    const [u, w] = CATAN_BOARD_TOPOLOGY.edges[e]!.vertices;
    const set = new Set<number>();
    for (const ie of CATAN_BOARD_TOPOLOGY.vertices[u]!.incidentEdgeIndices) {
      if (ie !== e) set.add(ie);
    }
    for (const ie of CATAN_BOARD_TOPOLOGY.vertices[w]!.incidentEdgeIndices) {
      if (ie !== e) set.add(ie);
    }
    edgeAdjEdges.push(Array.from(set).sort((a, b) => a - b));
  }

  return { hexDist, hexAdjMatrix, vertexAllPairsDist, vertexAdjMatrix, edgeAdjEdges };
}

const STATIC_GRAPH = buildStaticGraphMatrices();

/** Flat row-major `19 x 19` hex cube distances (`0..4`). */
export const HEX_DIST: Int32Array = STATIC_GRAPH.hexDist;
/** Flat row-major `19 x 19` hex adjacency matrix (`0 | 1`). */
export const HEX_ADJ_MATRIX: Int32Array = STATIC_GRAPH.hexAdjMatrix;
/** Flat row-major `54 x 54` vertex all-pairs shortest path (`0..10`). */
export const VERTEX_ALL_PAIRS_DIST: Int32Array = STATIC_GRAPH.vertexAllPairsDist;
/** Flat row-major `54 x 54` vertex adjacency matrix (`0 | 1`). */
export const VERTEX_ADJ_MATRIX: Int32Array = STATIC_GRAPH.vertexAdjMatrix;

// ---------------------------------------------------------------------------
// Exact Optimal Longest-Road Edge Mask (Matches `O_EDGE_ON_LR` in engine.py)
// ---------------------------------------------------------------------------

function computeAllEdgesOnLongestRoad(
  vertices: readonly (VertexBuilding | null)[],
  edges: readonly (PlayerIndex | null)[],
  playerCount: number,
): Uint8Array {
  const onLr = new Uint8Array(EDGE_COUNT);

  for (let p = 0; p < playerCount; p += 1) {
    const pEdges: number[] = [];
    for (let e = 0; e < EDGE_COUNT; e += 1) {
      if (edges[e] === p) {
        pEdges.push(e);
      }
    }
    const numRoads = pEdges.length;
    if (numRoads === 0) continue;
    if (numRoads === 1) {
      onLr[pEdges[0]!] = 1;
      continue;
    }

    const vDeg = new Int8Array(VERTEX_COUNT);
    const vLocal = new Int8Array(VERTEX_COUNT * 3);
    const vOther = new Int8Array(VERTEX_COUNT * 3);

    for (let li = 0; li < numRoads; li += 1) {
      const e = pEdges[li]!;
      const [u, w] = CATAN_BOARD_TOPOLOGY.edges[e]!.vertices;
      const du = vDeg[u]!;
      vLocal[u * 3 + du] = li;
      vOther[u * 3 + du] = w;
      vDeg[u] = du + 1;

      const dw = vDeg[w]!;
      vLocal[w * 3 + dw] = li;
      vOther[w * 3 + dw] = u;
      vDeg[w] = dw + 1;
    }

    const stackV = new Int16Array(18);
    const stackMask = new Int32Array(18);
    const stackIdx = new Int8Array(18);
    let bestLen = 1;
    let unionBestMask = 0;

    for (let vStart = 0; vStart < VERTEX_COUNT; vStart += 1) {
      if (vDeg[vStart] === 0) continue;
      let top = 0;
      stackV[0] = vStart;
      stackMask[0] = 0;
      stackIdx[0] = 0;

      while (top >= 0) {
        const curV = stackV[top]!;
        const curMask = stackMask[top]!;
        const curLen = top;
        if (curLen > bestLen) {
          bestLen = curLen;
          unionBestMask = curMask;
        } else if (curLen === bestLen) {
          unionBestMask |= curMask;
        }

        if (top > 0) {
          const bld = vertices[curV];
          if (bld !== null && bld !== undefined && bld.owner !== p) {
            top -= 1;
            continue;
          }
        }

        let idx = stackIdx[top]!;
        const deg = vDeg[curV]!;
        let pushed = false;
        while (idx < deg) {
          const li = vLocal[curV * 3 + idx]!;
          idx += 1;
          const bit = 1 << li;
          if ((curMask & bit) === 0) {
            stackIdx[top] = idx;
            const nxtV = vOther[curV * 3 + (idx - 1)]!;
            top += 1;
            stackV[top] = nxtV;
            stackMask[top] = curMask | bit;
            stackIdx[top] = 0;
            pushed = true;
            break;
          }
        }
        if (!pushed) {
          top -= 1;
        }
      }
    }

    for (let li = 0; li < numRoads; li += 1) {
      if ((unionBestMask & (1 << li)) !== 0) {
        onLr[pEdges[li]!] = 1;
      }
    }
  }

  return onLr;
}

// ---------------------------------------------------------------------------
// Strictly-Public Stateless Card-Counting Belief Estimator
// (1:1 bit-exact with `reconstruct_public_beliefs_row` in featurizer.py)
// ---------------------------------------------------------------------------

export interface PublicCardBeliefs {
  /** Flat row-major `4 x 5` estimated resource card counts (`Float32Array(20)`). */
  readonly belief: Float32Array;
  /** Per-player count of unobserved robber steals (`Float32Array(4)`). */
  readonly stealUncertainty: Float32Array;
}

function getBundleAmt(bundle: ResourceCounts, resIdx: number): number {
  return bundle[RESOURCE_IDS[resIdx]!]!;
}

/**
 * Reconstruct strictly-public card-counting beliefs for every seat using ONLY:
 * `state.publicHistory`, `state.bank`, `state.hexes`, and `players[p].resourceCount`.
 * NEVER reads any player's private `resources` hand or hidden Dev cards.
 */
export function reconstructPublicCardBeliefs(state: CatanGameState): PublicCardBeliefs {
  const nPlayers = state.playerCount;
  const hist = state.publicHistory;
  const hlen = hist.length;

  // Fix #12: Exact wrap-around-safe check for whether the ENTIRE game history from Turn 0
  // is present in the 64-entry ring buffer (never drops Round-2 setup during entries 65..79).
  let fullFromStart = state.turnNumber === 0;
  if (!fullFromStart) {
    let turn0FreeBuilds = 0;
    for (let k = 0; k < hlen; k += 1) {
      const entry = hist[k]!;
      if (entry.kind === 'build' && entry.turnNumber === 0 && entry.free) {
        turn0FreeBuilds += 1;
      }
    }
    fullFromStart = turn0FreeBuilds === 4 * nPlayers;
  }

  const belief = new Float32Array(MAX_PLAYERS * NUM_RESOURCES);
  const stealUnc = new Float32Array(MAX_PLAYERS);
  const initVal = fullFromStart ? 0.0 : 0.5;
  for (let p = 0; p < nPlayers; p += 1) {
    for (let r = 0; r < NUM_RESOURCES; r += 1) {
      belief[p * NUM_RESOURCES + r] = initVal;
    }
  }

  const setupOutpostsSeen = new Int16Array(MAX_PLAYERS);

  for (let k = 0; k < hlen; k += 1) {
    const entry = hist[k]!;
    const actor = entry.actorIndex;

    switch (entry.kind) {
      case 'production': {
        for (let p = 0; p < nPlayers; p += 1) {
          const g = entry.gainedByPlayer[p];
          if (g === undefined) continue;
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            const amt = getBundleAmt(g, r);
            if (amt > 0) {
              belief[p * NUM_RESOURCES + r] = belief[p * NUM_RESOURCES + r]! + amt;
            }
          }
        }
        break;
      }

      case 'discard': {
        const r = RESOURCE_TO_IDX[entry.resource];
        const v = belief[actor * NUM_RESOURCES + r]! - 1.0;
        belief[actor * NUM_RESOURCES + r] = v > 0.0 ? v : 0.0;
        break;
      }

      case 'robber_steal': {
        const victim = entry.victimIndex;
        let s = 0.0;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const bv = belief[victim * NUM_RESOURCES + r]!;
          if (bv > 0.0) s += bv;
        }
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const q = s > 1e-6 ? belief[victim * NUM_RESOURCES + r]! / s : 0.2;
          const nv = belief[victim * NUM_RESOURCES + r]! - q;
          belief[victim * NUM_RESOURCES + r] = nv > 0.0 ? nv : 0.0;
          belief[actor * NUM_RESOURCES + r] = belief[actor * NUM_RESOURCES + r]! + q;
        }
        stealUnc[actor] = stealUnc[actor]! + 1.0;
        stealUnc[victim] = stealUnc[victim]! + 1.0;
        break;
      }

      case 'maritime_trade': {
        const gr = RESOURCE_TO_IDX[entry.giveResource];
        const wr = RESOURCE_TO_IDX[entry.receiveResource];
        const vg = belief[actor * NUM_RESOURCES + gr]! - entry.giveAmount;
        belief[actor * NUM_RESOURCES + gr] = vg > 0.0 ? vg : 0.0;
        belief[actor * NUM_RESOURCES + wr] = belief[actor * NUM_RESOURCES + wr]! + 1.0;
        break;
      }

      case 'domestic_trade': {
        const partner = entry.partnerIndex;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const gv = getBundleAmt(entry.give, r);
          const wv = getBundleAmt(entry.want, r);
          if (gv !== 0 || wv !== 0) {
            const va = belief[actor * NUM_RESOURCES + r]! - gv + wv;
            const vp = belief[partner * NUM_RESOURCES + r]! + gv - wv;
            belief[actor * NUM_RESOURCES + r] = va > 0.0 ? va : 0.0;
            belief[partner * NUM_RESOURCES + r] = vp > 0.0 ? vp : 0.0;
          }
        }
        break;
      }

      case 'build': {
        if (entry.free) {
          if (fullFromStart && entry.structure === 'outpost' && entry.turnNumber === 0) {
            const prevCnt = setupOutpostsSeen[actor]!;
            setupOutpostsSeen[actor] = prevCnt + 1;
            if (prevCnt === 1) {
              const adjH = CATAN_BOARD_TOPOLOGY.vertices[entry.targetIndex]!.adjacentHexIndices;
              for (const hIdx of adjH) {
                const terr = state.hexes[hIdx]!.terrain;
                if (terr !== 'barren') {
                  const r = RESOURCE_TO_IDX[terr];
                  belief[actor * NUM_RESOURCES + r] = belief[actor * NUM_RESOURCES + r]! + 1.0;
                }
              }
            }
          }
        } else {
          const cost =
            entry.structure === 'road'
              ? COST_VECS.road
              : entry.structure === 'outpost'
                ? COST_VECS.outpost
                : COST_VECS.port_city;
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            const c = cost[r]!;
            if (c > 0) {
              const v = belief[actor * NUM_RESOURCES + r]! - c;
              belief[actor * NUM_RESOURCES + r] = v > 0.0 ? v : 0.0;
            }
          }
        }
        break;
      }

      case 'buy_dev_card': {
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const c = COST_VECS.dev_card[r]!;
          if (c > 0) {
            const v = belief[actor * NUM_RESOURCES + r]! - c;
            belief[actor * NUM_RESOURCES + r] = v > 0.0 ? v : 0.0;
          }
        }
        break;
      }

      case 'year_of_plenty': {
        const r = RESOURCE_TO_IDX[entry.resource];
        belief[actor * NUM_RESOURCES + r] = belief[actor * NUM_RESOURCES + r]! + 1.0;
        break;
      }

      case 'harbor_monopoly': {
        const r = RESOURCE_TO_IDX[entry.resource];
        belief[actor * NUM_RESOURCES + r] = belief[actor * NUM_RESOURCES + r]! + entry.totalStolen;
        for (let opp = 0; opp < nPlayers; opp += 1) {
          if (opp !== actor) {
            belief[opp * NUM_RESOURCES + r] = 0.0;
          }
        }
        break;
      }

      default:
        break;
    }
  }

  // Project onto public Bank upper-bounds (19 - bank[r]) and exact public resourceCount
  const inCirc = new Float32Array(NUM_RESOURCES);
  let inCircSum = 0.0;
  for (let r = 0; r < NUM_RESOURCES; r += 1) {
    let rem = BANK_SUPPLY_PER_RESOURCE - getBundleAmt(state.bank, r);
    if (rem < 0.0) rem = 0.0;
    inCirc[r] = rem;
    inCircSum += rem;
  }

  for (let p = 0; p < nPlayers; p += 1) {
    const pubTotal = state.players[p]!.resourceCount;
    if (pubTotal <= 0) {
      stealUnc[p] = 0.0;
      for (let r = 0; r < NUM_RESOURCES; r += 1) {
        belief[p * NUM_RESOURCES + r] = 0.0;
      }
      continue;
    }
    let s = 0.0;
    for (let r = 0; r < NUM_RESOURCES; r += 1) {
      let v = belief[p * NUM_RESOURCES + r]!;
      if (v < 0.0) v = 0.0;
      const cap = inCirc[r]!;
      if (v > cap) v = cap;
      belief[p * NUM_RESOURCES + r] = v;
      s += v;
    }
    if (s <= 1e-6) {
      if (inCircSum > 1e-6) {
        const scale = pubTotal / inCircSum;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          belief[p * NUM_RESOURCES + r] = inCirc[r]! * scale;
        }
      } else {
        const uni = pubTotal / 5.0;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          belief[p * NUM_RESOURCES + r] = uni;
        }
      }
    } else {
      const scale = pubTotal / s;
      for (let r = 0; r < NUM_RESOURCES; r += 1) {
        belief[p * NUM_RESOURCES + r] = belief[p * NUM_RESOURCES + r]! * scale;
      }
    }
  }

  return { belief, stealUncertainty: stealUnc };
}

// ---------------------------------------------------------------------------
// Complete Public Ego-Centric Observation Encoder
// ---------------------------------------------------------------------------

export interface FeaturizedCatanState {
  readonly hex_cat: Int32Array;
  readonly hex_dense: Float32Array;
  readonly vtx_cat: Int32Array;
  readonly vtx_dense: Float32Array;
  readonly edge_cat: Int32Array;
  readonly edge_dense: Float32Array;
  readonly player_cat: Int32Array;
  readonly player_dense: Float32Array;
  readonly hist_cat: Int32Array;
  readonly hist_dense: Float32Array;
  readonly hist_mask: Uint8Array;
  readonly global_cat: Int32Array;
  readonly global_dense: Float32Array;
  readonly act_cat: Int32Array;
  readonly act_dense: Float32Array;
  readonly legal_mask: Uint8Array;
  readonly legalCount: number;
  readonly actingPlayer: PlayerIndex;
}

/**
 * Encode a `CatanGameState` (authoritative OR per-viewer redacted for `ego`)
 * into the exact 16-tensor public actor observation matching `rl_catan/sim/featurizer.py`.
 */
export function featurizePublicCatan(
  state: CatanGameState,
  legalActionsOverride?: readonly CatanAction[],
): FeaturizedCatanState {
  const nPlayers = state.playerCount;
  const activeP = state.activePlayerIndex;
  const ego: PlayerIndex =
    state.phase === 'finished' || state.outcome.status !== 'ongoing'
      ? activeP
      : getActingPlayerIndex(state);
  const relOf = (seat: number): number => (seat - ego + nPlayers) % nPlayers;

  const legalActions = legalActionsOverride ?? getLegalActions(state);
  const legalCount = legalActions.length;
  const kDim = Math.max(1, legalCount);

  const topPrompt = state.promptQueue[0];
  const pkind = topPrompt !== undefined ? PROMPT_KIND_TO_IDX[topPrompt.kind] : 0;
  const inSetup = state.phase === 'setup_round_1' || state.phase === 'setup_round_2';
  const robHex = state.robberHexIndex;
  const lastSum = state.lastRoll !== null ? state.lastRoll.sum : 0;

  // Precompute vertex open-distance flags & static total pips
  const vOpenDist = new Uint8Array(VERTEX_COUNT);
  const vTotalPips = new Float32Array(VERTEX_COUNT);
  for (let v = 0; v < VERTEX_COUNT; v += 1) {
    if (obeysDistanceRule(state.vertices, v)) {
      vOpenDist[v] = 1;
    }
    let tp = 0;
    for (const hIdx of CATAN_BOARD_TOPOLOGY.vertices[v]!.adjacentHexIndices) {
      const hex = state.hexes[hIdx]!;
      if (hex.terrain !== 'barren') {
        tp += getNumberTokenPips(hex.numberToken);
      }
    }
    vTotalPips[v] = tp;
  }

  // -------------------------------------------------------------------------
  // 1. 19 Hex Tokens
  // -------------------------------------------------------------------------
  const hex_cat = new Int32Array(NUM_HEXES * HEX_CAT_DIM);
  const hex_dense = new Float32Array(NUM_HEXES * HEX_DENSE_DIM);
  const hexOppPowerW = new Float32Array(NUM_HEXES);
  const hexEgoPowerW = new Float32Array(NUM_HEXES);

  for (let h = 0; h < HEX_COUNT; h += 1) {
    const hex = state.hexes[h]!;
    const terr = TERRAIN_TO_IDX[hex.terrain];
    const tok = hex.numberToken ?? 0;
    const isRob = h === robHex ? 1 : 0;
    const pips = hex.terrain !== 'barren' ? getNumberTokenPips(hex.numberToken) : 0;
    const pipsNorm = Math.fround(pips / 5.0);

    const cBase = h * HEX_CAT_DIM;
    hex_cat[cBase + 0] = h;
    hex_cat[cBase + 1] = terr;
    hex_cat[cBase + 2] = tok;
    hex_cat[cBase + 3] = isRob;

    const dBase = h * HEX_DENSE_DIM;
    hex_dense[dBase + 0] = pipsNorm;
    hex_dense[dBase + 1] = tok === 6 || tok === 8 ? 1.0 : 0.0;
    hex_dense[dBase + 2] = isRob;
    hex_dense[dBase + 3] = isRob === 1 ? 0.0 : pipsNorm;

    let openC = 0;
    const relPow = new Float32Array(MAX_PLAYERS);
    for (const vIdx of CATAN_BOARD_TOPOLOGY.hexes[h]!.vertexIndices) {
      if (vOpenDist[vIdx] === 1) openC += 1;
      const bld = state.vertices[vIdx];
      if (bld !== null && bld !== undefined) {
        const rel = relOf(bld.owner);
        const w = bld.kind === 'port_city' ? 2.0 : 1.0;
        relPow[rel] = relPow[rel]! + w;
      }
    }

    let oppSum = 0.0;
    for (let rel = 0; rel < MAX_PLAYERS; rel += 1) {
      const pw = relPow[rel]!;
      hex_dense[dBase + 4 + rel] = pw / 6.0;
      hex_dense[dBase + 8 + rel] = (pw * pipsNorm) / 6.0;
      if (rel === 0) {
        hexEgoPowerW[h] = (pw * pips) / 30.0;
      } else {
        oppSum += pw;
      }
    }
    hexOppPowerW[h] = (oppSum * pips) / 30.0;
    hex_dense[dBase + 12] = openC / 6.0;
    hex_dense[dBase + 13] = lastSum > 0 && tok === lastSum ? 1.0 : 0.0;
  }

  // -------------------------------------------------------------------------
  // 2. 54 Vertex Tokens
  // -------------------------------------------------------------------------
  const vtx_cat = new Int32Array(NUM_VERTICES * VTX_CAT_DIM);
  const vtx_dense = new Float32Array(NUM_VERTICES * VTX_DENSE_DIM);
  const playerProdPips = new Float32Array(MAX_PLAYERS * NUM_RESOURCES);

  for (let v = 0; v < VERTEX_COUNT; v += 1) {
    const bld = state.vertices[v];
    const vo = bld !== null && bld !== undefined ? bld.owner : -1;
    const vb = bld === null || bld === undefined ? 0 : bld.kind === 'outpost' ? 1 : 2;
    const ownerRel = vo >= 0 ? relOf(vo) : PLAYER_REL_PAD;
    const vTopo = CATAN_BOARD_TOPOLOGY.vertices[v]!;
    const hIdx = vTopo.harborIndex;
    const htype = hIdx !== null ? HARBOR_TYPE_TO_IDX[state.harbors[hIdx]!.type] : HARBOR_NONE;

    let hasEgoR = false;
    let hasOppR = false;
    for (const ie of vTopo.incidentEdgeIndices) {
      const eo = state.edges[ie];
      if (eo === ego) hasEgoR = true;
      else if (eo !== null && eo !== undefined) hasOppR = true;
    }

    const topoBuildable = vOpenDist[v] === 1 && (inSetup || hasEgoR) ? 1 : 0;

    const cBase = v * VTX_CAT_DIM;
    vtx_cat[cBase + 0] = v;
    vtx_cat[cBase + 1] = ownerRel;
    vtx_cat[cBase + 2] = vb;
    vtx_cat[cBase + 3] = htype;
    vtx_cat[cBase + 4] = topoBuildable;

    const dBase = v * VTX_DENSE_DIM;
    let resMask = 0;
    let unblockedPips = 0;
    let robAdj = 0;
    const bldgMult = vb === 2 ? 2.0 : vb === 1 ? 1.0 : 0.0;

    for (const adjH of vTopo.adjacentHexIndices) {
      if (adjH === robHex) robAdj = 1;
      const hex = state.hexes[adjH]!;
      if (hex.terrain !== 'barren') {
        const terrIdx = RESOURCE_TO_IDX[hex.terrain];
        const pips = getNumberTokenPips(hex.numberToken);
        vtx_dense[dBase + terrIdx] = vtx_dense[dBase + terrIdx]! + pips / 15.0;
        resMask |= 1 << terrIdx;
        if (adjH !== robHex) {
          unblockedPips += pips;
          if (vo >= 0) {
            playerProdPips[vo * NUM_RESOURCES + terrIdx] =
              playerProdPips[vo * NUM_RESOURCES + terrIdx]! + bldgMult * pips;
          }
        }
      }
    }

    let divCnt = 0;
    for (let r = 0; r < NUM_RESOURCES; r += 1) {
      if ((resMask & (1 << r)) !== 0) divCnt += 1;
    }

    vtx_dense[dBase + 5] = vTotalPips[v]! / 15.0;
    vtx_dense[dBase + 6] = unblockedPips / 15.0;
    vtx_dense[dBase + 7] = divCnt / 3.0;
    vtx_dense[dBase + 8] = vTopo.adjacentHexIndices.length / 3.0;
    vtx_dense[dBase + 9] = vOpenDist[v]!;
    vtx_dense[dBase + 10] = hasEgoR ? 1.0 : 0.0;
    vtx_dense[dBase + 11] = hasOppR ? 1.0 : 0.0;
    vtx_dense[dBase + 12] = vo === ego && vb === 1 ? 1.0 : 0.0;
    vtx_dense[dBase + 13] = hIdx !== null ? 1.0 : 0.0;
    vtx_dense[dBase + 14] = robAdj;
    vtx_dense[dBase + 15] =
      topPrompt !== undefined && topPrompt.kind === 'setup_road' && topPrompt.anchorVertex === v
        ? 1.0
        : 0.0;
  }

  // -------------------------------------------------------------------------
  // 3. 72 Edge Tokens
  // -------------------------------------------------------------------------
  const edge_cat = new Int32Array(NUM_EDGES * EDGE_CAT_DIM);
  const edge_dense = new Float32Array(NUM_EDGES * EDGE_DENSE_DIM);
  const edgeOnLr = computeAllEdgesOnLongestRoad(state.vertices, state.edges, nPlayers);

  for (let e = 0; e < EDGE_COUNT; e += 1) {
    const eo = state.edges[e];
    const ownerRel = eo !== null && eo !== undefined ? relOf(eo) : PLAYER_REL_PAD;
    const eTopo = CATAN_BOARD_TOPOLOGY.edges[e]!;
    const [u, w] = eTopo.vertices;

    let isBuildable = 0;
    if (eo === null || eo === undefined) {
      if (topPrompt !== undefined && topPrompt.kind === 'setup_road') {
        if (u === topPrompt.anchorVertex || w === topPrompt.anchorVertex) {
          isBuildable = 1;
        }
      } else if (isRoadEdgeConnectedForPlayer(state.vertices, state.edges, ego, e)) {
        isBuildable = 1;
      }
    }

    const cBase = e * EDGE_CAT_DIM;
    edge_cat[cBase + 0] = e;
    edge_cat[cBase + 1] = ownerRel;
    edge_cat[cBase + 2] = isBuildable;
    edge_cat[cBase + 3] = edgeOnLr[e]!;

    const bu = state.vertices[u];
    const bw = state.vertices[w];
    const ou = bu !== null && bu !== undefined ? bu.owner : -1;
    const ow = bw !== null && bw !== undefined ? bw.owner : -1;
    const tEgoB = ou === ego || ow === ego ? 1.0 : 0.0;
    const tOppB = (ou >= 0 && ou !== ego) || (ow >= 0 && ow !== ego) ? 1.0 : 0.0;
    const openU = vOpenDist[u] === 1;
    const openW = vOpenDist[w] === 1;
    let bestOpenP = 0.0;
    if (openU && vTotalPips[u]! > bestOpenP) bestOpenP = vTotalPips[u]!;
    if (openW && vTotalPips[w]! > bestOpenP) bestOpenP = vTotalPips[w]!;

    let tEgoR = 0.0;
    let tOppR = 0.0;
    for (const ne of STATIC_GRAPH.edgeAdjEdges[e]!) {
      const neo = state.edges[ne];
      if (neo === ego) tEgoR = 1.0;
      else if (neo !== null && neo !== undefined) tOppR = 1.0;
    }

    const dBase = e * EDGE_DENSE_DIM;
    edge_dense[dBase + 0] = eTopo.isCoastal ? 1.0 : 0.0;
    edge_dense[dBase + 1] = eTopo.harborIndex !== null ? 1.0 : 0.0;
    edge_dense[dBase + 2] = tEgoB;
    edge_dense[dBase + 3] = tOppB;
    edge_dense[dBase + 4] = openU || openW ? 1.0 : 0.0;
    edge_dense[dBase + 5] = bestOpenP / 15.0;
    edge_dense[dBase + 6] = tEgoR;
    edge_dense[dBase + 7] = tOppR;
  }

  // -------------------------------------------------------------------------
  // 4. 4 Ego-Rotated Player Tokens (STRICTLY PUBLIC + Card-Counting Beliefs)
  // -------------------------------------------------------------------------
  const { belief: pubBelief, stealUncertainty: pubStealUnc } = reconstructPublicCardBeliefs(state);
  const activeOffer =
    topPrompt !== undefined &&
    (topPrompt.kind === 'trade_response' || topPrompt.kind === 'trade_confirm')
      ? topPrompt.offer
      : null;

  const player_cat = new Int32Array(MAX_PLAYERS * PLAYER_CAT_DIM);
  const player_dense = new Float32Array(MAX_PLAYERS * PLAYER_DENSE_DIM);

  for (let rel = 0; rel < MAX_PLAYERS; rel += 1) {
    const cBase = rel * PLAYER_CAT_DIM;
    const dBase = rel * PLAYER_DENSE_DIM;
    if (rel >= nPlayers) {
      player_cat[cBase + 0] = PLAYER_REL_PAD;
      player_cat[cBase + 1] = 0;
      player_cat[cBase + 2] = 0;
      player_cat[cBase + 3] = 0;
      continue;
    }

    const p = ((ego + rel) % nPlayers) as PlayerIndex;
    const pl = state.players[p]!;

    player_cat[cBase + 0] = rel;
    player_cat[cBase + 1] = p === activeP ? 1 : 0;
    player_cat[cBase + 2] = state.longestRoadOwner === p ? 1 : 0;
    player_cat[cBase + 3] = state.largestArmyOwner === p ? 1 : 0;

    let playedRw = 0;
    let playedYop = 0;
    let playedMono = 0;
    for (const c of pl.playedDevCards) {
      if (c === 'road_works') playedRw += 1;
      else if (c === 'bountiful_catch') playedYop += 1;
      else if (c === 'harbor_monopoly') playedMono += 1;
    }

    player_dense[dBase + 0] = 1.0;
    player_dense[dBase + 1] = rel === 0 ? 1.0 : 0.0;
    player_dense[dBase + 2] = pl.publicVictoryPoints / 10.0;
    player_dense[dBase + 3] = Math.min(pl.resourceCount, 20) / 10.0;
    player_dense[dBase + 4] = pl.resourceCount > 7 ? 1.0 : 0.0;
    player_dense[dBase + 5] = pl.unplayedDevCount / 10.0;
    player_dense[dBase + 6] = pl.playedKnights / 6.0;
    player_dense[dBase + 7] = playedRw / 2.0;
    player_dense[dBase + 8] = playedYop / 2.0;
    player_dense[dBase + 9] = playedMono / 2.0;
    player_dense[dBase + 10] = pl.roadsBuilt / 15.0;
    player_dense[dBase + 11] = pl.outpostsBuilt / 5.0;
    player_dense[dBase + 12] = pl.citiesBuilt / 4.0;
    player_dense[dBase + 13] = pl.longestRoadLength / 15.0;

    for (let hb = 0; hb < HARBOR_TYPES.length; hb += 1) {
      player_dense[dBase + 14 + hb] = pl.harbors.includes(HARBOR_TYPES[hb]!) ? 1.0 : 0.0;
    }

    for (let r = 0; r < NUM_RESOURCES; r += 1) {
      player_dense[dBase + 20 + r] = playerProdPips[p * NUM_RESOURCES + r]! / 15.0;
      player_dense[dBase + 25 + r] = pubBelief[p * NUM_RESOURCES + r]! / 10.0;
    }

    player_dense[dBase + 30] = Math.min(pubStealUnc[p]! / 5.0, 1.0);

    if (activeOffer !== null) {
      player_dense[dBase + 31] = p === activeOffer.proposerIndex ? 1.0 : 0.0;
      const resp = activeOffer.responses.find((r) => r.playerIndex === p);
      player_dense[dBase + 32] =
        resp !== undefined && (resp.status === 'accepted' || resp.status === 'countered')
          ? 1.0
          : 0.0;
      player_dense[dBase + 33] = resp !== undefined && resp.status === 'declined' ? 1.0 : 0.0;
    }
  }

  // -------------------------------------------------------------------------
  // 5. 32 Ordered Public History Tokens (Most Recent <= 32, Oldest -> Newest)
  // -------------------------------------------------------------------------
  const hist_cat = new Int32Array(HIST_MAX_LEN * HIST_CAT_DIM);
  const hist_dense = new Float32Array(HIST_MAX_LEN * HIST_DENSE_DIM);
  const hist_mask = new Uint8Array(HIST_MAX_LEN);

  const histAll = state.publicHistory;
  const showLen = Math.min(histAll.length, HIST_MAX_LEN);
  const startOffset = histAll.length - showLen;

  for (let i = 0; i < HIST_MAX_LEN; i += 1) {
    const cBase = i * HIST_CAT_DIM;
    const dBase = i * HIST_DENSE_DIM;
    if (i >= showLen) {
      hist_mask[i] = 0;
      hist_cat[cBase + 0] = 0;
      hist_cat[cBase + 1] = PLAYER_REL_PAD;
      hist_cat[cBase + 2] = 5;
      hist_cat[cBase + 3] = EDGE_PAD;
      continue;
    }

    hist_mask[i] = 1;
    const entry = histAll[startOffset + i]!;
    const actorRel = relOf(entry.actorIndex);
    let kindCode = 0;
    let c2 = 5;
    let c3 = EDGE_PAD;

    hist_dense[dBase + 0] = (i + 1) / showLen;
    let td = state.turnNumber - entry.turnNumber;
    if (td < 0) td = 0;
    else if (td > 20) td = 20;
    hist_dense[dBase + 1] = td / 20.0;

    switch (entry.kind) {
      case 'roll':
        kindCode = 1;
        c3 = entry.sum;
        hist_dense[dBase + 2] = entry.sum / 12.0;
        break;
      case 'production':
        kindCode = 2;
        c3 = entry.sum;
        hist_dense[dBase + 2] = entry.sum / 12.0;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          let totR = 0;
          for (let p = 0; p < nPlayers; p += 1) {
            totR += getBundleAmt(entry.gainedByPlayer[p]!, r);
          }
          hist_dense[dBase + 3 + r] = totR / 5.0;
        }
        break;
      case 'discard': {
        kindCode = 3;
        const r = RESOURCE_TO_IDX[entry.resource];
        c2 = r;
        hist_dense[dBase + 3 + r] = -0.2;
        break;
      }
      case 'robber_move':
        kindCode = 4;
        c3 = entry.toHexIndex;
        break;
      case 'robber_steal':
        kindCode = 5;
        c2 = relOf(entry.victimIndex);
        break;
      case 'maritime_trade': {
        kindCode = 6;
        const gr = RESOURCE_TO_IDX[entry.giveResource];
        const wr = RESOURCE_TO_IDX[entry.receiveResource];
        c2 = gr;
        c3 = wr;
        hist_dense[dBase + 3 + gr] = -entry.giveAmount / 5.0;
        hist_dense[dBase + 3 + wr] = 0.2;
        break;
      }
      case 'domestic_trade':
        kindCode = 7;
        c2 = relOf(entry.partnerIndex);
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const gv = getBundleAmt(entry.give, r);
          const wv = getBundleAmt(entry.want, r);
          hist_dense[dBase + 3 + r] = (wv - gv) / 5.0;
        }
        break;
      case 'build': {
        kindCode = 8;
        const sk = entry.structure === 'road' ? 0 : entry.structure === 'outpost' ? 1 : 2;
        c2 = sk;
        c3 = entry.targetIndex;
        if (!entry.free) {
          const cost =
            sk === 0 ? COST_VECS.road : sk === 1 ? COST_VECS.outpost : COST_VECS.port_city;
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            hist_dense[dBase + 3 + r] = -cost[r]! / 5.0;
          }
        } else {
          hist_dense[dBase + 3 + sk] = 0.2;
        }
        break;
      }
      case 'buy_dev_card':
        kindCode = 9;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          hist_dense[dBase + 3 + r] = -COST_VECS.dev_card[r]! / 5.0;
        }
        break;
      case 'play_dev_card':
        kindCode = 10;
        c2 = DEV_TYPE_TO_IDX[entry.cardType];
        break;
      case 'year_of_plenty': {
        kindCode = 11;
        const r = RESOURCE_TO_IDX[entry.resource];
        c2 = r;
        hist_dense[dBase + 3 + r] = 0.2;
        break;
      }
      case 'harbor_monopoly': {
        kindCode = 12;
        const r = RESOURCE_TO_IDX[entry.resource];
        c2 = r;
        hist_dense[dBase + 3 + r] = entry.totalStolen / 5.0;
        break;
      }
      case 'victory':
        kindCode = 13;
        hist_dense[dBase + 3] = entry.totalVictoryPoints / 10.0;
        break;
    }

    hist_cat[cBase + 0] = kindCode;
    hist_cat[cBase + 1] = actorRel;
    hist_cat[cBase + 2] = c2;
    hist_cat[cBase + 3] = c3;
  }

  // -------------------------------------------------------------------------
  // 6. Global State Tokens (Including Ego's Own Private Hand & Devs ONLY!)
  // -------------------------------------------------------------------------
  const global_cat = new Int32Array(GLOBAL_CAT_DIM);
  global_cat[0] = nPlayers <= 3 ? 0 : 1;
  global_cat[1] = state.boardLayout === 'beginner' ? 0 : 1;
  global_cat[2] = PHASE_TO_IDX[state.phase];
  global_cat[3] = pkind;
  global_cat[4] = relOf(activeP);

  const global_dense = new Float32Array(GLOBAL_DENSE_DIM);
  for (let r = 0; r < NUM_RESOURCES; r += 1) {
    global_dense[r] = getBundleAmt(state.bank, r) / BANK_SUPPLY_PER_RESOURCE;
  }
  global_dense[5] = state.devDeckRemaining / DEV_DECK_SIZE;
  global_dense[6] = Math.min(state.turnNumber, 100) / 50.0;
  global_dense[7] = lastSum / 12.0;
  global_dense[8] = lastSum === 7 ? 1.0 : 0.0;
  global_dense[9] = state.devCardPlayedThisTurn ? 1.0 : 0.0;
  global_dense[10] = state.domesticTradeOffersThisTurn / 4.0;
  global_dense[11] = state.longestRoadLength / 15.0;
  global_dense[12] = state.largestArmySize / 10.0;

  if (topPrompt !== undefined) {
    if (topPrompt.kind === 'discard_seven') {
      global_dense[13] = Math.min(topPrompt.remaining, 10) / 5.0;
    } else if (topPrompt.kind === 'road_building') {
      global_dense[13] = Math.min(topPrompt.roadsRemaining, 10) / 5.0;
      global_dense[14] = topPrompt.returnPhase === 'pre_roll' ? 1.0 : 0.0;
    } else if (topPrompt.kind === 'year_of_plenty') {
      global_dense[13] = Math.min(topPrompt.picksRemaining, 10) / 5.0;
      global_dense[14] = topPrompt.returnPhase === 'pre_roll' ? 1.0 : 0.0;
    } else if (topPrompt.kind === 'move_robber' || topPrompt.kind === 'steal_resource') {
      global_dense[14] = topPrompt.returnPhase === 'pre_roll' ? 1.0 : 0.0;
    }
  }

  if (activeOffer !== null) {
    global_dense[15] = 1.0;
    for (let r = 0; r < NUM_RESOURCES; r += 1) {
      global_dense[16 + r] = getBundleAmt(activeOffer.give, r) / 4.0;
      global_dense[21 + r] = getBundleAmt(activeOffer.want, r) / 4.0;
    }
  }

  // Ego's own private hand & unplayed Dev cards ONLY (NEVER opponents!)
  const egoPlayer = state.players[ego]!;
  for (let r = 0; r < NUM_RESOURCES; r += 1) {
    global_dense[26 + r] = getBundleAmt(egoPlayer.resources, r) / 10.0;
  }

  const egoOldDev = new Int16Array(NUM_DEV_TYPES);
  const egoNewDev = new Int16Array(NUM_DEV_TYPES);
  for (const card of egoPlayer.unplayedDevCards) {
    const dt = DEV_TYPE_TO_IDX[card.type];
    if (card.boughtTurn < state.turnNumber) {
      egoOldDev[dt] = egoOldDev[dt]! + 1;
    } else {
      egoNewDev[dt] = egoNewDev[dt]! + 1;
    }
  }
  for (let d = 0; d < DEV_CARD_TYPES.length; d += 1) {
    global_dense[31 + d] = egoOldDev[d]! / 5.0;
    global_dense[36 + d] = egoNewDev[d]! / 5.0;
  }
  const egoVpCards = egoOldDev[1]! + egoNewDev[1]!;
  global_dense[41] = (egoPlayer.publicVictoryPoints + egoVpCards) / 10.0;
  global_dense[42] = egoVpCards / 5.0;
  global_dense[43] = hasResources(egoPlayer.resources, BUILD_COSTS.road) ? 1.0 : 0.0;
  global_dense[44] = hasResources(egoPlayer.resources, BUILD_COSTS.outpost) ? 1.0 : 0.0;
  global_dense[45] = hasResources(egoPlayer.resources, BUILD_COSTS.port_city) ? 1.0 : 0.0;
  global_dense[46] = hasResources(egoPlayer.resources, BUILD_COSTS.dev_card) ? 1.0 : 0.0;
  for (let r = 0; r < NUM_RESOURCES; r += 1) {
    global_dense[47 + r] = getMaritimeTradeRate(state, ego, RESOURCE_IDS[r]!) / 4.0;
  }

  // -------------------------------------------------------------------------
  // 7. Legal Action Pointer Tensors
  // -------------------------------------------------------------------------
  const act_cat = new Int32Array(kDim * ACT_CAT_DIM);
  const act_dense = new Float32Array(kDim * ACT_DENSE_DIM);
  const legal_mask = new Uint8Array(kDim);

  for (let k = 0; k < kDim; k += 1) {
    const cBase = k * ACT_CAT_DIM;
    const dBase = k * ACT_DENSE_DIM;
    if (k >= legalCount) {
      legal_mask[k] = 0;
      act_cat[cBase + 0] = ACTION_TYPE_PAD;
      act_cat[cBase + 1] = HEX_PAD;
      act_cat[cBase + 2] = VERTEX_PAD;
      act_cat[cBase + 3] = EDGE_PAD;
      act_cat[cBase + 4] = RES_PAD;
      act_cat[cBase + 5] = RES_PAD;
      act_cat[cBase + 6] = PLAYER_REL_PAD;
      continue;
    }

    legal_mask[k] = 1;
    const act = legalActions[k]!;
    const atype = ACTION_TYPE_TO_IDX[act.type];

    let tHex = HEX_PAD;
    let tVtx = VERTEX_PAD;
    let tEdge = EDGE_PAD;
    let pRes = RES_PAD;
    let sRes = RES_PAD;
    let tPrel = PLAYER_REL_PAD;

    switch (act.type) {
      case 'place_setup_outpost':
      case 'build_outpost':
      case 'build_city': {
        tVtx = act.vertexIndex;
        act_dense[dBase + 10] = vTotalPips[act.vertexIndex]! / 15.0;
        act_dense[dBase + 11] =
          CATAN_BOARD_TOPOLOGY.vertices[act.vertexIndex]!.harborIndex !== null ? 1.0 : 0.0;
        act_dense[dBase + 14] = 1.0;
        if (act.type === 'build_outpost') {
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            act_dense[dBase + r] = COST_VECS.outpost[r]! / 4.0;
          }
          const oppEdgeCnt = new Int8Array(MAX_PLAYERS);
          for (const ie of CATAN_BOARD_TOPOLOGY.vertices[act.vertexIndex]!.incidentEdgeIndices) {
            const eo = state.edges[ie];
            if (eo !== null && eo !== undefined && eo !== ego) {
              oppEdgeCnt[eo] = oppEdgeCnt[eo]! + 1;
              if (oppEdgeCnt[eo]! >= 2) {
                act_dense[dBase + 15] = 1.0;
              }
            }
          }
        } else if (act.type === 'build_city') {
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            act_dense[dBase + r] = COST_VECS.port_city[r]! / 4.0;
          }
        }
        break;
      }

      case 'place_setup_road':
      case 'build_road':
      case 'place_road_building_road': {
        tEdge = act.edgeIndex;
        if (act.type === 'build_road') {
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            act_dense[dBase + r] = COST_VECS.road[r]! / 4.0;
          }
        }
        break;
      }

      case 'move_robber':
        tHex = act.hexIndex;
        act_dense[dBase + 12] = hexOppPowerW[act.hexIndex]!;
        act_dense[dBase + 13] = hexEgoPowerW[act.hexIndex]!;
        break;

      case 'steal_resource':
        tPrel = relOf(act.victimIndex);
        act_dense[dBase + 19] = state.players[act.victimIndex]!.resourceCount / 15.0;
        break;

      case 'discard_resource': {
        const r = RESOURCE_TO_IDX[act.resource];
        pRes = r;
        act_dense[dBase + r] = 0.25;
        break;
      }

      case 'maritime_trade': {
        const gr = RESOURCE_TO_IDX[act.giveResource];
        const wr = RESOURCE_TO_IDX[act.receiveResource];
        const rate = getMaritimeTradeRate(state, ego, act.giveResource);
        pRes = gr;
        sRes = wr;
        act_dense[dBase + gr] = rate / 4.0;
        act_dense[dBase + 5 + wr] = 0.25;
        act_dense[dBase + 16] = 1.0;
        act_dense[dBase + 18] = rate / 4.0;
        break;
      }

      case 'propose_trade': {
        if (act.targetPlayerIndex !== null && act.targetPlayerIndex !== undefined) {
          tPrel = relOf(act.targetPlayerIndex);
        }
        let bestG = 0;
        let bestW = 0;
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          const gv = getBundleAmt(act.give, r);
          const wv = getBundleAmt(act.want, r);
          act_dense[dBase + r] = gv / 4.0;
          act_dense[dBase + 5 + r] = wv / 4.0;
          if (gv > bestG) {
            bestG = gv;
            pRes = r;
          }
          if (wv > bestW) {
            bestW = wv;
            sRes = r;
          }
        }
        act_dense[dBase + 16] = 1.0;
        break;
      }

      case 'accept_trade': {
        if (activeOffer !== null) {
          tPrel = relOf(activeOffer.proposerIndex);
          for (let r = 0; r < NUM_RESOURCES; r += 1) {
            act_dense[dBase + r] = getBundleAmt(activeOffer.want, r) / 4.0;
            act_dense[dBase + 5 + r] = getBundleAmt(activeOffer.give, r) / 4.0;
          }
        }
        act_dense[dBase + 16] = 1.0;
        break;
      }

      case 'decline_trade':
      case 'cancel_trade':
      case 'end_turn':
        act_dense[dBase + 17] = 1.0;
        break;

      case 'confirm_trade': {
        tPrel = relOf(act.partnerIndex);
        if (activeOffer !== null) {
          const resp = activeOffer.responses.find((r) => r.playerIndex === act.partnerIndex);
          if (resp !== undefined) {
            for (let r = 0; r < NUM_RESOURCES; r += 1) {
              act_dense[dBase + r] = getBundleAmt(resp.give, r) / 4.0;
              act_dense[dBase + 5 + r] = getBundleAmt(resp.want, r) / 4.0;
            }
          }
        }
        act_dense[dBase + 16] = 1.0;
        act_dense[dBase + 19] = state.players[act.partnerIndex]!.resourceCount / 15.0;
        break;
      }

      case 'buy_dev_card':
        for (let r = 0; r < NUM_RESOURCES; r += 1) {
          act_dense[dBase + r] = COST_VECS.dev_card[r]! / 4.0;
        }
        break;

      case 'take_year_of_plenty_resource': {
        const r = RESOURCE_TO_IDX[act.resource];
        pRes = r;
        act_dense[dBase + 5 + r] = 0.25;
        break;
      }

      case 'play_harbor_monopoly': {
        const r = RESOURCE_TO_IDX[act.resource];
        pRes = r;
        let expGain = 0.0;
        for (let opp = 0; opp < nPlayers; opp += 1) {
          if (opp !== ego) {
            expGain += pubBelief[opp * NUM_RESOURCES + r]!;
          }
        }
        act_dense[dBase + 5 + r] = expGain / 4.0;
        break;
      }

      default:
        break;
    }

    act_cat[cBase + 0] = atype;
    act_cat[cBase + 1] = tHex;
    act_cat[cBase + 2] = tVtx;
    act_cat[cBase + 3] = tEdge;
    act_cat[cBase + 4] = pRes;
    act_cat[cBase + 5] = sRes;
    act_cat[cBase + 6] = tPrel;
  }

  return {
    hex_cat,
    hex_dense,
    vtx_cat,
    vtx_dense,
    edge_cat,
    edge_dense,
    player_cat,
    player_dense,
    hist_cat,
    hist_dense,
    hist_mask,
    global_cat,
    global_dense,
    act_cat,
    act_dense,
    legal_mask,
    legalCount,
    actingPlayer: ego,
  };
}
