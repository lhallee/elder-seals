/**
 * V2 Structured Entity-Token Public-Information Featurizer for Elder Seals.
 *
 * Exact zero-dependency TypeScript mirror of `rl/sim/featurizer_v2.py`
 * (`featurize_public_v2_row` + `featurize_actions_v2_row`) and static Maine
 * graph topology exports (`ALL_PAIRS_DIST`, `ADJ_MATRIX`, `LOC_TOWN`).
 *
 * Emits flat row-major typed arrays (`Int32Array` / `Float32Array` / `Uint8Array`)
 * matching BOTH `CPUStudentV2` browser inference and `flagship_v2_webgpu.onnx`
 * (`int32` / `float32` / `bool`) zero-copy.
 *
 * STRICT PUBLIC-INFORMATION GUARANTEE:
 * Never reads hidden deck order (`playerDeck` elements beyond `knownTopDeck`,
 * `summoningDeck` elements, `relicReserve` elements, `unusedOldOnes`,
 * unrevealed `oldOneTrack` slots, `seed`, or `rngState`). Only public table
 * counts, visible board/hand/discard/Folio state, and public `ResolutionEvent[]`
 * history enter any feature.
 */

import { getLegalActions } from '../engine/actions';
import {
  BOARD_ADJACENCY,
  DIFFICULTIES,
  LOCATION_IDS,
  LOCATIONS,
  MAX_SANITY,
  RELIC_IDS,
  RELICS,
  START_LOCATION_ID,
  SUMMONING_CARDS,
  TOWN_IDS,
  TOWNS,
} from '../engine/catalog';
import {
  getActiveInvestigator,
  getInvestigatorHandLimit,
  getInvestigatorMaxActions,
} from '../engine/investigators';
import { getCurrentSummoningRate, getRevealedOldOnesCount } from '../engine/oldOnes';
import type {
  GameState,
  InvestigatorId,
  LegalAction,
  PendingInteraction,
  PlayerCard,
  PlayerCount,
  ResolutionEvent,
  TurnPhase,
} from '../engine/types';
import {
  ACTION_TYPE_PAD,
  ACTION_TYPE_TO_IDX,
  DIFF_TO_IDX,
  LOC_PAD,
  LOC_TO_IDX,
  NUM_ACTION_TYPES,
  OLD_ONE_TO_IDX,
  OLD_ONE_UNREVEALED,
  PLAYER_REL_PAD,
  RELIC_PAD,
  RELIC_TO_IDX,
  ROLE_PAD,
  ROLE_TO_IDX,
  TOWN_PAD,
  TOWN_TO_IDX,
  computeDreadOutlook,
  computeFolioDrawAt,
  computeSummoningWaveDepths,
} from './featurizer';

// ---------------------------------------------------------------------------
// Locked V2 Schema Constants & Vocabulary Sizes (1:1 with rl/sim/featurizer_v2.py)
// ---------------------------------------------------------------------------

export const NUM_CARD_TYPES = 18; // 0..3 town clues, 4..15 relics, 16 dread rising, 17 PAD
export const CARD_TYPE_DREAD = 16;
export const CARD_TYPE_PAD = 17;

export const LOC_CAT_DIM = 5;
export const LOC_CAT_VOCABS: readonly number[] = [24, 4, 6, 25, 2];
export const LOC_DENSE_DIM = 16;

export const INV_CAT_DIM = 5;
export const INV_CAT_VOCABS: readonly number[] = [8, 25, 5, 4, 25];
export const INV_DENSE_DIM = 20;

export const OO_CAT_DIM = 2;
export const OO_CAT_VOCABS: readonly number[] = [7, 13];
export const OO_DENSE_DIM = 3;

export const RELIC_CAT_DIM = 2;
export const RELIC_CAT_VOCABS: readonly number[] = [12, 8];
export const RELIC_DENSE_DIM = 3;

export const FOLIO_MAX_LEN = 4;
export const FOLIO_CAT_DIM = 2;
export const FOLIO_CAT_VOCABS: readonly number[] = [NUM_CARD_TYPES, 4];

export const HAND_MAX_LEN = 32;
export const HAND_CAT_DIM = 2;
export const HAND_CAT_VOCABS: readonly number[] = [NUM_CARD_TYPES, 5];
export const HAND_DENSE_DIM = 4;

export const PDISC_MAX_LEN = 60;
export const PDISC_CAT_DIM = 3;
export const PDISC_CAT_VOCABS: readonly number[] = [NUM_CARD_TYPES, 60, 5];

export const GLOBAL_CAT_DIM = 4;
export const GLOBAL_CAT_VOCABS: readonly number[] = [3, 3, 16, 5];
export const GLOBAL_DENSE_DIM = 44;

export const ACT_CAT_V2_DIM = 8;
export const ACT_CAT_V2_VOCABS: readonly number[] = [
  NUM_ACTION_TYPES,
  25,
  5,
  5,
  8,
  13,
  13,
  25,
];
export const ACT_DENSE_V2_DIM = 20;

export const ACT_DENSE_CULTISTS_REMOVED_IDX = 3;
export const ACT_DENSE_SHOGGOTHS_REMOVED_IDX = 4;
export const ACT_DENSE_IS_GATE_SEAL_IDX = 5;
export const ACT_DENSE_CLUE_CONC_DELTA_IDX = 11;
export const ACT_DENSE_IS_FREE_ACTION_IDX = 12;
export const ACT_DENSE_IS_NOOP_OR_PASS_IDX = 13;
export const ACT_DENSE_CARD_TYPE_NORM_IDX = 18;
export const ACT_DENSE_IS_FREE_RELIC_TRADE_IDX = 19;

export const GLOBAL_DENSE_CULTIST_SUPPLY_IDX = 2;
export const GLOBAL_DENSE_TURN_NORM_IDX = 29;

export const PUBLIC_OBS_KEYS_V2 = [
  'loc_cat',
  'loc_dense',
  'inv_cat',
  'inv_dense',
  'oo_cat',
  'oo_dense',
  'relic_cat',
  'relic_dense',
  'folio_cat',
  'folio_mask',
  'hand_cat',
  'hand_dense',
  'hand_mask',
  'pdisc_cat',
  'pdisc_mask',
  'global_cat',
  'global_dense',
  'act_cat',
  'act_dense',
  'legal_mask',
] as const;

export type PublicObsKeyV2 = (typeof PUBLIC_OBS_KEYS_V2)[number];

/**
 * Flat row-major V2 public observation & legal action tensors.
 * Exact field names and dtypes align zero-copy with `CPUStudentV2` and
 * `flagship_v2_webgpu.onnx`.
 */
export interface FeaturizedStateV2 {
  readonly loc_cat: Int32Array;       // [24 * 5]
  readonly loc_dense: Float32Array;   // [24 * 16]
  readonly inv_cat: Int32Array;       // [4 * 5]
  readonly inv_dense: Float32Array;   // [4 * 20]
  readonly oo_cat: Int32Array;        // [7 * 2]
  readonly oo_dense: Float32Array;    // [7 * 3]
  readonly relic_cat: Int32Array;     // [12 * 2]
  readonly relic_dense: Float32Array; // [12 * 3]
  readonly folio_cat: Int32Array;     // [4 * 2]
  readonly folio_mask: Uint8Array;    // [4] (0 | 1)
  readonly hand_cat: Int32Array;      // [32 * 2]
  readonly hand_dense: Float32Array;  // [32 * 4]
  readonly hand_mask: Uint8Array;     // [32] (0 | 1)
  readonly pdisc_cat: Int32Array;     // [60 * 3]
  readonly pdisc_mask: Uint8Array;    // [60] (0 | 1)
  readonly global_cat: Int32Array;    // [4]
  readonly global_dense: Float32Array;// [44]
  readonly act_cat: Int32Array;       // [K * 8], K = Math.max(1, legalCount)
  readonly act_dense: Float32Array;   // [K * 20], K = Math.max(1, legalCount)
  readonly legal_mask: Uint8Array;    // [K] (0 | 1)
  readonly legalCount: number;        // actual number of valid legal actions (0..K)
}

// ---------------------------------------------------------------------------
// Static Maine Graph Topology Exports (`ALL_PAIRS_DIST`, `ADJ_MATRIX`, `LOC_TOWN`)
// ---------------------------------------------------------------------------

/** Town index (`0..3`) for each of the 24 canonical Maine locations. */
export const LOC_TOWN: Int32Array = (() => {
  const arr = new Int32Array(24);
  for (let i = 0; i < 24; i += 1) {
    arr[i] = TOWN_TO_IDX[LOCATIONS[LOCATION_IDS[i]!].town];
  }
  return arr;
})();

/** Row-major `24 * 24` undirected adjacency matrix (`1` if connected, `0` else; 62 ones). */
export const ADJ_MATRIX: Uint8Array = (() => {
  const mat = new Uint8Array(24 * 24);
  for (let u = 0; u < 24; u += 1) {
    for (const nbId of BOARD_ADJACENCY[LOCATION_IDS[u]!]) {
      const v = LOC_TO_IDX[nbId];
      mat[u * 24 + v] = 1;
    }
  }
  return mat;
})();

/** Row-major `24 * 24` unweighted BFS shortest-path distance matrix (diameter 10). */
export const ALL_PAIRS_DIST: Int32Array = (() => {
  const mat = new Int32Array(24 * 24);
  mat.fill(99);
  const queue = new Int32Array(24);
  for (let src = 0; src < 24; src += 1) {
    const base = src * 24;
    mat[base + src] = 0;
    let head = 0;
    let tail = 0;
    queue[tail++] = src;
    while (head < tail) {
      const cur = queue[head++]!;
      const nextDist = mat[base + cur]! + 1;
      for (const nbId of BOARD_ADJACENCY[LOCATION_IDS[cur]!]) {
        const nb = LOC_TO_IDX[nbId];
        if (mat[base + nb]! > nextDist) {
          mat[base + nb] = nextDist;
          queue[tail++] = nb;
        }
      }
    }
  }
  return mat;
})();

// ---------------------------------------------------------------------------
// Internal Lookup Tables & Public History Helpers
// ---------------------------------------------------------------------------

const START_LOC_IDX = LOC_TO_IDX[START_LOCATION_ID];

const GATE_LOC_INDICES: readonly [number, number, number, number] = [
  LOC_TO_IDX[TOWNS.portland.gateLocationId],
  LOC_TO_IDX[TOWNS.bangor.gateLocationId],
  LOC_TO_IDX[TOWNS.eastport.gateLocationId],
  LOC_TO_IDX[TOWNS.bar_harbor.gateLocationId],
];

const PHASE_TO_IDX: Readonly<Record<TurnPhase, number>> = {
  actions: 0,
  draw: 1,
  summon: 2,
  game_over: 3,
};

const PROMPT_KIND_TO_CODE: Readonly<Record<PendingInteraction['kind'], number>> = {
  hand_limit_discard: 1,
  shoggoth_tie_break: 2,
  insane_seal_sanctuary: 3,
  atlach_nacha_choice: 4,
  shudde_mell_loss: 5,
  tsathoggua_discard: 6,
  bowdoin_folio_order: 7,
  between_dread_rising: 8,
  insane_illusionist_must_play_relic: 9,
  between_summoning_cards: 10,
  post_summoning_window: 11,
};

const CARD_LABEL_TO_TYPE: ReadonlyMap<string, number> = (() => {
  const m = new Map<string, number>();
  for (let t = 0; t < 4; t += 1) {
    m.set(`${TOWNS[TOWN_IDS[t]!].name} Clue`, t);
  }
  for (let r = 0; r < RELIC_IDS.length; r += 1) {
    m.set(RELICS[RELIC_IDS[r]!].name, 4 + r);
  }
  m.set('Dread Rising', CARD_TYPE_DREAD);
  return m;
})();

const ACTION_ONLY_EVENT_KINDS = new Set<string>([
  'investigator_moved',
  'cultist_defeated',
  'shoggoth_defeated',
  'clue_traded',
  'relic_traded',
  'gate_sealed',
  'relic_played',
  'cards_drawn',
  'dread_rising_triggered',
  'turn_started',
  'investigator_cured',
  'game_won',
]);

function cardToType(card: PlayerCard): number {
  if (card.kind === 'clue') {
    return TOWN_TO_IDX[card.town];
  }
  if (card.kind === 'relic') {
    return 4 + RELIC_TO_IDX[card.relicId];
  }
  return CARD_TYPE_DREAD;
}

function distToNearestOpenGate(state: GameState, locIdx: number): number {
  let best = 99;
  const base = locIdx * 24;
  for (let t = 0; t < 4; t += 1) {
    if (!state.gates[TOWN_IDS[t]!].sealed) {
      const d = ALL_PAIRS_DIST[base + GATE_LOC_INDICES[t]!]!;
      if (d < best) {
        best = d;
      }
    }
  }
  return best;
}

function bestOpenGateForPlayer(state: GameState, playerIdx: number): number {
  const inv = state.investigators[playerIdx]!;
  const counts = [0, 0, 0, 0];
  for (const card of inv.hand) {
    if (card.kind === 'clue') {
      counts[TOWN_TO_IDX[card.town]]! += 1;
    }
  }
  const pLoc = LOC_TO_IDX[inv.locationId];
  const base = pLoc * 24;
  let bestG = -1;
  let bestC = -1;
  let bestD = 999;
  for (let t = 0; t < 4; t += 1) {
    if (state.gates[TOWN_IDS[t]!].sealed) {
      continue;
    }
    const gl = GATE_LOC_INDICES[t]!;
    const d = ALL_PAIRS_DIST[base + gl]!;
    const c = counts[t]!;
    if (c > bestC || (c === bestC && d < bestD)) {
      bestC = c;
      bestD = d;
      bestG = gl;
    }
  }
  return bestG;
}

function getPromptOwnerIndex(state: GameState): number {
  const top = state.pendingPromptQueue[0];
  if (top !== undefined) {
    let ownerId: InvestigatorId | undefined;
    if (
      top.kind === 'hand_limit_discard' ||
      top.kind === 'insane_seal_sanctuary' ||
      top.kind === 'insane_illusionist_must_play_relic'
    ) {
      ownerId = top.investigatorId;
    } else if (top.kind === 'bowdoin_folio_order') {
      ownerId = top.actorId;
    } else if (top.kind === 'atlach_nacha_choice') {
      ownerId = top.pendingInvestigatorIds[0];
    }
    if (ownerId !== undefined) {
      const idx = state.investigators.findIndex((i) => i.id === ownerId);
      if (idx >= 0) {
        return idx;
      }
    }
  }
  return state.activePlayerIndex;
}

function relPlayerIndex(playerIdx: number, activeIdx: number, numPlayers: number): number {
  if (playerIdx < 0 || playerIdx >= numPlayers) {
    return PLAYER_REL_PAD;
  }
  let r = playerIdx - activeIdx;
  if (r < 0) {
    r += numPlayers;
  }
  return r;
}

function evalClueConcentration(
  cluesPt: readonly (readonly number[])[],
  state: GameState,
  numPlayers: number,
): number {
  let tot = 0;
  for (let t = 0; t < 4; t += 1) {
    if (state.gates[TOWN_IDS[t]!].sealed) {
      continue;
    }
    let mx = 0;
    for (let p = 0; p < numPlayers; p += 1) {
      const v = cluesPt[p]![t]!;
      if (v > mx) {
        mx = v;
      }
    }
    tot += mx;
  }
  return tot;
}

/**
 * Determine whether at least one player/system action has been applied after
 * initial setup (`rl/sim/engine.py:S_FIRST_ACTION >= 0`).
 */
function hasFirstActionBeenTaken(
  state: GameState,
  eventHistory: readonly ResolutionEvent[],
): boolean {
  const active = getActiveInvestigator(state);
  if (
    state.turnNumber > 1 ||
    state.turnPhase !== 'actions' ||
    state.actionsRemaining !== getInvestigatorMaxActions(active) ||
    state.removedRelics.length > 0 ||
    state.outcome.status !== 'ongoing' ||
    (state.totalPlayerDeckDraws ?? 0) > 0 ||
    state.activeRelicEffects.skipNextSummoningStep ||
    state.activeRelicEffects.nextGateSealCostReduction > 0 ||
    state.activeRelicEffects.strongboxImmunity !== null
  ) {
    return true;
  }
  for (const inv of state.investigators) {
    if (
      inv.playedRelicThisTurn ||
      inv.usedSlayerDiscountThisTurn ||
      inv.usedInsaneCorrespondentFreeTakeThisTurn ||
      inv.defeatedCultistAtLocationThisTurn !== null
    ) {
      return true;
    }
  }
  let sawPromptOpened = false;
  for (let i = 0; i < eventHistory.length; i += 1) {
    const e = eventHistory[i]!;
    if (ACTION_ONLY_EVENT_KINDS.has(e.kind)) {
      return true;
    }
    if (sawPromptOpened) {
      // createGame always stops immediately upon pushing a setup prompt, so any
      // subsequent event strictly follows a player resolution action.
      return true;
    }
    if (e.kind === 'prompt_opened') {
      sawPromptOpened = true;
    }
  }
  if (sawPromptOpened && state.pendingPromptQueue.length === 0) {
    return true;
  }
  return false;
}

/**
 * Reconstruct the `removedDreadRisingCount` (`0..4`) at the moment each card
 * currently in `state.playerDiscard` was discarded, strictly from public
 * `ResolutionEvent[]` history (`rl/sim/engine.py:O_PDISC_SEG`).
 */
export function reconstructPlayerDiscardDreadSegs(
  state: GameState,
  eventHistory: readonly ResolutionEvent[],
): Int32Array {
  const pdLen = Math.min(state.playerDiscard.length, PDISC_MAX_LEN);
  const out = new Int32Array(pdLen);
  if (pdLen === 0) {
    return out;
  }

  interface SimDiscardEntry {
    readonly cardType: number;
    readonly seg: number;
    readonly flexibleTown: boolean;
  }

  const simDiscard: SimDiscardEntry[] = [];
  let dreadSeen = 0;
  let yigActive = false;

  for (let i = 0; i < eventHistory.length; i += 1) {
    const e = eventHistory[i]!;

    if (e.kind === 'old_one_awakened' && e.affectedOldOne === 'yig') {
      yigActive = true;
    } else if (e.kind === 'old_one_canceled' && e.affectedOldOne === 'yig') {
      yigActive = false;
    }

    if (e.kind === 'cards_drawn') {
      if (e.cardRevealed?.deck === 'player') {
        if (e.cardRevealed.isDreadRising) {
          const matches = e.cardRevealed.label.match(/Dread Rising/g);
          const cnt = matches !== null ? matches.length : 1;
          dreadSeen = Math.min(4, dreadSeen + cnt);
        }
      } else {
        // Mariner's Sandglass (`Recovers <Card>`) or Insane Correspondent (`Reclaims <Card>`)
        let cardLabel: string | null = null;
        const recIdx = e.title.indexOf(' Recovers ');
        if (recIdx >= 0) {
          cardLabel = e.title.slice(recIdx + ' Recovers '.length);
        } else {
          const reclIdx = e.title.indexOf(' Reclaims ');
          if (reclIdx >= 0) {
            cardLabel = e.title.slice(reclIdx + ' Reclaims '.length);
          }
        }
        if (cardLabel !== null) {
          const targetType = CARD_LABEL_TO_TYPE.get(cardLabel);
          if (targetType !== undefined) {
            let rmIdx = simDiscard.findIndex((entry) => entry.cardType === targetType);
            if (rmIdx < 0 && targetType < 4) {
              rmIdx = simDiscard.findIndex((entry) => entry.flexibleTown);
            }
            if (rmIdx >= 0) {
              simDiscard.splice(rmIdx, 1);
            }
          }
        }
      }
      continue;
    }

    if (e.kind === 'card_discarded') {
      const discIdx = e.title.indexOf(' Discards ');
      const label = discIdx >= 0 ? e.title.slice(discIdx + ' Discards '.length) : '';
      const ctype = CARD_LABEL_TO_TYPE.get(label) ?? -1;
      simDiscard.push({ cardType: ctype, seg: dreadSeen, flexibleTown: false });
      continue;
    }

    if (e.kind === 'investigator_moved' && e.title.includes('Rides Bus')) {
      const m = / discards (.+?) at /.exec(e.narrative);
      const label = m?.[1] ?? '';
      const ctype = CARD_LABEL_TO_TYPE.get(label) ?? -1;
      simDiscard.push({ cardType: ctype, seg: dreadSeen, flexibleTown: false });
      continue;
    }

    if (e.kind === 'gate_sealed' && e.affectedRelic === undefined) {
      const m = /using (\d+) Clue/.exec(e.narrative);
      const count = m?.[1] !== undefined ? Number.parseInt(m[1], 10) : 0;
      const town = e.affectedTowns?.[0];
      const primaryType = town !== undefined ? TOWN_TO_IDX[town] : -1;
      for (let c = 0; c < count; c += 1) {
        simDiscard.push({
          cardType: primaryType,
          seg: dreadSeen,
          flexibleTown: yigActive,
        });
      }
    }
  }

  const fallbackSeg = Math.max(0, Math.min(4, state.removedDreadRisingCount));
  if (simDiscard.length === state.playerDiscard.length) {
    for (let i = 0; i < pdLen; i += 1) {
      out[i] = Math.max(0, Math.min(4, simDiscard[i]!.seg));
    }
  } else {
    const copyLen = Math.min(pdLen, simDiscard.length);
    for (let i = 0; i < copyLen; i += 1) {
      out[i] = Math.max(0, Math.min(4, simDiscard[i]!.seg));
    }
    for (let i = copyLen; i < pdLen; i += 1) {
      out[i] = fallbackSeg;
    }
  }

  return out;
}

// ---------------------------------------------------------------------------
// Primary Public-Info V2 State & Legal Action Featurizer
// ---------------------------------------------------------------------------

/**
 * Encode `GameState`, `legalActions`, and public `eventHistory` into the locked
 * 20-tensor V2 public representation (`FeaturizedStateV2`).
 *
 * Matches `rl/sim/featurizer_v2.py` (`featurize_public_v2_row` +
 * `featurize_actions_v2_row`) bit-for-bit on every integer/mask tensor and
 * `< 1e-6` on every float32 tensor.
 */
export function featurizePublicV2(
  state: GameState,
  legalActions?: readonly LegalAction[],
  eventHistory: readonly ResolutionEvent[] = [],
  gatesToWin = 4,
): FeaturizedStateV2 {
  const actions = legalActions ?? getLegalActions(state);
  const numPlayers = state.investigators.length as PlayerCount;
  const actP = state.activePlayerIndex;
  const diffIdx = DIFF_TO_IDX[state.difficulty];
  const pOwner = getPromptOwnerIndex(state);

  const loc_cat = new Int32Array(24 * LOC_CAT_DIM);
  const loc_dense = new Float32Array(24 * LOC_DENSE_DIM);
  const inv_cat = new Int32Array(4 * INV_CAT_DIM);
  const inv_dense = new Float32Array(4 * INV_DENSE_DIM);
  const oo_cat = new Int32Array(7 * OO_CAT_DIM);
  const oo_dense = new Float32Array(7 * OO_DENSE_DIM);
  const relic_cat = new Int32Array(12 * RELIC_CAT_DIM);
  const relic_dense = new Float32Array(12 * RELIC_DENSE_DIM);
  const folio_cat = new Int32Array(FOLIO_MAX_LEN * FOLIO_CAT_DIM);
  const folio_mask = new Uint8Array(FOLIO_MAX_LEN);
  const hand_cat = new Int32Array(HAND_MAX_LEN * HAND_CAT_DIM);
  const hand_dense = new Float32Array(HAND_MAX_LEN * HAND_DENSE_DIM);
  const hand_mask = new Uint8Array(HAND_MAX_LEN);
  const pdisc_cat = new Int32Array(PDISC_MAX_LEN * PDISC_CAT_DIM);
  const pdisc_mask = new Uint8Array(PDISC_MAX_LEN);
  const global_cat = new Int32Array(GLOBAL_CAT_DIM);
  const global_dense = new Float32Array(GLOBAL_DENSE_DIM);

  // Precompute ego-rotated player locations & co-location counts
  const egoLoc = new Int32Array(4);
  egoLoc.fill(LOC_PAD);
  const egoP = new Int32Array(4);
  egoP.fill(-1);
  const locPeerCnt = new Uint8Array(24);
  const playerIdxById = new Map<InvestigatorId, number>();

  for (let p = 0; p < numPlayers; p += 1) {
    playerIdxById.set(state.investigators[p]!.id, p);
  }
  for (let r = 0; r < numPlayers; r += 1) {
    const p = (actP + r) % numPlayers;
    egoP[r] = p;
    const pl = LOC_TO_IDX[state.investigators[p]!.locationId];
    egoLoc[r] = pl;
    locPeerCnt[pl] = locPeerCnt[pl]! + 1;
  }

  // Summoning wave depths, discard ranks (1..sdlen oldest->newest), & revealed-this-step flags
  const waveDepth = computeSummoningWaveDepths(eventHistory, state.summoningDiscard);
  const sdiscRank = new Int32Array(24);
  for (let i = 0; i < state.summoningDiscard.length; i += 1) {
    sdiscRank[LOC_TO_IDX[state.summoningDiscard[i]!]] = i + 1;
  }
  const revThisStep = new Uint8Array(24);
  if (state.summoningProgress !== null) {
    for (const locId of state.summoningProgress.revealedThisStep) {
      revThisStep[LOC_TO_IDX[locId]] = 1;
    }
  }

  // 1. Locations (24) + Wave summary accumulators
  let w1Sz = 0;
  let w1Ic = 0;
  let w2Sz = 0;
  let w2Ic = 0;
  let w3Sz = 0;
  let w3Ic = 0;
  let deepSz = 0;
  let deepIc = 0;
  let discSz = 0;
  let discIc = 0;

  for (let loc = 0; loc < 24; loc += 1) {
    const locId = LOCATION_IDS[loc]!;
    const locDef = LOCATIONS[locId];
    const locState = state.locations[locId];
    const t = LOC_TOWN[loc]!;
    const gate = state.gates[locDef.town];
    const wd = waveDepth[loc]!;

    let wcat: number;
    if (wd < 0) wcat = 0;
    else if (wd === 0) wcat = 1;
    else if (wd === 1) wcat = 2;
    else if (wd === 2) wcat = 3;
    else if (wd === 3) wcat = 4;
    else wcat = 5;

    const hi = SUMMONING_CARDS[locId].hasShoggothMove;
    if (wd === 1) {
      w1Sz += 1;
      if (hi) w1Ic += 1;
    } else if (wd === 2) {
      w2Sz += 1;
      if (hi) w2Ic += 1;
    } else if (wd >= 3) {
      w3Sz += 1;
      if (hi) w3Ic += 1;
    } else if (wd === 0) {
      deepSz += 1;
      if (hi) deepIc += 1;
    } else {
      discSz += 1;
      if (hi) discIc += 1;
    }

    const cOff = loc * LOC_CAT_DIM;
    loc_cat[cOff + 0] = loc;
    loc_cat[cOff + 1] = t;
    loc_cat[cOff + 2] = wcat;
    loc_cat[cOff + 3] = sdiscRank[loc]!;
    loc_cat[cOff + 4] = revThisStep[loc]!;

    const cult = locState.cultists;
    const shog = locState.shoggoths;
    const distOpen = Math.min(distToNearestOpenGate(state, loc), 8);
    const dOff = loc * LOC_DENSE_DIM;

    loc_dense[dOff + 0] = cult / 3.0;
    loc_dense[dOff + 1] = shog / 3.0;
    loc_dense[dOff + 2] = locDef.isGate && !gate.sealed ? 1.0 : 0.0;
    loc_dense[dOff + 3] = locDef.isGate && gate.sealed ? 1.0 : 0.0;
    loc_dense[dOff + 4] = gate.warded ? 1.0 : 0.0;
    loc_dense[dOff + 5] = distOpen / 8.0;

    const distRowBase = loc * 24;
    for (let r = 0; r < 4; r += 1) {
      if (r < numPlayers) {
        const dp = Math.min(ALL_PAIRS_DIST[distRowBase + egoLoc[r]!]!, 8);
        loc_dense[dOff + 6 + r] = dp / 8.0;
      } else {
        loc_dense[dOff + 6 + r] = 1.0;
      }
    }
    loc_dense[dOff + 10] = hi ? 1.0 : 0.0;
    loc_dense[dOff + 11] = locDef.isBusStop ? 1.0 : 0.0;
    loc_dense[dOff + 12] = locDef.isSanctuary ? 1.0 : 0.0;
    loc_dense[dOff + 13] = loc === START_LOC_IDX ? 1.0 : 0.0;
    loc_dense[dOff + 14] = cult >= 2 ? 1.0 : 0.0;
    loc_dense[dOff + 15] = cult >= 3 ? 1.0 : 0.0;
  }

  // 2. Investigators (4, ego-rotated) + Hand cards (32) + Relic status tracking
  const relicStatus = new Int32Array(12);
  relicStatus.fill(7); // default 7 = unseen
  const relicFolioSlot = new Int32Array(12);
  relicFolioSlot.fill(-1);
  const relicDiscPos = new Int32Array(12);
  relicDiscPos.fill(-1);

  const handsCluesTotal = [0, 0, 0, 0];
  let hCur = 0;
  const sb = state.activeRelicEffects.strongboxImmunity;

  for (let r = 0; r < 4; r += 1) {
    const icOff = r * INV_CAT_DIM;
    const idOff = r * INV_DENSE_DIM;

    if (r >= numPlayers) {
      inv_cat[icOff + 0] = ROLE_PAD;
      inv_cat[icOff + 1] = LOC_PAD;
      inv_cat[icOff + 2] = TOWN_PAD;
      inv_cat[icOff + 3] = r;
      inv_cat[icOff + 4] = LOC_PAD;
      continue;
    }

    const p = egoP[r]!;
    const inv = state.investigators[p]!;
    const role = ROLE_TO_IDX[inv.id];
    const ploc = LOC_TO_IDX[inv.locationId];
    const ptown = LOC_TOWN[ploc]!;
    const dcl =
      inv.defeatedCultistAtLocationThisTurn !== null
        ? LOC_TO_IDX[inv.defeatedCultistAtLocationThisTurn]
        : LOC_PAD;
    const hlen = inv.hand.length;

    inv_cat[icOff + 0] = role;
    inv_cat[icOff + 1] = ploc;
    inv_cat[icOff + 2] = ptown;
    inv_cat[icOff + 3] = r;
    inv_cat[icOff + 4] = dcl;

    const pClues = [0, 0, 0, 0];
    let relCnt = 0;
    for (const card of inv.hand) {
      if (card.kind === 'clue') {
        const ct = TOWN_TO_IDX[card.town];
        pClues[ct]! += 1;
        handsCluesTotal[ct]! += 1;
      } else {
        relCnt += 1;
        relicStatus[RELIC_TO_IDX[card.relicId]] = r;
      }
    }

    let maxOpenClue = 0;
    let anyOpen = false;
    for (let t = 0; t < 4; t += 1) {
      if (!state.gates[TOWN_IDS[t]!].sealed) {
        anyOpen = true;
        if (pClues[t]! > maxOpenClue) {
          maxOpenClue = pClues[t]!;
        }
      }
    }
    if (!anyOpen) {
      for (let t = 0; t < 4; t += 1) {
        if (pClues[t]! > maxOpenClue) {
          maxOpenClue = pClues[t]!;
        }
      }
    }

    const bg = bestOpenGateForPlayer(state, p);
    const distBg =
      bg >= 0 ? Math.min(ALL_PAIRS_DIST[ploc * 24 + bg]!, 8) / 8.0 : 0.0;

    const ownsSb = sb !== null && sb.ownerId === inv.id;

    inv_dense[idOff + 0] = inv.sanity / 4.0;
    inv_dense[idOff + 1] = inv.isInsane ? 1.0 : 0.0;
    inv_dense[idOff + 2] = r === 0 ? state.actionsRemaining / 5.0 : 0.0;
    inv_dense[idOff + 3] = hlen / 8.0;
    inv_dense[idOff + 4] = p === pOwner ? 1.0 : 0.0;
    inv_dense[idOff + 5] = distBg;
    for (let t = 0; t < 4; t += 1) {
      inv_dense[idOff + 6 + t] = pClues[t]! / 5.0;
    }
    inv_dense[idOff + 10] = maxOpenClue / 5.0;
    inv_dense[idOff + 11] = relCnt / 4.0;
    inv_dense[idOff + 12] = inv.usedSlayerDiscountThisTurn ? 1.0 : 0.0;
    inv_dense[idOff + 13] = inv.triggeredInsaneSlayerCheckThisTurn ? 1.0 : 0.0;
    inv_dense[idOff + 14] = inv.usedInsaneCorrespondentFreeTakeThisTurn ? 1.0 : 0.0;
    inv_dense[idOff + 15] = inv.playedRelicThisTurn ? 1.0 : 0.0;
    inv_dense[idOff + 16] = ownsSb ? 1.0 : 0.0;
    inv_dense[idOff + 17] = ownsSb && sb.playedDuringOwnerTurn ? 1.0 : 0.0;
    inv_dense[idOff + 18] = ownsSb ? sb.ownerTurnsEndedSincePlay : 0.0;
    inv_dense[idOff + 19] = LOCATIONS[inv.locationId].isSanctuary ? 1.0 : 0.0;

    // Populate Hand Card tokens (32 max)
    const hasPeer = locPeerCnt[ploc]! >= 2;
    const canGiveRel = !(inv.id === 'illusionist' && inv.isInsane);
    for (let k = 0; k < hlen; k += 1) {
      if (hCur >= HAND_MAX_LEN) {
        break;
      }
      const card = inv.hand[k]!;
      const hcOff = hCur * HAND_CAT_DIM;
      const hdOff = hCur * HAND_DENSE_DIM;

      hand_cat[hcOff + 0] = cardToType(card);
      hand_cat[hcOff + 1] = r;
      hand_mask[hCur] = 1;

      if (card.kind === 'relic') {
        hand_dense[hdOff + 0] = 0.0;
        hand_dense[hdOff + 1] = 1.0;
        hand_dense[hdOff + 2] = 0.0;
        hand_dense[hdOff + 3] = hasPeer && canGiveRel ? 1.0 : 0.0;
      } else {
        const ct = TOWN_TO_IDX[card.town];
        const matchesT = ct === ptown;
        hand_dense[hdOff + 0] = matchesT ? 1.0 : 0.0;
        hand_dense[hdOff + 1] = 0.0;
        hand_dense[hdOff + 2] =
          pClues[ct]! >= 4 && !state.gates[card.town].sealed ? 1.0 : 0.0;
        hand_dense[hdOff + 3] = hasPeer && matchesT ? 1.0 : 0.0;
      }
      hCur += 1;
    }
  }

  for (let i = hCur; i < HAND_MAX_LEN; i += 1) {
    const hcOff = i * HAND_CAT_DIM;
    hand_cat[hcOff + 0] = CARD_TYPE_PAD;
    hand_cat[hcOff + 1] = PLAYER_REL_PAD;
    hand_mask[i] = 0;
  }

  // 3. Old Ones (7) — strictly masked if unrevealed!
  for (let s = 0; s < 7; s += 1) {
    const slot = state.oldOneTrack[s]!;
    const ocOff = s * OO_CAT_DIM;
    const odOff = s * OO_DENSE_DIM;
    oo_cat[ocOff + 0] = s;
    oo_cat[ocOff + 1] = slot.revealed ? OLD_ONE_TO_IDX[slot.oldOneId] : OLD_ONE_UNREVEALED;
    oo_dense[odOff + 0] = slot.revealed ? 1.0 : 0.0;
    oo_dense[odOff + 1] = slot.canceledBySigil ? 1.0 : 0.0;
    oo_dense[odOff + 2] = slot.revealed && !slot.canceledBySigil ? 1.0 : 0.0;
  }

  // 4. Player Discard (60) + Discarded Relic status + Clue discard counts
  const pdlen = state.playerDiscard.length;
  const pdiscSegs = reconstructPlayerDiscardDreadSegs(state, eventHistory);
  const discClues = [0, 0, 0, 0];
  let discRelicCnt = 0;

  for (let i = 0; i < PDISC_MAX_LEN; i += 1) {
    const pcOff = i * PDISC_CAT_DIM;
    if (i < pdlen) {
      const card = state.playerDiscard[i]!;
      pdisc_cat[pcOff + 0] = cardToType(card);
      pdisc_cat[pcOff + 1] = i;
      pdisc_cat[pcOff + 2] = pdiscSegs[i]!;
      pdisc_mask[i] = 1;
      if (card.kind === 'clue') {
        discClues[TOWN_TO_IDX[card.town]]! += 1;
      } else {
        const rid = RELIC_TO_IDX[card.relicId];
        relicStatus[rid] = 5;
        relicDiscPos[rid] = i;
        discRelicCnt += 1;
      }
    } else {
      pdisc_cat[pcOff + 0] = CARD_TYPE_PAD;
      pdisc_cat[pcOff + 1] = 0;
      pdisc_cat[pcOff + 2] = 0;
      pdisc_mask[i] = 0;
    }
  }

  // Played/Removed Relics
  const remRelLen = state.removedRelics.length;
  for (let i = 0; i < remRelLen; i += 1) {
    relicStatus[RELIC_TO_IDX[state.removedRelics[i]!]] = 4;
  }

  // 5. Bowdoin Folio Public Top-Deck Memory (4)
  // Uses `state.knownTopDeck`, OR `prompt.peekedCards` during active `bowdoin_folio_order`
  const topPrompt = state.pendingPromptQueue[0];
  const knownCards =
    topPrompt?.kind === 'bowdoin_folio_order'
      ? topPrompt.peekedCards
      : (state.knownTopDeck ?? []);
  const effFkLen = Math.min(FOLIO_MAX_LEN, knownCards.length);

  for (let k = 0; k < FOLIO_MAX_LEN; k += 1) {
    const fcOff = k * FOLIO_CAT_DIM;
    folio_cat[fcOff + 1] = k;
    if (k < effFkLen) {
      const card = knownCards[k]!;
      folio_cat[fcOff + 0] = cardToType(card);
      folio_mask[k] = 1;
      if (card.kind === 'relic') {
        const rid = RELIC_TO_IDX[card.relicId];
        relicStatus[rid] = 6;
        relicFolioSlot[rid] = k;
      }
    } else {
      folio_cat[fcOff + 0] = CARD_TYPE_PAD;
      folio_mask[k] = 0;
    }
  }

  // 6. Relics (12)
  const pdDenom = pdlen > 0 ? pdlen : 1.0;
  for (let rid = 0; rid < 12; rid += 1) {
    const rcOff = rid * RELIC_CAT_DIM;
    const rdOff = rid * RELIC_DENSE_DIM;
    relic_cat[rcOff + 0] = rid;
    relic_cat[rcOff + 1] = relicStatus[rid]!;
    relic_dense[rdOff + 0] =
      relicFolioSlot[rid]! >= 0 ? (relicFolioSlot[rid]! + 1) / 4.0 : 0.0;
    relic_dense[rdOff + 1] =
      relicDiscPos[rid]! >= 0 ? (relicDiscPos[rid]! + 1) / pdDenom : 0.0;
    relic_dense[rdOff + 2] = RELICS[RELIC_IDS[rid]!].actionsPhaseOnly ? 1.0 : 0.0;
  }

  // 7. Global Categorical (4) & Dense (44)
  const hasPrompt = topPrompt !== undefined;
  global_cat[0] = diffIdx;
  global_cat[1] = numPlayers - 2;
  global_cat[2] = hasPrompt
    ? 3 + PROMPT_KIND_TO_CODE[topPrompt.kind]
    : PHASE_TO_IDX[state.turnPhase];
  global_cat[3] = hasPrompt ? relPlayerIndex(pOwner, actP, numPlayers) : PLAYER_REL_PAD;

  let sealedCnt = 0;
  for (const town of TOWN_IDS) {
    if (state.gates[town].sealed) {
      sealedCnt += 1;
    }
  }
  const revOO = getRevealedOldOnesCount(state);
  const sRate = getCurrentSummoningRate(state);
  const folioAt = computeFolioDrawAt(eventHistory);
  const dread = computeDreadOutlook(
    state.difficulty,
    numPlayers,
    state.playerDeck.length,
    state.removedDreadRisingCount,
    folioAt,
  );
  const dSafe = Math.min(dread.safe, 16);

  global_dense[0] = sealedCnt / 4.0;
  global_dense[1] = revOO / 7.0;
  global_dense[2] = state.cultistSupply / 26.0;
  global_dense[3] = state.azathothRemovedCultists / 3.0;
  global_dense[4] = state.shoggothSupply / 3.0;
  global_dense[5] = sRate / 3.0;
  global_dense[6] = state.removedDreadRisingCount / 4.0;
  global_dense[7] = w1Sz / 24.0;
  global_dense[8] = w1Sz > 0 ? w1Ic / w1Sz : 0.0;
  global_dense[9] = w2Sz / 24.0;
  global_dense[10] = w2Sz > 0 ? w2Ic / w2Sz : 0.0;
  global_dense[11] = w3Sz / 24.0;
  global_dense[12] = w3Sz > 0 ? w3Ic / w3Sz : 0.0;
  global_dense[13] = deepSz / 24.0;
  global_dense[14] = deepSz > 0 ? deepIc / deepSz : 0.0;
  global_dense[15] = discSz / 24.0;
  global_dense[16] = discSz > 0 ? discIc / discSz : 0.0;
  global_dense[17] = dread.nextDrawProb;
  global_dense[18] = dSafe / 16.0;

  const dreadDrawIndices = state.dreadRisingDrawIndices ?? [];
  for (let k = 0; k < 4; k += 1) {
    const idx = dreadDrawIndices[k];
    global_dense[19 + k] = idx !== undefined && idx > 0 ? idx / 56.0 : 0.0;
  }

  global_dense[23] = state.activeRelicEffects.skipNextSummoningStep ? 1.0 : 0.0;
  global_dense[24] = state.activeRelicEffects.nextGateSealCostReduction;
  global_dense[25] = hasFirstActionBeenTaken(state, eventHistory) ? 1.0 : 0.0;
  global_dense[26] = state.relicReserve.length / 8.0;
  global_dense[27] = state.playerDeck.length / 52.0;
  global_dense[28] = state.summoningDeck.length / 24.0;
  global_dense[29] = Math.min(state.turnNumber, 60) / 30.0;
  global_dense[30] = gatesToWin / 4.0;

  let hlExc = 0.0;
  let tsRem = 0.0;
  let smRem = 0.0;
  let bdRem = 0.0;
  if (topPrompt !== undefined) {
    if (topPrompt.kind === 'hand_limit_discard') {
      const hpIdx = playerIdxById.get(topPrompt.investigatorId);
      if (hpIdx !== undefined) {
        const ex = state.investigators[hpIdx]!.hand.length - topPrompt.mustReduceTo;
        if (ex > 0) {
          hlExc = ex / 4.0;
        }
      }
    } else if (topPrompt.kind === 'tsathoggua_discard') {
      tsRem = topPrompt.totalCardsToDiscard / 4.0;
    } else if (topPrompt.kind === 'shudde_mell_loss') {
      smRem = topPrompt.totalSanityToLose / 5.0;
    } else if (topPrompt.kind === 'between_dread_rising') {
      bdRem = topPrompt.remainingDreadRisingCount / 2.0;
    }
  }
  global_dense[31] = hlExc;
  global_dense[32] = tsRem;
  global_dense[33] = smRem;
  global_dense[34] = bdRem;

  const cpt = 11 - DIFFICULTIES[state.difficulty].cluesRemovedPerTown;
  for (let t = 0; t < 4; t += 1) {
    const unseen = Math.max(0, cpt - handsCluesTotal[t]! - discClues[t]!);
    global_dense[35 + t] = unseen / 11.0;
  }

  global_dense[39] = remRelLen / 12.0;
  global_dense[40] = discRelicCnt / 12.0;
  global_dense[41] = effFkLen / 4.0;
  global_dense[42] = sb !== null ? 1.0 : 0.0;
  global_dense[43] = Math.min(state.totalPlayerDeckDraws ?? 0, 56) / 56.0;

  // 8. Legal Actions (`act_cat[K*8]`, `act_dense[K*20]`, `legal_mask[K]`)
  const legalCount = actions.length;
  const kPad = Math.max(1, legalCount);
  const act_cat = new Int32Array(kPad * ACT_CAT_V2_DIM);
  const act_dense = new Float32Array(kPad * ACT_DENSE_V2_DIM);
  const legal_mask = new Uint8Array(kPad);

  if (legalCount === 0) {
    act_cat[0] = ACTION_TYPE_PAD;
    act_cat[1] = LOC_PAD;
    act_cat[2] = TOWN_PAD;
    act_cat[3] = PLAYER_REL_PAD;
    act_cat[4] = ROLE_PAD;
    act_cat[5] = RELIC_PAD;
    act_cat[6] = OLD_ONE_UNREVEALED;
    act_cat[7] = LOC_PAD;
    legal_mask[0] = 0;
  } else {
    const active = getActiveInvestigator(state);
    const actLocIdx = LOC_TO_IDX[active.locationId];
    const immune = sb !== null;

    const cluesPt: number[][] = [];
    for (let p = 0; p < numPlayers; p += 1) {
      const inv = state.investigators[p]!;
      const row = [0, 0, 0, 0];
      for (const card of inv.hand) {
        if (card.kind === 'clue') {
          row[TOWN_TO_IDX[card.town]]! += 1;
        }
      }
      cluesPt.push(row);
    }
    const baseConc = evalClueConcentration(cluesPt, state, numPlayers);
    const actBg = bestOpenGateForPlayer(state, actP);
    const actBd = actBg >= 0 ? ALL_PAIRS_DIST[actLocIdx * 24 + actBg]! : 0;

    for (let k = 0; k < legalCount; k += 1) {
      legal_mask[k] = 1;
      const legal = actions[k]!;
      const a = legal.action;
      const atype = ACTION_TYPE_TO_IDX[a.type];

      let tLoc = LOC_PAD;
      let tTown = TOWN_PAD;
      let tPrel = PLAYER_REL_PAD;
      let tRel = RELIC_PAD;
      let tOO = OLD_ONE_UNREVEALED;
      let sLoc = LOC_PAD;
      let primaryCardType = -1;
      let isFreeRelTrade = 0.0;

      let cost = 0;
      let sanityRisk = 0.0;
      let cluesSpent = 0.0;
      let cultRem = 0.0;
      let shogRem = 0.0;
      let isSeal = 0.0;
      let redOverflow = 0.0;
      let closerGate = 0.0;
      let concDelta = 0.0;
      let isFree = 0.0;
      let isNoop = 0.0;
      let sanDelta = 0.0;
      let causesIns = 0.0;
      let aux1 = 0.0;
      let aux2 = 0.0;

      switch (a.type) {
        case 'walk': {
          cost = 1;
          tLoc = LOC_TO_IDX[a.to];
          tTown = LOC_TOWN[tLoc]!;
          sLoc = a.via !== undefined ? LOC_TO_IDX[a.via] : actLocIdx;
          const moved = a.to !== active.locationId;
          const rShog = state.locations[a.to].shoggoths > 0;
          const rSlay =
            moved &&
            active.id === 'slayer' &&
            active.isInsane &&
            !active.triggeredInsaneSlayerCheckThisTurn &&
            state.locations[a.to].cultists === 0;
          if (!immune && (rShog || rSlay)) {
            sanityRisk = 1.0;
            if (rShog && !active.isInsane && active.sanity === 1) {
              causesIns = 1.0;
            }
          }
          if (actBg >= 0) {
            const nd = ALL_PAIRS_DIST[tLoc * 24 + actBg]!;
            if (nd < actBd) closerGate = 1.0;
            else if (nd > actBd) closerGate = -1.0;
          }
          break;
        }

        case 'take_bus': {
          cost = 1;
          tLoc = LOC_TO_IDX[a.to];
          sLoc = actLocIdx;
          const discarded = active.hand.find((c) => c.uid === a.discardCardUid);
          const ct =
            discarded && discarded.kind === 'clue'
              ? TOWN_TO_IDX[discarded.town]
              : LOC_TOWN[tLoc]!;
          primaryCardType = ct;
          tTown = ct;
          cluesSpent = 1.0;
          if (active.hand.length >= getInvestigatorHandLimit(active)) {
            redOverflow = 1.0;
          }
          const rShog = state.locations[a.to].shoggoths > 0;
          const rSlay =
            active.id === 'slayer' &&
            active.isInsane &&
            !active.triggeredInsaneSlayerCheckThisTurn &&
            state.locations[a.to].cultists === 0;
          if (!immune && (rShog || rSlay)) {
            sanityRisk = 1.0;
            if (rShog && !active.isInsane && active.sanity === 1) {
              causesIns = 1.0;
            }
          }
          if (actBg >= 0) {
            const nd = ALL_PAIRS_DIST[tLoc * 24 + actBg]!;
            if (nd < actBd) closerGate = 1.0;
            else if (nd > actBd) closerGate = -1.0;
          }
          cluesPt[actP]![ct]! -= 1;
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          cluesPt[actP]![ct]! += 1;
          break;
        }

        case 'correspondent_bus_hop': {
          cost = 1;
          tLoc = LOC_TO_IDX[a.to];
          sLoc = actLocIdx;
          tTown = LOC_TOWN[tLoc]!;
          if (!immune && state.locations[a.to].shoggoths > 0) {
            sanityRisk = 1.0;
            if (!active.isInsane && active.sanity === 1) {
              causesIns = 1.0;
            }
          }
          if (actBg >= 0) {
            const nd = ALL_PAIRS_DIST[tLoc * 24 + actBg]!;
            if (nd < actBd) closerGate = 1.0;
            else if (nd > actBd) closerGate = -1.0;
          }
          break;
        }

        case 'use_gate': {
          cost = 1;
          tLoc = LOC_TO_IDX[a.to];
          sLoc = actLocIdx;
          tTown = LOC_TOWN[tLoc]!;
          if (!immune) {
            sanityRisk = 1.0;
            if (!active.isInsane && active.sanity === 1) {
              causesIns = 1.0;
            }
          }
          if (actBg >= 0) {
            const nd = ALL_PAIRS_DIST[tLoc * 24 + actBg]!;
            if (nd < actBd) closerGate = 1.0;
            else if (nd > actBd) closerGate = -1.0;
          }
          break;
        }

        case 'defeat_cultist': {
          cost = 1;
          tLoc = actLocIdx;
          tTown = LOC_TOWN[actLocIdx]!;
          cultRem =
            active.id === 'slayer' ? state.locations[active.locationId].cultists : 1.0;
          break;
        }

        case 'defeat_shoggoth': {
          cost =
            active.id === 'slayer' && !active.isInsane && !active.usedSlayerDiscountThisTurn
              ? 1
              : 3;
          tLoc = actLocIdx;
          tTown = LOC_TOWN[actLocIdx]!;
          shogRem = 1.0;
          break;
        }

        case 'give_clue': {
          const targetIdx = playerIdxById.get(a.toInvestigatorId) ?? -1;
          const target = state.investigators[targetIdx]!;
          const card = active.hand.find((c) => c.uid === a.cardUid);
          const ct =
            card && card.kind === 'clue'
              ? TOWN_TO_IDX[card.town]
              : LOC_TOWN[actLocIdx]!;
          primaryCardType = ct;
          cost =
            (active.id === 'investigator' && active.isInsane) ||
            (target.id === 'investigator' && target.isInsane)
              ? 2
              : 1;
          tLoc = actLocIdx;
          tTown = ct;
          tPrel = relPlayerIndex(targetIdx, actP, numPlayers);
          if (active.hand.length >= getInvestigatorHandLimit(active)) {
            redOverflow = 1.0;
          }
          cluesPt[actP]![ct]! -= 1;
          cluesPt[targetIdx]![ct]! += 1;
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          cluesPt[actP]![ct]! += 1;
          cluesPt[targetIdx]![ct]! -= 1;
          break;
        }

        case 'take_clue': {
          const srcIdx = playerIdxById.get(a.fromInvestigatorId) ?? -1;
          const src = state.investigators[srcIdx]!;
          const card = src.hand.find((c) => c.uid === a.cardUid);
          const ct =
            card && card.kind === 'clue'
              ? TOWN_TO_IDX[card.town]
              : LOC_TOWN[actLocIdx]!;
          primaryCardType = ct;
          cost =
            (active.id === 'investigator' && active.isInsane) ||
            (src.id === 'investigator' && src.isInsane)
              ? 2
              : 1;
          tLoc = actLocIdx;
          tTown = ct;
          tPrel = relPlayerIndex(srcIdx, actP, numPlayers);
          cluesPt[srcIdx]![ct]! -= 1;
          cluesPt[actP]![ct]! += 1;
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          cluesPt[srcIdx]![ct]! += 1;
          cluesPt[actP]![ct]! -= 1;
          break;
        }

        case 'give_relic': {
          const actorIdx = playerIdxById.get(a.actorId) ?? actP;
          const actorInv = state.investigators[actorIdx]!;
          const targetIdx = playerIdxById.get(a.toInvestigatorId) ?? -1;
          const card = actorInv.hand.find((c) => c.uid === a.cardUid);
          if (card && card.kind === 'relic') {
            tRel = RELIC_TO_IDX[card.relicId];
            primaryCardType = 4 + tRel;
          }
          const free = a.asFreeIllusionistAction === true || legal.actionCost === 0;
          cost = free ? 0 : 1;
          isFree = free ? 1.0 : 0.0;
          isFreeRelTrade = isFree;
          tLoc = LOC_TO_IDX[actorInv.locationId];
          tPrel = relPlayerIndex(targetIdx, actP, numPlayers);
          if (actorInv.hand.length >= getInvestigatorHandLimit(actorInv)) {
            redOverflow = 1.0;
          }
          break;
        }

        case 'take_relic': {
          const actorIdx = playerIdxById.get(a.actorId) ?? actP;
          const actorInv = state.investigators[actorIdx]!;
          const giverIdx = playerIdxById.get(a.fromInvestigatorId) ?? -1;
          const giverInv = state.investigators[giverIdx]!;
          const card = giverInv.hand.find((c) => c.uid === a.cardUid);
          if (card && card.kind === 'relic') {
            tRel = RELIC_TO_IDX[card.relicId];
            primaryCardType = 4 + tRel;
          }
          const free = a.asFreeIllusionistAction === true || legal.actionCost === 0;
          cost = free ? 0 : 1;
          isFree = free ? 1.0 : 0.0;
          isFreeRelTrade = isFree;
          tLoc = LOC_TO_IDX[actorInv.locationId];
          tPrel = relPlayerIndex(giverIdx, actP, numPlayers);
          break;
        }

        case 'seal_gate': {
          cost = 1;
          tLoc = actLocIdx;
          tTown = LOC_TOWN[actLocIdx]!;
          cluesSpent = a.discardCardUids.length;
          isSeal = 1.0;
          const bl = tTown * 6;
          let cc = 0;
          for (let l = bl; l < bl + 6; l += 1) {
            if (state.locations[LOCATION_IDS[l]!].cultists > 0) {
              cc += 1;
            }
          }
          cultRem = Math.min(cc, 4);
          if (active.hand.length >= getInvestigatorHandLimit(active)) {
            redOverflow = 1.0;
          }
          if (active.isInsane) {
            sanDelta = 4.0;
          }
          break;
        }

        case 'esotericist_move_cultist': {
          cost = 1;
          sLoc = LOC_TO_IDX[a.from];
          tLoc = LOC_TO_IDX[a.to];
          tTown = LOC_TOWN[tLoc]!;
          if (state.locations[a.from].cultists >= 3) {
            aux1 = 1.0;
          }
          aux2 = state.locations[a.to].cultists / 3.0;
          break;
        }

        case 'esotericist_move_shoggoth': {
          cost = 2;
          sLoc = LOC_TO_IDX[a.from];
          tLoc = LOC_TO_IDX[a.to];
          tTown = LOC_TOWN[tLoc]!;
          const df = distToNearestOpenGate(state, sLoc);
          const dt = distToNearestOpenGate(state, tLoc);
          if (dt > df) {
            aux1 = 1.0;
          }
          aux2 = (dt - df) / 2.0;
          if (!immune) {
            for (const inv of state.investigators) {
              if (inv.locationId === a.to) {
                sanityRisk = 1.0;
                if (!inv.isInsane && inv.sanity === 1) {
                  causesIns = 1.0;
                }
              }
            }
          }
          break;
        }

        case 'esotericist_insane_move_cultists': {
          cost = 1;
          const m0 = a.moves[0]!;
          const m1 = a.moves[1];
          sLoc = LOC_TO_IDX[m0.from];
          tLoc = LOC_TO_IDX[m0.to];
          tTown = LOC_TOWN[tLoc]!;
          if (
            state.locations[m0.from].cultists >= 3 ||
            (m1 !== undefined && state.locations[m1.from].cultists >= 3)
          ) {
            aux1 = 1.0;
          }
          aux2 = a.moves.length / 2.0;
          break;
        }

        case 'correspondent_insane_recover_clue': {
          isFree = 1.0;
          const card = state.playerDiscard.find((c) => c.uid === a.cardUid);
          const ct =
            card && card.kind === 'clue'
              ? TOWN_TO_IDX[card.town]
              : LOC_TOWN[actLocIdx]!;
          primaryCardType = ct;
          tLoc = actLocIdx;
          tTown = ct;
          cluesPt[actP]![ct]! += 1;
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          cluesPt[actP]![ct]! -= 1;
          break;
        }

        case 'play_relic': {
          const actorIdx = playerIdxById.get(a.actorId) ?? actP;
          const actorInv = state.investigators[actorIdx]!;
          const payload = a.payload;
          const rid = RELIC_TO_IDX[payload.relicId];
          primaryCardType = 4 + rid;
          isFree = state.turnPhase === 'actions' ? 1.0 : 0.0;
          tRel = rid;
          tPrel = relPlayerIndex(actorIdx, actP, numPlayers);
          const exempt = actorInv.id === 'illusionist' && actorInv.isInsane;
          if (!immune && RELICS[payload.relicId].requiresSanityRoll && !exempt) {
            sanityRisk = 1.0;
            if (!actorInv.isInsane && actorInv.sanity === 1) {
              causesIns = 1.0;
            }
          }
          if (actorInv.hand.length >= getInvestigatorHandLimit(actorInv)) {
            redOverflow = 1.0;
          }
          aux1 = actorIdx !== actP ? 1.0 : 0.0;

          let sub = 0;
          switch (payload.relicId) {
            case 'beacon_lamp':
              if (payload.mode === 'shoggoth') {
                sub = 0;
                tLoc = LOC_TO_IDX[payload.targetLocation];
                tTown = LOC_TOWN[tLoc]!;
                shogRem = 1.0;
              } else if (payload.mode === 'cultists') {
                sub = 1;
                if (payload.targets[0] !== undefined) {
                  tLoc = LOC_TO_IDX[payload.targets[0]];
                  tTown = LOC_TOWN[tLoc]!;
                }
                if (payload.targets[1] !== undefined) {
                  sLoc = LOC_TO_IDX[payload.targets[1]];
                }
                cultRem = payload.targets.length;
              } else {
                sub = 2;
                isNoop = 1.0;
              }
              break;

            case 'scrimshaw_idol':
              sub = payload.mode === 'noop' || state.turnPhase !== 'actions' ? 1 : 0;
              if (sub !== 0) {
                isNoop = 1.0;
              }
              break;

            case 'granite_fetish':
            case 'bowdoin_folio':
            case 'fresnel_lens':
            case 'caulked_iron_box':
              sub = 0;
              break;

            case 'granite_ward_stone':
              if (payload.town !== null) {
                sub = 0;
                tTown = TOWN_TO_IDX[payload.town];
                tLoc = GATE_LOC_INDICES[tTown]!;
              } else {
                sub = 1;
                isNoop = 1.0;
              }
              break;

            case 'mariners_sandglass':
              if (payload.cardUid !== null) {
                sub = 0;
                const rec = state.playerDiscard.find((c) => c.uid === payload.cardUid);
                if (rec && rec.kind === 'clue') {
                  const ct = TOWN_TO_IDX[rec.town];
                  tTown = ct;
                  cluesPt[actP]![ct]! += 1;
                  concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
                  cluesPt[actP]![ct]! -= 1;
                }
              } else {
                sub = 1;
                isNoop = 1.0;
              }
              break;

            case 'sigil_of_leng':
              if (payload.targetOldOneId !== null) {
                sub = 0;
                tOO = OLD_ONE_TO_IDX[payload.targetOldOneId];
              } else {
                sub = 1;
                isNoop = 1.0;
              }
              break;

            case 'silver_harbor_key':
              sub = 0;
              tLoc = LOC_TO_IDX[payload.to];
              sLoc = actLocIdx;
              tTown = LOC_TOWN[tLoc]!;
              if (actBg >= 0) {
                const nd = ALL_PAIRS_DIST[tLoc * 24 + actBg]!;
                if (nd < actBd) closerGate = 1.0;
                else if (nd > actBd) closerGate = -1.0;
              }
              if (!immune && state.locations[payload.to].shoggoths > 0) {
                sanityRisk = 1.0;
              }
              break;

            case 'fog_bell_chime':
              if (payload.mode === 'all_plus_one') {
                sub = 0;
                let gain = 0.0;
                for (const inv of state.investigators) {
                  if (inv.sanity < MAX_SANITY) {
                    gain += 1.0;
                  }
                }
                sanDelta = gain;
              } else {
                sub = 1;
                const tIdx = playerIdxById.get(payload.targetInvestigatorId) ?? -1;
                tPrel = relPlayerIndex(tIdx, actP, numPlayers);
                if (tIdx >= 0) {
                  sanDelta = MAX_SANITY - state.investigators[tIdx]!.sanity;
                }
              }
              break;

            case 'binnacle_mirror':
              if ('mode' in payload) {
                sub = 1;
                isNoop = 1.0;
              } else {
                sub = 0;
                const otherIdx = playerIdxById.get(payload.otherInvestigatorId) ?? -1;
                const otherInv = state.investigators[otherIdx]!;
                const myCard = actorInv.hand.find((c) => c.uid === payload.myClueUid);
                const theirCard = otherInv.hand.find((c) => c.uid === payload.theirClueUid);
                if (myCard?.kind === 'clue' && theirCard?.kind === 'clue') {
                  const mt = TOWN_TO_IDX[myCard.town];
                  const tt = TOWN_TO_IDX[theirCard.town];
                  tTown = tt;
                  tPrel = relPlayerIndex(otherIdx, actP, numPlayers);
                  cluesPt[actorIdx]![mt]! -= 1;
                  cluesPt[actorIdx]![tt]! += 1;
                  cluesPt[otherIdx]![tt]! -= 1;
                  cluesPt[otherIdx]![mt]! += 1;
                  concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
                  cluesPt[actorIdx]![mt]! += 1;
                  cluesPt[actorIdx]![tt]! -= 1;
                  cluesPt[otherIdx]![tt]! += 1;
                  cluesPt[otherIdx]![mt]! -= 1;
                }
              }
              break;
          }
          aux2 = sub / 2.0;
          break;
        }

        case 'end_actions':
          isNoop = 1.0;
          break;

        case 'advance_draw':
        case 'continue_after_dread_rising':
        case 'advance_summon':
          break;

        case 'resolve_hand_limit_discard': {
          const pIdx = playerIdxById.get(a.investigatorId) ?? -1;
          const inv = state.investigators[pIdx]!;
          tPrel = relPlayerIndex(pIdx, actP, numPlayers);
          redOverflow = 1.0;
          const card = inv.hand.find((c) => c.uid === a.cardUid);
          if (card !== undefined) {
            primaryCardType = cardToType(card);
            if (card.kind === 'clue') {
              const ct = TOWN_TO_IDX[card.town];
              tTown = ct;
              cluesSpent = 1.0;
              cluesPt[pIdx]![ct]! -= 1;
              concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
              cluesPt[pIdx]![ct]! += 1;
            } else {
              tRel = RELIC_TO_IDX[card.relicId];
            }
          }
          break;
        }

        case 'resolve_shoggoth_tie_break': {
          tLoc = LOC_TO_IDX[a.chosenNextLocation];
          tTown = LOC_TOWN[tLoc]!;
          if (topPrompt?.kind === 'shoggoth_tie_break') {
            sLoc = LOC_TO_IDX[topPrompt.shoggothFrom];
          }
          let occ = 0;
          for (const inv of state.investigators) {
            if (inv.locationId === a.chosenNextLocation) {
              occ += 1;
              if (!immune) {
                sanityRisk = 1.0;
                if (!inv.isInsane && inv.sanity === 1) {
                  causesIns = 1.0;
                }
              }
            }
          }
          aux1 = occ / numPlayers;
          break;
        }

        case 'resolve_insane_sanctuary': {
          const pIdx = playerIdxById.get(a.investigatorId) ?? -1;
          tLoc = LOC_TO_IDX[a.sanctuary];
          tTown = LOC_TOWN[tLoc]!;
          tPrel = relPlayerIndex(pIdx, actP, numPlayers);
          sanDelta = 4.0;
          if (!immune && state.locations[a.sanctuary].shoggoths > 0) {
            sanityRisk = 1.0;
          }
          break;
        }

        case 'resolve_atlach_nacha': {
          const pIdx = playerIdxById.get(a.investigatorId) ?? -1;
          const inv = state.investigators[pIdx]!;
          tOO = OLD_ONE_TO_IDX.atlach_nacha;
          tPrel = relPlayerIndex(pIdx, actP, numPlayers);
          tLoc = LOC_TO_IDX[inv.locationId];
          tTown = LOC_TOWN[tLoc]!;
          if (a.choice === 'lose_sanity') {
            sanDelta = -1.0;
          } else {
            isNoop = 1.0;
          }
          break;
        }

        case 'resolve_shudde_mell': {
          tOO = OLD_ONE_TO_IDX.shudde_mell;
          let totL = 0;
          let mxL = 0;
          let mxP = -1;
          let hL = 0;
          for (let p = 0; p < numPlayers; p += 1) {
            const inv = state.investigators[p]!;
            const l = a.allocations[inv.id] ?? 0;
            totL += l;
            if (l > mxL) {
              mxL = l;
              mxP = p;
            }
            if (l > 0 && inv.sanity >= 3) {
              hL += l;
            }
            if (l > 0 && !inv.isInsane && inv.sanity - l <= 0) {
              causesIns = 1.0;
            }
          }
          if (mxP >= 0) {
            tPrel = relPlayerIndex(mxP, actP, numPlayers);
          }
          sanDelta = -totL;
          aux1 = mxL / 4.0;
          aux2 = totL > 0 ? hL / totL : 0.0;
          break;
        }

        case 'resolve_tsathoggua': {
          tOO = OLD_ONE_TO_IDX.tsathoggua;
          let relC = 0;
          let sC = 0;
          let clC = 0;
          let fp = -1;
          const undo: { readonly p: number; readonly ct: number }[] = [];
          for (let di = 0; di < a.discards.length; di += 1) {
            const item = a.discards[di]!;
            const pIdx = playerIdxById.get(item.investigatorId) ?? -1;
            if (pIdx < 0) continue;
            if (fp < 0) fp = pIdx;
            const card = state.investigators[pIdx]!.hand.find((c) => c.uid === item.cardUid);
            if (di === 0 && card !== undefined) {
              primaryCardType = cardToType(card);
            }
            if (card?.kind === 'clue') {
              const ct = TOWN_TO_IDX[card.town];
              clC += 1;
              cluesPt[pIdx]![ct]! -= 1;
              undo.push({ p: pIdx, ct });
              if (state.gates[card.town].sealed) {
                sC += 1;
              }
              if (tTown === TOWN_PAD) {
                tTown = ct;
              }
            } else if (card?.kind === 'relic') {
              relC += 1;
              if (tRel === RELIC_PAD) {
                tRel = RELIC_TO_IDX[card.relicId];
              }
            }
          }
          if (fp >= 0) {
            tPrel = relPlayerIndex(fp, actP, numPlayers);
          }
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          for (const u of undo) {
            cluesPt[u.p]![u.ct]! += 1;
          }
          cluesSpent = clC;
          aux1 = relC / 4.0;
          aux2 = a.discards.length > 0 ? sC / a.discards.length : 0.0;
          break;
        }

        case 'resolve_folio_order': {
          tRel = RELIC_TO_IDX.bowdoin_folio;
          const peeked =
            topPrompt?.kind === 'bowdoin_folio_order' ? topPrompt.peekedCards : [];
          const byUid = new Map(peeked.map((c) => [c.uid, c]));
          const top2 = Math.min(2, a.orderedCardUids.length);
          let dr = 0;
          let us = 0;
          for (let oi = 0; oi < top2; oi += 1) {
            const card = byUid.get(a.orderedCardUids[oi]!);
            if (!card) continue;
            if (card.kind === 'dread_rising') {
              dr += 1;
            } else if (card.kind === 'relic') {
              us += 1;
            } else if (!state.gates[card.town].sealed) {
              us += 1;
            }
          }
          aux1 = dr / 2.0;
          aux2 = us / 2.0;
          const firstCard = a.orderedCardUids[0] ? byUid.get(a.orderedCardUids[0]) : undefined;
          if (firstCard !== undefined) {
            primaryCardType = cardToType(firstCard);
            if (firstCard.kind === 'clue') {
              tTown = TOWN_TO_IDX[firstCard.town];
            }
          }
          break;
        }
      }

      // Resolve role corresponding to tPrel
      const tRole =
        tPrel < numPlayers
          ? ROLE_TO_IDX[state.investigators[(actP + tPrel) % numPlayers]!.id]
          : ROLE_PAD;

      const catOff = k * ACT_CAT_V2_DIM;
      act_cat[catOff + 0] = atype;
      act_cat[catOff + 1] = tLoc;
      act_cat[catOff + 2] = tTown;
      act_cat[catOff + 3] = tPrel;
      act_cat[catOff + 4] = tRole;
      act_cat[catOff + 5] = tRel;
      act_cat[catOff + 6] = tOO;
      act_cat[catOff + 7] = sLoc;

      const tlCult = tLoc < 24 ? state.locations[LOCATION_IDS[tLoc]!].cultists / 3.0 : 0.0;
      const tlShog = tLoc < 24 ? state.locations[LOCATION_IDS[tLoc]!].shoggoths / 3.0 : 0.0;
      const destDist =
        tLoc < 24 ? Math.min(distToNearestOpenGate(state, tLoc), 8) / 8.0 : 0.0;
      const ctypeNorm = primaryCardType >= 0 ? primaryCardType / 17.0 : 0.0;

      const denseOff = k * ACT_DENSE_V2_DIM;
      act_dense[denseOff + 0] = cost / 3.0;
      act_dense[denseOff + 1] = sanityRisk;
      act_dense[denseOff + 2] = cluesSpent / 6.0;
      act_dense[denseOff + 3] = cultRem / 4.0;
      act_dense[denseOff + 4] = shogRem;
      act_dense[denseOff + 5] = isSeal;
      act_dense[denseOff + 6] = redOverflow;
      act_dense[denseOff + 7] = tlCult;
      act_dense[denseOff + 8] = tlShog;
      act_dense[denseOff + 9] = destDist;
      act_dense[denseOff + 10] = closerGate;
      act_dense[denseOff + 11] = concDelta / 5.0;
      act_dense[denseOff + 12] = isFree;
      act_dense[denseOff + 13] = isNoop;
      act_dense[denseOff + 14] = sanDelta / 4.0;
      act_dense[denseOff + 15] = causesIns;
      act_dense[denseOff + 16] = aux1;
      act_dense[denseOff + 17] = aux2;
      act_dense[denseOff + 18] = ctypeNorm;
      act_dense[denseOff + 19] = isFreeRelTrade;
    }
  }

  return {
    loc_cat,
    loc_dense,
    inv_cat,
    inv_dense,
    oo_cat,
    oo_dense,
    relic_cat,
    relic_dense,
    folio_cat,
    folio_mask,
    hand_cat,
    hand_dense,
    hand_mask,
    pdisc_cat,
    pdisc_mask,
    global_cat,
    global_dense,
    act_cat,
    act_dense,
    legal_mask,
    legalCount,
  };
}
