/**
 * Canonical public-information state & legal-action featurizer for Elder Seals.
 *
 * Matches `rl/FEATURIZATION_SPEC.md` and `rl/sim/featurizer.py` 1:1 on every
 * categorical index, normalization, ego-centric rotation, and public belief
 * statistic (Summoning hot top-deck waves + Dread Rising pile outlook).
 *
 * STRICT PUBLIC-INFORMATION GUARANTEE:
 * Never reads hidden deck orders (`playerDeck`, `summoningDeck`, `relicReserve`,
 * `unusedOldOnes`, or unrevealed `oldOneTrack` slots). Only public counts,
 * visible board/hand/discard state, and public `ResolutionEvent[]` history enter
 * any feature.
 */

import {
  BOARD_ADJACENCY,
  DIFFICULTIES,
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  MAX_SANITY,
  OLD_ONE_IDS,
  PLAYER_COUNTS,
  RELIC_IDS,
  RELICS,
  SUMMONING_CARDS,
  TOWN_IDS,
  TOWNS,
} from '../engine/catalog';
import { getActiveInvestigator, getInvestigatorHandLimit } from '../engine/investigators';
import { getCurrentSummoningRate, getRevealedOldOnesCount } from '../engine/oldOnes';
import type {
  Difficulty,
  GameAction,
  GameState,
  InvestigatorId,
  LegalAction,
  LocationId,
  OldOneId,
  PendingInteraction,
  PlayerCount,
  RelicId,
  ResolutionEvent,
  TownId,
  TurnPhase,
} from '../engine/types';

// ---------------------------------------------------------------------------
// Canonical Schema Dimensions & Padding Sentinels (1:1 with rl/sim/featurizer.py)
// ---------------------------------------------------------------------------

export const STATE_CAT_DIM = 18;
export const STATE_DENSE_DIM = 344;
export const ACTION_CAT_DIM = 7;
export const ACTION_DENSE_DIM = 18;

export const LOC_BLOCK_OFFSET = 0;
export const LOC_BLOCK_STRIDE = 9;
export const PLAYER_BLOCK_OFFSET = 216;
export const PLAYER_BLOCK_STRIDE = 22;
export const PLAYER_RELIC_MASK_LOCAL_OFFSET = 8;
export const PLAYER_RELIC_MASK_LEN = 12;
export const GLOBAL_BLOCK_OFFSET = 304;
export const GLOBAL_BLOCK_LEN = 40;

export const TOWN_PAD = 4;
export const LOC_PAD = 24;
export const ROLE_PAD = 7;
export const OLD_ONE_UNREVEALED = 12;
export const RELIC_PAD = 12;
export const PLAYER_REL_PAD = 4;
export const ACTION_TYPE_PAD = 27;
export const NUM_ACTION_TYPES = 28;

export const ROLE_IDS_CANONICAL: readonly InvestigatorId[] = [
  'investigator',
  'physician',
  'chauffeur',
  'slayer',
  'illusionist',
  'esotericist',
  'correspondent',
];

export const DIFFICULTY_IDS_CANONICAL: readonly Difficulty[] = [
  'introductory',
  'standard',
  'expert',
];

export const ACTION_TYPE_IDS: readonly GameAction['type'][] = [
  'walk', // 0
  'take_bus', // 1
  'correspondent_bus_hop', // 2
  'use_gate', // 3
  'defeat_cultist', // 4
  'defeat_shoggoth', // 5
  'give_clue', // 6
  'take_clue', // 7
  'give_relic', // 8
  'take_relic', // 9
  'seal_gate', // 10
  'esotericist_move_cultist', // 11
  'esotericist_move_shoggoth', // 12
  'esotericist_insane_move_cultists', // 13
  'correspondent_insane_recover_clue', // 14
  'play_relic', // 15
  'end_actions', // 16
  'advance_draw', // 17
  'continue_after_dread_rising', // 18
  'advance_summon', // 19
  'resolve_hand_limit_discard', // 20
  'resolve_shoggoth_tie_break', // 21
  'resolve_insane_sanctuary', // 22
  'resolve_atlach_nacha', // 23
  'resolve_shudde_mell', // 24
  'resolve_tsathoggua', // 25
  'resolve_folio_order', // 26
];

// Fast index lookup tables
export const TOWN_TO_IDX: Readonly<Record<TownId, number>> = {
  portland: 0,
  bangor: 1,
  eastport: 2,
  bar_harbor: 3,
};

export const LOC_TO_IDX: Readonly<Record<LocationId, number>> = LOCATION_IDS.reduce(
  (acc, id, i) => {
    acc[id] = i;
    return acc;
  },
  {} as Record<LocationId, number>,
);

export const ROLE_TO_IDX: Readonly<Record<InvestigatorId, number>> = ROLE_IDS_CANONICAL.reduce(
  (acc, id, i) => {
    acc[id] = i;
    return acc;
  },
  {} as Record<InvestigatorId, number>,
);

export const OLD_ONE_TO_IDX: Readonly<Record<OldOneId, number>> = OLD_ONE_IDS.reduce(
  (acc, id, i) => {
    acc[id] = i;
    return acc;
  },
  {} as Record<OldOneId, number>,
);

export const RELIC_TO_IDX: Readonly<Record<RelicId, number>> = RELIC_IDS.reduce(
  (acc, id, i) => {
    acc[id] = i;
    return acc;
  },
  {} as Record<RelicId, number>,
);

export const DIFF_TO_IDX: Readonly<Record<Difficulty, number>> = {
  introductory: 0,
  standard: 1,
  expert: 2,
};

export const ACTION_TYPE_TO_IDX: Readonly<Record<GameAction['type'], number>> =
  ACTION_TYPE_IDS.reduce(
    (acc, t, i) => {
      acc[t] = i;
      return acc;
    },
    {} as Record<GameAction['type'], number>,
  );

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

const GATE_LOC_INDICES: readonly [number, number, number, number] = [
  LOC_TO_IDX[TOWNS.portland.gateLocationId],
  LOC_TO_IDX[TOWNS.bangor.gateLocationId],
  LOC_TO_IDX[TOWNS.eastport.gateLocationId],
  LOC_TO_IDX[TOWNS.bar_harbor.gateLocationId],
];

// ---------------------------------------------------------------------------
// Precomputed 24x24 Unweighted BFS Distance Matrix & Dread Rising Pile Tables
// ---------------------------------------------------------------------------

const ALL_PAIRS_DIST: readonly Int32Array[] = (() => {
  const mat: Int32Array[] = [];
  for (let src = 0; src < 24; src += 1) {
    const dist = new Int32Array(24);
    dist.fill(99);
    dist[src] = 0;
    const queue: number[] = [src];
    let head = 0;
    while (head < queue.length) {
      const cur = queue[head++]!;
      const nextDist = dist[cur]! + 1;
      for (const nbId of BOARD_ADJACENCY[LOCATION_IDS[cur]!]) {
        const nb = LOC_TO_IDX[nbId];
        if (dist[nb]! > nextDist) {
          dist[nb] = nextDist;
          queue.push(nb);
        }
      }
    }
    mat.push(dist);
  }
  return mat;
})();

const DREAD_PILE_SIZES: readonly (readonly (readonly [number, number, number, number])[])[] =
  DIFFICULTY_IDS_CANONICAL.map((diff) => {
    const totalClues = DIFFICULTIES[diff].totalClueCards;
    return ([2, 3, 4] as const).map((pc) => {
      const { relicsInPlayerDeck, startingHandSize } = PLAYER_COUNTS[pc];
      const undealt = totalClues + relicsInPlayerDeck - startingHandSize * pc;
      const base = Math.floor(undealt / 4);
      const rem = undealt % 4;
      return [
        base + (0 < rem ? 1 : 0) + 1,
        base + (1 < rem ? 1 : 0) + 1,
        base + (2 < rem ? 1 : 0) + 1,
        base + (3 < rem ? 1 : 0) + 1,
      ] as const;
    });
  });

const DREAD_PILE_ENDS: readonly (readonly (readonly [number, number, number, number])[])[] =
  DREAD_PILE_SIZES.map((byPc) =>
    byPc.map((sizes) => {
      const e0 = sizes[0];
      const e1 = e0 + sizes[1];
      const e2 = e1 + sizes[2];
      const e3 = e2 + sizes[3];
      return [e0, e1, e2, e3] as const;
    }),
  );

// ---------------------------------------------------------------------------
// Public Belief Helpers (Summoning Waves & Dread Rising Outlook)
// ---------------------------------------------------------------------------

/**
 * Reconstruct per-location Summoning wave depths strictly from public events
 * and `state.summoningDiscard`:
 * - `-1`: currently in Summoning discard
 * - `0`: unseen deep in Summoning deck
 * - `1`: in top reshuffled hot wave (`waves[0]`)
 * - `>= 2`: deeper reshuffled wave
 */
export function computeSummoningWaveDepths(
  eventHistory: readonly ResolutionEvent[],
  publicDiscard: readonly LocationId[],
): Int8Array {
  const waveDepth = new Int8Array(24); // 0 = deep
  const thisStep = new Uint8Array(24);

  const onDraw = (locIdx: number, isTopSummonDraw: boolean): void => {
    const oldW = waveDepth[locIdx]!;
    waveDepth[locIdx] = -1;
    if (isTopSummonDraw) {
      thisStep[locIdx] = 1;
    }
    if (oldW >= 1) {
      let stillHas = false;
      for (let i = 0; i < 24; i += 1) {
        if (waveDepth[i] === oldW) {
          stillHas = true;
          break;
        }
      }
      if (!stillHas) {
        for (let i = 0; i < 24; i += 1) {
          if (waveDepth[i]! > oldW) {
            waveDepth[i] = waveDepth[i]! - 1;
          }
        }
      }
    }
  };

  const onReshuffle = (): void => {
    let ranDry = true;
    for (let i = 0; i < 24; i += 1) {
      if (waveDepth[i]! >= 0) {
        ranDry = false;
        break;
      }
    }
    let freshCnt = 0;
    for (let i = 0; i < 24; i += 1) {
      if (waveDepth[i] === -1 && (!ranDry || thisStep[i] === 0)) {
        freshCnt += 1;
      }
    }
    const useFilter = freshCnt > 0;
    if (!useFilter) {
      for (let i = 0; i < 24; i += 1) {
        if (waveDepth[i] === -1) {
          freshCnt += 1;
        }
      }
    }
    if (freshCnt === 0) {
      return;
    }
    for (let i = 0; i < 24; i += 1) {
      if (waveDepth[i]! >= 1) {
        waveDepth[i] = waveDepth[i]! + 1;
      }
    }
    for (let i = 0; i < 24; i += 1) {
      if (waveDepth[i] === -1 && (!useFilter || !ranDry || thisStep[i] === 0)) {
        waveDepth[i] = 1;
      }
    }
  };

  for (const e of eventHistory) {
    if (e.kind === 'game_setup') {
      for (let i = 0; i < 24; i += 1) {
        const opened = e.after?.locations?.[LOCATION_IDS[i]!];
        if (opened && opened.cultists + opened.shoggoths > 0) {
          onDraw(i, false);
        }
      }
    } else if (e.kind === 'turn_started') {
      thisStep.fill(0);
    } else if (e.kind === 'summoning_card_revealed' && e.cardRevealed?.locationId) {
      const locIdx = LOC_TO_IDX[e.cardRevealed.locationId];
      const isTopDraw =
        e.affectedOldOne === undefined && e.after?.turnPhase === 'summon';
      onDraw(locIdx, isTopDraw);
    } else if (e.kind === 'summoning_discard_reshuffled') {
      onReshuffle();
    }
  }

  // Reconcile against public discard pile (handles partial/empty event histories cleanly)
  const inPublicDiscard = new Uint8Array(24);
  for (const locId of publicDiscard) {
    const idx = LOC_TO_IDX[locId];
    inPublicDiscard[idx] = 1;
    if (waveDepth[idx] !== -1) {
      onDraw(idx, false);
    }
  }
  const missingFromDiscard: number[] = [];
  for (let i = 0; i < 24; i += 1) {
    if (waveDepth[i] === -1 && inPublicDiscard[i] === 0) {
      missingFromDiscard.push(i);
    }
  }
  if (missingFromDiscard.length > 0) {
    for (let i = 0; i < 24; i += 1) {
      if (waveDepth[i]! >= 1) {
        waveDepth[i] = waveDepth[i]! + 1;
      }
    }
    for (const idx of missingFromDiscard) {
      waveDepth[idx] = 1;
    }
  }

  return waveDepth;
}

/**
 * Compute how many Player-deck cards had been drawn when `bowdoin_folio` was
 * last PLAYED (`kind === 'relic_played'`), or `-1` if never played on record.
 * Mirrors `rl/sim/engine.py:S_FOLIO_DRAW_AT` verbatim.
 */
export function computeFolioDrawAt(eventHistory: readonly ResolutionEvent[]): number {
  if (eventHistory.length === 0 || eventHistory[0]?.kind !== 'game_setup') {
    return -1;
  }
  let lastPlayedIdx = -1;
  for (let i = eventHistory.length - 1; i >= 0; i -= 1) {
    const e = eventHistory[i]!;
    if (e.kind === 'relic_played' && e.affectedRelic === 'bowdoin_folio') {
      lastPlayedIdx = i;
      break;
    }
  }
  if (lastPlayedIdx < 0) {
    return -1;
  }
  let draws = 0;
  for (let i = 0; i < lastPlayedIdx; i += 1) {
    const e = eventHistory[i]!;
    if (e.kind === 'cards_drawn' && e.cardRevealed?.deck === 'player') {
      draws += 2;
    }
  }
  return draws;
}

/**
 * Exact match to `rl/sim/featurizer.py:_compute_dread_outlook`.
 */
export function computeDreadOutlook(
  difficulty: Difficulty,
  playerCount: PlayerCount,
  deckCount: number,
  drawn: number,
  folioAt: number,
): { readonly safe: number; readonly nextDrawProb: number } {
  const diffIdx = DIFF_TO_IDX[difficulty];
  const pcIdx = playerCount - 2;
  const sizes = DREAD_PILE_SIZES[diffIdx]![pcIdx]!;
  const ends = DREAD_PILE_ENDS[diffIdx]![pcIdx]!;
  const whole = ends[3];
  const taken = Math.max(0, Math.min(whole, whole - deckCount));

  if (drawn >= 4 || taken >= whole) {
    return { safe: deckCount, nextDrawProb: 0 };
  }

  let reach = -1;
  if (folioAt >= 0) {
    reach = Math.min(folioAt + 4, whole) - 1;
  }

  const cardPos = folioAt >= 0 && taken <= reach ? reach : taken;
  let here = 3;
  for (let p = 0; p < 4; p += 1) {
    if (cardPos < ends[p]!) {
      here = p;
      break;
    }
  }

  const due = Math.min(3, Math.max(here, drawn));
  const startDue = ends[due]! - sizes[due]!;
  const safe = due > here ? Math.max(0, startDue - taken) : 0;
  const window = ends[due]! - taken - safe;
  const cnt = due + 1 - drawn;
  if (window <= 0 || cnt <= 0) {
    return { safe, nextDrawProb: 0 };
  }

  let noneProb = 1.0;
  const lim = Math.min(window, 2 - safe);
  for (let i = 0; i < lim; i += 1) {
    const num = Math.max(0, window - cnt - i);
    noneProb *= num / (window - i);
  }
  return { safe, nextDrawProb: 1.0 - noneProb };
}

// ---------------------------------------------------------------------------
// Internal Geometry & Clue Concentration Helpers
// ---------------------------------------------------------------------------

function distToNearestOpenGate(state: GameState, locIdx: number): number {
  let best = 99;
  const row = ALL_PAIRS_DIST[locIdx]!;
  for (let t = 0; t < 4; t += 1) {
    if (!state.gates[TOWN_IDS[t]!].sealed) {
      const d = row[GATE_LOC_INDICES[t]!]!;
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
  const row = ALL_PAIRS_DIST[pLoc]!;
  let bestG = -1;
  let bestC = -1;
  let bestD = 999;
  for (let t = 0; t < 4; t += 1) {
    if (state.gates[TOWN_IDS[t]!].sealed) {
      continue;
    }
    const gl = GATE_LOC_INDICES[t]!;
    const d = row[gl]!;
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

// ---------------------------------------------------------------------------
// Public State & Action Featurizers
// ---------------------------------------------------------------------------

export interface FeaturizedState {
  readonly stateCat: Int32Array; // length 18
  readonly stateDense: Float32Array; // length 344
}

export interface FeaturizedActions {
  readonly actionCat: Int32Array; // length K * 7 (row-major)
  readonly actionDense: Float32Array; // length K * 18 (row-major)
  readonly legalMask: Uint8Array; // length K (all 1s for K legal actions)
  readonly count: number;
}

/**
 * Encode `GameState` + public `eventHistory` into canonical `(stateCat[18], stateDense[344])`.
 */
export function featurizeState(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  gatesToWin = 4,
): FeaturizedState {
  const numPlayers = state.investigators.length as PlayerCount;
  const actP = state.activePlayerIndex;
  const diffIdx = DIFF_TO_IDX[state.difficulty];

  const stateCat = new Int32Array(STATE_CAT_DIM);
  const stateDense = new Float32Array(STATE_DENSE_DIM);

  // Categorical header (active-first ego-centric rotation)
  for (let r = 0; r < 4; r += 1) {
    if (r < numPlayers) {
      const p = (actP + r) % numPlayers;
      const inv = state.investigators[p]!;
      stateCat[r] = ROLE_TO_IDX[inv.id];
      stateCat[4 + r] = LOC_TO_IDX[inv.locationId];
    } else {
      stateCat[r] = ROLE_PAD;
      stateCat[4 + r] = LOC_PAD;
    }
  }

  for (let s = 0; s < 7; s += 1) {
    const slot = state.oldOneTrack[s]!;
    stateCat[8 + s] = slot.revealed ? OLD_ONE_TO_IDX[slot.oldOneId] : OLD_ONE_UNREVEALED;
  }

  stateCat[15] = diffIdx;
  stateCat[16] = numPlayers - 2;
  const topPrompt = state.pendingPromptQueue[0];
  stateCat[17] =
    topPrompt !== undefined
      ? 3 + PROMPT_KIND_TO_CODE[topPrompt.kind]
      : PHASE_TO_IDX[state.turnPhase];

  // Public Summoning hot top-deck waves
  const waveDepth = computeSummoningWaveDepths(eventHistory, state.summoningDiscard);

  // Block 0: 24 x 9 locations
  let hotSz = 0;
  let hotIcons = 0;
  let anyHot = 0;
  let deepSz = 0;
  let deepIcons = 0;
  let discSz = 0;
  let discIcons = 0;

  for (let locIdx = 0; locIdx < 24; locIdx += 1) {
    const locId = LOCATION_IDS[locIdx]!;
    const locDef = LOCATIONS[locId];
    const locState = state.locations[locId];
    const gate = state.gates[locDef.town];
    const off = LOC_BLOCK_OFFSET + locIdx * LOC_BLOCK_STRIDE;

    const distOpen = Math.min(distToNearestOpenGate(state, locIdx), 8);
    const wd = waveDepth[locIdx]!;
    const hasIcon = SUMMONING_CARDS[locId].hasShoggothMove;

    if (wd === 1) {
      hotSz += 1;
      if (hasIcon) hotIcons += 1;
    }
    if (wd >= 1) {
      anyHot += 1;
    } else if (wd === 0) {
      deepSz += 1;
      if (hasIcon) deepIcons += 1;
    } else {
      discSz += 1;
      if (hasIcon) discIcons += 1;
    }

    stateDense[off + 0] = locState.cultists / 3.0;
    stateDense[off + 1] = locState.shoggoths / 3.0;
    stateDense[off + 2] = locDef.isGate && !gate.sealed ? 1.0 : 0.0;
    stateDense[off + 3] = locDef.isGate && gate.sealed ? 1.0 : 0.0;
    stateDense[off + 4] = gate.warded ? 1.0 : 0.0;
    stateDense[off + 5] = distOpen / 8.0;
    stateDense[off + 6] = wd === 1 ? 1.0 : 0.0;
    stateDense[off + 7] = wd === -1 ? 1.0 : 0.0;
    stateDense[off + 8] = hasIcon ? 1.0 : 0.0;
  }

  // Block 1: 4 x 22 players rotated active-first
  const pOwner = getPromptOwnerIndex(state);
  const handsClues = [0, 0, 0, 0];

  for (let r = 0; r < numPlayers; r += 1) {
    const p = (actP + r) % numPlayers;
    const inv = state.investigators[p]!;
    const off = PLAYER_BLOCK_OFFSET + r * PLAYER_BLOCK_STRIDE;

    stateDense[off + 0] = inv.sanity / 4.0;
    stateDense[off + 1] = inv.isInsane ? 1.0 : 0.0;
    stateDense[off + 2] = r === 0 ? state.actionsRemaining / 5.0 : 0.0;
    stateDense[off + 3] = inv.hand.length / 8.0;

    const pClues = [0, 0, 0, 0];
    for (const card of inv.hand) {
      if (card.kind === 'clue') {
        const ct = TOWN_TO_IDX[card.town];
        pClues[ct]! += 1;
        handsClues[ct]! += 1;
      } else {
        const rid = RELIC_TO_IDX[card.relicId];
        stateDense[off + PLAYER_RELIC_MASK_LOCAL_OFFSET + rid] = 1.0;
      }
    }
    for (let t = 0; t < 4; t += 1) {
      stateDense[off + 4 + t] = pClues[t]! / 5.0;
    }
    stateDense[off + 20] = p === pOwner ? 1.0 : 0.0;

    const bg = bestOpenGateForPlayer(state, p);
    if (bg >= 0) {
      const bd = Math.min(ALL_PAIRS_DIST[LOC_TO_IDX[inv.locationId]]![bg]!, 8);
      stateDense[off + 21] = bd / 8.0;
    }
  }

  // Block 2: 40 global scalars
  const g = GLOBAL_BLOCK_OFFSET;
  let sealedCnt = 0;
  for (const town of TOWN_IDS) {
    if (state.gates[town].sealed) {
      sealedCnt += 1;
    }
  }
  const revOO = getRevealedOldOnesCount(state);
  const sRate = getCurrentSummoningRate(state);
  const hotFrac = hotSz > 0 ? hotIcons / hotSz : 0.0;
  let nextShogProb = 0.0;
  if (hotSz > 0) {
    nextShogProb = hotFrac;
  } else if (deepSz > 0) {
    nextShogProb = deepIcons / deepSz;
  } else if (discSz > 0) {
    nextShogProb = discIcons / discSz;
  }

  const folioAt = computeFolioDrawAt(eventHistory);
  const dread = computeDreadOutlook(
    state.difficulty,
    numPlayers,
    state.playerDeck.length,
    state.removedDreadRisingCount,
    folioAt,
  );
  const dSafe = Math.min(dread.safe, 16);

  stateDense[g + 0] = sealedCnt / 4.0;
  stateDense[g + 1] = revOO / 7.0;
  stateDense[g + 2] = state.cultistSupply / 26.0;
  stateDense[g + 3] = state.shoggothSupply / 3.0;
  stateDense[g + 4] = state.playerDeck.length / 52.0;
  stateDense[g + 5] = sRate / 3.0;
  stateDense[g + 6] = state.removedDreadRisingCount / 4.0;
  stateDense[g + 7] = hotSz / 24.0;
  stateDense[g + 8] = hotFrac;
  stateDense[g + 9] = nextShogProb;
  stateDense[g + 10] = dread.nextDrawProb;
  stateDense[g + 11] = dSafe / 16.0;

  const discClues = [0, 0, 0, 0];
  for (const card of state.playerDiscard) {
    if (card.kind === 'clue') {
      discClues[TOWN_TO_IDX[card.town]]! += 1;
    }
  }
  for (let t = 0; t < 4; t += 1) {
    stateDense[g + 12 + t] = discClues[t]! / 11.0;
  }

  for (const slot of state.oldOneTrack) {
    if (slot.revealed && !slot.canceledBySigil) {
      stateDense[g + 16 + OLD_ONE_TO_IDX[slot.oldOneId]] = 1.0;
    }
  }

  stateDense[g + 28] = state.activeRelicEffects.skipNextSummoningStep ? 1.0 : 0.0;
  stateDense[g + 29] = state.activeRelicEffects.nextGateSealCostReduction;
  stateDense[g + 30] = state.activeRelicEffects.strongboxImmunity !== null ? 1.0 : 0.0;
  stateDense[g + 31] = state.relicReserve.length / 8.0;
  stateDense[g + 32] = state.summoningDeck.length / 24.0;
  stateDense[g + 33] = Math.min(state.turnNumber, 60) / 30.0;
  stateDense[g + 34] = anyHot / 24.0;
  stateDense[g + 35] = gatesToWin / 4.0;

  const cluesPerTown = 11 - DIFFICULTIES[state.difficulty].cluesRemovedPerTown;
  for (let t = 0; t < 4; t += 1) {
    const unseen = Math.max(0, cluesPerTown - handsClues[t]! - discClues[t]!);
    stateDense[g + 36 + t] = unseen / 11.0;
  }

  return { stateCat, stateDense };
}

/**
 * Encode `legalActions` into canonical `(actionCat[K*7], actionDense[K*18], legalMask[K])`.
 * Matches `rl/sim/featurizer.py:featurize_actions_row` 1:1.
 */
export function featurizeLegalActions(
  state: GameState,
  legalActions: readonly LegalAction[],
): FeaturizedActions {
  const kCount = legalActions.length;
  const actionCat = new Int32Array(kCount * ACTION_CAT_DIM);
  const actionDense = new Float32Array(kCount * ACTION_DENSE_DIM);
  const legalMask = new Uint8Array(kCount);

  if (kCount === 0) {
    return { actionCat, actionDense, legalMask, count: 0 };
  }

  const numPlayers = state.investigators.length;
  const actP = state.activePlayerIndex;
  const active = getActiveInvestigator(state);
  const actLocIdx = LOC_TO_IDX[active.locationId];
  const immune = state.activeRelicEffects.strongboxImmunity !== null;

  const playerIdxById = new Map<InvestigatorId, number>();
  const cluesPt: number[][] = [];
  for (let p = 0; p < numPlayers; p += 1) {
    const inv = state.investigators[p]!;
    playerIdxById.set(inv.id, p);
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
  const actBd = actBg >= 0 ? ALL_PAIRS_DIST[actLocIdx]![actBg]! : 0;

  const topPrompt = state.pendingPromptQueue[0];

  for (let k = 0; k < kCount; k += 1) {
    legalMask[k] = 1;
    const legal = legalActions[k]!;
    const a = legal.action;
    const atype = ACTION_TYPE_TO_IDX[a.type];

    let tLoc = LOC_PAD;
    let tTown = TOWN_PAD;
    let tPrel = PLAYER_REL_PAD;
    let tRel = RELIC_PAD;
    let tOO = OLD_ONE_UNREVEALED;
    let sLoc = LOC_PAD;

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
        tTown = TOWN_TO_IDX[LOCATIONS[a.to].town];
        sLoc = a.via !== undefined ? LOC_TO_IDX[a.via] : LOC_PAD;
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
          const nd = ALL_PAIRS_DIST[tLoc]![actBg]!;
          if (nd < actBd) closerGate = 1.0;
          else if (nd > actBd) closerGate = -1.0;
        }
        break;
      }

      case 'take_bus': {
        cost = 1;
        tLoc = LOC_TO_IDX[a.to];
        const discarded = active.hand.find((c) => c.uid === a.discardCardUid);
        const ct =
          discarded && discarded.kind === 'clue'
            ? TOWN_TO_IDX[discarded.town]
            : TOWN_TO_IDX[LOCATIONS[a.to].town];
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
          const nd = ALL_PAIRS_DIST[tLoc]![actBg]!;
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
        tTown = TOWN_TO_IDX[LOCATIONS[a.to].town];
        if (!immune && state.locations[a.to].shoggoths > 0) {
          sanityRisk = 1.0;
          if (!active.isInsane && active.sanity === 1) {
            causesIns = 1.0;
          }
        }
        if (actBg >= 0) {
          const nd = ALL_PAIRS_DIST[tLoc]![actBg]!;
          if (nd < actBd) closerGate = 1.0;
          else if (nd > actBd) closerGate = -1.0;
        }
        break;
      }

      case 'use_gate': {
        cost = 1;
        tLoc = LOC_TO_IDX[a.to];
        tTown = TOWN_TO_IDX[LOCATIONS[a.to].town];
        if (!immune) {
          sanityRisk = 1.0;
          if (!active.isInsane && active.sanity === 1) {
            causesIns = 1.0;
          }
        }
        if (actBg >= 0) {
          const nd = ALL_PAIRS_DIST[tLoc]![actBg]!;
          if (nd < actBd) closerGate = 1.0;
          else if (nd > actBd) closerGate = -1.0;
        }
        break;
      }

      case 'defeat_cultist': {
        cost = 1;
        tLoc = actLocIdx;
        tTown = TOWN_TO_IDX[LOCATIONS[active.locationId].town];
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
        tTown = TOWN_TO_IDX[LOCATIONS[active.locationId].town];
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
            : TOWN_TO_IDX[LOCATIONS[active.locationId].town];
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
            : TOWN_TO_IDX[LOCATIONS[active.locationId].town];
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
        }
        const free = a.asFreeIllusionistAction === true || legal.actionCost === 0;
        cost = free ? 0 : 1;
        isFree = free ? 1.0 : 0.0;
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
        }
        const free = a.asFreeIllusionistAction === true || legal.actionCost === 0;
        cost = free ? 0 : 1;
        isFree = free ? 1.0 : 0.0;
        tLoc = LOC_TO_IDX[actorInv.locationId];
        tPrel = relPlayerIndex(giverIdx, actP, numPlayers);
        break;
      }

      case 'seal_gate': {
        cost = 1;
        tLoc = actLocIdx;
        const gateTown = LOCATIONS[active.locationId].town;
        tTown = TOWN_TO_IDX[gateTown];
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
        tTown = TOWN_TO_IDX[LOCATIONS[a.to].town];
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
        tTown = TOWN_TO_IDX[LOCATIONS[a.to].town];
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
        tTown = TOWN_TO_IDX[LOCATIONS[m0.to].town];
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
            : TOWN_TO_IDX[LOCATIONS[active.locationId].town];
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
              tTown = TOWN_TO_IDX[LOCATIONS[payload.targetLocation].town];
              shogRem = 1.0;
            } else if (payload.mode === 'cultists') {
              sub = 1;
              if (payload.targets[0] !== undefined) {
                tLoc = LOC_TO_IDX[payload.targets[0]];
                tTown = TOWN_TO_IDX[LOCATIONS[payload.targets[0]].town];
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
            tTown = TOWN_TO_IDX[LOCATIONS[payload.to].town];
            if (actBg >= 0) {
              const nd = ALL_PAIRS_DIST[tLoc]![actBg]!;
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
        if (card?.kind === 'clue') {
          const ct = TOWN_TO_IDX[card.town];
          tTown = ct;
          cluesSpent = 1.0;
          cluesPt[pIdx]![ct]! -= 1;
          concDelta = evalClueConcentration(cluesPt, state, numPlayers) - baseConc;
          cluesPt[pIdx]![ct]! += 1;
        } else if (card?.kind === 'relic') {
          tRel = RELIC_TO_IDX[card.relicId];
        }
        break;
      }

      case 'resolve_shoggoth_tie_break': {
        tLoc = LOC_TO_IDX[a.chosenNextLocation];
        tTown = TOWN_TO_IDX[LOCATIONS[a.chosenNextLocation].town];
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
        tTown = TOWN_TO_IDX[LOCATIONS[a.sanctuary].town];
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
        tTown = TOWN_TO_IDX[LOCATIONS[inv.locationId].town];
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
        for (const item of a.discards) {
          const pIdx = playerIdxById.get(item.investigatorId) ?? -1;
          if (pIdx < 0) continue;
          if (fp < 0) fp = pIdx;
          const card = state.investigators[pIdx]!.hand.find((c) => c.uid === item.cardUid);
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
        if (firstCard?.kind === 'clue') {
          tTown = TOWN_TO_IDX[firstCard.town];
        }
        break;
      }
    }

    const catOff = k * ACTION_CAT_DIM;
    actionCat[catOff + 0] = atype;
    actionCat[catOff + 1] = tLoc;
    actionCat[catOff + 2] = tTown;
    actionCat[catOff + 3] = tPrel;
    actionCat[catOff + 4] = tRel;
    actionCat[catOff + 5] = tOO;
    actionCat[catOff + 6] = sLoc;

    const tlCult = tLoc < 24 ? state.locations[LOCATION_IDS[tLoc]!].cultists / 3.0 : 0.0;
    const tlShog = tLoc < 24 ? state.locations[LOCATION_IDS[tLoc]!].shoggoths / 3.0 : 0.0;
    const destDist =
      tLoc < 24 ? Math.min(distToNearestOpenGate(state, tLoc), 8) / 8.0 : 0.0;

    const denseOff = k * ACTION_DENSE_DIM;
    actionDense[denseOff + 0] = cost / 3.0;
    actionDense[denseOff + 1] = sanityRisk;
    actionDense[denseOff + 2] = cluesSpent / 6.0;
    actionDense[denseOff + 3] = cultRem / 4.0;
    actionDense[denseOff + 4] = shogRem;
    actionDense[denseOff + 5] = isSeal;
    actionDense[denseOff + 6] = redOverflow;
    actionDense[denseOff + 7] = tlCult;
    actionDense[denseOff + 8] = tlShog;
    actionDense[denseOff + 9] = destDist;
    actionDense[denseOff + 10] = closerGate;
    actionDense[denseOff + 11] = concDelta / 5.0;
    actionDense[denseOff + 12] = isFree;
    actionDense[denseOff + 13] = isNoop;
    actionDense[denseOff + 14] = sanDelta / 4.0;
    actionDense[denseOff + 15] = causesIns;
    actionDense[denseOff + 16] = aux1;
    actionDense[denseOff + 17] = aux2;
  }

  return { actionCat, actionDense, legalMask, count: kCount };
}

/**
 * Compute the same public PBRS state potential `phi(s)` used during RL training
 * (`rl/sim/featurizer.py:compute_potential_row`), useful for heuristic win-rate
 * estimation when neural weights are not loaded.
 */
export function computePublicStatePotential(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  gatesToWin = 4,
): number {
  if (state.outcome.status !== 'ongoing') {
    return 0;
  }
  let sealedCnt = 0;
  for (const t of TOWN_IDS) {
    if (state.gates[t].sealed) sealedCnt += 1;
  }
  let phi = sealedCnt / gatesToWin;

  let clueScore = 0;
  let proxScore = 0;
  for (let t = 0; t < 4; t += 1) {
    const town = TOWN_IDS[t]!;
    if (state.gates[town].sealed) continue;
    let bestRatio = 0;
    let bestP = -1;
    let bestRaw = 0;
    for (let p = 0; p < state.investigators.length; p += 1) {
      const inv = state.investigators[p]!;
      let cc = 0;
      for (const c of inv.hand) {
        if (c.kind === 'clue' && c.town === town) cc += 1;
      }
      const req = inv.id === 'investigator' ? 4 : 5;
      const ratio = Math.min(1, cc / req);
      if (ratio > bestRatio) {
        bestRatio = ratio;
        bestP = p;
        bestRaw = cc;
      }
    }
    clueScore += bestRatio;
    if (bestP >= 0 && bestRaw >= 3) {
      const pLoc = LOC_TO_IDX[state.investigators[bestP]!.locationId];
      const dGate = Math.min(8, ALL_PAIRS_DIST[pLoc]![GATE_LOC_INDICES[t]!]!);
      proxScore += 0.02 * (1 - dGate / 8);
    }
  }
  phi += 0.18 * (clueScore / 4) + proxScore;

  const waveDepth = computeSummoningWaveDepths(eventHistory, state.summoningDiscard);
  let shogPen = 0;
  let flashPen = 0;
  let totCult = 0;
  for (let locIdx = 0; locIdx < 24; locIdx += 1) {
    const locState = state.locations[LOCATION_IDS[locIdx]!];
    totCult += locState.cultists;
    if (locState.cultists >= 3) {
      flashPen += 0.03;
      if (waveDepth[locIdx] === 1) flashPen += 0.02;
    }
    if (locState.shoggoths > 0) {
      const dOpen = distToNearestOpenGate(state, locIdx);
      if (dOpen === 0) {
        shogPen += 0.08 * locState.shoggoths;
      } else if (dOpen < 6) {
        shogPen += 0.05 * (1 - dOpen / 6) * locState.shoggoths;
      }
    }
  }
  phi -= shogPen + flashPen + 0.005 * totCult;
  phi -= 0.08 * (getRevealedOldOnesCount(state) / 7);

  let totSan = 0;
  let totIns = 0;
  for (const inv of state.investigators) {
    totSan += inv.sanity;
    if (inv.isInsane) totIns += 1;
  }
  const n = state.investigators.length;
  phi += 0.04 * (totSan / (4 * n)) - 0.03 * (totIns / n);
  return phi;
}

export function getInvestigatorRoleName(id: InvestigatorId): string {
  return INVESTIGATORS[id].name;
}
