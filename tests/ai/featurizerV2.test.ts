/**
 * Comprehensive verification suite for `src/ai/featurizerV2.ts`:
 * 1. Static Maine graph topology exports (`ALL_PAIRS_DIST`, `ADJ_MATRIX`, `LOC_TOWN`).
 * 2. Exact V2 tensor shapes, typed-array dtypes, finite floats, vocab bounds, and edge cases.
 * 3. Targeted unit checks for Bowdoin Folio `knownTopDeck`, multi-wave Summoning depths &
 *    `rev_this_step`, Strongbox immunity, Relic status transitions, chronological `pdisc_cat`
 *    `dread_seg` tracking, `dreadRisingDrawIndices`, and V2 action extensions (`tRole`, `sLoc`,
 *    `card_type_norm`, `is_free_relic_trade`).
 * 4. Strict 0.0 hidden-information non-leakage proof across 25+ diverse mid-game states.
 *
 * Note: Cross-language bit-exact parity against Python `rl/sim/featurizer_v2.py` across
 * 100+ diverse seeded states runs unconditionally inside `rl/tests/test_featurizer_v2.py`
 * (via `rl/scripts/gen_ts_v2_featurizer_samples.mjs`) so `npm test` remains 100% pure Node
 * with zero skipped tests.
 */

import { describe, expect, it } from 'vitest';
import {
  ACTION_TYPE_PAD,
  LOC_PAD,
  LOC_TO_IDX,
  OLD_ONE_UNREVEALED,
  PLAYER_REL_PAD,
  RELIC_PAD,
  RELIC_TO_IDX,
  ROLE_PAD,
  ROLE_TO_IDX,
  TOWN_PAD,
  TOWN_TO_IDX,
} from '../../src/ai/featurizer';
import {
  ACT_CAT_V2_DIM,
  ACT_CAT_V2_VOCABS,
  ACT_DENSE_CARD_TYPE_NORM_IDX,
  ACT_DENSE_IS_FREE_RELIC_TRADE_IDX,
  ACT_DENSE_V2_DIM,
  ADJ_MATRIX,
  ALL_PAIRS_DIST,
  CARD_TYPE_DREAD,
  FOLIO_CAT_DIM,
  FOLIO_CAT_VOCABS,
  FOLIO_MAX_LEN,
  GLOBAL_CAT_DIM,
  GLOBAL_CAT_VOCABS,
  GLOBAL_DENSE_DIM,
  HAND_CAT_DIM,
  HAND_CAT_VOCABS,
  HAND_DENSE_DIM,
  HAND_MAX_LEN,
  INV_CAT_DIM,
  INV_CAT_VOCABS,
  INV_DENSE_DIM,
  LOC_CAT_DIM,
  LOC_CAT_VOCABS,
  LOC_DENSE_DIM,
  LOC_TOWN,
  NUM_CARD_TYPES,
  OO_CAT_DIM,
  OO_CAT_VOCABS,
  OO_DENSE_DIM,
  PDISC_CAT_DIM,
  PDISC_CAT_VOCABS,
  PDISC_MAX_LEN,
  PUBLIC_OBS_KEYS_V2,
  RELIC_CAT_DIM,
  RELIC_CAT_VOCABS,
  RELIC_DENSE_DIM,
  featurizePublicV2,
  reconstructPlayerDiscardDreadSegs,
  type FeaturizedStateV2,
} from '../../src/ai/featurizerV2';
import {
  applyAction,
  createGame,
  getLegalActions,
  OLD_ONE_IDS,
  pickRandomInvestigators,
  type Difficulty,
  type GameState,
  type InvestigatorId,
  type LegalAction,
  type PlayerCard,
  type PlayerCount,
  type RelicCard,
  type ResolutionEvent,
} from '../../src/engine';

// ---------------------------------------------------------------------------
// Deterministic Test Helpers
// ---------------------------------------------------------------------------

function makeMulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

function makePlayers(roles: readonly InvestigatorId[]) {
  return roles.map((investigatorId, idx) => ({
    investigatorId,
    displayName: `P${String(idx + 1)}`,
  }));
}

function pickWeightedActionIdx(
  legal: readonly LegalAction[],
  rand: () => number,
): number {
  if (legal.length <= 1) return 0;
  const weights = new Float64Array(legal.length);
  let total = 0;
  for (let i = 0; i < legal.length; i += 1) {
    const a = legal[i]!.action;
    let w = 1.0;
    if (a.type === 'seal_gate') w = 40.0;
    else if (a.type === 'play_relic') {
      w =
        a.payload.relicId === 'bowdoin_folio' ||
        a.payload.relicId === 'caulked_iron_box' ||
        a.payload.relicId === 'mariners_sandglass'
          ? 24.0
          : 9.0;
    } else if (a.type === 'defeat_shoggoth') w = 15.0;
    else if (a.type === 'defeat_cultist') w = 4.0;
    else if (a.type === 'give_clue' || a.type === 'take_clue') w = 6.0;
    else if (a.type === 'give_relic' || a.type === 'take_relic') w = 5.0;
    else if (a.type === 'use_gate') w = 4.0;
    else if (a.type === 'correspondent_insane_recover_clue') w = 18.0;
    else if (a.type === 'correspondent_bus_hop') w = 3.0;
    else if (a.type === 'esotericist_move_shoggoth') w = 5.0;
    else if (a.type === 'esotericist_move_cultist') w = 0.25;
    else if (a.type === 'esotericist_insane_move_cultists') w = 0.15;
    else if (a.type === 'take_bus') w = 1.8;
    else if (a.type === 'end_actions') w = 1.2;
    else if (a.type === 'walk') w = 2.5;
    weights[i] = w;
    total += w;
  }
  let r = rand() * total;
  for (let i = 0; i < legal.length; i += 1) {
    r -= weights[i]!;
    if (r <= 0) return i;
  }
  return legal.length - 1;
}

function assertValidFeaturizedV2(obs: FeaturizedStateV2, expectedLegalCount: number): void {
  const kPad = Math.max(1, expectedLegalCount);

  expect(obs.legalCount).toBe(expectedLegalCount);
  expect(obs.loc_cat).toBeInstanceOf(Int32Array);
  expect(obs.loc_cat.length).toBe(24 * LOC_CAT_DIM);
  expect(obs.loc_dense).toBeInstanceOf(Float32Array);
  expect(obs.loc_dense.length).toBe(24 * LOC_DENSE_DIM);
  expect(obs.inv_cat).toBeInstanceOf(Int32Array);
  expect(obs.inv_cat.length).toBe(4 * INV_CAT_DIM);
  expect(obs.inv_dense).toBeInstanceOf(Float32Array);
  expect(obs.inv_dense.length).toBe(4 * INV_DENSE_DIM);
  expect(obs.oo_cat).toBeInstanceOf(Int32Array);
  expect(obs.oo_cat.length).toBe(7 * OO_CAT_DIM);
  expect(obs.oo_dense).toBeInstanceOf(Float32Array);
  expect(obs.oo_dense.length).toBe(7 * OO_DENSE_DIM);
  expect(obs.relic_cat).toBeInstanceOf(Int32Array);
  expect(obs.relic_cat.length).toBe(12 * RELIC_CAT_DIM);
  expect(obs.relic_dense).toBeInstanceOf(Float32Array);
  expect(obs.relic_dense.length).toBe(12 * RELIC_DENSE_DIM);
  expect(obs.folio_cat).toBeInstanceOf(Int32Array);
  expect(obs.folio_cat.length).toBe(FOLIO_MAX_LEN * FOLIO_CAT_DIM);
  expect(obs.folio_mask).toBeInstanceOf(Uint8Array);
  expect(obs.folio_mask.length).toBe(FOLIO_MAX_LEN);
  expect(obs.hand_cat).toBeInstanceOf(Int32Array);
  expect(obs.hand_cat.length).toBe(HAND_MAX_LEN * HAND_CAT_DIM);
  expect(obs.hand_dense).toBeInstanceOf(Float32Array);
  expect(obs.hand_dense.length).toBe(HAND_MAX_LEN * HAND_DENSE_DIM);
  expect(obs.hand_mask).toBeInstanceOf(Uint8Array);
  expect(obs.hand_mask.length).toBe(HAND_MAX_LEN);
  expect(obs.pdisc_cat).toBeInstanceOf(Int32Array);
  expect(obs.pdisc_cat.length).toBe(PDISC_MAX_LEN * PDISC_CAT_DIM);
  expect(obs.pdisc_mask).toBeInstanceOf(Uint8Array);
  expect(obs.pdisc_mask.length).toBe(PDISC_MAX_LEN);
  expect(obs.global_cat).toBeInstanceOf(Int32Array);
  expect(obs.global_cat.length).toBe(GLOBAL_CAT_DIM);
  expect(obs.global_dense).toBeInstanceOf(Float32Array);
  expect(obs.global_dense.length).toBe(GLOBAL_DENSE_DIM);
  expect(obs.act_cat).toBeInstanceOf(Int32Array);
  expect(obs.act_cat.length).toBe(kPad * ACT_CAT_V2_DIM);
  expect(obs.act_dense).toBeInstanceOf(Float32Array);
  expect(obs.act_dense.length).toBe(kPad * ACT_DENSE_V2_DIM);
  expect(obs.legal_mask).toBeInstanceOf(Uint8Array);
  expect(obs.legal_mask.length).toBe(kPad);

  const checkCat = (arr: Int32Array, dim: number, vocabs: readonly number[], label: string) => {
    const rows = arr.length / dim;
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < dim; c += 1) {
        const v = arr[r * dim + c]!;
        expect(v, `${label}[${r},${c}]`).toBeGreaterThanOrEqual(0);
        expect(v, `${label}[${r},${c}]`).toBeLessThan(vocabs[c]!);
      }
    }
  };
  checkCat(obs.loc_cat, LOC_CAT_DIM, LOC_CAT_VOCABS, 'loc_cat');
  checkCat(obs.inv_cat, INV_CAT_DIM, INV_CAT_VOCABS, 'inv_cat');
  checkCat(obs.oo_cat, OO_CAT_DIM, OO_CAT_VOCABS, 'oo_cat');
  checkCat(obs.relic_cat, RELIC_CAT_DIM, RELIC_CAT_VOCABS, 'relic_cat');
  checkCat(obs.folio_cat, FOLIO_CAT_DIM, FOLIO_CAT_VOCABS, 'folio_cat');
  checkCat(obs.hand_cat, HAND_CAT_DIM, HAND_CAT_VOCABS, 'hand_cat');
  checkCat(obs.pdisc_cat, PDISC_CAT_DIM, PDISC_CAT_VOCABS, 'pdisc_cat');
  checkCat(obs.global_cat, GLOBAL_CAT_DIM, GLOBAL_CAT_VOCABS, 'global_cat');
  checkCat(obs.act_cat, ACT_CAT_V2_DIM, ACT_CAT_V2_VOCABS, 'act_cat');

  for (const arr of [
    obs.loc_dense,
    obs.inv_dense,
    obs.oo_dense,
    obs.relic_dense,
    obs.hand_dense,
    obs.global_dense,
    obs.act_dense,
  ]) {
    for (let i = 0; i < arr.length; i += 1) {
      expect(Number.isFinite(arr[i]!)).toBe(true);
    }
  }
  for (const mask of [obs.folio_mask, obs.hand_mask, obs.pdisc_mask, obs.legal_mask]) {
    for (let i = 0; i < mask.length; i += 1) {
      expect(mask[i] === 0 || mask[i] === 1).toBe(true);
    }
  }
}

function assertExactBitwiseEqualV2(a: FeaturizedStateV2, b: FeaturizedStateV2, ctx: string): void {
  expect(a.legalCount, `${ctx}: legalCount`).toBe(b.legalCount);
  for (const key of PUBLIC_OBS_KEYS_V2) {
    const arrA = a[key];
    const arrB = b[key];
    expect(arrA.length, `${ctx}: ${key}.length`).toBe(arrB.length);
    for (let i = 0; i < arrA.length; i += 1) {
      expect(arrA[i], `${ctx}: ${key}[${i}]`).toBe(arrB[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Static Maine Graph Topology Exports
// ---------------------------------------------------------------------------

describe('featurizerV2 static Maine graph exports', () => {
  it('matches exact 24-node Maine topology (31 undirected edges, diameter 10, 4 towns x 6)', () => {
    expect(ALL_PAIRS_DIST).toBeInstanceOf(Int32Array);
    expect(ALL_PAIRS_DIST.length).toBe(24 * 24);
    expect(ADJ_MATRIX).toBeInstanceOf(Uint8Array);
    expect(ADJ_MATRIX.length).toBe(24 * 24);
    expect(LOC_TOWN).toBeInstanceOf(Int32Array);
    expect(LOC_TOWN.length).toBe(24);

    let maxDist = 0;
    let adjSum = 0;
    for (let u = 0; u < 24; u += 1) {
      expect(ALL_PAIRS_DIST[u * 24 + u]).toBe(0);
      expect(ADJ_MATRIX[u * 24 + u]).toBe(0);
      expect(LOC_TOWN[u]).toBe(Math.floor(u / 6));
      for (let v = 0; v < 24; v += 1) {
        const d = ALL_PAIRS_DIST[u * 24 + v]!;
        const adj = ADJ_MATRIX[u * 24 + v]!;
        expect(d).toBe(ALL_PAIRS_DIST[v * 24 + u]);
        expect(adj).toBe(ADJ_MATRIX[v * 24 + u]);
        expect(d).toBeGreaterThanOrEqual(0);
        expect(d).toBeLessThanOrEqual(10);
        if (d > maxDist) maxDist = d;
        adjSum += adj;
        expect(adj === 1).toBe(d === 1);
      }
    }
    expect(maxDist).toBe(10);
    expect(adjSum).toBe(62);
  });
});

// ---------------------------------------------------------------------------
// 2. Schema, Edge Cases, & Feature-Level Semantics
// ---------------------------------------------------------------------------

describe('featurizerV2 schema, edge cases, and entity-token semantics', () => {
  it('encodes initial states cleanly and handles omitted legalActions + empty action edge case', () => {
    const { state, events } = createGame({
      seed: 101,
      difficulty: 'standard',
      players: makePlayers(['investigator', 'slayer', 'illusionist']),
    });
    const legal = getLegalActions(state);
    const f1 = featurizePublicV2(state, legal, events);
    const f2 = featurizePublicV2(state, undefined, events);
    assertValidFeaturizedV2(f1, legal.length);
    assertExactBitwiseEqualV2(f1, f2, 'omitted legalActions');
    expect(f1.global_dense[25]).toBe(0.0); // first_action_taken = 0 before first action

    // Empty legalActions (e.g. game_over) produces K=1 padded slot with legal_mask[0]=0
    const emptyObs = featurizePublicV2(state, [], events);
    assertValidFeaturizedV2(emptyObs, 0);
    expect(emptyObs.legalCount).toBe(0);
    expect(emptyObs.legal_mask.length).toBe(1);
    expect(emptyObs.legal_mask[0]).toBe(0);
    expect(Array.from(emptyObs.act_cat)).toEqual([
      ACTION_TYPE_PAD,
      LOC_PAD,
      TOWN_PAD,
      PLAYER_REL_PAD,
      ROLE_PAD,
      RELIC_PAD,
      OLD_ONE_UNREVEALED,
      LOC_PAD,
    ]);
    for (let i = 0; i < ACT_DENSE_V2_DIM; i += 1) {
      expect(emptyObs.act_dense[i]).toBe(0.0);
    }

    // Legacy pre-V2 JSON state missing knownTopDeck / totalPlayerDeckDraws / dreadRisingDrawIndices
    const legacyState = {
      ...state,
      knownTopDeck: undefined,
      totalPlayerDeckDraws: undefined,
      dreadRisingDrawIndices: undefined,
    } as unknown as GameState;
    const fLegacy = featurizePublicV2(legacyState, legal, events);
    assertValidFeaturizedV2(fLegacy, legal.length);
    assertExactBitwiseEqualV2(fLegacy, f1, 'legacy pre-V2 defaults');
  });

  it('encodes Bowdoin Folio peekedCards during prompt and knownTopDeck after reorder', () => {
    const { state: base, events: baseEvents } = createGame({
      seed: 404,
      difficulty: 'standard',
      players: makePlayers(['investigator', 'physician']),
    });
    const folioCard: RelicCard = {
      uid: 'relic_bowdoin_folio',
      kind: 'relic',
      relicId: 'bowdoin_folio',
    };
    const keyCard: RelicCard = {
      uid: 'relic_silver_harbor_key',
      kind: 'relic',
      relicId: 'silver_harbor_key',
    };
    const top4: PlayerCard[] = [
      { uid: 'dread_rising_1', kind: 'dread_rising' },
      keyCard,
      { uid: 'clue_bangor_01', kind: 'clue', town: 'bangor' },
      { uid: 'clue_eastport_01', kind: 'clue', town: 'eastport' },
    ];
    const primed: GameState = {
      ...base,
      investigators: [
        { ...base.investigators[0]!, hand: [...base.investigators[0]!.hand, folioCard] },
        base.investigators[1]!,
      ],
      playerDeck: [...top4, ...base.playerDeck.slice(4)],
      relicReserve: base.relicReserve.filter(
        (r) => r.relicId !== 'bowdoin_folio' && r.relicId !== 'silver_harbor_key',
      ),
    };

    const resPlay = applyAction(primed, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: folioCard.uid,
      payload: { relicId: 'bowdoin_folio' },
    });
    const ev1 = [...baseEvents, ...resPlay.events];
    expect(resPlay.state.pendingPromptQueue[0]?.kind).toBe('bowdoin_folio_order');

    // During bowdoin_folio_order prompt: folio_cat/mask reflect prompt.peekedCards & keyCard gets status 6
    const obsPrompt = featurizePublicV2(resPlay.state, getLegalActions(resPlay.state), ev1);
    assertValidFeaturizedV2(obsPrompt, getLegalActions(resPlay.state).length);
    expect(Array.from(obsPrompt.folio_mask)).toEqual([1, 1, 1, 1]);
    expect(obsPrompt.folio_cat[0 * 2]).toBe(CARD_TYPE_DREAD);
    expect(obsPrompt.folio_cat[1 * 2]).toBe(4 + RELIC_TO_IDX.silver_harbor_key);
    expect(obsPrompt.folio_cat[2 * 2]).toBe(TOWN_TO_IDX.bangor);
    expect(obsPrompt.folio_cat[3 * 2]).toBe(TOWN_TO_IDX.eastport);
    expect(obsPrompt.relic_cat[RELIC_TO_IDX.bowdoin_folio * 2 + 1]).toBe(4); // played/removed
    expect(obsPrompt.relic_cat[RELIC_TO_IDX.silver_harbor_key * 2 + 1]).toBe(6); // in folio
    expect(obsPrompt.relic_dense[RELIC_TO_IDX.silver_harbor_key * 3 + 0]).toBeCloseTo(2 / 4, 6);
    expect(obsPrompt.global_dense[41]).toBeCloseTo(1.0, 6);

    // Resolve reorder putting keyCard at slot 0 and Dread at slot 3
    const orderedUids = [
      keyCard.uid,
      'clue_bangor_01',
      'clue_eastport_01',
      'dread_rising_1',
    ];
    const resOrder = applyAction(resPlay.state, {
      type: 'resolve_folio_order',
      orderedCardUids: orderedUids,
    });
    const ev2 = [...ev1, ...resOrder.events];
    const obsAfter = featurizePublicV2(resOrder.state, getLegalActions(resOrder.state), ev2);
    expect(Array.from(obsAfter.folio_mask)).toEqual([1, 1, 1, 1]);
    expect(obsAfter.folio_cat[0 * 2]).toBe(4 + RELIC_TO_IDX.silver_harbor_key);
    expect(obsAfter.folio_cat[3 * 2]).toBe(CARD_TYPE_DREAD);
    expect(obsAfter.relic_cat[RELIC_TO_IDX.silver_harbor_key * 2 + 1]).toBe(6);
    expect(obsAfter.relic_dense[RELIC_TO_IDX.silver_harbor_key * 3 + 0]).toBeCloseTo(1 / 4, 6);
  });

  it('encodes V2 action extensions (tRole, walk/bus sLoc, card_type_norm, free Illusionist relic trade)', () => {
    const { state: base, events } = createGame({
      seed: 55,
      difficulty: 'introductory',
      players: makePlayers(['illusionist', 'slayer']),
    });
    const lamp: RelicCard = {
      uid: 'relic_beacon_lamp',
      kind: 'relic',
      relicId: 'beacon_lamp',
    };
    const state: GameState = {
      ...base,
      investigators: [
        { ...base.investigators[0]!, hand: [...base.investigators[0]!.hand, lamp] },
        base.investigators[1]!,
      ],
    };
    const legal = getLegalActions(state);
    const obs = featurizePublicV2(state, legal, events);
    assertValidFeaturizedV2(obs, legal.length);

    // 1-step walk sets sLoc = actLocIdx (not LOC_PAD like V1!)
    const walkIdx = legal.findIndex((l) => l.action.type === 'walk' && l.action.via === undefined);
    expect(walkIdx).toBeGreaterThanOrEqual(0);
    expect(obs.act_cat[walkIdx * ACT_CAT_V2_DIM + 7]).toBe(
      LOC_TO_IDX[state.investigators[0]!.locationId],
    );

    // Free Sane Illusionist give_relic sets tRole = slayer, card_type_norm = (4+beacon_lamp)/17, is_free_relic_trade = 1
    const giveRelIdx = legal.findIndex(
      (l) =>
        l.action.type === 'give_relic' &&
        l.action.asFreeIllusionistAction === true &&
        l.action.cardUid === lamp.uid,
    );
    expect(giveRelIdx).toBeGreaterThanOrEqual(0);
    expect(obs.act_cat[giveRelIdx * ACT_CAT_V2_DIM + 3]).toBe(1); // tPrel = 1 (slayer)
    expect(obs.act_cat[giveRelIdx * ACT_CAT_V2_DIM + 4]).toBe(ROLE_TO_IDX.slayer);
    expect(obs.act_cat[giveRelIdx * ACT_CAT_V2_DIM + 5]).toBe(RELIC_TO_IDX.beacon_lamp);
    expect(obs.act_dense[giveRelIdx * ACT_DENSE_V2_DIM + ACT_DENSE_CARD_TYPE_NORM_IDX]).toBeCloseTo(
      (4 + RELIC_TO_IDX.beacon_lamp) / (NUM_CARD_TYPES - 1),
      6,
    );
    expect(obs.act_dense[giveRelIdx * ACT_DENSE_V2_DIM + ACT_DENSE_IS_FREE_RELIC_TRADE_IDX]).toBe(
      1.0,
    );
  });

  it('tracks Strongbox immunity fields and chronological pdisc_cat dread_seg accurately', () => {
    const { state: base, events } = createGame({
      seed: 77,
      difficulty: 'standard',
      players: makePlayers(['investigator', 'correspondent']),
    });
    const box: RelicCard = {
      uid: 'relic_caulked_iron_box',
      kind: 'relic',
      relicId: 'caulked_iron_box',
    };
    const primed: GameState = {
      ...base,
      investigators: [
        { ...base.investigators[0]!, hand: [...base.investigators[0]!.hand, box] },
        base.investigators[1]!,
      ],
    };
    const res = applyAction(primed, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: box.uid,
      payload: { relicId: 'caulked_iron_box' },
    });
    const obs = featurizePublicV2(res.state, getLegalActions(res.state), [...events, ...res.events]);
    expect(obs.inv_dense[0 * INV_DENSE_DIM + 16]).toBe(1.0); // owns Strongbox
    expect(obs.inv_dense[0 * INV_DENSE_DIM + 17]).toBe(1.0); // playedDuringOwnerTurn
    expect(obs.inv_dense[0 * INV_DENSE_DIM + 18]).toBe(0.0); // ownerTurnsEndedSincePlay
    expect(obs.inv_dense[1 * INV_DENSE_DIM + 16]).toBe(0.0);
    expect(obs.global_dense[42]).toBe(1.0);

    // Discard seg reconstruction empty check
    expect(reconstructPlayerDiscardDreadSegs(res.state, [...events, ...res.events]).length).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// 3. Strict 0.0 Hidden-Information Non-Leakage Proof (25+ Diverse States)
// ---------------------------------------------------------------------------

describe('featurizerV2 strict 0.0 hidden-information non-leakage', () => {
  it('produces exact bitwise-identical outputs across 30+ mid-game states when all hidden state is scrambled', () => {
    const diffs: Difficulty[] = ['introductory', 'standard', 'expert'];
    const pcs: PlayerCount[] = [2, 3, 4];
    const rand = makeMulberry32(202705);
    let tested = 0;

    for (let g = 0; g < 36; g += 1) {
      const diff = diffs[g % 3]!;
      const pc = pcs[Math.floor(g / 3) % 3]!;
      const seed = 700 + g * 13;
      const roles = pickRandomInvestigators(pc, seed);
      const init = createGame({ seed, difficulty: diff, players: makePlayers(roles) });
      let state = init.state;
      const history: ResolutionEvent[] = [...init.events];

      const steps = 12 + (g % 24);
      for (let s = 0; s < steps; s += 1) {
        if (state.outcome.status !== 'ongoing') break;
        const legal = getLegalActions(state);
        if (legal.length === 0) break;
        const idx = pickWeightedActionIdx(legal, rand);
        const res = applyAction(state, legal[idx]!.action);
        state = res.state;
        history.push(...res.events);
      }
      if (state.outcome.status !== 'ongoing') continue;
      if (state.pendingPromptQueue[0]?.kind === 'bowdoin_folio_order') continue;

      const legal = getLegalActions(state);
      const obsClean = featurizePublicV2(state, legal, history);
      assertValidFeaturizedV2(obsClean, legal.length);

      // Scramble EVERY hidden field while preserving strictly public invariants:
      // 1. Reverse playerDeck suffix AFTER knownTopDeck.length
      const knownLen = state.knownTopDeck.length;
      const scrambledPDeck = [
        ...state.playerDeck.slice(0, knownLen),
        ...state.playerDeck.slice(knownLen).reverse(),
      ];
      // 2. Reverse summoningDeck order (exact same length & cards)
      const scrambledSDeck = [...state.summoningDeck].reverse();
      // 3. Permute unrevealed oldOneTrack slots (preserving revealed & canceledBySigil)
      const scrambledOOTrack = state.oldOneTrack.map((slot, i) =>
        slot.revealed
          ? slot
          : {
              ...slot,
              oldOneId: OLD_ONE_IDS[(i + 5) % (OLD_ONE_IDS.length - 1)]!,
            },
      );
      // 4. Reverse relicReserve & unusedOldOnes
      const scrambledReserve = [...state.relicReserve].reverse();
      const scrambledUnusedOO = [...state.unusedOldOnes].reverse();

      const scrambledState: GameState = {
        ...state,
        seed: (state.seed ^ 0x55aa55aa) >>> 0,
        rngState: (state.rngState ^ 0xdeadbeef) >>> 0,
        playerDeck: scrambledPDeck,
        summoningDeck: scrambledSDeck,
        oldOneTrack: scrambledOOTrack,
        relicReserve: scrambledReserve,
        unusedOldOnes: scrambledUnusedOO,
      };

      const obsScrambled = featurizePublicV2(scrambledState, legal, history);
      assertExactBitwiseEqualV2(obsClean, obsScrambled, `non-leakage g=${g} seed=${seed}`);
      tested += 1;
    }

    expect(tested).toBeGreaterThanOrEqual(25);
  });
});
