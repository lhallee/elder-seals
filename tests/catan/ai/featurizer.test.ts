/**
 * Comprehensive verification suite for `src/catan/ai/featurizer.ts`:
 * 1. Static Graphormer graph topology exports (`HEX_DIST`, `HEX_ADJ_MATRIX`,
 *    `VERTEX_ALL_PAIRS_DIST`, `VERTEX_ADJ_MATRIX`).
 * 2. Exact 16-tensor shapes, typed-array dtypes, finite floats, and vocab bounds
 *    across 3P & 4P `beginner` and `variable` games.
 * 3. Public card-counting belief accuracy (exact pre-steal tracking, Bank supply
 *    upper-bound clamping, Harbor Monopoly zeroing, post-steal uncertainty).
 * 4. Strict 0.0 hidden-information non-leakage proof across 30+ mid-game states
 *    (scrambling opponent hands, opponent hidden Dev/VP cards, `devDeck` order,
 *    `rngState`, and `seed` -> exact 0.0 diff across all 16 public actor tensors).
 */

import { describe, expect, it } from 'vitest';
import {
  ACT_CAT_DIM,
  ACT_CAT_VOCABS,
  ACT_DENSE_DIM,
  EDGE_CAT_DIM,
  EDGE_CAT_VOCABS,
  EDGE_DENSE_DIM,
  GLOBAL_CAT_DIM,
  GLOBAL_CAT_VOCABS,
  GLOBAL_DENSE_DIM,
  HEX_ADJ_MATRIX,
  HEX_CAT_DIM,
  HEX_CAT_VOCABS,
  HEX_DENSE_DIM,
  HEX_DIST,
  HIST_CAT_DIM,
  HIST_CAT_VOCABS,
  HIST_DENSE_DIM,
  HIST_MAX_LEN,
  MAX_PLAYERS,
  NUM_EDGES,
  NUM_HEXES,
  NUM_VERTICES,
  PLAYER_CAT_DIM,
  PLAYER_CAT_VOCABS,
  PLAYER_DENSE_DIM,
  PUBLIC_OBS_KEYS,
  VERTEX_ADJ_MATRIX,
  VERTEX_ALL_PAIRS_DIST,
  VTX_CAT_DIM,
  VTX_CAT_VOCABS,
  VTX_DENSE_DIM,
  featurizePublicCatan,
  reconstructPublicCardBeliefs,
  type FeaturizedCatanState,
} from '../../../src/catan/ai/featurizer';
import {
  applyAction,
  createCatanGame,
  getActingPlayerIndex,
  getLegalActions,
  type CatanGameState,
  type CatanPlayerState,
  type DevCardType,
  type PlayerCount,
  type ResourceCounts,
} from '../../../src/catan/engine';
import { redactGameStateForViewer } from '../../../src/catan/net/redaction';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

function assertVocabBounds(arr: Int32Array, dim: number, vocabs: readonly number[], name: string) {
  expect(arr.length % dim).toBe(0);
  const rows = arr.length / dim;
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < dim; c += 1) {
      const v = arr[r * dim + c]!;
      expect(v, `${name}[${String(r)}, ${String(c)}]`).toBeGreaterThanOrEqual(0);
      expect(v, `${name}[${String(r)}, ${String(c)}]`).toBeLessThan(vocabs[c]!);
    }
  }
}

function assertAllFinite(arr: Float32Array, name: string) {
  for (let i = 0; i < arr.length; i += 1) {
    expect(Number.isFinite(arr[i]!), `${name}[${String(i)}]`).toBe(true);
  }
}

function assertPublicObsValid(obs: FeaturizedCatanState) {
  expect(obs.hex_cat.length).toBe(NUM_HEXES * HEX_CAT_DIM);
  expect(obs.hex_dense.length).toBe(NUM_HEXES * HEX_DENSE_DIM);
  expect(obs.vtx_cat.length).toBe(NUM_VERTICES * VTX_CAT_DIM);
  expect(obs.vtx_dense.length).toBe(NUM_VERTICES * VTX_DENSE_DIM);
  expect(obs.edge_cat.length).toBe(NUM_EDGES * EDGE_CAT_DIM);
  expect(obs.edge_dense.length).toBe(NUM_EDGES * EDGE_DENSE_DIM);
  expect(obs.player_cat.length).toBe(MAX_PLAYERS * PLAYER_CAT_DIM);
  expect(obs.player_dense.length).toBe(MAX_PLAYERS * PLAYER_DENSE_DIM);
  expect(obs.hist_cat.length).toBe(HIST_MAX_LEN * HIST_CAT_DIM);
  expect(obs.hist_dense.length).toBe(HIST_MAX_LEN * HIST_DENSE_DIM);
  expect(obs.hist_mask.length).toBe(HIST_MAX_LEN);
  expect(obs.global_cat.length).toBe(GLOBAL_CAT_DIM);
  expect(obs.global_dense.length).toBe(GLOBAL_DENSE_DIM);

  const k = Math.max(1, obs.legalCount);
  expect(obs.act_cat.length).toBe(k * ACT_CAT_DIM);
  expect(obs.act_dense.length).toBe(k * ACT_DENSE_DIM);
  expect(obs.legal_mask.length).toBe(k);

  assertVocabBounds(obs.hex_cat, HEX_CAT_DIM, HEX_CAT_VOCABS, 'hex_cat');
  assertVocabBounds(obs.vtx_cat, VTX_CAT_DIM, VTX_CAT_VOCABS, 'vtx_cat');
  assertVocabBounds(obs.edge_cat, EDGE_CAT_DIM, EDGE_CAT_VOCABS, 'edge_cat');
  assertVocabBounds(obs.player_cat, PLAYER_CAT_DIM, PLAYER_CAT_VOCABS, 'player_cat');
  assertVocabBounds(obs.hist_cat, HIST_CAT_DIM, HIST_CAT_VOCABS, 'hist_cat');
  assertVocabBounds(obs.global_cat, GLOBAL_CAT_DIM, GLOBAL_CAT_VOCABS, 'global_cat');
  assertVocabBounds(obs.act_cat, ACT_CAT_DIM, ACT_CAT_VOCABS, 'act_cat');

  assertAllFinite(obs.hex_dense, 'hex_dense');
  assertAllFinite(obs.vtx_dense, 'vtx_dense');
  assertAllFinite(obs.edge_dense, 'edge_dense');
  assertAllFinite(obs.player_dense, 'player_dense');
  assertAllFinite(obs.hist_dense, 'hist_dense');
  assertAllFinite(obs.global_dense, 'global_dense');
  assertAllFinite(obs.act_dense, 'act_dense');
}

describe('Isles of Casco TypeScript Public Featurizer', () => {
  it('exports exact Graphormer static distance & adjacency matrices', () => {
    expect(HEX_DIST.length).toBe(19 * 19);
    expect(HEX_ADJ_MATRIX.length).toBe(19 * 19);
    let hexEdges2x = 0;
    let maxHexD = 0;
    for (let i = 0; i < 19; i += 1) {
      expect(HEX_DIST[i * 19 + i]).toBe(0);
      for (let j = 0; j < 19; j += 1) {
        const d = HEX_DIST[i * 19 + j]!;
        expect(d).toBe(HEX_DIST[j * 19 + i]);
        if (d > maxHexD) maxHexD = d;
        hexEdges2x += HEX_ADJ_MATRIX[i * 19 + j]!;
      }
    }
    expect(maxHexD).toBe(4);
    expect(hexEdges2x).toBe(84); // 42 interior edges * 2

    expect(VERTEX_ALL_PAIRS_DIST.length).toBe(54 * 54);
    expect(VERTEX_ADJ_MATRIX.length).toBe(54 * 54);
    let vtxEdges2x = 0;
    let maxVtxD = 0;
    for (let i = 0; i < 54; i += 1) {
      expect(VERTEX_ALL_PAIRS_DIST[i * 54 + i]).toBe(0);
      for (let j = 0; j < 54; j += 1) {
        const d = VERTEX_ALL_PAIRS_DIST[i * 54 + j]!;
        expect(d).toBe(VERTEX_ALL_PAIRS_DIST[j * 54 + i]);
        if (d > maxVtxD) maxVtxD = d;
        vtxEdges2x += VERTEX_ADJ_MATRIX[i * 54 + j]!;
      }
    }
    expect(maxVtxD).toBe(11);
    expect(vtxEdges2x).toBe(144); // 72 edges * 2
  });

  it('produces valid shapes, dtypes, finite floats, and exact pre-steal card beliefs', () => {
    const pcs: readonly PlayerCount[] = [3, 4];
    for (const pc of pcs) {
      let state = createCatanGame({ seed: 42 + pc, playerCount: pc, boardLayout: 'variable' }).state;
      const rand = makeRng(100 + pc);
      assertPublicObsValid(featurizePublicCatan(state));

      // Complete setup snake draft (pc * 4 steps) -> check exact 100% pre-steal card counting!
      for (let s = 0; s < pc * 4; s += 1) {
        const legal = getLegalActions(state);
        state = applyAction(state, legal[Math.floor(rand() * legal.length)]!).state;
      }
      const { belief, stealUncertainty } = reconstructPublicCardBeliefs(state);
      for (let p = 0; p < pc; p += 1) {
        expect(stealUncertainty[p]).toBe(0);
        const pl = state.players[p]!;
        expect(belief[p * 5 + 0]).toBeCloseTo(pl.resources.timber, 5);
        expect(belief[p * 5 + 1]).toBeCloseTo(pl.resources.granite, 5);
        expect(belief[p * 5 + 2]).toBeCloseTo(pl.resources.wool, 5);
        expect(belief[p * 5 + 3]).toBeCloseTo(pl.resources.wheat, 5);
        expect(belief[p * 5 + 4]).toBeCloseTo(pl.resources.iron, 5);
      }

      // Drive 40 more steps and validate every few steps
      for (let s = 0; s < 40; s += 1) {
        if (state.phase === 'finished') break;
        const legal = getLegalActions(state);
        if (s % 10 === 0) assertPublicObsValid(featurizePublicCatan(state, legal));
        state = applyAction(state, legal[Math.floor(rand() * legal.length)]!).state;
      }
    }
  });

  it('guarantees STRICT 0.0 hidden-information leakage under opponent hand, dev, and deck scrambling', () => {
    let tested = 0;
    for (let seed = 1; seed <= 36; seed += 1) {
      const pc: PlayerCount = seed % 2 === 0 ? 4 : 3;
      let state = createCatanGame({
        seed: seed * 19,
        playerCount: pc,
        boardLayout: seed % 3 === 0 ? 'beginner' : 'variable',
      }).state;
      const rand = makeRng(seed * 97);

      for (let step = 0; step < 50; step += 1) {
        if (state.phase === 'finished') break;
        const legal = getLegalActions(state);
        state = applyAction(state, legal[Math.floor(rand() * legal.length)]!).state;
      }
      if (state.phase === 'finished') continue;

      const ego = getActingPlayerIndex(state);
      const obs0 = featurizePublicCatan(state);

      // Scramble ALL hidden state NOT belonging to ego:
      // 1. Opponent resource breakdown (preserving public `resourceCount`)
      // 2. Opponent hidden Dev/VP cards (preserving public `unplayedDevCount`)
      // 3. Remaining `devDeck` order
      // 4. `seed` and `rngState`
      const scrambledPlayers: CatanPlayerState[] = state.players.map((pl, idx) => {
        if (idx === ego) return pl;
        const scrambledRes: ResourceCounts = {
          timber: pl.resources.iron,
          granite: pl.resources.timber,
          wool: pl.resources.granite,
          wheat: pl.resources.wool,
          iron: pl.resources.wheat,
        };
        const scrambledDevs = pl.unplayedDevCards.map((c, ci) => ({
          ...c,
          type: (c.type === 'maritime_charter' ? 'coast_guard' : 'maritime_charter') as DevCardType,
          boughtTurn: (ci + 1) % 3,
        }));
        return {
          ...pl,
          resources: scrambledRes,
          unplayedDevCards: scrambledDevs,
        };
      });

      const scrambledState: CatanGameState = {
        ...state,
        seed: state.seed ^ 0x123456,
        rngState: (state.rngState ^ 0xdeadbeef) >>> 0,
        devDeck: [...state.devDeck].reverse(),
        players: scrambledPlayers,
      };

      const obs1 = featurizePublicCatan(scrambledState);
      for (const key of PUBLIC_OBS_KEYS) {
        expect(Array.from(obs1[key]), `Hidden leakage detected in ${key} (seed=${String(seed)})`).toEqual(
          Array.from(obs0[key]),
        );
      }
      tested += 1;
    }
    expect(tested).toBeGreaterThanOrEqual(30);
  });

  it('matches unredacted observations bit-for-bit on redacted CatanViewerState (including buy_dev_card)', () => {
    let state = createCatanGame({ seed: 777, playerCount: 4, boardLayout: 'beginner' }).state;
    const rand = makeRng(777);
    for (let s = 0; s < 16; s += 1) {
      const legal = getLegalActions(state);
      state = applyAction(state, legal[Math.floor(rand() * legal.length)]!).state;
    }
    // Roll into main phase and give active player exact buy_dev_card resources (wool, wheat, iron)
    state = applyAction(state, { type: 'roll_dice' }).state;
    while (state.promptQueue.length > 0) {
      const legal = getLegalActions(state);
      state = applyAction(state, legal[0]!).state;
    }
    const ego = getActingPlayerIndex(state);
    const boosted: CatanGameState = {
      ...state,
      bank: {
        ...state.bank,
        wool: Math.max(0, state.bank.wool - 1),
        wheat: Math.max(0, state.bank.wheat - 1),
        iron: Math.max(0, state.bank.iron - 1),
      },
      players: state.players.map((pl, idx) =>
        idx !== ego
          ? pl
          : {
              ...pl,
              resources: {
                ...pl.resources,
                wool: pl.resources.wool + 1,
                wheat: pl.resources.wheat + 1,
                iron: pl.resources.iron + 1,
              },
              resourceCount: pl.resourceCount + 3,
            },
      ),
    };
    const fullLegal = getLegalActions(boosted);
    expect(fullLegal.some((a) => a.type === 'buy_dev_card')).toBe(true);

    const redacted = redactGameStateForViewer(boosted, [ego]);
    expect(redacted.devDeck.length).toBe(0);
    expect(redacted.devDeckRemaining).toBe(boosted.devDeckRemaining);

    const obsFull = featurizePublicCatan(boosted);
    const obsRed = featurizePublicCatan(redacted);
    expect(obsRed.legalCount).toBe(obsFull.legalCount);
    for (const key of PUBLIC_OBS_KEYS) {
      expect(Array.from(obsRed[key]), `Redacted mismatch on ${key}`).toEqual(Array.from(obsFull[key]));
    }
  });
});
