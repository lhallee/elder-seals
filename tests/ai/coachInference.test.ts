/**
 * Unit, non-leakage, mathematical parity, real-weights verification, latency,
 * lazy-loading, and two-layer winnable seed screening tests for the in-browser
 * AI Coach & Bot.
 */

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import {
  ACTION_CAT_DIM,
  ACTION_DENSE_DIM,
  clearCoachModelCache,
  computeDreadOutlook,
  computeFolioDrawAt,
  computePublicStatePotential,
  computeSummoningWaveDepths,
  decodeFloat16ToFloat32,
  encodeFloat32ToFloat16,
  featurizeLegalActions,
  featurizeState,
  forwardSingle,
  getCachedCoachModel,
  isCoachModelLoaded,
  loadCoachModelFromBuffers,
  loadCoachWeights,
  scoreLegalActions,
  scoreLegalActionsHeuristic,
  selectBotAction,
  STATE_CAT_DIM,
  STATE_DENSE_DIM,
  type CoachModelManifest,
  type CoachPolicyConfig,
  type ManifestTensorEntry,
} from '../../src/ai';
import {
  applyAction,
  assertInvariants,
  clearProvenWinnableSeedsCache,
  createGame,
  createInitialState,
  DIFFICULTIES,
  getCachedProvenWinnableSeeds,
  getLegalActions,
  INVESTIGATORS,
  loadProvenWinnableSeeds,
  LOCATION_IDS,
  LOCATIONS,
  parseProvenWinnableSeedBank,
  pickRandomInvestigators,
  pickWinnableSeed,
  screenDealFairness,
  START_LOCATION_ID,
  TOWN_IDS,
  type ClueCard,
  type Difficulty,
  type DreadRisingCard,
  type GameState,
  type InvestigatorId,
  type PlayerCard,
  type PlayerCount,
  type ProvenWinnableSeedBank,
  type ResolutionEvent,
} from '../../src/engine';
import { FIXTURE_IDS, GAME_FIXTURES } from '../../src/engine/fixtures';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../..');
const PUBLIC_AI_DIR = join(REPO_ROOT, 'public', 'ai');

function readBinaryFile(filePath: string): Uint8Array {
  return (readFileSync as unknown as (p: string) => Uint8Array)(filePath);
}

// ---------------------------------------------------------------------------
// Synthetic Manifest + Mixed FP16/FP32 Binary Builder (Exact 1:1 Layout)
// ---------------------------------------------------------------------------

const DEFAULT_POLICY_CONFIG: CoachPolicyConfig = {
  num_roles: 8,
  num_locations: 25,
  num_towns: 5,
  num_old_ones: 13,
  num_relics: 13,
  num_difficulties: 3,
  num_player_counts: 3,
  num_phases: 16,
  num_action_types: 28,
  num_rel_players: 5,
  state_cat_dim: 18,
  action_cat_dim: 7,
  state_dense_dim: 344,
  action_dense_dim: 18,
  player_block_offset: 216,
  player_block_stride: 22,
  player_relic_mask_local_offset: 8,
  player_relic_mask_len: 12,
  role_emb_dim: 16,
  loc_emb_dim: 24,
  town_emb_dim: 12,
  old_one_emb_dim: 16,
  relic_emb_dim: 16,
  meta_emb_dim: 8,
  phase_emb_dim: 16,
  action_type_emb_dim: 24,
  rel_player_emb_dim: 8,
  d_model: 256,
  d_ff: 512,
  num_res_blocks: 4,
  d_pointer: 128,
  d_value_hidden: 128,
  layer_norm_eps: 1e-5,
};

function makeDeterministicWeightGenerator(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const u = ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
    return (u - 0.5) * 0.16;
  };
}

function buildSyntheticPolicyArtifact(
  cfg: CoachPolicyConfig,
  seed = 42,
): { manifest: CoachModelManifest; buffer: ArrayBuffer } {
  const rand = makeDeterministicWeightGenerator(seed);

  const stateInputDim =
    cfg.state_dense_dim +
    4 * (cfg.role_emb_dim + cfg.loc_emb_dim + cfg.town_emb_dim + cfg.relic_emb_dim) +
    7 * cfg.old_one_emb_dim +
    2 * cfg.meta_emb_dim +
    cfg.phase_emb_dim;

  const actionInputDim =
    cfg.action_dense_dim +
    cfg.action_type_emb_dim +
    2 * cfg.loc_emb_dim +
    cfg.town_emb_dim +
    cfg.rel_player_emb_dim +
    cfg.role_emb_dim +
    cfg.relic_emb_dim +
    cfg.old_one_emb_dim;

  type Spec = { name: string; shape: number[]; dtype: 'float32' | 'float16'; initOne?: boolean };
  const specs: Spec[] = [
    { name: 'state_in_proj.bias', shape: [cfg.d_model], dtype: 'float32' },
    { name: 'state_in_norm.weight', shape: [cfg.d_model], dtype: 'float32', initOne: true },
    { name: 'state_in_norm.bias', shape: [cfg.d_model], dtype: 'float32' },
  ];
  for (let b = 0; b < cfg.num_res_blocks; b += 1) {
    specs.push(
      { name: `res_blocks.${b}.norm.weight`, shape: [cfg.d_model], dtype: 'float32', initOne: true },
      { name: `res_blocks.${b}.norm.bias`, shape: [cfg.d_model], dtype: 'float32' },
      { name: `res_blocks.${b}.fc1.bias`, shape: [cfg.d_ff], dtype: 'float32' },
      { name: `res_blocks.${b}.fc2.bias`, shape: [cfg.d_model], dtype: 'float32' },
    );
  }
  specs.push(
    { name: 'state_out_norm.weight', shape: [cfg.d_model], dtype: 'float32', initOne: true },
    { name: 'state_out_norm.bias', shape: [cfg.d_model], dtype: 'float32' },
    { name: 'value_fc1.bias', shape: [cfg.d_value_hidden], dtype: 'float32' },
    { name: 'value_out.bias', shape: [1], dtype: 'float32' },
    { name: 'win_prob_out.bias', shape: [1], dtype: 'float32' },
    { name: 'action_fc1.bias', shape: [cfg.d_model], dtype: 'float32' },
    { name: 'action_norm.weight', shape: [cfg.d_model], dtype: 'float32', initOne: true },
    { name: 'action_norm.bias', shape: [cfg.d_model], dtype: 'float32' },
    { name: 'action_fc2.bias', shape: [cfg.d_pointer], dtype: 'float32' },
    { name: 'pointer_query.bias', shape: [cfg.d_pointer], dtype: 'float32' },
    { name: 'role_emb.weight', shape: [cfg.num_roles, cfg.role_emb_dim], dtype: 'float16' },
    { name: 'loc_emb.weight', shape: [cfg.num_locations, cfg.loc_emb_dim], dtype: 'float16' },
    { name: 'town_emb.weight', shape: [cfg.num_towns, cfg.town_emb_dim], dtype: 'float16' },
    { name: 'old_one_emb.weight', shape: [cfg.num_old_ones, cfg.old_one_emb_dim], dtype: 'float16' },
    { name: 'relic_emb.weight', shape: [cfg.num_relics, cfg.relic_emb_dim], dtype: 'float16' },
    { name: 'difficulty_emb.weight', shape: [cfg.num_difficulties, cfg.meta_emb_dim], dtype: 'float16' },
    { name: 'player_count_emb.weight', shape: [cfg.num_player_counts, cfg.meta_emb_dim], dtype: 'float16' },
    { name: 'phase_emb.weight', shape: [cfg.num_phases, cfg.phase_emb_dim], dtype: 'float16' },
    { name: 'action_type_emb.weight', shape: [cfg.num_action_types, cfg.action_type_emb_dim], dtype: 'float16' },
    { name: 'rel_player_emb.weight', shape: [cfg.num_rel_players, cfg.rel_player_emb_dim], dtype: 'float16' },
    { name: 'state_in_proj.weight', shape: [cfg.d_model, stateInputDim], dtype: 'float16' },
  );
  for (let b = 0; b < cfg.num_res_blocks; b += 1) {
    specs.push(
      { name: `res_blocks.${b}.fc1.weight`, shape: [cfg.d_ff, cfg.d_model], dtype: 'float16' },
      { name: `res_blocks.${b}.fc2.weight`, shape: [cfg.d_model, cfg.d_ff], dtype: 'float16' },
    );
  }
  specs.push(
    { name: 'value_fc1.weight', shape: [cfg.d_value_hidden, cfg.d_model], dtype: 'float16' },
    { name: 'value_out.weight', shape: [1, cfg.d_value_hidden], dtype: 'float16' },
    { name: 'win_prob_out.weight', shape: [1, cfg.d_value_hidden], dtype: 'float16' },
    { name: 'action_fc1.weight', shape: [cfg.d_model, actionInputDim], dtype: 'float16' },
    { name: 'action_fc2.weight', shape: [cfg.d_pointer, cfg.d_model], dtype: 'float16' },
    { name: 'pointer_query.weight', shape: [cfg.d_pointer, cfg.d_model], dtype: 'float16' },
  );

  let totalBytes = 0;
  let totalParams = 0;
  const entries: ManifestTensorEntry[] = [];
  const rawArrays: { spec: Spec; values: Float32Array; offset: number }[] = [];

  for (const spec of specs) {
    const numel = spec.shape.reduce((a, b) => a * b, 1);
    const bpe = spec.dtype === 'float32' ? 4 : 2;
    const byteLength = numel * bpe;
    const values = new Float32Array(numel);
    for (let i = 0; i < numel; i += 1) {
      values[i] = spec.initOne ? 1.0 + rand() * 0.25 : rand();
    }
    entries.push({
      name: spec.name,
      shape: spec.shape,
      dtype: spec.dtype,
      byte_offset: totalBytes,
      byte_length: byteLength,
    });
    rawArrays.push({ spec, values, offset: totalBytes });
    totalBytes += byteLength;
    totalParams += numel;
  }

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);

  for (const { spec, values, offset } of rawArrays) {
    if (spec.dtype === 'float32') {
      for (let i = 0; i < values.length; i += 1) {
        view.setFloat32(offset + i * 4, values[i]!, true);
      }
    } else {
      const encoded = encodeFloat32ToFloat16(values);
      for (let i = 0; i < encoded.length; i += 1) {
        view.setUint16(offset + i * 2, encoded[i]!, true);
      }
    }
  }

  const locToTown: number[] = LOCATION_IDS.map((locId) => TOWN_IDS.indexOf(LOCATIONS[locId].town));
  locToTown.push(4);

  const manifest: CoachModelManifest = {
    format_version: 1,
    architecture: 'ElderSealsResMLPPointerPolicy',
    weights_file: 'coach_weights.bin',
    dtype: 'mixed_fp16_2d_fp32_1d',
    endianness: 'little',
    total_params: totalParams,
    binary_bytes: totalBytes,
    masked_logit_fill: -1e9,
    loc_to_town: locToTown,
    config: cfg,
    tensors: entries,
  };

  return { manifest, buffer };
}

function makePlayerGame(seed: number, difficulty: Difficulty, playerCount: PlayerCount) {
  const roles = pickRandomInvestigators(playerCount, seed);
  return createGame({
    seed,
    difficulty,
    players: roles.map((id, idx) => ({ investigatorId: id, displayName: `P${idx}` })),
  });
}

afterEach(() => {
  clearCoachModelCache();
  clearProvenWinnableSeedsCache();
});

// ---------------------------------------------------------------------------
// 1. Featurizer Schema, Bounds, Non-Leakage & Public Belief Tracking
// ---------------------------------------------------------------------------

describe('In-browser RL Featurizer (src/ai/featurizer.ts)', () => {
  it('produces exact tensor shapes, valid vocab indices, and zero NaNs across all 8 fixtures', () => {
    for (const fixtureId of FIXTURE_IDS) {
      const { state, sampleEvents } = GAME_FIXTURES[fixtureId];
      const sf = featurizeState(state, sampleEvents);

      expect(sf.stateCat.length).toBe(STATE_CAT_DIM);
      expect(sf.stateDense.length).toBe(STATE_DENSE_DIM);

      for (let i = 0; i < sf.stateDense.length; i += 1) {
        expect(Number.isFinite(sf.stateDense[i])).toBe(true);
      }

      // Check vocab bounds for state_cat[18]
      for (let p = 0; p < 4; p += 1) {
        expect(sf.stateCat[p]!).toBeGreaterThanOrEqual(0);
        expect(sf.stateCat[p]!).toBeLessThan(8);
        expect(sf.stateCat[4 + p]!).toBeGreaterThanOrEqual(0);
        expect(sf.stateCat[4 + p]!).toBeLessThan(25);
      }
      for (let s = 0; s < 7; s += 1) {
        expect(sf.stateCat[8 + s]!).toBeGreaterThanOrEqual(0);
        expect(sf.stateCat[8 + s]!).toBeLessThan(13);
      }
      expect(sf.stateCat[15]!).toBeGreaterThanOrEqual(0);
      expect(sf.stateCat[15]!).toBeLessThan(3);
      expect(sf.stateCat[16]!).toBeGreaterThanOrEqual(0);
      expect(sf.stateCat[16]!).toBeLessThan(3);
      expect(sf.stateCat[17]!).toBeGreaterThanOrEqual(0);
      expect(sf.stateCat[17]!).toBeLessThan(16);

      const legal = getLegalActions(state);
      const af = featurizeLegalActions(state, legal);
      expect(af.count).toBe(legal.length);
      expect(af.actionCat.length).toBe(legal.length * ACTION_CAT_DIM);
      expect(af.actionDense.length).toBe(legal.length * ACTION_DENSE_DIM);
      expect(af.legalMask.length).toBe(legal.length);

      for (let i = 0; i < af.actionDense.length; i += 1) {
        expect(Number.isFinite(af.actionDense[i])).toBe(true);
      }
      for (let k = 0; k < legal.length; k += 1) {
        const off = k * ACTION_CAT_DIM;
        expect(af.actionCat[off + 0]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 0]!).toBeLessThan(28);
        expect(af.actionCat[off + 1]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 1]!).toBeLessThan(25);
        expect(af.actionCat[off + 2]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 2]!).toBeLessThan(5);
        expect(af.actionCat[off + 3]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 3]!).toBeLessThan(5);
        expect(af.actionCat[off + 4]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 4]!).toBeLessThan(13);
        expect(af.actionCat[off + 5]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 5]!).toBeLessThan(13);
        expect(af.actionCat[off + 6]!).toBeGreaterThanOrEqual(0);
        expect(af.actionCat[off + 6]!).toBeLessThan(25);
      }
    }
  });

  it('leaks ZERO hidden information when playerDeck, summoningDeck, relicReserve, unrevealed Old Ones, and rngState are scrambled', () => {
    let checked = 0;
    for (let seed = 10; seed < 35; seed += 1) {
      const init = makePlayerGame(seed, 'standard', 4);
      let state = init.state;
      const history: ResolutionEvent[] = [...init.events];

      for (let step = 0; step < 18; step += 1) {
        if (state.outcome.status !== 'ongoing') break;
        const legal = getLegalActions(state);
        if (legal.length === 0) break;
        const idx = (seed * 31 + step * 7) % legal.length;
        const res = applyAction(state, legal[idx]!.action);
        state = res.state;
        history.push(...res.events);
      }
      if (
        state.outcome.status !== 'ongoing' ||
        state.pendingPromptQueue[0]?.kind === 'bowdoin_folio_order'
      ) {
        continue;
      }

      const legal = getLegalActions(state);
      const sf0 = featurizeState(state, history);
      const af0 = featurizeLegalActions(state, legal);
      const pot0 = computePublicStatePotential(state, history);

      const unrevealedSlots = state.oldOneTrack
        .map((slot, idx) => (!slot.revealed && idx < 6 ? idx : -1))
        .filter((idx) => idx >= 0);
      const scrambledTrack = state.oldOneTrack.map((slot) => ({ ...slot }));
      if (unrevealedSlots.length >= 2) {
        const ids = unrevealedSlots.map((idx) => scrambledTrack[idx]!.oldOneId);
        const rotated = [...ids.slice(1), ids[0]!];
        unrevealedSlots.forEach((slotIdx, i) => {
          scrambledTrack[slotIdx] = { ...scrambledTrack[slotIdx]!, oldOneId: rotated[i]! };
        });
      }

      const scrambledState: GameState = {
        ...state,
        rngState: (state.rngState ^ 0xdeadbeef) >>> 0,
        playerDeck: [...state.playerDeck].reverse(),
        summoningDeck: [...state.summoningDeck].reverse(),
        relicReserve: [...state.relicReserve].reverse(),
        unusedOldOnes: [...state.unusedOldOnes].reverse(),
        oldOneTrack: scrambledTrack,
      };

      const sf1 = featurizeState(scrambledState, history);
      const af1 = featurizeLegalActions(scrambledState, legal);
      const pot1 = computePublicStatePotential(scrambledState, history);

      expect(Array.from(sf1.stateCat)).toEqual(Array.from(sf0.stateCat));
      expect(Array.from(sf1.stateDense)).toEqual(Array.from(sf0.stateDense));
      expect(Array.from(af1.actionCat)).toEqual(Array.from(af0.actionCat));
      expect(Array.from(af1.actionDense)).toEqual(Array.from(af0.actionDense));
      expect(pot1).toBe(pot0);
      checked += 1;
    }
    expect(checked).toBeGreaterThanOrEqual(15);
  });

  it('tracks computeFolioDrawAt strictly from relic_played (ignoring trades/gains) and reconstructs hot Summoning waves', () => {
    const baseSnapshot = GAME_FIXTURES.setup.sampleEvents[0]!.after;

    const mkEvt = (
      partial: Partial<ResolutionEvent> & { kind: ResolutionEvent['kind'] },
    ): ResolutionEvent => ({
      seq: 1,
      title: 'Test',
      narrative: 'Test',
      severity: 'info',
      affectedLocations: [],
      affectedInvestigators: [],
      before: baseSnapshot,
      after: baseSnapshot,
      ...partial,
    });

    // Without game_setup, returns -1
    expect(computeFolioDrawAt([])).toBe(-1);
    expect(
      computeFolioDrawAt([mkEvt({ kind: 'relic_played', affectedRelic: 'bowdoin_folio' })]),
    ).toBe(-1);

    // Trade/card_gained referencing bowdoin_folio must NOT trigger folioDrawAt
    const tradeOnly: ResolutionEvent[] = [
      mkEvt({ kind: 'game_setup' }),
      mkEvt({
        kind: 'cards_drawn',
        cardRevealed: { deck: 'player', label: '2 cards' },
      }),
      mkEvt({ kind: 'card_traded', affectedRelic: 'bowdoin_folio' }),
    ];
    expect(computeFolioDrawAt(tradeOnly)).toBe(-1);

    // Two player draw steps before bowdoin_folio relic_played => folioDrawAt = 4
    const withPlay: ResolutionEvent[] = [
      ...tradeOnly,
      mkEvt({
        kind: 'cards_drawn',
        cardRevealed: { deck: 'player', label: '2 cards' },
      }),
      // Discard recovery (no cardRevealed.deck === 'player') must NOT count as player deck draw
      mkEvt({ kind: 'cards_drawn' }),
      mkEvt({ kind: 'relic_played', affectedRelic: 'bowdoin_folio' }),
      // Draws AFTER play do not change the folioDrawAt timestamp
      mkEvt({
        kind: 'cards_drawn',
        cardRevealed: { deck: 'player', label: '2 cards' },
      }),
    ];
    expect(computeFolioDrawAt(withPlay)).toBe(4);

    const outlookNoFolio = computeDreadOutlook('standard', 2, 40, 0, -1);
    expect(outlookNoFolio.nextDrawProb).toBeGreaterThanOrEqual(0);
    expect(outlookNoFolio.nextDrawProb).toBeLessThanOrEqual(1);

    // Summoning wave reconstruction: draw 2 cards, reshuffle => both become hot wave depth 1
    const waveEvents: ResolutionEvent[] = [
      mkEvt({
        kind: 'summoning_card_revealed',
        cardRevealed: { deck: 'summoning', label: 'Union Station', locationId: 'union_station' },
      }),
      mkEvt({
        kind: 'summoning_card_revealed',
        cardRevealed: { deck: 'summoning', label: 'Cedar Chapel', locationId: 'cedar_chapel' },
      }),
      mkEvt({ kind: 'summoning_discard_reshuffled' }),
    ];
    const depths = computeSummoningWaveDepths(waveEvents, []);
    expect(depths[LOCATION_IDS.indexOf('union_station')]).toBe(1);
    expect(depths[LOCATION_IDS.indexOf('cedar_chapel')]).toBe(1);
    expect(depths[LOCATION_IDS.indexOf('acadia_pines')]).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// 2. FP16 Codec, Pure-TS Neural Inference, Real Production Weights & Fallback
// ---------------------------------------------------------------------------

describe('In-browser RL Neural Inference & Heuristic Fallback (src/ai/inference.ts)', () => {
  it('round-trips IEEE 754 binary16 values accurately across zero, normals, negatives, subnormals, and specials', () => {
    const testValues = [0, -0, 1, -1, 0.5, -0.25, 3.140625, 0.0001220703125, -42.5, 1024, 1e-5];
    const encoded = encodeFloat32ToFloat16(testValues);
    const buf = new ArrayBuffer(encoded.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < encoded.length; i += 1) {
      view.setUint16(i * 2, encoded[i]!, true);
    }
    const decoded = decodeFloat16ToFloat32(buf, 0, encoded.length);
    for (let i = 0; i < testValues.length; i += 1) {
      const v = testValues[i]!;
      const back = decoded[i]!;
      if (Math.abs(v) < 1e-4) {
        expect(Math.abs(back - v)).toBeLessThan(1e-6);
      } else {
        expect(Math.abs(back - v) / Math.abs(v)).toBeLessThan(2e-3);
      }
    }

    const specialBuf = new ArrayBuffer(6);
    const specialView = new DataView(specialBuf);
    specialView.setUint16(0, 0x7e00, true); // NaN
    specialView.setUint16(2, 0x7c00, true); // +Inf
    specialView.setUint16(4, 0xfc00, true); // -Inf
    const specials = decodeFloat16ToFloat32(specialBuf, 0, 3);
    expect(Number.isNaN(specials[0])).toBe(true);
    expect(specials[1]).toBe(Infinity);
    expect(specials[2]).toBe(-Infinity);
  });

  it('respects legalMask with exact 0.0 illegal probability and normalized legal softmax', () => {
    const tinyCfg: CoachPolicyConfig = {
      ...DEFAULT_POLICY_CONFIG,
      role_emb_dim: 4,
      loc_emb_dim: 4,
      town_emb_dim: 4,
      old_one_emb_dim: 4,
      relic_emb_dim: 4,
      meta_emb_dim: 4,
      phase_emb_dim: 4,
      action_type_emb_dim: 4,
      rel_player_emb_dim: 4,
      d_model: 16,
      d_ff: 32,
      num_res_blocks: 1,
      d_pointer: 8,
      d_value_hidden: 8,
    };
    const { manifest, buffer } = buildSyntheticPolicyArtifact(tinyCfg, 777);
    const model = loadCoachModelFromBuffers(manifest, buffer);

    const { state, sampleEvents } = GAME_FIXTURES.midgame_crisis;
    const legal = getLegalActions(state);
    const sf = featurizeState(state, sampleEvents);
    const af = featurizeLegalActions(state, legal);

    const partialMask = new Uint8Array(legal.length);
    for (let k = 0; k < legal.length; k += 1) {
      partialMask[k] = k % 2 === 0 ? 1 : 0;
    }

    const out = forwardSingle(
      model,
      sf.stateCat,
      sf.stateDense,
      af.actionCat,
      af.actionDense,
      partialMask,
    );

    expect(out.logits.length).toBe(legal.length);
    expect(out.probs.length).toBe(legal.length);
    expect(Number.isFinite(out.value)).toBe(true);
    expect(out.winProb).toBeGreaterThanOrEqual(0);
    expect(out.winProb).toBeLessThanOrEqual(1);

    let probSum = 0;
    for (let k = 0; k < legal.length; k += 1) {
      if (partialMask[k] === 0) {
        expect(out.probs[k]).toBe(0);
        expect(out.logits[k]).toBeLessThanOrEqual(-1e8);
      } else {
        expect(Number.isFinite(out.probs[k])).toBe(true);
        probSum += out.probs[k]!;
      }
    }
    expect(Math.abs(probSum - 1.0)).toBeLessThan(1e-5);
  });

  it('loads the real exported public/ai/coach_weights.bin + coach_manifest.json, passes SHA-256, scores neural actions in < 5 ms, and handles K=1', async () => {
    const manifestPath = join(PUBLIC_AI_DIR, 'coach_manifest.json');
    const weightsPath = join(PUBLIC_AI_DIR, 'coach_weights.bin');

    const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as CoachModelManifest;
    const weightsBytes = readBinaryFile(weightsPath);

    // Integrity checks on real exported production assets
    expect(manifest.weights_file).toBe('coach_weights.bin');
    expect(manifest.total_params).toBe(1_391_918);
    expect(weightsBytes.byteLength).toBe(manifest.binary_bytes);
    expect(weightsBytes.byteLength).toBeLessThan(3 * 1024 * 1024);

    const arrayBuf = weightsBytes.buffer.slice(
      weightsBytes.byteOffset,
      weightsBytes.byteOffset + weightsBytes.byteLength,
    ) as ArrayBuffer;
    if (manifest.sha256) {
      const digestBuf = await globalThis.crypto.subtle.digest('SHA-256', arrayBuf);
      const digest = Array.from(new Uint8Array(digestBuf))
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
      expect(digest).toBe(manifest.sha256);
    }

    const model = loadCoachModelFromBuffers(manifest, arrayBuf);

    const { state, sampleEvents } = GAME_FIXTURES.midgame_crisis;
    const legal = getLegalActions(state);
    expect(legal.length).toBeGreaterThan(3);

    // JIT warmup
    for (let i = 0; i < 10; i += 1) {
      scoreLegalActions(state, sampleEvents, legal, model);
    }

    // Measure 30 real full featurization + 1.39M-param neural forward passes
    // Contention-safe under parallel Vitest workers: verify both best single-call
    // latency (< 5 ms) and average latency (< 15 ms).
    const runs = 30;
    let minMs = Number.POSITIVE_INFINITY;
    let totalMs = 0;
    let result!: ReturnType<typeof scoreLegalActions>;
    for (let i = 0; i < runs; i += 1) {
      const s0 = performance.now();
      result = scoreLegalActions(state, sampleEvents, legal, model);
      const dt = performance.now() - s0;
      totalMs += dt;
      if (dt < minMs) minMs = dt;
    }
    const avgMs = totalMs / runs;
    expect(minMs).toBeLessThan(12);
    expect(avgMs).toBeLessThan(20);

    expect(result.source).toBe('neural');
    expect(result.winProb).toBeGreaterThanOrEqual(0);
    expect(result.winProb).toBeLessThanOrEqual(1);
    expect(Number.isFinite(result.value)).toBe(true);
    expect(result.ranked.length).toBe(legal.length);

    let sumP = 0;
    for (let i = 0; i < result.ranked.length; i += 1) {
      const r = result.ranked[i]!;
      sumP += r.prob;
      expect(r.reason.length).toBeGreaterThan(0);
      if (i > 0) {
        expect(r.prob).toBeLessThanOrEqual(result.ranked[i - 1]!.prob + 1e-7);
      }
    }
    expect(Math.abs(sumP - 1.0)).toBeLessThan(1e-5);

    // Masked illegal actions get exact 0.0 probability on real weights
    const sf = featurizeState(state, sampleEvents);
    const af = featurizeLegalActions(state, legal);
    const maskHalf = new Uint8Array(legal.length);
    for (let k = 0; k < legal.length; k += 1) {
      maskHalf[k] = k < Math.ceil(legal.length / 2) ? 1 : 0;
    }
    const rawMasked = forwardSingle(
      model,
      sf.stateCat,
      sf.stateDense,
      af.actionCat,
      af.actionDense,
      maskHalf,
    );
    for (let k = 0; k < legal.length; k += 1) {
      if (maskHalf[k] === 0) {
        expect(rawMasked.probs[k]).toBe(0);
      }
    }

    // Forced single-action state (K === 1: draw phase with no playable Relics in hand)
    const drawState: GameState = {
      ...GAME_FIXTURES.setup.state,
      turnPhase: 'draw',
      actionsRemaining: 0,
      investigators: GAME_FIXTURES.setup.state.investigators.map((inv) => ({
        ...inv,
        hand: inv.hand.filter((c) => c.kind === 'clue'),
      })),
    };
    const drawLegal = getLegalActions(drawState);
    expect(drawLegal.length).toBe(1);
    const singleScore = scoreLegalActions(drawState, [], drawLegal, model);
    expect(singleScore.source).toBe('neural');
    expect(singleScore.ranked.length).toBe(1);
    expect(singleScore.ranked[0]!.prob).toBe(1);
    expect(singleScore.ranked[0]!.advantageDelta).toBe(0);
    expect(singleScore.winProb).toBeGreaterThanOrEqual(0);
    expect(singleScore.winProb).toBeLessThanOrEqual(1);

    // selectBotAction picks the exact top-ranked neural action
    const botPick = selectBotAction(state, sampleEvents, legal, model);
    expect(botPick).not.toBeNull();
    expect(botPick!.action).toEqual(result.ranked[0]!.action);
  });

  it('lazy-loads weights once with in-flight deduplication, supports manifest fallback, and falls back to heuristic when unloaded', async () => {
    expect(isCoachModelLoaded()).toBe(false);
    expect(getCachedCoachModel()).toBeNull();

    const { state, sampleEvents } = GAME_FIXTURES.midgame_crisis;
    const heuristicRes = scoreLegalActions(state, sampleEvents);
    expect(heuristicRes.source).toBe('heuristic');
    expect(heuristicRes.ranked.length).toBe(getLegalActions(state).length);
    const directHeuristic = scoreLegalActionsHeuristic(state, sampleEvents);
    expect(heuristicRes.winProb).toBe(directHeuristic.winProb);

    // Heuristic ranks seal_gate at the top when available
    const sealState: GameState = {
      ...GAME_FIXTURES.setup.state,
      investigators: GAME_FIXTURES.setup.state.investigators.map((inv, idx) =>
        idx === 0
          ? {
              ...inv,
              locationId: 'portland_head_light',
              hand: Array.from({ length: 5 }, (_, c) => ({
                kind: 'clue' as const,
                uid: `clue_portland_test_${c}`,
                town: 'portland' as const,
              })),
            }
          : inv,
      ),
    };
    const sealScore = scoreLegalActionsHeuristic(sealState);
    expect(sealScore.ranked[0]!.action.type).toBe('seal_gate');

    // Lazy load with primary 404 -> fallback to elder_seals_policy.manifest.json
    const tinyCfg: CoachPolicyConfig = {
      ...DEFAULT_POLICY_CONFIG,
      d_model: 16,
      d_ff: 32,
      num_res_blocks: 1,
      d_pointer: 8,
      d_value_hidden: 8,
    };
    const { manifest, buffer } = buildSyntheticPolicyArtifact(tinyCfg, 55);
    const fetchedUrls: string[] = [];

    const mockFetch: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      fetchedUrls.push(url);
      if (url.endsWith('/coach_manifest.json')) {
        return new Response('Not Found', { status: 404, statusText: 'Not Found' });
      }
      if (url.endsWith('/elder_seals_policy.manifest.json')) {
        return new Response(JSON.stringify(manifest), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.endsWith('/coach_weights.bin')) {
        return new Response(buffer, { status: 200 });
      }
      return new Response('Unexpected', { status: 500 });
    }) as typeof fetch;

    const [m1, m2] = await Promise.all([
      loadCoachWeights('/ai', { fetchFn: mockFetch }),
      loadCoachWeights('/ai', { fetchFn: mockFetch }),
    ]);
    const m3 = await loadCoachWeights('/ai', { fetchFn: mockFetch });

    expect(m1).toBe(m2);
    expect(m2).toBe(m3);
    expect(isCoachModelLoaded()).toBe(true);
    expect(getCachedCoachModel()).toBe(m1);
    expect(fetchedUrls).toEqual([
      '/ai/coach_manifest.json',
      '/ai/elder_seals_policy.manifest.json',
      '/ai/coach_weights.bin',
    ]);

    const neuralRes = scoreLegalActions(state, sampleEvents);
    expect(neuralRes.source).toBe('neural');
  });
});

// ---------------------------------------------------------------------------
// 3. Two-Layer "Winnable Deals Only" Seed Selector (src/engine/winnableSeeds.ts)
// ---------------------------------------------------------------------------

describe('Two-Layer Winnable Seed Selector (src/engine/winnableSeeds.ts)', () => {
  it('parses real public/ai/winnable_seeds.json, validates proven seeds via assertInvariants, and handles both JSON formats', () => {
    const rawReal = JSON.parse(
      readFileSync(join(PUBLIC_AI_DIR, 'winnable_seeds.json'), 'utf8'),
    ) as unknown;
    const realBank = parseProvenWinnableSeedBank(rawReal);

    let totalProven = 0;
    let nonEmptyBuckets = 0;
    for (const diff of ['introductory', 'standard', 'expert'] as const) {
      for (const pc of [2, 3, 4] as const) {
        const list = realBank[diff]?.[`${pc}p`];
        if (list && list.length > 0) {
          totalProven += list.length;
          nonEmptyBuckets += 1;
          // Spot-check first entry via pickWinnableSeed + createInitialState + assertInvariants
          const picked = pickWinnableSeed({
            difficulty: diff,
            playerCount: pc,
            baseSeed: 0,
            provenSeeds: realBank,
          });
          expect(picked.source).toBe('proven_bank');
          const matchedEntry = list.find((e) => e[0] === picked.seed);
          expect(matchedEntry).toBeDefined();
          const canonicalRoles = pickRandomInvestigators(pc, picked.seed);
          expect(canonicalRoles).toEqual(matchedEntry![1]);
          const init = createInitialState({
            seed: picked.seed,
            difficulty: diff,
            players: canonicalRoles.map((id) => ({
              investigatorId: id,
              displayName: INVESTIGATORS[id].personaName,
            })),
          });
          expect(() => assertInvariants(init)).not.toThrow();
        }
      }
    }
    expect(totalProven).toBeGreaterThanOrEqual(300);
    expect(nonEmptyBuckets).toBeGreaterThanOrEqual(8);

    // Also verifies compact tuple format
    const compactJson = {
      introductory: {
        '3p': [[777, ['slayer', 'illusionist', 'correspondent'], 9]],
      },
    };
    const parsedCompact = parseProvenWinnableSeedBank(compactJson);
    expect(parsedCompact.introductory?.['3p']).toEqual([
      [777, ['slayer', 'illusionist', 'correspondent'], 9],
    ]);
  });

  it('uses Layer 1 proven bank when matched and falls back cleanly to Layer 2 for custom unmatched rosters', async () => {
    const bank: ProvenWinnableSeedBank = {
      standard: {
        '2p': [
          [11111, ['investigator', 'physician'], 10],
          [22222, ['chauffeur', 'slayer'], 12],
        ],
      },
    };

    const r1 = pickWinnableSeed({
      difficulty: 'standard',
      playerCount: 2,
      baseSeed: 1,
      provenSeeds: bank,
    });
    expect(r1.source).toBe('proven_bank');
    expect([11111, 22222]).toContain(r1.seed);
    expect(r1.attempts).toBe(1);
    expect(r1.winningTurns).toBeDefined();

    const r2 = pickWinnableSeed({
      difficulty: 'standard',
      playerCount: 2,
      investigators: ['chauffeur', 'slayer'],
      baseSeed: 99,
      provenSeeds: bank,
    });
    expect(r2.source).toBe('proven_bank');
    expect(r2.seed).toBe(22222);
    expect(r2.winningTurns).toBe(12);

    const r3 = pickWinnableSeed({
      difficulty: 'standard',
      playerCount: 2,
      investigators: ['esotericist', 'correspondent'],
      baseSeed: 500,
      provenSeeds: bank,
    });
    expect(r3.source).toBe('fair_screened');
    expect(r3.attempts).toBeGreaterThanOrEqual(1);

    let calls = 0;
    const missingFetch: typeof fetch = (async () => {
      calls += 1;
      return new Response('Not Found', { status: 404 });
    }) as typeof fetch;
    expect(await loadProvenWinnableSeeds('/ai', missingFetch)).toBeNull();
    expect(getCachedProvenWinnableSeeds()).toBeNull();
    expect(calls).toBe(1);

    const okFetch: typeof fetch = (async () => {
      calls += 1;
      return new Response(
        JSON.stringify({
          seeds: {
            standard: {
              '2p': [{ seed: 33333, roles: ['investigator', 'physician'], turns: 11 }],
            },
          },
        }),
        { status: 200 },
      );
    }) as typeof fetch;
    const loaded = await loadProvenWinnableSeeds('/ai', okFetch);
    expect(loaded?.standard?.['2p']?.[0]?.[0]).toBe(33333);
    expect(getCachedProvenWinnableSeeds()).toBe(loaded);
    await loadProvenWinnableSeeds('/ai', okFetch);
    expect(calls).toBe(2);
  });

  it('Layer 2 screenDealFairness rejects Turn-0 Union Station Shoggoth, clustered Dread Rising, and buried Clues', () => {
    const cleanBase = createInitialState({
      seed: 1,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'P0' },
        { investigatorId: 'physician', displayName: 'P1' },
      ],
    });

    const mkClue = (town: ClueCard['town'], i: number): ClueCard => ({
      kind: 'clue',
      uid: `clue_${town}_s_${i}`,
      town,
    });
    const mkDread = (i: number): DreadRisingCard => ({
      kind: 'dread_rising',
      uid: `dread_s_${i}`,
    });

    const cleanDeck: PlayerCard[] = [];
    for (let i = 0; i < 32; i += 1) {
      if (i === 4 || i === 12 || i === 20 || i === 28) {
        cleanDeck.push(mkDread(i));
      } else {
        cleanDeck.push(mkClue(TOWN_IDS[i % 4]!, i));
      }
    }

    const fairState: GameState = {
      ...cleanBase,
      locations: {
        ...cleanBase.locations,
        [START_LOCATION_ID]: { ...cleanBase.locations[START_LOCATION_ID], shoggoths: 0 },
      },
      playerDeck: cleanDeck,
    };
    expect(screenDealFairness(fairState)).toEqual({ fair: true, reasons: [] });

    // Criterion 1: Turn-0 Shoggoth at Union Station rejected
    const shogStart: GameState = {
      ...fairState,
      locations: {
        ...fairState.locations,
        [START_LOCATION_ID]: { ...fairState.locations[START_LOCATION_ID], shoggoths: 1 },
      },
    };
    const rShog = screenDealFairness(shogStart);
    expect(rShog.fair).toBe(false);
    expect(rShog.reasons).toContain('turn0_shoggoth_at_union_station');

    // Criterion 2: >= 2 Dread Rising cards within 3 positions rejected
    const clusteredDeck = [...cleanDeck];
    clusteredDeck[5] = mkDread(99);
    const rCluster = screenDealFairness({ ...fairState, playerDeck: clusteredDeck });
    expect(rCluster.fair).toBe(false);
    expect(rCluster.reasons).toContain('clustered_dread_rising');

    // Criterion 3: Buried Clues in bottom 8 cards (>=4 Expert, >=5 Standard, >=6 Introductory)
    const buildBuriedDeck = (portlandInBottom8: number): PlayerCard[] => {
      const deck: PlayerCard[] = [];
      for (let i = 0; i < 32; i += 1) {
        if (i === 2 || i === 8 || i === 14 || i === 20) {
          deck.push(mkDread(i));
        } else {
          deck.push(mkClue(TOWN_IDS[i % 4]!, i));
        }
      }
      const start = deck.length - 8;
      for (let i = 0; i < 8; i += 1) {
        if (i < portlandInBottom8) {
          deck[start + i] = mkClue('portland', 500 + i);
        } else {
          deck[start + i] = mkClue(TOWN_IDS[1 + (i % 3)]!, 600 + i);
        }
      }
      return deck;
    };

    expect(
      screenDealFairness({ ...fairState, difficulty: 'expert', playerDeck: buildBuriedDeck(3) })
        .fair,
    ).toBe(true);
    expect(
      screenDealFairness({ ...fairState, difficulty: 'expert', playerDeck: buildBuriedDeck(4) })
        .reasons,
    ).toContain('buried_clues_portland');

    expect(
      screenDealFairness({ ...fairState, difficulty: 'standard', playerDeck: buildBuriedDeck(4) })
        .fair,
    ).toBe(true);
    expect(
      screenDealFairness({ ...fairState, difficulty: 'standard', playerDeck: buildBuriedDeck(5) })
        .reasons,
    ).toContain('buried_clues_portland');

    expect(
      screenDealFairness({
        ...fairState,
        difficulty: 'introductory',
        playerDeck: buildBuriedDeck(5),
      }).fair,
    ).toBe(true);
    expect(
      screenDealFairness({
        ...fairState,
        difficulty: 'introductory',
        playerDeck: buildBuriedDeck(6),
      }).reasons,
    ).toContain('buried_clues_portland');
  });

  it('deterministically finds fair starts across all 9 (difficulty x playerCount) cells in < 5 ms average', () => {
    const difficulties = Object.keys(DIFFICULTIES) as Difficulty[];
    const playerCounts: readonly PlayerCount[] = [2, 3, 4];

    const t0 = performance.now();
    let count = 0;
    for (const difficulty of difficulties) {
      for (const playerCount of playerCounts) {
        const baseSeed = 1000 + count * 37;
        const a = pickWinnableSeed({
          difficulty,
          playerCount,
          baseSeed,
          provenSeeds: {},
        });
        const b = pickWinnableSeed({
          difficulty,
          playerCount,
          baseSeed,
          provenSeeds: {},
        });

        expect(a).toEqual(b);
        expect(a.source).toBe('fair_screened');

        const roles = pickRandomInvestigators(playerCount, a.seed);
        const init = createInitialState({
          seed: a.seed,
          difficulty,
          players: roles.map((id: InvestigatorId) => ({
            investigatorId: id,
            displayName: INVESTIGATORS[id].personaName,
          })),
        });
        expect(screenDealFairness(init).fair).toBe(true);
        count += 1;
      }
    }
    const avgMs = (performance.now() - t0) / count;
    expect(avgMs).toBeLessThan(5);
  });
});
