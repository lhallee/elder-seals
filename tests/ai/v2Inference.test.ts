/**
 * Comprehensive verification for V2 Browser AI Inference:
 * - Pure-TS `CPUStudentV2` and `LoopedCPUStudentV2` decoding, numerical accuracy,
 *   exact 0.0 illegal probability, and fast CPU latency.
 * - Opt-in lazy WebGPU `Flagship-L` (`src/ai/flagshipWebGpu.ts`): capability
 *   detection, exact 20-tensor ONNX feed contract, masked softmax, and graceful
 *   fallback on unsupported browser / missing ONNX / SPA HTML 200.
 * - Unified V2 -> V1 -> Heuristic fallback and opt-in WebGPU tiering (`src/ai/coachInference.ts`).
 */

import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ADJ_MATRIX,
  clearAllCoachCaches,
  encodeFloat32ToFloat16,
  featurizePublicV2,
  forwardCpuStudentV2,
  loadCpuStudentV2FromBuffers,
  loadPreferredCoachModel,
  LOC_TOWN,
  PUBLIC_OBS_KEYS_V2,
  scoreLegalActionsUnified,
  scoreLegalActionsUnifiedAsync,
  selectBotActionUnifiedAsync,
  type CpuStudentV2Arch,
  type CpuStudentV2Config,
  type CpuStudentV2Manifest,
  type CpuStudentV2TensorEntry,
  type OrtTensorLike,
  type OrtWebRuntimeLike,
  type PublicObsV2,
} from '../../src/ai';
import {
  buildFlagshipOnnxFeeds,
  detectWebGpuAvailability,
  forwardFlagshipWebGpu,
  loadFlagshipWebGpuModel,
} from '../../src/ai/flagshipWebGpu';
import { applyAction, createGame, getLegalActions } from '../../src/engine';
import type { GameState, ResolutionEvent } from '../../src/engine/types';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../..');
const PUBLIC_AI_DIR = join(REPO_ROOT, 'public', 'ai');

function readBinaryFile(filePath: string): Uint8Array {
  return (readFileSync as unknown as (p: string) => Uint8Array)(filePath);
}

// ---------------------------------------------------------------------------
// Synthetic V2 Artifact Builder (Exact Match to rl/export/export_v2_web.py)
// ---------------------------------------------------------------------------

const PROD_V2_CONFIG: CpuStudentV2Config = {
  num_card_types: 18,
  num_locations: 25,
  num_towns: 5,
  num_roles: 8,
  num_old_ones: 13,
  num_relics: 13,
  num_wave_depths: 6,
  num_summon_ranks: 25,
  num_relic_statuses: 8,
  num_difficulties: 3,
  num_player_counts: 3,
  num_phases: 16,
  num_action_types: 28,
  num_rel_players: 5,
  num_dread_segs: 5,
  max_pdisc_len: 60,
  loc_dense_dim: 16,
  inv_dense_dim: 20,
  oo_dense_dim: 3,
  relic_dense_dim: 3,
  hand_dense_dim: 4,
  global_dense_dim: 44,
  act_dense_dim: 20,
  d_ent: 24,
  d_attr: 12,
  d_hand: 48,
  d_disc: 48,
  num_disc_queries: 4,
  d_graph: 64,
  d_inv_tok: 48,
  d_oo_tok: 24,
  d_relic_tok: 24,
  d_folio_tok: 24,
  d_model: 320,
  d_ff: 640,
  num_res_blocks: 4,
  d_action_hidden: 256,
  d_pointer: 128,
  d_value_hidden: 160,
  layer_norm_eps: 1e-5,
  num_loops: 4,
};

function makeDeterministicRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const u = ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
    return (u - 0.5) * 0.14;
  };
}

function buildMaineGraphMatrices(): { aNorm: number[][]; townPool: number[][] } {
  const aHat: number[][] = Array.from({ length: 24 }, (_, r) =>
    Array.from({ length: 24 }, (_, c) => (r === c ? 1 : ADJ_MATRIX[r * 24 + c]!)),
  );
  const invSqrt = aHat.map((row) => 1 / Math.sqrt(Math.max(1e-6, row.reduce((a, b) => a + b, 0))));
  const aNorm = aHat.map((row, r) =>
    row.map((val, c) => Number((invSqrt[r]! * val * invSqrt[c]!).toFixed(6))),
  );
  const townPool: number[][] = Array.from({ length: 4 }, () => Array.from({ length: 24 }, () => 0));
  for (let loc = 0; loc < 24; loc += 1) {
    const t = LOC_TOWN[loc]!;
    townPool[t]![loc] = Number((1 / 6).toFixed(6));
  }
  return { aNorm, townPool };
}

function buildSyntheticV2Artifact(
  arch: CpuStudentV2Arch,
  cfg: CpuStudentV2Config = PROD_V2_CONFIG,
  seed = 1926,
): { manifest: CpuStudentV2Manifest; buffer: ArrayBuffer } {
  const rand = makeDeterministicRand(seed);
  const de = cfg.d_ent;
  const da = cfg.d_attr;
  const handInDim = de + da + cfg.hand_dense_dim;
  const discInDim = de + 2 * da;
  const locInDim = de + 4 * da + cfg.loc_dense_dim;
  const invInDim = 3 * de + 2 * da + cfg.inv_dense_dim + cfg.d_hand;
  const ooInDim = da + de + cfg.oo_dense_dim;
  const relicInDim = de + da + cfg.relic_dense_dim;
  const folioInDim = de + da + 1;
  const stateFlatDim =
    (4 * da + cfg.global_dense_dim) +
    6 * cfg.d_graph +
    4 * cfg.d_inv_tok +
    7 * cfg.d_oo_tok +
    12 * cfg.d_relic_tok +
    4 * cfg.d_folio_tok +
    cfg.num_disc_queries * cfg.d_disc;
  const actInDim =
    2 * cfg.d_graph +
    cfg.d_inv_tok +
    cfg.d_relic_tok +
    cfg.d_oo_tok +
    6 * de +
    2 * da +
    cfg.act_dense_dim;

  type Spec = { name: string; shape: number[]; initOne?: boolean };
  const rawSpecs: Spec[] = [
    { name: 'card_emb.weight', shape: [cfg.num_card_types, de] },
    { name: 'loc_emb.weight', shape: [cfg.num_locations, de] },
    { name: 'town_emb.weight', shape: [cfg.num_towns, da] },
    { name: 'role_emb.weight', shape: [cfg.num_roles, de] },
    { name: 'oo_emb.weight', shape: [cfg.num_old_ones, de] },
    { name: 'relic_emb.weight', shape: [cfg.num_relics, de] },
    { name: 'wave_emb.weight', shape: [cfg.num_wave_depths, da] },
    { name: 'sdisc_rank_emb.weight', shape: [cfg.num_summon_ranks, da] },
    { name: 'rev_step_emb.weight', shape: [2, da] },
    { name: 'relic_status_emb.weight', shape: [cfg.num_relic_statuses, da] },
    { name: 'oo_slot_emb.weight', shape: [7, da] },
    { name: 'folio_slot_emb.weight', shape: [4, da] },
    { name: 'rel_player_emb.weight', shape: [cfg.num_rel_players, da] },
    { name: 'diff_emb.weight', shape: [cfg.num_difficulties, da] },
    { name: 'pcount_emb.weight', shape: [cfg.num_player_counts, da] },
    { name: 'phase_emb.weight', shape: [cfg.num_phases, da] },
    { name: 'action_type_emb.weight', shape: [cfg.num_action_types, de] },
    { name: 'pdisc_pos_emb.weight', shape: [cfg.max_pdisc_len, da] },
    { name: 'dread_seg_emb.weight', shape: [cfg.num_dread_segs, da] },
    { name: 'hand_fc.weight', shape: [cfg.d_hand, handInDim] },
    { name: 'hand_fc.bias', shape: [cfg.d_hand] },
    { name: 'hand_norm.weight', shape: [cfg.d_hand], initOne: true },
    { name: 'hand_norm.bias', shape: [cfg.d_hand] },
    { name: 'hand_gate.weight', shape: [1, cfg.d_hand] },
    { name: 'hand_gate.bias', shape: [1] },
    { name: 'disc_in.weight', shape: [cfg.d_disc, discInDim] },
    { name: 'disc_in.bias', shape: [cfg.d_disc] },
    { name: 'disc_conv1.weight', shape: [cfg.d_disc, cfg.d_disc, 3] },
    { name: 'disc_conv1.bias', shape: [cfg.d_disc] },
    { name: 'disc_norm1.weight', shape: [cfg.d_disc], initOne: true },
    { name: 'disc_norm1.bias', shape: [cfg.d_disc] },
    { name: 'disc_conv2.weight', shape: [cfg.d_disc, cfg.d_disc, 3] },
    { name: 'disc_conv2.bias', shape: [cfg.d_disc] },
    { name: 'disc_norm2.weight', shape: [cfg.d_disc], initOne: true },
    { name: 'disc_norm2.bias', shape: [cfg.d_disc] },
    { name: 'disc_queries', shape: [cfg.num_disc_queries, cfg.d_disc] },
    { name: 'loc_in.weight', shape: [cfg.d_graph, locInDim] },
    { name: 'loc_in.bias', shape: [cfg.d_graph] },
    { name: 'loc_in_norm.weight', shape: [cfg.d_graph], initOne: true },
    { name: 'loc_in_norm.bias', shape: [cfg.d_graph] },
    { name: 'gcn1.self_proj.weight', shape: [cfg.d_graph, cfg.d_graph] },
    { name: 'gcn1.self_proj.bias', shape: [cfg.d_graph] },
    { name: 'gcn1.neigh_proj.weight', shape: [cfg.d_graph, cfg.d_graph] },
    { name: 'gcn1.norm.weight', shape: [cfg.d_graph], initOne: true },
    { name: 'gcn1.norm.bias', shape: [cfg.d_graph] },
    { name: 'gcn2.self_proj.weight', shape: [cfg.d_graph, cfg.d_graph] },
    { name: 'gcn2.self_proj.bias', shape: [cfg.d_graph] },
    { name: 'gcn2.neigh_proj.weight', shape: [cfg.d_graph, cfg.d_graph] },
    { name: 'gcn2.norm.weight', shape: [cfg.d_graph], initOne: true },
    { name: 'gcn2.norm.bias', shape: [cfg.d_graph] },
    { name: 'inv_proj.weight', shape: [cfg.d_inv_tok, invInDim] },
    { name: 'inv_proj.bias', shape: [cfg.d_inv_tok] },
    { name: 'oo_proj.weight', shape: [cfg.d_oo_tok, ooInDim] },
    { name: 'oo_proj.bias', shape: [cfg.d_oo_tok] },
    { name: 'relic_proj.weight', shape: [cfg.d_relic_tok, relicInDim] },
    { name: 'relic_proj.bias', shape: [cfg.d_relic_tok] },
    { name: 'folio_proj.weight', shape: [cfg.d_folio_tok, folioInDim] },
    { name: 'folio_proj.bias', shape: [cfg.d_folio_tok] },
    { name: 'state_in_proj.weight', shape: [cfg.d_model, stateFlatDim] },
    { name: 'state_in_proj.bias', shape: [cfg.d_model] },
    { name: 'state_in_norm.weight', shape: [cfg.d_model], initOne: true },
    { name: 'state_in_norm.bias', shape: [cfg.d_model] },
    { name: 'state_out_norm.weight', shape: [cfg.d_model], initOne: true },
    { name: 'state_out_norm.bias', shape: [cfg.d_model] },
    { name: 'val_fc1.weight', shape: [cfg.d_value_hidden, cfg.d_model] },
    { name: 'val_fc1.bias', shape: [cfg.d_value_hidden] },
    { name: 'val_out.weight', shape: [1, cfg.d_value_hidden] },
    { name: 'val_out.bias', shape: [1] },
    { name: 'win_prob_out.weight', shape: [1, cfg.d_value_hidden] },
    { name: 'win_prob_out.bias', shape: [1] },
    { name: 'act_fc1.weight', shape: [cfg.d_action_hidden, actInDim] },
    { name: 'act_fc1.bias', shape: [cfg.d_action_hidden] },
    { name: 'act_norm.weight', shape: [cfg.d_action_hidden], initOne: true },
    { name: 'act_norm.bias', shape: [cfg.d_action_hidden] },
    { name: 'act_fc2.weight', shape: [cfg.d_pointer, cfg.d_action_hidden] },
    { name: 'act_fc2.bias', shape: [cfg.d_pointer] },
    { name: 'pointer_query.weight', shape: [cfg.d_pointer, cfg.d_model] },
    { name: 'pointer_query.bias', shape: [cfg.d_pointer] },
  ];

  if (arch === 'looped_student') {
    rawSpecs.push(
      { name: 'step_emb.weight', shape: [cfg.num_loops, cfg.d_model] },
      { name: 'loop_block.norm.weight', shape: [cfg.d_model], initOne: true },
      { name: 'loop_block.norm.bias', shape: [cfg.d_model] },
      { name: 'loop_block.fc1.weight', shape: [cfg.d_ff, cfg.d_model] },
      { name: 'loop_block.fc1.bias', shape: [cfg.d_ff] },
      { name: 'loop_block.fc2.weight', shape: [cfg.d_model, cfg.d_ff] },
      { name: 'loop_block.fc2.bias', shape: [cfg.d_model] },
    );
  } else {
    for (let b = 0; b < cfg.num_res_blocks; b += 1) {
      rawSpecs.push(
        { name: `res_blocks.${b}.norm.weight`, shape: [cfg.d_model], initOne: true },
        { name: `res_blocks.${b}.norm.bias`, shape: [cfg.d_model] },
        { name: `res_blocks.${b}.fc1.weight`, shape: [cfg.d_ff, cfg.d_model] },
        { name: `res_blocks.${b}.fc1.bias`, shape: [cfg.d_ff] },
        { name: `res_blocks.${b}.fc2.weight`, shape: [cfg.d_model, cfg.d_ff] },
        { name: `res_blocks.${b}.fc2.bias`, shape: [cfg.d_model] },
      );
    }
  }

  // Mirror export_v2_web.py:_should_use_fp32_v2 packing order (all FP32 first, then FP16)
  const fp32Specs: (Spec & { dtype: 'float32' })[] = [];
  const fp16Specs: (Spec & { dtype: 'float16' })[] = [];
  for (const sp of rawSpecs) {
    const numel = sp.shape.reduce((a, b) => a * b, 1);
    const keepFp32 =
      sp.shape.length <= 1 ||
      numel < 4096 ||
      sp.name.startsWith('val_out.') ||
      sp.name.startsWith('win_prob_out.') ||
      sp.name.startsWith('hand_gate.') ||
      sp.name.startsWith('disc_queries') ||
      sp.name.startsWith('pointer_query.') ||
      sp.name.startsWith('act_fc2.');
    if (keepFp32) {
      fp32Specs.push({ ...sp, dtype: 'float32' });
    } else {
      fp16Specs.push({ ...sp, dtype: 'float16' });
    }
  }

  const ordered = [...fp32Specs, ...fp16Specs];
  const entries: CpuStudentV2TensorEntry[] = [];
  const chunks: Uint8Array[] = [];
  let offset = 0;
  let totalParams = 0;

  for (const sp of ordered) {
    const numel = sp.shape.reduce((a, b) => a * b, 1);
    const vals = new Float32Array(numel);
    for (let i = 0; i < numel; i += 1) {
      vals[i] = sp.initOne ? 1.0 : rand();
    }
    let bytes: Uint8Array;
    if (sp.dtype === 'float32') {
      const buf = new ArrayBuffer(numel * 4);
      const dv = new DataView(buf);
      for (let i = 0; i < numel; i += 1) {
        dv.setFloat32(i * 4, vals[i]!, true);
      }
      bytes = new Uint8Array(buf);
    } else {
      const encoded = encodeFloat32ToFloat16(vals);
      const buf = new ArrayBuffer(numel * 2);
      const dv = new DataView(buf);
      for (let i = 0; i < numel; i += 1) {
        dv.setUint16(i * 2, encoded[i]!, true);
      }
      bytes = new Uint8Array(buf);
    }
    entries.push({
      name: sp.name,
      shape: sp.shape,
      dtype: sp.dtype,
      byte_offset: offset,
      num_elements: numel,
      num_bytes: bytes.byteLength,
    });
    chunks.push(bytes);
    offset += bytes.byteLength;
    totalParams += numel;
  }

  const out = new Uint8Array(offset);
  let pos = 0;
  for (const ch of chunks) {
    out.set(ch, pos);
    pos += ch.byteLength;
  }

  const { aNorm, townPool } = buildMaineGraphMatrices();
  const manifest: CpuStudentV2Manifest = {
    format_version: 2,
    student_arch: arch,
    precision: 'fp16',
    endianness: 'little',
    weights_file: 'coach_weights_v2.bin',
    total_bytes: offset,
    total_params: totalParams,
    model_config: cfg,
    graph: {
      a_norm_24x24: aNorm,
      town_pool_4x24: townPool,
    },
    tensors: entries,
  };
  return { manifest, buffer: out.buffer };
}

function playMidGameState(seed: number): { state: GameState; events: ResolutionEvent[] } {
  const created = createGame({
    seed,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Detective' },
      { investigatorId: 'slayer', displayName: 'Harpooner' },
      { investigatorId: 'esotericist', displayName: 'Keeper' },
    ],
  });
  let state = created.state;
  const events: ResolutionEvent[] = [...created.events];
  for (let step = 0; step < 12; step += 1) {
    if (state.outcome.status !== 'ongoing') break;
    const legal = getLegalActions(state);
    if (legal.length === 0) break;
    const pick = legal[step % legal.length]!;
    const res = applyAction(state, pick.action);
    state = res.state;
    events.push(...res.events);
  }
  return { state, events };
}

function buildMockOrtRuntime(runCapture?: {
  lastFeeds: Record<string, OrtTensorLike> | null;
  lastProviders: readonly string[] | undefined;
}): OrtWebRuntimeLike {
  class FakeTensor implements OrtTensorLike {
    readonly type: string;
    readonly data: Float32Array | Int32Array | Uint8Array;
    readonly dims: readonly number[];
    constructor(type: 'float32' | 'int32' | 'bool', data: Float32Array | Int32Array | Uint8Array, dims: readonly number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  return {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(_buf, opts) {
        if (runCapture) {
          runCapture.lastProviders = opts?.executionProviders;
        }
        return {
          async run(feeds) {
            if (runCapture) {
              runCapture.lastFeeds = feeds;
            }
            const mask = feeds.legal_mask!;
            const k = mask.dims?.[1] ?? mask.data.length;
            const logits = new Float32Array(k);
            // Put an intentionally HUGE logit on any illegal slot to verify post-masking zeros it!
            for (let i = 0; i < k; i += 1) {
              logits[i] = mask.data[i] === 0 ? 999.0 : (i === 0 ? 2.5 : -0.25 * i);
            }
            return {
              logits: new FakeTensor('float32', logits, [1, k]),
              value: new FakeTensor('float32', Float32Array.of(0.42), [1]),
              win_prob: new FakeTensor('float32', Float32Array.of(0.73), [1]),
            };
          },
          release: vi.fn(),
        };
      },
    },
  };
}

function makeResponse(body: ArrayBuffer | string, status = 200, contentType = 'application/octet-stream'): Response {
  const headers = new Headers({ 'content-type': contentType });
  if (typeof body === 'string') {
    return new Response(body, { status, headers });
  }
  return new Response(body, { status, headers });
}

describe('V2 Browser AI Inference (CPUStudentV2, LoopedCPUStudentV2, Opt-In WebGPU & V1 Fallback)', () => {
  afterEach(async () => {
    await clearAllCoachCaches();
    vi.restoreAllMocks();
  });

  it('decodes and runs BOTH CPUStudentV2 and LoopedCPUStudentV2 with exact 0.0 illegal probability and fast latency', () => {
    const { state, events } = playMidGameState(1926);
    const legal = getLegalActions(state);
    expect(legal.length).toBeGreaterThan(2);
    const baseObs = featurizePublicV2(state, legal, events);

    // Append 3 padded illegal slots to prove strict 0.0 illegal probability
    const kOrig = baseObs.legal_mask.length;
    const kPad = kOrig + 3;
    const paddedActCat = new Int32Array(kPad * 8);
    paddedActCat.set(baseObs.act_cat);
    const paddedActDense = new Float32Array(kPad * 20);
    paddedActDense.set(baseObs.act_dense);
    const paddedMask = new Uint8Array(kPad);
    paddedMask.set(baseObs.legal_mask);
    const paddedObs: PublicObsV2 = {
      ...baseObs,
      act_cat: paddedActCat,
      act_dense: paddedActDense,
      legal_mask: paddedMask,
    };

    for (const arch of ['cpu_student', 'looped_student'] as const) {
      const { manifest, buffer } = buildSyntheticV2Artifact(arch, PROD_V2_CONFIG, arch === 'cpu_student' ? 42 : 43);
      const model = loadCpuStudentV2FromBuffers(manifest, buffer);
      expect(model.arch).toBe(arch);

      const raw = forwardCpuStudentV2(model, paddedObs);
      expect(raw.logits.length).toBe(kPad);
      expect(raw.probs.length).toBe(kPad);
      expect(Number.isFinite(raw.value)).toBe(true);
      expect(raw.winProb).toBeGreaterThanOrEqual(0);
      expect(raw.winProb).toBeLessThanOrEqual(1);

      let legalProbSum = 0;
      for (let k = 0; k < kOrig; k += 1) {
        expect(Number.isFinite(raw.probs[k]!)).toBe(true);
        legalProbSum += raw.probs[k]!;
      }
      expect(Math.abs(legalProbSum - 1.0)).toBeLessThan(1e-5);

      // Exact 0.0 probability on all masked/illegal slots
      for (let k = kOrig; k < kPad; k += 1) {
        expect(raw.probs[k]).toBe(0);
        expect(raw.logits[k]!).toBeLessThanOrEqual(-1e8);
      }

      // Deterministic repeatability & latency check
      const rawRepeat = forwardCpuStudentV2(model, paddedObs);
      for (let k = 0; k < kPad; k += 1) {
        expect(rawRepeat.probs[k]).toBe(raw.probs[k]);
      }

      // Warmup + single-state timing
      for (let w = 0; w < 5; w += 1) {
        forwardCpuStudentV2(model, baseObs);
      }
      const samples: number[] = [];
      for (let i = 0; i < 25; i += 1) {
        const t0 = performance.now();
        forwardCpuStudentV2(model, baseObs);
        samples.push(performance.now() - t0);
      }
      samples.sort((a, b) => a - b);
      const p50 = samples[Math.floor(samples.length * 0.5)]!;
      // Fast CPU inference (standalone ~2.9 ms p50; generous bound resists multi-worker test contention)
      expect(p50).toBeLessThan(20);
    }
  });

  it('handles zero legal actions cleanly without NaN or crashes', () => {
    const { state, events } = playMidGameState(1928);
    const emptyObs = featurizePublicV2(state, [], events);
    const { manifest, buffer } = buildSyntheticV2Artifact('cpu_student', PROD_V2_CONFIG, 99);
    const model = loadCpuStudentV2FromBuffers(manifest, buffer);

    const raw = forwardCpuStudentV2(model, emptyObs);
    expect(Number.isFinite(raw.value)).toBe(true);
    expect(raw.winProb).toBeGreaterThanOrEqual(0);
    expect(raw.winProb).toBeLessThanOrEqual(1);
    for (let k = 0; k < raw.probs.length; k += 1) {
      expect(raw.probs[k]).toBe(0);
    }

    const scored = scoreLegalActionsUnified(state, events, [], { kind: 'v2_cpu', model });
    expect(scored.backend).toBe('v2_cpu');
    expect(scored.ranked).toEqual([]);
  });

  it('verifies opt-in WebGPU Flagship detection, 20-tensor ONNX feed contract, masked softmax, and graceful unavailability', async () => {
    // 1. Missing navigator.gpu -> unavailable with 0 fetches
    const noGpu = await detectWebGpuAvailability(null);
    expect(noGpu.available).toBe(false);

    const zeroFetchSpy = vi.fn<typeof fetch>();
    const unavailRes = await loadFlagshipWebGpuModel({
      navigatorGpu: null,
      fetchFn: zeroFetchSpy,
    });
    expect(unavailRes.ok).toBe(false);
    if (!unavailRes.ok) {
      expect(unavailRes.status).toBe('webgpu_unavailable');
    }
    expect(zeroFetchSpy).not.toHaveBeenCalled();

    // 2. Null adapter -> unavailable
    const nullAdapterRes = await detectWebGpuAvailability({
      requestAdapter: async () => null,
    });
    expect(nullAdapterRes.available).toBe(false);

    // 3. SPA HTML 200 for missing .onnx -> unavailable cleanly
    const htmlRes = await loadFlagshipWebGpuModel({
      baseUrl: '/ai',
      navigatorGpu: { requestAdapter: async () => ({ name: 'mock-gpu' }) },
      fetchFn: async () => makeResponse('<!doctype html><html></html>', 200, 'text/html'),
    });
    expect(htmlRes.ok).toBe(false);

    // 4. Valid adapter + ONNX binary + mock ORT WebGPU runtime -> runs exact 20 feeds & masks illegal slots
    const capture = {
      lastFeeds: null as Record<string, OrtTensorLike> | null,
      lastProviders: undefined as readonly string[] | undefined,
    };
    const fakeOnnxBytes = new Uint8Array(128).buffer;
    const loadedRes = await loadFlagshipWebGpuModel({
      baseUrl: '/ai',
      navigatorGpu: { requestAdapter: async () => ({ name: 'mock-gpu' }) },
      fetchFn: async () => makeResponse(fakeOnnxBytes, 200, 'application/octet-stream'),
      ortLoader: async () => buildMockOrtRuntime(capture),
    });
    expect(loadedRes.ok).toBe(true);
    if (!loadedRes.ok) return;
    expect(capture.lastProviders).toEqual(['webgpu']);

    const { state, events } = playMidGameState(1930);
    const legal = getLegalActions(state);
    const obs = featurizePublicV2(state, legal, events);
    // Add 2 illegal slots to test strict masking over the 999.0 illegal logit returned by mock ORT
    const kOrig = obs.legal_mask.length;
    const kPad = kOrig + 2;
    const paddedMask = new Uint8Array(kPad);
    paddedMask.set(obs.legal_mask);
    const paddedCat = new Int32Array(kPad * 8);
    paddedCat.set(obs.act_cat);
    const paddedDense = new Float32Array(kPad * 20);
    paddedDense.set(obs.act_dense);
    const paddedObs: PublicObsV2 = {
      ...obs,
      act_cat: paddedCat,
      act_dense: paddedDense,
      legal_mask: paddedMask,
    };

    const { feeds } = buildFlagshipOnnxFeeds(loadedRes.model.ort, paddedObs);
    expect(Object.keys(feeds).sort()).toEqual([...PUBLIC_OBS_KEYS_V2].sort());
    expect(feeds.loc_cat?.type).toBe('int32');
    expect(feeds.loc_dense?.type).toBe('float32');
    expect(feeds.legal_mask?.type).toBe('bool');
    expect(feeds.act_cat?.dims).toEqual([1, kPad, 8]);

    const fwd = await forwardFlagshipWebGpu(loadedRes.model, paddedObs);
    expect(fwd.winProb).toBeCloseTo(0.73, 5);
    expect(fwd.value).toBeCloseTo(0.42, 5);
    expect(fwd.probs[kOrig]).toBe(0);
    expect(fwd.probs[kOrig + 1]).toBe(0);
    expect(fwd.logits[kOrig]!).toBeLessThanOrEqual(-1e8);
    let probSum = 0;
    for (let k = 0; k < kOrig; k += 1) probSum += fwd.probs[k]!;
    expect(Math.abs(probSum - 1.0)).toBeLessThan(1e-5);
  });

  it('prefers V2 CPU weights when present, cleanly falls back to real V1 public/ai/ weights when V2 is absent, and upgrades/falls back cleanly on WebGPU opt-in', async () => {
    const { state, events } = playMidGameState(1932);
    const legal = getLegalActions(state);
    const v2 = buildSyntheticV2Artifact('cpu_student', PROD_V2_CONFIG, 77);
    const v1ManifestText = readFileSync(join(PUBLIC_AI_DIR, 'coach_manifest.json'), 'utf8');
    const v1WeightsBytes = readBinaryFile(join(PUBLIC_AI_DIR, 'coach_weights.bin'));
    const v1WeightsAb = new ArrayBuffer(v1WeightsBytes.byteLength);
    new Uint8Array(v1WeightsAb).set(v1WeightsBytes);

    // Case A: V2 absent (404 / SPA HTML) -> seamlessly falls back to REAL deployed V1 weights!
    const v1OnlyFetch = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.endsWith('coach_manifest_v2.json') || url.endsWith('coach_weights_v2.json')) {
        return makeResponse('<!doctype html><html></html>', 200, 'text/html');
      }
      if (url.endsWith('coach_manifest.json')) {
        return makeResponse(v1ManifestText, 200, 'application/json');
      }
      if (url.endsWith('coach_weights.bin')) {
        return makeResponse(v1WeightsAb, 200, 'application/octet-stream');
      }
      return makeResponse('Not Found', 404, 'text/plain');
    });

    const v1Res = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'cpu',
      fetchFn: v1OnlyFetch,
    });
    expect(v1Res.backend).toBe('v1_cpu');
    expect(v1Res.engineStatus).toBe('cpu');
    expect(v1Res.fallbackNotice).toBeNull();
    expect(v1Res.model?.kind).toBe('v1_cpu');
    // Must NEVER touch .onnx in default 'cpu' mode
    expect(v1OnlyFetch.mock.calls.some((c) => String(c[0]).includes('.onnx'))).toBe(false);

    const v1Scored = scoreLegalActionsUnified(state, events, legal, v1Res.model);
    expect(v1Scored.backend).toBe('v1_cpu');
    expect(v1Scored.source).toBe('neural');
    expect(v1Scored.ranked.length).toBe(legal.length);

    // Case B: V2 present under `coach_weights_v2.json` fallback filename -> prefers V2 CPU!
    await clearAllCoachCaches();
    const v2Fetch = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.endsWith('coach_manifest_v2.json')) {
        return makeResponse('Not Found', 404, 'text/plain');
      }
      if (url.endsWith('coach_weights_v2.json')) {
        return makeResponse(JSON.stringify(v2.manifest), 200, 'application/json');
      }
      if (url.endsWith('coach_weights_v2.bin')) {
        return makeResponse(v2.buffer, 200, 'application/octet-stream');
      }
      if (url.endsWith('flagship_v2_webgpu.onnx')) {
        return makeResponse(new Uint8Array(128).buffer, 200, 'application/octet-stream');
      }
      return makeResponse('Not Found', 404, 'text/plain');
    });

    const v2CpuRes = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'cpu',
      fetchFn: v2Fetch,
    });
    expect(v2CpuRes.backend).toBe('v2_cpu');
    expect(v2CpuRes.engineStatus).toBe('cpu');
    expect(v2CpuRes.fallbackNotice).toBeNull();

    const v2Scored = scoreLegalActionsUnified(state, events, legal, v2CpuRes.model);
    expect(v2Scored.backend).toBe('v2_cpu');
    expect(v2Scored.source).toBe('neural');
    expect(v2Scored.ranked.length).toBe(legal.length);
    expect(v2Scored.ranked[0]?.reason.length).toBeGreaterThan(0);

    // Case C: Opt-in WebGPU when navigator.gpu unavailable -> falls back cleanly to V2 CPU + notice
    const webGpuFallbackRes = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'webgpu',
      fetchFn: v2Fetch,
      webGpuOptions: { navigatorGpu: null },
    });
    expect(webGpuFallbackRes.backend).toBe('v2_cpu');
    expect(webGpuFallbackRes.engineStatus).toBe('webgpu_unavailable');
    expect(webGpuFallbackRes.fallbackNotice).toMatch(/Fast CPU Coach/i);

    // Case D: Opt-in WebGPU when available -> uses V2 WebGPU async AND keeps V2 CPU sync fallback!
    const webGpuRes = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'webgpu',
      fetchFn: v2Fetch,
      webGpuOptions: {
        navigatorGpu: { requestAdapter: async () => ({ name: 'mock-gpu' }) },
        ortLoader: async () => buildMockOrtRuntime(),
      },
    });
    expect(webGpuRes.backend).toBe('v2_webgpu');
    expect(webGpuRes.engineStatus).toBe('webgpu');
    expect(webGpuRes.fallbackNotice).toBeNull();

    const asyncScored = await scoreLegalActionsUnifiedAsync(state, events, legal, webGpuRes.model);
    expect(asyncScored.backend).toBe('v2_webgpu');
    expect(asyncScored.winProb).toBeCloseTo(0.73, 5);
    expect(asyncScored.ranked[0]?.action).toEqual(legal[0]!.action);

    const botPick = await selectBotActionUnifiedAsync(state, events, legal, webGpuRes.model);
    expect(botPick?.action).toEqual(legal[0]!.action);

    // Sync call on a WebGPU model seamlessly delegates to paired V2 CPU fallback
    const syncFallback = scoreLegalActionsUnified(state, events, legal, webGpuRes.model);
    expect(syncFallback.backend).toBe('v2_cpu');

    // Case E: Offline / no V2 and no V1 weights -> heuristic fallback
    await clearAllCoachCaches();
    const offlineRes = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'cpu',
      fetchFn: async () => makeResponse('Not Found', 404, 'text/plain'),
    });
    expect(offlineRes.model).toBeNull();
    expect(offlineRes.backend).toBe('heuristic');
    expect(offlineRes.engineStatus).toBe('cpu');
  });

  it('loads the real exported public/ai/coach_weights_v2.bin + coach_manifest_v2.json, verifies SHA-256, scores valid moves with 0.0 illegal probability in fast CPU latency', async () => {
    const manifestText = readFileSync(join(PUBLIC_AI_DIR, 'coach_manifest_v2.json'), 'utf8');
    const weightsBytes = readBinaryFile(join(PUBLIC_AI_DIR, 'coach_weights_v2.bin'));
    const weightsAb = new ArrayBuffer(weightsBytes.byteLength);
    new Uint8Array(weightsAb).set(weightsBytes);

    await clearAllCoachCaches();
    const realV2Fetch = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.endsWith('coach_manifest_v2.json')) {
        return makeResponse(manifestText, 200, 'application/json');
      }
      if (url.endsWith('coach_weights_v2.bin')) {
        return makeResponse(weightsAb, 200, 'application/octet-stream');
      }
      return makeResponse('Not Found', 404, 'text/plain');
    });

    const loaded = await loadPreferredCoachModel({
      baseUrl: '/ai',
      enginePreference: 'cpu',
      fetchFn: realV2Fetch,
    });
    expect(loaded.backend).toBe('v2_cpu');
    expect(loaded.engineStatus).toBe('cpu');
    expect(loaded.fallbackNotice).toBeNull();
    expect(loaded.model?.kind).toBe('v2_cpu');

    const { state, events } = playMidGameState(1932);
    const legal = getLegalActions(state);
    expect(legal.length).toBeGreaterThan(1);

    const warm = scoreLegalActionsUnified(state, events, legal, loaded.model);
    expect(warm.backend).toBe('v2_cpu');
    expect(warm.source).toBe('neural');
    expect(warm.winProb).toBeGreaterThan(0);
    expect(warm.winProb).toBeLessThan(1);
    expect(warm.ranked.length).toBe(legal.length);
    const probSum = warm.ranked.reduce((acc, r) => acc + r.prob, 0);
    expect(Math.abs(probSum - 1.0)).toBeLessThan(1e-4);

    const t0 = performance.now();
    for (let i = 0; i < 5; i += 1) {
      scoreLegalActionsUnified(state, events, legal, loaded.model);
    }
    const meanMs = (performance.now() - t0) / 5;
    expect(meanMs).toBeLessThan(50);
  });
});
