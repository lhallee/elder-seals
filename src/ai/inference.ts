/**
 * Zero-dependency pure-TypeScript Float32 inference engine for the trained
 * Elder Seals RL Policy (`ElderSealsResMLPPointerPolicy`), plus a domain-tuned
 * heuristic fallback scorer.
 *
 * Matches `rl/model/policy.py` and `rl/export/export_web_weights.py:NumpyPolicyInference`
 * 1:1 with < 1e-4 max probability drift and < 5 ms single-state latency on CPU/mobile.
 *
 * LAZY LOADING GUARANTEE:
 * Importing this module loads ZERO weights (0 KB network overhead) until
 * `loadCoachWeights()` is explicitly invoked.
 */

import {
  LOCATIONS,
  OLD_ONES,
  RELICS,
  TOWNS,
} from '../engine/catalog';
import { getLegalActions } from '../engine/actions';
import type {
  GameAction,
  GameState,
  LegalAction,
  ResolutionEvent,
} from '../engine/types';
import {
  ACTION_CAT_DIM,
  ACTION_DENSE_DIM,
  computePublicStatePotential,
  featurizeLegalActions,
  featurizeState,
  LOC_TO_IDX,
  STATE_CAT_DIM,
  STATE_DENSE_DIM,
} from './featurizer';

// ---------------------------------------------------------------------------
// Manifest & Loaded Model Types (Exact Match to export_web_weights.py)
// ---------------------------------------------------------------------------

export interface CoachPolicyConfig {
  readonly num_roles: number;
  readonly num_locations: number;
  readonly num_towns: number;
  readonly num_old_ones: number;
  readonly num_relics: number;
  readonly num_difficulties: number;
  readonly num_player_counts: number;
  readonly num_phases: number;
  readonly num_action_types: number;
  readonly num_rel_players: number;
  readonly state_cat_dim: number;
  readonly action_cat_dim: number;
  readonly state_dense_dim: number;
  readonly action_dense_dim: number;
  readonly player_block_offset: number;
  readonly player_block_stride: number;
  readonly player_relic_mask_local_offset: number;
  readonly player_relic_mask_len: number;
  readonly role_emb_dim: number;
  readonly loc_emb_dim: number;
  readonly town_emb_dim: number;
  readonly old_one_emb_dim: number;
  readonly relic_emb_dim: number;
  readonly meta_emb_dim: number;
  readonly phase_emb_dim: number;
  readonly action_type_emb_dim: number;
  readonly rel_player_emb_dim: number;
  readonly d_model: number;
  readonly d_ff: number;
  readonly num_res_blocks: number;
  readonly d_pointer: number;
  readonly d_value_hidden: number;
  readonly layer_norm_eps: number;
}

export interface ManifestTensorEntry {
  readonly name: string;
  readonly shape: readonly number[];
  readonly dtype: 'float16' | 'float32';
  readonly byte_offset: number;
  readonly byte_length: number;
}

export interface CoachModelManifest {
  readonly format_version: number;
  readonly architecture: string;
  readonly weights_file: string;
  readonly dtype: 'float16' | 'float32' | 'mixed_fp16_2d_fp32_1d';
  readonly endianness: 'little';
  readonly total_params: number;
  readonly binary_bytes: number;
  readonly sha256?: string;
  readonly masked_logit_fill?: number;
  readonly loc_to_town: readonly number[];
  readonly config: CoachPolicyConfig;
  readonly tensors: readonly ManifestTensorEntry[];
}

interface ResBlockWeights {
  readonly normW: Float32Array;
  readonly normB: Float32Array;
  readonly fc1W: Float32Array; // (d_ff, d_model)
  readonly fc1B: Float32Array; // (d_ff)
  readonly fc2W: Float32Array; // (d_model, d_ff)
  readonly fc2B: Float32Array; // (d_model)
}

interface ScratchBuffers {
  readonly stateIn: Float32Array;
  readonly h: Float32Array;
  readonly normBuf: Float32Array;
  readonly ffBuf: Float32Array;
  readonly hState: Float32Array;
  readonly vHidden: Float32Array;
  readonly scalar1: Float32Array;
  readonly stateQuery: Float32Array;
  readonly actionIn: Float32Array;
  readonly actionH: Float32Array;
  readonly actionNorm: Float32Array;
  readonly actionProjW: Float32Array;
  readonly roleExt: Int32Array;
}

export interface LoadedCoachModel {
  readonly manifest: CoachModelManifest;
  readonly config: CoachPolicyConfig;
  readonly locToTown: Int32Array;
  readonly pointerScale: number;
  readonly stateInputDim: number;
  readonly actionInputDim: number;
  readonly roleEmb: Float32Array;
  readonly locEmb: Float32Array;
  readonly townEmb: Float32Array;
  readonly oldOneEmb: Float32Array;
  readonly relicEmb: Float32Array;
  readonly diffEmb: Float32Array;
  readonly pcountEmb: Float32Array;
  readonly phaseEmb: Float32Array;
  readonly actionTypeEmb: Float32Array;
  readonly relPlayerEmb: Float32Array;
  readonly stateInW: Float32Array;
  readonly stateInB: Float32Array;
  readonly stateInNW: Float32Array;
  readonly stateInNB: Float32Array;
  readonly resBlocks: readonly ResBlockWeights[];
  readonly stateOutNW: Float32Array;
  readonly stateOutNB: Float32Array;
  readonly valueFc1W: Float32Array;
  readonly valueFc1B: Float32Array;
  readonly valueOutW: Float32Array;
  readonly valueOutB: Float32Array;
  readonly winProbW: Float32Array;
  readonly winProbB: Float32Array;
  readonly actionFc1W: Float32Array;
  readonly actionFc1B: Float32Array;
  readonly actionNW: Float32Array;
  readonly actionNB: Float32Array;
  readonly actionFc2W: Float32Array;
  readonly actionFc2B: Float32Array;
  readonly pointerQW: Float32Array;
  readonly pointerQB: Float32Array;
  readonly scratch: ScratchBuffers;
}

export interface ForwardRawResult {
  readonly logits: Float32Array;
  readonly probs: Float32Array;
  readonly value: number;
  readonly winProb: number;
}

export interface RankedActionScore {
  readonly action: GameAction;
  readonly legalAction: LegalAction;
  readonly label: string;
  readonly prob: number;
  readonly logit: number;
  readonly advantageDelta: number;
  readonly reason: string;
}

export interface CoachScoreResult {
  readonly source: 'neural' | 'heuristic';
  readonly winProb: number;
  readonly value: number;
  readonly ranked: readonly RankedActionScore[];
}

export interface LoadCoachWeightsOptions {
  readonly manifestFile?: string;
  readonly fetchFn?: typeof fetch;
}

// ---------------------------------------------------------------------------
// Exact IEEE 754 Float16 -> Float32 Lookup Table (Built Lazily Once)
// ---------------------------------------------------------------------------

let fp16Lut: Float32Array | null = null;

function getFp16Lut(): Float32Array {
  if (fp16Lut !== null) {
    return fp16Lut;
  }
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h += 1) {
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >>> 10) & 0x1f;
    const mant = h & 0x03ff;
    if (exp === 0) {
      lut[h] = mant === 0 ? (sign < 0 ? -0 : 0) : sign * 2 ** -14 * (mant / 1024);
    } else if (exp === 31) {
      lut[h] = mant === 0 ? sign * Infinity : Number.NaN;
    } else {
      lut[h] = sign * 2 ** (exp - 15) * (1 + mant / 1024);
    }
  }
  fp16Lut = lut;
  return lut;
}

export function decodeFloat16ToFloat32(
  buffer: ArrayBuffer,
  byteOffset: number,
  count: number,
): Float32Array {
  const lut = getFp16Lut();
  const view = new DataView(buffer, byteOffset, count * 2);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = lut[view.getUint16(i * 2, true)]!;
  }
  return out;
}

export function encodeFloat32ToFloat16(values: ArrayLike<number>): Uint16Array {
  const out = new Uint16Array(values.length);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < values.length; i += 1) {
    f32[0] = values[i]!;
    const x = u32[0]!;
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 127 + 15;
    const mant = x & 0x007fffff;
    if (exp <= 0) {
      if (exp < -10) {
        out[i] = sign;
      } else {
        const m = (mant | 0x00800000) >>> (14 - exp);
        out[i] = sign | m;
      }
    } else if (exp >= 31) {
      out[i] = sign | 0x7c00 | (mant !== 0 && ((x >>> 23) & 0xff) === 0xff ? 1 : 0);
    } else {
      const roundBit = (mant >>> 12) & 1;
      out[i] = sign | (exp << 10) | ((mant >>> 13) + roundBit);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Model Deserialization & Lazy Browser Fetch Cache
// ---------------------------------------------------------------------------

function requireTensor(
  tensors: ReadonlyMap<string, Float32Array>,
  name: string,
  expectedLength: number,
): Float32Array {
  const arr = tensors.get(name);
  if (!arr) {
    throw new Error(`Coach model manifest missing required tensor "${name}".`);
  }
  if (arr.length !== expectedLength) {
    throw new Error(
      `Tensor "${name}" length mismatch: expected ${String(expectedLength)}, got ${String(arr.length)}.`,
    );
  }
  return arr;
}

/**
 * Decode an exported JSON manifest + FP16 (or FP32) weight binary into a
 * ready-to-run `LoadedCoachModel` with pre-allocated scratch buffers.
 */
export function loadCoachModelFromBuffers(
  manifest: CoachModelManifest,
  weightsBuffer: ArrayBuffer,
): LoadedCoachModel {
  const cfg = manifest.config;
  if (cfg.state_cat_dim !== STATE_CAT_DIM || cfg.state_dense_dim !== STATE_DENSE_DIM) {
    throw new Error(
      `Incompatible state schema in manifest: expected (${String(STATE_CAT_DIM)}, ${String(STATE_DENSE_DIM)}), got (${String(cfg.state_cat_dim)}, ${String(cfg.state_dense_dim)}).`,
    );
  }
  if (cfg.action_cat_dim !== ACTION_CAT_DIM || cfg.action_dense_dim !== ACTION_DENSE_DIM) {
    throw new Error(
      `Incompatible action schema in manifest: expected (${String(ACTION_CAT_DIM)}, ${String(ACTION_DENSE_DIM)}), got (${String(cfg.action_cat_dim)}, ${String(cfg.action_dense_dim)}).`,
    );
  }

  const tensorMap = new Map<string, Float32Array>();
  for (const entry of manifest.tensors) {
    const numel = entry.shape.reduce((a, b) => a * b, 1);
    if (entry.dtype === 'float16') {
      if (entry.byte_offset + numel * 2 > weightsBuffer.byteLength) {
        throw new Error(`Tensor "${entry.name}" exceeds weight buffer size.`);
      }
      tensorMap.set(
        entry.name,
        decodeFloat16ToFloat32(weightsBuffer, entry.byte_offset, numel),
      );
    } else {
      if (entry.byte_offset + numel * 4 > weightsBuffer.byteLength) {
        throw new Error(`Tensor "${entry.name}" exceeds weight buffer size.`);
      }
      const view = new DataView(weightsBuffer, entry.byte_offset, numel * 4);
      const arr = new Float32Array(numel);
      for (let i = 0; i < numel; i += 1) {
        arr[i] = view.getFloat32(i * 4, true);
      }
      tensorMap.set(entry.name, arr);
    }
  }

  const stateInputDim =
    4 * cfg.role_emb_dim +
    4 * cfg.loc_emb_dim +
    4 * cfg.town_emb_dim +
    7 * cfg.old_one_emb_dim +
    4 * cfg.relic_emb_dim +
    2 * cfg.meta_emb_dim +
    cfg.phase_emb_dim +
    cfg.state_dense_dim;

  const actionInputDim =
    cfg.action_type_emb_dim +
    cfg.loc_emb_dim +
    cfg.town_emb_dim +
    cfg.rel_player_emb_dim +
    cfg.role_emb_dim +
    cfg.relic_emb_dim +
    cfg.old_one_emb_dim +
    cfg.loc_emb_dim +
    cfg.action_dense_dim;

  const resBlocks: ResBlockWeights[] = [];
  for (let i = 0; i < cfg.num_res_blocks; i += 1) {
    const p = `res_blocks.${String(i)}`;
    resBlocks.push({
      normW: requireTensor(tensorMap, `${p}.norm.weight`, cfg.d_model),
      normB: requireTensor(tensorMap, `${p}.norm.bias`, cfg.d_model),
      fc1W: requireTensor(tensorMap, `${p}.fc1.weight`, cfg.d_ff * cfg.d_model),
      fc1B: requireTensor(tensorMap, `${p}.fc1.bias`, cfg.d_ff),
      fc2W: requireTensor(tensorMap, `${p}.fc2.weight`, cfg.d_model * cfg.d_ff),
      fc2B: requireTensor(tensorMap, `${p}.fc2.bias`, cfg.d_model),
    });
  }

  const scratch: ScratchBuffers = {
    stateIn: new Float32Array(stateInputDim),
    h: new Float32Array(cfg.d_model),
    normBuf: new Float32Array(cfg.d_model),
    ffBuf: new Float32Array(cfg.d_ff),
    hState: new Float32Array(cfg.d_model),
    vHidden: new Float32Array(cfg.d_value_hidden),
    scalar1: new Float32Array(1),
    stateQuery: new Float32Array(cfg.d_pointer),
    actionIn: new Float32Array(actionInputDim),
    actionH: new Float32Array(cfg.d_model),
    actionNorm: new Float32Array(cfg.d_model),
    actionProjW: new Float32Array(cfg.d_model),
    roleExt: new Int32Array(5),
  };

  return {
    manifest,
    config: cfg,
    locToTown: Int32Array.from(manifest.loc_to_town),
    pointerScale: 1.0 / Math.sqrt(cfg.d_pointer),
    stateInputDim,
    actionInputDim,
    roleEmb: requireTensor(tensorMap, 'role_emb.weight', cfg.num_roles * cfg.role_emb_dim),
    locEmb: requireTensor(tensorMap, 'loc_emb.weight', cfg.num_locations * cfg.loc_emb_dim),
    townEmb: requireTensor(tensorMap, 'town_emb.weight', cfg.num_towns * cfg.town_emb_dim),
    oldOneEmb: requireTensor(
      tensorMap,
      'old_one_emb.weight',
      cfg.num_old_ones * cfg.old_one_emb_dim,
    ),
    relicEmb: requireTensor(
      tensorMap,
      'relic_emb.weight',
      cfg.num_relics * cfg.relic_emb_dim,
    ),
    diffEmb: requireTensor(
      tensorMap,
      'difficulty_emb.weight',
      cfg.num_difficulties * cfg.meta_emb_dim,
    ),
    pcountEmb: requireTensor(
      tensorMap,
      'player_count_emb.weight',
      cfg.num_player_counts * cfg.meta_emb_dim,
    ),
    phaseEmb: requireTensor(tensorMap, 'phase_emb.weight', cfg.num_phases * cfg.phase_emb_dim),
    actionTypeEmb: requireTensor(
      tensorMap,
      'action_type_emb.weight',
      cfg.num_action_types * cfg.action_type_emb_dim,
    ),
    relPlayerEmb: requireTensor(
      tensorMap,
      'rel_player_emb.weight',
      cfg.num_rel_players * cfg.rel_player_emb_dim,
    ),
    stateInW: requireTensor(tensorMap, 'state_in_proj.weight', cfg.d_model * stateInputDim),
    stateInB: requireTensor(tensorMap, 'state_in_proj.bias', cfg.d_model),
    stateInNW: requireTensor(tensorMap, 'state_in_norm.weight', cfg.d_model),
    stateInNB: requireTensor(tensorMap, 'state_in_norm.bias', cfg.d_model),
    resBlocks,
    stateOutNW: requireTensor(tensorMap, 'state_out_norm.weight', cfg.d_model),
    stateOutNB: requireTensor(tensorMap, 'state_out_norm.bias', cfg.d_model),
    valueFc1W: requireTensor(tensorMap, 'value_fc1.weight', cfg.d_value_hidden * cfg.d_model),
    valueFc1B: requireTensor(tensorMap, 'value_fc1.bias', cfg.d_value_hidden),
    valueOutW: requireTensor(tensorMap, 'value_out.weight', cfg.d_value_hidden),
    valueOutB: requireTensor(tensorMap, 'value_out.bias', 1),
    winProbW: requireTensor(tensorMap, 'win_prob_out.weight', cfg.d_value_hidden),
    winProbB: requireTensor(tensorMap, 'win_prob_out.bias', 1),
    actionFc1W: requireTensor(tensorMap, 'action_fc1.weight', cfg.d_model * actionInputDim),
    actionFc1B: requireTensor(tensorMap, 'action_fc1.bias', cfg.d_model),
    actionNW: requireTensor(tensorMap, 'action_norm.weight', cfg.d_model),
    actionNB: requireTensor(tensorMap, 'action_norm.bias', cfg.d_model),
    actionFc2W: requireTensor(tensorMap, 'action_fc2.weight', cfg.d_pointer * cfg.d_model),
    actionFc2B: requireTensor(tensorMap, 'action_fc2.bias', cfg.d_pointer),
    pointerQW: requireTensor(tensorMap, 'pointer_query.weight', cfg.d_pointer * cfg.d_model),
    pointerQB: requireTensor(tensorMap, 'pointer_query.bias', cfg.d_pointer),
    scratch,
  };
}

let cachedModel: LoadedCoachModel | null = null;
let inflightLoad: Promise<LoadedCoachModel> | null = null;

function resolveDefaultAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai`;
}

export function getCachedCoachModel(): LoadedCoachModel | null {
  return cachedModel;
}

export function isCoachModelLoaded(): boolean {
  return cachedModel !== null;
}

export function clearCoachModelCache(): void {
  cachedModel = null;
  inflightLoad = null;
}

/**
 * Lazy-fetch the compact FP16 web weights and manifest ONCE on demand and cache
 * the decoded Float32 model in memory (0 KB fetched until called).
 */
export async function loadCoachWeights(
  baseUrl?: string,
  options: LoadCoachWeightsOptions = {},
): Promise<LoadedCoachModel> {
  if (cachedModel !== null) {
    return cachedModel;
  }
  if (inflightLoad !== null) {
    return inflightLoad;
  }

  const fetchFn = options.fetchFn ?? globalThis.fetch;
  if (typeof fetchFn !== 'function') {
    throw new Error('fetch is unavailable in this environment; cannot load AI Coach weights.');
  }

  const cleanBase = (baseUrl ?? resolveDefaultAiBaseUrl()).replace(/\/+$/, '');
  const primaryManifest = options.manifestFile ?? 'coach_manifest.json';

  inflightLoad = (async () => {
    try {
      let manifestResp = await fetchFn(`${cleanBase}/${primaryManifest}`);
      if (!manifestResp.ok && options.manifestFile === undefined) {
        manifestResp = await fetchFn(`${cleanBase}/elder_seals_policy.manifest.json`);
      }
      if (!manifestResp.ok) {
        throw new Error(
          `Failed to load AI Coach manifest (${String(manifestResp.status)} ${manifestResp.statusText}).`,
        );
      }
      const manifest = (await manifestResp.json()) as CoachModelManifest;
      const weightsFile = manifest.weights_file || 'coach_weights.bin';
      let weightsResp = await fetchFn(`${cleanBase}/${weightsFile}`);
      if (!weightsResp.ok && weightsFile !== 'coach_weights.bin') {
        weightsResp = await fetchFn(`${cleanBase}/coach_weights.bin`);
      }
      if (!weightsResp.ok) {
        throw new Error(
          `Failed to load AI Coach weights "${weightsFile}" (${String(weightsResp.status)} ${weightsResp.statusText}).`,
        );
      }
      const weightsBuffer = await weightsResp.arrayBuffer();
      const loaded = loadCoachModelFromBuffers(manifest, weightsBuffer);
      cachedModel = loaded;
      return loaded;
    } finally {
      inflightLoad = null;
    }
  })();

  return inflightLoad;
}

// ---------------------------------------------------------------------------
// Fast Row-Major Float32 Math Primitives (Zero Allocations in Hot Loop)
// ---------------------------------------------------------------------------

function linearMatVec(
  x: Float32Array,
  inDim: number,
  w: Float32Array,
  b: Float32Array,
  outDim: number,
  out: Float32Array,
): void {
  const lim = inDim - 3;
  for (let o = 0; o < outDim; o += 1) {
    let s0 = b[o]!;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const row = o * inDim;
    let i = 0;
    for (; i < lim; i += 4) {
      s0 += w[row + i]! * x[i]!;
      s1 += w[row + i + 1]! * x[i + 1]!;
      s2 += w[row + i + 2]! * x[i + 2]!;
      s3 += w[row + i + 3]! * x[i + 3]!;
    }
    let sum = (s0 + s1) + (s2 + s3);
    for (; i < inDim; i += 1) {
      sum += w[row + i]! * x[i]!;
    }
    out[o] = sum;
  }
}

function linearAddMatVec(
  x: Float32Array,
  inDim: number,
  w: Float32Array,
  b: Float32Array,
  outDim: number,
  acc: Float32Array,
): void {
  const lim = inDim - 3;
  for (let o = 0; o < outDim; o += 1) {
    let s0 = b[o]!;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const row = o * inDim;
    let i = 0;
    for (; i < lim; i += 4) {
      s0 += w[row + i]! * x[i]!;
      s1 += w[row + i + 1]! * x[i + 1]!;
      s2 += w[row + i + 2]! * x[i + 2]!;
      s3 += w[row + i + 3]! * x[i + 3]!;
    }
    let sum = (s0 + s1) + (s2 + s3);
    for (; i < inDim; i += 1) {
      sum += w[row + i]! * x[i]!;
    }
    acc[o] = acc[o]! + sum;
  }
}

function layerNorm(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array,
  dim: number,
  eps: number,
  out: Float32Array,
): void {
  let mean = 0;
  for (let i = 0; i < dim; i += 1) {
    mean += x[i]!;
  }
  mean /= dim;

  let variance = 0;
  for (let i = 0; i < dim; i += 1) {
    const diff = x[i]! - mean;
    variance += diff * diff;
  }
  variance /= dim;

  const invStd = 1.0 / Math.sqrt(variance + eps);
  for (let i = 0; i < dim; i += 1) {
    out[i] = (x[i]! - mean) * invStd * w[i]! + b[i]!;
  }
}

function siluInPlace(x: Float32Array, dim: number): void {
  for (let i = 0; i < dim; i += 1) {
    const v = x[i]!;
    x[i] = v / (1.0 + Math.exp(-v));
  }
}

function copyEmbedding(
  table: Float32Array,
  index: number,
  embDim: number,
  dst: Float32Array,
  dstOffset: number,
): number {
  const src = index * embDim;
  for (let i = 0; i < embDim; i += 1) {
    dst[dstOffset + i] = table[src + i]!;
  }
  return dstOffset + embDim;
}

function sigmoidClamped(x: number): number {
  const c = Math.max(-40, Math.min(40, x));
  return 1.0 / (1.0 + Math.exp(-c));
}

// ---------------------------------------------------------------------------
// Single-State Neural Forward Pass (1:1 with NumpyPolicyInference.forward_single)
// ---------------------------------------------------------------------------

export function forwardSingle(
  model: LoadedCoachModel,
  stateCat: Int32Array,
  stateDense: Float32Array,
  actionCat: Int32Array,
  actionDense: Float32Array,
  legalMask: Uint8Array,
): ForwardRawResult {
  const cfg = model.config;
  const sc = model.scratch;
  const eps = cfg.layer_norm_eps;
  const maskFill = model.manifest.masked_logit_fill ?? -1e9;

  // 1. Assemble state input vector:
  //    [e_roles(4), e_locs(4), e_towns(4), e_old_ones(7), e_held_relics(4), e_diff, e_pcount, e_phase, stateDense]
  let off = 0;
  for (let r = 0; r < 4; r += 1) {
    off = copyEmbedding(model.roleEmb, stateCat[r]!, cfg.role_emb_dim, sc.stateIn, off);
  }
  for (let r = 0; r < 4; r += 1) {
    off = copyEmbedding(model.locEmb, stateCat[4 + r]!, cfg.loc_emb_dim, sc.stateIn, off);
  }
  for (let r = 0; r < 4; r += 1) {
    const townId = model.locToTown[stateCat[4 + r]!]!;
    off = copyEmbedding(model.townEmb, townId, cfg.town_emb_dim, sc.stateIn, off);
  }
  for (let s = 0; s < 7; s += 1) {
    off = copyEmbedding(model.oldOneEmb, stateCat[8 + s]!, cfg.old_one_emb_dim, sc.stateIn, off);
  }

  // Pooled held relic embeddings per player slot: relic_masks (4 x 12) @ relic_emb[0..11] (12 x d_relic)
  const rDim = cfg.relic_emb_dim;
  for (let r = 0; r < 4; r += 1) {
    for (let d = 0; d < rDim; d += 1) {
      sc.stateIn[off + d] = 0;
    }
    const maskStart =
      cfg.player_block_offset +
      r * cfg.player_block_stride +
      cfg.player_relic_mask_local_offset;
    for (let rel = 0; rel < cfg.player_relic_mask_len; rel += 1) {
      const m = stateDense[maskStart + rel]!;
      if (m !== 0) {
        const embOff = rel * rDim;
        for (let d = 0; d < rDim; d += 1) {
          sc.stateIn[off + d] = sc.stateIn[off + d]! + m * model.relicEmb[embOff + d]!;
        }
      }
    }
    off += rDim;
  }

  off = copyEmbedding(model.diffEmb, stateCat[15]!, cfg.meta_emb_dim, sc.stateIn, off);
  off = copyEmbedding(model.pcountEmb, stateCat[16]!, cfg.meta_emb_dim, sc.stateIn, off);
  off = copyEmbedding(model.phaseEmb, stateCat[17]!, cfg.phase_emb_dim, sc.stateIn, off);
  sc.stateIn.set(stateDense, off);

  // 2. State ResMLP Backbone
  linearMatVec(sc.stateIn, model.stateInputDim, model.stateInW, model.stateInB, cfg.d_model, sc.normBuf);
  layerNorm(sc.normBuf, model.stateInNW, model.stateInNB, cfg.d_model, eps, sc.h);

  for (let b = 0; b < model.resBlocks.length; b += 1) {
    const blk = model.resBlocks[b]!;
    layerNorm(sc.h, blk.normW, blk.normB, cfg.d_model, eps, sc.normBuf);
    linearMatVec(sc.normBuf, cfg.d_model, blk.fc1W, blk.fc1B, cfg.d_ff, sc.ffBuf);
    siluInPlace(sc.ffBuf, cfg.d_ff);
    linearAddMatVec(sc.ffBuf, cfg.d_ff, blk.fc2W, blk.fc2B, cfg.d_model, sc.h);
  }
  layerNorm(sc.h, model.stateOutNW, model.stateOutNB, cfg.d_model, eps, sc.hState);

  // 3. Value & Calibrated Win-Probability Heads
  linearMatVec(sc.hState, cfg.d_model, model.valueFc1W, model.valueFc1B, cfg.d_value_hidden, sc.vHidden);
  siluInPlace(sc.vHidden, cfg.d_value_hidden);

  linearMatVec(sc.vHidden, cfg.d_value_hidden, model.valueOutW, model.valueOutB, 1, sc.scalar1);
  const value = sc.scalar1[0]!;

  linearMatVec(sc.vHidden, cfg.d_value_hidden, model.winProbW, model.winProbB, 1, sc.scalar1);
  const winProb = sigmoidClamped(sc.scalar1[0]!);

  // 4. Sparse Valid-Action Pointer Head
  const kCount = legalMask.length;
  const logits = new Float32Array(kCount);
  const probs = new Float32Array(kCount);
  logits.fill(maskFill);

  if (kCount === 0) {
    return { logits, probs, value, winProb };
  }

  linearMatVec(sc.hState, cfg.d_model, model.pointerQW, model.pointerQB, cfg.d_pointer, sc.stateQuery);

  // Exact algebraic fusion: dot(actionFc2W @ actionNorm + actionFc2B, stateQuery)
  // === dot(actionNorm, actionFc2W^T @ stateQuery) + dot(actionFc2B, stateQuery).
  // Computing actionProjW once per state eliminates (d_pointer x d_model) matvec per action!
  const dModel = cfg.d_model;
  const dPtr = cfg.d_pointer;
  const projW = sc.actionProjW;
  projW.fill(0);
  let projB = 0;
  for (let p = 0; p < dPtr; p += 1) {
    const q = sc.stateQuery[p]!;
    projB += model.actionFc2B[p]! * q;
    const row = p * dModel;
    for (let m = 0; m < dModel; m += 1) {
      projW[m] = projW[m]! + model.actionFc2W[row + m]! * q;
    }
  }

  sc.roleExt[0] = stateCat[0]!;
  sc.roleExt[1] = stateCat[1]!;
  sc.roleExt[2] = stateCat[2]!;
  sc.roleExt[3] = stateCat[3]!;
  sc.roleExt[4] = cfg.num_roles - 1;

  let maxLogit = -Infinity;
  let validCount = 0;
  const dModelLim = dModel - 3;

  for (let k = 0; k < kCount; k += 1) {
    if (legalMask[k] === 0) {
      continue;
    }
    validCount += 1;
    const catBase = k * ACTION_CAT_DIM;
    const actType = actionCat[catBase + 0]!;
    const loc1 = actionCat[catBase + 1]!;
    const town = actionCat[catBase + 2]!;
    const relP = actionCat[catBase + 3]!;
    const targetRole = sc.roleExt[relP]!;
    const relic = actionCat[catBase + 4]!;
    const oldOne = actionCat[catBase + 5]!;
    const loc2 = actionCat[catBase + 6]!;

    let aOff = 0;
    aOff = copyEmbedding(model.actionTypeEmb, actType, cfg.action_type_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.locEmb, loc1, cfg.loc_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.townEmb, town, cfg.town_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.relPlayerEmb, relP, cfg.rel_player_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.roleEmb, targetRole, cfg.role_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.relicEmb, relic, cfg.relic_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.oldOneEmb, oldOne, cfg.old_one_emb_dim, sc.actionIn, aOff);
    aOff = copyEmbedding(model.locEmb, loc2, cfg.loc_emb_dim, sc.actionIn, aOff);

    const denseBase = k * ACTION_DENSE_DIM;
    for (let j = 0; j < ACTION_DENSE_DIM; j += 1) {
      sc.actionIn[aOff + j] = actionDense[denseBase + j]!;
    }

    linearMatVec(sc.actionIn, model.actionInputDim, model.actionFc1W, model.actionFc1B, dModel, sc.actionH);
    layerNorm(sc.actionH, model.actionNW, model.actionNB, dModel, eps, sc.actionNorm);
    siluInPlace(sc.actionNorm, dModel);

    let s0 = projB;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let m = 0;
    for (; m < dModelLim; m += 4) {
      s0 += sc.actionNorm[m]! * projW[m]!;
      s1 += sc.actionNorm[m + 1]! * projW[m + 1]!;
      s2 += sc.actionNorm[m + 2]! * projW[m + 2]!;
      s3 += sc.actionNorm[m + 3]! * projW[m + 3]!;
    }
    let dot = (s0 + s1) + (s2 + s3);
    for (; m < dModel; m += 1) {
      dot += sc.actionNorm[m]! * projW[m]!;
    }
    const logit = dot * model.pointerScale;
    logits[k] = logit;
    if (logit > maxLogit) {
      maxLogit = logit;
    }
  }

  if (validCount > 0) {
    let expSum = 0;
    for (let k = 0; k < kCount; k += 1) {
      if (legalMask[k] === 0) continue;
      const e = Math.exp(logits[k]! - maxLogit);
      probs[k] = e;
      expSum += e;
    }
    const invSum = expSum > 0 ? 1.0 / expSum : 1.0 / validCount;
    for (let k = 0; k < kCount; k += 1) {
      if (legalMask[k] === 0) continue;
      probs[k] = probs[k]! * invSum;
    }
  }

  return { logits, probs, value, winProb };
}

// ---------------------------------------------------------------------------
// Concise Tactical Reason Explanations (For UI Coach Suggestions)
// ---------------------------------------------------------------------------

function explainActionReason(
  state: GameState,
  legalAction: LegalAction,
  dense: Float32Array,
  denseBase: number,
): string {
  const a = legalAction.action;
  const sanityRisk = dense[denseBase + 1]! > 0.5;
  const closerGate = dense[denseBase + 10]!;
  const concDelta = dense[denseBase + 11]! * 5.0;
  const causesIns = dense[denseBase + 15]! > 0.5;
  const aux1 = dense[denseBase + 16]!;
  const aux2 = dense[denseBase + 17]!;

  switch (a.type) {
    case 'seal_gate': {
      const sealedSoFar = (Object.values(state.gates).filter((g) => g.sealed).length);
      return sealedSoFar >= 3
        ? 'Seals the final Gate to win the game'
        : 'Seals open Gate and clears 1 Cultist per space in town';
    }
    case 'defeat_shoggoth':
      return 'Banishes Shoggoth and recovers a Relic from Reserve';
    case 'defeat_cultist': {
      const active = state.investigators[state.activePlayerIndex]!;
      const c = state.locations[active.locationId].cultists;
      return c >= 3
        ? 'Clears 3-Cultist flashpoint to prevent Awakening'
        : 'Reduces Cultist presence and relieves supply pressure';
    }
    case 'give_clue':
    case 'take_clue':
      return concDelta > 0.01
        ? 'Concentrates matching Clues toward a Gate seal'
        : 'Shares town Clue with co-located teammate';
    case 'give_relic':
    case 'take_relic':
      return 'Transfers Relic to better positioned investigator';
    case 'walk':
    case 'take_bus':
    case 'correspondent_bus_hop':
    case 'use_gate': {
      const dest = state.locations[a.to];
      if (dest.shoggoths > 0) {
        return causesIns
          ? 'Moves onto Shoggoth (high Insanity risk)'
          : 'Moves to intercept Shoggoth threat';
      }
      if (dest.cultists >= 3) {
        return 'Rushes to 3-Cultist flashpoint before Summoning';
      }
      if (closerGate > 0.5) {
        return sanityRisk
          ? 'Shortcuts closer to target open Gate (Sanity roll)'
          : 'Advances closer to target open Gate';
      }
      return `Repositions toward ${LOCATIONS[a.to].name}`;
    }
    case 'esotericist_move_cultist':
    case 'esotericist_insane_move_cultists':
      return aux1 > 0.5
        ? 'Defuses 3-Cultist flashpoint with lantern beam'
        : 'Clusters Cultists for efficient clearing';
    case 'esotericist_move_shoggoth':
      return aux1 > 0.5
        ? 'Pushes Shoggoth farther from the nearest open Gate'
        : 'Redirects Shoggoth away from immediate danger';
    case 'correspondent_insane_recover_clue':
      return 'Free Clue recovery from discard pile';
    case 'play_relic': {
      const p = a.payload;
      switch (p.relicId) {
        case 'beacon_lamp':
          return p.mode === 'shoggoth'
            ? 'Instantly banishes Shoggoth anywhere on the coast'
            : p.mode === 'cultists'
              ? `Purges ${String(p.targets.length)} Cultist${p.targets.length === 1 ? '' : 's'} across hotspots`
              : 'Satisfies Insane Illusionist mandatory Relic';
        case 'scrimshaw_idol':
          return p.mode === 'noop'
            ? 'Satisfies Insane Illusionist mandatory Relic'
            : 'Adds +3 actions for a decisive turn';
        case 'granite_fetish':
          return 'Skips the upcoming Summoning phase completely';
        case 'bowdoin_folio':
          return 'Inspects and reorders top 4 Player Deck cards';
        case 'granite_ward_stone':
          return p.town
            ? `Permanently wards ${TOWNS[p.town].name} against all spawns`
            : 'Satisfies Insane Illusionist mandatory Relic';
        case 'mariners_sandglass':
          return p.cardUid
            ? 'Recovers needed Clue card from Player discard'
            : 'Satisfies Insane Illusionist mandatory Relic';
        case 'fresnel_lens':
          return 'Cuts next Gate seal Clue requirement by 1';
        case 'sigil_of_leng':
          return p.targetOldOneId
            ? `Permanently cancels ${OLD_ONES[p.targetOldOneId].name}`
            : 'Satisfies Insane Illusionist mandatory Relic';
        case 'silver_harbor_key':
          return `Instantly teleports active investigator to ${LOCATIONS[p.to].name}`;
        case 'fog_bell_chime':
          return 'Restores Sanity without a Sanity Die roll';
        case 'caulked_iron_box':
          return 'Protects entire team from Sanity rolls through next turn';
        case 'binnacle_mirror':
          return 'mode' in p
            ? 'Satisfies Insane Illusionist mandatory Relic'
            : 'Swaps Clues across the map to accelerate sealing';
      }
      return RELICS[a.payload.relicId].name;
    }
    case 'end_actions':
      return state.actionsRemaining === 0
        ? 'Proceeds to Draw 2 Player cards'
        : 'Ends Actions phase early';
    case 'advance_draw':
      return 'Draws 2 Player cards';
    case 'continue_after_dread_rising':
      return 'Proceeds to resolve the next Dread Rising card';
    case 'advance_summon':
      return state.activeRelicEffects.skipNextSummoningStep
        ? 'Skips Summoning phase via Granite Sea-Fetish'
        : 'Reveals Summoning cards at current rate';
    case 'resolve_hand_limit_discard':
      return concDelta < -0.01
        ? 'Discards Clue to meet Hand Limit'
        : 'Safely trims excess card to meet Hand Limit';
    case 'resolve_shoggoth_tie_break':
      return aux1 === 0
        ? 'Steers Shoggoth away from occupied investigator space'
        : 'Breaks equidistant Shoggoth path tie';
    case 'resolve_insane_sanctuary':
      return sanityRisk
        ? `Cures Insanity at ${LOCATIONS[a.sanctuary].name} (Shoggoth present)`
        : `Safely cures Insanity at ${LOCATIONS[a.sanctuary].name} (+1 action)`;
    case 'resolve_atlach_nacha':
      return a.choice === 'lose_sanity'
        ? 'Pays 1 Sanity to avoid adding a Cultist'
        : 'Places 1 Cultist to protect Sanity';
    case 'resolve_shudde_mell':
      return causesIns
        ? 'Absorbs collective Sanity loss (drives 1 investigator Insane)'
        : 'Spreads Sanity loss across healthiest investigators';
    case 'resolve_tsathoggua':
      return aux2 > 0.5
        ? 'Discards sealed-town Clues to preserve active progress'
        : 'Minimizes loss of concentrated open-Gate Clues';
    case 'resolve_folio_order':
      return aux1 === 0
        ? 'Defers Dread Rising and prioritizes useful cards on top'
        : 'Reorders top Player Deck cards';
  }
}

// ---------------------------------------------------------------------------
// Domain-Informed Heuristic Fallback Scorer (`source: 'heuristic'`)
// ---------------------------------------------------------------------------

function scoreHeuristicLogit(
  state: GameState,
  legalAction: LegalAction,
  stateDense: Float32Array,
  actionDense: Float32Array,
  denseBase: number,
): number {
  const a = legalAction.action;
  const cost = actionDense[denseBase + 0]! * 3.0;
  const sanityRisk = actionDense[denseBase + 1]!;
  const cultRem = actionDense[denseBase + 3]! * 4.0;
  const shogRem = actionDense[denseBase + 4]!;
  const isSeal = actionDense[denseBase + 5]!;
  const redOverflow = actionDense[denseBase + 6]!;
  const targetCult = actionDense[denseBase + 7]! * 3.0;
  const targetShog = actionDense[denseBase + 8]! * 3.0;
  const destDistOpen = actionDense[denseBase + 9]! * 8.0;
  const closerGate = actionDense[denseBase + 10]!;
  const concDelta = actionDense[denseBase + 11]! * 5.0;
  const isNoop = actionDense[denseBase + 13]!;
  const sanDelta = actionDense[denseBase + 14]! * 4.0;
  const causesIns = actionDense[denseBase + 15]!;
  const aux1 = actionDense[denseBase + 16]!;
  const aux2 = actionDense[denseBase + 17]!;

  let score = 0;

  // Sealing a Gate is the primary win condition
  if (isSeal > 0.5) {
    return 12.0 + cultRem * 0.4 + sanDelta * 0.4;
  }

  switch (a.type) {
    case 'defeat_shoggoth':
      score = 6.2 - cost * 0.35 + (destDistOpen <= 1 ? 2.5 : 0);
      break;

    case 'defeat_cultist': {
      const active = state.investigators[state.activePlayerIndex]!;
      const locIdx = LOC_TO_IDX[active.locationId];
      const hotTop = stateDense[locIdx * 9 + 6]!;
      score =
        2.2 +
        cultRem * 1.1 +
        (targetCult >= 3 ? 3.2 : targetCult >= 2 ? 1.0 : 0) +
        (hotTop > 0.5 ? 1.4 : 0);
      break;
    }

    case 'give_clue':
    case 'take_clue':
      score = 0.8 + concDelta * 3.4 - (cost > 1 ? 1.0 : 0) + redOverflow * 0.5;
      break;

    case 'give_relic':
    case 'take_relic':
      // Avoid pointless free-trade ping-pong loops
      score = -1.2 + redOverflow * 1.2;
      break;

    case 'walk':
    case 'correspondent_bus_hop': {
      const locIdx = LOC_TO_IDX[a.to];
      const hotTop = stateDense[locIdx * 9 + 6]!;
      score =
        0.5 +
        closerGate * 1.65 +
        (targetCult >= 3 ? 2.4 + hotTop * 1.0 : targetCult >= 2 ? 0.6 : 0) +
        (targetShog > 0 ? 0.6 : 0) -
        sanityRisk * 1.1 -
        causesIns * 2.5;
      break;
    }

    case 'take_bus': {
      const active = state.investigators[state.activePlayerIndex]!;
      const discarded = active.hand.find((c) => c.uid === a.discardCardUid);
      const sealedTownDiscard =
        discarded?.kind === 'clue' && state.gates[discarded.town].sealed;
      score =
        -0.4 +
        closerGate * 1.8 +
        (sealedTownDiscard ? 1.6 : 0) +
        concDelta * 2.4 +
        (targetCult >= 3 ? 2.0 : 0) -
        sanityRisk * 1.1 -
        causesIns * 2.5;
      break;
    }

    case 'use_gate':
      score = 0.2 + closerGate * 1.6 - sanityRisk * 1.2 - causesIns * 3.0;
      break;

    case 'esotericist_move_cultist':
    case 'esotericist_insane_move_cultists':
      score = 0.9 + aux1 * 2.8 - aux2 * 0.6;
      break;

    case 'esotericist_move_shoggoth':
      score = 1.8 + aux1 * 2.6 + aux2 * 1.8 - sanityRisk * 1.5 - causesIns * 2.5;
      break;

    case 'correspondent_insane_recover_clue':
      score = 3.2 + concDelta * 2.5;
      break;

    case 'play_relic': {
      const p = a.payload;
      if (isNoop > 0.5) {
        score = -2.0;
      } else if (p.relicId === 'beacon_lamp') {
        score = shogRem > 0.5 ? 6.5 : 1.5 + cultRem * 1.3;
      } else if (p.relicId === 'granite_ward_stone') {
        score = 6.0;
      } else if (p.relicId === 'sigil_of_leng') {
        score = 5.5;
      } else if (p.relicId === 'fog_bell_chime') {
        const anyInsane = state.investigators.some((i) => i.isInsane);
        score = (anyInsane ? 4.2 : 0.4) + sanDelta * 1.1;
      } else if (p.relicId === 'caulked_iron_box') {
        score = 3.4;
      } else if (p.relicId === 'granite_fetish') {
        score = state.turnPhase === 'summon' ? 4.2 : 1.2;
      } else if (p.relicId === 'scrimshaw_idol') {
        score = state.actionsRemaining <= 1 ? 3.8 : 1.6;
      } else if (p.relicId === 'fresnel_lens') {
        score = 3.0;
      } else if (p.relicId === 'mariners_sandglass') {
        score = 2.0 + concDelta * 2.6;
      } else if (p.relicId === 'binnacle_mirror') {
        score = 1.0 + concDelta * 3.2;
      } else if (p.relicId === 'bowdoin_folio') {
        score = 2.4;
      } else if (p.relicId === 'silver_harbor_key') {
        score = 0.8 + closerGate * 2.0 + (targetCult >= 3 ? 1.8 : 0);
      }
      score -= sanityRisk * 0.7 + causesIns * 2.6;
      score += redOverflow * 1.0;
      break;
    }

    case 'end_actions':
      score = state.actionsRemaining === 0 ? 1.5 : -3.5 - state.actionsRemaining * 0.8;
      break;

    case 'advance_draw':
    case 'continue_after_dread_rising':
    case 'advance_summon':
      score = 1.0;
      break;

    case 'resolve_hand_limit_discard': {
      const inv = state.investigators.find((i) => i.id === a.investigatorId);
      const card = inv?.hand.find((c) => c.uid === a.cardUid);
      const isSealedClue = card?.kind === 'clue' && state.gates[card.town].sealed;
      const isRelic = card?.kind === 'relic';
      score = (isSealedClue ? 4.0 : 0) - (isRelic ? 3.0 : 0) + concDelta * 3.0;
      break;
    }

    case 'resolve_shoggoth_tie_break':
      score = 1.5 - aux1 * 3.0 - causesIns * 4.0;
      break;

    case 'resolve_insane_sanctuary':
      score = 2.0 - sanityRisk * 3.0;
      break;

    case 'resolve_atlach_nacha': {
      const inv = state.investigators.find((i) => i.id === a.investigatorId)!;
      const cultHere = state.locations[inv.locationId].cultists;
      const warded = state.gates[LOCATIONS[inv.locationId].town].warded;
      if (a.choice === 'lose_sanity') {
        score = warded ? -3.0 : cultHere >= 3 ? 4.0 : inv.sanity >= 3 ? 1.2 : -0.8;
      } else {
        score = warded ? 4.0 : cultHere >= 3 ? -4.0 : 0.8;
      }
      break;
    }

    case 'resolve_shudde_mell':
      score = aux2 * 2.5 - aux1 * 1.2 - causesIns * 4.0;
      break;

    case 'resolve_tsathoggua':
      score = aux2 * 3.5 - aux1 * 4.0 + concDelta * 3.0;
      break;

    case 'resolve_folio_order':
      score = -aux1 * 4.0 + aux2 * 2.2;
      break;
  }

  return score;
}

/**
 * Pure heuristic fallback scorer (zero network/weights required).
 */
export function scoreLegalActionsHeuristic(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
): CoachScoreResult {
  const actions = legalActions ?? getLegalActions(state);
  const phi = computePublicStatePotential(state, eventHistory);
  const value = Math.max(-1, Math.min(1, phi * 1.6 - 0.25));
  const winProb = Math.max(0.02, Math.min(0.98, sigmoidClamped(2.4 * (phi - 0.18))));

  if (actions.length === 0) {
    return { source: 'heuristic', winProb, value, ranked: [] };
  }

  const { stateDense } = featurizeState(state, eventHistory);
  const { actionDense } = featurizeLegalActions(state, actions);

  const logits = new Float32Array(actions.length);
  let maxLogit = -Infinity;
  for (let k = 0; k < actions.length; k += 1) {
    const l = scoreHeuristicLogit(state, actions[k]!, stateDense, actionDense, k * ACTION_DENSE_DIM);
    logits[k] = l;
    if (l > maxLogit) maxLogit = l;
  }

  const probs = new Float32Array(actions.length);
  if (actions.length === 1) {
    probs[0] = 1.0;
  } else {
    let expSum = 0;
    for (let k = 0; k < actions.length; k += 1) {
      const e = Math.exp(logits[k]! - maxLogit);
      probs[k] = e;
      expSum += e;
    }
    const invSum = expSum > 0 ? 1.0 / expSum : 1.0 / actions.length;
    for (let k = 0; k < actions.length; k += 1) {
      probs[k] = probs[k]! * invSum;
    }
  }

  let expectedLogit = 0;
  for (let k = 0; k < actions.length; k += 1) {
    expectedLogit += probs[k]! * logits[k]!;
  }

  const ranked: RankedActionScore[] = actions.map((la, k) => ({
    action: la.action,
    legalAction: la,
    label: la.label,
    prob: probs[k]!,
    logit: logits[k]!,
    advantageDelta: logits[k]! - expectedLogit,
    reason: explainActionReason(state, la, actionDense, k * ACTION_DENSE_DIM),
  }));
  ranked.sort((x, y) => y.prob - x.prob);

  return {
    source: 'heuristic',
    winProb,
    value,
    ranked,
  };
}

// ---------------------------------------------------------------------------
// Unified AI Coach & Bot Scorer (`scoreLegalActions`)
// ---------------------------------------------------------------------------

/**
 * Score all legal actions in `state` using the loaded neural policy if available
 * (passed explicitly or cached via `loadCoachWeights()`), falling back seamlessly
 * to `scoreLegalActionsHeuristic` if weights are not loaded.
 */
export function scoreLegalActions(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedCoachModel | null,
): CoachScoreResult {
  const activeModel = model !== undefined ? model : cachedModel;
  const actions = legalActions ?? getLegalActions(state);

  if (activeModel === null) {
    return scoreLegalActionsHeuristic(state, eventHistory, actions);
  }

  const { stateCat, stateDense } = featurizeState(state, eventHistory);
  if (actions.length === 0) {
    const emptyRaw = forwardSingle(
      activeModel,
      stateCat,
      stateDense,
      new Int32Array(0),
      new Float32Array(0),
      new Uint8Array(0),
    );
    return {
      source: 'neural',
      winProb: emptyRaw.winProb,
      value: emptyRaw.value,
      ranked: [],
    };
  }

  const { actionCat, actionDense, legalMask } = featurizeLegalActions(state, actions);
  const raw = forwardSingle(
    activeModel,
    stateCat,
    stateDense,
    actionCat,
    actionDense,
    legalMask,
  );

  // Forced single-action shortcut guarantees exact prob === 1.0 while keeping Value head winProb
  if (actions.length === 1) {
    const only = actions[0]!;
    return {
      source: 'neural',
      winProb: raw.winProb,
      value: raw.value,
      ranked: [
        {
          action: only.action,
          legalAction: only,
          label: only.label,
          prob: 1.0,
          logit: raw.logits[0]!,
          advantageDelta: 0,
          reason: explainActionReason(state, only, actionDense, 0),
        },
      ],
    };
  }

  let expectedLogit = 0;
  for (let k = 0; k < actions.length; k += 1) {
    expectedLogit += raw.probs[k]! * raw.logits[k]!;
  }

  const ranked: RankedActionScore[] = actions.map((la, k) => ({
    action: la.action,
    legalAction: la,
    label: la.label,
    prob: raw.probs[k]!,
    logit: raw.logits[k]!,
    advantageDelta: raw.logits[k]! - expectedLogit,
    reason: explainActionReason(state, la, actionDense, k * ACTION_DENSE_DIM),
  }));
  ranked.sort((x, y) => y.prob - x.prob);

  return {
    source: 'neural',
    winProb: raw.winProb,
    value: raw.value,
    ranked,
  };
}

/**
 * Convenience helper to pick the top legal action for a Bot investigator.
 */
export function selectBotAction(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedCoachModel | null,
): RankedActionScore | null {
  const result = scoreLegalActions(state, eventHistory, legalActions, model);
  return result.ranked[0] ?? null;
}
