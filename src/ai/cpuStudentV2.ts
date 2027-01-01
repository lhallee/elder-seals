/**
 * Zero-dependency pure-TypeScript Float32 inference engine for V2 CPU Student
 * policies (`CPUStudentV2` and optional `LoopedCPUStudentV2`).
 *
 * Matches `rl/model/cpu_student_v2.py` and `rl/export/export_v2_web.py:NumpyCPUStudentV2Inference`
 * 1:1 with < 1e-3 max probability drift, exact 0.0 illegal probability, and < 5 ms
 * single-state latency on CPU/mobile.
 *
 * LAZY LOADING GUARANTEE:
 * Importing this module fetches ZERO bytes (0 KB network overhead) until
 * `loadCpuStudentV2Weights()` is explicitly invoked.
 */

import { decodeFloat16ToFloat32, type ForwardRawResult } from './inference';

// ---------------------------------------------------------------------------
// Public V2 Observation Contract (Exact 1:1 Match to FeaturizedStateV2)
// ---------------------------------------------------------------------------

export interface PublicObsV2 {
  readonly loc_cat: Int32Array; // [24 * 5]
  readonly loc_dense: Float32Array; // [24 * 16]
  readonly inv_cat: Int32Array; // [4 * 5]
  readonly inv_dense: Float32Array; // [4 * 20]
  readonly oo_cat: Int32Array; // [7 * 2]
  readonly oo_dense: Float32Array; // [7 * 3]
  readonly relic_cat: Int32Array; // [12 * 2]
  readonly relic_dense: Float32Array; // [12 * 3]
  readonly folio_cat: Int32Array; // [4 * 2]
  readonly folio_mask: Uint8Array; // [4] (0 | 1)
  readonly hand_cat: Int32Array; // [32 * 2]
  readonly hand_dense: Float32Array; // [32 * 4]
  readonly hand_mask: Uint8Array; // [32] (0 | 1)
  readonly pdisc_cat: Int32Array; // [60 * 3]
  readonly pdisc_mask: Uint8Array; // [60] (0 | 1)
  readonly global_cat: Int32Array; // [4]
  readonly global_dense: Float32Array; // [44]
  readonly act_cat: Int32Array; // [K * 8]
  readonly act_dense: Float32Array; // [K * 20]
  readonly legal_mask: Uint8Array; // [K] (0 | 1)
  readonly legalCount?: number;
}

// ---------------------------------------------------------------------------
// V2 Manifest & Config Schema (Exact Match to rl/export/export_v2_web.py)
// ---------------------------------------------------------------------------

export type CpuStudentV2Arch = 'cpu_student' | 'looped_student';

export interface CpuStudentV2Config {
  readonly num_card_types: number;
  readonly num_locations: number;
  readonly num_towns: number;
  readonly num_roles: number;
  readonly num_old_ones: number;
  readonly num_relics: number;
  readonly num_wave_depths: number;
  readonly num_summon_ranks: number;
  readonly num_relic_statuses: number;
  readonly num_difficulties: number;
  readonly num_player_counts: number;
  readonly num_phases: number;
  readonly num_action_types: number;
  readonly num_rel_players: number;
  readonly num_dread_segs: number;
  readonly max_pdisc_len: number;

  readonly loc_dense_dim: number;
  readonly inv_dense_dim: number;
  readonly oo_dense_dim: number;
  readonly relic_dense_dim: number;
  readonly hand_dense_dim: number;
  readonly global_dense_dim: number;
  readonly act_dense_dim: number;

  readonly d_ent: number;
  readonly d_attr: number;
  readonly d_hand: number;
  readonly d_disc: number;
  readonly num_disc_queries: number;
  readonly d_graph: number;
  readonly d_inv_tok: number;
  readonly d_oo_tok: number;
  readonly d_relic_tok: number;
  readonly d_folio_tok: number;

  readonly d_model: number;
  readonly d_ff: number;
  readonly num_res_blocks: number;
  readonly d_action_hidden: number;
  readonly d_pointer: number;
  readonly d_value_hidden: number;
  readonly layer_norm_eps: number;
  readonly num_loops: number;
}

export interface CpuStudentV2TensorEntry {
  readonly name: string;
  readonly shape: readonly number[];
  readonly dtype: 'float16' | 'float32';
  readonly byte_offset: number;
  readonly num_elements?: number;
  readonly num_bytes?: number;
}

export interface CpuStudentV2Manifest {
  readonly format_version: number;
  readonly student_arch: CpuStudentV2Arch;
  readonly precision: string;
  readonly endianness: 'little';
  readonly weights_file: string;
  readonly weights_sha256?: string;
  readonly total_bytes?: number;
  readonly total_params?: number;
  readonly masked_logit_fill?: number;
  readonly model_config: CpuStudentV2Config;
  readonly graph: {
    readonly a_norm_24x24: readonly (readonly number[])[];
    readonly town_pool_4x24: readonly (readonly number[])[];
  };
  readonly tensors: readonly CpuStudentV2TensorEntry[];
}

interface ResBlockWeightsV2 {
  readonly normW: Float32Array;
  readonly normB: Float32Array;
  readonly fc1W: Float32Array; // (d_ff, d_model)
  readonly fc1B: Float32Array; // (d_ff)
  readonly fc2W: Float32Array; // (d_model, d_ff)
  readonly fc2B: Float32Array; // (d_model)
}

interface GcnLayerWeights {
  readonly selfW: Float32Array; // (d_graph, d_graph)
  readonly selfB: Float32Array; // (d_graph)
  readonly neighW: Float32Array; // (d_graph, d_graph)
  readonly normW: Float32Array; // (d_graph)
  readonly normB: Float32Array; // (d_graph)
}

interface Conv1dK3Weights {
  readonly k0W: Float32Array; // (d_disc, d_disc) for pos l-1
  readonly k1W: Float32Array; // (d_disc, d_disc) for pos l
  readonly k2W: Float32Array; // (d_disc, d_disc) for pos l+1
  readonly bias: Float32Array; // (d_disc)
}

interface SparseRow {
  readonly cols: Int32Array;
  readonly weights: Float32Array;
}

interface ScratchBuffersV2 {
  // Hand encoder
  readonly handIn: Float32Array;
  readonly handTmp: Float32Array;
  readonly hHand: Float32Array; // (32 * d_hand)
  readonly handScores: Float32Array; // (32)
  readonly handPooled: Float32Array; // (4 * d_hand)
  // Discard encoder
  readonly discIn: Float32Array;
  readonly hDisc: Float32Array; // (60 * d_disc)
  readonly hDiscNext: Float32Array; // (60 * d_disc)
  readonly discConvTmp: Float32Array; // (d_disc)
  readonly discNormTmp: Float32Array; // (d_disc)
  readonly discValidIdx: Int32Array; // (60)
  readonly discAttnScores: Float32Array; // (60)
  readonly discPool: Float32Array; // (num_disc_queries * d_disc)
  // Graph encoder
  readonly locIn: Float32Array;
  readonly locTmp: Float32Array;
  readonly hLoc: Float32Array; // (24 * d_graph)
  readonly locNeigh: Float32Array; // (24 * d_graph)
  readonly locMsg: Float32Array; // (d_graph)
  readonly locNormTmp: Float32Array; // (d_graph)
  // Entity tokens & banks
  readonly invIn: Float32Array;
  readonly hInv: Float32Array; // (4 * d_inv_tok)
  readonly ooIn: Float32Array;
  readonly hOo: Float32Array; // (7 * d_oo_tok)
  readonly ooBank: Float32Array; // (num_old_ones * d_oo_tok)
  readonly relicIn: Float32Array;
  readonly hRelic: Float32Array; // (12 * d_relic_tok)
  readonly folioIn: Float32Array;
  readonly hFolio: Float32Array; // (4 * d_folio_tok)
  // Backbone + heads
  readonly stateFlat: Float32Array;
  readonly h: Float32Array;
  readonly normBuf: Float32Array;
  readonly ffBuf: Float32Array;
  readonly hState: Float32Array;
  readonly vHidden: Float32Array;
  readonly scalar1: Float32Array;
  // Action pointer head
  readonly stateQuery: Float32Array;
  readonly actionProjW: Float32Array; // (d_action_hidden)
  readonly actIn: Float32Array;
  readonly actH: Float32Array;
  readonly actNorm: Float32Array;
}

export interface LoadedCpuStudentV2Model {
  readonly manifest: CpuStudentV2Manifest;
  readonly arch: CpuStudentV2Arch;
  readonly config: CpuStudentV2Config;
  readonly pointerScale: number;
  readonly discScale: number;
  readonly stateFlatDim: number;
  readonly actInDim: number;
  readonly aNormRows: readonly SparseRow[]; // 24 sparse rows
  readonly townPoolRows: readonly SparseRow[]; // 4 sparse rows
  // Embeddings
  readonly cardEmb: Float32Array;
  readonly locEmb: Float32Array;
  readonly townEmb: Float32Array;
  readonly roleEmb: Float32Array;
  readonly ooEmb: Float32Array;
  readonly relicEmb: Float32Array;
  readonly waveEmb: Float32Array;
  readonly sdiscRankEmb: Float32Array;
  readonly revStepEmb: Float32Array;
  readonly relicStatusEmb: Float32Array;
  readonly ooSlotEmb: Float32Array;
  readonly folioSlotEmb: Float32Array;
  readonly relPlayerEmb: Float32Array;
  readonly diffEmb: Float32Array;
  readonly pcountEmb: Float32Array;
  readonly phaseEmb: Float32Array;
  readonly actionTypeEmb: Float32Array;
  readonly pdiscPosEmb: Float32Array;
  readonly dreadSegEmb: Float32Array;
  // Hand encoder
  readonly handFcW: Float32Array;
  readonly handFcB: Float32Array;
  readonly handNormW: Float32Array;
  readonly handNormB: Float32Array;
  readonly handGateW: Float32Array;
  readonly handGateB: Float32Array;
  // Discard encoder
  readonly discInW: Float32Array;
  readonly discInB: Float32Array;
  readonly discConv1: Conv1dK3Weights;
  readonly discNorm1W: Float32Array;
  readonly discNorm1B: Float32Array;
  readonly discConv2: Conv1dK3Weights;
  readonly discNorm2W: Float32Array;
  readonly discNorm2B: Float32Array;
  readonly discQueries: Float32Array;
  // Graph encoder
  readonly locInW: Float32Array;
  readonly locInB: Float32Array;
  readonly locInNormW: Float32Array;
  readonly locInNormB: Float32Array;
  readonly gcn1: GcnLayerWeights;
  readonly gcn2: GcnLayerWeights;
  // Entity projections
  readonly invProjW: Float32Array;
  readonly invProjB: Float32Array;
  readonly ooProjW: Float32Array;
  readonly ooProjB: Float32Array;
  readonly relicProjW: Float32Array;
  readonly relicProjB: Float32Array;
  readonly folioProjW: Float32Array;
  readonly folioProjB: Float32Array;
  // ResMLP backbone (either untied resBlocks OR weight-tied loopBlock + stepEmb)
  readonly stateInW: Float32Array;
  readonly stateInB: Float32Array;
  readonly stateInNW: Float32Array;
  readonly stateInNB: Float32Array;
  readonly resBlocks: readonly ResBlockWeightsV2[];
  readonly loopBlock: ResBlockWeightsV2 | null;
  readonly stepEmb: Float32Array | null;
  readonly stateOutNW: Float32Array;
  readonly stateOutNB: Float32Array;
  // Value + win prob heads
  readonly valFc1W: Float32Array;
  readonly valFc1B: Float32Array;
  readonly valOutW: Float32Array;
  readonly valOutB: Float32Array;
  readonly winProbOutW: Float32Array;
  readonly winProbOutB: Float32Array;
  // Action pointer head
  readonly actFc1W: Float32Array;
  readonly actFc1B: Float32Array;
  readonly actNormW: Float32Array;
  readonly actNormB: Float32Array;
  readonly actFc2W: Float32Array;
  readonly actFc2B: Float32Array;
  readonly pointerQW: Float32Array;
  readonly pointerQB: Float32Array;
  // Scratch buffers
  readonly scratch: ScratchBuffersV2;
}

export interface LoadCpuStudentV2Options {
  readonly manifestFile?: string;
  readonly fetchFn?: typeof fetch;
}

const DEFAULT_MASKED_LOGIT_FILL = -1e9;
const NUM_LOCATIONS_BOARD = 24;
const NUM_PLAYERS_MAX = 4;
const NUM_OLD_ONE_SLOTS = 7;
const NUM_RELICS_BOARD = 12;
const NUM_FOLIO_SLOTS = 4;
const NUM_HAND_SLOTS = 32;
const NUM_TOWNS_BOARD = 4;

// ---------------------------------------------------------------------------
// Tensor & Sparse Matrix Extraction
// ---------------------------------------------------------------------------

function requireTensorV2(
  tensors: ReadonlyMap<string, Float32Array>,
  name: string,
  expectedLength: number,
): Float32Array {
  const arr = tensors.get(name);
  if (!arr) {
    throw new Error(`V2 CPU Student manifest missing required tensor "${name}".`);
  }
  if (arr.length !== expectedLength) {
    throw new Error(
      `V2 tensor "${name}" length mismatch: expected ${String(expectedLength)}, got ${String(arr.length)}.`,
    );
  }
  return arr;
}

function buildSparseRows(matrix: readonly (readonly number[])[], expectedRows: number, expectedCols: number): SparseRow[] {
  if (matrix.length !== expectedRows) {
    throw new Error(
      `V2 graph matrix row count mismatch: expected ${String(expectedRows)}, got ${String(matrix.length)}.`,
    );
  }
  const rows: SparseRow[] = [];
  for (let r = 0; r < expectedRows; r += 1) {
    const src = matrix[r]!;
    if (src.length !== expectedCols) {
      throw new Error(
        `V2 graph matrix col count mismatch at row ${String(r)}: expected ${String(expectedCols)}, got ${String(src.length)}.`,
      );
    }
    const cols: number[] = [];
    const wts: number[] = [];
    for (let c = 0; c < expectedCols; c += 1) {
      const v = src[c]!;
      if (v !== 0) {
        cols.push(c);
        wts.push(v);
      }
    }
    rows.push({
      cols: Int32Array.from(cols),
      weights: Float32Array.from(wts),
    });
  }
  return rows;
}

function splitConv1dK3(weight: Float32Array, bias: Float32Array, dDisc: number): Conv1dK3Weights {
  // PyTorch Conv1d weight layout: (C_out, C_in, 3) row-major
  const matSize = dDisc * dDisc;
  const k0W = new Float32Array(matSize);
  const k1W = new Float32Array(matSize);
  const k2W = new Float32Array(matSize);
  for (let o = 0; o < dDisc; o += 1) {
    const dstRow = o * dDisc;
    for (let i = 0; i < dDisc; i += 1) {
      const srcBase = (dstRow + i) * 3;
      k0W[dstRow + i] = weight[srcBase + 0]!;
      k1W[dstRow + i] = weight[srcBase + 1]!;
      k2W[dstRow + i] = weight[srcBase + 2]!;
    }
  }
  return { k0W, k1W, k2W, bias };
}

function loadResBlock(
  tensorMap: ReadonlyMap<string, Float32Array>,
  prefix: string,
  dModel: number,
  dFf: number,
): ResBlockWeightsV2 {
  return {
    normW: requireTensorV2(tensorMap, `${prefix}.norm.weight`, dModel),
    normB: requireTensorV2(tensorMap, `${prefix}.norm.bias`, dModel),
    fc1W: requireTensorV2(tensorMap, `${prefix}.fc1.weight`, dFf * dModel),
    fc1B: requireTensorV2(tensorMap, `${prefix}.fc1.bias`, dFf),
    fc2W: requireTensorV2(tensorMap, `${prefix}.fc2.weight`, dModel * dFf),
    fc2B: requireTensorV2(tensorMap, `${prefix}.fc2.bias`, dModel),
  };
}

function loadGcnLayer(
  tensorMap: ReadonlyMap<string, Float32Array>,
  prefix: string,
  dGraph: number,
): GcnLayerWeights {
  return {
    selfW: requireTensorV2(tensorMap, `${prefix}.self_proj.weight`, dGraph * dGraph),
    selfB: requireTensorV2(tensorMap, `${prefix}.self_proj.bias`, dGraph),
    neighW: requireTensorV2(tensorMap, `${prefix}.neigh_proj.weight`, dGraph * dGraph),
    normW: requireTensorV2(tensorMap, `${prefix}.norm.weight`, dGraph),
    normB: requireTensorV2(tensorMap, `${prefix}.norm.bias`, dGraph),
  };
}

/**
 * Decode an exported V2 CPU Student JSON manifest + mixed FP16/FP32 binary
 * into a ready-to-run `LoadedCpuStudentV2Model` supporting BOTH `cpu_student`
 * and `looped_student` architectures.
 */
export function loadCpuStudentV2FromBuffers(
  manifest: CpuStudentV2Manifest,
  weightsBuffer: ArrayBuffer,
): LoadedCpuStudentV2Model {
  if (manifest.format_version !== 2) {
    throw new Error(
      `Unsupported V2 CPU Student format_version: expected 2, got ${String(manifest.format_version)}.`,
    );
  }
  const arch: CpuStudentV2Arch =
    manifest.student_arch === 'looped_student' ? 'looped_student' : 'cpu_student';
  const cfg = manifest.model_config;

  const tensorMap = new Map<string, Float32Array>();
  for (const entry of manifest.tensors) {
    const numel = entry.num_elements ?? entry.shape.reduce((a, b) => a * b, 1);
    if (entry.dtype === 'float16') {
      if (entry.byte_offset + numel * 2 > weightsBuffer.byteLength) {
        throw new Error(`V2 tensor "${entry.name}" exceeds weight buffer size.`);
      }
      tensorMap.set(
        entry.name,
        decodeFloat16ToFloat32(weightsBuffer, entry.byte_offset, numel),
      );
    } else {
      if (entry.byte_offset + numel * 4 > weightsBuffer.byteLength) {
        throw new Error(`V2 tensor "${entry.name}" exceeds weight buffer size.`);
      }
      const view = new DataView(weightsBuffer, entry.byte_offset, numel * 4);
      const arr = new Float32Array(numel);
      for (let i = 0; i < numel; i += 1) {
        arr[i] = view.getFloat32(i * 4, true);
      }
      tensorMap.set(entry.name, arr);
    }
  }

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
    NUM_PLAYERS_MAX * cfg.d_inv_tok +
    NUM_OLD_ONE_SLOTS * cfg.d_oo_tok +
    NUM_RELICS_BOARD * cfg.d_relic_tok +
    NUM_FOLIO_SLOTS * cfg.d_folio_tok +
    cfg.num_disc_queries * cfg.d_disc;

  const actInDim =
    2 * cfg.d_graph +
    cfg.d_inv_tok +
    cfg.d_relic_tok +
    cfg.d_oo_tok +
    6 * de +
    2 * da +
    cfg.act_dense_dim;

  const resBlocks: ResBlockWeightsV2[] = [];
  let loopBlock: ResBlockWeightsV2 | null = null;
  let stepEmb: Float32Array | null = null;
  if (arch === 'looped_student') {
    loopBlock = loadResBlock(tensorMap, 'loop_block', cfg.d_model, cfg.d_ff);
    stepEmb = requireTensorV2(tensorMap, 'step_emb.weight', cfg.num_loops * cfg.d_model);
  } else {
    for (let b = 0; b < cfg.num_res_blocks; b += 1) {
      resBlocks.push(loadResBlock(tensorMap, `res_blocks.${String(b)}`, cfg.d_model, cfg.d_ff));
    }
  }

  const aNormRows = buildSparseRows(
    manifest.graph.a_norm_24x24,
    NUM_LOCATIONS_BOARD,
    NUM_LOCATIONS_BOARD,
  );
  const townPoolRows = buildSparseRows(
    manifest.graph.town_pool_4x24,
    NUM_TOWNS_BOARD,
    NUM_LOCATIONS_BOARD,
  );

  const scratch: ScratchBuffersV2 = {
    handIn: new Float32Array(handInDim),
    handTmp: new Float32Array(cfg.d_hand),
    hHand: new Float32Array(NUM_HAND_SLOTS * cfg.d_hand),
    handScores: new Float32Array(NUM_HAND_SLOTS),
    handPooled: new Float32Array(NUM_PLAYERS_MAX * cfg.d_hand),
    discIn: new Float32Array(discInDim),
    hDisc: new Float32Array(cfg.max_pdisc_len * cfg.d_disc),
    hDiscNext: new Float32Array(cfg.max_pdisc_len * cfg.d_disc),
    discConvTmp: new Float32Array(cfg.d_disc),
    discNormTmp: new Float32Array(cfg.d_disc),
    discValidIdx: new Int32Array(cfg.max_pdisc_len),
    discAttnScores: new Float32Array(cfg.max_pdisc_len),
    discPool: new Float32Array(cfg.num_disc_queries * cfg.d_disc),
    locIn: new Float32Array(locInDim),
    locTmp: new Float32Array(cfg.d_graph),
    hLoc: new Float32Array(NUM_LOCATIONS_BOARD * cfg.d_graph),
    locNeigh: new Float32Array(NUM_LOCATIONS_BOARD * cfg.d_graph),
    locMsg: new Float32Array(cfg.d_graph),
    locNormTmp: new Float32Array(cfg.d_graph),
    invIn: new Float32Array(invInDim),
    hInv: new Float32Array(NUM_PLAYERS_MAX * cfg.d_inv_tok),
    ooIn: new Float32Array(ooInDim),
    hOo: new Float32Array(NUM_OLD_ONE_SLOTS * cfg.d_oo_tok),
    ooBank: new Float32Array(cfg.num_old_ones * cfg.d_oo_tok),
    relicIn: new Float32Array(relicInDim),
    hRelic: new Float32Array(NUM_RELICS_BOARD * cfg.d_relic_tok),
    folioIn: new Float32Array(folioInDim),
    hFolio: new Float32Array(NUM_FOLIO_SLOTS * cfg.d_folio_tok),
    stateFlat: new Float32Array(stateFlatDim),
    h: new Float32Array(cfg.d_model),
    normBuf: new Float32Array(cfg.d_model),
    ffBuf: new Float32Array(cfg.d_ff),
    hState: new Float32Array(cfg.d_model),
    vHidden: new Float32Array(cfg.d_value_hidden),
    scalar1: new Float32Array(1),
    stateQuery: new Float32Array(cfg.d_pointer),
    actionProjW: new Float32Array(cfg.d_action_hidden),
    actIn: new Float32Array(actInDim),
    actH: new Float32Array(cfg.d_action_hidden),
    actNorm: new Float32Array(cfg.d_action_hidden),
  };

  return {
    manifest,
    arch,
    config: cfg,
    pointerScale: 1.0 / Math.sqrt(cfg.d_pointer),
    discScale: 1.0 / Math.sqrt(cfg.d_disc),
    stateFlatDim,
    actInDim,
    aNormRows,
    townPoolRows,
    cardEmb: requireTensorV2(tensorMap, 'card_emb.weight', cfg.num_card_types * de),
    locEmb: requireTensorV2(tensorMap, 'loc_emb.weight', cfg.num_locations * de),
    townEmb: requireTensorV2(tensorMap, 'town_emb.weight', cfg.num_towns * da),
    roleEmb: requireTensorV2(tensorMap, 'role_emb.weight', cfg.num_roles * de),
    ooEmb: requireTensorV2(tensorMap, 'oo_emb.weight', cfg.num_old_ones * de),
    relicEmb: requireTensorV2(tensorMap, 'relic_emb.weight', cfg.num_relics * de),
    waveEmb: requireTensorV2(tensorMap, 'wave_emb.weight', cfg.num_wave_depths * da),
    sdiscRankEmb: requireTensorV2(tensorMap, 'sdisc_rank_emb.weight', cfg.num_summon_ranks * da),
    revStepEmb: requireTensorV2(tensorMap, 'rev_step_emb.weight', 2 * da),
    relicStatusEmb: requireTensorV2(
      tensorMap,
      'relic_status_emb.weight',
      cfg.num_relic_statuses * da,
    ),
    ooSlotEmb: requireTensorV2(tensorMap, 'oo_slot_emb.weight', NUM_OLD_ONE_SLOTS * da),
    folioSlotEmb: requireTensorV2(tensorMap, 'folio_slot_emb.weight', NUM_FOLIO_SLOTS * da),
    relPlayerEmb: requireTensorV2(tensorMap, 'rel_player_emb.weight', cfg.num_rel_players * da),
    diffEmb: requireTensorV2(tensorMap, 'diff_emb.weight', cfg.num_difficulties * da),
    pcountEmb: requireTensorV2(tensorMap, 'pcount_emb.weight', cfg.num_player_counts * da),
    phaseEmb: requireTensorV2(tensorMap, 'phase_emb.weight', cfg.num_phases * da),
    actionTypeEmb: requireTensorV2(tensorMap, 'action_type_emb.weight', cfg.num_action_types * de),
    pdiscPosEmb: requireTensorV2(tensorMap, 'pdisc_pos_emb.weight', cfg.max_pdisc_len * da),
    dreadSegEmb: requireTensorV2(tensorMap, 'dread_seg_emb.weight', cfg.num_dread_segs * da),
    handFcW: requireTensorV2(tensorMap, 'hand_fc.weight', cfg.d_hand * handInDim),
    handFcB: requireTensorV2(tensorMap, 'hand_fc.bias', cfg.d_hand),
    handNormW: requireTensorV2(tensorMap, 'hand_norm.weight', cfg.d_hand),
    handNormB: requireTensorV2(tensorMap, 'hand_norm.bias', cfg.d_hand),
    handGateW: requireTensorV2(tensorMap, 'hand_gate.weight', cfg.d_hand),
    handGateB: requireTensorV2(tensorMap, 'hand_gate.bias', 1),
    discInW: requireTensorV2(tensorMap, 'disc_in.weight', cfg.d_disc * discInDim),
    discInB: requireTensorV2(tensorMap, 'disc_in.bias', cfg.d_disc),
    discConv1: splitConv1dK3(
      requireTensorV2(tensorMap, 'disc_conv1.weight', cfg.d_disc * cfg.d_disc * 3),
      requireTensorV2(tensorMap, 'disc_conv1.bias', cfg.d_disc),
      cfg.d_disc,
    ),
    discNorm1W: requireTensorV2(tensorMap, 'disc_norm1.weight', cfg.d_disc),
    discNorm1B: requireTensorV2(tensorMap, 'disc_norm1.bias', cfg.d_disc),
    discConv2: splitConv1dK3(
      requireTensorV2(tensorMap, 'disc_conv2.weight', cfg.d_disc * cfg.d_disc * 3),
      requireTensorV2(tensorMap, 'disc_conv2.bias', cfg.d_disc),
      cfg.d_disc,
    ),
    discNorm2W: requireTensorV2(tensorMap, 'disc_norm2.weight', cfg.d_disc),
    discNorm2B: requireTensorV2(tensorMap, 'disc_norm2.bias', cfg.d_disc),
    discQueries: requireTensorV2(tensorMap, 'disc_queries', cfg.num_disc_queries * cfg.d_disc),
    locInW: requireTensorV2(tensorMap, 'loc_in.weight', cfg.d_graph * locInDim),
    locInB: requireTensorV2(tensorMap, 'loc_in.bias', cfg.d_graph),
    locInNormW: requireTensorV2(tensorMap, 'loc_in_norm.weight', cfg.d_graph),
    locInNormB: requireTensorV2(tensorMap, 'loc_in_norm.bias', cfg.d_graph),
    gcn1: loadGcnLayer(tensorMap, 'gcn1', cfg.d_graph),
    gcn2: loadGcnLayer(tensorMap, 'gcn2', cfg.d_graph),
    invProjW: requireTensorV2(tensorMap, 'inv_proj.weight', cfg.d_inv_tok * invInDim),
    invProjB: requireTensorV2(tensorMap, 'inv_proj.bias', cfg.d_inv_tok),
    ooProjW: requireTensorV2(tensorMap, 'oo_proj.weight', cfg.d_oo_tok * ooInDim),
    ooProjB: requireTensorV2(tensorMap, 'oo_proj.bias', cfg.d_oo_tok),
    relicProjW: requireTensorV2(tensorMap, 'relic_proj.weight', cfg.d_relic_tok * relicInDim),
    relicProjB: requireTensorV2(tensorMap, 'relic_proj.bias', cfg.d_relic_tok),
    folioProjW: requireTensorV2(tensorMap, 'folio_proj.weight', cfg.d_folio_tok * folioInDim),
    folioProjB: requireTensorV2(tensorMap, 'folio_proj.bias', cfg.d_folio_tok),
    stateInW: requireTensorV2(tensorMap, 'state_in_proj.weight', cfg.d_model * stateFlatDim),
    stateInB: requireTensorV2(tensorMap, 'state_in_proj.bias', cfg.d_model),
    stateInNW: requireTensorV2(tensorMap, 'state_in_norm.weight', cfg.d_model),
    stateInNB: requireTensorV2(tensorMap, 'state_in_norm.bias', cfg.d_model),
    resBlocks,
    loopBlock,
    stepEmb,
    stateOutNW: requireTensorV2(tensorMap, 'state_out_norm.weight', cfg.d_model),
    stateOutNB: requireTensorV2(tensorMap, 'state_out_norm.bias', cfg.d_model),
    valFc1W: requireTensorV2(tensorMap, 'val_fc1.weight', cfg.d_value_hidden * cfg.d_model),
    valFc1B: requireTensorV2(tensorMap, 'val_fc1.bias', cfg.d_value_hidden),
    valOutW: requireTensorV2(tensorMap, 'val_out.weight', cfg.d_value_hidden),
    valOutB: requireTensorV2(tensorMap, 'val_out.bias', 1),
    winProbOutW: requireTensorV2(tensorMap, 'win_prob_out.weight', cfg.d_value_hidden),
    winProbOutB: requireTensorV2(tensorMap, 'win_prob_out.bias', 1),
    actFc1W: requireTensorV2(tensorMap, 'act_fc1.weight', cfg.d_action_hidden * actInDim),
    actFc1B: requireTensorV2(tensorMap, 'act_fc1.bias', cfg.d_action_hidden),
    actNormW: requireTensorV2(tensorMap, 'act_norm.weight', cfg.d_action_hidden),
    actNormB: requireTensorV2(tensorMap, 'act_norm.bias', cfg.d_action_hidden),
    actFc2W: requireTensorV2(tensorMap, 'act_fc2.weight', cfg.d_pointer * cfg.d_action_hidden),
    actFc2B: requireTensorV2(tensorMap, 'act_fc2.bias', cfg.d_pointer),
    pointerQW: requireTensorV2(tensorMap, 'pointer_query.weight', cfg.d_pointer * cfg.d_model),
    pointerQB: requireTensorV2(tensorMap, 'pointer_query.bias', cfg.d_pointer),
    scratch,
  };
}

// ---------------------------------------------------------------------------
// Lazy Browser Fetch Cache (0 KB Cold-Load Impact)
// ---------------------------------------------------------------------------

let cachedV2Model: LoadedCpuStudentV2Model | null = null;
let inflightV2Load: Promise<LoadedCpuStudentV2Model> | null = null;

function resolveDefaultAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai`;
}

export function getCachedCpuStudentV2Model(): LoadedCpuStudentV2Model | null {
  return cachedV2Model;
}

export function isCpuStudentV2Loaded(): boolean {
  return cachedV2Model !== null;
}

export function clearCpuStudentV2Cache(): void {
  cachedV2Model = null;
  inflightV2Load = null;
}

/**
 * Lazy-fetch the compact V2 CPU Student manifest + FP16/FP32 weight binary ONCE
 * on demand and cache the decoded Float32 model in memory.
 *
 * Accepts either `coach_manifest_v2.json` (emitted by `export_v2_web.py`) or
 * `coach_weights_v2.json` as manifest filename.
 */
export async function loadCpuStudentV2Weights(
  baseUrl?: string,
  options: LoadCpuStudentV2Options = {},
): Promise<LoadedCpuStudentV2Model> {
  if (cachedV2Model !== null) {
    return cachedV2Model;
  }
  if (inflightV2Load !== null) {
    return inflightV2Load;
  }

  const fetchFn = options.fetchFn ?? globalThis.fetch;
  if (typeof fetchFn !== 'function') {
    throw new Error('fetch is unavailable in this environment; cannot load V2 CPU Student weights.');
  }

  const cleanBase = (baseUrl ?? resolveDefaultAiBaseUrl()).replace(/\/+$/, '');
  const manifestCandidates = options.manifestFile
    ? [options.manifestFile]
    : ['coach_manifest_v2.json', 'coach_weights_v2.json'];

  inflightV2Load = (async () => {
    try {
      let manifestResp: Response | null = null;
      for (const candidate of manifestCandidates) {
        const resp = await fetchFn(`${cleanBase}/${candidate}`);
        const ct = resp.headers?.get?.('content-type') ?? '';
        if (resp.ok && !ct.includes('text/html')) {
          manifestResp = resp;
          break;
        }
      }
      if (!manifestResp) {
        throw new Error('V2 CPU Student manifest not found.');
      }
      const manifest = (await manifestResp.json()) as CpuStudentV2Manifest;
      if (manifest.format_version !== 2 || !manifest.model_config || !manifest.graph) {
        throw new Error('Invalid V2 CPU Student manifest payload.');
      }
      const weightsFile = manifest.weights_file || 'coach_weights_v2.bin';
      let weightsResp = await fetchFn(`${cleanBase}/${weightsFile}`);
      const wCt = weightsResp.headers?.get?.('content-type') ?? '';
      if ((!weightsResp.ok || wCt.includes('text/html')) && weightsFile !== 'coach_weights_v2.bin') {
        weightsResp = await fetchFn(`${cleanBase}/coach_weights_v2.bin`);
      }
      const finalWCt = weightsResp.headers?.get?.('content-type') ?? '';
      if (!weightsResp.ok || finalWCt.includes('text/html')) {
        throw new Error(
          `Failed to load V2 CPU Student weights "${weightsFile}" (${String(weightsResp.status)} ${weightsResp.statusText}).`,
        );
      }
      const weightsBuffer = await weightsResp.arrayBuffer();
      const loaded = loadCpuStudentV2FromBuffers(manifest, weightsBuffer);
      cachedV2Model = loaded;
      return loaded;
    } finally {
      inflightV2Load = null;
    }
  })();

  return inflightV2Load;
}

// ---------------------------------------------------------------------------
// Fast Zero-Allocation Row-Major Float32 Math Kernels
// ---------------------------------------------------------------------------

function copySlice(
  src: Float32Array,
  srcOffset: number,
  len: number,
  dst: Float32Array,
  dstOffset: number,
): number {
  for (let i = 0; i < len; i += 1) {
    dst[dstOffset + i] = src[srcOffset + i]!;
  }
  return dstOffset + len;
}

function copyEmbedding(
  table: Float32Array,
  index: number,
  embDim: number,
  dst: Float32Array,
  dstOffset: number,
): number {
  return copySlice(table, index * embDim, embDim, dst, dstOffset);
}

function clampInt(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function linearMatVec(
  x: Float32Array,
  xOff: number,
  inDim: number,
  w: Float32Array,
  b: Float32Array | null,
  outDim: number,
  out: Float32Array,
  outOff: number,
): void {
  const lim = inDim - 3;
  for (let o = 0; o < outDim; o += 1) {
    let s0 = b !== null ? b[o]! : 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const row = o * inDim;
    let i = 0;
    for (; i < lim; i += 4) {
      s0 += w[row + i]! * x[xOff + i]!;
      s1 += w[row + i + 1]! * x[xOff + i + 1]!;
      s2 += w[row + i + 2]! * x[xOff + i + 2]!;
      s3 += w[row + i + 3]! * x[xOff + i + 3]!;
    }
    let sum = (s0 + s1) + (s2 + s3);
    for (; i < inDim; i += 1) {
      sum += w[row + i]! * x[xOff + i]!;
    }
    out[outOff + o] = sum;
  }
}

function linearAddMatVec(
  x: Float32Array,
  xOff: number,
  inDim: number,
  w: Float32Array,
  b: Float32Array | null,
  outDim: number,
  acc: Float32Array,
  accOff: number,
): void {
  const lim = inDim - 3;
  for (let o = 0; o < outDim; o += 1) {
    let s0 = b !== null ? b[o]! : 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const row = o * inDim;
    let i = 0;
    for (; i < lim; i += 4) {
      s0 += w[row + i]! * x[xOff + i]!;
      s1 += w[row + i + 1]! * x[xOff + i + 1]!;
      s2 += w[row + i + 2]! * x[xOff + i + 2]!;
      s3 += w[row + i + 3]! * x[xOff + i + 3]!;
    }
    let sum = (s0 + s1) + (s2 + s3);
    for (; i < inDim; i += 1) {
      sum += w[row + i]! * x[xOff + i]!;
    }
    acc[accOff + o] = acc[accOff + o]! + sum;
  }
}

function layerNorm(
  x: Float32Array,
  xOff: number,
  w: Float32Array,
  b: Float32Array,
  dim: number,
  eps: number,
  out: Float32Array,
  outOff: number,
): void {
  let mean = 0;
  for (let i = 0; i < dim; i += 1) {
    mean += x[xOff + i]!;
  }
  mean /= dim;

  let variance = 0;
  for (let i = 0; i < dim; i += 1) {
    const diff = x[xOff + i]! - mean;
    variance += diff * diff;
  }
  variance /= dim;

  const invStd = 1.0 / Math.sqrt(variance + eps);
  for (let i = 0; i < dim; i += 1) {
    out[outOff + i] = (x[xOff + i]! - mean) * invStd * w[i]! + b[i]!;
  }
}

function siluInPlace(x: Float32Array, off: number, dim: number): void {
  for (let i = 0; i < dim; i += 1) {
    const v = x[off + i]!;
    const clamped = v < -40 ? -40 : v > 40 ? 40 : v;
    x[off + i] = v / (1.0 + Math.exp(-clamped));
  }
}

function sigmoidScalar(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-Math.min(x, 60));
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(Math.max(x, -60));
  return z / (1.0 + z);
}

function runGcnLayer(
  hLoc: Float32Array,
  locNeigh: Float32Array,
  locMsg: Float32Array,
  locNormTmp: Float32Array,
  aNormRows: readonly SparseRow[],
  layer: GcnLayerWeights,
  dGraph: number,
  eps: number,
): void {
  // Sparse graph aggregation: locNeigh = a_norm @ hLoc
  locNeigh.fill(0);
  for (let r = 0; r < NUM_LOCATIONS_BOARD; r += 1) {
    const row = aNormRows[r]!;
    const dstOff = r * dGraph;
    const cols = row.cols;
    const wts = row.weights;
    for (let k = 0; k < cols.length; k += 1) {
      const srcOff = cols[k]! * dGraph;
      const w = wts[k]!;
      for (let d = 0; d < dGraph; d += 1) {
        locNeigh[dstOff + d] = locNeigh[dstOff + d]! + w * hLoc[srcOff + d]!;
      }
    }
  }

  for (let r = 0; r < NUM_LOCATIONS_BOARD; r += 1) {
    const off = r * dGraph;
    linearMatVec(hLoc, off, dGraph, layer.selfW, layer.selfB, dGraph, locMsg, 0);
    linearAddMatVec(locNeigh, off, dGraph, layer.neighW, null, dGraph, locMsg, 0);
    layerNorm(locMsg, 0, layer.normW, layer.normB, dGraph, eps, locNormTmp, 0);
    siluInPlace(locNormTmp, 0, dGraph);
    for (let d = 0; d < dGraph; d += 1) {
      hLoc[off + d] = hLoc[off + d]! + locNormTmp[d]!;
    }
  }
}

function runResBlock(
  h: Float32Array,
  normBuf: Float32Array,
  ffBuf: Float32Array,
  blk: ResBlockWeightsV2,
  dModel: number,
  dFf: number,
  eps: number,
): void {
  layerNorm(h, 0, blk.normW, blk.normB, dModel, eps, normBuf, 0);
  linearMatVec(normBuf, 0, dModel, blk.fc1W, blk.fc1B, dFf, ffBuf, 0);
  siluInPlace(ffBuf, 0, dFf);
  linearAddMatVec(ffBuf, 0, dFf, blk.fc2W, blk.fc2B, dModel, h, 0);
}

// ---------------------------------------------------------------------------
// Single-State V2 CPU Forward Pass (1:1 with NumpyCPUStudentV2Inference)
// ---------------------------------------------------------------------------

export function forwardCpuStudentV2(
  model: LoadedCpuStudentV2Model,
  obs: PublicObsV2,
): ForwardRawResult {
  const cfg = model.config;
  const sc = model.scratch;
  const de = cfg.d_ent;
  const da = cfg.d_attr;
  const eps = cfg.layer_norm_eps;
  const maskFill = model.manifest.masked_logit_fill ?? DEFAULT_MASKED_LOGIT_FILL;

  // -------------------------------------------------------------------------
  // 1. Gated Hand Attention Pool per ego-relative investigator (0..3)
  // -------------------------------------------------------------------------
  const dHand = cfg.d_hand;
  const handInDim = de + da + cfg.hand_dense_dim;
  const handCat = obs.hand_cat;
  const handDense = obs.hand_dense;
  const handMask = obs.hand_mask;

  for (let i = 0; i < NUM_HAND_SLOTS; i += 1) {
    if (handMask[i] === 0) continue;
    let off = 0;
    off = copyEmbedding(model.cardEmb, handCat[i * 2 + 0]!, de, sc.handIn, off);
    off = copyEmbedding(model.relPlayerEmb, handCat[i * 2 + 1]!, da, sc.handIn, off);
    copySlice(handDense, i * cfg.hand_dense_dim, cfg.hand_dense_dim, sc.handIn, off);

    const hOff = i * dHand;
    linearMatVec(sc.handIn, 0, handInDim, model.handFcW, model.handFcB, dHand, sc.handTmp, 0);
    layerNorm(sc.handTmp, 0, model.handNormW, model.handNormB, dHand, eps, sc.hHand, hOff);
    siluInPlace(sc.hHand, hOff, dHand);

    let gScore = model.handGateB[0]!;
    for (let d = 0; d < dHand; d += 1) {
      gScore += model.handGateW[d]! * sc.hHand[hOff + d]!;
    }
    sc.handScores[i] = gScore;
  }

  sc.handPooled.fill(0);
  for (let p = 0; p < NUM_PLAYERS_MAX; p += 1) {
    let maxScore = -Infinity;
    let count = 0;
    for (let i = 0; i < NUM_HAND_SLOTS; i += 1) {
      if (handMask[i] !== 0 && handCat[i * 2 + 1] === p) {
        const s = sc.handScores[i]!;
        if (s > maxScore) maxScore = s;
        count += 1;
      }
    }
    if (count === 0) continue;
    let expSum = 0;
    const dstOff = p * dHand;
    for (let i = 0; i < NUM_HAND_SLOTS; i += 1) {
      if (handMask[i] !== 0 && handCat[i * 2 + 1] === p) {
        const w = Math.exp(sc.handScores[i]! - maxScore);
        expSum += w;
        const hOff = i * dHand;
        for (let d = 0; d < dHand; d += 1) {
          sc.handPooled[dstOff + d] = sc.handPooled[dstOff + d]! + w * sc.hHand[hOff + d]!;
        }
      }
    }
    if (expSum > 0) {
      const inv = 1.0 / expSum;
      for (let d = 0; d < dHand; d += 1) {
        sc.handPooled[dstOff + d] = sc.handPooled[dstOff + d]! * inv;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. 2-Layer 1D Conv + 4-Query Temporal Pool over Ordered Player Discard
  // -------------------------------------------------------------------------
  const dDisc = cfg.d_disc;
  const maxPdisc = cfg.max_pdisc_len;
  const discInDim = de + 2 * da;
  const pdiscCat = obs.pdisc_cat;
  const pdiscMask = obs.pdisc_mask;

  let nValidDisc = 0;
  for (let l = 0; l < maxPdisc; l += 1) {
    if (pdiscMask[l] !== 0) {
      sc.discValidIdx[nValidDisc] = l;
      nValidDisc += 1;
    }
  }

  sc.discPool.fill(0);
  if (nValidDisc > 0) {
    sc.hDisc.fill(0);
    for (let v = 0; v < nValidDisc; v += 1) {
      const l = sc.discValidIdx[v]!;
      const cBase = l * 3;
      let off = 0;
      off = copyEmbedding(model.cardEmb, pdiscCat[cBase + 0]!, de, sc.discIn, off);
      off = copyEmbedding(
        model.pdiscPosEmb,
        clampInt(pdiscCat[cBase + 1]!, 0, maxPdisc - 1),
        da,
        sc.discIn,
        off,
      );
      copyEmbedding(
        model.dreadSegEmb,
        clampInt(pdiscCat[cBase + 2]!, 0, cfg.num_dread_segs - 1),
        da,
        sc.discIn,
        off,
      );
      const dstOff = l * dDisc;
      linearMatVec(sc.discIn, 0, discInDim, model.discInW, model.discInB, dDisc, sc.hDisc, dstOff);
      siluInPlace(sc.hDisc, dstOff, dDisc);
    }

    // Residual Conv1d Layer 1 (masked slots remain exact 0.0 -> neighbors untouched)
    sc.hDiscNext.fill(0);
    for (let v = 0; v < nValidDisc; v += 1) {
      const l = sc.discValidIdx[v]!;
      const off = l * dDisc;
      linearMatVec(sc.hDisc, off, dDisc, model.discConv1.k1W, model.discConv1.bias, dDisc, sc.discConvTmp, 0);
      if (l > 0 && pdiscMask[l - 1] !== 0) {
        linearAddMatVec(sc.hDisc, (l - 1) * dDisc, dDisc, model.discConv1.k0W, null, dDisc, sc.discConvTmp, 0);
      }
      if (l + 1 < maxPdisc && pdiscMask[l + 1] !== 0) {
        linearAddMatVec(sc.hDisc, (l + 1) * dDisc, dDisc, model.discConv1.k2W, null, dDisc, sc.discConvTmp, 0);
      }
      layerNorm(sc.discConvTmp, 0, model.discNorm1W, model.discNorm1B, dDisc, eps, sc.discNormTmp, 0);
      siluInPlace(sc.discNormTmp, 0, dDisc);
      for (let d = 0; d < dDisc; d += 1) {
        sc.hDiscNext[off + d] = sc.hDisc[off + d]! + sc.discNormTmp[d]!;
      }
    }

    // Residual Conv1d Layer 2 (read from hDiscNext, write back to hDisc)
    sc.hDisc.fill(0);
    for (let v = 0; v < nValidDisc; v += 1) {
      const l = sc.discValidIdx[v]!;
      const off = l * dDisc;
      linearMatVec(sc.hDiscNext, off, dDisc, model.discConv2.k1W, model.discConv2.bias, dDisc, sc.discConvTmp, 0);
      if (l > 0 && pdiscMask[l - 1] !== 0) {
        linearAddMatVec(sc.hDiscNext, (l - 1) * dDisc, dDisc, model.discConv2.k0W, null, dDisc, sc.discConvTmp, 0);
      }
      if (l + 1 < maxPdisc && pdiscMask[l + 1] !== 0) {
        linearAddMatVec(sc.hDiscNext, (l + 1) * dDisc, dDisc, model.discConv2.k2W, null, dDisc, sc.discConvTmp, 0);
      }
      layerNorm(sc.discConvTmp, 0, model.discNorm2W, model.discNorm2B, dDisc, eps, sc.discNormTmp, 0);
      siluInPlace(sc.discNormTmp, 0, dDisc);
      for (let d = 0; d < dDisc; d += 1) {
        sc.hDisc[off + d] = sc.hDiscNext[off + d]! + sc.discNormTmp[d]!;
      }
    }

    // 4-Query Dot-Product Attention Pool over valid discard positions
    const qScale = model.discScale;
    for (let q = 0; q < cfg.num_disc_queries; q += 1) {
      const qOff = q * dDisc;
      let maxS = -Infinity;
      for (let v = 0; v < nValidDisc; v += 1) {
        const lOff = sc.discValidIdx[v]! * dDisc;
        let dot = 0;
        for (let d = 0; d < dDisc; d += 1) {
          dot += model.discQueries[qOff + d]! * sc.hDisc[lOff + d]!;
        }
        const s = dot * qScale;
        sc.discAttnScores[v] = s;
        if (s > maxS) maxS = s;
      }
      let expSum = 0;
      for (let v = 0; v < nValidDisc; v += 1) {
        const w = Math.exp(sc.discAttnScores[v]! - maxS);
        expSum += w;
        const lOff = sc.discValidIdx[v]! * dDisc;
        for (let d = 0; d < dDisc; d += 1) {
          sc.discPool[qOff + d] = sc.discPool[qOff + d]! + w * sc.hDisc[lOff + d]!;
        }
      }
      if (expSum > 0) {
        const inv = 1.0 / expSum;
        for (let d = 0; d < dDisc; d += 1) {
          sc.discPool[qOff + d] = sc.discPool[qOff + d]! * inv;
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. 2-Layer Maine Graph Convolution over 24 Locations
  // -------------------------------------------------------------------------
  const dGraph = cfg.d_graph;
  const locInDim = de + 4 * da + cfg.loc_dense_dim;
  const locCat = obs.loc_cat;
  const locDense = obs.loc_dense;

  for (let r = 0; r < NUM_LOCATIONS_BOARD; r += 1) {
    const cBase = r * 5;
    let off = 0;
    off = copyEmbedding(model.locEmb, locCat[cBase + 0]!, de, sc.locIn, off);
    off = copyEmbedding(model.townEmb, locCat[cBase + 1]!, da, sc.locIn, off);
    off = copyEmbedding(model.waveEmb, locCat[cBase + 2]!, da, sc.locIn, off);
    off = copyEmbedding(model.sdiscRankEmb, locCat[cBase + 3]!, da, sc.locIn, off);
    off = copyEmbedding(model.revStepEmb, locCat[cBase + 4]!, da, sc.locIn, off);
    copySlice(locDense, r * cfg.loc_dense_dim, cfg.loc_dense_dim, sc.locIn, off);

    const hOff = r * dGraph;
    linearMatVec(sc.locIn, 0, locInDim, model.locInW, model.locInB, dGraph, sc.locTmp, 0);
    layerNorm(sc.locTmp, 0, model.locInNormW, model.locInNormB, dGraph, eps, sc.hLoc, hOff);
    siluInPlace(sc.hLoc, hOff, dGraph);
  }

  runGcnLayer(sc.hLoc, sc.locNeigh, sc.locMsg, sc.locNormTmp, model.aNormRows, model.gcn1, dGraph, eps);
  runGcnLayer(sc.hLoc, sc.locNeigh, sc.locMsg, sc.locNormTmp, model.aNormRows, model.gcn2, dGraph, eps);

  // -------------------------------------------------------------------------
  // 4. Investigators (4), Old Ones (7), Relics (12), Folio (4), Global
  // -------------------------------------------------------------------------
  const dInv = cfg.d_inv_tok;
  const invInDim = 3 * de + 2 * da + cfg.inv_dense_dim + dHand;
  const invCat = obs.inv_cat;
  const invDense = obs.inv_dense;
  for (let p = 0; p < NUM_PLAYERS_MAX; p += 1) {
    const cBase = p * 5;
    let off = 0;
    off = copyEmbedding(model.roleEmb, invCat[cBase + 0]!, de, sc.invIn, off);
    off = copyEmbedding(model.locEmb, invCat[cBase + 1]!, de, sc.invIn, off);
    off = copyEmbedding(model.townEmb, invCat[cBase + 2]!, da, sc.invIn, off);
    off = copyEmbedding(model.relPlayerEmb, invCat[cBase + 3]!, da, sc.invIn, off);
    off = copyEmbedding(model.locEmb, invCat[cBase + 4]!, de, sc.invIn, off);
    off = copySlice(invDense, p * cfg.inv_dense_dim, cfg.inv_dense_dim, sc.invIn, off);
    copySlice(sc.handPooled, p * dHand, dHand, sc.invIn, off);

    const hOff = p * dInv;
    linearMatVec(sc.invIn, 0, invInDim, model.invProjW, model.invProjB, dInv, sc.hInv, hOff);
    siluInPlace(sc.hInv, hOff, dInv);
  }

  const dOo = cfg.d_oo_tok;
  const ooInDim = da + de + cfg.oo_dense_dim;
  const ooCat = obs.oo_cat;
  const ooDense = obs.oo_dense;
  for (let s = 0; s < NUM_OLD_ONE_SLOTS; s += 1) {
    const cBase = s * 2;
    let off = 0;
    off = copyEmbedding(model.ooSlotEmb, ooCat[cBase + 0]!, da, sc.ooIn, off);
    off = copyEmbedding(model.ooEmb, ooCat[cBase + 1]!, de, sc.ooIn, off);
    copySlice(ooDense, s * cfg.oo_dense_dim, cfg.oo_dense_dim, sc.ooIn, off);

    const hOff = s * dOo;
    linearMatVec(sc.ooIn, 0, ooInDim, model.ooProjW, model.ooProjB, dOo, sc.hOo, hOff);
    siluInPlace(sc.hOo, hOff, dOo);
  }

  const dRelic = cfg.d_relic_tok;
  const relicInDim = de + da + cfg.relic_dense_dim;
  const rCat = obs.relic_cat;
  const rDense = obs.relic_dense;
  for (let r = 0; r < NUM_RELICS_BOARD; r += 1) {
    const cBase = r * 2;
    let off = 0;
    off = copyEmbedding(model.relicEmb, rCat[cBase + 0]!, de, sc.relicIn, off);
    off = copyEmbedding(model.relicStatusEmb, rCat[cBase + 1]!, da, sc.relicIn, off);
    copySlice(rDense, r * cfg.relic_dense_dim, cfg.relic_dense_dim, sc.relicIn, off);

    const hOff = r * dRelic;
    linearMatVec(sc.relicIn, 0, relicInDim, model.relicProjW, model.relicProjB, dRelic, sc.hRelic, hOff);
    siluInPlace(sc.hRelic, hOff, dRelic);
  }

  const dFolio = cfg.d_folio_tok;
  const folioInDim = de + da + 1;
  const fCat = obs.folio_cat;
  const fMask = obs.folio_mask;
  for (let f = 0; f < NUM_FOLIO_SLOTS; f += 1) {
    const cBase = f * 2;
    let off = 0;
    off = copyEmbedding(model.cardEmb, fCat[cBase + 0]!, de, sc.folioIn, off);
    off = copyEmbedding(model.folioSlotEmb, fCat[cBase + 1]!, da, sc.folioIn, off);
    sc.folioIn[off] = fMask[f] !== 0 ? 1.0 : 0.0;

    const hOff = f * dFolio;
    linearMatVec(sc.folioIn, 0, folioInDim, model.folioProjW, model.folioProjB, dFolio, sc.hFolio, hOff);
    siluInPlace(sc.hFolio, hOff, dFolio);
  }

  // Assemble flat state vector directly into sc.stateFlat
  let sfOff = 0;
  const gCat = obs.global_cat;
  sfOff = copyEmbedding(model.diffEmb, gCat[0]!, da, sc.stateFlat, sfOff);
  sfOff = copyEmbedding(model.pcountEmb, gCat[1]!, da, sc.stateFlat, sfOff);
  sfOff = copyEmbedding(model.phaseEmb, gCat[2]!, da, sc.stateFlat, sfOff);
  sfOff = copyEmbedding(model.relPlayerEmb, gCat[3]!, da, sc.stateFlat, sfOff);
  sfOff = copySlice(obs.global_dense, 0, cfg.global_dense_dim, sc.stateFlat, sfOff);

  // loc_mean (dGraph) and loc_max (dGraph)
  const meanOff = sfOff;
  const maxOff = sfOff + dGraph;
  const inv24 = 1.0 / NUM_LOCATIONS_BOARD;
  for (let d = 0; d < dGraph; d += 1) {
    let sum = sc.hLoc[d]!;
    let mx = sum;
    for (let r = 1; r < NUM_LOCATIONS_BOARD; r += 1) {
      const v = sc.hLoc[r * dGraph + d]!;
      sum += v;
      if (v > mx) mx = v;
    }
    sc.stateFlat[meanOff + d] = sum * inv24;
    sc.stateFlat[maxOff + d] = mx;
  }
  sfOff += 2 * dGraph;

  // town_means (4 * dGraph) via manifest town_pool_4x24
  for (let t = 0; t < NUM_TOWNS_BOARD; t += 1) {
    const row = model.townPoolRows[t]!;
    const cols = row.cols;
    const wts = row.weights;
    for (let d = 0; d < dGraph; d += 1) {
      let sum = 0;
      for (let k = 0; k < cols.length; k += 1) {
        sum += wts[k]! * sc.hLoc[cols[k]! * dGraph + d]!;
      }
      sc.stateFlat[sfOff + d] = sum;
    }
    sfOff += dGraph;
  }

  sfOff = copySlice(sc.hInv, 0, sc.hInv.length, sc.stateFlat, sfOff);
  sfOff = copySlice(sc.hOo, 0, sc.hOo.length, sc.stateFlat, sfOff);
  sfOff = copySlice(sc.hRelic, 0, sc.hRelic.length, sc.stateFlat, sfOff);
  sfOff = copySlice(sc.hFolio, 0, sc.hFolio.length, sc.stateFlat, sfOff);
  copySlice(sc.discPool, 0, sc.discPool.length, sc.stateFlat, sfOff);

  // -------------------------------------------------------------------------
  // 5. Pre-Norm ResMLP Backbone (CPUStudentV2 untied OR LoopedCPUStudentV2 tied)
  // -------------------------------------------------------------------------
  const dModel = cfg.d_model;
  const dFf = cfg.d_ff;
  linearMatVec(sc.stateFlat, 0, model.stateFlatDim, model.stateInW, model.stateInB, dModel, sc.normBuf, 0);
  layerNorm(sc.normBuf, 0, model.stateInNW, model.stateInNB, dModel, eps, sc.h, 0);

  if (model.arch === 'looped_student' && model.loopBlock !== null && model.stepEmb !== null) {
    const stepW = model.stepEmb;
    for (let s = 0; s < cfg.num_loops; s += 1) {
      const sOff = s * dModel;
      for (let d = 0; d < dModel; d += 1) {
        sc.h[d] = sc.h[d]! + stepW[sOff + d]!;
      }
      runResBlock(sc.h, sc.normBuf, sc.ffBuf, model.loopBlock, dModel, dFf, eps);
    }
  } else {
    for (let b = 0; b < model.resBlocks.length; b += 1) {
      runResBlock(sc.h, sc.normBuf, sc.ffBuf, model.resBlocks[b]!, dModel, dFf, eps);
    }
  }
  layerNorm(sc.h, 0, model.stateOutNW, model.stateOutNB, dModel, eps, sc.hState, 0);

  // -------------------------------------------------------------------------
  // 6. Value & Calibrated Win-Probability Heads
  // -------------------------------------------------------------------------
  linearMatVec(sc.hState, 0, dModel, model.valFc1W, model.valFc1B, cfg.d_value_hidden, sc.vHidden, 0);
  siluInPlace(sc.vHidden, 0, cfg.d_value_hidden);

  linearMatVec(sc.vHidden, 0, cfg.d_value_hidden, model.valOutW, model.valOutB, 1, sc.scalar1, 0);
  const value = sc.scalar1[0]!;

  linearMatVec(sc.vHidden, 0, cfg.d_value_hidden, model.winProbOutW, model.winProbOutB, 1, sc.scalar1, 0);
  const winProb = sigmoidScalar(sc.scalar1[0]!);

  // -------------------------------------------------------------------------
  // 7. Entity-Gathering Sparse Action Pointer Head (Algebraically Fused)
  // -------------------------------------------------------------------------
  const legalMask = obs.legal_mask;
  const kCount = legalMask.length;
  const logits = new Float32Array(kCount);
  const probs = new Float32Array(kCount);
  logits.fill(maskFill);

  if (kCount === 0) {
    return { logits, probs, value, winProb };
  }

  // Scatter revealed Old Ones into ooBank indexed by old_one_id (0..11; 12=unrevealed stays zero)
  sc.ooBank.fill(0);
  for (let slot = 0; slot < NUM_OLD_ONE_SLOTS; slot += 1) {
    const oid = ooCat[slot * 2 + 1]!;
    if (oid >= 0 && oid < cfg.num_old_ones - 1) {
      copySlice(sc.hOo, slot * dOo, dOo, sc.ooBank, oid * dOo);
    }
  }

  // Precompute fused pointer projection: projW = actFc2W^T @ stateQuery, projB = dot(actFc2B, stateQuery)
  const dActH = cfg.d_action_hidden;
  const dPtr = cfg.d_pointer;
  linearMatVec(sc.hState, 0, dModel, model.pointerQW, model.pointerQB, dPtr, sc.stateQuery, 0);

  const projW = sc.actionProjW;
  projW.fill(0);
  let projB = 0;
  for (let p = 0; p < dPtr; p += 1) {
    const q = sc.stateQuery[p]!;
    projB += model.actFc2B[p]! * q;
    const row = p * dActH;
    for (let m = 0; m < dActH; m += 1) {
      projW[m] = projW[m]! + model.actFc2W[row + m]! * q;
    }
  }

  const actCat = obs.act_cat;
  const actDense = obs.act_dense;
  const actDenseDim = cfg.act_dense_dim;
  const dActHLim = dActH - 3;
  let maxLogit = -Infinity;
  let validCount = 0;

  for (let k = 0; k < kCount; k += 1) {
    if (legalMask[k] === 0) continue;
    validCount += 1;

    const cBase = k * 8;
    const actType = actCat[cBase + 0]!;
    const loc1 = actCat[cBase + 1]!;
    const town = actCat[cBase + 2]!;
    const relP = actCat[cBase + 3]!;
    const role = actCat[cBase + 4]!;
    const relic = actCat[cBase + 5]!;
    const oldOne = actCat[cBase + 6]!;
    const loc2 = actCat[cBase + 7]!;

    let aOff = 0;
    // Contextualized entity gathers (padded sentinels copy zeros)
    if (loc1 >= 0 && loc1 < NUM_LOCATIONS_BOARD) {
      aOff = copySlice(sc.hLoc, loc1 * dGraph, dGraph, sc.actIn, aOff);
    } else {
      sc.actIn.fill(0, aOff, aOff + dGraph);
      aOff += dGraph;
    }
    if (loc2 >= 0 && loc2 < NUM_LOCATIONS_BOARD) {
      aOff = copySlice(sc.hLoc, loc2 * dGraph, dGraph, sc.actIn, aOff);
    } else {
      sc.actIn.fill(0, aOff, aOff + dGraph);
      aOff += dGraph;
    }
    if (relP >= 0 && relP < NUM_PLAYERS_MAX) {
      aOff = copySlice(sc.hInv, relP * dInv, dInv, sc.actIn, aOff);
    } else {
      sc.actIn.fill(0, aOff, aOff + dInv);
      aOff += dInv;
    }
    if (relic >= 0 && relic < NUM_RELICS_BOARD) {
      aOff = copySlice(sc.hRelic, relic * dRelic, dRelic, sc.actIn, aOff);
    } else {
      sc.actIn.fill(0, aOff, aOff + dRelic);
      aOff += dRelic;
    }
    if (oldOne >= 0 && oldOne < cfg.num_old_ones) {
      aOff = copySlice(sc.ooBank, oldOne * dOo, dOo, sc.actIn, aOff);
    } else {
      sc.actIn.fill(0, aOff, aOff + dOo);
      aOff += dOo;
    }

    // Static action categorical embeddings
    aOff = copyEmbedding(model.actionTypeEmb, actType, de, sc.actIn, aOff);
    aOff = copyEmbedding(model.locEmb, loc1, de, sc.actIn, aOff);
    aOff = copyEmbedding(model.townEmb, town, da, sc.actIn, aOff);
    aOff = copyEmbedding(model.relPlayerEmb, relP, da, sc.actIn, aOff);
    aOff = copyEmbedding(model.roleEmb, role, de, sc.actIn, aOff);
    aOff = copyEmbedding(model.relicEmb, relic, de, sc.actIn, aOff);
    aOff = copyEmbedding(model.ooEmb, oldOne, de, sc.actIn, aOff);
    aOff = copyEmbedding(model.locEmb, loc2, de, sc.actIn, aOff);
    copySlice(actDense, k * actDenseDim, actDenseDim, sc.actIn, aOff);

    linearMatVec(sc.actIn, 0, model.actInDim, model.actFc1W, model.actFc1B, dActH, sc.actH, 0);
    layerNorm(sc.actH, 0, model.actNormW, model.actNormB, dActH, eps, sc.actNorm, 0);
    siluInPlace(sc.actNorm, 0, dActH);

    let s0 = projB;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let m = 0;
    for (; m < dActHLim; m += 4) {
      s0 += sc.actNorm[m]! * projW[m]!;
      s1 += sc.actNorm[m + 1]! * projW[m + 1]!;
      s2 += sc.actNorm[m + 2]! * projW[m + 2]!;
      s3 += sc.actNorm[m + 3]! * projW[m + 3]!;
    }
    let dot = (s0 + s1) + (s2 + s3);
    for (; m < dActH; m += 1) {
      dot += sc.actNorm[m]! * projW[m]!;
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
