/**
 * Zero-Dependency Pure-TypeScript Browser Inference Engine for `CatanCPUStudent`
 * (~2.17M params, < 4.5 MB mixed-precision FP16 binary, < 4 ms pure JS latency).
 *
 * Strictly isolated inside `src/catan/ai/` (zero cross-game imports,
 * zero static weight bundles, 0 KB cold load until invoked).
 * Mirrors `rl_catan/model/cpu_student_catan.py` and `NumpyCatanCPUStudentInference` 1:1.
 */

import { CATAN_BOARD_TOPOLOGY } from '../engine/board';
import {
  ACT_CAT_DIM,
  ACT_DENSE_DIM,
  EDGE_CAT_DIM,
  EDGE_DENSE_DIM,
  GLOBAL_DENSE_DIM,
  HEX_ADJ_MATRIX,
  HEX_CAT_DIM,
  HEX_DENSE_DIM,
  HIST_CAT_DIM,
  HIST_DENSE_DIM,
  HIST_MAX_LEN,
  MAX_PLAYERS,
  NUM_EDGES,
  NUM_HEXES,
  NUM_VERTICES,
  PLAYER_CAT_DIM,
  PLAYER_DENSE_DIM,
  VERTEX_ADJ_MATRIX,
  VTX_CAT_DIM,
  VTX_DENSE_DIM,
  type FeaturizedCatanState,
} from './featurizer';

export const DEFAULT_CATAN_COACH_MANIFEST_FILE = 'catan_coach_manifest.json';
export const DEFAULT_CATAN_COACH_WEIGHTS_FILE = 'catan_coach_weights.bin';
const MASKED_LOGIT_FILL = -1e9;

export interface CatanCpuStudentModelConfig {
  readonly d_ent: number;
  readonly d_attr: number;
  readonly d_hex: number;
  readonly d_vtx: number;
  readonly d_edge: number;
  readonly d_player: number;
  readonly d_hist: number;
  readonly num_hist_queries: number;
  readonly d_model: number;
  readonly d_ff: number;
  readonly num_res_blocks: number;
  readonly d_action_hidden: number;
  readonly d_pointer: number;
  readonly d_value_hidden: number;
  readonly layer_norm_eps: number;
}

export interface CatanCpuStudentTensorMeta {
  readonly dtype: 'float16' | 'float32';
  readonly shape: readonly number[];
  readonly offset: number;
  readonly byteLength: number;
}

export interface CatanCpuStudentManifest {
  readonly format: 'catan_cpu_student_v1';
  readonly arch: 'cpu_student_catan';
  readonly weightsFile: string;
  readonly byteLength: number;
  readonly sha256?: string;
  readonly paramCount: number;
  readonly modelConfig: CatanCpuStudentModelConfig;
  readonly tensors: Readonly<Record<string, CatanCpuStudentTensorMeta>>;
}

export interface LoadedCatanCpuStudent {
  readonly manifest: CatanCpuStudentManifest;
  readonly config: CatanCpuStudentModelConfig;
  readonly tensors: Readonly<Record<string, Float32Array>>;
}

export interface CatanNeuralForwardOutput {
  readonly logits: Float32Array;
  readonly probs: Float32Array;
  readonly value: number;
  readonly winLogit: number;
  readonly winProb: number;
}

export interface LoadCatanCpuStudentOptions {
  readonly baseUrl?: string;
  readonly manifestFile?: string;
  readonly fetchFn?: typeof fetch;
}

// ---------------------------------------------------------------------------
// Static Normalized Graph Matrices (Exact 1:1 with `build_student_graph_matrices`)
// ---------------------------------------------------------------------------

function buildNormalizedAdjacency(adj: Int32Array, n: number): Float32Array {
  const aHat = new Float32Array(n * n);
  const deg = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    let d = 0;
    for (let j = 0; j < n; j += 1) {
      const v = (i === j ? 1 : 0) + (adj[i * n + j]! !== 0 ? 1 : 0);
      aHat[i * n + j] = v;
      d += v;
    }
    deg[i] = Math.pow(Math.max(d, 1e-6), -0.5);
  }
  const out = new Float32Array(n * n);
  for (let i = 0; i < n; i += 1) {
    const di = deg[i]!;
    for (let j = 0; j < n; j += 1) {
      out[i * n + j] = di * aHat[i * n + j]! * deg[j]!;
    }
  }
  return out;
}

function buildStaticStudentTopology(): {
  readonly hexANorm: Float32Array;
  readonly vtxANorm: Float32Array;
  readonly vtxEdgePool: Float32Array;
  readonly edgeVertsU: Int32Array;
  readonly edgeVertsW: Int32Array;
} {
  const hexANorm = buildNormalizedAdjacency(HEX_ADJ_MATRIX, NUM_HEXES);
  const vtxANorm = buildNormalizedAdjacency(VERTEX_ADJ_MATRIX, NUM_VERTICES);
  const vtxEdgePool = new Float32Array(NUM_VERTICES * NUM_EDGES);
  for (let v = 0; v < NUM_VERTICES; v += 1) {
    const inc = CATAN_BOARD_TOPOLOGY.vertices[v]!.incidentEdgeIndices;
    const w = 1.0 / Math.max(inc.length, 1);
    for (const e of inc) {
      vtxEdgePool[v * NUM_EDGES + e] = w;
    }
  }
  const edgeVertsU = new Int32Array(NUM_EDGES);
  const edgeVertsW = new Int32Array(NUM_EDGES);
  for (let e = 0; e < NUM_EDGES; e += 1) {
    const [u, w] = CATAN_BOARD_TOPOLOGY.edges[e]!.vertices;
    edgeVertsU[e] = u;
    edgeVertsW[e] = w;
  }
  return { hexANorm, vtxANorm, vtxEdgePool, edgeVertsU, edgeVertsW };
}

const STUDENT_TOPO = buildStaticStudentTopology();

// ---------------------------------------------------------------------------
// IEEE-754 Float16 Decoder & Binary Weight Parser
// ---------------------------------------------------------------------------

export function decodeFloat16ToFloat32(src: Uint16Array): Float32Array {
  const n = src.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const h = src[i]!;
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      out[i] = frac === 0 ? (sign < 0 ? -0 : 0) : sign * Math.pow(2, -14) * (frac / 1024);
    } else if (exp === 31) {
      out[i] = frac === 0 ? sign * Infinity : NaN;
    } else {
      out[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
  }
  return out;
}

export function parseCatanCpuStudentWeights(
  manifest: CatanCpuStudentManifest,
  weightsBuffer: ArrayBuffer,
): LoadedCatanCpuStudent {
  if (manifest.format !== 'catan_cpu_student_v1') {
    throw new Error(`Unsupported Catan CPU student manifest format: ${String(manifest.format)}`);
  }
  if (weightsBuffer.byteLength < manifest.byteLength) {
    throw new Error(
      `Catan CPU student binary truncated: expected ${manifest.byteLength} bytes, got ${weightsBuffer.byteLength}`,
    );
  }

  const tensors: Record<string, Float32Array> = {};
  const viewBytes = new Uint8Array(weightsBuffer);
  for (const [name, meta] of Object.entries(manifest.tensors)) {
    const expectedElems = meta.shape.reduce((acc, s) => acc * s, 1);
    if (meta.offset < 0 || meta.offset + meta.byteLength > weightsBuffer.byteLength) {
      throw new Error(`Tensor ${name} exceeds binary buffer bounds`);
    }
    if (meta.dtype === 'float16') {
      const slice = viewBytes.slice(meta.offset, meta.offset + meta.byteLength);
      const u16 = new Uint16Array(slice.buffer, slice.byteOffset, meta.byteLength / 2);
      if (u16.length !== expectedElems) {
        throw new Error(`Tensor ${name} element count mismatch`);
      }
      tensors[name] = decodeFloat16ToFloat32(u16);
    } else {
      const slice = viewBytes.slice(meta.offset, meta.offset + meta.byteLength);
      const f32 = new Float32Array(slice.buffer, slice.byteOffset, meta.byteLength / 4);
      if (f32.length !== expectedElems) {
        throw new Error(`Tensor ${name} element count mismatch`);
      }
      tensors[name] = f32;
    }
  }

  return {
    manifest,
    config: manifest.modelConfig,
    tensors,
  };
}

// ---------------------------------------------------------------------------
// Lazy Network Loader (0 KB Cold Load)
// ---------------------------------------------------------------------------

function resolveDefaultCatanAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai/catan`;
}

let cachedCpuStudent: LoadedCatanCpuStudent | null = null;
let inflightCpuStudent: Promise<LoadedCatanCpuStudent | null> | null = null;

export function getCachedCatanCpuStudent(): LoadedCatanCpuStudent | null {
  return cachedCpuStudent;
}

export function clearCatanCpuStudentCache(): void {
  cachedCpuStudent = null;
  inflightCpuStudent = null;
}

export async function loadCatanCpuStudentWeights(
  options: LoadCatanCpuStudentOptions = {},
): Promise<LoadedCatanCpuStudent | null> {
  if (cachedCpuStudent !== null) return cachedCpuStudent;
  if (inflightCpuStudent !== null) return inflightCpuStudent;

  inflightCpuStudent = (async (): Promise<LoadedCatanCpuStudent | null> => {
    try {
      const fetchFn = options.fetchFn ?? globalThis.fetch;
      if (typeof fetchFn !== 'function') return null;

      const base = (options.baseUrl ?? resolveDefaultCatanAiBaseUrl()).replace(/\/+$/, '');
      const manifestUrl = `${base}/${options.manifestFile ?? DEFAULT_CATAN_COACH_MANIFEST_FILE}`;
      const mResp = await fetchFn(manifestUrl);
      if (!mResp.ok) return null;
      const mCt = mResp.headers?.get?.('content-type') ?? '';
      if (mCt.includes('text/html')) return null;

      const manifest = (await mResp.json()) as CatanCpuStudentManifest;
      if (!manifest || manifest.format !== 'catan_cpu_student_v1') return null;

      const weightsUrl = `${base}/${manifest.weightsFile || DEFAULT_CATAN_COACH_WEIGHTS_FILE}`;
      const wResp = await fetchFn(weightsUrl);
      if (!wResp.ok) return null;
      const wCt = wResp.headers?.get?.('content-type') ?? '';
      if (wCt.includes('text/html')) return null;

      const buf = await wResp.arrayBuffer();
      const loaded = parseCatanCpuStudentWeights(manifest, buf);
      cachedCpuStudent = loaded;
      return loaded;
    } catch {
      return null;
    } finally {
      inflightCpuStudent = null;
    }
  })();

  return inflightCpuStudent;
}

// ---------------------------------------------------------------------------
// Fast Pure-Float32 Neural Primitives
// ---------------------------------------------------------------------------

function siluVal(x: number): number {
  const c = x < -40 ? -40 : x > 40 ? 40 : x;
  return x / (1 + Math.exp(-c));
}

function sigmoidVal(x: number): number {
  const c = x < -40 ? -40 : x > 40 ? 40 : x;
  return 1 / (1 + Math.exp(-c));
}

function reqTensor(tensors: Readonly<Record<string, Float32Array>>, name: string): Float32Array {
  const t = tensors[name];
  if (!t) throw new Error(`Missing Catan CPU student tensor: ${name}`);
  return t;
}

function copyEmbedding(
  dst: Float32Array,
  dstOff: number,
  table: Float32Array,
  idx: number,
  dim: number,
): void {
  const srcOff = idx * dim;
  for (let i = 0; i < dim; i += 1) {
    dst[dstOff + i] = table[srcOff + i]!;
  }
}

function linearRows(
  x: Float32Array,
  rows: number,
  inDim: number,
  weight: Float32Array,
  bias: Float32Array | null,
  outDim: number,
  applySilu: boolean,
): Float32Array {
  const out = new Float32Array(rows * outDim);
  const inEnd4 = inDim & ~3;
  for (let r = 0; r < rows; r += 1) {
    const xBase = r * inDim;
    const oBase = r * outDim;
    for (let o = 0; o < outDim; o += 1) {
      let acc = bias !== null ? bias[o]! : 0;
      const wBase = o * inDim;
      let i = 0;
      for (; i < inEnd4; i += 4) {
        acc +=
          x[xBase + i]! * weight[wBase + i]! +
          x[xBase + i + 1]! * weight[wBase + i + 1]! +
          x[xBase + i + 2]! * weight[wBase + i + 2]! +
          x[xBase + i + 3]! * weight[wBase + i + 3]!;
      }
      for (; i < inDim; i += 1) {
        acc += x[xBase + i]! * weight[wBase + i]!;
      }
      out[oBase + o] = applySilu ? siluVal(acc) : acc;
    }
  }
  return out;
}

function matmulMatrix(
  a: Float32Array,
  m: number,
  k: number,
  b: Float32Array,
  n: number,
): Float32Array {
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i += 1) {
    const aBase = i * k;
    const oBase = i * n;
    for (let p = 0; p < k; p += 1) {
      const av = a[aBase + p]!;
      if (av === 0) continue;
      const bBase = p * n;
      for (let j = 0; j < n; j += 1) {
        out[oBase + j] = out[oBase + j]! + av * b[bBase + j]!;
      }
    }
  }
  return out;
}

function layerNormRowsInPlace(
  x: Float32Array,
  rows: number,
  dim: number,
  weight: Float32Array,
  bias: Float32Array,
  eps: number,
): void {
  for (let r = 0; r < rows; r += 1) {
    const base = r * dim;
    let sum = 0;
    for (let i = 0; i < dim; i += 1) sum += x[base + i]!;
    const mean = sum / dim;
    let sq = 0;
    for (let i = 0; i < dim; i += 1) {
      const d = x[base + i]! - mean;
      sq += d * d;
    }
    const invStd = 1 / Math.sqrt(sq / dim + eps);
    for (let i = 0; i < dim; i += 1) {
      x[base + i] = (x[base + i]! - mean) * invStd * weight[i]! + bias[i]!;
    }
  }
}

function graphConvForward(
  h: Float32Array,
  nodes: number,
  dim: number,
  aNorm: Float32Array,
  tensors: Readonly<Record<string, Float32Array>>,
  prefix: string,
  eps: number,
): Float32Array {
  const neigh = matmulMatrix(aNorm, nodes, nodes, h, dim);
  const selfW = reqTensor(tensors, `${prefix}.self_proj.weight`);
  const selfB = reqTensor(tensors, `${prefix}.self_proj.bias`);
  const neighW = reqTensor(tensors, `${prefix}.neigh_proj.weight`);
  const normW = reqTensor(tensors, `${prefix}.norm.weight`);
  const normB = reqTensor(tensors, `${prefix}.norm.bias`);

  const comb = new Float32Array(nodes * dim);
  for (let n = 0; n < nodes; n += 1) {
    const hBase = n * dim;
    const cBase = n * dim;
    for (let o = 0; o < dim; o += 1) {
      let acc = selfB[o]!;
      const wBase = o * dim;
      for (let i = 0; i < dim; i += 1) {
        acc += h[hBase + i]! * selfW[wBase + i]! + neigh[hBase + i]! * neighW[wBase + i]!;
      }
      comb[cBase + o] = acc;
    }
  }
  layerNormRowsInPlace(comb, nodes, dim, normW, normB, eps);
  const out = new Float32Array(nodes * dim);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = h[i]! + siluVal(comb[i]!);
  }
  return out;
}

function conv1dK3P1ResidualMasked(
  hs: Float32Array,
  tLen: number,
  dim: number,
  mask: Uint8Array,
  weight: Float32Array,
  bias: Float32Array,
): Float32Array {
  const out = new Float32Array(tLen * dim);
  // Pre-split (out, in, 3) into 3 contiguous (out, in) slices for cache-friendly inner loops
  const stride = dim * 3;
  for (let t = 0; t < tLen; t += 1) {
    if (mask[t] === 0) continue;
    const oBase = t * dim;
    const hasPrev = t > 0 && mask[t - 1] !== 0;
    const hasNext = t + 1 < tLen && mask[t + 1] !== 0;
    const prevBase = (t - 1) * dim;
    const curBase = t * dim;
    const nextBase = (t + 1) * dim;
    for (let oc = 0; oc < dim; oc += 1) {
      let acc = bias[oc]!;
      const ocOff = oc * stride;
      for (let ic = 0; ic < dim; ic += 1) {
        const wOff = ocOff + ic * 3;
        acc += hs[curBase + ic]! * weight[wOff + 1]!;
        if (hasPrev) acc += hs[prevBase + ic]! * weight[wOff]!;
        if (hasNext) acc += hs[nextBase + ic]! * weight[wOff + 2]!;
      }
      out[oBase + oc] = hs[oBase + oc]! + siluVal(acc);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Exact `CatanCPUStudent` B=1 Forward Pass
// ---------------------------------------------------------------------------

export function forwardCatanCpuStudent(
  loaded: LoadedCatanCpuStudent,
  obs: FeaturizedCatanState,
): CatanNeuralForwardOutput {
  const w = loaded.tensors;
  const cfg = loaded.config;
  const de = cfg.d_ent;
  const da = cfg.d_attr;
  const eps = cfg.layer_norm_eps;

  const relOwnerEmb = reqTensor(w, 'rel_owner_emb.weight');

  // 1. 72 Edges -> (72, d_edge) + pool into 54 vertices
  const edgeInDim = da + da + 2 + EDGE_DENSE_DIM;
  const edgeInBuf = new Float32Array(NUM_EDGES * edgeInDim);
  const edgeIdEmb = reqTensor(w, 'edge_id_emb.weight');
  for (let e = 0; e < NUM_EDGES; e += 1) {
    let off = e * edgeInDim;
    const cBase = e * EDGE_CAT_DIM;
    const dBase = e * EDGE_DENSE_DIM;
    copyEmbedding(edgeInBuf, off, edgeIdEmb, obs.edge_cat[cBase + 0]!, da);
    off += da;
    copyEmbedding(edgeInBuf, off, relOwnerEmb, obs.edge_cat[cBase + 1]!, da);
    off += da;
    edgeInBuf[off++] = obs.edge_cat[cBase + 2]!;
    edgeInBuf[off++] = obs.edge_cat[cBase + 3]!;
    for (let i = 0; i < EDGE_DENSE_DIM; i += 1) {
      edgeInBuf[off++] = obs.edge_dense[dBase + i]!;
    }
  }
  const eH = linearRows(
    edgeInBuf,
    NUM_EDGES,
    edgeInDim,
    reqTensor(w, 'edge_in.weight'),
    reqTensor(w, 'edge_in.bias'),
    cfg.d_edge,
    true,
  );
  const vECtx = matmulMatrix(STUDENT_TOPO.vtxEdgePool, NUM_VERTICES, NUM_EDGES, eH, cfg.d_edge);

  // 2. 19 Hexes 2L Graph Conv -> (19, d_hex)
  const hexInDim = de + da + da + 1 + HEX_DENSE_DIM;
  const hexInBuf = new Float32Array(NUM_HEXES * hexInDim);
  const hexIdEmb = reqTensor(w, 'hex_id_emb.weight');
  const terrainEmb = reqTensor(w, 'terrain_emb.weight');
  const tokenEmb = reqTensor(w, 'token_emb.weight');
  for (let h = 0; h < NUM_HEXES; h += 1) {
    let off = h * hexInDim;
    const cBase = h * HEX_CAT_DIM;
    const dBase = h * HEX_DENSE_DIM;
    copyEmbedding(hexInBuf, off, hexIdEmb, obs.hex_cat[cBase + 0]!, de);
    off += de;
    copyEmbedding(hexInBuf, off, terrainEmb, obs.hex_cat[cBase + 1]!, da);
    off += da;
    copyEmbedding(hexInBuf, off, tokenEmb, obs.hex_cat[cBase + 2]!, da);
    off += da;
    hexInBuf[off++] = obs.hex_cat[cBase + 3]!;
    for (let i = 0; i < HEX_DENSE_DIM; i += 1) {
      hexInBuf[off++] = obs.hex_dense[dBase + i]!;
    }
  }
  let hG = linearRows(
    hexInBuf,
    NUM_HEXES,
    hexInDim,
    reqTensor(w, 'hex_in.weight'),
    reqTensor(w, 'hex_in.bias'),
    cfg.d_hex,
    true,
  );
  hG = graphConvForward(hG, NUM_HEXES, cfg.d_hex, STUDENT_TOPO.hexANorm, w, 'hex_gc1', eps);
  hG = graphConvForward(hG, NUM_HEXES, cfg.d_hex, STUDENT_TOPO.hexANorm, w, 'hex_gc2', eps);

  // 3. 54 Vertices 2L Graph Conv -> (54, d_vtx)
  const vtxInDim = de + da * 3 + 1 + VTX_DENSE_DIM + cfg.d_edge;
  const vtxInBuf = new Float32Array(NUM_VERTICES * vtxInDim);
  const vtxIdEmb = reqTensor(w, 'vtx_id_emb.weight');
  const bldgEmb = reqTensor(w, 'bldg_emb.weight');
  const harborEmb = reqTensor(w, 'harbor_emb.weight');
  for (let v = 0; v < NUM_VERTICES; v += 1) {
    let off = v * vtxInDim;
    const cBase = v * VTX_CAT_DIM;
    const dBase = v * VTX_DENSE_DIM;
    const ecBase = v * cfg.d_edge;
    copyEmbedding(vtxInBuf, off, vtxIdEmb, obs.vtx_cat[cBase + 0]!, de);
    off += de;
    copyEmbedding(vtxInBuf, off, relOwnerEmb, obs.vtx_cat[cBase + 1]!, da);
    off += da;
    copyEmbedding(vtxInBuf, off, bldgEmb, obs.vtx_cat[cBase + 2]!, da);
    off += da;
    copyEmbedding(vtxInBuf, off, harborEmb, obs.vtx_cat[cBase + 3]!, da);
    off += da;
    vtxInBuf[off++] = obs.vtx_cat[cBase + 4]!;
    for (let i = 0; i < VTX_DENSE_DIM; i += 1) {
      vtxInBuf[off++] = obs.vtx_dense[dBase + i]!;
    }
    for (let i = 0; i < cfg.d_edge; i += 1) {
      vtxInBuf[off++] = vECtx[ecBase + i]!;
    }
  }
  let vG = linearRows(
    vtxInBuf,
    NUM_VERTICES,
    vtxInDim,
    reqTensor(w, 'vtx_in.weight'),
    reqTensor(w, 'vtx_in.bias'),
    cfg.d_vtx,
    true,
  );
  vG = graphConvForward(vG, NUM_VERTICES, cfg.d_vtx, STUDENT_TOPO.vtxANorm, w, 'vtx_gc1', eps);
  vG = graphConvForward(vG, NUM_VERTICES, cfg.d_vtx, STUDENT_TOPO.vtxANorm, w, 'vtx_gc2', eps);

  // 4. 4 Players -> (4, d_player)
  const playerInDim = da + 3 + PLAYER_DENSE_DIM;
  const playerInBuf = new Float32Array(MAX_PLAYERS * playerInDim);
  for (let p = 0; p < MAX_PLAYERS; p += 1) {
    let off = p * playerInDim;
    const cBase = p * PLAYER_CAT_DIM;
    const dBase = p * PLAYER_DENSE_DIM;
    copyEmbedding(playerInBuf, off, relOwnerEmb, obs.player_cat[cBase + 0]!, da);
    off += da;
    playerInBuf[off++] = obs.player_cat[cBase + 1]!;
    playerInBuf[off++] = obs.player_cat[cBase + 2]!;
    playerInBuf[off++] = obs.player_cat[cBase + 3]!;
    for (let i = 0; i < PLAYER_DENSE_DIM; i += 1) {
      playerInBuf[off++] = obs.player_dense[dBase + i]!;
    }
  }
  const pH = linearRows(
    playerInBuf,
    MAX_PLAYERS,
    playerInDim,
    reqTensor(w, 'player_in.weight'),
    reqTensor(w, 'player_in.bias'),
    cfg.d_player,
    true,
  );

  // 5. 32 Ordered Public History -> 2L 1D-Conv + 4-Query Temporal Attention Pool
  const histInDim = da * 4 + HIST_DENSE_DIM;
  const histInBuf = new Float32Array(HIST_MAX_LEN * histInDim);
  const histKindEmb = reqTensor(w, 'hist_kind_emb.weight');
  const histC2Emb = reqTensor(w, 'hist_c2_emb.weight');
  const histC3Emb = reqTensor(w, 'hist_c3_emb.weight');
  let hasHist = false;
  for (let t = 0; t < HIST_MAX_LEN; t += 1) {
    if (obs.hist_mask[t] !== 0) hasHist = true;
    let off = t * histInDim;
    const cBase = t * HIST_CAT_DIM;
    const dBase = t * HIST_DENSE_DIM;
    copyEmbedding(histInBuf, off, histKindEmb, obs.hist_cat[cBase + 0]!, da);
    off += da;
    copyEmbedding(histInBuf, off, relOwnerEmb, obs.hist_cat[cBase + 1]!, da);
    off += da;
    copyEmbedding(histInBuf, off, histC2Emb, obs.hist_cat[cBase + 2]!, da);
    off += da;
    copyEmbedding(histInBuf, off, histC3Emb, obs.hist_cat[cBase + 3]!, da);
    off += da;
    for (let i = 0; i < HIST_DENSE_DIM; i += 1) {
      histInBuf[off++] = obs.hist_dense[dBase + i]!;
    }
  }
  let hs = linearRows(
    histInBuf,
    HIST_MAX_LEN,
    histInDim,
    reqTensor(w, 'hist_in.weight'),
    reqTensor(w, 'hist_in.bias'),
    cfg.d_hist,
    true,
  );
  for (let t = 0; t < HIST_MAX_LEN; t += 1) {
    if (obs.hist_mask[t] === 0) {
      hs.fill(0, t * cfg.d_hist, (t + 1) * cfg.d_hist);
    }
  }
  hs = conv1dK3P1ResidualMasked(
    hs,
    HIST_MAX_LEN,
    cfg.d_hist,
    obs.hist_mask,
    reqTensor(w, 'hist_conv1.weight'),
    reqTensor(w, 'hist_conv1.bias'),
  );
  hs = conv1dK3P1ResidualMasked(
    hs,
    HIST_MAX_LEN,
    cfg.d_hist,
    obs.hist_mask,
    reqTensor(w, 'hist_conv2.weight'),
    reqTensor(w, 'hist_conv2.bias'),
  );
  layerNormRowsInPlace(
    hs,
    HIST_MAX_LEN,
    cfg.d_hist,
    reqTensor(w, 'hist_norm.weight'),
    reqTensor(w, 'hist_norm.bias'),
    eps,
  );
  for (let t = 0; t < HIST_MAX_LEN; t += 1) {
    if (obs.hist_mask[t] === 0) {
      hs.fill(0, t * cfg.d_hist, (t + 1) * cfg.d_hist);
    }
  }

  const histPooled = new Float32Array(cfg.num_hist_queries * cfg.d_hist);
  if (hasHist) {
    const histQueries = reqTensor(w, 'hist_queries');
    const invSqrtH = 1 / Math.sqrt(cfg.d_hist);
    const scores = new Float32Array(HIST_MAX_LEN);
    const weights = new Float32Array(HIST_MAX_LEN);
    for (let q = 0; q < cfg.num_hist_queries; q += 1) {
      const qBase = q * cfg.d_hist;
      let maxS = -Infinity;
      for (let t = 0; t < HIST_MAX_LEN; t += 1) {
        if (obs.hist_mask[t] === 0) {
          scores[t] = MASKED_LOGIT_FILL;
          continue;
        }
        let dot = 0;
        const hBase = t * cfg.d_hist;
        for (let i = 0; i < cfg.d_hist; i += 1) {
          dot += hs[hBase + i]! * histQueries[qBase + i]!;
        }
        const sVal = dot * invSqrtH;
        scores[t] = sVal;
        if (sVal > maxS) maxS = sVal;
      }
      let sumE = 0;
      for (let t = 0; t < HIST_MAX_LEN; t += 1) {
        if (obs.hist_mask[t] === 0) {
          weights[t] = 0;
          continue;
        }
        const e = Math.exp(scores[t]! - maxS);
        weights[t] = e;
        sumE += e;
      }
      const invSum = 1 / Math.max(sumE, 1e-12);
      for (let t = 0; t < HIST_MAX_LEN; t += 1) {
        const wt = weights[t]! * invSum;
        if (wt === 0) continue;
        const hBase = t * cfg.d_hist;
        for (let i = 0; i < cfg.d_hist; i += 1) {
          histPooled[qBase + i] = histPooled[qBase + i]! + wt * hs[hBase + i]!;
        }
      }
    }
  }

  // 6. Pool + Global + 4-Block Pre-Norm ResMLP Trunk
  const gInDim = 2 + da * 3 + GLOBAL_DENSE_DIM;
  const trunkInDim =
    cfg.d_hex * 2 +
    cfg.d_vtx * 2 +
    cfg.d_edge * 2 +
    cfg.d_player * MAX_PLAYERS +
    cfg.num_hist_queries * cfg.d_hist +
    gInDim;
  const trunkVec = new Float32Array(trunkInDim);
  let cursor = 0;

  const appendMeanMax = (arr: Float32Array, rows: number, dim: number): void => {
    for (let d = 0; d < dim; d += 1) {
      let s = 0;
      let m = -Infinity;
      for (let r = 0; r < rows; r += 1) {
        const v = arr[r * dim + d]!;
        s += v;
        if (v > m) m = v;
      }
      trunkVec[cursor + d] = s / rows;
      trunkVec[cursor + dim + d] = m;
    }
    cursor += dim * 2;
  };
  appendMeanMax(hG, NUM_HEXES, cfg.d_hex);
  appendMeanMax(vG, NUM_VERTICES, cfg.d_vtx);
  appendMeanMax(eH, NUM_EDGES, cfg.d_edge);
  trunkVec.set(pH, cursor);
  cursor += pH.length;
  trunkVec.set(histPooled, cursor);
  cursor += histPooled.length;

  trunkVec[cursor++] = obs.global_cat[0]!;
  trunkVec[cursor++] = obs.global_cat[1]!;
  copyEmbedding(trunkVec, cursor, reqTensor(w, 'phase_emb.weight'), obs.global_cat[2]!, da);
  cursor += da;
  copyEmbedding(trunkVec, cursor, reqTensor(w, 'prompt_emb.weight'), obs.global_cat[3]!, da);
  cursor += da;
  copyEmbedding(trunkVec, cursor, relOwnerEmb, obs.global_cat[4]!, da);
  cursor += da;
  for (let i = 0; i < GLOBAL_DENSE_DIM; i += 1) {
    trunkVec[cursor++] = obs.global_dense[i]!;
  }

  const s = linearRows(
    trunkVec,
    1,
    trunkInDim,
    reqTensor(w, 'trunk_in.weight'),
    reqTensor(w, 'trunk_in.bias'),
    cfg.d_model,
    true,
  );
  const sNormBuf = new Float32Array(cfg.d_model);
  for (let b = 0; b < cfg.num_res_blocks; b += 1) {
    sNormBuf.set(s);
    layerNormRowsInPlace(
      sNormBuf,
      1,
      cfg.d_model,
      reqTensor(w, `res_blocks.${b}.norm.weight`),
      reqTensor(w, `res_blocks.${b}.norm.bias`),
      eps,
    );
    const h1 = linearRows(
      sNormBuf,
      1,
      cfg.d_model,
      reqTensor(w, `res_blocks.${b}.fc1.weight`),
      reqTensor(w, `res_blocks.${b}.fc1.bias`),
      cfg.d_ff,
      true,
    );
    const h2 = linearRows(
      h1,
      1,
      cfg.d_ff,
      reqTensor(w, `res_blocks.${b}.fc2.weight`),
      reqTensor(w, `res_blocks.${b}.fc2.bias`),
      cfg.d_model,
      false,
    );
    for (let i = 0; i < cfg.d_model; i += 1) {
      s[i] = s[i]! + h2[i]!;
    }
  }
  layerNormRowsInPlace(
    s,
    1,
    cfg.d_model,
    reqTensor(w, 'trunk_norm.weight'),
    reqTensor(w, 'trunk_norm.bias'),
    eps,
  );

  // 7. Entity-Gathering Pointer Head
  const kCount = obs.legal_mask.length;
  const logits = new Float32Array(kCount);
  const probs = new Float32Array(kCount);
  logits.fill(MASKED_LOGIT_FILL);

  const pq = linearRows(
    s,
    1,
    cfg.d_model,
    reqTensor(w, 'pointer_query.weight'),
    reqTensor(w, 'pointer_query.bias'),
    cfg.d_pointer,
    false,
  );
  const actTypeEmb = reqTensor(w, 'act_type_emb.weight');
  const actRes1Emb = reqTensor(w, 'act_res1_emb.weight');
  const actRes2Emb = reqTensor(w, 'act_res2_emb.weight');
  const actRelEmb = reqTensor(w, 'act_rel_emb.weight');
  const actFc1W = reqTensor(w, 'act_fc1.weight');
  const actFc1B = reqTensor(w, 'act_fc1.bias');
  const stateToActW = reqTensor(w, 'state_to_act.weight');
  const stateActCtx = linearRows(s, 1, cfg.d_model, stateToActW, null, cfg.d_action_hidden, false);
  const actFc2W = reqTensor(w, 'act_fc2.weight');
  const actFc2B = reqTensor(w, 'act_fc2.bias');
  const actNormW = reqTensor(w, 'act_norm.weight');
  const actNormB = reqTensor(w, 'act_norm.bias');
  const actBiasW = reqTensor(w, 'act_bias.weight');
  const actBiasB = reqTensor(w, 'act_bias.bias');

  const actInDim =
    de + da * 3 + ACT_DENSE_DIM + cfg.d_hex + cfg.d_vtx + (cfg.d_edge + cfg.d_vtx) + cfg.d_player;
  const aInSingle = new Float32Array(actInDim);
  const invSqrtP = 1 / Math.sqrt(cfg.d_pointer);

  let maxLogit = -Infinity;
  let validCount = 0;

  for (let k = 0; k < kCount; k += 1) {
    if (obs.legal_mask[k] === 0) continue;
    aInSingle.fill(0);
    let off = 0;
    const cBase = k * ACT_CAT_DIM;
    const dBase = k * ACT_DENSE_DIM;
    const ac0 = obs.act_cat[cBase + 0]!;
    const acHex = obs.act_cat[cBase + 1]!;
    const acVtx = obs.act_cat[cBase + 2]!;
    const acEdge = obs.act_cat[cBase + 3]!;
    const acR1 = obs.act_cat[cBase + 4]!;
    const acR2 = obs.act_cat[cBase + 5]!;
    const acRel = obs.act_cat[cBase + 6]!;

    copyEmbedding(aInSingle, off, actTypeEmb, ac0, de);
    off += de;
    copyEmbedding(aInSingle, off, actRes1Emb, acR1, da);
    off += da;
    copyEmbedding(aInSingle, off, actRes2Emb, acR2, da);
    off += da;
    copyEmbedding(aInSingle, off, actRelEmb, acRel, da);
    off += da;
    for (let i = 0; i < ACT_DENSE_DIM; i += 1) {
      aInSingle[off++] = obs.act_dense[dBase + i]!;
    }
    if (acHex >= 0 && acHex < NUM_HEXES) {
      const src = acHex * cfg.d_hex;
      for (let i = 0; i < cfg.d_hex; i += 1) aInSingle[off + i] = hG[src + i]!;
    }
    off += cfg.d_hex;

    if (acVtx >= 0 && acVtx < NUM_VERTICES) {
      const src = acVtx * cfg.d_vtx;
      for (let i = 0; i < cfg.d_vtx; i += 1) aInSingle[off + i] = vG[src + i]!;
    }
    off += cfg.d_vtx;

    if (acEdge >= 0 && acEdge < NUM_EDGES) {
      const eSrc = acEdge * cfg.d_edge;
      for (let i = 0; i < cfg.d_edge; i += 1) aInSingle[off + i] = eH[eSrc + i]!;
      const uSrc = STUDENT_TOPO.edgeVertsU[acEdge]! * cfg.d_vtx;
      const wSrc = STUDENT_TOPO.edgeVertsW[acEdge]! * cfg.d_vtx;
      for (let i = 0; i < cfg.d_vtx; i += 1) {
        aInSingle[off + cfg.d_edge + i] = 0.5 * (vG[uSrc + i]! + vG[wSrc + i]!);
      }
    }
    off += cfg.d_edge + cfg.d_vtx;

    if (acRel >= 0 && acRel < MAX_PLAYERS) {
      const src = acRel * cfg.d_player;
      for (let i = 0; i < cfg.d_player; i += 1) aInSingle[off + i] = pH[src + i]!;
    }

    const a1Pre = linearRows(aInSingle, 1, actInDim, actFc1W, actFc1B, cfg.d_action_hidden, false);
    for (let i = 0; i < cfg.d_action_hidden; i += 1) {
      a1Pre[i] = siluVal(a1Pre[i]! + stateActCtx[i]!);
    }
    const a2 = linearRows(a1Pre, 1, cfg.d_action_hidden, actFc2W, actFc2B, cfg.d_pointer, false);
    layerNormRowsInPlace(a2, 1, cfg.d_pointer, actNormW, actNormB, eps);

    let dot = 0;
    let bDot = actBiasB[0]!;
    for (let i = 0; i < cfg.d_pointer; i += 1) {
      dot += a2[i]! * pq[i]!;
      bDot += a2[i]! * actBiasW[i]!;
    }
    const logit = dot * invSqrtP + bDot;
    logits[k] = logit;
    if (logit > maxLogit) maxLogit = logit;
    validCount += 1;
  }

  if (validCount > 0) {
    let sumExp = 0;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      const e = Math.exp(Math.max(-40, logits[k]! - maxLogit));
      probs[k] = e;
      sumExp += e;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 1 / validCount;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      probs[k] = probs[k]! * invSum;
    }
  }

  // Value & Calibrated Win-Probability Heads
  const valH = linearRows(
    s,
    1,
    cfg.d_model,
    reqTensor(w, 'val_fc1.weight'),
    reqTensor(w, 'val_fc1.bias'),
    cfg.d_value_hidden,
    true,
  );
  const value = linearRows(
    valH,
    1,
    cfg.d_value_hidden,
    reqTensor(w, 'val_out.weight'),
    reqTensor(w, 'val_out.bias'),
    1,
    false,
  )[0]!;

  const winH = linearRows(
    s,
    1,
    cfg.d_model,
    reqTensor(w, 'win_fc1.weight'),
    reqTensor(w, 'win_fc1.bias'),
    cfg.d_value_hidden,
    true,
  );
  const winLogit = linearRows(
    winH,
    1,
    cfg.d_value_hidden,
    reqTensor(w, 'win_out.weight'),
    reqTensor(w, 'win_out.bias'),
    1,
    false,
  )[0]!;

  return {
    logits,
    probs,
    value,
    winLogit,
    winProb: sigmoidVal(winLogit),
  };
}
