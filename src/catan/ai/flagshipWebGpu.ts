/**
 * Opt-In Lazy WebGPU ONNX Inference Loader for `CatanFlagshipTransformer` (~14.3M params).
 *
 * ZERO COLD-LOAD & ZERO CROSS-GAME ISOLATION GUARANTEE:
 * - Zero cross-game imports (strictly isolated inside `src/catan/ai/`).
 * - Never statically imports `onnxruntime-web` (0 KB added to Vite bundle).
 * - Invoked ONLY when the user opts into `"Heavy AI (WebGPU)"`.
 * - Gracefully detects `navigator.gpu` + adapter + `catan_flagship_webgpu.onnx`
 *   and falls back cleanly with a human-friendly reason when unavailable.
 */

import {
  ACT_CAT_DIM,
  ACT_DENSE_DIM,
  EDGE_CAT_DIM,
  EDGE_DENSE_DIM,
  GLOBAL_CAT_DIM,
  GLOBAL_DENSE_DIM,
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
  VTX_CAT_DIM,
  VTX_DENSE_DIM,
  type FeaturizedCatanState,
} from './featurizer';
import type { CatanNeuralForwardOutput } from './cpuStudent';

export const DEFAULT_CATAN_FLAGSHIP_ONNX_FILE = 'catan_flagship_webgpu.onnx';
export const DEFAULT_CATAN_ORT_WEBGPU_MODULE_URL =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs';

const MASKED_LOGIT_FILL = -1e9;

export interface CatanNavigatorGpuLike {
  requestAdapter?: () => Promise<unknown | null>;
}

export type CatanOrtTensorData = Float32Array | Int32Array | Uint8Array;
export type CatanOrtTensorType = 'float32' | 'int32' | 'bool';

export interface CatanOrtTensorLike {
  readonly type?: string;
  readonly data: ArrayLike<number>;
  readonly dims?: readonly number[];
}

export interface CatanOrtInferenceSessionLike {
  run(feeds: Record<string, CatanOrtTensorLike>): Promise<Record<string, CatanOrtTensorLike>>;
  release?: () => Promise<void> | void;
}

export interface CatanOrtWebRuntimeLike {
  readonly Tensor: new (
    type: CatanOrtTensorType,
    data: CatanOrtTensorData,
    dims: readonly number[],
  ) => CatanOrtTensorLike;
  readonly InferenceSession: {
    create(
      modelBufferOrUrl: ArrayBuffer | Uint8Array | string,
      options?: {
        readonly executionProviders?: readonly string[];
        readonly graphOptimizationLevel?: string;
      },
    ): Promise<CatanOrtInferenceSessionLike>;
  };
}

export interface LoadedCatanFlagshipWebGpu {
  readonly provider: 'webgpu';
  readonly modelUrl: string;
  readonly ort: CatanOrtWebRuntimeLike;
  readonly session: CatanOrtInferenceSessionLike;
  readonly dispose: () => Promise<void>;
}

export type CatanFlagshipWebGpuLoadResult =
  | {
      readonly ok: true;
      readonly status: 'webgpu';
      readonly model: LoadedCatanFlagshipWebGpu;
    }
  | {
      readonly ok: false;
      readonly status: 'webgpu_unavailable';
      readonly reason: string;
    };

export interface LoadCatanFlagshipWebGpuOptions {
  readonly baseUrl?: string;
  readonly modelFile?: string;
  readonly ortModuleUrl?: string;
  readonly fetchFn?: typeof fetch;
  readonly navigatorGpu?: CatanNavigatorGpuLike | null;
  readonly ortLoader?: () => Promise<CatanOrtWebRuntimeLike | null>;
}

function resolveDefaultCatanAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai/catan`;
}

function getDefaultNavigatorGpu(): CatanNavigatorGpuLike | null {
  if (typeof navigator === 'undefined') return null;
  const gpu = (navigator as { readonly gpu?: unknown }).gpu;
  if (typeof gpu === 'object' && gpu !== null) {
    return gpu as CatanNavigatorGpuLike;
  }
  return null;
}

export async function detectCatanWebGpuAvailability(
  navigatorGpu: CatanNavigatorGpuLike | null = getDefaultNavigatorGpu(),
): Promise<{ readonly available: boolean; readonly reason: string | null }> {
  if (!navigatorGpu) {
    return {
      available: false,
      reason: 'WebGPU is not supported by this browser - using Fast CPU Coach.',
    };
  }
  if (typeof navigatorGpu.requestAdapter !== 'function') {
    return {
      available: false,
      reason: 'WebGPU adapter API is unavailable - using Fast CPU Coach.',
    };
  }
  try {
    const adapter = await navigatorGpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        reason: 'No WebGPU graphics adapter was detected - using Fast CPU Coach.',
      };
    }
    return { available: true, reason: null };
  } catch {
    return {
      available: false,
      reason: 'WebGPU initialization failed - using Fast CPU Coach.',
    };
  }
}

function isValidCatanOrtRuntime(candidate: unknown): candidate is CatanOrtWebRuntimeLike {
  if (typeof candidate !== 'object' || candidate === null) return false;
  const obj = candidate as {
    readonly Tensor?: unknown;
    readonly InferenceSession?: { readonly create?: unknown };
  };
  return (
    typeof obj.Tensor === 'function' &&
    typeof obj.InferenceSession?.create === 'function'
  );
}

async function resolveCatanOrtRuntime(
  options: LoadCatanFlagshipWebGpuOptions,
): Promise<CatanOrtWebRuntimeLike | null> {
  if (options.ortLoader) {
    const loaded = await options.ortLoader();
    return isValidCatanOrtRuntime(loaded) ? loaded : null;
  }
  const globalOrt = (globalThis as { readonly ort?: unknown }).ort;
  if (isValidCatanOrtRuntime(globalOrt)) return globalOrt;

  const moduleUrl = options.ortModuleUrl ?? DEFAULT_CATAN_ORT_WEBGPU_MODULE_URL;
  try {
    const imported: unknown = await import(/* @vite-ignore */ moduleUrl);
    if (isValidCatanOrtRuntime(imported)) return imported;
    if (
      typeof imported === 'object' &&
      imported !== null &&
      'default' in imported &&
      isValidCatanOrtRuntime((imported as { readonly default?: unknown }).default)
    ) {
      return (imported as { readonly default: CatanOrtWebRuntimeLike }).default;
    }
    return null;
  } catch {
    return null;
  }
}

let cachedCatanFlagship: LoadedCatanFlagshipWebGpu | null = null;
let inflightCatanFlagship: Promise<CatanFlagshipWebGpuLoadResult> | null = null;

export function getCachedCatanFlagshipWebGpu(): LoadedCatanFlagshipWebGpu | null {
  return cachedCatanFlagship;
}

export async function clearCatanFlagshipWebGpuCache(): Promise<void> {
  const prev = cachedCatanFlagship;
  cachedCatanFlagship = null;
  inflightCatanFlagship = null;
  if (prev) {
    try {
      await prev.dispose();
    } catch {
      // Ignore teardown errors.
    }
  }
}

export async function loadCatanFlagshipWebGpuModel(
  options: LoadCatanFlagshipWebGpuOptions = {},
): Promise<CatanFlagshipWebGpuLoadResult> {
  if (cachedCatanFlagship !== null) {
    return { ok: true, status: 'webgpu', model: cachedCatanFlagship };
  }
  if (inflightCatanFlagship !== null) {
    return inflightCatanFlagship;
  }

  inflightCatanFlagship = (async (): Promise<CatanFlagshipWebGpuLoadResult> => {
    try {
      const gpuCheck = await detectCatanWebGpuAvailability(
        options.navigatorGpu !== undefined ? options.navigatorGpu : getDefaultNavigatorGpu(),
      );
      if (!gpuCheck.available) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: gpuCheck.reason ?? 'WebGPU unavailable - using Fast CPU Coach.',
        };
      }

      const fetchFn = options.fetchFn ?? globalThis.fetch;
      if (typeof fetchFn !== 'function') {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'Network fetch unavailable for WebGPU Flagship - using Fast CPU Coach.',
        };
      }

      const base = (options.baseUrl ?? resolveDefaultCatanAiBaseUrl()).replace(/\/+$/, '');
      const modelFile = options.modelFile ?? DEFAULT_CATAN_FLAGSHIP_ONNX_FILE;
      const modelUrl = `${base}/${modelFile}`;

      const resp = await fetchFn(modelUrl);
      if (!resp.ok) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: `Heavy AI model (${modelFile}) not available yet - using Fast CPU Coach.`,
        };
      }
      const ct = resp.headers?.get?.('content-type') ?? '';
      if (ct.includes('text/html')) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: `Heavy AI model (${modelFile}) not deployed - using Fast CPU Coach.`,
        };
      }

      const modelBuf = await resp.arrayBuffer();
      if (modelBuf.byteLength < 64) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'Heavy AI model file is empty or corrupt - using Fast CPU Coach.',
        };
      }

      const ort = await resolveCatanOrtRuntime(options);
      if (!ort) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'ONNX WebGPU runtime could not be loaded - using Fast CPU Coach.',
        };
      }

      const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });

      const loaded: LoadedCatanFlagshipWebGpu = {
        provider: 'webgpu',
        modelUrl,
        ort,
        session,
        dispose: async () => {
          if (typeof session.release === 'function') {
            await session.release();
          }
        },
      };
      cachedCatanFlagship = loaded;
      return { ok: true, status: 'webgpu', model: loaded };
    } catch {
      return {
        ok: false,
        status: 'webgpu_unavailable',
        reason: 'WebGPU Flagship failed to initialize - using Fast CPU Coach.',
      };
    } finally {
      inflightCatanFlagship = null;
    }
  })();

  return inflightCatanFlagship;
}

/**
 * Build the exact 16-tensor ONNX feed dictionary matching
 * `rl_catan/export/export_catan_web.py:export_catan_flagship_onnx` (`B=1`, dynamic `K >= 1`).
 */
export function buildCatanFlagshipOnnxFeeds(
  ort: CatanOrtWebRuntimeLike,
  obs: FeaturizedCatanState,
): { readonly feeds: Record<string, CatanOrtTensorLike>; readonly kCount: number } {
  const Tensor = ort.Tensor;
  const rawK = obs.legal_mask.length;
  const k = Math.max(1, rawK);

  const actCat = rawK > 0 ? obs.act_cat : new Int32Array(ACT_CAT_DIM);
  const actDense = rawK > 0 ? obs.act_dense : new Float32Array(ACT_DENSE_DIM);
  const legalMask = rawK > 0 ? obs.legal_mask : new Uint8Array(1);

  const feeds: Record<string, CatanOrtTensorLike> = {
    hex_cat: new Tensor('int32', obs.hex_cat, [1, NUM_HEXES, HEX_CAT_DIM]),
    hex_dense: new Tensor('float32', obs.hex_dense, [1, NUM_HEXES, HEX_DENSE_DIM]),
    vtx_cat: new Tensor('int32', obs.vtx_cat, [1, NUM_VERTICES, VTX_CAT_DIM]),
    vtx_dense: new Tensor('float32', obs.vtx_dense, [1, NUM_VERTICES, VTX_DENSE_DIM]),
    edge_cat: new Tensor('int32', obs.edge_cat, [1, NUM_EDGES, EDGE_CAT_DIM]),
    edge_dense: new Tensor('float32', obs.edge_dense, [1, NUM_EDGES, EDGE_DENSE_DIM]),
    player_cat: new Tensor('int32', obs.player_cat, [1, MAX_PLAYERS, PLAYER_CAT_DIM]),
    player_dense: new Tensor('float32', obs.player_dense, [1, MAX_PLAYERS, PLAYER_DENSE_DIM]),
    hist_cat: new Tensor('int32', obs.hist_cat, [1, HIST_MAX_LEN, HIST_CAT_DIM]),
    hist_dense: new Tensor('float32', obs.hist_dense, [1, HIST_MAX_LEN, HIST_DENSE_DIM]),
    hist_mask: new Tensor('bool', obs.hist_mask, [1, HIST_MAX_LEN]),
    global_cat: new Tensor('int32', obs.global_cat, [1, GLOBAL_CAT_DIM]),
    global_dense: new Tensor('float32', obs.global_dense, [1, GLOBAL_DENSE_DIM]),
    act_cat: new Tensor('int32', actCat, [1, k, ACT_CAT_DIM]),
    act_dense: new Tensor('float32', actDense, [1, k, ACT_DENSE_DIM]),
    legal_mask: new Tensor('bool', legalMask, [1, k]),
  };
  return { feeds, kCount: rawK };
}

/**
 * Run Flagship WebGPU ONNX forward pass and strictly enforce exact `0.0` illegal probability.
 */
export async function forwardCatanFlagshipWebGpu(
  model: LoadedCatanFlagshipWebGpu,
  obs: FeaturizedCatanState,
): Promise<CatanNeuralForwardOutput> {
  const { feeds, kCount } = buildCatanFlagshipOnnxFeeds(model.ort, obs);
  const outputs = await model.session.run(feeds);

  const rawLogits = outputs.logits?.data;
  const rawValue = outputs.value?.data;
  const rawWinProb = outputs.win_prob?.data;
  if (!rawLogits || !rawValue || !rawWinProb) {
    throw new Error('Catan Flagship WebGPU ONNX session returned incomplete outputs.');
  }

  const value = Number(rawValue[0] ?? 0);
  const rawWp = Number(rawWinProb[0] ?? 0.25);
  const winProb = Number.isFinite(rawWp) ? Math.max(0, Math.min(1, rawWp)) : 0.25;
  const clampedWp = Math.max(1e-6, Math.min(1 - 1e-6, winProb));
  const winLogit = Math.log(clampedWp / (1 - clampedWp));

  const logits = new Float32Array(kCount);
  const probs = new Float32Array(kCount);
  logits.fill(MASKED_LOGIT_FILL);

  if (kCount === 0) {
    return { logits, probs, value, winLogit, winProb };
  }

  let maxLogit = -Infinity;
  let validCount = 0;
  for (let k = 0; k < kCount; k += 1) {
    if (obs.legal_mask[k] === 0) continue;
    const l = Number(rawLogits[k] ?? 0);
    logits[k] = Number.isFinite(l) ? l : 0;
    if (logits[k]! > maxLogit) maxLogit = logits[k]!;
    validCount += 1;
  }

  if (validCount > 0) {
    let sumE = 0;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      const e = Math.exp(Math.max(-40, logits[k]! - maxLogit));
      probs[k] = e;
      sumE += e;
    }
    const invSum = sumE > 0 ? 1 / sumE : 1 / validCount;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      probs[k] = probs[k]! * invSum;
    }
  }

  return { logits, probs, value, winLogit, winProb };
}
