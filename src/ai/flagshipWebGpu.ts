/**
 * Opt-in Lazy WebGPU Inference Module for `FlagshipPublicTransformer` (`Flagship-L`).
 *
 * ZERO COLD-LOAD COST GUARANTEE:
 * - Never statically imports `onnxruntime-web` (0 KB added to Vite bundle).
 * - Only invoked when the user explicitly opts into `"Heavy AI (WebGPU)"` AND
 *   AI Coach or Bot seats are active.
 * - Gracefully detects `navigator.gpu` + adapter availability, checks `./ai/flagship_v2_webgpu.onnx`,
 *   and falls back cleanly with a human-friendly reason when WebGPU or ONNX is unavailable.
 */

import type { PublicObsV2 } from './cpuStudentV2';
import type { ForwardRawResult } from './inference';

export const DEFAULT_FLAGSHIP_ONNX_FILE = 'flagship_v2_webgpu.onnx';
export const DEFAULT_ORT_WEBGPU_MODULE_URL =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs';

const MASKED_LOGIT_FILL = -1e9;

export interface NavigatorGpuLike {
  requestAdapter?: () => Promise<unknown | null>;
}

export type OrtTensorData = Float32Array | Int32Array | Uint8Array;
export type OrtTensorType = 'float32' | 'int32' | 'bool';

export interface OrtTensorLike {
  readonly type?: string;
  readonly data: ArrayLike<number>;
  readonly dims?: readonly number[];
}

export interface OrtInferenceSessionLike {
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release?: () => Promise<void> | void;
}

export interface OrtWebRuntimeLike {
  readonly Tensor: new (
    type: OrtTensorType,
    data: OrtTensorData,
    dims: readonly number[],
  ) => OrtTensorLike;
  readonly InferenceSession: {
    create(
      modelBufferOrUrl: ArrayBuffer | Uint8Array | string,
      options?: {
        readonly executionProviders?: readonly string[];
        readonly graphOptimizationLevel?: string;
      },
    ): Promise<OrtInferenceSessionLike>;
  };
}

export interface LoadedFlagshipWebGpuModel {
  readonly provider: 'webgpu';
  readonly modelUrl: string;
  readonly ort: OrtWebRuntimeLike;
  readonly session: OrtInferenceSessionLike;
  readonly dispose: () => Promise<void>;
}

export type FlagshipWebGpuLoadResult =
  | {
      readonly ok: true;
      readonly status: 'webgpu';
      readonly model: LoadedFlagshipWebGpuModel;
    }
  | {
      readonly ok: false;
      readonly status: 'webgpu_unavailable';
      readonly reason: string;
    };

export interface LoadFlagshipWebGpuOptions {
  readonly baseUrl?: string;
  readonly modelFile?: string;
  readonly ortModuleUrl?: string;
  readonly fetchFn?: typeof fetch;
  readonly navigatorGpu?: NavigatorGpuLike | null;
  readonly ortLoader?: () => Promise<OrtWebRuntimeLike | null>;
}

// ---------------------------------------------------------------------------
// WebGPU Capability Detection & Runtime Loader
// ---------------------------------------------------------------------------

function resolveDefaultAiBaseUrl(): string {
  const base =
    typeof import.meta !== 'undefined' &&
    typeof (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL === 'string'
      ? (import.meta as { env?: { BASE_URL?: string } }).env!.BASE_URL!
      : '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}ai`;
}

function getDefaultNavigatorGpu(): NavigatorGpuLike | null {
  if (typeof navigator === 'undefined') return null;
  const gpu = (navigator as { readonly gpu?: unknown }).gpu;
  if (typeof gpu === 'object' && gpu !== null) {
    return gpu as NavigatorGpuLike;
  }
  return null;
}

export async function detectWebGpuAvailability(
  navigatorGpu: NavigatorGpuLike | null = getDefaultNavigatorGpu(),
): Promise<{ readonly available: boolean; readonly reason: string | null }> {
  if (!navigatorGpu) {
    return {
      available: false,
      reason: 'WebGPU is not supported by this browser — using Fast CPU Coach.',
    };
  }
  if (typeof navigatorGpu.requestAdapter !== 'function') {
    return {
      available: false,
      reason: 'WebGPU adapter API is unavailable — using Fast CPU Coach.',
    };
  }
  try {
    const adapter = await navigatorGpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        reason: 'No WebGPU graphics adapter was detected — using Fast CPU Coach.',
      };
    }
    return { available: true, reason: null };
  } catch {
    return {
      available: false,
      reason: 'WebGPU initialization failed — using Fast CPU Coach.',
    };
  }
}

function isValidOrtRuntime(candidate: unknown): candidate is OrtWebRuntimeLike {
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

async function resolveOrtWebGpuRuntime(
  options: LoadFlagshipWebGpuOptions,
): Promise<OrtWebRuntimeLike | null> {
  if (options.ortLoader) {
    const loaded = await options.ortLoader();
    return isValidOrtRuntime(loaded) ? loaded : null;
  }

  const globalOrt = (globalThis as { readonly ort?: unknown }).ort;
  if (isValidOrtRuntime(globalOrt)) {
    return globalOrt;
  }

  const moduleUrl = options.ortModuleUrl ?? DEFAULT_ORT_WEBGPU_MODULE_URL;
  try {
    // Dynamic external ESM import keeps Vite cold-load bundle overhead at 0 KB.
    const imported: unknown = await import(/* @vite-ignore */ moduleUrl);
    if (isValidOrtRuntime(imported)) {
      return imported;
    }
    if (
      typeof imported === 'object' &&
      imported !== null &&
      'default' in imported &&
      isValidOrtRuntime((imported as { readonly default?: unknown }).default)
    ) {
      return (imported as { readonly default: OrtWebRuntimeLike }).default;
    }
    return null;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Lazy Session Cache
// ---------------------------------------------------------------------------

let cachedFlagshipModel: LoadedFlagshipWebGpuModel | null = null;
let inflightFlagshipLoad: Promise<FlagshipWebGpuLoadResult> | null = null;

export function getCachedFlagshipWebGpuModel(): LoadedFlagshipWebGpuModel | null {
  return cachedFlagshipModel;
}

export function isFlagshipWebGpuLoaded(): boolean {
  return cachedFlagshipModel !== null;
}

export async function clearFlagshipWebGpuCache(): Promise<void> {
  const prev = cachedFlagshipModel;
  cachedFlagshipModel = null;
  inflightFlagshipLoad = null;
  if (prev) {
    try {
      await prev.dispose();
    } catch {
      // Ignore release failures during teardown.
    }
  }
}

/**
 * Lazily detects WebGPU, loads `onnxruntime-web` (WebGPU execution provider),
 * fetches `./ai/flagship_v2_webgpu.onnx`, and builds a cached InferenceSession.
 * Returns `{ ok: false, status: 'webgpu_unavailable', reason }` cleanly on any failure.
 */
export async function loadFlagshipWebGpuModel(
  options: LoadFlagshipWebGpuOptions = {},
): Promise<FlagshipWebGpuLoadResult> {
  if (cachedFlagshipModel !== null) {
    return { ok: true, status: 'webgpu', model: cachedFlagshipModel };
  }
  if (inflightFlagshipLoad !== null) {
    return inflightFlagshipLoad;
  }

  inflightFlagshipLoad = (async (): Promise<FlagshipWebGpuLoadResult> => {
    try {
      const gpuCheck = await detectWebGpuAvailability(
        options.navigatorGpu !== undefined ? options.navigatorGpu : getDefaultNavigatorGpu(),
      );
      if (!gpuCheck.available) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: gpuCheck.reason ?? 'WebGPU unavailable — using Fast CPU Coach.',
        };
      }

      const fetchFn = options.fetchFn ?? globalThis.fetch;
      if (typeof fetchFn !== 'function') {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'Network fetch unavailable for WebGPU Flagship — using Fast CPU Coach.',
        };
      }

      const cleanBase = (options.baseUrl ?? resolveDefaultAiBaseUrl()).replace(/\/+$/, '');
      const modelFile = options.modelFile ?? DEFAULT_FLAGSHIP_ONNX_FILE;
      const modelUrl = `${cleanBase}/${modelFile}`;

      const resp = await fetchFn(modelUrl);
      if (!resp.ok) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: `Heavy AI model (${modelFile}) not available yet — using Fast CPU Coach.`,
        };
      }
      const contentType = resp.headers?.get?.('content-type') ?? '';
      if (contentType.includes('text/html')) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: `Heavy AI model (${modelFile}) not deployed — using Fast CPU Coach.`,
        };
      }

      const modelBuffer = await resp.arrayBuffer();
      if (modelBuffer.byteLength < 64) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'Heavy AI model file is empty or corrupt — using Fast CPU Coach.',
        };
      }

      const ort = await resolveOrtWebGpuRuntime(options);
      if (!ort) {
        return {
          ok: false,
          status: 'webgpu_unavailable',
          reason: 'ONNX WebGPU runtime could not be loaded — using Fast CPU Coach.',
        };
      }

      const session = await ort.InferenceSession.create(new Uint8Array(modelBuffer), {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });

      const loaded: LoadedFlagshipWebGpuModel = {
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
      cachedFlagshipModel = loaded;
      return { ok: true, status: 'webgpu', model: loaded };
    } catch {
      return {
        ok: false,
        status: 'webgpu_unavailable',
        reason: 'WebGPU Flagship failed to initialize — using Fast CPU Coach.',
      };
    } finally {
      inflightFlagshipLoad = null;
    }
  })();

  return inflightFlagshipLoad;
}

// ---------------------------------------------------------------------------
// Batched B=1 ONNX Feed Builder & Strict Masked Forward Pass
// ---------------------------------------------------------------------------

/**
 * Builds the exact 20-tensor ONNX feed dictionary matching
 * `rl/export/export_v2_web.py:export_flagship_onnx` (`B=1`, dynamic `K >= 1`).
 */
export function buildFlagshipOnnxFeeds(
  ort: OrtWebRuntimeLike,
  obs: PublicObsV2,
): { readonly feeds: Record<string, OrtTensorLike>; readonly kCount: number } {
  const Tensor = ort.Tensor;
  const rawK = obs.legal_mask.length;
  const k = Math.max(1, rawK);

  const actCat = rawK > 0 ? obs.act_cat : new Int32Array(8);
  const actDense = rawK > 0 ? obs.act_dense : new Float32Array(20);
  const legalMask = rawK > 0 ? obs.legal_mask : new Uint8Array(1);

  const feeds: Record<string, OrtTensorLike> = {
    loc_cat: new Tensor('int32', obs.loc_cat, [1, 24, 5]),
    loc_dense: new Tensor('float32', obs.loc_dense, [1, 24, 16]),
    inv_cat: new Tensor('int32', obs.inv_cat, [1, 4, 5]),
    inv_dense: new Tensor('float32', obs.inv_dense, [1, 4, 20]),
    oo_cat: new Tensor('int32', obs.oo_cat, [1, 7, 2]),
    oo_dense: new Tensor('float32', obs.oo_dense, [1, 7, 3]),
    relic_cat: new Tensor('int32', obs.relic_cat, [1, 12, 2]),
    relic_dense: new Tensor('float32', obs.relic_dense, [1, 12, 3]),
    folio_cat: new Tensor('int32', obs.folio_cat, [1, 4, 2]),
    folio_mask: new Tensor('bool', obs.folio_mask, [1, 4]),
    hand_cat: new Tensor('int32', obs.hand_cat, [1, 32, 2]),
    hand_dense: new Tensor('float32', obs.hand_dense, [1, 32, 4]),
    hand_mask: new Tensor('bool', obs.hand_mask, [1, 32]),
    pdisc_cat: new Tensor('int32', obs.pdisc_cat, [1, 60, 3]),
    pdisc_mask: new Tensor('bool', obs.pdisc_mask, [1, 60]),
    global_cat: new Tensor('int32', obs.global_cat, [1, 4]),
    global_dense: new Tensor('float32', obs.global_dense, [1, 44]),
    act_cat: new Tensor('int32', actCat, [1, k, 8]),
    act_dense: new Tensor('float32', actDense, [1, k, 20]),
    legal_mask: new Tensor('bool', legalMask, [1, k]),
  };

  return { feeds, kCount: rawK };
}

/**
 * Run Flagship-L inference on WebGPU and enforce exact `0.0` illegal probability.
 */
export async function forwardFlagshipWebGpu(
  model: LoadedFlagshipWebGpuModel,
  obs: PublicObsV2,
): Promise<ForwardRawResult> {
  const { feeds, kCount } = buildFlagshipOnnxFeeds(model.ort, obs);
  const outputs = await model.session.run(feeds);

  const rawLogits = outputs.logits?.data;
  const rawValue = outputs.value?.data;
  const rawWinProb = outputs.win_prob?.data;
  if (!rawLogits || !rawValue || !rawWinProb) {
    throw new Error('Flagship WebGPU ONNX session returned incomplete outputs.');
  }

  const value = Number(rawValue[0] ?? 0);
  const rawWp = Number(rawWinProb[0] ?? 0.5);
  const winProb = Number.isFinite(rawWp) ? Math.max(0, Math.min(1, rawWp)) : 0.5;

  const logits = new Float32Array(kCount);
  const probs = new Float32Array(kCount);
  logits.fill(MASKED_LOGIT_FILL);

  if (kCount === 0) {
    return { logits, probs, value, winProb };
  }

  let maxLogit = -Infinity;
  let validCount = 0;
  for (let k = 0; k < kCount; k += 1) {
    if (obs.legal_mask[k] === 0) continue;
    const l = Number(rawLogits[k] ?? 0);
    logits[k] = Number.isFinite(l) ? l : 0;
    if (logits[k]! > maxLogit) {
      maxLogit = logits[k]!;
    }
    validCount += 1;
  }

  if (validCount > 0) {
    let expSum = 0;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      const e = Math.exp(logits[k]! - maxLogit);
      probs[k] = e;
      expSum += e;
    }
    const invSum = expSum > 0 ? 1.0 / expSum : 1.0 / validCount;
    for (let k = 0; k < kCount; k += 1) {
      if (obs.legal_mask[k] === 0) continue;
      probs[k] = probs[k]! * invSum;
    }
  }

  return { logits, probs, value, winProb };
}
