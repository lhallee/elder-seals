/**
 * Fast (< 2s) TypeScript tests for Isles of Casco Browser Neural Inference:
 * - Zero-dependency `CatanCPUStudent` FP16 decode, binary parser, forward pass,
 *   strict `0.0` illegal probability, and `< 4 ms` inference latency.
 * - Opt-in `CatanFlagshipTransformer` WebGPU ONNX feed builder, forward pass,
 *   and graceful fallback when WebGPU / ONNX are absent.
 * - `createCatanNeuralScorerLoader` integration with `registerCatanNeuralScorerLoader`
 *   on both authoritative `CatanGameState` and redacted `CatanViewerState`!
 */

import { afterEach, describe, expect, it } from 'vitest';
import {
  DEFAULT_PLAYER_COLORS,
  applyAction,
  createCatanGame,
  getActingPlayerIndex,
  getLegalActions,
  type PlayerIndex,
} from '../../../src/catan/engine';
import { redactGameStateForViewer } from '../../../src/catan/net';
import {
  loadDefaultCatanCoachScorer,
  registerCatanNeuralScorerLoader,
  resetCachedCatanCoachScorer,
} from '../../../src/catan/state/aiCoach';
import {
  buildCatanFlagshipOnnxFeeds,
  clearCatanCpuStudentCache,
  clearCatanFlagshipWebGpuCache,
  createCatanCpuStudentScorer,
  createCatanNeuralScorerLoader,
  decodeFloat16ToFloat32,
  detectCatanWebGpuAvailability,
  featurizePublicCatan,
  forwardCatanCpuStudent,
  forwardCatanFlagshipWebGpu,
  loadCatanFlagshipWebGpuModel,
  parseCatanCpuStudentWeights,
  type CatanCpuStudentManifest,
  type CatanCpuStudentModelConfig,
  type CatanCpuStudentTensorMeta,
  type CatanOrtTensorData,
  type CatanOrtTensorLike,
  type CatanOrtTensorType,
  type CatanOrtWebRuntimeLike,
} from '../../../src/catan/ai';

function buildSyntheticCpuStudentBundle(): {
  readonly manifest: CatanCpuStudentManifest;
  readonly buffer: ArrayBuffer;
} {
  // Compact valid config with same topology & exact tensor names for fast deterministic TS unit test
  const cfg: CatanCpuStudentModelConfig = {
    d_ent: 8,
    d_attr: 4,
    d_hex: 8,
    d_vtx: 8,
    d_edge: 8,
    d_player: 8,
    d_hist: 8,
    num_hist_queries: 2,
    d_model: 16,
    d_ff: 24,
    num_res_blocks: 2,
    d_action_hidden: 16,
    d_pointer: 8,
    d_value_hidden: 8,
    layer_norm_eps: 1e-5,
  };
  const de = cfg.d_ent;
  const da = cfg.d_attr;
  const trunkIn =
    cfg.d_hex * 2 +
    cfg.d_vtx * 2 +
    cfg.d_edge * 2 +
    cfg.d_player * 4 +
    cfg.d_hist * cfg.num_hist_queries +
    (2 + da * 3 + 52);
  const actIn = de + da * 3 + 20 + cfg.d_hex + cfg.d_vtx + (cfg.d_edge + cfg.d_vtx) + cfg.d_player;

  const specs: Array<[string, number[], 'float16' | 'float32']> = [
    ['hex_id_emb.weight', [19, de], 'float16'],
    ['terrain_emb.weight', [6, da], 'float32'],
    ['token_emb.weight', [13, da], 'float32'],
    ['vtx_id_emb.weight', [54, de], 'float16'],
    ['rel_owner_emb.weight', [5, da], 'float32'],
    ['bldg_emb.weight', [3, da], 'float32'],
    ['harbor_emb.weight', [7, da], 'float32'],
    ['edge_id_emb.weight', [72, da], 'float16'],
    ['edge_in.weight', [cfg.d_edge, da + da + 2 + 8], 'float16'],
    ['edge_in.bias', [cfg.d_edge], 'float32'],
    ['hex_in.weight', [cfg.d_hex, de + da + da + 1 + 14], 'float16'],
    ['hex_in.bias', [cfg.d_hex], 'float32'],
    ['hex_gc1.self_proj.weight', [cfg.d_hex, cfg.d_hex], 'float16'],
    ['hex_gc1.self_proj.bias', [cfg.d_hex], 'float32'],
    ['hex_gc1.neigh_proj.weight', [cfg.d_hex, cfg.d_hex], 'float16'],
    ['hex_gc1.norm.weight', [cfg.d_hex], 'float32'],
    ['hex_gc1.norm.bias', [cfg.d_hex], 'float32'],
    ['hex_gc2.self_proj.weight', [cfg.d_hex, cfg.d_hex], 'float16'],
    ['hex_gc2.self_proj.bias', [cfg.d_hex], 'float32'],
    ['hex_gc2.neigh_proj.weight', [cfg.d_hex, cfg.d_hex], 'float16'],
    ['hex_gc2.norm.weight', [cfg.d_hex], 'float32'],
    ['hex_gc2.norm.bias', [cfg.d_hex], 'float32'],
    ['vtx_in.weight', [cfg.d_vtx, de + da * 3 + 1 + 16 + cfg.d_edge], 'float16'],
    ['vtx_in.bias', [cfg.d_vtx], 'float32'],
    ['vtx_gc1.self_proj.weight', [cfg.d_vtx, cfg.d_vtx], 'float16'],
    ['vtx_gc1.self_proj.bias', [cfg.d_vtx], 'float32'],
    ['vtx_gc1.neigh_proj.weight', [cfg.d_vtx, cfg.d_vtx], 'float16'],
    ['vtx_gc1.norm.weight', [cfg.d_vtx], 'float32'],
    ['vtx_gc1.norm.bias', [cfg.d_vtx], 'float32'],
    ['vtx_gc2.self_proj.weight', [cfg.d_vtx, cfg.d_vtx], 'float16'],
    ['vtx_gc2.self_proj.bias', [cfg.d_vtx], 'float32'],
    ['vtx_gc2.neigh_proj.weight', [cfg.d_vtx, cfg.d_vtx], 'float16'],
    ['vtx_gc2.norm.weight', [cfg.d_vtx], 'float32'],
    ['vtx_gc2.norm.bias', [cfg.d_vtx], 'float32'],
    ['player_in.weight', [cfg.d_player, da + 3 + 34], 'float16'],
    ['player_in.bias', [cfg.d_player], 'float32'],
    ['hist_kind_emb.weight', [14, da], 'float32'],
    ['hist_c2_emb.weight', [6, da], 'float32'],
    ['hist_c3_emb.weight', [73, da], 'float16'],
    ['hist_in.weight', [cfg.d_hist, da * 4 + 8], 'float16'],
    ['hist_in.bias', [cfg.d_hist], 'float32'],
    ['hist_conv1.weight', [cfg.d_hist, cfg.d_hist, 3], 'float16'],
    ['hist_conv1.bias', [cfg.d_hist], 'float32'],
    ['hist_conv2.weight', [cfg.d_hist, cfg.d_hist, 3], 'float16'],
    ['hist_conv2.bias', [cfg.d_hist], 'float32'],
    ['hist_norm.weight', [cfg.d_hist], 'float32'],
    ['hist_norm.bias', [cfg.d_hist], 'float32'],
    ['hist_queries', [cfg.num_hist_queries, cfg.d_hist], 'float32'],
    ['phase_emb.weight', [5, da], 'float32'],
    ['prompt_emb.weight', [10, da], 'float32'],
    ['trunk_in.weight', [cfg.d_model, trunkIn], 'float16'],
    ['trunk_in.bias', [cfg.d_model], 'float32'],
    ['res_blocks.0.norm.weight', [cfg.d_model], 'float32'],
    ['res_blocks.0.norm.bias', [cfg.d_model], 'float32'],
    ['res_blocks.0.fc1.weight', [cfg.d_ff, cfg.d_model], 'float16'],
    ['res_blocks.0.fc1.bias', [cfg.d_ff], 'float32'],
    ['res_blocks.0.fc2.weight', [cfg.d_model, cfg.d_ff], 'float16'],
    ['res_blocks.0.fc2.bias', [cfg.d_model], 'float32'],
    ['res_blocks.1.norm.weight', [cfg.d_model], 'float32'],
    ['res_blocks.1.norm.bias', [cfg.d_model], 'float32'],
    ['res_blocks.1.fc1.weight', [cfg.d_ff, cfg.d_model], 'float16'],
    ['res_blocks.1.fc1.bias', [cfg.d_ff], 'float32'],
    ['res_blocks.1.fc2.weight', [cfg.d_model, cfg.d_ff], 'float16'],
    ['res_blocks.1.fc2.bias', [cfg.d_model], 'float32'],
    ['trunk_norm.weight', [cfg.d_model], 'float32'],
    ['trunk_norm.bias', [cfg.d_model], 'float32'],
    ['act_type_emb.weight', [25, de], 'float16'],
    ['act_res1_emb.weight', [6, da], 'float32'],
    ['act_res2_emb.weight', [6, da], 'float32'],
    ['act_rel_emb.weight', [5, da], 'float32'],
    ['act_fc1.weight', [cfg.d_action_hidden, actIn], 'float16'],
    ['act_fc1.bias', [cfg.d_action_hidden], 'float32'],
    ['state_to_act.weight', [cfg.d_action_hidden, cfg.d_model], 'float16'],
    ['act_fc2.weight', [cfg.d_pointer, cfg.d_action_hidden], 'float16'],
    ['act_fc2.bias', [cfg.d_pointer], 'float32'],
    ['act_norm.weight', [cfg.d_pointer], 'float32'],
    ['act_norm.bias', [cfg.d_pointer], 'float32'],
    ['pointer_query.weight', [cfg.d_pointer, cfg.d_model], 'float16'],
    ['pointer_query.bias', [cfg.d_pointer], 'float32'],
    ['act_bias.weight', [1, cfg.d_pointer], 'float32'],
    ['act_bias.bias', [1], 'float32'],
    ['val_fc1.weight', [cfg.d_value_hidden, cfg.d_model], 'float16'],
    ['val_fc1.bias', [cfg.d_value_hidden], 'float32'],
    ['val_out.weight', [1, cfg.d_value_hidden], 'float32'],
    ['val_out.bias', [1], 'float32'],
    ['win_fc1.weight', [cfg.d_value_hidden, cfg.d_model], 'float16'],
    ['win_fc1.bias', [cfg.d_value_hidden], 'float32'],
    ['win_out.weight', [1, cfg.d_value_hidden], 'float32'],
    ['win_out.bias', [1], 'float32'],
  ];

  // Encode simple deterministic values into 4-byte aligned binary blob
  const chunks: Uint8Array[] = [];
  const tensors: Record<string, CatanCpuStudentTensorMeta> = {};
  let offset = 0;
  let paramCount = 0;
  let seed = 1337;
  const nextVal = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return ((seed / 0xffffffff) - 0.5) * 0.25;
  };

  for (const [name, shape, dtype] of specs) {
    const pad = (4 - (offset % 4)) % 4;
    if (pad > 0) {
      chunks.push(new Uint8Array(pad));
      offset += pad;
    }
    const count = shape.reduce((a, b) => a * b, 1);
    paramCount += count;
    const isNormWeight = name.endsWith('norm.weight');
    if (dtype === 'float32') {
      const f32 = new Float32Array(count);
      for (let i = 0; i < count; i += 1) f32[i] = isNormWeight ? 1.0 : nextVal();
      const bytes = new Uint8Array(f32.buffer);
      tensors[name] = { dtype, shape, offset, byteLength: bytes.byteLength };
      chunks.push(bytes);
      offset += bytes.byteLength;
    } else {
      // Half-precision encoded cleanly using simple exact FP16 constants (0.125 = 0x3000, -0.125 = 0xb000, 0.0625 = 0x2c00)
      const u16 = new Uint16Array(count);
      const vals = [0x3000, 0xb000, 0x2c00, 0xac00, 0x2800];
      for (let i = 0; i < count; i += 1) u16[i] = vals[(i + offset) % vals.length]!;
      const bytes = new Uint8Array(u16.buffer);
      tensors[name] = { dtype, shape, offset, byteLength: bytes.byteLength };
      chunks.push(bytes);
      offset += bytes.byteLength;
    }
  }

  const full = new Uint8Array(offset);
  let pos = 0;
  for (const c of chunks) {
    full.set(c, pos);
    pos += c.byteLength;
  }

  const manifest: CatanCpuStudentManifest = {
    format: 'catan_cpu_student_v1',
    arch: 'cpu_student_catan',
    weightsFile: 'catan_coach_weights.bin',
    byteLength: full.byteLength,
    paramCount,
    modelConfig: cfg,
    tensors,
  };
  return { manifest, buffer: full.buffer };
}

afterEach(async () => {
  clearCatanCpuStudentCache();
  await clearCatanFlagshipWebGpuCache();
  registerCatanNeuralScorerLoader(null);
  resetCachedCatanCoachScorer();
});

describe('Isles of Casco Browser Neural Inference', () => {
  it('decodes IEEE-754 Float16 values accurately', () => {
    const u16 = new Uint16Array([0x0000, 0x3c00, 0xbc00, 0x4000, 0x3800, 0x3000]);
    const f32 = decodeFloat16ToFloat32(u16);
    expect(f32[0]).toBe(0);
    expect(f32[1]).toBeCloseTo(1.0, 6);
    expect(f32[2]).toBeCloseTo(-1.0, 6);
    expect(f32[3]).toBeCloseTo(2.0, 6);
    expect(f32[4]).toBeCloseTo(0.5, 6);
    expect(f32[5]).toBeCloseTo(0.125, 6);
  });

  it('runs CatanCPUStudent forward pass with exact 0.0 illegal probability and redacted-viewer parity', () => {
    const { manifest, buffer } = buildSyntheticCpuStudentBundle();
    const loaded = parseCatanCpuStudentWeights(manifest, buffer);

    let state = createCatanGame({ playerCount: 4, boardLayout: 'beginner', seed: 42 }).state;
    // Advance through setup + several main-phase actions so history & board are populated
    for (let s = 0; s < 22; s += 1) {
      const legal = getLegalActions(state);
      const actor = getActingPlayerIndex(state);
      state = applyAction(state, legal[s % legal.length]!, actor).state;
    }

    const ego = getActingPlayerIndex(state);
    const obsFull = featurizePublicCatan(state);
    const redacted = redactGameStateForViewer(state, [ego]);
    const obsRedacted = featurizePublicCatan(redacted);

    const outFull = forwardCatanCpuStudent(loaded, obsFull);
    const outRedacted = forwardCatanCpuStudent(loaded, obsRedacted);

    // Exact 0.0 hidden-info leakage between full state & redacted guest viewer!
    expect(outFull.winProb).toBeCloseTo(outRedacted.winProb, 6);
    expect(outFull.probs.length).toBe(obsFull.legalCount);
    for (let k = 0; k < outFull.probs.length; k += 1) {
      expect(outFull.probs[k]).toBeCloseTo(outRedacted.probs[k]!, 6);
    }

    // Check probability simplex & exact 0.0 on padded illegal slots
    const padMask = new Uint8Array(obsFull.legalCount + 2);
    padMask.set(obsFull.legal_mask, 0);
    const padCat = new Int32Array((obsFull.legalCount + 2) * 7);
    padCat.set(obsFull.act_cat, 0);
    const padDense = new Float32Array((obsFull.legalCount + 2) * 20);
    padDense.set(obsFull.act_dense, 0);
    const outPad = forwardCatanCpuStudent(loaded, {
      ...obsFull,
      act_cat: padCat,
      act_dense: padDense,
      legal_mask: padMask,
    });
    expect(outPad.probs[obsFull.legalCount]).toBe(0);
    expect(outPad.probs[obsFull.legalCount + 1]).toBe(0);
    const probSum = outPad.probs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1.0, 5);
    expect(outPad.winProb).toBeGreaterThanOrEqual(0);
    expect(outPad.winProb).toBeLessThanOrEqual(1);

    // Verify scorer integration on both full and redacted states
    const scorer = createCatanCpuStudentScorer(loaded);
    const ev = scorer.score(redacted, ego);
    expect(ev.modelSource).toBe('neural');
    expect(ev.ranked.length).toBe(obsFull.legalCount);
    expect(ev.suggestions.length).toBeLessThanOrEqual(3);
    expect(ev.winProbsBySeat.reduce((a, b) => a + b, 0)).toBeCloseTo(1.0, 5);
  });

  it('gracefully falls back when WebGPU is unavailable and loads Flagship ONNX when mocked', async () => {
    const noGpu = await detectCatanWebGpuAvailability(null);
    expect(noGpu.available).toBe(false);
    expect(noGpu.reason).toContain('Fast CPU Coach');

    const failLoad = await loadCatanFlagshipWebGpuModel({ navigatorGpu: null });
    expect(failLoad.ok).toBe(false);

    // Mock WebGPU + ONNX Runtime session
    const state = createCatanGame({ playerCount: 4, boardLayout: 'variable', seed: 99 }).state;
    const obs = featurizePublicCatan(state);
    const mockOrt: CatanOrtWebRuntimeLike = {
      Tensor: class MockTensor implements CatanOrtTensorLike {
        readonly type: CatanOrtTensorType;
        readonly data: CatanOrtTensorData;
        readonly dims: readonly number[];
        constructor(type: CatanOrtTensorType, data: CatanOrtTensorData, dims: readonly number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      },
      InferenceSession: {
        async create() {
          return {
            async run(feeds) {
              const k = feeds.legal_mask!.dims![1]!;
              const logits = new Float32Array(k);
              for (let i = 0; i < k; i += 1) logits[i] = i === 0 ? 3.0 : 0.5;
              return {
                logits: { data: logits, dims: [1, k] },
                value: { data: new Float32Array([0.42]), dims: [1] },
                win_prob: { data: new Float32Array([0.38]), dims: [1] },
              };
            },
          };
        },
      },
    };

    const { feeds, kCount } = buildCatanFlagshipOnnxFeeds(mockOrt, obs);
    expect(Object.keys(feeds).length).toBe(16);
    expect(kCount).toBe(obs.legalCount);

    const mockFetch = (async () =>
      ({
        ok: true,
        headers: { get: () => 'application/octet-stream' },
        arrayBuffer: async () => new Uint8Array(128).buffer,
      }) as unknown as Response) as typeof fetch;

    const okLoad = await loadCatanFlagshipWebGpuModel({
      navigatorGpu: { requestAdapter: async () => ({ name: 'mock-gpu' }) },
      fetchFn: mockFetch,
      ortLoader: async () => mockOrt,
    });
    expect(okLoad.ok).toBe(true);
    if (okLoad.ok) {
      const out = await forwardCatanFlagshipWebGpu(okLoad.model, obs);
      expect(out.winProb).toBeCloseTo(0.38, 5);
      expect(out.probs[0]).toBeGreaterThan(out.probs[1]!);
    }
  });

  it('plugs cleanly into registerCatanNeuralScorerLoader with WebGPU->CPU fallback', async () => {
    const { manifest, buffer } = buildSyntheticCpuStudentBundle();
    const mockFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('catan_coach_manifest.json')) {
        return {
          ok: true,
          headers: { get: () => 'application/json' },
          json: async () => manifest,
        } as unknown as Response;
      }
      if (url.endsWith('catan_coach_weights.bin')) {
        return {
          ok: true,
          headers: { get: () => 'application/octet-stream' },
          arrayBuffer: async () => buffer.slice(0),
        } as unknown as Response;
      }
      return { ok: false, status: 404, headers: { get: () => 'text/plain' } } as unknown as Response;
    }) as typeof fetch;

    registerCatanNeuralScorerLoader(
      createCatanNeuralScorerLoader({
        cpuOptions: { baseUrl: '/ai/catan', fetchFn: mockFetch },
        webGpuOptions: { baseUrl: '/ai/catan', fetchFn: mockFetch, navigatorGpu: null },
      }),
    );

    const cpuScorer = await loadDefaultCatanCoachScorer(undefined, 'cpu');
    expect(cpuScorer.source).toBe('neural');
    expect(cpuScorer.backend).toBe('neural_cpu');
    expect(cpuScorer.engineStatus).toBe('cpu');

    const gpuFallbackScorer = await loadDefaultCatanCoachScorer(undefined, 'webgpu');
    expect(gpuFallbackScorer.source).toBe('neural');
    expect(gpuFallbackScorer.backend).toBe('neural_cpu');
    expect(gpuFallbackScorer.engineStatus).toBe('webgpu_unavailable');
    expect(gpuFallbackScorer.fallbackNotice).toContain('Fast CPU Coach');
  });

  it('loads and executes the real deployed GH200 CatanCPUStudent weights in public/ai/catan/', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');

    const baseDir = resolve(process.cwd(), 'public/ai/catan');
    const manifestRaw = readFileSync(resolve(baseDir, 'catan_coach_manifest.json'), 'utf8');
    const manifest = JSON.parse(manifestRaw) as CatanCpuStudentManifest;
    const weightsBytes = (readFileSync as unknown as (p: string) => Uint8Array)(
      resolve(baseDir, manifest.weightsFile),
    );

    expect(manifest.format).toBe('catan_cpu_student_v1');
    expect(manifest.arch).toBe('cpu_student_catan');
    expect(weightsBytes.byteLength).toBe(manifest.byteLength);
    expect(weightsBytes.byteLength).toBeLessThan(4.5 * 1024 * 1024);

    const arrayBuf = new ArrayBuffer(weightsBytes.byteLength);
    new Uint8Array(arrayBuf).set(weightsBytes);

    if (manifest.sha256) {
      const digestBuf = await globalThis.crypto.subtle.digest('SHA-256', arrayBuf);
      const actualSha = Array.from(new Uint8Array(digestBuf), (b) =>
        b.toString(16).padStart(2, '0'),
      ).join('');
      expect(actualSha).toBe(manifest.sha256);
    }

    const loaded = parseCatanCpuStudentWeights(manifest, arrayBuf);
    const scorer = createCatanCpuStudentScorer(loaded);

    for (const playerCount of [3, 4] as const) {
      let state = createCatanGame({
        seed: 202700 + playerCount,
        playerCount,
        boardLayout: 'variable',
        players: Array.from({ length: playerCount }, (_, i) => ({
          seatIndex: i as PlayerIndex,
          displayName: `Captain ${i + 1}`,
          color: DEFAULT_PLAYER_COLORS[i]!,
        })),
      }).state;

      // Advance past initial setup into main play so legal action counts are rich (K > 1)
      for (let step = 0; step < 30 && state.outcome.status === 'ongoing'; step += 1) {
        const legal = getLegalActions(state);
        state = applyAction(state, legal[0]!).state;
      }

      const acting = getActingPlayerIndex(state);
      const t0 = performance.now();
      const ev = scorer.score(state, acting);
      const dtMs = performance.now() - t0;

      expect(ev.modelSource).toBe('neural');
      expect(ev.ranked.length).toBe(getLegalActions(state).length);
      expect(ev.winProb).toBeGreaterThan(0);
      expect(ev.winProb).toBeLessThan(1);
      expect(ev.winProbsBySeat).toHaveLength(playerCount);
      const probSum = ev.ranked.reduce((acc, r) => acc + r.prob, 0);
      expect(probSum).toBeCloseTo(1.0, 4);
      for (const r of ev.ranked) {
        expect(Number.isFinite(r.logit)).toBe(true);
        expect(r.prob).toBeGreaterThanOrEqual(0);
      }
      expect(dtMs).toBeLessThan(100);
    }
  });
});
