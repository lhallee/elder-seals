/**
 * Cross-Language Parity & V8 Latency Verifier:
 * Loads a real Python-exported `CatanCPUStudent` (`catan_coach_manifest.json` +
 * `catan_coach_weights.bin`) and compares `src/catan/ai/cpuStudent.ts` outputs
 * against PyTorch reference logits/probs/win_prob across live multi-phase states!
 */

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { applyAction, createCatanGame, getActingPlayerIndex, getLegalActions } from '../../src/catan/engine';
import {
  featurizePublicCatan,
  forwardCatanCpuStudent,
  parseCatanCpuStudentWeights,
  type CatanCpuStudentManifest,
} from '../../src/catan/ai';

const dir = process.argv[2];
if (!dir) {
  console.error('Usage: node verify_ts_student_parity.mjs <export_dir>');
  process.exit(2);
}

const manifest = JSON.parse(
  fs.readFileSync(path.join(dir, 'catan_coach_manifest.json'), 'utf8'),
) as CatanCpuStudentManifest;
const binBuf = fs.readFileSync(path.join(dir, manifest.weightsFile));
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const loaded = parseCatanCpuStudentWeights(manifest, ab);

const refData = JSON.parse(fs.readFileSync(path.join(dir, 'py_ref_states.json'), 'utf8')) as Array<{
  readonly seed: number;
  readonly playerCount: 3 | 4;
  readonly boardLayout: 'beginner' | 'variable';
  readonly actionIndices: readonly number[];
  readonly ptProbs: readonly number[];
  readonly ptWinProb: number;
  readonly ptValue: number;
}>;

let maxProbDiff = 0;
let maxWpDiff = 0;
let maxValDiff = 0;
let argmaxOk = 0;
const latenciesMs: number[] = [];

for (const item of refData) {
  let state = createCatanGame({
    playerCount: item.playerCount,
    boardLayout: item.boardLayout,
    seed: item.seed,
  }).state;
  for (const idx of item.actionIndices) {
    const legal = getLegalActions(state);
    const actor = getActingPlayerIndex(state);
    state = applyAction(state, legal[idx]!, actor).state;
  }
  const obs = featurizePublicCatan(state);
  const t0 = performance.now();
  const out = forwardCatanCpuStudent(loaded, obs);
  const dt = performance.now() - t0;
  latenciesMs.push(dt);

  if (out.probs.length !== item.ptProbs.length) {
    throw new Error(`Legal action count mismatch: TS=${out.probs.length}, PT=${item.ptProbs.length}`);
  }
  let ptBest = 0;
  let tsBest = 0;
  for (let k = 0; k < out.probs.length; k += 1) {
    const diff = Math.abs(out.probs[k]! - item.ptProbs[k]!);
    if (diff > maxProbDiff) maxProbDiff = diff;
    if (item.ptProbs[k]! > item.ptProbs[ptBest]!) ptBest = k;
    if (out.probs[k]! > out.probs[tsBest]!) tsBest = k;
  }
  if (ptBest === tsBest) argmaxOk += 1;
  maxWpDiff = Math.max(maxWpDiff, Math.abs(out.winProb - item.ptWinProb));
  maxValDiff = Math.max(maxValDiff, Math.abs(out.value - item.ptValue));
}

// Warm-JIT benchmark (50 iterations on last midgame state)
const benchState = (() => {
  const last = refData[refData.length - 1]!;
  let st = createCatanGame({
    playerCount: last.playerCount,
    boardLayout: last.boardLayout,
    seed: last.seed,
  }).state;
  for (const idx of last.actionIndices) {
    const legal = getLegalActions(st);
    st = applyAction(st, legal[idx]!, getActingPlayerIndex(st)).state;
  }
  return featurizePublicCatan(st);
})();

for (let w = 0; w < 10; w += 1) forwardCatanCpuStudent(loaded, benchState);
const warmMs: number[] = [];
for (let r = 0; r < 50; r += 1) {
  const t0 = performance.now();
  forwardCatanCpuStudent(loaded, benchState);
  warmMs.push(performance.now() - t0);
}
warmMs.sort((a, b) => a - b);

console.log(
  JSON.stringify({
    statesChecked: refData.length,
    weightBytes: binBuf.byteLength,
    maxAbsProbDiff: Number(maxProbDiff.toExponential(3)),
    maxAbsWinProbDiff: Number(maxWpDiff.toExponential(3)),
    maxAbsValDiff: Number(maxValDiff.toExponential(3)),
    argmaxAgreement: `${argmaxOk}/${refData.length}`,
    warmMedianMs: Number(warmMs[Math.floor(warmMs.length / 2)]!.toFixed(3)),
    warmP90Ms: Number(warmMs[Math.floor(warmMs.length * 0.9)]!.toFixed(3)),
  }),
);
