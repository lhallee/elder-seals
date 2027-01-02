/**
 * Isles of Casco Neural AI Entry Point (`src/catan/ai/index.ts`).
 *
 * Plugs directly into `registerCatanNeuralScorerLoader` in `src/catan/state/aiCoach.ts`:
 * - Default (`'cpu'`): Fast `CatanCPUStudent` pure-TS Float32 scorer (`< 4 ms`, `< 4.5 MB` lazy FP16).
 * - Opt-in (`'webgpu'`): Heavy `CatanFlagshipTransformer` ONNX WebGPU scorer with automatic
 *   fallback to Fast CPU Student (or Day-1 Heuristic if weights are not deployed yet).
 * - Zero cross-game imports (strictly isolated inside `src/catan/`).
 */

import {
  estimateWinProbabilities,
  getActingPlayerIndex,
  getLegalActions,
  type CatanAction,
  type CatanGameState,
  type PlayerIndex,
} from '../engine';
import { formatCatanActionLabel, type CatanViewerState } from '../net';
import {
  CATAN_MAX_COACH_SUGGESTIONS,
  scoreCatanActionsHeuristic,
  type CatanCoachEvaluation,
  type CatanCoachRankedAction,
  type CatanCoachScorer,
  type CatanCoachSuggestion,
  type CatanNeuralScorerLoader,
} from '../state/aiCoach';
import type { CatanAiEnginePreference, CatanAiEngineStatus } from '../state/aiMode';
import {
  forwardCatanCpuStudent,
  loadCatanCpuStudentWeights,
  type CatanNeuralForwardOutput,
  type LoadCatanCpuStudentOptions,
  type LoadedCatanCpuStudent,
} from './cpuStudent';
import { featurizePublicCatan } from './featurizer';
import {
  forwardCatanFlagshipWebGpu,
  loadCatanFlagshipWebGpuModel,
  type LoadCatanFlagshipWebGpuOptions,
  type LoadedCatanFlagshipWebGpu,
} from './flagshipWebGpu';

export * from './featurizer';
export * from './cpuStudent';
export * from './flagshipWebGpu';

function combineWinProbsBySeat(
  state: CatanGameState | CatanViewerState,
  seatIndex: PlayerIndex,
  neuralWinProb: number,
): readonly number[] {
  const pub = estimateWinProbabilities(state);
  const clamped = Math.max(0, Math.min(1, neuralWinProb));
  const out = new Array<number>(state.playerCount);
  let oppSum = 0;
  for (let p = 0; p < state.playerCount; p += 1) {
    if (p !== seatIndex) oppSum += pub[p] ?? 0;
  }
  const rem = Math.max(0, 1 - clamped);
  const oppCount = Math.max(1, state.playerCount - 1);
  for (let p = 0; p < state.playerCount; p += 1) {
    if (p === seatIndex) {
      out[p] = clamped;
    } else if (oppSum > 1e-6) {
      out[p] = (rem * (pub[p] ?? 0)) / oppSum;
    } else {
      out[p] = rem / oppCount;
    }
  }
  return out;
}

function formatNeuralReason(rankIdx: number, prob: number, backendTag: string): string {
  const pct = Math.round(prob * 100);
  if (rankIdx === 0) {
    return `${backendTag} top move (${pct}% confidence)`;
  }
  return `${backendTag} alternative (${pct}% confidence)`;
}

export function buildCatanNeuralEvaluation(
  state: CatanGameState | CatanViewerState,
  seatIndex: PlayerIndex,
  legalActions: readonly CatanAction[],
  out: CatanNeuralForwardOutput,
  backendTag: string,
): CatanCoachEvaluation {
  const winProbsBySeat = combineWinProbsBySeat(state, seatIndex, out.winProb);
  const items: Array<{ action: CatanAction; prob: number; logit: number }> = [];
  for (let k = 0; k < legalActions.length; k += 1) {
    items.push({
      action: legalActions[k]!,
      prob: out.probs[k] ?? 0,
      logit: out.logits[k] ?? -1e9,
    });
  }
  items.sort((a, b) => (b.prob !== a.prob ? b.prob - a.prob : b.logit - a.logit));

  const ranked: CatanCoachRankedAction[] = items.map((item, idx) => ({
    action: item.action,
    label: formatCatanActionLabel(item.action),
    prob: item.prob,
    logit: item.logit,
    reason: formatNeuralReason(idx, item.prob, backendTag),
  }));

  const suggestions: CatanCoachSuggestion[] = ranked
    .slice(0, CATAN_MAX_COACH_SUGGESTIONS)
    .map((item) => ({
      action: item.action,
      label: item.label,
      prob: item.prob,
      reason: item.reason,
    }));

  return {
    seatIndex,
    winProb: winProbsBySeat[seatIndex] ?? out.winProb,
    winProbsBySeat,
    modelSource: 'neural',
    ranked,
    suggestions,
  };
}

export function createCatanCpuStudentScorer(
  loaded: LoadedCatanCpuStudent,
  engineStatus: CatanAiEngineStatus = 'cpu',
  fallbackNotice: string | null = null,
): CatanCoachScorer {
  const scoreSync = (
    state: CatanGameState | CatanViewerState,
    seatIndex: PlayerIndex,
  ): CatanCoachEvaluation => {
    if (state.outcome.status !== 'ongoing') {
      const winProbsBySeat = estimateWinProbabilities(state);
      return {
        seatIndex,
        winProb: winProbsBySeat[seatIndex] ?? 0,
        winProbsBySeat,
        modelSource: 'neural',
        ranked: [],
        suggestions: [],
      };
    }
    const acting = getActingPlayerIndex(state);
    if (acting !== seatIndex) {
      const winProbsBySeat = estimateWinProbabilities(state);
      return {
        seatIndex,
        winProb: winProbsBySeat[seatIndex] ?? 0,
        winProbsBySeat,
        modelSource: 'neural',
        ranked: [],
        suggestions: [],
      };
    }
    const legalActions = getLegalActions(state);
    const obs = featurizePublicCatan(state, legalActions);
    const out = forwardCatanCpuStudent(loaded, obs);
    return buildCatanNeuralEvaluation(state, seatIndex, legalActions, out, 'Neural CPU');
  };

  return {
    source: 'neural',
    backend: 'neural_cpu',
    engineStatus,
    fallbackNotice,
    score: scoreSync,
    async scoreAsync(state, seatIndex) {
      return scoreSync(state, seatIndex);
    },
  };
}

export function createCatanFlagshipWebGpuScorer(
  flagship: LoadedCatanFlagshipWebGpu,
  cpuFallback: LoadedCatanCpuStudent | null = null,
): CatanCoachScorer {
  const cpuScorer = cpuFallback ? createCatanCpuStudentScorer(cpuFallback, 'cpu', null) : null;

  return {
    source: 'neural',
    backend: 'neural_webgpu',
    engineStatus: 'webgpu',
    fallbackNotice: null,
    score(state, seatIndex) {
      // Synchronous fallback when caller invokes sync `score(...)`
      return cpuScorer
        ? cpuScorer.score(state, seatIndex)
        : scoreCatanActionsHeuristic(state, seatIndex);
    },
    async scoreAsync(state, seatIndex) {
      if (state.outcome.status !== 'ongoing') {
        const winProbsBySeat = estimateWinProbabilities(state);
        return {
          seatIndex,
          winProb: winProbsBySeat[seatIndex] ?? 0,
          winProbsBySeat,
          modelSource: 'neural',
          ranked: [],
          suggestions: [],
        };
      }
      const acting = getActingPlayerIndex(state);
      if (acting !== seatIndex) {
        const winProbsBySeat = estimateWinProbabilities(state);
        return {
          seatIndex,
          winProb: winProbsBySeat[seatIndex] ?? 0,
          winProbsBySeat,
          modelSource: 'neural',
          ranked: [],
          suggestions: [],
        };
      }
      const legalActions = getLegalActions(state);
      const obs = featurizePublicCatan(state, legalActions);
      const out = await forwardCatanFlagshipWebGpu(flagship, obs);
      return buildCatanNeuralEvaluation(state, seatIndex, legalActions, out, 'Flagship WebGPU');
    },
  };
}

export interface CreateCatanNeuralScorerLoaderOptions {
  readonly cpuOptions?: LoadCatanCpuStudentOptions;
  readonly webGpuOptions?: LoadCatanFlagshipWebGpuOptions;
}

/**
 * Factory returning a `CatanNeuralScorerLoader` ready to pass directly into
 * `registerCatanNeuralScorerLoader(...)` in `src/catan/state/aiCoach.ts`.
 */
export function createCatanNeuralScorerLoader(
  options: CreateCatanNeuralScorerLoaderOptions = {},
): CatanNeuralScorerLoader {
  return async (preference: CatanAiEnginePreference): Promise<CatanCoachScorer | null> => {
    if (preference === 'webgpu') {
      const gpuRes = await loadCatanFlagshipWebGpuModel(options.webGpuOptions);
      const cpuLoaded = await loadCatanCpuStudentWeights(options.cpuOptions);
      if (gpuRes.ok) {
        return createCatanFlagshipWebGpuScorer(gpuRes.model, cpuLoaded);
      }
      if (cpuLoaded) {
        return createCatanCpuStudentScorer(cpuLoaded, 'webgpu_unavailable', gpuRes.reason);
      }
      return null;
    }

    const cpuLoaded = await loadCatanCpuStudentWeights(options.cpuOptions);
    if (!cpuLoaded) return null;
    return createCatanCpuStudentScorer(cpuLoaded, 'cpu', null);
  };
}
