/**
 * Pluggable AI Strategy Coach & Authoritative Bot Decision Engine for Isles of Casco.
 *
 * - Ships Day-1 with the fast, strictly fair heuristic baseline
 *   (`rankHeuristicActions` + `estimateWinProbabilities` from `src/catan/engine/heuristicBot.ts`),
 *   working cleanly on BOTH full authoritative states (for Host Bots) AND
 *   per-viewer redacted states (for Online Guest AI Coach toggle!).
 * - Exposes a clean pluggable `CatanCoachScorer` + `registerCatanNeuralScorerLoader`
 *   hook so trained GH200 neural weights drop right in with 0 KB cold load when ready.
 */

import type { StorageLike } from '../../auth/wardGate';
import {
  estimateWinProbabilities,
  rankHeuristicActions,
  type CatanAction,
  type CatanEvent,
  type CatanGameState,
  type PlayerIndex,
} from '../engine';
import {
  formatCatanActionLabel,
  getCatanActionActorSeat,
  isCatanSeatBotControlled,
  safeCatanStorageSetItem,
  type CatanLobbyState,
  type CatanViewerState,
} from '../net';
import type {
  CatanAiEnginePreference,
  CatanAiEngineStatus,
  CatanCoachBackendKind,
} from './aiMode';

export const CATAN_COACH_ENABLED_KEY = 'isles_of_casco.ai_coach.v1';
export const CATAN_BOT_THINK_DELAY_MS = 450;
export const CATAN_MAX_COACH_SUGGESTIONS = 3;

export type CatanCoachModelSource = 'neural' | 'heuristic' | 'none';

export interface CatanCoachSuggestion {
  readonly action: CatanAction;
  readonly label: string;
  readonly prob: number;
  readonly reason: string;
}

export interface CatanCoachRankedAction {
  readonly action: CatanAction;
  readonly label: string;
  readonly prob: number;
  readonly logit: number;
  readonly reason: string;
}

export interface CatanCoachEvaluation {
  readonly seatIndex: PlayerIndex;
  readonly winProb: number;
  readonly winProbsBySeat: readonly number[];
  readonly modelSource: Exclude<CatanCoachModelSource, 'none'>;
  readonly ranked: readonly CatanCoachRankedAction[];
  readonly suggestions: readonly CatanCoachSuggestion[];
}

export interface CatanCoachScorer {
  readonly source: Exclude<CatanCoachModelSource, 'none'>;
  readonly backend?: Exclude<CatanCoachBackendKind, 'none'>;
  readonly engineStatus?: CatanAiEngineStatus;
  readonly fallbackNotice?: string | null;
  score(
    state: CatanGameState | CatanViewerState,
    seatIndex: PlayerIndex,
    eventHistory?: readonly CatanEvent[],
  ): CatanCoachEvaluation;
  scoreAsync?(
    state: CatanGameState | CatanViewerState,
    seatIndex: PlayerIndex,
    eventHistory?: readonly CatanEvent[],
  ): Promise<CatanCoachEvaluation>;
}

export type CatanNeuralScorerLoader = (
  preference: CatanAiEnginePreference,
) => Promise<CatanCoachScorer | null>;

let registeredNeuralLoader: CatanNeuralScorerLoader | null = null;
const cachedScorerPromises = new Map<CatanAiEnginePreference, Promise<CatanCoachScorer>>();

export function registerCatanNeuralScorerLoader(loader: CatanNeuralScorerLoader | null): void {
  registeredNeuralLoader = loader;
  cachedScorerPromises.clear();
}

export function resetCachedCatanCoachScorer(): void {
  cachedScorerPromises.clear();
}

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadCatanCoachEnabled(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback = false,
): boolean {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(CATAN_COACH_ENABLED_KEY);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    return fallback;
  } catch {
    return fallback;
  }
}

export function saveCatanCoachEnabled(
  enabled: boolean,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeCatanStorageSetItem(storage, CATAN_COACH_ENABLED_KEY, String(enabled));
}

function softmax(logits: readonly number[]): number[] {
  if (logits.length === 0) return [];
  if (logits.length === 1) return [1];
  let maxVal = -Infinity;
  for (const x of logits) {
    if (x > maxVal) maxVal = x;
  }
  const exps: number[] = [];
  let sum = 0;
  for (const x of logits) {
    const e = Math.exp(Math.max(-35, Math.min(35, (x - maxVal) * 0.55)));
    exps.push(e);
    sum += e;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    const u = 1 / logits.length;
    return logits.map(() => u);
  }
  return exps.map((e) => e / sum);
}

export function scoreCatanActionsHeuristic(
  state: CatanGameState | CatanViewerState,
  seatIndex: PlayerIndex,
): CatanCoachEvaluation {
  const winProbsBySeat = estimateWinProbabilities(state);
  const winProb = winProbsBySeat[seatIndex] ?? 0;

  if (state.outcome.status !== 'ongoing') {
    return {
      seatIndex,
      winProb,
      winProbsBySeat,
      modelSource: 'heuristic',
      ranked: [],
      suggestions: [],
    };
  }

  const recommendations = rankHeuristicActions(state, seatIndex);
  const logits = recommendations.map((r) => r.score);
  const probs = softmax(logits);

  const ranked: CatanCoachRankedAction[] = recommendations.map((rec, i) => ({
    action: rec.action,
    label: formatCatanActionLabel(rec.action),
    prob: probs[i] ?? 0,
    logit: rec.score,
    reason: rec.reason,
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
    winProb,
    winProbsBySeat,
    modelSource: 'heuristic',
    ranked,
    suggestions,
  };
}

export const heuristicCatanCoachScorer: CatanCoachScorer = {
  source: 'heuristic',
  backend: 'heuristic',
  engineStatus: 'cpu',
  fallbackNotice: null,
  score(state, seatIndex) {
    return scoreCatanActionsHeuristic(state, seatIndex);
  },
};

/**
 * Returns the acting Bot seat index if the next required action belongs to a
 * Bot seat, or `null` when a human must act (or game is not ongoing).
 */
export function getNextCatanBotSeat(
  state: CatanGameState | null,
  lobby: CatanLobbyState | null,
): PlayerIndex | null {
  if (!state || state.outcome.status !== 'ongoing' || !lobby || lobby.phase !== 'in_game') {
    return null;
  }
  const actingSeat = getCatanActionActorSeat(state);
  return isCatanSeatBotControlled(lobby, actingSeat) ? actingSeat : null;
}

/**
 * Picks the highest-ranked legal action for the currently active Bot seat.
 */
export async function pickCatanBotActionAsync(params: {
  readonly state: CatanGameState;
  readonly lobby: CatanLobbyState;
  readonly eventHistory?: readonly CatanEvent[];
  readonly scorer: CatanCoachScorer;
}): Promise<{
  readonly seatIndex: PlayerIndex;
  readonly action: CatanAction;
  readonly evaluation: CatanCoachEvaluation;
} | null> {
  const botSeat = getNextCatanBotSeat(params.state, params.lobby);
  if (botSeat === null) return null;

  const evaluation = params.scorer.scoreAsync
    ? await params.scorer.scoreAsync(params.state, botSeat, params.eventHistory)
    : params.scorer.score(params.state, botSeat, params.eventHistory);
  const top = evaluation.ranked[0];
  if (!top) return null;
  return {
    seatIndex: botSeat,
    action: top.action,
    evaluation,
  };
}

/**
 * Resolves the active Coach/Bot scorer: uses an injected custom loader, a
 * registered neural scorer loader, or lazily imports `src/catan/ai` on first
 * demand (0 KB cold load while AI Coach and Bot seats are off), falling back
 * cleanly to `heuristicCatanCoachScorer` when weights are unavailable.
 */
export function loadDefaultCatanCoachScorer(
  customLoader?: (preference: CatanAiEnginePreference) => Promise<CatanCoachScorer | null>,
  enginePreference: CatanAiEnginePreference = 'cpu',
): Promise<CatanCoachScorer> {
  if (customLoader) {
    return customLoader(enginePreference)
      .then((s) => s ?? heuristicCatanCoachScorer)
      .catch(() => heuristicCatanCoachScorer);
  }
  let cached = cachedScorerPromises.get(enginePreference);
  if (!cached) {
    cached = (async (): Promise<CatanCoachScorer> => {
      try {
        const loader: CatanNeuralScorerLoader =
          registeredNeuralLoader ??
          (await import('../ai')).createCatanNeuralScorerLoader();
        const loaded = await loader(enginePreference);
        if (loaded) return loaded;
      } catch {
        // Fall back cleanly to heuristic scorer.
      }
      return heuristicCatanCoachScorer;
    })();
    cachedScorerPromises.set(enginePreference, cached);
  }
  return cached;
}
