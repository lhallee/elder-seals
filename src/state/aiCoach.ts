/**
 * Toggleable AI Strategy Coach & Authoritative Bot Decision Engine for Elder Seals.
 *
 * - Strictly lazy-loaded: zero neural weights are fetched unless `coach.enabled`
 *   is turned ON or an active game contains at least one AI Bot seat.
 * - Accepts an injectable `CoachScorer` (binding directly to `src/ai/` neural
 *   inference when available) with a fast, deterministic tactical heuristic
 *   fallback (`heuristicCoachScorer`) that always returns strictly legal actions
 *   whose probabilities sum to 1.0 and calibrated `winProb` in [0, 1].
 */

import type { StorageLike } from '../auth/wardGate';
import { LOCATION_IDS, LOCATIONS, TOWN_IDS } from '../engine/catalog';
import type {
  GameAction,
  GameState,
  InvestigatorId,
  LegalAction,
  ResolutionEvent,
} from '../engine/types';
import {
  getActionActorRequirement,
  getActiveInvestigatorId,
  getPendingPromptOwner,
  isInvestigatorBotControlled,
  safeStorageSetItem,
  type EngineAdapter,
  type LobbyState,
} from '../net';

import type {
  AiEnginePreference,
  AiEngineStatus,
  CoachBackendKind,
} from './aiMode';

export const COACH_ENABLED_STORAGE_KEY = 'elder_seals.ai_coach.v1';
export const BOT_THINK_DELAY_MS = 500;
export const MAX_COACH_SUGGESTIONS = 3;

export type CoachModelSource = 'neural' | 'heuristic' | 'none';

export interface CoachSuggestion {
  readonly action: GameAction;
  readonly label: string;
  readonly prob: number;
  readonly reason: string;
}

export interface CoachRankedAction {
  readonly action: GameAction;
  readonly legalAction: LegalAction;
  readonly prob: number;
  readonly logit: number;
}

export interface CoachEvaluation {
  readonly winProb: number;
  readonly modelSource: Exclude<CoachModelSource, 'none'>;
  readonly ranked: readonly CoachRankedAction[];
  readonly suggestions: readonly CoachSuggestion[];
}

export interface CoachScorer {
  readonly source: Exclude<CoachModelSource, 'none'>;
  readonly backend?: Exclude<CoachBackendKind, 'none'>;
  readonly engineStatus?: AiEngineStatus;
  readonly fallbackNotice?: string | null;
  score(
    state: GameState,
    eventHistory: readonly ResolutionEvent[],
    legalActions: readonly LegalAction[],
  ): CoachEvaluation;
  scoreAsync?(
    state: GameState,
    eventHistory: readonly ResolutionEvent[],
    legalActions: readonly LegalAction[],
  ): Promise<CoachEvaluation>;
}

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadCoachEnabled(
  storage: StorageLike | null = getDefaultLocalStorage(),
  fallback = false,
): boolean {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(COACH_ENABLED_STORAGE_KEY);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    return fallback;
  } catch {
    return fallback;
  }
}

export function saveCoachEnabled(
  enabled: boolean,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeStorageSetItem(storage, COACH_ENABLED_STORAGE_KEY, String(enabled));
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(0, Math.min(1, v));
}

function softmax(logits: readonly number[]): number[] {
  if (logits.length === 0) return [];
  if (logits.length === 1) return [1];
  let maxLogit = -Infinity;
  for (const l of logits) {
    if (l > maxLogit) maxLogit = l;
  }
  const exps: number[] = [];
  let sum = 0;
  for (const l of logits) {
    const e = Math.exp(Math.max(-40, Math.min(40, l - maxLogit)));
    exps.push(e);
    sum += e;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    const uniform = 1 / logits.length;
    return logits.map(() => uniform);
  }
  return exps.map((e) => e / sum);
}

/**
 * Produces a concise, 1-line 1926 Maine tactical explanation for any legal action.
 */
export function describeActionReason(state: GameState, legalAction: LegalAction): string {
  const { action } = legalAction;
  switch (action.type) {
    case 'seal_gate':
      return 'Seals an open Gate toward victory';
    case 'defeat_shoggoth':
      return 'Eliminates Shoggoth before it reaches a Gate';
    case 'defeat_cultist': {
      const active = state.investigators[state.activePlayerIndex];
      const count = active ? state.locations[active.locationId].cultists : 0;
      return count >= 3
        ? 'Defuses 3-Cultist Rite of Awakening hotspot'
        : 'Clears Cultist pressure on the board';
    }
    case 'give_clue':
    case 'take_clue':
      return 'Consolidates matching town Clues for a Gate seal';
    case 'give_relic':
    case 'take_relic':
      return 'Hands a Maine Relic to the investigator who needs it';
    case 'play_relic':
      return 'Deploys a Maine Relic for tactical leverage';
    case 'walk':
    case 'take_bus':
    case 'correspondent_bus_hop':
    case 'use_gate': {
      const dest = state.locations[action.to];
      const destMeta = LOCATIONS[action.to];
      if (dest.shoggoths > 0) {
        return `Intercepts Shoggoth at ${destMeta.name}`;
      }
      if (dest.cultists >= 3) {
        return `Rushes to 3-Cultist hotspot at ${destMeta.name}`;
      }
      if (destMeta.isGate && !state.gates[destMeta.town].sealed) {
        return `Positions at open Gate in ${destMeta.name}`;
      }
      return `Advances position toward ${destMeta.name}`;
    }
    case 'esotericist_move_shoggoth':
      return 'Pulls Shoggoth away from open Gate';
    case 'esotericist_move_cultist':
    case 'esotericist_insane_move_cultists':
      return 'Breaks up Cultist cluster safely';
    case 'correspondent_insane_recover_clue':
      return 'Recovers needed town Clue from discard';
    case 'end_actions':
      return 'Concludes Actions phase and draws Clues';
    case 'advance_draw':
      return 'Draws Player cards';
    case 'continue_after_dread_rising':
      return 'Continues after Dread Rising';
    case 'advance_summon':
      return 'Resolves Summoning deck step';
    case 'resolve_hand_limit_discard':
      return 'Trims hand back to the 7-card limit';
    case 'resolve_insane_sanctuary':
      return 'Resolves Sanity check at Sanctuary';
    case 'resolve_atlach_nacha':
      return 'Balances Sanity vs. Cultist pressure';
    case 'resolve_folio_order':
      return 'Orders top Summoning cards safely';
    case 'resolve_shoggoth_tie_break':
      return 'Steers Shoggoth along safest path';
    case 'resolve_shudde_mell':
    case 'resolve_tsathoggua':
      return 'Allocates Old One penalty across the team';
  }
}

function estimateHeuristicWinProb(state: GameState): number {
  if (state.outcome.status === 'won') return 1;
  if (state.outcome.status === 'lost') return 0;

  let sealed = 0;
  for (const town of TOWN_IDS) {
    if (state.gates[town].sealed) sealed += 1;
  }
  const awakened = state.oldOneTrack.filter((s) => s.revealed).length;
  let cultists = 0;
  let shoggoths = 0;
  let hotspots = 0;
  for (const locId of LOCATION_IDS) {
    const loc = state.locations[locId];
    cultists += loc.cultists;
    shoggoths += loc.shoggoths;
    if (loc.cultists >= 3) hotspots += 1;
  }
  const insaneCount = state.investigators.filter((i) => i.isInsane).length;
  const deckFrac = state.playerDeck.length / 44;

  const score =
    0.15 +
    sealed * 0.65 -
    awakened * 0.42 -
    shoggoths * 0.25 -
    hotspots * 0.28 -
    Math.max(0, cultists - 12) * 0.08 -
    insaneCount * 0.25 +
    deckFrac * 0.45;
  return clamp01(1 / (1 + Math.exp(-score)));
}

function scoreSingleActionHeuristic(state: GameState, legal: LegalAction): number {
  const { action } = legal;
  const active = state.investigators[state.activePlayerIndex];

  switch (action.type) {
    case 'seal_gate':
      return 9.0;
    case 'defeat_shoggoth':
      return 6.5;
    case 'defeat_cultist': {
      const count = active ? state.locations[active.locationId].cultists : 1;
      if (count >= 3) return 6.2;
      if (count === 2) return 3.6;
      return 2.4;
    }
    case 'give_clue':
    case 'take_clue': {
      // Reward concentrating same-town Clues, penalize noisy back-and-forth trades
      const giverId = action.type === 'give_clue' ? active?.id : action.fromInvestigatorId;
      const receiverId = action.type === 'give_clue' ? action.toInvestigatorId : active?.id;
      const giver = state.investigators.find((i) => i.id === giverId);
      const receiver = state.investigators.find((i) => i.id === receiverId);
      const card = giver?.hand.find((c) => c.uid === action.cardUid);
      if (card && card.kind === 'clue' && giver && receiver && !state.gates[card.town].sealed) {
        const giverCount = giver.hand.filter((c) => c.kind === 'clue' && c.town === card.town).length;
        const recvCount = receiver.hand.filter((c) => c.kind === 'clue' && c.town === card.town).length;
        if (recvCount + 1 > giverCount) {
          return 4.5 + recvCount * 0.6;
        }
        return -0.5;
      }
      return 0.2;
    }
    case 'walk':
    case 'take_bus':
    case 'correspondent_bus_hop':
    case 'use_gate': {
      const dest = state.locations[action.to];
      const meta = LOCATIONS[action.to];
      let val = 1.1;
      if (dest.shoggoths > 0) val += 2.2;
      if (dest.cultists >= 3) val += 2.6;
      else if (dest.cultists === 2) val += 1.2;
      if (meta.isGate && !state.gates[meta.town].sealed && active) {
        const matchingClues = active.hand.filter(
          (c) => c.kind === 'clue' && c.town === meta.town,
        ).length;
        const needed = active.isInsane ? 4 : 5;
        if (matchingClues >= needed) {
          val += 4.5;
        } else if (matchingClues >= 3) {
          val += 1.4;
        }
      }
      if (action.type === 'take_bus') val -= 0.7; // preserve Clues unless needed
      if (action.type === 'use_gate') val -= 0.3; // sanity risk
      return val;
    }
    case 'esotericist_move_shoggoth': {
      const destMeta = LOCATIONS[action.to];
      return destMeta.isGate ? -1.5 : 3.2;
    }
    case 'esotericist_move_cultist':
    case 'esotericist_insane_move_cultists':
      return 2.0;
    case 'correspondent_insane_recover_clue':
      return 3.4;
    case 'play_relic':
      return 2.6;
    case 'give_relic':
    case 'take_relic':
      return 0.1;
    case 'end_actions':
      return state.actionsRemaining > 0 ? -2.0 : 4.0;
    case 'advance_draw':
    case 'continue_after_dread_rising':
    case 'advance_summon':
      return 5.0;
    case 'resolve_hand_limit_discard': {
      const inv = state.investigators.find((i) => i.id === action.investigatorId);
      const card = inv?.hand.find((c) => c.uid === action.cardUid);
      if (card && card.kind === 'clue') {
        // Prefer discarding Clues for already-sealed towns or lowest-count towns
        if (state.gates[card.town].sealed) return 5.0;
        const count = inv!.hand.filter((c) => c.kind === 'clue' && c.town === card.town).length;
        return 3.0 - count * 0.8;
      }
      return 0.5;
    }
    case 'resolve_atlach_nacha':
      return action.choice === 'place_cultist' && state.cultistSupply > 6 ? 2.5 : 1.5;
    case 'resolve_insane_sanctuary':
    case 'resolve_folio_order':
    case 'resolve_shoggoth_tie_break':
    case 'resolve_shudde_mell':
    case 'resolve_tsathoggua':
      return 2.0;
  }
}

export function scoreLegalActionsHeuristic(
  state: GameState,
  _eventHistory: readonly ResolutionEvent[],
  legalActions: readonly LegalAction[],
): CoachEvaluation {
  const winProb = estimateHeuristicWinProb(state);
  if (legalActions.length === 0) {
    return {
      winProb,
      modelSource: 'heuristic',
      ranked: [],
      suggestions: [],
    };
  }
  const logits = legalActions.map((entry) => scoreSingleActionHeuristic(state, entry));
  const probs = softmax(logits);
  const ranked: CoachRankedAction[] = legalActions
    .map((legalAction, idx) => ({
      action: legalAction.action,
      legalAction,
      prob: probs[idx] ?? 0,
      logit: logits[idx] ?? 0,
    }))
    .sort((a, b) => b.prob - a.prob);

  const suggestions: CoachSuggestion[] = ranked.slice(0, MAX_COACH_SUGGESTIONS).map((item) => ({
    action: item.action,
    label: item.legalAction.label,
    prob: item.prob,
    reason: describeActionReason(state, item.legalAction),
  }));

  return {
    winProb,
    modelSource: 'heuristic',
    ranked,
    suggestions,
  };
}

export const heuristicCoachScorer: CoachScorer = {
  source: 'heuristic',
  backend: 'heuristic',
  engineStatus: 'cpu',
  fallbackNotice: null,
  score: scoreLegalActionsHeuristic,
};

/**
 * Determines which Bot investigator (or `'any'` for collective prompts in an
 * all-bot match) must act next in `state`, or `null` when a human must act.
 */
export function getNextBotActor(
  state: GameState | null,
  lobby: LobbyState | null,
): InvestigatorId | 'any' | null {
  if (!state || state.outcome.status !== 'ongoing' || !lobby || lobby.phase !== 'in_game') {
    return null;
  }
  const promptOwner = getPendingPromptOwner(state);
  if (promptOwner === 'any') {
    const hasConnectedHuman = lobby.players.some(
      (p) => !p.isBot && !p.playerId.startsWith('vacant_') && p.connectionStatus !== 'offline',
    );
    const hasAnyBot = lobby.players.some((p) => p.isBot === true);
    return !hasConnectedHuman && hasAnyBot ? 'any' : null;
  }
  const targetId = promptOwner ?? getActiveInvestigatorId(state);
  if (!targetId) {
    return null;
  }
  return isInvestigatorBotControlled(lobby, targetId) ? targetId : null;
}

/**
 * Filters legal actions strictly to those owned by `botActor` so an AI Bot never
 * hijacks a human teammate's off-turn Relic or free trade.
 */
export function getBotLegalActions(
  state: GameState,
  botActor: InvestigatorId | 'any',
  engine: EngineAdapter,
): readonly LegalAction[] {
  const raw =
    botActor === 'any'
      ? engine.getLegalActions(state)
      : engine.getLegalActions(state, botActor);
  return raw.filter((entry) => {
    const req = getActionActorRequirement(state, entry.action);
    if (botActor === 'any') {
      return req.allowAnyAssignedPlayer;
    }
    return req.requiredInvestigatorId === botActor;
  });
}

/**
 * Picks the highest-scoring legal action for the currently active Bot seat.
 */
export function pickBotAction(params: {
  readonly state: GameState;
  readonly lobby: LobbyState;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly engine: EngineAdapter;
  readonly scorer: CoachScorer;
}): { readonly action: GameAction; readonly evaluation: CoachEvaluation } | null {
  const botActor = getNextBotActor(params.state, params.lobby);
  if (!botActor) {
    return null;
  }
  const legal = getBotLegalActions(params.state, botActor, params.engine);
  if (legal.length === 0) {
    return null;
  }
  const evaluation = params.scorer.score(params.state, params.eventHistory, legal);
  const top = evaluation.ranked[0];
  if (!top) {
    return null;
  }
  return { action: top.action, evaluation };
}

/**
 * Async counterpart to `pickBotAction` that uses `scorer.scoreAsync` when the
 * active scorer runs asynchronously (e.g. opt-in WebGPU Flagship).
 */
export async function pickBotActionAsync(params: {
  readonly state: GameState;
  readonly lobby: LobbyState;
  readonly eventHistory: readonly ResolutionEvent[];
  readonly engine: EngineAdapter;
  readonly scorer: CoachScorer;
}): Promise<{ readonly action: GameAction; readonly evaluation: CoachEvaluation } | null> {
  const botActor = getNextBotActor(params.state, params.lobby);
  if (!botActor) {
    return null;
  }
  const legal = getBotLegalActions(params.state, botActor, params.engine);
  if (legal.length === 0) {
    return null;
  }
  const evaluation = params.scorer.scoreAsync
    ? await params.scorer.scoreAsync(params.state, params.eventHistory, legal)
    : params.scorer.score(params.state, params.eventHistory, legal);
  const top = evaluation.ranked[0];
  if (!top) {
    return null;
  }
  return { action: top.action, evaluation };
}

/**
 * Lazily resolves the neural AI Coach scorer if `src/ai/` weights are available
 * in the bundle/deployment, caching the resolved scorer per engine preference
 * (`'cpu'` default vs `'webgpu'` opt-in) and falling back cleanly to
 * `heuristicCoachScorer` whenever weights are unavailable.
 */
const cachedScorerPromises = new Map<AiEnginePreference, Promise<CoachScorer>>();

export function loadDefaultCoachScorer(
  customLoader?: () => Promise<CoachScorer | null>,
  enginePreference: AiEnginePreference = 'cpu',
): Promise<CoachScorer> {
  if (customLoader) {
    return customLoader()
      .then((s) => s ?? heuristicCoachScorer)
      .catch(() => heuristicCoachScorer);
  }
  let cached = cachedScorerPromises.get(enginePreference);
  if (!cached) {
    cached = (async (): Promise<CoachScorer> => {
      try {
        // Real dynamic import lets Vite split `src/ai/` into a lazy chunk (0 KB until Coach/Bots activate)
        const mod = await import('../ai');
        const loaded = await mod.loadPreferredCoachModel({ enginePreference });
        const source: Exclude<CoachModelSource, 'none'> = loaded.model ? 'neural' : 'heuristic';

        const formatResult = (
          state: GameState,
          res: {
            readonly source: 'neural' | 'heuristic';
            readonly winProb: number;
            readonly ranked: readonly {
              readonly action: GameAction;
              readonly legalAction: LegalAction;
              readonly label: string;
              readonly prob: number;
              readonly logit: number;
              readonly reason: string;
            }[];
          },
        ): CoachEvaluation => {
          const modelSource = res.source === 'neural' ? 'neural' : 'heuristic';
          const ranked: CoachRankedAction[] = res.ranked.map((item) => ({
            action: item.action,
            legalAction: item.legalAction,
            prob: item.prob,
            logit: item.logit,
          }));
          const suggestions: CoachSuggestion[] = res.ranked
            .slice(0, MAX_COACH_SUGGESTIONS)
            .map((item) => ({
              action: item.action,
              label: item.label || item.legalAction.label,
              prob: item.prob,
              reason: item.reason || describeActionReason(state, item.legalAction),
            }));
          return {
            winProb: clamp01(res.winProb),
            modelSource,
            ranked,
            suggestions,
          };
        };

        const scorer: CoachScorer = {
          source,
          backend: loaded.backend,
          engineStatus: loaded.engineStatus,
          fallbackNotice: loaded.fallbackNotice,
          score(state, eventHistory, legalActions) {
            const res = mod.scoreLegalActionsUnified(
              state,
              eventHistory,
              legalActions,
              loaded.model,
            );
            return formatResult(state, res);
          },
          ...(loaded.model?.kind === 'v2_webgpu'
            ? {
                async scoreAsync(
                  state: GameState,
                  eventHistory: readonly ResolutionEvent[],
                  legalActions: readonly LegalAction[],
                ): Promise<CoachEvaluation> {
                  const res = await mod.scoreLegalActionsUnifiedAsync(
                    state,
                    eventHistory,
                    legalActions,
                    loaded.model,
                  );
                  return formatResult(state, res);
                },
              }
            : {}),
        };
        return scorer;
      } catch {
        return heuristicCoachScorer;
      }
    })();
    cachedScorerPromises.set(enginePreference, cached);
  }
  return cached;
}

export function resetCachedCoachScorer(): void {
  cachedScorerPromises.clear();
}
