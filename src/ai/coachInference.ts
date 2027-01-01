/**
 * Unified Dual-Tier V2 / V1 Browser AI Coach & Bot Inference Facade.
 *
 * Resolution priority:
 * 1. When `enginePreference === 'webgpu'` (explicit opt-in "Heavy AI"):
 *    Attempts lazy `Flagship-L` ONNX WebGPU (`./ai/flagship_v2_webgpu.onnx`).
 *    If WebGPU or the ONNX artifact is unavailable, falls back seamlessly to
 *    Fast CPU with `engineStatus: 'webgpu_unavailable'` and a human-readable notice.
 * 2. Default Fast CPU tier (`enginePreference === 'cpu'`):
 *    Prefers V2 CPU Student (`coach_manifest_v2.json` / `coach_weights_v2.json` +
 *    `coach_weights_v2.bin`, supporting both `CPUStudentV2` and `LoopedCPUStudentV2`).
 *    Cleanly falls back to V1 `coach_manifest.json` + `coach_weights.bin` when V2
 *    weights are not yet deployed, and finally to the built-in heuristic scorer.
 *
 * ZERO COLD-LOAD COST GUARANTEE:
 * - Neither weights nor `flagshipWebGpu.ts` are fetched until `loadPreferredCoachModel()`
 *   is explicitly invoked.
 */

import { getLegalActions } from '../engine/actions';
import { LOCATIONS, OLD_ONES, RELICS, TOWNS } from '../engine/catalog';
import type { GameState, LegalAction, ResolutionEvent } from '../engine/types';
import type {
  AiEnginePreference,
  AiEngineStatus,
  CoachBackendKind,
} from '../state/aiMode';
import {
  clearCpuStudentV2Cache,
  forwardCpuStudentV2,
  getCachedCpuStudentV2Model,
  loadCpuStudentV2Weights,
  type LoadedCpuStudentV2Model,
  type PublicObsV2,
} from './cpuStudentV2';
import { featurizePublicV2 } from './featurizerV2';
import type {
  LoadedFlagshipWebGpuModel,
  LoadFlagshipWebGpuOptions,
} from './flagshipWebGpu';
import {
  clearCoachModelCache,
  getCachedCoachModel,
  loadCoachWeights,
  scoreLegalActions,
  scoreLegalActionsHeuristic,
  type CoachScoreResult,
  type ForwardRawResult,
  type LoadedCoachModel,
  type RankedActionScore,
} from './inference';

const ACT_DENSE_V2_STRIDE = 20;

export type LoadedCpuCoachModel =
  | { readonly kind: 'v2_cpu'; readonly model: LoadedCpuStudentV2Model }
  | { readonly kind: 'v1_cpu'; readonly model: LoadedCoachModel };

export type LoadedUnifiedCoachModel =
  | {
      readonly kind: 'v2_webgpu';
      readonly flagship: LoadedFlagshipWebGpuModel;
      readonly cpuFallback: LoadedCpuCoachModel | null;
    }
  | LoadedCpuCoachModel;

export interface UnifiedCoachScoreResult extends CoachScoreResult {
  readonly backend: Exclude<CoachBackendKind, 'none'>;
}

export interface LoadPreferredCoachOptions {
  readonly baseUrl?: string;
  readonly enginePreference?: AiEnginePreference;
  readonly fetchFn?: typeof fetch;
  readonly v2ManifestFile?: string;
  readonly v1ManifestFile?: string;
  readonly webGpuOptions?: Omit<LoadFlagshipWebGpuOptions, 'baseUrl' | 'fetchFn'>;
}

export interface PreferredCoachLoadResult {
  readonly model: LoadedUnifiedCoachModel | null;
  readonly backend: Exclude<CoachBackendKind, 'none'>;
  readonly engineStatus: AiEngineStatus;
  readonly fallbackNotice: string | null;
}

// ---------------------------------------------------------------------------
// Concise 1926 Maine Action Reason Formatter for V2 Dense Columns (0..17 == V1)
// ---------------------------------------------------------------------------

function explainV2ActionReason(
  state: GameState,
  legalAction: LegalAction,
  actDense: Float32Array,
  denseBase: number,
): string {
  const a = legalAction.action;
  const sanityRisk = (actDense[denseBase + 1] ?? 0) > 0.5;
  const closerGate = actDense[denseBase + 10] ?? 0;
  const concDelta = (actDense[denseBase + 11] ?? 0) * 5.0;
  const causesIns = (actDense[denseBase + 15] ?? 0) > 0.5;
  const aux1 = actDense[denseBase + 16] ?? 0;
  const aux2 = actDense[denseBase + 17] ?? 0;

  switch (a.type) {
    case 'seal_gate': {
      const sealedSoFar = Object.values(state.gates).filter((g) => g.sealed).length;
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

function buildRankedFromV2Raw(
  state: GameState,
  actions: readonly LegalAction[],
  obs: PublicObsV2,
  raw: ForwardRawResult,
  backend: 'v2_cpu' | 'v2_webgpu',
): UnifiedCoachScoreResult {
  if (actions.length === 0) {
    return {
      source: 'neural',
      backend,
      winProb: raw.winProb,
      value: raw.value,
      ranked: [],
    };
  }

  if (actions.length === 1) {
    const only = actions[0]!;
    return {
      source: 'neural',
      backend,
      winProb: raw.winProb,
      value: raw.value,
      ranked: [
        {
          action: only.action,
          legalAction: only,
          label: only.label,
          prob: 1.0,
          logit: raw.logits[0] ?? 0,
          advantageDelta: 0,
          reason: explainV2ActionReason(state, only, obs.act_dense, 0),
        },
      ],
    };
  }

  let expectedLogit = 0;
  for (let k = 0; k < actions.length; k += 1) {
    expectedLogit += (raw.probs[k] ?? 0) * (raw.logits[k] ?? 0);
  }

  const ranked: RankedActionScore[] = actions.map((la, k) => {
    const logit = raw.logits[k] ?? 0;
    const prob = raw.probs[k] ?? 0;
    return {
      action: la.action,
      legalAction: la,
      label: la.label,
      prob,
      logit,
      advantageDelta: logit - expectedLogit,
      reason: explainV2ActionReason(state, la, obs.act_dense, k * ACT_DENSE_V2_STRIDE),
    };
  });
  ranked.sort((a, b) => b.prob - a.prob);

  return {
    source: 'neural',
    backend,
    winProb: raw.winProb,
    value: raw.value,
    ranked,
  };
}

// ---------------------------------------------------------------------------
// Unified Model Cache & V2-Preferred / V1-Fallback / Opt-In WebGPU Loader
// ---------------------------------------------------------------------------

let cachedUnifiedModel: LoadedUnifiedCoachModel | null = null;

export function getCachedUnifiedCoachModel(): LoadedUnifiedCoachModel | null {
  if (cachedUnifiedModel !== null) {
    return cachedUnifiedModel;
  }
  const v2 = getCachedCpuStudentV2Model();
  if (v2) {
    return { kind: 'v2_cpu', model: v2 };
  }
  const v1 = getCachedCoachModel();
  if (v1) {
    return { kind: 'v1_cpu', model: v1 };
  }
  return null;
}

export async function clearAllCoachCaches(): Promise<void> {
  cachedUnifiedModel = null;
  clearCpuStudentV2Cache();
  clearCoachModelCache();
  try {
    const webGpuMod = await import('./flagshipWebGpu');
    await webGpuMod.clearFlagshipWebGpuCache();
  } catch {
    // Ignore optional WebGPU module errors during cache clear.
  }
}

async function loadBestCpuModel(
  options: LoadPreferredCoachOptions,
): Promise<LoadedCpuCoachModel | null> {
  // 1. Prefer V2 CPU Student (`coach_manifest_v2.json` / `coach_weights_v2.json` + `.bin`)
  try {
    const v2 = await loadCpuStudentV2Weights(options.baseUrl, {
      manifestFile: options.v2ManifestFile,
      fetchFn: options.fetchFn,
    });
    return { kind: 'v2_cpu', model: v2 };
  } catch {
    // V2 weights not deployed yet -> fall back cleanly to V1.
  }

  // 2. Fallback to V1 ResMLP (`coach_manifest.json` + `coach_weights.bin`)
  try {
    const v1 = await loadCoachWeights(options.baseUrl, {
      manifestFile: options.v1ManifestFile,
      fetchFn: options.fetchFn,
    });
    return { kind: 'v1_cpu', model: v1 };
  } catch {
    return null;
  }
}

/**
 * Loads the preferred browser AI Coach model with full V2 -> V1 -> Heuristic
 * fallback and optional WebGPU Flagship opt-in.
 */
export async function loadPreferredCoachModel(
  options: LoadPreferredCoachOptions = {},
): Promise<PreferredCoachLoadResult> {
  const pref: AiEnginePreference = options.enginePreference ?? 'cpu';

  // Always resolve the fast CPU model (V2 preferred, V1 fallback) so CPU is instant
  // and WebGPU has a guaranteed zero-downtime fallback.
  const cpuModel = await loadBestCpuModel(options);

  if (pref !== 'webgpu') {
    cachedUnifiedModel = cpuModel;
    return {
      model: cpuModel,
      backend: cpuModel ? cpuModel.kind : 'heuristic',
      engineStatus: 'cpu',
      fallbackNotice: null,
    };
  }

  // Opt-in Heavy AI (WebGPU): lazily import `flagshipWebGpu.ts` ONLY when requested.
  try {
    const webGpuMod = await import('./flagshipWebGpu');
    const res = await webGpuMod.loadFlagshipWebGpuModel({
      ...options.webGpuOptions,
      baseUrl: options.baseUrl,
      fetchFn: options.fetchFn,
    });
    if (res.ok) {
      const unified: LoadedUnifiedCoachModel = {
        kind: 'v2_webgpu',
        flagship: res.model,
        cpuFallback: cpuModel,
      };
      cachedUnifiedModel = unified;
      return {
        model: unified,
        backend: 'v2_webgpu',
        engineStatus: 'webgpu',
        fallbackNotice: null,
      };
    }
    cachedUnifiedModel = cpuModel;
    return {
      model: cpuModel,
      backend: cpuModel ? cpuModel.kind : 'heuristic',
      engineStatus: 'webgpu_unavailable',
      fallbackNotice: res.reason,
    };
  } catch {
    cachedUnifiedModel = cpuModel;
    return {
      model: cpuModel,
      backend: cpuModel ? cpuModel.kind : 'heuristic',
      engineStatus: 'webgpu_unavailable',
      fallbackNotice: 'WebGPU Flagship unavailable — using Fast CPU Coach.',
    };
  }
}

// ---------------------------------------------------------------------------
// Unified Scoring APIs (Sync CPU + Async WebGPU)
// ---------------------------------------------------------------------------

function scoreWithCpuModel(
  state: GameState,
  eventHistory: readonly ResolutionEvent[],
  actions: readonly LegalAction[],
  cpuModel: LoadedCpuCoachModel | null,
): UnifiedCoachScoreResult {
  if (cpuModel === null) {
    const h = scoreLegalActionsHeuristic(state, eventHistory, actions);
    return { ...h, backend: 'heuristic' };
  }
  if (cpuModel.kind === 'v1_cpu') {
    const v1 = scoreLegalActions(state, eventHistory, actions, cpuModel.model);
    return { ...v1, backend: 'v1_cpu' };
  }
  const obs = featurizePublicV2(state, actions, eventHistory);
  const raw = forwardCpuStudentV2(cpuModel.model, obs);
  return buildRankedFromV2Raw(state, actions, obs, raw, 'v2_cpu');
}

/**
 * Synchronous scoring for CPU models (V2 CPU Student, V1 ResMLP, or Heuristic).
 * If passed a `v2_webgpu` model, scores synchronously via its paired CPU fallback.
 */
export function scoreLegalActionsUnified(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedUnifiedCoachModel | null,
): UnifiedCoachScoreResult {
  const active = model !== undefined ? model : getCachedUnifiedCoachModel();
  const actions = legalActions ?? getLegalActions(state);
  if (active === null) {
    return scoreWithCpuModel(state, eventHistory, actions, null);
  }
  if (active.kind === 'v2_webgpu') {
    return scoreWithCpuModel(state, eventHistory, actions, active.cpuFallback);
  }
  return scoreWithCpuModel(state, eventHistory, actions, active);
}

/**
 * Asynchronous scoring supporting opt-in WebGPU `Flagship-L` with automatic
 * per-call fallback to the paired CPU Student / V1 / Heuristic scorer on error.
 */
export async function scoreLegalActionsUnifiedAsync(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedUnifiedCoachModel | null,
): Promise<UnifiedCoachScoreResult> {
  const active = model !== undefined ? model : getCachedUnifiedCoachModel();
  const actions = legalActions ?? getLegalActions(state);
  if (active === null || active.kind !== 'v2_webgpu') {
    return scoreWithCpuModel(state, eventHistory, actions, active);
  }

  try {
    const obs = featurizePublicV2(state, actions, eventHistory);
    const webGpuMod = await import('./flagshipWebGpu');
    const raw = await webGpuMod.forwardFlagshipWebGpu(active.flagship, obs);
    return buildRankedFromV2Raw(state, actions, obs, raw, 'v2_webgpu');
  } catch {
    return scoreWithCpuModel(state, eventHistory, actions, active.cpuFallback);
  }
}

export function selectBotActionUnified(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedUnifiedCoachModel | null,
): RankedActionScore | null {
  const result = scoreLegalActionsUnified(state, eventHistory, legalActions, model);
  return result.ranked[0] ?? null;
}

export async function selectBotActionUnifiedAsync(
  state: GameState,
  eventHistory: readonly ResolutionEvent[] = [],
  legalActions?: readonly LegalAction[],
  model?: LoadedUnifiedCoachModel | null,
): Promise<RankedActionScore | null> {
  const result = await scoreLegalActionsUnifiedAsync(state, eventHistory, legalActions, model);
  return result.ranked[0] ?? null;
}
