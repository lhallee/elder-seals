/**
 * Engine adapter contract and authorization/snapshot utilities bridging
 * `src/engine/` with `src/net/` and `src/state/`.
 */

import {
  applyAction as engineApplyAction,
  createBoardSnapshot as engineCreateBoardSnapshot,
  createGame as engineCreateGame,
  getBlockedReasons as engineGetBlockedReasons,
  getLegalActions as engineGetLegalActions,
  pickWinnableSeed as enginePickWinnableSeed,
  validateAction as engineValidateAction,
} from '../engine';
import type {
  BlockedActionReason,
  BoardVisualSnapshot,
  Difficulty,
  EngineStepResult,
  GameAction,
  GameState,
  InvestigatorId,
  LegalAction,
  PlayerCount,
  SetupConfig,
} from '../engine/types';

export interface WinnableSeedParams {
  readonly difficulty: Difficulty;
  readonly playerCount: PlayerCount;
  readonly investigators: readonly InvestigatorId[];
  readonly baseSeed: number;
}

export interface EngineAdapter {
  createGame(config: SetupConfig): EngineStepResult;
  getLegalActions(state: GameState, playerId?: InvestigatorId): readonly LegalAction[];
  getBlockedReasons(state: GameState, playerId?: InvestigatorId): readonly BlockedActionReason[];
  validateAction?(state: GameState, action: GameAction): string | null;
  applyAction(state: GameState, action: GameAction): EngineStepResult;
  /** Optional winnable/fair starting seed selector used when `winnableDealsOnly` is enabled. */
  pickWinnableSeed?(params: WinnableSeedParams): number;
}

/**
 * Default live deterministic rules engine wired directly to `src/engine/index.ts`.
 */
export const liveEngineAdapter: EngineAdapter = {
  createGame: engineCreateGame,
  getLegalActions: engineGetLegalActions,
  getBlockedReasons: engineGetBlockedReasons,
  validateAction: engineValidateAction,
  applyAction: engineApplyAction,
  pickWinnableSeed: (params) => enginePickWinnableSeed(params).seed,
};

/**
 * Derives an immutable `BoardVisualSnapshot` directly from a `GameState`.
 * Used when hydrating a loaded save, initial reconnect sync, or fallback display.
 */
export function createBoardVisualSnapshot(state: GameState): BoardVisualSnapshot {
  return engineCreateBoardSnapshot(state);
}

export function getActiveInvestigatorId(state: GameState): InvestigatorId | null {
  const active = state.investigators[state.activePlayerIndex];
  return active ? active.id : null;
}

/**
 * Returns which investigator currently owes a response to the top pending prompt,
 * `'any'` for collective table allocations (Shudde M'ell, Tsathoggua), or `null`
 * when no prompt is open.
 */
export function getPendingPromptOwner(state: GameState): InvestigatorId | 'any' | null {
  const top = state.pendingPromptQueue[0];
  if (!top) {
    return null;
  }
  switch (top.kind) {
    case 'hand_limit_discard':
    case 'insane_seal_sanctuary':
    case 'insane_illusionist_must_play_relic':
      return top.investigatorId;
    case 'atlach_nacha_choice':
      return top.pendingInvestigatorIds[0] ?? null;
    case 'bowdoin_folio_order':
      return top.actorId;
    case 'shoggoth_tie_break':
    case 'between_dread_rising':
    case 'between_summoning_cards':
    case 'post_summoning_window':
      return getActiveInvestigatorId(state);
    case 'shudde_mell_loss':
    case 'tsathoggua_discard':
      return 'any';
  }
}

export interface ActionActorRequirement {
  readonly requiredInvestigatorId: InvestigatorId | null;
  readonly allowAnyAssignedPlayer: boolean;
}

/**
 * Determines which investigator owns authority to issue `action` in `state`.
 * Used by HostAuthority to prevent one online guest from moving another guest's
 * investigator while still supporting off-turn Relics, free Illusionist trades,
 * and collective Old One prompts.
 */
export function getActionActorRequirement(
  state: GameState,
  action: GameAction,
): ActionActorRequirement {
  const activeId = getActiveInvestigatorId(state);

  switch (action.type) {
    case 'play_relic':
    case 'give_relic':
    case 'take_relic':
      return { requiredInvestigatorId: action.actorId, allowAnyAssignedPlayer: false };

    case 'resolve_hand_limit_discard':
    case 'resolve_insane_sanctuary':
    case 'resolve_atlach_nacha':
      return { requiredInvestigatorId: action.investigatorId, allowAnyAssignedPlayer: false };

    case 'resolve_folio_order': {
      const top = state.pendingPromptQueue[0];
      if (top && top.kind === 'bowdoin_folio_order') {
        return { requiredInvestigatorId: top.actorId, allowAnyAssignedPlayer: false };
      }
      return { requiredInvestigatorId: activeId, allowAnyAssignedPlayer: false };
    }

    case 'resolve_shudde_mell':
    case 'resolve_tsathoggua':
      return { requiredInvestigatorId: null, allowAnyAssignedPlayer: true };

    case 'walk':
    case 'take_bus':
    case 'correspondent_bus_hop':
    case 'use_gate':
    case 'defeat_cultist':
    case 'defeat_shoggoth':
    case 'give_clue':
    case 'take_clue':
    case 'seal_gate':
    case 'esotericist_move_cultist':
    case 'esotericist_move_shoggoth':
    case 'esotericist_insane_move_cultists':
    case 'correspondent_insane_recover_clue':
    case 'end_actions':
    case 'advance_draw':
    case 'continue_after_dread_rising':
    case 'advance_summon':
    case 'resolve_shoggoth_tie_break':
      return { requiredInvestigatorId: activeId, allowAnyAssignedPlayer: false };
  }
}

export function canonicalActionKey(action: GameAction): string {
  return JSON.stringify(sortObjectKeys(action));
}

function sortObjectKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortObjectKeys);
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const entry = (value as Record<string, unknown>)[key];
      if (entry !== undefined) {
        out[key] = sortObjectKeys(entry);
      }
    }
    return out;
  }
  return value;
}

/**
 * Checks whether a candidate action matches an entry returned by `getLegalActions`.
 */
export function isActionInLegalList(
  action: GameAction,
  legalActions: readonly LegalAction[],
): boolean {
  const needle = canonicalActionKey(action);
  for (const legal of legalActions) {
    if (canonicalActionKey(legal.action) === needle) {
      return true;
    }
  }
  return false;
}
