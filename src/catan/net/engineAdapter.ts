/**
 * Engine adapter contract, viewer-safe legal-action helpers, and human-readable
 * Isles of Casco action labels bridging `src/catan/engine/` with `src/catan/net/`
 * and `src/catan/state/`.
 */

import {
  applyAction as engineApplyAction,
  assertInvariants as engineAssertInvariants,
  canonicalActionKey as engineCanonicalActionKey,
  createCatanGame as engineCreateCatanGame,
  getActingPlayerIndex as engineGetActingPlayerIndex,
  getLegalActions as engineGetLegalActions,
  normalizeCatanGameState as engineNormalizeCatanGameState,
  RESOURCE_DISPLAY,
  validateAction as engineValidateAction,
  type CatanAction,
  type CatanGameState,
  type CatanSetupConfig,
  type CatanTransitionResult,
  type PlayerIndex,
  type ResourceCounts,
  type ResourceId,
} from '../engine';
import type { CatanViewerState } from './redaction';

export interface CatanEngineAdapter {
  createGame(config: CatanSetupConfig): CatanTransitionResult;
  getActingPlayerIndex(state: CatanGameState): PlayerIndex;
  getLegalActions(
    state: CatanGameState,
    options?: { readonly includeDomesticTrades?: boolean },
  ): readonly CatanAction[];
  validateAction(
    state: CatanGameState,
    action: CatanAction,
    actorIndex?: PlayerIndex,
  ): string | null;
  applyAction(
    state: CatanGameState,
    action: CatanAction,
    actorIndex?: PlayerIndex,
  ): CatanTransitionResult;
  assertInvariants(state: CatanGameState): void;
  normalizeState(state: CatanGameState): CatanGameState;
  canonicalActionKey(action: CatanAction): string;
}

export const liveCatanEngineAdapter: CatanEngineAdapter = {
  createGame: engineCreateCatanGame,
  getActingPlayerIndex: engineGetActingPlayerIndex,
  getLegalActions: engineGetLegalActions,
  validateAction: engineValidateAction,
  applyAction: engineApplyAction,
  assertInvariants: engineAssertInvariants,
  normalizeState: engineNormalizeCatanGameState,
  canonicalActionKey: engineCanonicalActionKey,
};

export function getCatanPendingPromptOwner(state: CatanGameState): PlayerIndex | null {
  const top = state.promptQueue[0];
  return top !== undefined ? top.playerIndex : null;
}

export function getCatanActionActorSeat(state: CatanGameState): PlayerIndex {
  return engineGetActingPlayerIndex(state);
}

/**
 * Computes legal actions safely on BOTH authoritative `CatanGameState` and
 * redacted `CatanViewerState` (where `devDeck` is `[]` while `devDeckRemaining > 0`).
 *
 * Returns `[]` if the acting seat's hand is hidden from the viewer (so a guest
 * or spectator UI never computes bogus actions for another player's hidden hand).
 */
export function getViewerLegalActions(
  state: CatanGameState | CatanViewerState,
  options?: {
    readonly includeDomesticTrades?: boolean;
    readonly engine?: CatanEngineAdapter;
  },
): readonly CatanAction[] {
  if (state.outcome.status !== 'ongoing') {
    return [];
  }
  const engine = options?.engine ?? liveCatanEngineAdapter;
  const actingSeat = engine.getActingPlayerIndex(state);
  const viewerState = state as CatanViewerState;

  if (viewerState.isRedacted && !viewerState.viewerSeats.includes(actingSeat)) {
    return [];
  }

  return engine.getLegalActions(state, {
    includeDomesticTrades: options?.includeDomesticTrades,
  });
}

export function isCatanActionInLegalList(
  action: CatanAction,
  legalActions: readonly CatanAction[],
): boolean {
  const needle = engineCanonicalActionKey(action);
  for (const candidate of legalActions) {
    if (engineCanonicalActionKey(candidate) === needle) {
      return true;
    }
  }
  return false;
}

function resourceName(r: ResourceId): string {
  return RESOURCE_DISPLAY[r]?.displayName ?? r;
}

function formatBundleShort(bundle: ResourceCounts): string {
  const parts: string[] = [];
  if (bundle.timber > 0) parts.push(`${bundle.timber} ${resourceName('timber')}`);
  if (bundle.granite > 0) parts.push(`${bundle.granite} ${resourceName('granite')}`);
  if (bundle.wool > 0) parts.push(`${bundle.wool} ${resourceName('wool')}`);
  if (bundle.wheat > 0) parts.push(`${bundle.wheat} ${resourceName('wheat')}`);
  if (bundle.iron > 0) parts.push(`${bundle.iron} ${resourceName('iron')}`);
  return parts.join(' + ') || 'None';
}

export function formatCatanActionLabel(action: CatanAction): string {
  switch (action.type) {
    case 'place_setup_outpost':
      return `Place Outpost (V${String(action.vertexIndex).padStart(2, '0')})`;
    case 'place_setup_road':
      return `Place Timber Road (E${String(action.edgeIndex).padStart(2, '0')})`;
    case 'roll_dice':
      return 'Roll Dice';
    case 'discard_resource':
      return `Discard 1 ${resourceName(action.resource)}`;
    case 'move_robber':
      return `Move Brigand to Hex H${String(action.hexIndex).padStart(2, '0')}`;
    case 'steal_resource':
      return `Steal from Seat ${action.victimIndex + 1}`;
    case 'maritime_trade':
      return `Harbor Trade: ${resourceName(action.giveResource)} -> ${resourceName(action.receiveResource)}`;
    case 'propose_trade':
      return `Offer ${formatBundleShort(action.give)} for ${formatBundleShort(action.want)}`;
    case 'accept_trade':
      return 'Accept Trade';
    case 'decline_trade':
      return 'Decline Trade';
    case 'counter_trade':
      return `Counter: ${formatBundleShort(action.give)} for ${formatBundleShort(action.want)}`;
    case 'confirm_trade':
      return `Confirm Trade with Seat ${action.partnerIndex + 1}`;
    case 'cancel_trade':
      return 'Cancel Trade';
    case 'build_road':
      return `Build Timber Road (E${String(action.edgeIndex).padStart(2, '0')})`;
    case 'build_outpost':
      return `Build Outpost (V${String(action.vertexIndex).padStart(2, '0')})`;
    case 'build_city':
      return `Upgrade Port City (V${String(action.vertexIndex).padStart(2, '0')})`;
    case 'buy_dev_card':
      return 'Buy Development Card';
    case 'play_coast_guard':
      return 'Play Coast Guard';
    case 'play_road_works':
      return 'Play Road Works';
    case 'place_road_building_road':
      return `Free Timber Road (E${String(action.edgeIndex).padStart(2, '0')})`;
    case 'play_bountiful_catch':
      return 'Play Bountiful Catch';
    case 'take_year_of_plenty_resource':
      return `Take 1 ${resourceName(action.resource)}`;
    case 'play_harbor_monopoly':
      return `Harbor Monopoly: ${resourceName(action.resource)}`;
    case 'end_turn':
      return 'End Turn';
  }
}
