/**
 * Investigator role rules (all 7 Maine investigators, Sane & Insane sides)
 * for Elder Seals — The Four Thresholds of Maine.
 */

import {
  BASE_GATE_SEAL_CLUES,
  INVESTIGATOR_GATE_SEAL_CLUES,
  INVESTIGATORS,
  SHOGGOTH_DEFEAT_COST,
  SLAYER_SHOGGOTH_DEFEAT_COST,
} from './catalog';
import type { WalkStepMode } from './board';
import type {
  ClueCard,
  GameState,
  InvestigatorId,
  InvestigatorState,
  LocationId,
  RelicCard,
} from './types';

export function getInvestigator(state: GameState, id: InvestigatorId): InvestigatorState {
  const found = state.investigators.find((inv) => inv.id === id);
  if (!found) {
    throw new Error(`Investigator "${id}" is not in play in the current game.`);
  }
  return found;
}

export function getActiveInvestigator(state: GameState): InvestigatorState {
  const active = state.investigators[state.activePlayerIndex];
  if (!active) {
    throw new Error(`Invalid activePlayerIndex ${String(state.activePlayerIndex)}.`);
  }
  return active;
}

export function getInvestigatorMaxActions(inv: InvestigatorState): number {
  const def = INVESTIGATORS[inv.id];
  return inv.isInsane ? def.insane.maxActions : def.sane.maxActions;
}

export function getInvestigatorHandLimit(inv: InvestigatorState): number {
  const def = INVESTIGATORS[inv.id];
  return inv.isInsane ? def.insane.handLimit : def.sane.handLimit;
}

export function getWalkStepMode(inv: InvestigatorState): WalkStepMode {
  if (inv.id === 'chauffeur') {
    return inv.isInsane ? 'exactly_two' : 'one_or_two';
  }
  return 'one';
}

export function ignoresIthaqua(inv: InvestigatorState): boolean {
  return inv.id === 'chauffeur';
}

export function canTakeBus(inv: InvestigatorState): boolean {
  return !(inv.id === 'correspondent' && inv.isInsane);
}

export function canBusAnywhereWithAnyClue(inv: InvestigatorState): boolean {
  return inv.id === 'correspondent' && !inv.isInsane;
}

export function canUseCorrespondentBusHop(inv: InvestigatorState): boolean {
  return inv.id === 'correspondent' && !inv.isInsane;
}

export function canUseInsaneCorrespondentRecoverClue(inv: InvestigatorState): boolean {
  return (
    inv.id === 'correspondent' &&
    inv.isInsane &&
    !inv.usedInsaneCorrespondentFreeTakeThisTurn
  );
}

export function getDefeatCultistRemovalCount(
  inv: InvestigatorState,
  cultistsAtLocation: number,
): number {
  if (cultistsAtLocation <= 0) {
    return 0;
  }
  return inv.id === 'slayer' ? cultistsAtLocation : 1;
}

export function getDefeatShoggothActionCost(inv: InvestigatorState): number {
  if (inv.id === 'slayer' && !inv.isInsane && !inv.usedSlayerDiscountThisTurn) {
    return SLAYER_SHOGGOTH_DEFEAT_COST;
  }
  return SHOGGOTH_DEFEAT_COST;
}

export function getClueTradeActionCost(
  active: InvestigatorState,
  other: InvestigatorState,
): number {
  if (
    (active.id === 'investigator' && active.isInsane) ||
    (other.id === 'investigator' && other.isInsane)
  ) {
    return 2;
  }
  return 1;
}

export function canGiveRelic(giver: InvestigatorState): boolean {
  return !(giver.id === 'illusionist' && giver.isInsane);
}

export function canFreeTradeRelic(actor: InvestigatorState): boolean {
  return actor.id === 'illusionist' && !actor.isInsane;
}

export function getBaseSealGateClueCost(inv: InvestigatorState): number {
  return inv.id === 'investigator' ? INVESTIGATOR_GATE_SEAL_CLUES : BASE_GATE_SEAL_CLUES;
}

export function isExemptFromRelicSanityRoll(inv: InvestigatorState): boolean {
  return inv.id === 'illusionist' && inv.isInsane;
}

export function mustPlayRelicBeforeTurnEnds(inv: InvestigatorState): boolean {
  return (
    inv.id === 'illusionist' &&
    inv.isInsane &&
    !inv.playedRelicThisTurn &&
    inv.hand.some((card) => card.kind === 'relic')
  );
}

export function shouldTriggerInsaneSlayerEmptySpaceCheck(
  inv: InvestigatorState,
  destinationCultists: number,
  movedFromOtherLocation: boolean,
): boolean {
  return (
    movedFromOtherLocation &&
    inv.id === 'slayer' &&
    inv.isInsane &&
    !inv.triggeredInsaneSlayerCheckThisTurn &&
    destinationCultists === 0
  );
}

export function getInvestigatorsAtLocation(
  state: GameState,
  locationId: LocationId,
): readonly InvestigatorState[] {
  return state.investigators.filter((inv) => inv.locationId === locationId);
}

export function getRelicCardsInHand(inv: InvestigatorState): readonly RelicCard[] {
  return inv.hand.filter((c): c is RelicCard => c.kind === 'relic');
}

export function getClueCardsInHand(inv: InvestigatorState): readonly ClueCard[] {
  return inv.hand.filter((c): c is ClueCard => c.kind === 'clue');
}

export function areAllInvestigatorsInsane(state: GameState): boolean {
  return state.investigators.length > 0 && state.investigators.every((inv) => inv.isInsane);
}
