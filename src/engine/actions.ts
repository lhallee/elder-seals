/**
 * Legal action generation (`getLegalActions`), strict action validation
 * (`validateAction`), and "Why Is This Locked?" diagnostics (`getBlockedReasons`)
 * for Elder Seals — The Four Thresholds of Maine.
 */

import {
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  MAX_CULTISTS_PER_LOCATION,
  RELICS,
  TOWNS,
} from './catalog';
import {
  areAdjacent,
  areTownsConnected,
  getCultistTwoStepMoves,
  getOtherBusStops,
  getOtherOpenGates,
  getTownLocations,
  getWalkOptions,
  isBusStop,
  isOpenGate,
  isValidWalkPath,
} from './board';
import {
  canBusAnywhereWithAnyClue,
  canFreeTradeRelic,
  canGiveRelic,
  canTakeBus,
  canUseCorrespondentBusHop,
  canUseInsaneCorrespondentRecoverClue,
  getActiveInvestigator,
  getBaseSealGateClueCost,
  getClueCardsInHand,
  getClueTradeActionCost,
  getDefeatShoggothActionCost,
  getInvestigator,
  getInvestigatorsAtLocation,
  getRelicCardsInHand,
  getWalkStepMode,
} from './investigators';
import {
  canChooseLoseSanityForAtlachNacha,
  enumerateShuddeMellAllocations,
  enumerateTsathogguaDiscardOptions,
  isIthaquaBlockingWalk,
  isNyarlathotepBlockingGates,
  isYigActive,
  isYogSothothActive,
  validateShuddeMellAllocations,
  validateTsathogguaDiscards,
} from './oldOnes';
import {
  checkRelicTiming,
  enumerateLegalRelicPayloads,
  validateRelicPayload,
} from './relics';
import type {
  BlockedActionReason,
  ClueCard,
  GameAction,
  GameState,
  InvestigatorId,
  InvestigatorState,
  LegalAction,
  LocationId,
  TownId,
} from './types';

// ---------------------------------------------------------------------------
// Seal Gate Helper (Yig + Abyssal Fresnel Lens + Harbor Detective)
// ---------------------------------------------------------------------------

export interface SealGateRequirementCheck {
  readonly valid: boolean;
  readonly reason?: string;
}

export function validateSealGateClues(
  state: GameState,
  actor: InvestigatorState,
  gateTown: TownId,
  discardCardUids: readonly string[],
): SealGateRequirementCheck {
  const seen = new Set<string>();
  let matchingCount = 0;
  let connectedCount = 0;

  for (const uid of discardCardUids) {
    if (seen.has(uid)) {
      return { valid: false, reason: `Duplicate card "${uid}" in Seal Gate discard.` };
    }
    seen.add(uid);
    const card = actor.hand.find((c) => c.uid === uid);
    if (!card) {
      return { valid: false, reason: `Card "${uid}" is not in ${actor.displayName}'s hand.` };
    }
    if (card.kind !== 'clue') {
      return { valid: false, reason: `Only Clue cards may be discarded to Seal a Gate ("${uid}" is a Relic).` };
    }
    if (card.town === gateTown) {
      matchingCount += 1;
    } else if (areTownsConnected(gateTown, card.town)) {
      connectedCount += 1;
    } else {
      return {
        valid: false,
        reason: `${TOWNS[card.town].name} Clue is neither ${TOWNS[gateTown].name} nor a directly connected town.`,
      };
    }
  }

  const baseMatching = getBaseSealGateClueCost(actor);
  const yigActive = isYigActive(state);
  const lensDiscount = state.activeRelicEffects.nextGateSealCostReduction;

  if (!yigActive) {
    const requiredMatching = Math.max(0, baseMatching - lensDiscount);
    if (connectedCount !== 0 || matchingCount !== requiredMatching) {
      return {
        valid: false,
        reason: `Sealing ${TOWNS[gateTown].name}'s Gate requires exactly ${String(requiredMatching)} ${TOWNS[gateTown].name} Clue cards.`,
      };
    }
    return { valid: true };
  }

  // Yig is active: +1 Clue from a connected town
  if (lensDiscount <= 0) {
    if (matchingCount !== baseMatching || connectedCount !== 1) {
      return {
        valid: false,
        reason: `With Yig awake, sealing ${TOWNS[gateTown].name}'s Gate requires ${String(baseMatching)} ${TOWNS[gateTown].name} Clues plus 1 Clue from a connected town.`,
      };
    }
    return { valid: true };
  }

  // Yig + Abyssal Fresnel Lens (-1 discount may apply to matching OR connected-town card)
  const waivedConnected =
    matchingCount === Math.max(0, baseMatching - Math.max(0, lensDiscount - 1)) &&
    connectedCount === 0;
  const discountedMatching =
    matchingCount === Math.max(0, baseMatching - lensDiscount) && connectedCount === 1;

  if (!waivedConnected && !discountedMatching) {
    return {
      valid: false,
      reason: `With Yig and Abyssal Fresnel Lens active, discard either ${String(baseMatching)} ${TOWNS[gateTown].name} Clues (waiving Yig's connected Clue) or ${String(Math.max(0, baseMatching - 1))} ${TOWNS[gateTown].name} Clues plus 1 connected-town Clue.`,
    };
  }
  return { valid: true };
}

function enumerateSealGateOptions(
  state: GameState,
  actor: InvestigatorState,
  gateTown: TownId,
): readonly LegalAction[] {
  const matchingClues = getClueCardsInHand(actor).filter((c) => c.town === gateTown);
  const connectedByTown = new Map<TownId, ClueCard>();
  for (const clue of getClueCardsInHand(actor)) {
    if (areTownsConnected(gateTown, clue.town) && !connectedByTown.has(clue.town)) {
      connectedByTown.set(clue.town, clue);
    }
  }

  const baseMatching = getBaseSealGateClueCost(actor);
  const yigActive = isYigActive(state);
  const lensDiscount = state.activeRelicEffects.nextGateSealCostReduction;
  const results: LegalAction[] = [];

  if (!yigActive) {
    const req = Math.max(0, baseMatching - lensDiscount);
    if (matchingClues.length >= req) {
      const uids = matchingClues.slice(0, req).map((c) => c.uid);
      results.push({
        action: { type: 'seal_gate', discardCardUids: uids },
        category: 'seal_gate',
        actionCost: 1,
        label: `Seal ${TOWNS[gateTown].name} Gate (${String(req)} Clues)`,
        summary: `Discard ${String(req)} ${TOWNS[gateTown].name} Clues to seal the Gate and clear 1 Cultist from each location in ${TOWNS[gateTown].name}.`,
      });
    }
    return results;
  }

  // Yig active
  if (lensDiscount > 0) {
    const reqIfWaiveConnected = Math.max(0, baseMatching - Math.max(0, lensDiscount - 1));
    if (matchingClues.length >= reqIfWaiveConnected) {
      const uids = matchingClues.slice(0, reqIfWaiveConnected).map((c) => c.uid);
      results.push({
        action: { type: 'seal_gate', discardCardUids: uids },
        category: 'seal_gate',
        actionCost: 1,
        label: `Seal ${TOWNS[gateTown].name} Gate (Lens Waives Yig)`,
        summary: `Discard ${String(reqIfWaiveConnected)} ${TOWNS[gateTown].name} Clues (Abyssal Fresnel Lens waives Yig's connected-town Clue).`,
      });
    }
  }

  const reqWithConnected = Math.max(0, baseMatching - lensDiscount);
  if (matchingClues.length >= reqWithConnected && connectedByTown.size > 0) {
    for (const [connTown, connClue] of connectedByTown.entries()) {
      const uids = [
        ...matchingClues.slice(0, reqWithConnected).map((c) => c.uid),
        connClue.uid,
      ];
      results.push({
        action: { type: 'seal_gate', discardCardUids: uids },
        category: 'seal_gate',
        actionCost: 1,
        label: `Seal ${TOWNS[gateTown].name} Gate (+1 ${TOWNS[connTown].name} Clue)`,
        summary: `Discard ${String(reqWithConnected)} ${TOWNS[gateTown].name} Clues and 1 ${TOWNS[connTown].name} Clue (Yig).`,
      });
    }
  }

  return results;
}

// ---------------------------------------------------------------------------
// Cultist Repositioning Helper (Lighthouse Keeper)
// ---------------------------------------------------------------------------

function isLegalCultistDestination(
  _state: GameState,
  from: LocationId,
  to: LocationId,
  currentToCount: number,
): string | null {
  if (from === to) {
    return 'Cultist destination must differ from origin.';
  }
  if (currentToCount >= MAX_CULTISTS_PER_LOCATION) {
    return `${LOCATIONS[to].name} already has ${String(MAX_CULTISTS_PER_LOCATION)} Cultists.`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Open Free Illusionist Relic Trade Window Check
// ---------------------------------------------------------------------------

export function isFreeIllusionistRelicTradeWindowOpen(state: GameState): boolean {
  if (state.outcome.status !== 'ongoing') {
    return false;
  }
  const top = state.pendingPromptQueue[0];
  if (top === undefined) {
    return state.summoningProgress === null && state.continuationStack.length === 0;
  }
  if (top.kind === 'between_dread_rising') {
    return !state.continuationStack.some((f) => f.kind === 'dread_rising_step');
  }
  if (top.kind === 'between_summoning_cards' || top.kind === 'post_summoning_window') {
    return true;
  }
  return false;
}

/**
 * Returns `true` iff at least one investigator currently has a voluntary
 * non-actions-phase-only Relic play OR a Sane Illusionist free Relic trade
 * available in an inter-card / post-Summoning window.
 */
export function hasAnyVoluntaryRelicOrFreeTradeWindowAction(state: GameState): boolean {
  if (state.outcome.status !== 'ongoing') {
    return false;
  }
  const active = getActiveInvestigator(state);
  const yogActive = isYogSothothActive(state);

  for (const inv of state.investigators) {
    if (!yogActive || inv.id === active.id) {
      for (const card of getRelicCardsInHand(inv)) {
        if (RELICS[card.relicId].actionsPhaseOnly) {
          continue;
        }
        if (enumerateLegalRelicPayloads(state, inv.id, card.relicId, false).length > 0) {
          return true;
        }
      }
    }
    if (canFreeTradeRelic(inv)) {
      const coLocated = getInvestigatorsAtLocation(state, inv.locationId).filter(
        (other) => other.id !== inv.id,
      );
      if (coLocated.length > 0) {
        if (getRelicCardsInHand(inv).length > 0) {
          return true;
        }
        for (const other of coLocated) {
          if (canGiveRelic(other) && getRelicCardsInHand(other).length > 0) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Permutation Helper for Bowdoin Folio (<= 4 cards => <= 24 permutations)
// ---------------------------------------------------------------------------

function enumeratePermutations<T>(items: readonly T[]): readonly (readonly T[])[] {
  if (items.length <= 1) {
    return [items];
  }
  const results: T[][] = [];
  const used = new Array<boolean>(items.length).fill(false);
  const current: T[] = [];

  function backtrack(): void {
    if (current.length === items.length) {
      results.push([...current]);
      return;
    }
    for (let i = 0; i < items.length; i += 1) {
      if (used[i]) {
        continue;
      }
      used[i] = true;
      current.push(items[i]!);
      backtrack();
      current.pop();
      used[i] = false;
    }
  }

  backtrack();
  return results;
}

// ---------------------------------------------------------------------------
// Strict Action Validator (Single Source of Truth for `applyAction`)
// ---------------------------------------------------------------------------

/**
 * Strictly validate whether `action` is legal in `state`.
 * Returns `null` if legal, or a descriptive error string if illegal.
 */
export function validateAction(state: GameState, action: GameAction): string | null {
  if (state.outcome.status !== 'ongoing') {
    return `Cannot execute action "${action.type}" after game has ended (${state.outcome.status}).`;
  }

  const active = getActiveInvestigator(state);
  const topPrompt = state.pendingPromptQueue[0];

  // --- Prompt-specific actions ---
  switch (action.type) {
    case 'resolve_hand_limit_discard': {
      if (topPrompt?.kind !== 'hand_limit_discard') {
        return 'No Hand Limit discard prompt is currently active.';
      }
      if (action.investigatorId !== topPrompt.investigatorId) {
        return `Hand Limit discard belongs to ${topPrompt.investigatorId}, not ${action.investigatorId}.`;
      }
      const inv = getInvestigator(state, action.investigatorId);
      if (!inv.hand.some((c) => c.uid === action.cardUid)) {
        return `Card "${action.cardUid}" is not in ${inv.displayName}'s hand.`;
      }
      return null;
    }

    case 'resolve_shoggoth_tie_break': {
      if (topPrompt?.kind !== 'shoggoth_tie_break') {
        return 'No Shoggoth tie-break prompt is currently active.';
      }
      if (!topPrompt.candidateNextLocations.includes(action.chosenNextLocation)) {
        return `Location "${action.chosenNextLocation}" is not among optimal tie-break steps [${topPrompt.candidateNextLocations.join(', ')}].`;
      }
      return null;
    }

    case 'resolve_insane_sanctuary': {
      if (topPrompt?.kind !== 'insane_seal_sanctuary') {
        return 'No Insane Sanctuary teleport prompt is currently active.';
      }
      if (action.investigatorId !== topPrompt.investigatorId) {
        return `Sanctuary choice belongs to ${topPrompt.investigatorId}, not ${action.investigatorId}.`;
      }
      if (!topPrompt.choices.includes(action.sanctuary)) {
        return `Invalid sanctuary "${action.sanctuary}".`;
      }
      return null;
    }

    case 'resolve_atlach_nacha': {
      if (topPrompt?.kind !== 'atlach_nacha_choice') {
        return 'No Atlach-Nacha prompt is currently active.';
      }
      const expectedId = topPrompt.pendingInvestigatorIds[0];
      if (action.investigatorId !== expectedId) {
        return `Atlach-Nacha choice belongs to ${String(expectedId)}, not ${action.investigatorId}.`;
      }
      const inv = getInvestigator(state, action.investigatorId);
      if (action.choice === 'lose_sanity' && !canChooseLoseSanityForAtlachNacha(inv)) {
        return `${inv.displayName} cannot choose to lose Sanity for Atlach-Nacha (must be Sane with at least 2 Sanity).`;
      }
      if (
        action.choice === 'place_cultist' &&
        state.gates[LOCATIONS[inv.locationId].town].warded &&
        canChooseLoseSanityForAtlachNacha(inv)
      ) {
        return `${inv.displayName} cannot choose Cultist placement inside Granite-Warded ${TOWNS[LOCATIONS[inv.locationId].town].name} while able to lose 1 Sanity.`;
      }
      return null;
    }

    case 'resolve_shudde_mell': {
      if (topPrompt?.kind !== 'shudde_mell_loss') {
        return "No Shudde M'ell Sanity loss prompt is currently active.";
      }
      return validateShuddeMellAllocations(
        state,
        topPrompt.totalSanityToLose,
        action.allocations,
      );
    }

    case 'resolve_tsathoggua': {
      if (topPrompt?.kind !== 'tsathoggua_discard') {
        return 'No Tsathoggua discard prompt is currently active.';
      }
      return validateTsathogguaDiscards(
        state,
        topPrompt.totalCardsToDiscard,
        action.discards,
      );
    }

    case 'resolve_folio_order': {
      if (topPrompt?.kind !== 'bowdoin_folio_order') {
        return 'No Bowdoin Folio reorder prompt is currently active.';
      }
      if (action.orderedCardUids.length !== topPrompt.peekedCards.length) {
        return `Bowdoin Folio expects exactly ${String(topPrompt.peekedCards.length)} card UIDs.`;
      }
      const expected = new Set(topPrompt.peekedCards.map((c) => c.uid));
      const seen = new Set<string>();
      for (const uid of action.orderedCardUids) {
        if (!expected.has(uid) || seen.has(uid)) {
          return `orderedCardUids must be an exact permutation of the peeked Bowdoin Folio cards.`;
        }
        seen.add(uid);
      }
      return null;
    }

    case 'continue_after_dread_rising': {
      if (topPrompt?.kind !== 'between_dread_rising') {
        return 'No between-Dread-Rising window is currently active.';
      }
      return null;
    }

    case 'play_relic': {
      const actor = state.investigators.find((inv) => inv.id === action.actorId);
      if (!actor) {
        return `Investigator "${action.actorId}" is not in play.`;
      }
      const card = actor.hand.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'relic') {
        return `Relic card "${action.cardUid}" is not in ${actor.displayName}'s hand.`;
      }
      if (card.relicId !== action.payload.relicId) {
        return `Relic payload "${action.payload.relicId}" does not match card "${card.relicId}".`;
      }
      const timing = checkRelicTiming(state, action.actorId, card.relicId);
      if (!timing.allowed) {
        return timing.explanation;
      }
      return validateRelicPayload(state, action.actorId, action.payload);
    }

    case 'give_relic': {
      const actor = state.investigators.find((inv) => inv.id === action.actorId);
      const target = state.investigators.find((inv) => inv.id === action.toInvestigatorId);
      if (!actor || !target) {
        return 'Both investigators in give_relic must be in play.';
      }
      if (actor.id === target.id) {
        return 'Cannot give a Relic to yourself.';
      }
      if (actor.locationId !== target.locationId) {
        return 'Investigators must occupy the same location to trade Relics.';
      }
      if (!canGiveRelic(actor)) {
        return 'Insane Antiquarian Illusionist may no longer Give Relics.';
      }
      const card = actor.hand.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'relic') {
        return `Relic card "${action.cardUid}" is not in ${actor.displayName}'s hand.`;
      }

      const wantsFree =
        action.asFreeIllusionistAction === true ||
        (canFreeTradeRelic(actor) &&
          (actor.id !== active.id ||
            state.turnPhase !== 'actions' ||
            state.actionsRemaining < 1 ||
            topPrompt?.kind === 'between_dread_rising' ||
            topPrompt?.kind === 'between_summoning_cards' ||
            topPrompt?.kind === 'post_summoning_window'));

      if (wantsFree) {
        if (!canFreeTradeRelic(actor)) {
          return 'Only a Sane Antiquarian Illusionist may perform free Relic trades.';
        }
        if (!isFreeIllusionistRelicTradeWindowOpen(state)) {
          return 'Free Relic trades cannot interrupt an active card or prompt resolution.';
        }
        return null;
      }

      if (topPrompt !== undefined) {
        return `Cannot perform give_relic while prompt "${topPrompt.kind}" is pending.`;
      }
      if (state.turnPhase !== 'actions' || state.continuationStack.length > 0) {
        return 'Paid Relic trades are only legal during the Actions phase.';
      }
      if (actor.id !== active.id) {
        return 'Only the active investigator may perform a paid Relic trade.';
      }
      if (!canFreeTradeRelic(actor) && state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Give Relic.';
      }
      return null;
    }

    case 'take_relic': {
      const actor = state.investigators.find((inv) => inv.id === action.actorId);
      const giver = state.investigators.find((inv) => inv.id === action.fromInvestigatorId);
      if (!actor || !giver) {
        return 'Both investigators in take_relic must be in play.';
      }
      if (actor.id === giver.id) {
        return 'Cannot take a Relic from yourself.';
      }
      if (actor.locationId !== giver.locationId) {
        return 'Investigators must occupy the same location to trade Relics.';
      }
      if (!canGiveRelic(giver)) {
        return 'Cannot take a Relic from an Insane Antiquarian Illusionist (they may no longer Give Relics).';
      }
      const card = giver.hand.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'relic') {
        return `Relic card "${action.cardUid}" is not in ${giver.displayName}'s hand.`;
      }

      const wantsFree =
        action.asFreeIllusionistAction === true ||
        (canFreeTradeRelic(actor) &&
          (actor.id !== active.id ||
            state.turnPhase !== 'actions' ||
            state.actionsRemaining < 1 ||
            topPrompt?.kind === 'between_dread_rising' ||
            topPrompt?.kind === 'between_summoning_cards' ||
            topPrompt?.kind === 'post_summoning_window'));

      if (wantsFree) {
        if (!canFreeTradeRelic(actor)) {
          return 'Only a Sane Antiquarian Illusionist may perform free Relic trades.';
        }
        if (!isFreeIllusionistRelicTradeWindowOpen(state)) {
          return 'Free Relic trades cannot interrupt an active card or prompt resolution.';
        }
        return null;
      }

      if (topPrompt !== undefined) {
        return `Cannot perform take_relic while prompt "${topPrompt.kind}" is pending.`;
      }
      if (state.turnPhase !== 'actions' || state.continuationStack.length > 0) {
        return 'Paid Relic trades are only legal during the Actions phase.';
      }
      if (actor.id !== active.id) {
        return 'Only the active investigator may perform a paid Relic trade.';
      }
      if (!canFreeTradeRelic(actor) && state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Take Relic.';
      }
      return null;
    }

    default:
      if (
        action.type === 'advance_summon' &&
        (topPrompt?.kind === 'between_summoning_cards' ||
          topPrompt?.kind === 'post_summoning_window')
      ) {
        return null;
      }
      break;
  }

  // All remaining actions require empty prompt queue & empty continuation stack
  if (topPrompt !== undefined) {
    return `Action "${action.type}" is blocked until pending prompt "${topPrompt.kind}" is resolved.`;
  }
  if (state.continuationStack.length > 0) {
    return `Action "${action.type}" cannot run while multi-step resolution is in progress.`;
  }

  // Phase advancement actions
  if (action.type === 'advance_draw') {
    if (state.turnPhase !== 'draw') {
      return `advance_draw is only legal during the Draw phase (currently "${state.turnPhase}").`;
    }
    return null;
  }

  if (action.type === 'advance_summon') {
    if (state.turnPhase !== 'summon' || state.summoningProgress !== null) {
      return `advance_summon is only legal at the start of the Summoning phase (currently "${state.turnPhase}").`;
    }
    return null;
  }

  // All remaining actions require Actions phase
  if (state.turnPhase !== 'actions') {
    return `Action "${action.type}" is only legal during the Actions phase (currently "${state.turnPhase}").`;
  }

  if (action.type === 'end_actions') {
    return null;
  }

  switch (action.type) {
    case 'walk': {
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Walk.';
      }
      if (isIthaquaBlockingWalk(state, active)) {
        return 'Ithaqua is awake: you must first Defeat a Cultist here before Walking out of a location with 2 or more Cultists.';
      }
      if (!LOCATIONS[action.to]) {
        return `Unknown destination location "${action.to}".`;
      }
      if (action.via !== undefined && !LOCATIONS[action.via]) {
        return `Unknown intermediate location "${action.via}".`;
      }
      const mode = getWalkStepMode(active);
      if (!isValidWalkPath(active.locationId, action.to, action.via, mode)) {
        if (mode === 'exactly_two') {
          return 'Insane Timberland Driver must Walk exactly 2 connected locations.';
        }
        return `Invalid Walk path from ${active.locationId} to ${action.to}${action.via ? ` via ${action.via}` : ''}.`;
      }
      return null;
    }

    case 'take_bus': {
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Take the Bus.';
      }
      if (!canTakeBus(active)) {
        return 'Insane Gazette Correspondent may no longer Take the Bus.';
      }
      if (!isBusStop(active.locationId)) {
        return `${LOCATIONS[active.locationId].name} is not a Bus Stop.`;
      }
      if (!LOCATIONS[action.to]) {
        return `Unknown destination "${action.to}".`;
      }
      if (action.to === active.locationId) {
        return 'Must travel to a different location when Taking the Bus.';
      }
      const card = active.hand.find((c) => c.uid === action.discardCardUid);
      if (!card || card.kind !== 'clue') {
        return `Card "${action.discardCardUid}" is not a Clue card in ${active.displayName}'s hand.`;
      }
      if (!canBusAnywhereWithAnyClue(active)) {
        const currentTown = LOCATIONS[active.locationId].town;
        const destTown = LOCATIONS[action.to].town;
        if (card.town !== currentTown && card.town !== destTown) {
          return `Discarding a ${TOWNS[card.town].name} Clue only allows Bus travel to ${TOWNS[card.town].name} (or anywhere if it matches your current town ${TOWNS[currentTown].name}).`;
        }
      }
      return null;
    }

    case 'correspondent_bus_hop': {
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining for Bus Stop hop.';
      }
      if (!canUseCorrespondentBusHop(active)) {
        return 'Only a Sane Gazette Correspondent may hop between Bus Stops without discarding a card.';
      }
      if (!isBusStop(active.locationId)) {
        return 'Must currently stand on a Bus Stop to use Bus Stop hop.';
      }
      if (!LOCATIONS[action.to] || !isBusStop(action.to) || action.to === active.locationId) {
        return 'Destination must be a different Bus Stop.';
      }
      return null;
    }

    case 'use_gate': {
      if (isNyarlathotepBlockingGates(state)) {
        return 'Nyarlathotep is awake: investigators may no longer Traverse Gates.';
      }
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Traverse Gate.';
      }
      if (!isOpenGate(state.gates, active.locationId)) {
        return `${LOCATIONS[active.locationId].name} is not an open Gate.`;
      }
      if (!LOCATIONS[action.to] || !isOpenGate(state.gates, action.to) || action.to === active.locationId) {
        return `${action.to} is not another open Gate.`;
      }
      return null;
    }

    case 'defeat_cultist': {
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Defeat a Cultist.';
      }
      if (state.locations[active.locationId].cultists < 1) {
        return `No Cultists present at ${LOCATIONS[active.locationId].name}.`;
      }
      return null;
    }

    case 'defeat_shoggoth': {
      if (state.locations[active.locationId].shoggoths < 1) {
        return `No Shoggoth present at ${LOCATIONS[active.locationId].name}.`;
      }
      const cost = getDefeatShoggothActionCost(active);
      if (state.actionsRemaining < cost) {
        return `Defeating a Shoggoth requires ${String(cost)} actions (only ${String(state.actionsRemaining)} remaining).`;
      }
      return null;
    }

    case 'give_clue': {
      const target = state.investigators.find((inv) => inv.id === action.toInvestigatorId);
      if (!target || target.id === active.id) {
        return `Invalid target investigator "${action.toInvestigatorId}" for Give Clue.`;
      }
      if (target.locationId !== active.locationId) {
        return 'Both investigators must occupy the same location to trade a Clue.';
      }
      const cost = getClueTradeActionCost(active, target);
      if (state.actionsRemaining < cost) {
        return `Trading a Clue here requires ${String(cost)} actions (only ${String(state.actionsRemaining)} remaining).`;
      }
      const card = active.hand.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'clue') {
        return `Clue card "${action.cardUid}" is not in ${active.displayName}'s hand.`;
      }
      const currentTown = LOCATIONS[active.locationId].town;
      if (card.town !== currentTown) {
        return `Clue card must match your shared town (${TOWNS[currentTown].name}), not ${TOWNS[card.town].name}.`;
      }
      return null;
    }

    case 'take_clue': {
      const source = state.investigators.find((inv) => inv.id === action.fromInvestigatorId);
      if (!source || source.id === active.id) {
        return `Invalid source investigator "${action.fromInvestigatorId}" for Take Clue.`;
      }
      if (source.locationId !== active.locationId) {
        return 'Both investigators must occupy the same location to trade a Clue.';
      }
      const cost = getClueTradeActionCost(active, source);
      if (state.actionsRemaining < cost) {
        return `Trading a Clue here requires ${String(cost)} actions (only ${String(state.actionsRemaining)} remaining).`;
      }
      const card = source.hand.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'clue') {
        return `Clue card "${action.cardUid}" is not in ${source.displayName}'s hand.`;
      }
      const currentTown = LOCATIONS[active.locationId].town;
      if (card.town !== currentTown) {
        return `Clue card must match your shared town (${TOWNS[currentTown].name}), not ${TOWNS[card.town].name}.`;
      }
      return null;
    }

    case 'seal_gate': {
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to Seal a Gate.';
      }
      const loc = LOCATIONS[active.locationId];
      if (!loc.isGate) {
        return `${loc.name} is not a Gate location.`;
      }
      if (state.gates[loc.town].sealed) {
        return `${TOWNS[loc.town].name}'s Gate is already sealed.`;
      }
      const check = validateSealGateClues(state, active, loc.town, action.discardCardUids);
      return check.valid ? null : (check.reason ?? 'Invalid Clue cards for Seal Gate.');
    }

    case 'esotericist_move_cultist': {
      if (active.id !== 'esotericist' || active.isInsane) {
        return 'Only a Sane Lighthouse Keeper may move a Cultist up to 2 spaces.';
      }
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to move a Cultist.';
      }
      if (!LOCATIONS[action.from] || !LOCATIONS[action.to]) {
        return 'Invalid origin or destination location for Lighthouse Keeper Cultist move.';
      }
      if (state.locations[action.from].cultists < 1) {
        return `No Cultist present at ${LOCATIONS[action.from].name}.`;
      }
      if (!isValidWalkPath(action.from, action.to, action.via, 'one_or_two')) {
        return 'Cultist must move 1 or 2 connected steps along board routes.';
      }
      return isLegalCultistDestination(
        state,
        action.from,
        action.to,
        state.locations[action.to].cultists,
      );
    }

    case 'esotericist_move_shoggoth': {
      if (active.id !== 'esotericist' || active.isInsane) {
        return 'Only a Sane Lighthouse Keeper may move a Shoggoth.';
      }
      if (state.actionsRemaining < 2) {
        return 'Moving a Shoggoth requires 2 actions.';
      }
      if (!LOCATIONS[action.from] || !LOCATIONS[action.to]) {
        return 'Invalid origin or destination location for Shoggoth move.';
      }
      if (state.locations[action.from].shoggoths < 1) {
        return `No Shoggoth present at ${LOCATIONS[action.from].name}.`;
      }
      if (!areAdjacent(action.from, action.to)) {
        return `${LOCATIONS[action.to].name} is not adjacent to ${LOCATIONS[action.from].name}.`;
      }
      return null;
    }

    case 'esotericist_insane_move_cultists': {
      if (active.id !== 'esotericist' || !active.isInsane) {
        return 'Only an Insane Lighthouse Keeper may use Insane Cultist repositioning.';
      }
      if (state.actionsRemaining < 1) {
        return 'Insufficient actions remaining to move Cultists.';
      }
      if (action.moves.length < 1 || action.moves.length > 2) {
        return 'Insane Lighthouse Keeper must move 1 or 2 distinct Cultists.';
      }
      const outgoing = new Map<LocationId, number>();
      const incoming = new Map<LocationId, number>();

      for (const move of action.moves) {
        if (!LOCATIONS[move.from] || !LOCATIONS[move.to]) {
          return 'Invalid location in Insane Lighthouse Keeper Cultist moves.';
        }
        if (move.from === move.to) {
          return 'Cultist destination must differ from origin.';
        }
        if (!areAdjacent(move.from, move.to)) {
          return `Each Cultist may only move 1 connected step (${move.from} -> ${move.to} is not adjacent).`;
        }
        const out = (outgoing.get(move.from) ?? 0) + 1;
        if (out > state.locations[move.from].cultists) {
          return `Cannot move ${String(out)} distinct Cultists from ${LOCATIONS[move.from].name} (only ${String(state.locations[move.from].cultists)} initially present).`;
        }
        outgoing.set(move.from, out);
        incoming.set(move.to, (incoming.get(move.to) ?? 0) + 1);
      }

      for (const [locId, inc] of incoming.entries()) {
        const finalCount = state.locations[locId].cultists - (outgoing.get(locId) ?? 0) + inc;
        if (finalCount > MAX_CULTISTS_PER_LOCATION) {
          return `${LOCATIONS[locId].name} would exceed ${String(MAX_CULTISTS_PER_LOCATION)} Cultists (${String(finalCount)}).`;
        }
      }
      return null;
    }

    case 'correspondent_insane_recover_clue': {
      if (!canUseInsaneCorrespondentRecoverClue(active)) {
        return 'Insane Gazette Correspondent Clue recovery is unavailable or already used this turn.';
      }
      const card = state.playerDiscard.find((c) => c.uid === action.cardUid);
      if (!card || card.kind !== 'clue') {
        return `Clue card "${action.cardUid}" is not in the Player discard pile.`;
      }
      const currentTown = LOCATIONS[active.locationId].town;
      if (card.town !== currentTown) {
        return `Recovered Clue must match your current town (${TOWNS[currentTown].name}).`;
      }
      return null;
    }
  }
}

// ---------------------------------------------------------------------------
// Legal Action Enumeration (`getLegalActions`)
// ---------------------------------------------------------------------------

function appendPlayRelicActionsForPlayer(
  state: GameState,
  actor: InvestigatorState,
  actions: LegalAction[],
): void {
  for (const relicCard of getRelicCardsInHand(actor)) {
    const timing = checkRelicTiming(state, actor.id, relicCard.relicId);
    if (!timing.allowed) {
      continue;
    }
    const payloadOptions = enumerateLegalRelicPayloads(state, actor.id, relicCard.relicId);
    for (const opt of payloadOptions) {
      actions.push({
        action: {
          type: 'play_relic',
          actorId: actor.id,
          cardUid: relicCard.uid,
          payload: opt.payload,
        },
        category: 'play_relic',
        actionCost: 0,
        label: opt.label,
        summary: opt.summary,
      });
    }
  }
}

function appendFreeIllusionistRelicTrades(
  state: GameState,
  illusionist: InvestigatorState,
  actions: LegalAction[],
): void {
  if (!canFreeTradeRelic(illusionist) || !isFreeIllusionistRelicTradeWindowOpen(state)) {
    return;
  }
  const peers = getInvestigatorsAtLocation(state, illusionist.locationId).filter(
    (inv) => inv.id !== illusionist.id,
  );
  if (peers.length === 0) {
    return;
  }

  for (const peer of peers) {
    for (const relic of getRelicCardsInHand(illusionist)) {
      actions.push({
        action: {
          type: 'give_relic',
          actorId: illusionist.id,
          toInvestigatorId: peer.id,
          cardUid: relic.uid,
          asFreeIllusionistAction: true,
        },
        category: 'trade_relic',
        actionCost: 0,
        label: `Give ${RELICS[relic.relicId].name} to ${peer.displayName} (Free)`,
        summary: `Free Antiquarian Illusionist Relic transfer at ${LOCATIONS[illusionist.locationId].name}.`,
      });
    }
    if (canGiveRelic(peer)) {
      for (const relic of getRelicCardsInHand(peer)) {
        actions.push({
          action: {
            type: 'take_relic',
            actorId: illusionist.id,
            fromInvestigatorId: peer.id,
            cardUid: relic.uid,
            asFreeIllusionistAction: true,
          },
          category: 'trade_relic',
          actionCost: 0,
          label: `Take ${RELICS[relic.relicId].name} from ${peer.displayName} (Free)`,
          summary: `Free Antiquarian Illusionist Relic transfer at ${LOCATIONS[illusionist.locationId].name}.`,
        });
      }
    }
  }
}

/**
 * Enumerate legal actions available right now.
 * If `playerId` is supplied, returns only actions that investigator may execute;
 * if omitted, returns all legal actions across all investigators in play.
 */
export function getLegalActions(
  state: GameState,
  playerId?: InvestigatorId,
): readonly LegalAction[] {
  if (state.outcome.status !== 'ongoing') {
    return [];
  }

  if (playerId !== undefined && !state.investigators.some((inv) => inv.id === playerId)) {
    return [];
  }

  const actions: LegalAction[] = [];
  const active = getActiveInvestigator(state);
  const topPrompt = state.pendingPromptQueue[0];

  const isPlayerMatch = (ownerId: InvestigatorId): boolean =>
    playerId === undefined || playerId === ownerId;

  // -------------------------------------------------------------------------
  // Case 1: A Pending Interactive Prompt Is Active
  // -------------------------------------------------------------------------
  if (topPrompt !== undefined) {
    switch (topPrompt.kind) {
      case 'hand_limit_discard': {
        if (isPlayerMatch(topPrompt.investigatorId)) {
          const inv = getInvestigator(state, topPrompt.investigatorId);
          // Deduplicate Clue discards by town for concise list
          const seenClueTowns = new Set<TownId>();
          for (const card of inv.hand) {
            if (card.kind === 'clue') {
              if (seenClueTowns.has(card.town)) {
                continue;
              }
              seenClueTowns.add(card.town);
              actions.push({
                action: {
                  type: 'resolve_hand_limit_discard',
                  investigatorId: inv.id,
                  cardUid: card.uid,
                },
                category: 'resolve_prompt',
                actionCost: 0,
                label: `Discard ${TOWNS[card.town].name} Clue`,
                summary: `Discard down toward hand limit (${String(topPrompt.mustReduceTo)}).`,
              });
            } else {
              actions.push({
                action: {
                  type: 'resolve_hand_limit_discard',
                  investigatorId: inv.id,
                  cardUid: card.uid,
                },
                category: 'resolve_prompt',
                actionCost: 0,
                label: `Discard ${RELICS[card.relicId].name}`,
                summary: `Discard Relic down toward hand limit (${String(topPrompt.mustReduceTo)}).`,
              });
            }
          }
          // Recipient may also play any legal Relic from their hand instead of discarding
          appendPlayRelicActionsForPlayer(state, inv, actions);
        }
        return actions;
      }

      case 'shoggoth_tie_break': {
        if (isPlayerMatch(active.id)) {
          for (const nextLoc of topPrompt.candidateNextLocations) {
            actions.push({
              action: {
                type: 'resolve_shoggoth_tie_break',
                chosenNextLocation: nextLoc,
              },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `Move Shoggoth to ${LOCATIONS[nextLoc].name}`,
              summary: `Tie-break: advance Shoggoth from ${LOCATIONS[topPrompt.shoggothFrom].name} to ${LOCATIONS[nextLoc].name}.`,
            });
          }
        }
        return actions;
      }

      case 'insane_seal_sanctuary': {
        if (isPlayerMatch(topPrompt.investigatorId)) {
          for (const sanctuary of topPrompt.choices) {
            actions.push({
              action: {
                type: 'resolve_insane_sanctuary',
                investigatorId: topPrompt.investigatorId,
                sanctuary,
              },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `Recover at ${LOCATIONS[sanctuary].name}`,
              summary: `Teleport to ${LOCATIONS[sanctuary].name}, restore full Sanity, and gain +1 action.`,
            });
          }
        }
        return actions;
      }

      case 'atlach_nacha_choice': {
        const nextId = topPrompt.pendingInvestigatorIds[0];
        if (nextId !== undefined && isPlayerMatch(nextId)) {
          const inv = getInvestigator(state, nextId);
          const canLoseSanity = canChooseLoseSanityForAtlachNacha(inv);
          if (canLoseSanity) {
            actions.push({
              action: {
                type: 'resolve_atlach_nacha',
                investigatorId: inv.id,
                choice: 'lose_sanity',
              },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `${inv.displayName}: Lose 1 Sanity`,
              summary: 'Pay 1 Sanity to prevent Atlach-Nacha from placing a Cultist on your space.',
            });
          }
          const blockedByWard =
            state.gates[LOCATIONS[inv.locationId].town].warded && canLoseSanity;
          if (!blockedByWard) {
            actions.push({
              action: {
                type: 'resolve_atlach_nacha',
                investigatorId: inv.id,
                choice: 'place_cultist',
              },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `${inv.displayName}: Place 1 Cultist at ${LOCATIONS[inv.locationId].name}`,
              summary: canLoseSanity
                ? `Keep your Sanity and place 1 Cultist at ${LOCATIONS[inv.locationId].name}.`
                : `Mandatory (Insane or 1 Sanity remaining): place 1 Cultist at ${LOCATIONS[inv.locationId].name}.`,
            });
          }
        }
        return actions;
      }

      case 'shudde_mell_loss': {
        if (isPlayerMatch(active.id)) {
          const allocs = enumerateShuddeMellAllocations(state, topPrompt.totalSanityToLose);
          for (const alloc of allocs) {
            const parts = Object.entries(alloc)
              .filter(([, v]) => v > 0)
              .map(([id, v]) => {
                const inv = getInvestigator(state, id as InvestigatorId);
                return `${inv.displayName} -${String(v)}`;
              });
            actions.push({
              action: { type: 'resolve_shudde_mell', allocations: alloc },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `Sanity Loss: ${parts.join(', ')}`,
              summary: `Collectively lose ${String(topPrompt.totalSanityToLose)} Sanity for Shudde M'ell.`,
            });
          }
        }
        return actions;
      }

      case 'tsathoggua_discard': {
        if (isPlayerMatch(active.id)) {
          const options = enumerateTsathogguaDiscardOptions(state, topPrompt.totalCardsToDiscard);
          for (const discards of options) {
            const summaryParts = discards.map((d) => {
              const inv = getInvestigator(state, d.investigatorId);
              const card = inv.hand.find((c) => c.uid === d.cardUid);
              const cardLabel =
                card?.kind === 'clue'
                  ? `${TOWNS[card.town].name} Clue`
                  : card?.kind === 'relic'
                    ? RELICS[card.relicId].name
                    : d.cardUid;
              return `${inv.displayName}: ${cardLabel}`;
            });
            actions.push({
              action: { type: 'resolve_tsathoggua', discards },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `Discard ${String(discards.length)} Card${discards.length === 1 ? '' : 's'}`,
              summary: summaryParts.join(' · '),
            });
          }
        }
        return actions;
      }

      case 'bowdoin_folio_order': {
        if (isPlayerMatch(topPrompt.actorId)) {
          const perms = enumeratePermutations(topPrompt.peekedCards);
          for (const perm of perms) {
            const labels = perm.map((card) =>
              card.kind === 'clue'
                ? `${TOWNS[card.town].name} Clue`
                : card.kind === 'relic'
                  ? RELICS[card.relicId].name
                  : 'Dread Rising',
            );
            actions.push({
              action: {
                type: 'resolve_folio_order',
                orderedCardUids: perm.map((c) => c.uid),
              },
              category: 'resolve_prompt',
              actionCost: 0,
              label: `Order: ${labels.join(' → ')}`,
              summary: 'Place cards back on top of Player deck (leftmost card drawn first).',
            });
          }
        }
        return actions;
      }

      case 'between_dread_rising': {
        if (isPlayerMatch(active.id)) {
          actions.push({
            action: { type: 'continue_after_dread_rising' },
            category: 'advance_phase',
            actionCost: 0,
            label: 'Resolve Next Dread Rising Card',
            summary: `Continue to resolve the next Dread Rising card (${String(topPrompt.remainingDreadRisingCount)} remaining).`,
          });
        }
        // Any eligible player may play Relics (non-actions-phase-only) or Sane Illusionist free trade
        for (const inv of state.investigators) {
          if (!isPlayerMatch(inv.id)) {
            continue;
          }
          appendPlayRelicActionsForPlayer(state, inv, actions);
          if (inv.id === 'illusionist') {
            appendFreeIllusionistRelicTrades(state, inv, actions);
          }
        }
        return actions;
      }

      case 'between_summoning_cards': {
        if (isPlayerMatch(active.id)) {
          actions.push({
            action: { type: 'advance_summon' },
            category: 'advance_phase',
            actionCost: 0,
            label: 'Draw Next Summoning Card',
            summary: `Continue Summoning (${String(topPrompt.cardsRemainingToDraw)} card${topPrompt.cardsRemainingToDraw === 1 ? '' : 's'} remaining).`,
          });
        }
        for (const inv of state.investigators) {
          if (!isPlayerMatch(inv.id)) {
            continue;
          }
          appendPlayRelicActionsForPlayer(state, inv, actions);
          if (inv.id === 'illusionist') {
            appendFreeIllusionistRelicTrades(state, inv, actions);
          }
        }
        return actions;
      }

      case 'post_summoning_window': {
        if (isPlayerMatch(active.id)) {
          actions.push({
            action: { type: 'advance_summon' },
            category: 'advance_phase',
            actionCost: 0,
            label: 'End Turn',
            summary: 'Finish the Summoning phase and pass the turn to the next investigator.',
          });
        }
        for (const inv of state.investigators) {
          if (!isPlayerMatch(inv.id)) {
            continue;
          }
          appendPlayRelicActionsForPlayer(state, inv, actions);
          if (inv.id === 'illusionist') {
            appendFreeIllusionistRelicTrades(state, inv, actions);
          }
        }
        return actions;
      }

      case 'insane_illusionist_must_play_relic': {
        if (isPlayerMatch(topPrompt.investigatorId)) {
          const inv = getInvestigator(state, topPrompt.investigatorId);
          appendPlayRelicActionsForPlayer(state, inv, actions);
        }
        return actions;
      }
    }
  }

  // Defensive: no actions if internal continuations remain unresolved
  if (state.continuationStack.length > 0) {
    return [];
  }

  // -------------------------------------------------------------------------
  // Case 2: Open Window (No Pending Prompt) — Relics & Sane Illusionist Trades
  // -------------------------------------------------------------------------
  for (const inv of state.investigators) {
    if (!isPlayerMatch(inv.id)) {
      continue;
    }
    appendPlayRelicActionsForPlayer(state, inv, actions);
    if (inv.id === 'illusionist') {
      appendFreeIllusionistRelicTrades(state, inv, actions);
    }
  }

  // -------------------------------------------------------------------------
  // Case 3: Phase-Specific Active Player Actions
  // -------------------------------------------------------------------------
  if (!isPlayerMatch(active.id)) {
    return actions;
  }

  if (state.turnPhase === 'draw') {
    actions.push({
      action: { type: 'advance_draw' },
      category: 'advance_phase',
      actionCost: 0,
      label: 'Draw 2 Player Cards',
      summary: 'Draw the top 2 cards from the Player deck and resolve any Dread Rising cards.',
    });
    return actions;
  }

  if (state.turnPhase === 'summon') {
    if (state.summoningProgress === null) {
      actions.push({
        action: { type: 'advance_summon' },
        category: 'advance_phase',
        actionCost: 0,
        label: state.activeRelicEffects.skipNextSummoningStep
          ? 'Skip Summoning Step (Granite Sea-Fetish)'
          : 'Begin Summoning Phase',
        summary: state.activeRelicEffects.skipNextSummoningStep
          ? 'Granite Sea-Fetish skips drawing Summoning cards this turn.'
          : 'Reveal Summoning cards according to the current Summoning Rate.',
      });
    }
    return actions;
  }

  if (state.turnPhase !== 'actions') {
    return actions;
  }

  // Always allow ending Actions phase voluntarily (even with actions remaining)
  actions.push({
    action: { type: 'end_actions' },
    category: 'end_actions',
    actionCost: 0,
    label: state.actionsRemaining > 0 ? 'End Actions Early' : 'Proceed to Draw Phase',
    summary: 'Finish the Actions phase and move to the Draw Cards phase.',
  });

  // Free 0-action role ability: Insane Gazette Correspondent Clue recovery
  if (canUseInsaneCorrespondentRecoverClue(active)) {
    const currentTown = LOCATIONS[active.locationId].town;
    const matchClue = state.playerDiscard.find(
      (c): c is ClueCard => c.kind === 'clue' && c.town === currentTown,
    );
    if (matchClue) {
      actions.push({
        action: { type: 'correspondent_insane_recover_clue', cardUid: matchClue.uid },
        category: 'role_ability',
        actionCost: 0,
        label: `Reclaim ${TOWNS[currentTown].name} Clue (Free)`,
        summary: `Once per turn: take a ${TOWNS[currentTown].name} Clue from the Player discard pile for 0 actions.`,
      });
    }
  }

  if (state.actionsRemaining < 1) {
    return actions;
  }

  // 1. Walk
  if (!isIthaquaBlockingWalk(state, active)) {
    const walkMode = getWalkStepMode(active);
    for (const opt of getWalkOptions(active.locationId, walkMode)) {
      const action: GameAction =
        opt.via !== undefined
          ? { type: 'walk', to: opt.to, via: opt.via }
          : { type: 'walk', to: opt.to };
      actions.push({
        action,
        category: 'walk',
        actionCost: 1,
        label: `Walk to ${LOCATIONS[opt.to].name}`,
        summary:
          opt.via !== undefined
            ? `Move 2 routes via ${LOCATIONS[opt.via].name} to ${LOCATIONS[opt.to].name}.`
            : `Walk along route to ${LOCATIONS[opt.to].name}.`,
      });
    }
  }

  // 2. Take the Bus
  if (canTakeBus(active) && isBusStop(active.locationId)) {
    const currentTown = LOCATIONS[active.locationId].town;
    const clueByTown = new Map<TownId, ClueCard>();
    for (const clue of getClueCardsInHand(active)) {
      if (!clueByTown.has(clue.town)) {
        clueByTown.set(clue.town, clue);
      }
    }

    const busAnywhere = canBusAnywhereWithAnyClue(active);
    for (const [clueTown, clueCard] of clueByTown.entries()) {
      const destinations: readonly LocationId[] =
        busAnywhere || clueTown === currentTown
          ? LOCATION_IDS.filter((id) => id !== active.locationId)
          : getTownLocations(clueTown).filter((id) => id !== active.locationId);

      for (const dest of destinations) {
        actions.push({
          action: { type: 'take_bus', to: dest, discardCardUid: clueCard.uid },
          category: 'take_bus',
          actionCost: 1,
          label: `Bus to ${LOCATIONS[dest].name} (${TOWNS[clueTown].name} Clue)`,
          summary: `Discard a ${TOWNS[clueTown].name} Clue to ride the bus to ${LOCATIONS[dest].name}.`,
        });
      }
    }
  }

  // 2b. Sane Gazette Correspondent Bus-Stop Hop (1 action, no discard)
  if (canUseCorrespondentBusHop(active) && isBusStop(active.locationId)) {
    for (const dest of getOtherBusStops(active.locationId)) {
      actions.push({
        action: { type: 'correspondent_bus_hop', to: dest },
        category: 'correspondent_bus_hop',
        actionCost: 1,
        label: `Bus Hop to ${LOCATIONS[dest].name} (No Card)`,
        summary: `Gazette Correspondent ability: travel directly to ${LOCATIONS[dest].name} for 1 action without discarding.`,
      });
    }
  }

  // 3. Traverse Gate (Use a Gate)
  if (!isNyarlathotepBlockingGates(state) && isOpenGate(state.gates, active.locationId)) {
    for (const otherGate of getOtherOpenGates(state.gates, active.locationId)) {
      actions.push({
        action: { type: 'use_gate', to: otherGate },
        category: 'use_gate',
        actionCost: 1,
        label: `Traverse Gate to ${LOCATIONS[otherGate].name}`,
        summary: `Step through the threshold to ${LOCATIONS[otherGate].name}, then roll the Sanity Die.`,
      });
    }
  }

  // 4. Defeat Cultist
  if (state.locations[active.locationId].cultists > 0) {
    const removesAll = active.id === 'slayer';
    actions.push({
      action: { type: 'defeat_cultist' },
      category: 'defeat_cultist',
      actionCost: 1,
      label: removesAll
        ? `Defeat All Cultists (${String(state.locations[active.locationId].cultists)})`
        : 'Defeat 1 Cultist',
      summary: removesAll
        ? `Deepwater Harpooner clears all Cultists at ${LOCATIONS[active.locationId].name}.`
        : `Remove 1 Cultist from ${LOCATIONS[active.locationId].name}.`,
    });
  }

  // 5. Defeat Shoggoth
  if (state.locations[active.locationId].shoggoths > 0) {
    const cost = getDefeatShoggothActionCost(active);
    if (state.actionsRemaining >= cost) {
      actions.push({
        action: { type: 'defeat_shoggoth' },
        category: 'defeat_shoggoth',
        actionCost: cost,
        label: `Defeat Shoggoth (${String(cost)} Action${cost === 1 ? '' : 's'})`,
        summary: `Banish 1 Shoggoth at ${LOCATIONS[active.locationId].name} and draw 1 Relic from the Reserve.`,
      });
    }
  }

  // 6 & 7. Share Clue & Paid Share Relic with co-located investigators
  const peers = getInvestigatorsAtLocation(state, active.locationId).filter(
    (inv) => inv.id !== active.id,
  );
  const currentTown = LOCATIONS[active.locationId].town;
  const activeMatchingClue = getClueCardsInHand(active).find(
    (c) => c.town === currentTown,
  );

  for (const peer of peers) {
    const clueCost = getClueTradeActionCost(active, peer);
    if (state.actionsRemaining >= clueCost) {
      if (activeMatchingClue) {
        actions.push({
          action: {
            type: 'give_clue',
            toInvestigatorId: peer.id,
            cardUid: activeMatchingClue.uid,
          },
          category: 'trade_clue',
          actionCost: clueCost,
          label: `Give ${TOWNS[currentTown].name} Clue to ${peer.displayName}`,
          summary: `Transfer 1 ${TOWNS[currentTown].name} Clue to ${peer.displayName} (${String(clueCost)} action${clueCost === 1 ? '' : 's'}).`,
        });
      }
      const peerMatchingClue = getClueCardsInHand(peer).find(
        (c) => c.town === currentTown,
      );
      if (peerMatchingClue) {
        actions.push({
          action: {
            type: 'take_clue',
            fromInvestigatorId: peer.id,
            cardUid: peerMatchingClue.uid,
          },
          category: 'trade_clue',
          actionCost: clueCost,
          label: `Take ${TOWNS[currentTown].name} Clue from ${peer.displayName}`,
          summary: `Receive 1 ${TOWNS[currentTown].name} Clue from ${peer.displayName} (${String(clueCost)} action${clueCost === 1 ? '' : 's'}).`,
        });
      }
    }

    // Paid Relic trades (skip if active is Sane Illusionist because free trades were already added!)
    if (!canFreeTradeRelic(active)) {
      if (canGiveRelic(active)) {
        for (const relic of getRelicCardsInHand(active)) {
          actions.push({
            action: {
              type: 'give_relic',
              actorId: active.id,
              toInvestigatorId: peer.id,
              cardUid: relic.uid,
            },
            category: 'trade_relic',
            actionCost: 1,
            label: `Give ${RELICS[relic.relicId].name} to ${peer.displayName}`,
            summary: `Transfer ${RELICS[relic.relicId].name} to ${peer.displayName} (1 action).`,
          });
        }
      }
      if (canGiveRelic(peer)) {
        for (const relic of getRelicCardsInHand(peer)) {
          actions.push({
            action: {
              type: 'take_relic',
              actorId: active.id,
              fromInvestigatorId: peer.id,
              cardUid: relic.uid,
            },
            category: 'trade_relic',
            actionCost: 1,
            label: `Take ${RELICS[relic.relicId].name} from ${peer.displayName}`,
            summary: `Take ${RELICS[relic.relicId].name} from ${peer.displayName} (1 action).`,
          });
        }
      }
    }
  }

  // 8. Seal a Gate
  if (isOpenGate(state.gates, active.locationId)) {
    actions.push(...enumerateSealGateOptions(state, active, currentTown));
  }

  // 9. Lighthouse Keeper (Esotericist) Special Actions
  if (active.id === 'esotericist' && !active.isInsane) {
    // Move any 1 Cultist 1 or 2 steps (1 action)
    for (const from of LOCATION_IDS) {
      if (state.locations[from].cultists < 1) {
        continue;
      }
      for (const opt of getCultistTwoStepMoves(from)) {
        if (
          isLegalCultistDestination(state, from, opt.to, state.locations[opt.to].cultists) !==
          null
        ) {
          continue;
        }
        const action: GameAction =
          opt.via !== undefined
            ? { type: 'esotericist_move_cultist', from, to: opt.to, via: opt.via }
            : { type: 'esotericist_move_cultist', from, to: opt.to };
        actions.push({
          action,
          category: 'role_ability',
          actionCost: 1,
          label: `Shift Cultist: ${LOCATIONS[from].name} → ${LOCATIONS[opt.to].name}`,
          summary: `Move 1 Cultist from ${LOCATIONS[from].name} to ${LOCATIONS[opt.to].name}.`,
        });
      }
    }

    // Move any 1 Shoggoth 1 step (2 actions)
    if (state.actionsRemaining >= 2) {
      for (const from of LOCATION_IDS) {
        if (state.locations[from].shoggoths < 1) {
          continue;
        }
        for (const to of getWalkOptions(from, 'one').map((w) => w.to)) {
          actions.push({
            action: { type: 'esotericist_move_shoggoth', from, to },
            category: 'role_ability',
            actionCost: 2,
            label: `Shift Shoggoth: ${LOCATIONS[from].name} → ${LOCATIONS[to].name}`,
            summary: `Move 1 Shoggoth from ${LOCATIONS[from].name} to ${LOCATIONS[to].name} (2 actions).`,
          });
        }
      }
    }
  } else if (active.id === 'esotericist' && active.isInsane) {
    // Insane Lighthouse Keeper: move 1 or 2 distinct Cultists 1 step each (1 action)
    const candidateEdges: { from: LocationId; to: LocationId }[] = [];
    for (const from of LOCATION_IDS) {
      if (state.locations[from].cultists < 1) {
        continue;
      }
      for (const to of getWalkOptions(from, 'one').map((w) => w.to)) {
        candidateEdges.push({ from, to });
        if (state.locations[to].cultists < MAX_CULTISTS_PER_LOCATION) {
          actions.push({
            action: { type: 'esotericist_insane_move_cultists', moves: [{ from, to }] },
            category: 'role_ability',
            actionCost: 1,
            label: `Shift 1 Cultist: ${LOCATIONS[from].name} → ${LOCATIONS[to].name}`,
            summary: `Move 1 Cultist 1 step from ${LOCATIONS[from].name} to ${LOCATIONS[to].name}.`,
          });
        }
      }
    }

    // Canonical 2-cultist pairs (unordered pairs i <= j) using net-delta capacity check
    const MAX_PAIR_ACTIONS = 160;
    let pairCount = 0;
    for (let i = 0; i < candidateEdges.length && pairCount < MAX_PAIR_ACTIONS; i += 1) {
      const m1 = candidateEdges[i]!;
      for (let j = i; j < candidateEdges.length && pairCount < MAX_PAIR_ACTIONS; j += 1) {
        const m2 = candidateEdges[j]!;
        if (m1.from === m2.from && state.locations[m1.from].cultists < 2) {
          continue;
        }
        const netTo1 =
          state.locations[m1.to].cultists +
          1 +
          (m2.to === m1.to ? 1 : 0) -
          (m2.from === m1.to ? 1 : 0);
        if (netTo1 > MAX_CULTISTS_PER_LOCATION) {
          continue;
        }
        const netTo2 =
          state.locations[m2.to].cultists +
          1 +
          (m1.to === m2.to ? 1 : 0) -
          (m1.from === m2.to ? 1 : 0);
        if (netTo2 > MAX_CULTISTS_PER_LOCATION) {
          continue;
        }
        actions.push({
          action: { type: 'esotericist_insane_move_cultists', moves: [m1, m2] },
          category: 'role_ability',
          actionCost: 1,
          label: `Shift 2 Cultists (${LOCATIONS[m1.from].name}→${LOCATIONS[m1.to].name}, ${LOCATIONS[m2.from].name}→${LOCATIONS[m2.to].name})`,
          summary: 'Move 2 distinct Cultists 1 step each.',
        });
        pairCount += 1;
      }
    }
  }

  return actions;
}

// ---------------------------------------------------------------------------
// "Why Is This Locked?" Diagnostics (`getBlockedReasons`)
// ---------------------------------------------------------------------------

/**
 * Explain precisely why unavailable action categories are currently blocked for
 * `playerId` (defaults to the active investigator), explicitly citing active
 * Old One restrictions and Insane role rules for UI tooltips.
 */
export function getBlockedReasons(
  state: GameState,
  playerId?: InvestigatorId,
): readonly BlockedActionReason[] {
  const reasons: BlockedActionReason[] = [];

  if (state.outcome.status !== 'ongoing') {
    reasons.push({
      category: 'end_actions',
      code: 'game_over',
      title: state.outcome.status === 'won' ? 'Victory Achieved' : 'The Stars Came Right',
      explanation: 'The expedition has concluded; no further actions can be taken.',
      ruleSource: 'Game Outcome',
    });
    return reasons;
  }

  const active = getActiveInvestigator(state);
  const actor =
    playerId !== undefined
      ? state.investigators.find((inv) => inv.id === playerId)
      : active;
  if (!actor) {
    return reasons;
  }

  const topPrompt = state.pendingPromptQueue[0];

  // Check Relic blocking for any player (active or non-active)
  const actorRelics = getRelicCardsInHand(actor);
  if (actorRelics.length > 0) {
    const anyRelicPlayable = actorRelics.some((card) => {
      const timing = checkRelicTiming(state, actor.id, card.relicId);
      return timing.allowed && enumerateLegalRelicPayloads(state, actor.id, card.relicId).length > 0;
    });
    if (!anyRelicPlayable) {
      const firstRelic = actorRelics[0]!;
      const timing = checkRelicTiming(state, actor.id, firstRelic.relicId);
      if (!timing.allowed) {
        reasons.push({
          category: 'play_relic',
          code: timing.code,
          title: timing.title,
          explanation: timing.explanation,
          ruleSource: timing.ruleSource,
        });
      } else {
        reasons.push({
          category: 'play_relic',
          code: 'no_valid_target',
          title: 'No Valid Relic Target',
          explanation: `None of ${actor.displayName}'s Relics currently have a valid target on the board.`,
          ruleSource: RELICS[firstRelic.relicId].name,
        });
      }
    }
  }

  if (topPrompt !== undefined) {
    if (topPrompt.kind === 'insane_illusionist_must_play_relic') {
      reasons.push({
        category: 'end_actions',
        code: 'illusionist_insane_must_play_relic_before_end',
        title: 'Insane Illusionist Must Play a Relic',
        explanation:
          'While Insane, the Antiquarian Illusionist must play at least 1 Relic card before their turn can end.',
        ruleSource: 'Antiquarian Illusionist (Insane)',
      });
    } else {
      reasons.push({
        category: 'resolve_prompt',
        code: 'pending_interaction_required',
        title: 'Pending Choice Required',
        explanation: `Resolve the active "${topPrompt.kind}" interaction before taking standard actions.`,
        ruleSource: 'Resolution Order',
      });
    }
    return reasons;
  }

  if (actor.id !== active.id) {
    reasons.push({
      category: 'walk',
      code: 'not_actions_phase',
      title: `Waiting for ${active.displayName}`,
      explanation: `Only the active investigator (${active.displayName}) may take turn actions right now.`,
      ruleSource: 'Turn Order',
    });
    return reasons;
  }

  if (state.turnPhase !== 'actions') {
    reasons.push({
      category: 'walk',
      code: 'not_actions_phase',
      title: `Currently in ${state.turnPhase === 'draw' ? 'Draw' : 'Summoning'} Phase`,
      explanation: 'Standard actions are only available during the Actions phase.',
      ruleSource: 'Turn Structure',
    });
    return reasons;
  }

  const loc = LOCATIONS[actor.locationId];
  const locState = state.locations[actor.locationId];
  const currentTown = loc.town;

  // Walk
  if (isIthaquaBlockingWalk(state, actor)) {
    reasons.push({
      category: 'walk',
      code: 'ithaqua_must_defeat_cultist_first',
      title: 'Blocked by Ithaqua',
      explanation: `Ithaqua is awake and ${loc.name} has ${String(locState.cultists)} Cultists: you must Defeat a Cultist here before Walking out.`,
      ruleSource: 'Old One: Ithaqua',
    });
  } else if (state.actionsRemaining < 1) {
    reasons.push({
      category: 'walk',
      code: 'insufficient_actions',
      title: 'No Actions Remaining',
      explanation: 'You have 0 actions left this turn.',
      ruleSource: 'Actions Phase',
    });
  }

  // Take the Bus
  if (!canTakeBus(actor)) {
    reasons.push({
      category: 'take_bus',
      code: 'correspondent_insane_cannot_bus',
      title: 'Insane Gazette Correspondent Cannot Ride the Bus',
      explanation: 'While Insane, the Gazette Correspondent may no longer Take the Bus or hop between Bus Stops.',
      ruleSource: 'Gazette Correspondent (Insane)',
    });
  } else if (!isBusStop(actor.locationId)) {
    reasons.push({
      category: 'take_bus',
      code: 'not_at_bus_stop',
      title: 'Not at a Bus Stop',
      explanation: `${loc.name} is not a Bus Stop. Travel to Union Station, Munjoy Wharf, Penobscot Inn, Sardine Cannery, or Harbor Market.`,
      ruleSource: 'Take the Bus',
    });
  } else if (getClueCardsInHand(actor).length === 0) {
    reasons.push({
      category: 'take_bus',
      code: 'no_clue_cards_for_bus',
      title: 'No Clue Cards to Discard',
      explanation: 'Taking the Bus requires discarding 1 Clue card from your hand.',
      ruleSource: 'Take the Bus',
    });
  } else if (state.actionsRemaining < 1) {
    reasons.push({
      category: 'take_bus',
      code: 'insufficient_actions',
      title: 'No Actions Remaining',
      explanation: 'Taking the Bus costs 1 action.',
      ruleSource: 'Take the Bus',
    });
  }

  // Traverse Gate (Use a Gate)
  if (isNyarlathotepBlockingGates(state)) {
    reasons.push({
      category: 'use_gate',
      code: 'nyarlathotep_blocks_gates',
      title: 'Blocked by Nyarlathotep',
      explanation: 'Nyarlathotep is awake: investigators may no longer use the Traverse Gate action.',
      ruleSource: 'Old One: Nyarlathotep',
    });
  } else if (!loc.isGate) {
    reasons.push({
      category: 'use_gate',
      code: 'not_at_open_gate',
      title: 'Not at an Open Gate',
      explanation: `${loc.name} does not hold a Gate threshold.`,
      ruleSource: 'Traverse Gate',
    });
  } else if (state.gates[currentTown].sealed) {
    reasons.push({
      category: 'use_gate',
      code: 'gate_already_sealed',
      title: 'Gate Is Sealed',
      explanation: `${TOWNS[currentTown].name}'s Gate is sealed and can no longer be traversed.`,
      ruleSource: 'Traverse Gate',
    });
  } else if (getOtherOpenGates(state.gates, actor.locationId).length === 0) {
    reasons.push({
      category: 'use_gate',
      code: 'no_other_open_gate',
      title: 'No Other Open Gate',
      explanation: 'No other open Gate remains on the board to travel to.',
      ruleSource: 'Traverse Gate',
    });
  } else if (state.actionsRemaining < 1) {
    reasons.push({
      category: 'use_gate',
      code: 'insufficient_actions',
      title: 'No Actions Remaining',
      explanation: 'Traversing a Gate costs 1 action.',
      ruleSource: 'Traverse Gate',
    });
  }

  // Defeat Cultist
  if (locState.cultists === 0) {
    reasons.push({
      category: 'defeat_cultist',
      code: 'no_cultists_here',
      title: 'No Cultists Here',
      explanation: `There are no Cultists at ${loc.name}.`,
      ruleSource: 'Defeat Cultist',
    });
  } else if (state.actionsRemaining < 1) {
    reasons.push({
      category: 'defeat_cultist',
      code: 'insufficient_actions',
      title: 'No Actions Remaining',
      explanation: 'Defeating a Cultist costs 1 action.',
      ruleSource: 'Defeat Cultist',
    });
  }

  // Defeat Shoggoth
  const shoggothCost = getDefeatShoggothActionCost(actor);
  if (locState.shoggoths === 0) {
    reasons.push({
      category: 'defeat_shoggoth',
      code: 'no_shoggoth_here',
      title: 'No Shoggoth Here',
      explanation: `There is no Shoggoth at ${loc.name}.`,
      ruleSource: 'Defeat Shoggoth',
    });
  } else if (state.actionsRemaining < shoggothCost) {
    reasons.push({
      category: 'defeat_shoggoth',
      code: 'insufficient_actions',
      title: `Needs ${String(shoggothCost)} Actions`,
      explanation: `Defeating a Shoggoth requires spending ${String(shoggothCost)} actions on the same turn (you have ${String(state.actionsRemaining)}).`,
      ruleSource: 'Defeat Shoggoth',
    });
  }

  // Trade Clue & Trade Relic
  const peers = getInvestigatorsAtLocation(state, actor.locationId).filter(
    (inv) => inv.id !== actor.id,
  );
  if (peers.length === 0) {
    reasons.push({
      category: 'trade_clue',
      code: 'not_same_location',
      title: 'No Co-Located Investigator',
      explanation: `Move to the same location as another investigator to Give or Take a ${TOWNS[currentTown].name} Clue.`,
      ruleSource: 'Share Clue',
    });
    reasons.push({
      category: 'trade_relic',
      code: 'not_same_location',
      title: 'No Co-Located Investigator',
      explanation: 'Move to the same location as another investigator to Give or Take a Relic.',
      ruleSource: 'Share Relic',
    });
  } else {
    const anyMatchingClue =
      getClueCardsInHand(actor).some((c) => c.town === currentTown) ||
      peers.some((p) => getClueCardsInHand(p).some((c) => c.town === currentTown));
    if (!anyMatchingClue) {
      reasons.push({
        category: 'trade_clue',
        code: 'no_matching_town_clue_to_trade',
        title: `No ${TOWNS[currentTown].name} Clue Available`,
        explanation: `Neither you nor co-located investigators hold a ${TOWNS[currentTown].name} Clue card.`,
        ruleSource: 'Share Clue',
      });
    } else {
      const minClueCost = Math.min(...peers.map((p) => getClueTradeActionCost(actor, p)));
      if (state.actionsRemaining < minClueCost) {
        const insaneDetectiveInvolved = minClueCost === 2;
        reasons.push({
          category: 'trade_clue',
          code: 'insufficient_actions',
          title: insaneDetectiveInvolved ? 'Insane Harbor Detective: Costs 2 Actions' : 'No Actions Remaining',
          explanation: insaneDetectiveInvolved
            ? 'Trading a Clue with an Insane Harbor Detective requires 2 actions.'
            : 'Trading a Clue requires 1 action.',
          ruleSource: insaneDetectiveInvolved ? 'Harbor Detective (Insane)' : 'Share Clue',
        });
      }
    }

    const canGiveAny = canGiveRelic(actor) && getRelicCardsInHand(actor).length > 0;
    const canTakeAny = peers.some(
      (p) => canGiveRelic(p) && getRelicCardsInHand(p).length > 0,
    );
    if (!canGiveAny && !canTakeAny) {
      const blockedByInsaneIllusionist =
        (!canGiveRelic(actor) && getRelicCardsInHand(actor).length > 0) ||
        peers.some((p) => !canGiveRelic(p) && getRelicCardsInHand(p).length > 0);
      if (blockedByInsaneIllusionist) {
        reasons.push({
          category: 'trade_relic',
          code: 'illusionist_insane_cannot_give_relic',
          title: 'Insane Antiquarian Illusionist Cannot Give Relics',
          explanation:
            'While Insane, the Antiquarian Illusionist may no longer Give Relics (nor may others Take Relics from them).',
          ruleSource: 'Antiquarian Illusionist (Insane)',
        });
      } else {
        reasons.push({
          category: 'trade_relic',
          code: 'no_valid_target',
          title: 'No Relics to Share',
          explanation: 'Neither you nor co-located investigators hold a transferable Relic.',
          ruleSource: 'Share Relic',
        });
      }
    } else if (!canFreeTradeRelic(actor) && state.actionsRemaining < 1) {
      reasons.push({
        category: 'trade_relic',
        code: 'insufficient_actions',
        title: 'No Actions Remaining',
        explanation: 'Sharing a Relic costs 1 action.',
        ruleSource: 'Share Relic',
      });
    }
  }

  // Seal a Gate
  if (!loc.isGate) {
    reasons.push({
      category: 'seal_gate',
      code: 'not_at_open_gate',
      title: 'Not at a Gate',
      explanation: `Stand on an open Gate (${TOWNS[currentTown].name}: ${LOCATIONS[TOWNS[currentTown].gateLocationId].name}) to Seal it.`,
      ruleSource: 'Seal a Gate',
    });
  } else if (state.gates[currentTown].sealed) {
    reasons.push({
      category: 'seal_gate',
      code: 'gate_already_sealed',
      title: 'Gate Already Sealed',
      explanation: `${TOWNS[currentTown].name}'s Gate is already sealed.`,
      ruleSource: 'Seal a Gate',
    });
  } else if (state.actionsRemaining < 1) {
    reasons.push({
      category: 'seal_gate',
      code: 'insufficient_actions',
      title: 'No Actions Remaining',
      explanation: 'Sealing a Gate costs 1 action.',
      ruleSource: 'Seal a Gate',
    });
  } else if (enumerateSealGateOptions(state, actor, currentTown).length === 0) {
    const matchingCount = getClueCardsInHand(actor).filter(
      (c) => c.town === currentTown,
    ).length;
    const baseMatching = getBaseSealGateClueCost(actor);
    const lensDiscount = state.activeRelicEffects.nextGateSealCostReduction;
    const yigActive = isYigActive(state);
    const hasConnectedClue = getClueCardsInHand(actor).some((c) =>
      areTownsConnected(currentTown, c.town),
    );
    const reqWithConnected = Math.max(0, baseMatching - lensDiscount);

    if (yigActive && matchingCount >= reqWithConnected && !hasConnectedClue) {
      const connNames = TOWNS[currentTown].connectedTowns
        .map((t) => TOWNS[t].name)
        .join(' or ');
      reasons.push({
        category: 'seal_gate',
        code: 'yig_requires_connected_town_clue',
        title: 'Yig Requires a Connected-Town Clue',
        explanation: `Yig is awake: sealing ${TOWNS[currentTown].name}'s Gate also requires 1 Clue from ${connNames}.`,
        ruleSource: 'Old One: Yig',
      });
    } else {
      const needed = Math.max(0, baseMatching - (yigActive ? 0 : lensDiscount));
      reasons.push({
        category: 'seal_gate',
        code: 'insufficient_matching_clues',
        title: `Need ${String(needed)} ${TOWNS[currentTown].name} Clues`,
        explanation: `You hold ${String(matchingCount)} of ${String(needed)} required ${TOWNS[currentTown].name} Clue cards (${INVESTIGATORS[actor.id].name}).`,
        ruleSource: actor.id === 'investigator' ? 'Harbor Detective' : 'Seal a Gate',
      });
    }
  }

  // Insane Gazette Correspondent free recovery
  if (actor.id === 'correspondent' && actor.isInsane) {
    if (actor.usedInsaneCorrespondentFreeTakeThisTurn) {
      reasons.push({
        category: 'role_ability',
        code: 'ability_already_used_this_turn',
        title: 'Clue Recovery Already Used',
        explanation: 'You have already used your once-per-turn free discard recovery this turn.',
        ruleSource: 'Gazette Correspondent (Insane)',
      });
    } else if (
      !state.playerDiscard.some((c) => c.kind === 'clue' && c.town === currentTown)
    ) {
      reasons.push({
        category: 'role_ability',
        code: 'no_valid_target',
        title: `No ${TOWNS[currentTown].name} Clue in Discard`,
        explanation: `No ${TOWNS[currentTown].name} Clue card is currently in the Player discard pile.`,
        ruleSource: 'Gazette Correspondent (Insane)',
      });
    }
  }

  return reasons;
}
