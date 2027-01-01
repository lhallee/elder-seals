/**
 * Strict legal-action validation, canonical action key generation, and compact
 * legal-action enumeration (`getLegalActions`) for Isles of Casco.
 *
 * Guarantees:
 * - Every action returned by `getLegalActions(state)` satisfies
 *   `validateAction(state, action) === null`.
 * - `validateAction` also supports full human domestic trade negotiation
 *   (arbitrary disjoint non-empty multi-resource bundles, specific target seats,
 *   and `counter_trade`), while `getLegalActions` enumerates a clean, compact,
 *   RL-friendly canonical set (`1:1`, `2:1`, `1:2` broadcast offers, no counter
 *   explosion).
 */

import {
  areDisjointResources,
  BUILD_COSTS,
  hasResources,
  isValidNonNegativeBundle,
  MAX_CITIES_PER_PLAYER,
  MAX_DOMESTIC_TRADE_OFFERS_PER_TURN,
  MAX_OUTPOSTS_PER_PLAYER,
  MAX_ROADS_PER_PLAYER,
  singleResourceBundle,
  totalResources,
} from './catalog';
import {
  canBuildCityAt,
  canBuildOutpostAt,
  canPlaceSetupOutpost,
  canPlaceSetupRoad,
  getLegalCityVertices,
  getLegalOutpostVertices,
  getLegalRoadEdges,
  getMaritimeTradeRate,
  isRoadEdgeConnectedForPlayer,
} from './invariants';
import {
  EDGE_COUNT,
  getEdgePersistentId,
  getHexPersistentId,
  getPlayerPersistentId,
  getVertexPersistentId,
  HEX_COUNT,
  RESOURCE_IDS,
  RESOURCE_PERSISTENT_IDS,
  VERTEX_COUNT,
} from './persistentIds';
import type {
  CatanAction,
  CatanGameState,
  PlayableDevCardType,
  PlayerIndex,
  ResourceCounts,
} from './types';

// ---------------------------------------------------------------------------
// Acting Player & Canonical Theme-Agnostic Action Key
// ---------------------------------------------------------------------------

/**
 * Returns the seat index currently authorized to submit the next action.
 * When `promptQueue` is non-empty, `promptQueue[0].playerIndex` owns the prompt
 * (e.g., 7-discard queue or domestic trade response); otherwise `activePlayerIndex`.
 */
export function getActingPlayerIndex(state: CatanGameState): PlayerIndex {
  const top = state.promptQueue[0];
  return top !== undefined ? top.playerIndex : state.activePlayerIndex;
}

function bundleKey(b: ResourceCounts): string {
  return `${String(b.timber)},${String(b.granite)},${String(b.wool)},${String(b.wheat)},${String(b.iron)}`;
}

/**
 * Deterministic, collision-free, 100% theme-agnostic canonical action key
 * encoded purely with frozen Persistent IDs (`H00..H18`, `V00..V53`, `E00..E71`,
 * `RES0..RES4`, `PL0..PL3`).
 */
export function canonicalActionKey(action: CatanAction): string {
  switch (action.type) {
    case 'place_setup_outpost':
      return `place_setup_outpost:${getVertexPersistentId(action.vertexIndex)}`;
    case 'place_setup_road':
      return `place_setup_road:${getEdgePersistentId(action.edgeIndex)}`;
    case 'roll_dice':
      return 'roll_dice';
    case 'discard_resource':
      return `discard_resource:${RESOURCE_PERSISTENT_IDS[action.resource]}`;
    case 'move_robber':
      return `move_robber:${getHexPersistentId(action.hexIndex)}`;
    case 'steal_resource':
      return `steal_resource:${getPlayerPersistentId(action.victimIndex)}`;
    case 'maritime_trade':
      return `maritime_trade:${RESOURCE_PERSISTENT_IDS[action.giveResource]}->${RESOURCE_PERSISTENT_IDS[action.receiveResource]}`;
    case 'propose_trade': {
      const target =
        action.targetPlayerIndex === null || action.targetPlayerIndex === undefined
          ? 'ALL'
          : getPlayerPersistentId(action.targetPlayerIndex);
      return `propose_trade:${bundleKey(action.give)}->${bundleKey(action.want)}@${target}`;
    }
    case 'accept_trade':
      return 'accept_trade';
    case 'decline_trade':
      return 'decline_trade';
    case 'counter_trade':
      return `counter_trade:${bundleKey(action.give)}->${bundleKey(action.want)}`;
    case 'confirm_trade':
      return `confirm_trade:${getPlayerPersistentId(action.partnerIndex)}`;
    case 'cancel_trade':
      return 'cancel_trade';
    case 'build_road':
      return `build_road:${getEdgePersistentId(action.edgeIndex)}`;
    case 'build_outpost':
      return `build_outpost:${getVertexPersistentId(action.vertexIndex)}`;
    case 'build_city':
      return `build_city:${getVertexPersistentId(action.vertexIndex)}`;
    case 'buy_dev_card':
      return 'buy_dev_card';
    case 'play_coast_guard':
      return 'play_coast_guard';
    case 'play_road_works':
      return 'play_road_works';
    case 'place_road_building_road':
      return `place_road_building_road:${getEdgePersistentId(action.edgeIndex)}`;
    case 'play_bountiful_catch':
      return 'play_bountiful_catch';
    case 'take_year_of_plenty_resource':
      return `take_year_of_plenty_resource:${RESOURCE_PERSISTENT_IDS[action.resource]}`;
    case 'play_harbor_monopoly':
      return `play_harbor_monopoly:${RESOURCE_PERSISTENT_IDS[action.resource]}`;
    case 'end_turn':
      return 'end_turn';
  }
}

// ---------------------------------------------------------------------------
// Playable Development Card Helper
// ---------------------------------------------------------------------------

export function canPlayDevCardType(
  state: CatanGameState,
  playerIndex: PlayerIndex,
  cardType: PlayableDevCardType,
): boolean {
  if (state.devCardPlayedThisTurn) {
    return false;
  }
  const player = state.players[playerIndex];
  if (player === undefined) {
    return false;
  }
  return player.unplayedDevCards.some(
    (card) => card.type === cardType && card.boughtTurn < state.turnNumber,
  );
}

// ---------------------------------------------------------------------------
// Strict Action Validation (`null` = Legal, `string` = Rejection Reason)
// ---------------------------------------------------------------------------

function validateTradeBundlePair(give: ResourceCounts, want: ResourceCounts): string | null {
  if (!isValidNonNegativeBundle(give) || !isValidNonNegativeBundle(want)) {
    return 'Trade bundles must contain non-negative integer resource amounts.';
  }
  if (totalResources(give) < 1 || totalResources(want) < 1) {
    return 'Domestic trades must offer and request at least 1 resource (no gifts).';
  }
  if (!areDisjointResources(give, want)) {
    return 'Domestic trades cannot include the same resource on both sides.';
  }
  return null;
}

export function validateAction(
  state: CatanGameState,
  action: CatanAction,
  actorIndex?: PlayerIndex,
): string | null {
  if (state.phase === 'finished' || state.outcome.status !== 'ongoing') {
    return 'Game has already ended; no further actions are legal.';
  }

  const expectedActor = getActingPlayerIndex(state);
  if (actorIndex !== undefined && actorIndex !== expectedActor) {
    return `Seat PL${String(actorIndex)} cannot act right now; awaiting seat PL${String(expectedActor)}.`;
  }

  const topPrompt = state.promptQueue[0];

  // -------------------------------------------------------------------------
  // 1. Pending Prompt Resolution (Exclusive)
  // -------------------------------------------------------------------------
  if (topPrompt !== undefined) {
    const promptPlayer = state.players[topPrompt.playerIndex]!;
    switch (topPrompt.kind) {
      case 'setup_outpost': {
        if (action.type !== 'place_setup_outpost') {
          return 'Must place a setup Outpost first.';
        }
        if (!canPlaceSetupOutpost(state, action.vertexIndex)) {
          return `Cannot place setup Outpost at vertex ${String(action.vertexIndex)} (occupied or violates Distance Rule).`;
        }
        return null;
      }

      case 'setup_road': {
        if (action.type !== 'place_setup_road') {
          return 'Must place a setup Timber Road attached to your newly placed Outpost.';
        }
        if (!canPlaceSetupRoad(state, action.edgeIndex, topPrompt.anchorVertex)) {
          return `Edge ${String(action.edgeIndex)} must be empty and incident to anchor vertex ${String(topPrompt.anchorVertex)}.`;
        }
        return null;
      }

      case 'discard_seven': {
        if (action.type !== 'discard_resource') {
          return 'Must discard a resource card to resolve the 7-roll Brigand raid.';
        }
        if (!RESOURCE_IDS.includes(action.resource)) {
          return `Invalid resource: ${String(action.resource)}.`;
        }
        if (promptPlayer.resources[action.resource] < 1) {
          return `Seat PL${String(topPrompt.playerIndex)} has no ${action.resource} to discard.`;
        }
        return null;
      }

      case 'move_robber': {
        if (action.type !== 'move_robber') {
          return 'Must move the Brigand to a different hex.';
        }
        if (
          !Number.isInteger(action.hexIndex) ||
          action.hexIndex < 0 ||
          action.hexIndex >= HEX_COUNT
        ) {
          return `Invalid hexIndex: ${String(action.hexIndex)}.`;
        }
        if (action.hexIndex === state.robberHexIndex) {
          return 'Brigand must be moved to a different hex than its current hex.';
        }
        return null;
      }

      case 'steal_resource': {
        if (action.type !== 'steal_resource') {
          return 'Must choose an eligible rival to steal a resource from.';
        }
        if (!topPrompt.victims.includes(action.victimIndex)) {
          return `Seat PL${String(action.victimIndex)} is not an eligible steal target on hex ${String(topPrompt.hexIndex)}.`;
        }
        return null;
      }

      case 'road_building': {
        if (action.type !== 'place_road_building_road') {
          return 'Must place a free Timber Road for Road Works.';
        }
        if (promptPlayer.roadsBuilt >= MAX_ROADS_PER_PLAYER) {
          return 'No Timber Road pieces remain in supply.';
        }
        if (
          !isRoadEdgeConnectedForPlayer(
            state.vertices,
            state.edges,
            topPrompt.playerIndex,
            action.edgeIndex,
          )
        ) {
          return `Edge ${String(action.edgeIndex)} is not a legal connected road placement.`;
        }
        return null;
      }

      case 'year_of_plenty': {
        if (action.type !== 'take_year_of_plenty_resource') {
          return 'Must pick a resource card from the Bank for Bountiful Catch.';
        }
        if (!RESOURCE_IDS.includes(action.resource)) {
          return `Invalid resource: ${String(action.resource)}.`;
        }
        if (state.bank[action.resource] < 1) {
          return `Bank has no ${action.resource} remaining.`;
        }
        return null;
      }

      case 'trade_response': {
        const offer = topPrompt.offer;
        if (action.type === 'decline_trade') {
          return null;
        }
        if (action.type === 'accept_trade') {
          if (!hasResources(promptPlayer.resources, offer.want)) {
            return 'Responder lacks the requested resources to accept this trade.';
          }
          return null;
        }
        if (action.type === 'counter_trade') {
          const pairErr = validateTradeBundlePair(action.give, action.want);
          if (pairErr !== null) {
            return pairErr;
          }
          // Per Official 5e Almanac p. 7 (and zero-leakage privacy): responders
          // negotiate without inspecting the proposer's hidden hand; proposer
          // affordability is verified only if/when the proposer calls `confirm_trade`.
          if (!hasResources(promptPlayer.resources, action.want)) {
            return 'Responder cannot afford the counter-offer want bundle.';
          }
          return null;
        }
        return 'Must accept, decline, or counter the active domestic trade offer.';
      }

      case 'trade_confirm': {
        if (action.type === 'cancel_trade') {
          return null;
        }
        if (action.type === 'confirm_trade') {
          const match = topPrompt.offer.responses.find(
            (r) =>
              r.playerIndex === action.partnerIndex &&
              (r.status === 'accepted' || r.status === 'countered'),
          );
          if (match === undefined) {
            return `Seat PL${String(action.partnerIndex)} did not accept or counter this trade.`;
          }
          const proposer = state.players[topPrompt.offer.proposerIndex]!;
          const partner = state.players[action.partnerIndex]!;
          if (!hasResources(proposer.resources, match.give)) {
            return 'Proposer lacks resources for confirmed trade.';
          }
          // On authoritative host states, verify exact partner resources; on
          // redacted viewer states (where partner.resources is zeroed while
          // partner.resourceCount > 0), partner already proved affordability at
          // accept/counter time and no resources change before confirm.
          const partnerIsRedacted =
            totalResources(partner.resources) === 0 && partner.resourceCount > 0;
          if (!partnerIsRedacted && !hasResources(partner.resources, match.want)) {
            return 'Partner lacks resources for confirmed trade.';
          }
          if (partnerIsRedacted && partner.resourceCount < totalResources(match.want)) {
            return 'Partner lacks resources for confirmed trade.';
          }
          return null;
        }
        return 'Must confirm a consenting trade partner or cancel the trade.';
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Non-Prompt Turn Phases (`pre_roll` and `main`)
  // -------------------------------------------------------------------------
  const activePlayer = state.players[state.activePlayerIndex]!;

  // Development cards may be played in BOTH `pre_roll` and `main` (Official 5e Almanac)
  if (
    action.type === 'play_coast_guard' ||
    action.type === 'play_road_works' ||
    action.type === 'play_bountiful_catch' ||
    action.type === 'play_harbor_monopoly'
  ) {
    if (state.phase !== 'pre_roll' && state.phase !== 'main') {
      return `Cannot play development cards during phase ${state.phase}.`;
    }
    const devType: PlayableDevCardType =
      action.type === 'play_coast_guard'
        ? 'coast_guard'
        : action.type === 'play_road_works'
          ? 'road_works'
          : action.type === 'play_bountiful_catch'
            ? 'bountiful_catch'
            : 'harbor_monopoly';
    if (state.devCardPlayedThisTurn) {
      return 'Already played a non-VP Development Card this turn.';
    }
    if (!canPlayDevCardType(state, state.activePlayerIndex, devType)) {
      return `No playable ${devType} card held from a prior turn.`;
    }
    if (action.type === 'play_harbor_monopoly' && !RESOURCE_IDS.includes(action.resource)) {
      return `Invalid resource for Harbor Monopoly: ${String(action.resource)}.`;
    }
    return null;
  }

  if (state.phase === 'pre_roll') {
    if (action.type === 'roll_dice') {
      return null;
    }
    return 'Must roll dice (or play a pre-roll Development Card) before trading, building, or ending turn.';
  }

  if (state.phase !== 'main') {
    return `Action ${action.type} is not legal in phase ${state.phase}.`;
  }

  // `phase === 'main'` actions
  switch (action.type) {
    case 'maritime_trade': {
      if (
        !RESOURCE_IDS.includes(action.giveResource) ||
        !RESOURCE_IDS.includes(action.receiveResource)
      ) {
        return 'Invalid maritime trade resource.';
      }
      if (action.giveResource === action.receiveResource) {
        return 'Cannot maritime trade a resource for itself.';
      }
      const rate = getMaritimeTradeRate(state, state.activePlayerIndex, action.giveResource);
      if (activePlayer.resources[action.giveResource] < rate) {
        return `Need ${String(rate)} ${action.giveResource} for maritime trade (have ${String(activePlayer.resources[action.giveResource])}).`;
      }
      if (state.bank[action.receiveResource] < 1) {
        return `Bank has no ${action.receiveResource} remaining for maritime trade.`;
      }
      return null;
    }

    case 'propose_trade': {
      // Official 5e Almanac p. 7 allows unlimited domestic trade offers in human
      // play; `MAX_DOMESTIC_TRADE_OFFERS_PER_TURN` bounds only compact RL/bot
      // enumeration in `getLegalActions`.
      const pairErr = validateTradeBundlePair(action.give, action.want);
      if (pairErr !== null) {
        return pairErr;
      }
      if (!hasResources(activePlayer.resources, action.give)) {
        return 'Active player lacks the offered resources.';
      }
      const target = action.targetPlayerIndex ?? null;
      if (target !== null) {
        if (
          !Number.isInteger(target) ||
          target < 0 ||
          target >= state.playerCount ||
          target === state.activePlayerIndex
        ) {
          return `Invalid domestic trade target seat: ${String(target)}.`;
        }
      }
      return null;
    }

    case 'build_road': {
      if (activePlayer.roadsBuilt >= MAX_ROADS_PER_PLAYER) {
        return 'No Timber Road pieces remain in supply.';
      }
      if (!hasResources(activePlayer.resources, BUILD_COSTS.road)) {
        return 'Insufficient resources to build a Timber Road (requires 1 Timber, 1 Granite).';
      }
      if (
        !isRoadEdgeConnectedForPlayer(
          state.vertices,
          state.edges,
          state.activePlayerIndex,
          action.edgeIndex,
        )
      ) {
        return `Edge ${String(action.edgeIndex)} is occupied or not connected to your unblocked network.`;
      }
      return null;
    }

    case 'build_outpost': {
      if (activePlayer.outpostsBuilt >= MAX_OUTPOSTS_PER_PLAYER) {
        return 'No Outpost pieces remain in supply.';
      }
      if (!hasResources(activePlayer.resources, BUILD_COSTS.outpost)) {
        return 'Insufficient resources to build an Outpost.';
      }
      if (!canBuildOutpostAt(state, state.activePlayerIndex, action.vertexIndex)) {
        return `Vertex ${String(action.vertexIndex)} violates Distance Rule or lacks an adjacent Timber Road.`;
      }
      return null;
    }

    case 'build_city': {
      if (activePlayer.citiesBuilt >= MAX_CITIES_PER_PLAYER) {
        return 'No Port City pieces remain in supply.';
      }
      if (!hasResources(activePlayer.resources, BUILD_COSTS.port_city)) {
        return 'Insufficient resources to upgrade to a Port City (requires 2 Wheat, 3 Iron).';
      }
      if (!canBuildCityAt(state, state.activePlayerIndex, action.vertexIndex)) {
        return `Vertex ${String(action.vertexIndex)} does not hold your own Outpost.`;
      }
      return null;
    }

    case 'buy_dev_card': {
      if (state.devDeckRemaining < 1) {
        return 'Development Card deck is empty.';
      }
      if (!hasResources(activePlayer.resources, BUILD_COSTS.dev_card)) {
        return 'Insufficient resources to buy a Development Card (requires 1 Wool, 1 Wheat, 1 Iron).';
      }
      return null;
    }

    case 'end_turn':
      return null;

    default:
      return `Action ${action.type} is not legal in phase main without an active prompt.`;
  }
}

// ---------------------------------------------------------------------------
// Complete Canonical Legal Action Enumeration (`getLegalActions`)
// ---------------------------------------------------------------------------

export interface LegalActionsOptions {
  /** Include compact canonical broadcast Domestic Trade offers (default `true`). */
  readonly includeDomesticTrades?: boolean;
}

export function getLegalActions(
  state: CatanGameState,
  options?: LegalActionsOptions,
): readonly CatanAction[] {
  if (state.phase === 'finished' || state.outcome.status !== 'ongoing') {
    return [];
  }

  const actions: CatanAction[] = [];
  const topPrompt = state.promptQueue[0];

  // 1. Prompt-driven states
  if (topPrompt !== undefined) {
    const promptPlayer = state.players[topPrompt.playerIndex]!;
    switch (topPrompt.kind) {
      case 'setup_outpost': {
        for (let v = 0; v < VERTEX_COUNT; v += 1) {
          if (canPlaceSetupOutpost(state, v)) {
            actions.push({ type: 'place_setup_outpost', vertexIndex: v });
          }
        }
        return actions;
      }

      case 'setup_road': {
        for (let e = 0; e < EDGE_COUNT; e += 1) {
          if (canPlaceSetupRoad(state, e, topPrompt.anchorVertex)) {
            actions.push({ type: 'place_setup_road', edgeIndex: e });
          }
        }
        return actions;
      }

      case 'discard_seven': {
        for (const r of RESOURCE_IDS) {
          if (promptPlayer.resources[r] >= 1) {
            actions.push({ type: 'discard_resource', resource: r });
          }
        }
        return actions;
      }

      case 'move_robber': {
        for (let h = 0; h < HEX_COUNT; h += 1) {
          if (h !== state.robberHexIndex) {
            actions.push({ type: 'move_robber', hexIndex: h });
          }
        }
        return actions;
      }

      case 'steal_resource': {
        for (const victimIndex of topPrompt.victims) {
          actions.push({ type: 'steal_resource', victimIndex });
        }
        return actions;
      }

      case 'road_building': {
        for (const e of getLegalRoadEdges(state, topPrompt.playerIndex)) {
          actions.push({ type: 'place_road_building_road', edgeIndex: e });
        }
        return actions;
      }

      case 'year_of_plenty': {
        for (const r of RESOURCE_IDS) {
          if (state.bank[r] >= 1) {
            actions.push({ type: 'take_year_of_plenty_resource', resource: r });
          }
        }
        return actions;
      }

      case 'trade_response': {
        if (hasResources(promptPlayer.resources, topPrompt.offer.want)) {
          actions.push({ type: 'accept_trade' });
        }
        actions.push({ type: 'decline_trade' });
        return actions;
      }

      case 'trade_confirm': {
        const proposer = state.players[topPrompt.offer.proposerIndex]!;
        for (const resp of topPrompt.offer.responses) {
          if (resp.status !== 'accepted' && resp.status !== 'countered') {
            continue;
          }
          // Partner already proved affordability during `trade_response`; check
          // proposer affordability ONLY so redacted viewer states & zero-leakage
          // actor featurization never depend on hidden opponent hands.
          if (hasResources(proposer.resources, resp.give)) {
            actions.push({ type: 'confirm_trade', partnerIndex: resp.playerIndex });
          }
        }
        actions.push({ type: 'cancel_trade' });
        return actions;
      }
    }
  }

  // Helper to append playable dev cards (valid in both `pre_roll` and `main`)
  const pushPlayableDevCards = (): void => {
    if (state.devCardPlayedThisTurn) {
      return;
    }
    if (canPlayDevCardType(state, state.activePlayerIndex, 'coast_guard')) {
      actions.push({ type: 'play_coast_guard' });
    }
    if (canPlayDevCardType(state, state.activePlayerIndex, 'road_works')) {
      actions.push({ type: 'play_road_works' });
    }
    if (canPlayDevCardType(state, state.activePlayerIndex, 'bountiful_catch')) {
      actions.push({ type: 'play_bountiful_catch' });
    }
    if (canPlayDevCardType(state, state.activePlayerIndex, 'harbor_monopoly')) {
      for (const r of RESOURCE_IDS) {
        actions.push({ type: 'play_harbor_monopoly', resource: r });
      }
    }
  };

  // 2. `pre_roll`
  if (state.phase === 'pre_roll') {
    actions.push({ type: 'roll_dice' });
    pushPlayableDevCards();
    return actions;
  }

  if (state.phase !== 'main') {
    return actions;
  }

  // 3. `main` phase
  const activePlayer = state.players[state.activePlayerIndex]!;

  // Build roads, outposts, cities
  if (hasResources(activePlayer.resources, BUILD_COSTS.road)) {
    for (const e of getLegalRoadEdges(state, state.activePlayerIndex)) {
      actions.push({ type: 'build_road', edgeIndex: e });
    }
  }
  for (const v of getLegalOutpostVertices(state, state.activePlayerIndex)) {
    actions.push({ type: 'build_outpost', vertexIndex: v });
  }
  for (const v of getLegalCityVertices(state, state.activePlayerIndex)) {
    actions.push({ type: 'build_city', vertexIndex: v });
  }

  // Buy development card
  if (state.devDeckRemaining >= 1 && hasResources(activePlayer.resources, BUILD_COSTS.dev_card)) {
    actions.push({ type: 'buy_dev_card' });
  }

  // Play development cards
  pushPlayableDevCards();

  // Maritime trade
  for (const give of RESOURCE_IDS) {
    const rate = getMaritimeTradeRate(state, state.activePlayerIndex, give);
    if (activePlayer.resources[give] < rate) {
      continue;
    }
    for (const recv of RESOURCE_IDS) {
      if (recv !== give && state.bank[recv] >= 1) {
        actions.push({ type: 'maritime_trade', giveResource: give, receiveResource: recv });
      }
    }
  }

  // Canonical broadcast tactical Domestic Trade offers (`1:1`, `2:1`, `1:2` single-resource pairs)
  const includeDomestic = options?.includeDomesticTrades ?? true;
  if (includeDomestic && state.domesticTradeOffersThisTurn < MAX_DOMESTIC_TRADE_OFFERS_PER_TURN) {
    for (const give of RESOURCE_IDS) {
      const held = activePlayer.resources[give];
      if (held < 1) {
        continue;
      }
      for (const want of RESOURCE_IDS) {
        if (want === give) {
          continue;
        }
        // 1:1
        actions.push({
          type: 'propose_trade',
          give: singleResourceBundle(give, 1),
          want: singleResourceBundle(want, 1),
          targetPlayerIndex: null,
        });
        // 2:1
        if (held >= 2) {
          actions.push({
            type: 'propose_trade',
            give: singleResourceBundle(give, 2),
            want: singleResourceBundle(want, 1),
            targetPlayerIndex: null,
          });
        }
        // 1:2
        actions.push({
          type: 'propose_trade',
          give: singleResourceBundle(give, 1),
          want: singleResourceBundle(want, 2),
          targetPlayerIndex: null,
        });
      }
    }
  }

  // End turn (always available in `main` when no prompt is pending)
  actions.push({ type: 'end_turn' });

  return actions;
}
