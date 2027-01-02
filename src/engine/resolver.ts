/**
 * Formal deterministic FSM reducer (`createGame`, `createInitialState`,
 * `applyAction`, `createBoardSnapshot`) for Elder Seals — The Four Thresholds of Maine.
 *
 * Strictly zero-DOM, immutable, JSON-serializable, and 100% faithful to
 * `docs/RULES_SPEC.md`. Every automatic sub-step emits its own atomic
 * `ResolutionEvent` with accurate `before` and `after` `BoardVisualSnapshot`s.
 */

import {
  CLUES_PER_TOWN_FULL,
  DIFFICULTIES,
  FULL_CLUE_DECK,
  GATE_LOCATIONS,
  INVESTIGATOR_IDS,
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  MAX_CULTISTS_PER_LOCATION,
  MAX_SANITY,
  OLD_ONE_SLOT_PRINTED_RATES,
  OLD_ONES,
  PLAYER_COUNTS,
  RANDOMIZABLE_OLD_ONE_IDS,
  RELIC_IDS,
  RELICS,
  SANITY_DIE_DEFINITIONS,
  START_LOCATION_ID,
  STARTING_SANITY,
  SUMMONING_CARDS,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_DREAD_RISING_CARDS,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWN_IDS,
  TOWNS,
} from './catalog';
import {
  getShoggothLocationsInOrder,
  getShoggothNextSteps,
  getTownLocations,
} from './board';
import {
  hasAnyVoluntaryRelicOrFreeTradeWindowAction,
  validateAction,
} from './actions';
import {
  areAllInvestigatorsInsane,
  canFreeTradeRelic,
  getActiveInvestigator,
  getDefeatCultistRemovalCount,
  getDefeatShoggothActionCost,
  getInvestigator,
  getInvestigatorHandLimit,
  getInvestigatorMaxActions,
  getInvestigatorsAtLocation,
  isExemptFromRelicSanityRoll,
  mustPlayRelicBeforeTurnEnds,
  shouldTriggerInsaneSlayerEmptySpaceCheck,
} from './investigators';
import {
  canChooseLoseSanityForAtlachNacha,
  getCurrentSummoningRate,
  getNextUnrevealedOldOneSlotIndex,
  getRevealedOldOnesCount,
  getTotalTeamHandCards,
  getTotalTeamSanity,
} from './oldOnes';
import { normalizeSeed, rollSanityDie, shuffle } from './rng';
import type {
  BoardVisualSnapshot,
  DreadRisingCard,
  EngineStepResult,
  GameAction,
  GameState,
  GateState,
  HandCard,
  InvestigatorId,
  InvestigatorSnapshot,
  InvestigatorState,
  LocationDefinition,
  LocationId,
  LocationState,
  LossReason,
  OldOneId,
  OldOneTrackSlot,
  PendingInteraction,
  PlayerCard,
  PlayerCount,
  RelicCard,
  RelicId,
  ResolutionContinuation,
  ResolutionEvent,
  ResolutionEventKind,
  RevealedCardSummary,
  SanityDieFace,
  SanityRollReason,
  SetupConfig,
  TownId,
} from './types';

// ---------------------------------------------------------------------------
// Snapshot & Immutable Helpers
// ---------------------------------------------------------------------------

export function createBoardSnapshot(state: GameState): BoardVisualSnapshot {
  const locations = {} as Record<LocationId, LocationState>;
  for (const id of LOCATION_IDS) {
    const loc = state.locations[id];
    locations[id] = { id: loc.id, cultists: loc.cultists, shoggoths: loc.shoggoths };
  }

  const gates = {} as Record<TownId, GateState>;
  for (const town of TOWN_IDS) {
    const g = state.gates[town];
    gates[town] = {
      town: g.town,
      locationId: g.locationId,
      sealed: g.sealed,
      warded: g.warded,
    };
  }

  const investigators: Partial<Record<InvestigatorId, InvestigatorSnapshot>> = {};
  for (const inv of state.investigators) {
    investigators[inv.id] = {
      id: inv.id,
      locationId: inv.locationId,
      sanity: inv.sanity,
      isInsane: inv.isInsane,
      handCount: inv.hand.length,
    };
  }

  return {
    locations,
    gates,
    investigators,
    cultistSupply: state.cultistSupply,
    shoggothSupply: state.shoggothSupply,
    revealedOldOnesCount: getRevealedOldOnesCount(state),
    summoningRate: getCurrentSummoningRate(state),
    actionsRemaining: state.actionsRemaining,
    turnPhase: state.turnPhase,
    outcome: state.outcome,
  };
}

interface EventDraft {
  readonly kind: ResolutionEventKind;
  readonly severity: 'info' | 'warning' | 'danger' | 'triumph';
  readonly title: string;
  readonly narrative: string;
  readonly actorId?: InvestigatorId;
  readonly affectedLocations: readonly LocationId[];
  readonly affectedRoute?: readonly LocationId[];
  readonly affectedTowns?: readonly TownId[];
  readonly affectedInvestigators?: readonly InvestigatorId[];
  readonly affectedOldOne?: GameState['oldOneTrack'][number]['oldOneId'];
  readonly affectedRelic?: RelicId;
  readonly sanityDieRoll?: SanityDieFace;
  readonly cardRevealed?: RevealedCardSummary;
}

function recordEvent(
  before: BoardVisualSnapshot,
  state: GameState,
  events: ResolutionEvent[],
  draft: EventDraft,
): GameState {
  const nextSeq = state.eventSeq + 1;
  const nextState: GameState = { ...state, eventSeq: nextSeq };
  events.push({
    seq: nextSeq,
    kind: draft.kind,
    severity: draft.severity,
    title: draft.title,
    narrative: draft.narrative,
    actorId: draft.actorId,
    affectedLocations: draft.affectedLocations,
    affectedRoute: draft.affectedRoute,
    affectedTowns: draft.affectedTowns,
    affectedInvestigators: draft.affectedInvestigators,
    affectedOldOne: draft.affectedOldOne,
    affectedRelic: draft.affectedRelic,
    sanityDieRoll: draft.sanityDieRoll,
    cardRevealed: draft.cardRevealed,
    before,
    after: createBoardSnapshot(nextState),
  });
  return nextState;
}

function updateLocation(
  state: GameState,
  locationId: LocationId,
  patch: Partial<Pick<LocationState, 'cultists' | 'shoggoths'>>,
): GameState {
  const prev = state.locations[locationId];
  return {
    ...state,
    locations: {
      ...state.locations,
      [locationId]: { ...prev, ...patch },
    },
  };
}

function updateInvestigator(
  state: GameState,
  investigatorId: InvestigatorId,
  updater: (inv: InvestigatorState) => InvestigatorState,
): GameState {
  return {
    ...state,
    investigators: state.investigators.map((inv) =>
      inv.id === investigatorId ? updater(inv) : inv,
    ),
  };
}

function pushContinuations(
  state: GameState,
  ...frames: readonly ResolutionContinuation[]
): GameState {
  if (frames.length === 0) {
    return state;
  }
  return {
    ...state,
    continuationStack: [...frames, ...state.continuationStack],
  };
}

/**
 * Push `{ kind: 'check_hand_limit', investigatorId }`, deduplicating within the
 * contiguous top block of deferred `check_hand_limit` frames.
 *
 * Moving an existing duplicate for `investigatorId` to index 0 preserves exact
 * LIFO first-resolution order while keeping `continuationStack` bounded (<= 4
 * deferred hand-limit frames) under repeated free Illusionist Relic trades
 * inside `between_dread_rising`.
 */
function pushCheckHandLimit(
  state: GameState,
  investigatorId: InvestigatorId,
): GameState {
  const stack = state.continuationStack;
  let dupIdx = -1;
  for (let i = 0; i < stack.length; i += 1) {
    const f = stack[i]!;
    if (f.kind !== 'check_hand_limit') {
      break;
    }
    if (f.investigatorId === investigatorId) {
      dupIdx = i;
      break;
    }
  }
  const frame: ResolutionContinuation = {
    kind: 'check_hand_limit',
    investigatorId,
  };
  if (dupIdx >= 0) {
    return {
      ...state,
      continuationStack: [
        frame,
        ...stack.slice(0, dupIdx),
        ...stack.slice(dupIdx + 1),
      ],
    };
  }
  return {
    ...state,
    continuationStack: [frame, ...stack],
  };
}

function pushPromptFront(
  state: GameState,
  prompt: PendingInteraction,
  events: ResolutionEvent[],
  title: string,
  narrative: string,
  affectedLocations: readonly LocationId[] = [],
  affectedInvestigators?: readonly InvestigatorId[],
): GameState {
  const before = createBoardSnapshot(state);
  const next: GameState = {
    ...state,
    pendingPromptQueue: [prompt, ...state.pendingPromptQueue],
  };
  return recordEvent(before, next, events, {
    kind: 'prompt_opened',
    severity: 'warning',
    title,
    narrative,
    affectedLocations,
    affectedInvestigators,
  });
}

function triggerDefeat(
  state: GameState,
  reason: LossReason,
  title: string,
  narrative: string,
  events: ResolutionEvent[],
  affectedLocations: readonly LocationId[] = [],
  affectedOldOne?: GameState['oldOneTrack'][number]['oldOneId'],
): GameState {
  const before = createBoardSnapshot(state);
  const next: GameState = {
    ...state,
    turnPhase: 'game_over',
    outcome: { status: 'lost', reason, turnNumber: state.turnNumber },
    pendingPromptQueue: [],
    continuationStack: [],
    summoningProgress: null,
  };
  return recordEvent(before, next, events, {
    kind: 'game_lost',
    severity: 'danger',
    title,
    narrative,
    affectedLocations,
    affectedOldOne,
  });
}

function formatDieFaceLabel(face: SanityDieFace): string {
  return SANITY_DIE_DEFINITIONS.find((d) => d.face === face)?.label ?? face;
}

function formatCardLabel(card: PlayerCard): string {
  if (card.kind === 'clue') {
    return `${TOWNS[card.town].name} Clue`;
  }
  if (card.kind === 'relic') {
    return RELICS[card.relicId].name;
  }
  return 'Dread Rising';
}

function getPlayerCount(state: GameState): PlayerCount {
  const len = state.investigators.length;
  if (len === 2 || len === 3 || len === 4) {
    return len;
  }
  throw new Error(`Invalid player count ${String(len)}.`);
}

/**
 * Update any outer `shoggoth_move_wave` frames on `continuationStack` when a
 * nested Hastur wave moves or consumes a Shoggoth that was waiting in an outer wave.
 */
function syncOuterShoggothWaves(
  state: GameState,
  from: LocationId,
  to: LocationId | null,
): GameState {
  let changed = false;
  const nextStack = state.continuationStack.map((frame) => {
    if (frame.kind !== 'shoggoth_move_wave') {
      return frame;
    }
    const idx = frame.remainingShoggothLocations.indexOf(from);
    if (idx === -1) {
      return frame;
    }
    changed = true;
    const copy = [...frame.remainingShoggothLocations];
    if (to === null) {
      copy.splice(idx, 1);
    } else {
      copy[idx] = to;
    }
    return { ...frame, remainingShoggothLocations: copy };
  });
  return changed ? { ...state, continuationStack: nextStack } : state;
}

/**
 * Draw the bottom card of the Summoning deck, reshuffling the Summoning discard
 * first if the deck is ever empty.
 */
function drawBottomSummoningCard(
  state: GameState,
  events: ResolutionEvent[],
): { readonly state: GameState; readonly locationId: LocationId } {
  let cur = state;
  if (cur.summoningDeck.length === 0) {
    const excluded = new Set(cur.summoningProgress?.revealedThisStep ?? []);
    const reshufflePool = cur.summoningDiscard.filter((id) => !excluded.has(id));
    const keptDiscard = cur.summoningDiscard.filter((id) => excluded.has(id));
    const pool = reshufflePool.length > 0 ? reshufflePool : [...cur.summoningDiscard];
    const finalKept = reshufflePool.length > 0 ? keptDiscard : [];
    const shuffled = shuffle(pool, cur.rngState);
    const before = createBoardSnapshot(cur);
    cur = {
      ...cur,
      rngState: shuffled.rngState,
      summoningDeck: shuffled.items,
      summoningDiscard: finalKept,
    };
    cur = recordEvent(before, cur, events, {
      kind: 'summoning_discard_reshuffled',
      severity: 'warning',
      title: 'Summoning Deck Reshuffled',
      narrative: `Summoning deck ran dry; reshuffled ${String(shuffled.items.length)} discarded cards to replenish it.`,
      affectedLocations: [],
    });
  }

  const bottomLoc = cur.summoningDeck[cur.summoningDeck.length - 1]!;
  cur = {
    ...cur,
    summoningDeck: cur.summoningDeck.slice(0, -1),
    summoningDiscard: [...cur.summoningDiscard, bottomLoc],
  };
  return { state: cur, locationId: bottomLoc };
}

// ---------------------------------------------------------------------------
// Core Primitives: Sanity Loss, Cultist Placement, Rite of Awakening
// ---------------------------------------------------------------------------

function applySanityLoss(
  state: GameState,
  investigatorId: InvestigatorId,
  amount: number,
  source: string,
  events: ResolutionEvent[],
): GameState {
  if (state.outcome.status !== 'ongoing' || amount <= 0) {
    return state;
  }
  const inv = getInvestigator(state, investigatorId);
  if (inv.sanity <= 0) {
    return state;
  }

  const before = createBoardSnapshot(state);
  const newSanity = Math.max(0, inv.sanity - amount);
  const actualLost = inv.sanity - newSanity;
  const becameInsane = !inv.isInsane && newSanity === 0;

  let cur = updateInvestigator(state, investigatorId, (i) => ({
    ...i,
    sanity: newSanity,
    isInsane: becameInsane ? true : i.isInsane,
  }));

  const active = getActiveInvestigator(cur);
  if (becameInsane && investigatorId === active.id && cur.turnPhase === 'actions') {
    cur = recomputeActiveActionsRemaining(cur);
  }

  cur = recordEvent(before, cur, events, {
    kind: 'sanity_changed',
    severity: becameInsane ? 'danger' : 'warning',
    title: `${inv.displayName} Loses ${String(actualLost)} Sanity`,
    narrative: `${inv.displayName} loses ${String(actualLost)} Sanity from ${source} (${String(inv.sanity)} → ${String(newSanity)}).`,
    actorId: investigatorId,
    affectedLocations: [inv.locationId],
    affectedInvestigators: [investigatorId],
  });

  if (becameInsane) {
    const beforeInsane = createBoardSnapshot(cur);
    cur = recordEvent(beforeInsane, cur, events, {
      kind: 'investigator_insane',
      severity: 'danger',
      title: `${inv.displayName} Goes Insane!`,
      narrative: `${inv.displayName} flips to their Insane side (${String(getInvestigatorMaxActions(getInvestigator(cur, investigatorId)))} max actions/turn).`,
      actorId: investigatorId,
      affectedLocations: [inv.locationId],
      affectedInvestigators: [investigatorId],
    });

    if (areAllInvestigatorsInsane(cur)) {
      return triggerDefeat(
        cur,
        'all_investigators_insane',
        'All Investigators Driven Insane',
        'Every investigator along the Maine coast has succumbed to madness. The ritual succeeds unopposed.',
        events,
        cur.investigators.map((i) => i.locationId),
      );
    }

    // Antiquarian Illusionist hand limit drops immediately from 8 -> 7 upon going Insane.
    // If inside an active Dread Rising or Summoning step, defer check_hand_limit until
    // immediately after those uninterrupted card steps complete.
    const updatedInv = getInvestigator(cur, investigatorId);
    if (updatedInv.hand.length > getInvestigatorHandLimit(updatedInv)) {
      const frame: ResolutionContinuation = {
        kind: 'check_hand_limit',
        investigatorId,
      };
      let deferIndex = -1;
      for (let idx = 0; idx < cur.continuationStack.length; idx += 1) {
        const k = cur.continuationStack[idx]!.kind;
        if (k === 'dread_rising_step' || k === 'resume_summoning_step') {
          deferIndex = idx;
        }
      }
      if (deferIndex === -1) {
        cur = pushCheckHandLimit(cur, investigatorId);
      } else {
        const afterFrame = cur.continuationStack[deferIndex + 1];
        if (
          afterFrame?.kind !== 'check_hand_limit' ||
          afterFrame.investigatorId !== investigatorId
        ) {
          cur = {
            ...cur,
            continuationStack: [
              ...cur.continuationStack.slice(0, deferIndex + 1),
              frame,
              ...cur.continuationStack.slice(deferIndex + 1),
            ],
          };
        }
      }
    }
  }

  return cur;
}

function resolveRiteOfAwakening(
  state: GameState,
  riteTitle: string,
  trigger: string,
  triggerLocationId: LocationId | undefined,
  events: ResolutionEvent[],
): GameState {
  if (state.outcome.status !== 'ongoing') {
    return state;
  }

  const slotIdx = getNextUnrevealedOldOneSlotIndex(state);
  if (slotIdx === null) {
    return state;
  }

  const slot = state.oldOneTrack[slotIdx]!;
  const oldOneDef = OLD_ONES[slot.oldOneId];

  const beforeRite = createBoardSnapshot(state);
  let cur = recordEvent(beforeRite, state, events, {
    kind: 'rite_of_awakening',
    severity: 'danger',
    title: riteTitle,
    narrative: `${trigger} (Slot ${String(slotIdx + 1)} of 7).`,
    affectedLocations: triggerLocationId ? [triggerLocationId] : [],
    affectedOldOne: slot.oldOneId,
  });

  const beforeAwaken = createBoardSnapshot(cur);
  cur = {
    ...cur,
    oldOneTrack: cur.oldOneTrack.map((s, idx) =>
      idx === slotIdx ? { ...s, revealed: true } : s,
    ),
  };
  cur = recordEvent(beforeAwaken, cur, events, {
    kind: 'old_one_awakened',
    severity: 'danger',
    title: `${oldOneDef.name} Awakens!`,
    narrative: `${oldOneDef.name} (${oldOneDef.epithet}): ${oldOneDef.rulesText}`,
    affectedLocations: triggerLocationId ? [triggerLocationId] : [],
    affectedOldOne: slot.oldOneId,
  });

  switch (slot.oldOneId) {
    case 'cthulhu':
      return triggerDefeat(
        cur,
        'cthulhu_awakened',
        'Cthulhu Awakens!',
        "The Sleeper of R'lyeh rises from the Gulf of Maine. All hope is lost.",
        events,
        GATE_LOCATIONS,
        'cthulhu',
      );

    case 'azathoth': {
      if (cur.cultistSupply < 3) {
        return triggerDefeat(
          cur,
          'no_cultists_in_supply',
          'Azathoth Exhausts the Cultist Supply',
          `Azathoth demands 3 Cultists from the unused supply, but only ${String(cur.cultistSupply)} remain.`,
          events,
          [],
          'azathoth',
        );
      }
      const before = createBoardSnapshot(cur);
      cur = {
        ...cur,
        cultistSupply: cur.cultistSupply - 3,
        azathothRemovedCultists: cur.azathothRemovedCultists + 3,
      };
      return recordEvent(before, cur, events, {
        kind: 'old_one_awakened',
        severity: 'warning',
        title: 'Azathoth Claims 3 Cultists',
        narrative: `3 Cultists are permanently removed from the unused supply (${String(cur.cultistSupply)} remaining).`,
        affectedLocations: [],
        affectedOldOne: 'azathoth',
      });
    }

    case 'atlach_nacha': {
      const pendingIds = cur.investigators.map((inv) => inv.id);
      return pushPromptFront(
        cur,
        { kind: 'atlach_nacha_choice', pendingInvestigatorIds: pendingIds },
        events,
        'Atlach-Nacha: Sanity or Cultist',
        'Each investigator must lose 1 Sanity (if Sane with >= 2 Sanity) or place 1 Cultist on their location.',
        cur.investigators.map((inv) => inv.locationId),
        pendingIds,
      );
    }

    case 'dagon':
      return pushContinuations(cur, {
        kind: 'dagon_gates',
        remainingGateLocations: [...GATE_LOCATIONS],
      });

    case 'hastur': {
      const draw = drawBottomSummoningCard(cur, events);
      cur = draw.state;
      const locId = draw.locationId;
      const loc = LOCATIONS[locId];
      const beforeReveal = createBoardSnapshot(cur);
      cur = recordEvent(beforeReveal, cur, events, {
        kind: 'summoning_card_revealed',
        severity: 'danger',
        title: `Hastur Awakens: Draws ${loc.name}`,
        narrative: `Hastur draws ${loc.name} (${TOWNS[loc.town].name}) from the bottom of the Summoning deck for Shoggoth placement.`,
        affectedLocations: [locId],
        affectedTowns: [loc.town],
        affectedOldOne: 'hastur',
        cardRevealed: {
          deck: 'summoning',
          label: loc.name,
          town: loc.town,
          locationId: locId,
          hasShoggothMove: SUMMONING_CARDS[locId].hasShoggothMove,
        },
      });

      let spawnSanityRolls: { readonly investigatorId: InvestigatorId; readonly reason: SanityRollReason }[] =
        [];

      if (cur.gates[loc.town].warded) {
        const beforeWard = createBoardSnapshot(cur);
        cur = recordEvent(beforeWard, cur, events, {
          kind: 'ward_blocked_spawn',
          severity: 'info',
          title: `Ward Blocked Hastur's Shoggoth at ${loc.name}`,
          narrative: `Granite Ward Stone in ${TOWNS[loc.town].name} blocks Hastur from spawning a Shoggoth at ${loc.name}.`,
          affectedLocations: [locId],
          affectedTowns: [loc.town],
          affectedOldOne: 'hastur',
        });
      } else if (cur.shoggothSupply <= 0) {
        return triggerDefeat(
          cur,
          'no_shoggoths_in_supply',
          'Hastur Awakens: No Shoggoths Left in Supply',
          `Hastur attempts to spawn a Shoggoth at ${loc.name} (${TOWNS[loc.town].name}), but the Shoggoth supply is exhausted.`,
          events,
          [locId],
          'hastur',
        );
      } else {
        const beforePlace = createBoardSnapshot(cur);
        cur = updateLocation(
          { ...cur, shoggothSupply: cur.shoggothSupply - 1 },
          locId,
          { shoggoths: cur.locations[locId].shoggoths + 1 },
        );
        cur = recordEvent(beforePlace, cur, events, {
          kind: 'shoggoth_placed',
          severity: 'danger',
          title: `Hastur Awakens: Shoggoth spawns at ${loc.name}`,
          narrative: `Hastur draws ${loc.name} (${TOWNS[loc.town].name}) from the bottom of the Summoning deck and spawns 1 Shoggoth (${String(cur.shoggothSupply)} left in supply).`,
          affectedLocations: [locId],
          affectedTowns: [loc.town],
          affectedOldOne: 'hastur',
        });

        const occupants = getInvestigatorsAtLocation(cur, locId);
        spawnSanityRolls = occupants.map((inv) => ({
          investigatorId: inv.id,
          reason: 'shoggoth_entered_location' as const,
        }));
      }

      // After placing Hastur's Shoggoth (and resolving any arrival Sanity rolls), move every Shoggoth 1 step
      const shoggothLocations = getShoggothLocationsInOrder(cur.locations);
      const frames: ResolutionContinuation[] = [];
      if (spawnSanityRolls.length > 0) {
        frames.push({ kind: 'sanity_rolls', rolls: spawnSanityRolls });
      }
      if (shoggothLocations.length > 0) {
        frames.push({
          kind: 'shoggoth_move_wave',
          remainingShoggothLocations: shoggothLocations,
          context: 'hastur_effect',
        });
      }
      return pushContinuations(cur, ...frames);
    }

    case 'shub_niggurath':
      return pushContinuations(cur, { kind: 'shub_niggurath_draws', remainingDraws: 4 });

    case 'shudde_mell': {
      const required = PLAYER_COUNTS[getPlayerCount(cur)].shuddeMellSanityLoss;
      const totalAvailable = getTotalTeamSanity(cur);
      if (totalAvailable <= required) {
        for (const inv of cur.investigators) {
          if (inv.sanity > 0 && cur.outcome.status === 'ongoing') {
            cur = applySanityLoss(cur, inv.id, inv.sanity, "Shudde M'ell", events);
          }
        }
        return cur;
      }
      return pushPromptFront(
        cur,
        { kind: 'shudde_mell_loss', totalSanityToLose: required },
        events,
        `Shudde M'ell: Lose ${String(required)} Sanity Collectively`,
        `Choose how the investigators divide ${String(required)} Sanity loss.`,
        cur.investigators.map((i) => i.locationId),
        cur.investigators.map((i) => i.id),
      );
    }

    case 'tsathoggua': {
      const required = PLAYER_COUNTS[getPlayerCount(cur)].tsathogguaDiscardCount;
      const totalCards = getTotalTeamHandCards(cur);
      if (totalCards <= required) {
        for (const inv of cur.investigators) {
          for (const card of inv.hand) {
            const before = createBoardSnapshot(cur);
            cur = updateInvestigator(
              { ...cur, playerDiscard: [...cur.playerDiscard, card] },
              inv.id,
              (i) => ({ ...i, hand: i.hand.filter((c) => c.uid !== card.uid) }),
            );
            cur = recordEvent(before, cur, events, {
              kind: 'card_discarded',
              severity: 'warning',
              title: `${inv.displayName} Discards ${formatCardLabel(card)}`,
              narrative: `Tsathoggua forces ${inv.displayName} to discard ${formatCardLabel(card)}.`,
              actorId: inv.id,
              affectedLocations: [inv.locationId],
              affectedInvestigators: [inv.id],
              affectedOldOne: 'tsathoggua',
            });
          }
        }
        return cur;
      }
      return pushPromptFront(
        cur,
        { kind: 'tsathoggua_discard', totalCardsToDiscard: required },
        events,
        `Tsathoggua: Discard ${String(required)} Cards Collectively`,
        `Choose ${String(required)} cards across investigators' hands to discard.`,
        cur.investigators.map((i) => i.locationId),
        cur.investigators.map((i) => i.id),
      );
    }

    // Permanent passive Old Ones take effect immediately once revealed
    case 'ithaqua':
    case 'nyarlathotep':
    case 'yig':
    case 'yog_sothoth':
      return cur;
  }
}

interface CultistSpawnCopy {
  readonly title: string;
  readonly narrative: (newCount: number, supply: number) => string;
  readonly wardTitle: string;
  readonly wardNarrative: string;
  readonly awakeningNarrative: string;
  readonly supplyDepletedNarrative: string;
  readonly affectedOldOne?: OldOneId;
}

function describeCultistSpawn(
  source: string,
  loc: LocationDefinition,
  countRemaining: number,
): CultistSpawnCopy {
  const townName = TOWNS[loc.town].name;

  if (source.startsWith('Summoning')) {
    return {
      title: `Summoning Card: +1 Cultist at ${loc.name}`,
      narrative: (n, s) =>
        `Drawn Summoning card for ${loc.name} (${townName}) places 1 Cultist (${String(n)}/3 here, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Summoning Card at ${loc.name}`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks the drawn Summoning card from placing a Cultist at ${loc.name}.`,
      awakeningNarrative: `Drawn Summoning card for ${loc.name} (${townName}) attempted a 4th Cultist, triggering a Rite of Awakening`,
      supplyDepletedNarrative: `Drawn Summoning card tried to place a Cultist at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
    };
  }

  if (source.startsWith('Sanity Die Ambush')) {
    const invMatch = /^Sanity Die Ambush \((.+)\)$/.exec(source);
    const invName = invMatch?.[1] ?? 'An investigator';
    const stepTag = countRemaining >= 2 ? '1/2' : '2/2';
    return {
      title: `Sanity Die (Ambush!): +1 Cultist at ${loc.name} (${stepTag})`,
      narrative: (n, s) =>
        `${invName} rolled Ambush on the Sanity Die (+2 Cultists total; placing ${stepTag} at ${loc.name}, ${townName}; now ${String(n)}/3, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Sanity Die Ambush at ${loc.name}`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks ${invName}'s Sanity Die Ambush from placing a Cultist at ${loc.name}.`,
      awakeningNarrative: `${invName}'s Sanity Die Ambush (${stepTag}) attempted a 4th Cultist at ${loc.name} (${townName}), triggering a Rite of Awakening`,
      supplyDepletedNarrative: `${invName}'s Sanity Die Ambush (${stepTag}) tried to place a Cultist at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
    };
  }

  if (source === 'Dagon') {
    return {
      title: `Dagon Awakens: +1 Cultist at ${loc.name} (Gate)`,
      narrative: (n, s) =>
        `Dagon places 1 Cultist on every Gate location (${loc.name}, ${townName}; now ${String(n)}/3, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Dagon at ${loc.name} (Gate)`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks Dagon from placing a Cultist on Gate ${loc.name}.`,
      awakeningNarrative: `Dagon attempted a 4th Cultist on Gate ${loc.name} (${townName}), triggering a Rite of Awakening`,
      supplyDepletedNarrative: `Dagon tried to place a Cultist on Gate ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
      affectedOldOne: 'dagon',
    };
  }

  if (source.startsWith('Shub-Niggurath')) {
    const cardMatch = /^Shub-Niggurath \((.+)\)$/.exec(source);
    const cardTag = cardMatch?.[1] ? ` (${cardMatch[1]})` : '';
    return {
      title: `Shub-Niggurath: +1 Cultist at ${loc.name}`,
      narrative: (n, s) =>
        `Shub-Niggurath bottom Summoning card${cardTag} places 1 Cultist at ${loc.name} (${townName}; now ${String(n)}/3, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Shub-Niggurath at ${loc.name}`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks Shub-Niggurath (bottom Summoning card${cardTag}) from placing a Cultist at ${loc.name}.`,
      awakeningNarrative: `Shub-Niggurath (bottom Summoning card${cardTag}) attempted a 4th Cultist at ${loc.name} (${townName}), triggering a Rite of Awakening`,
      supplyDepletedNarrative: `Shub-Niggurath (bottom Summoning card${cardTag}) tried to place a Cultist at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
      affectedOldOne: 'shub_niggurath',
    };
  }

  if (source.startsWith('Atlach-Nacha')) {
    const match = /^Atlach-Nacha \((.+?)(, forced)?\)$/.exec(source);
    const invName = match?.[1] ?? 'An investigator';
    const forced = Boolean(match?.[2]);
    return {
      title: `Atlach-Nacha Choice: +1 Cultist at ${loc.name}`,
      narrative: (n, s) =>
        `${invName} ${forced ? 'had to place +1 Cultist (Insane or 1 Sanity left)' : 'chose +1 Cultist instead of losing 1 Sanity'} for Atlach-Nacha at ${loc.name} (${townName}; now ${String(n)}/3, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Atlach-Nacha at ${loc.name}`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks Atlach-Nacha from placing a Cultist for ${invName} at ${loc.name}.`,
      awakeningNarrative: `Atlach-Nacha (${invName}) attempted a 4th Cultist at ${loc.name} (${townName}), triggering a Rite of Awakening`,
      supplyDepletedNarrative: `Atlach-Nacha tried to place a Cultist for ${invName} at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
      affectedOldOne: 'atlach_nacha',
    };
  }

  if (source.startsWith('Insane Deepwater Harpooner')) {
    const match = /^Insane Deepwater Harpooner \((.+), rolled (.+)\)$/.exec(source);
    const invName = match?.[1] ?? 'Deepwater Harpooner';
    const rolled = match?.[2] ?? 'Fractured/Shattered';
    return {
      title: `Insane Harpooner: +1 Cultist at ${loc.name}`,
      narrative: (n, s) =>
        `Insane Deepwater Harpooner (${invName}) rolled ${rolled} entering empty ${loc.name} (${townName}), spawning 1 Cultist instead of losing Sanity (now ${String(n)}/3, ${String(s)} in supply).`,
      wardTitle: `Ward Blocked Insane Harpooner at ${loc.name}`,
      wardNarrative: `Granite Ward Stone in ${townName} blocks Insane Deepwater Harpooner (${invName}) from spawning a Cultist at ${loc.name}.`,
      awakeningNarrative: `Insane Deepwater Harpooner (${invName}) attempted a 4th Cultist at ${loc.name} (${townName}), triggering a Rite of Awakening`,
      supplyDepletedNarrative: `Insane Deepwater Harpooner (${invName}) tried to spawn a Cultist at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
    };
  }

  return {
    title: `${source}: +1 Cultist at ${loc.name}`,
    narrative: (n, s) =>
      `${source} places 1 Cultist at ${loc.name} (${townName}; now ${String(n)}/3, ${String(s)} in supply).`,
    wardTitle: `Ward Blocked Cultist at ${loc.name}`,
    wardNarrative: `Granite Ward Stone in ${townName} blocks ${source} from placing a Cultist at ${loc.name}.`,
    awakeningNarrative: `${source} attempted a 4th Cultist at ${loc.name} (${townName}), triggering a Rite of Awakening`,
    supplyDepletedNarrative: `${source} tried to place a Cultist at ${loc.name} (${townName}), but all Cultist figures are already deployed.`,
  };
}

function placeSingleCultist(
  state: GameState,
  locationId: LocationId,
  source: string,
  countRemaining: number,
  events: ResolutionEvent[],
): GameState {
  if (state.outcome.status !== 'ongoing') {
    return state;
  }
  const loc = LOCATIONS[locationId];
  const copy = describeCultistSpawn(source, loc, countRemaining);

  if (state.gates[loc.town].warded) {
    const before = createBoardSnapshot(state);
    return recordEvent(before, state, events, {
      kind: 'ward_blocked_spawn',
      severity: 'info',
      title: copy.wardTitle,
      narrative: copy.wardNarrative,
      affectedLocations: [locationId],
      affectedTowns: [loc.town],
      affectedOldOne: copy.affectedOldOne,
    });
  }

  if (state.locations[locationId].cultists >= MAX_CULTISTS_PER_LOCATION) {
    return resolveRiteOfAwakening(
      state,
      `Rite of Awakening (4th Cultist at ${loc.name})`,
      copy.awakeningNarrative,
      locationId,
      events,
    );
  }

  if (state.cultistSupply <= 0) {
    return triggerDefeat(
      state,
      'no_cultists_in_supply',
      'No Cultists Left in Supply',
      copy.supplyDepletedNarrative,
      events,
      [locationId],
      copy.affectedOldOne,
    );
  }

  const before = createBoardSnapshot(state);
  const next = updateLocation(
    { ...state, cultistSupply: state.cultistSupply - 1 },
    locationId,
    { cultists: state.locations[locationId].cultists + 1 },
  );
  return recordEvent(before, next, events, {
    kind: 'cultist_placed',
    severity: next.locations[locationId].cultists >= 3 ? 'warning' : 'info',
    title: copy.title,
    narrative: copy.narrative(next.locations[locationId].cultists, next.cultistSupply),
    affectedLocations: [locationId],
    affectedTowns: [loc.town],
    affectedOldOne: copy.affectedOldOne,
  });
}

function resolveSingleSanityRoll(
  state: GameState,
  investigatorId: InvestigatorId,
  reason: SanityRollReason,
  events: ResolutionEvent[],
): GameState {
  if (state.outcome.status !== 'ongoing') {
    return state;
  }

  // Caulked Iron Strongbox suppresses ALL Sanity Die rolls
  if (state.activeRelicEffects.strongboxImmunity !== null) {
    return state;
  }

  const inv = getInvestigator(state, investigatorId);
  const before = createBoardSnapshot(state);
  const roll = rollSanityDie(state.rngState);
  let cur: GameState = { ...state, rngState: roll.rngState };
  const faceLabel = formatDieFaceLabel(roll.face);

  if (reason === 'insane_slayer_empty_space') {
    const spawnsCultist =
      roll.face === 'lose_1_sanity' || roll.face === 'lose_2_sanity';
    cur = recordEvent(before, cur, events, {
      kind: 'sanity_die_rolled',
      severity: spawnsCultist ? 'warning' : 'info',
      title: `Insane Harpooner Roll: ${faceLabel}`,
      narrative: spawnsCultist
        ? `${inv.displayName} rolled ${faceLabel} entering an empty space: 1 Cultist appears at ${LOCATIONS[inv.locationId].name} instead of losing Sanity.`
        : `${inv.displayName} rolled ${faceLabel} entering an empty space: ignored.`,
      actorId: inv.id,
      affectedLocations: [inv.locationId],
      affectedInvestigators: [inv.id],
      sanityDieRoll: roll.face,
    });
    if (spawnsCultist) {
      cur = pushContinuations(cur, {
        kind: 'place_cultists',
        locationId: inv.locationId,
        countRemaining: 1,
        source: `Insane Deepwater Harpooner (${inv.displayName}, rolled ${faceLabel})`,
      });
    }
    return cur;
  }

  const reasonLabels: Record<SanityRollReason, string> = {
    use_gate: 'traversing a Gate',
    relic_play: 'playing a Relic',
    entered_shoggoth_location: 'entering a Shoggoth location',
    shoggoth_entered_location: 'a Shoggoth entering their location',
    dread_rising: 'Dread Rising (Fight the Madness)',
    insane_slayer_empty_space: 'Insane Harpooner empty-space check',
  };

  const isAmbush = roll.face === 'spawn_2_cultists';
  const locName = LOCATIONS[inv.locationId].name;
  cur = recordEvent(before, cur, events, {
    kind: 'sanity_die_rolled',
    severity: roll.face === 'blank' ? 'info' : 'warning',
    title: isAmbush
      ? `Sanity Die (Ambush!): +2 Cultists at ${locName}`
      : `${inv.displayName} Rolls ${faceLabel}`,
    narrative: isAmbush
      ? `${inv.displayName} rolled Ambush on the Sanity Die for ${reasonLabels[reason]}, spawning 2 Cultists at ${locName}.`
      : `${inv.displayName} rolls the Sanity Die for ${reasonLabels[reason]}: ${faceLabel}.`,
    actorId: inv.id,
    affectedLocations: [inv.locationId],
    affectedInvestigators: [inv.id],
    sanityDieRoll: roll.face,
  });

  switch (roll.face) {
    case 'blank':
      return cur;
    case 'lose_1_sanity':
      return applySanityLoss(cur, inv.id, 1, `Sanity Die (${faceLabel})`, events);
    case 'lose_2_sanity':
      return applySanityLoss(cur, inv.id, 2, `Sanity Die (${faceLabel})`, events);
    case 'spawn_2_cultists': {
      // Official FAQ (D4): Ambush (+2 Cultists) on a non-warded 3-Cultist space triggers 1 Awakening Ritual, not 2.
      const alreadyAtCap =
        !cur.gates[LOCATIONS[inv.locationId].town].warded &&
        cur.locations[inv.locationId].cultists >= MAX_CULTISTS_PER_LOCATION;
      return pushContinuations(cur, {
        kind: 'place_cultists',
        locationId: inv.locationId,
        countRemaining: alreadyAtCap ? 1 : 2,
        source: `Sanity Die Ambush (${inv.displayName})`,
      });
    }
  }
}

// ---------------------------------------------------------------------------
// Universal LIFO Continuation Machine
// ---------------------------------------------------------------------------

function drainContinuations(
  state: GameState,
  events: ResolutionEvent[],
  stopAtStackLength = 0,
): GameState {
  let cur = state;

  while (
    cur.outcome.status === 'ongoing' &&
    cur.continuationStack.length > stopAtStackLength
  ) {
    const topPrompt = cur.pendingPromptQueue[0];
    if (topPrompt !== undefined) {
      // Inside voluntary Relic/trade windows, drain inner continuations triggered by
      // Relics/trades while stopping before the outer phase/card-sequence frames.
      // Per Rulebook p. 7 (D7), check_hand_limit stays deferred until after Dread Rising #2.
      const nextFrame = cur.continuationStack[0]!;
      const canDrainInsideBetweenWindow =
        (topPrompt.kind === 'between_dread_rising' &&
          nextFrame.kind !== 'post_draw_finalize' &&
          nextFrame.kind !== 'dread_rising_step' &&
          nextFrame.kind !== 'check_hand_limit') ||
        (topPrompt.kind === 'between_summoning_cards' &&
          nextFrame.kind !== 'resume_summoning_step' &&
          nextFrame.kind !== 'finish_turn') ||
        (topPrompt.kind === 'post_summoning_window' && nextFrame.kind !== 'finish_turn');
      if (!canDrainInsideBetweenWindow) {
        break;
      }
    }

    const [top, ...rest] = cur.continuationStack;
    cur = { ...cur, continuationStack: rest };

    switch (top!.kind) {
      case 'sanity_rolls': {
        if (top!.rolls.length === 0) {
          break;
        }
        const [first, ...remaining] = top!.rolls;
        if (remaining.length > 0) {
          cur = pushContinuations(cur, { kind: 'sanity_rolls', rolls: remaining });
        }
        cur = resolveSingleSanityRoll(cur, first!.investigatorId, first!.reason, events);
        break;
      }

      case 'place_cultists': {
        if (top!.countRemaining <= 0) {
          break;
        }
        if (top!.countRemaining > 1) {
          cur = pushContinuations(cur, {
            kind: 'place_cultists',
            locationId: top!.locationId,
            countRemaining: top!.countRemaining - 1,
            source: top!.source,
          });
        }
        cur = placeSingleCultist(
          cur,
          top!.locationId,
          top!.source,
          top!.countRemaining,
          events,
        );
        break;
      }

      case 'dread_rising_step': {
        const { nextStep, remainingDreadRisingAfterThis, activeActorId } = top!;
        if (nextStep === 2) {
          // Step 2: Awakening -> schedule Step 3 underneath
          cur = pushContinuations(cur, {
            kind: 'dread_rising_step',
            nextStep: 3,
            remainingDreadRisingAfterThis,
            activeActorId,
          });
          cur = resolveRiteOfAwakening(
            cur,
            'Dread Rising (Step 2): Rite of Awakening',
            'Dread Rising Step 2 (Awakening) reveals the next Great Old One',
            undefined,
            events,
          );
        } else if (nextStep === 3) {
          // Step 3: A Shoggoth Appears -> schedule Step 4 underneath
          cur = pushContinuations(cur, {
            kind: 'dread_rising_step',
            nextStep: 4,
            remainingDreadRisingAfterThis,
            activeActorId,
          });
          const draw = drawBottomSummoningCard(cur, events);
          cur = draw.state;
          const locId = draw.locationId;
          const loc = LOCATIONS[locId];
          const beforeReveal = createBoardSnapshot(cur);
          cur = recordEvent(beforeReveal, cur, events, {
            kind: 'summoning_card_revealed',
            severity: 'danger',
            title: `Dread Rising (Step 3): ${loc.name}`,
            narrative: `Dread Rising Step 3 draws bottom Summoning card: ${loc.name} (${TOWNS[loc.town].name}) for Shoggoth placement.`,
            affectedLocations: [locId],
            affectedTowns: [loc.town],
            cardRevealed: {
              deck: 'summoning',
              label: loc.name,
              town: loc.town,
              locationId: locId,
              hasShoggothMove: SUMMONING_CARDS[locId].hasShoggothMove,
            },
          });

          if (cur.gates[loc.town].warded) {
            const beforeWard = createBoardSnapshot(cur);
            cur = recordEvent(beforeWard, cur, events, {
              kind: 'ward_blocked_spawn',
              severity: 'info',
              title: `Ward Blocked Dread Rising Shoggoth at ${loc.name}`,
              narrative: `Granite Ward Stone in ${TOWNS[loc.town].name} blocks Dread Rising (Step 3) from spawning a Shoggoth at ${loc.name}.`,
              affectedLocations: [locId],
              affectedTowns: [loc.town],
            });
          } else if (cur.shoggothSupply <= 0) {
            cur = triggerDefeat(
              cur,
              'no_shoggoths_in_supply',
              'Dread Rising (Step 3): No Shoggoths Left in Supply',
              `Dread Rising Step 3 attempts to spawn a Shoggoth at ${loc.name} (${TOWNS[loc.town].name}), but none remain in supply.`,
              events,
              [locId],
            );
          } else {
            const beforePlace = createBoardSnapshot(cur);
            cur = updateLocation(
              { ...cur, shoggothSupply: cur.shoggothSupply - 1 },
              locId,
              { shoggoths: cur.locations[locId].shoggoths + 1 },
            );
            cur = recordEvent(beforePlace, cur, events, {
              kind: 'shoggoth_placed',
              severity: 'danger',
              title: `Dread Rising (Step 3): Shoggoth spawns at ${loc.name}`,
              narrative: `Dread Rising Step 3 draws ${loc.name} (${TOWNS[loc.town].name}) from the bottom of the Summoning deck and spawns 1 Shoggoth (${String(cur.shoggothSupply)} left in supply).`,
              affectedLocations: [locId],
              affectedTowns: [loc.town],
            });

            const occupants = getInvestigatorsAtLocation(cur, locId);
            if (occupants.length > 0) {
              cur = pushContinuations(cur, {
                kind: 'sanity_rolls',
                rolls: occupants.map((inv) => ({
                  investigatorId: inv.id,
                  reason: 'shoggoth_entered_location',
                })),
              });
            }
          }
        } else {
          // Step 4: Cultists Regroup — shuffle ONLY Summoning discard onto TOP of Summoning deck
          const beforeRegroup = createBoardSnapshot(cur);
          const shuffled = shuffle(cur.summoningDiscard, cur.rngState);
          cur = {
            ...cur,
            rngState: shuffled.rngState,
            summoningDeck: [...shuffled.items, ...cur.summoningDeck],
            summoningDiscard: [],
          };
          cur = recordEvent(beforeRegroup, cur, events, {
            kind: 'summoning_discard_reshuffled',
            severity: 'warning',
            title: 'Cultists Regroup',
            narrative: `Shuffled ${String(shuffled.items.length)} discarded Summoning cards and placed them on top of the Summoning deck.`,
            affectedLocations: [],
          });

          if (remainingDreadRisingAfterThis > 0) {
            cur = pushPromptFront(
              cur,
              {
                kind: 'between_dread_rising',
                remainingDreadRisingCount: remainingDreadRisingAfterThis,
              },
              events,
              'Relic Window Between Dread Rising Cards',
              'Eligible investigators may play Relics (or perform Sane Illusionist Relic trades) before resolving the second Dread Rising card.',
              [],
            );
          }
        }
        break;
      }

      case 'dagon_gates': {
        if (top!.remainingGateLocations.length === 0) {
          break;
        }
        const [gateLoc, ...remainingGates] = top!.remainingGateLocations;
        const frames: ResolutionContinuation[] = [
          {
            kind: 'place_cultists',
            locationId: gateLoc!,
            countRemaining: 1,
            source: 'Dagon',
          },
        ];
        if (remainingGates.length > 0) {
          frames.push({ kind: 'dagon_gates', remainingGateLocations: remainingGates });
        }
        cur = pushContinuations(cur, ...frames);
        break;
      }

      case 'shub_niggurath_draws': {
        if (top!.remainingDraws <= 0) {
          break;
        }
        const drawNumber = 5 - top!.remainingDraws;
        const draw = drawBottomSummoningCard(cur, events);
        cur = draw.state;
        const locId = draw.locationId;
        const loc = LOCATIONS[locId];
        const beforeReveal = createBoardSnapshot(cur);
        cur = recordEvent(beforeReveal, cur, events, {
          kind: 'summoning_card_revealed',
          severity: 'warning',
          title: `Shub-Niggurath (${String(drawNumber)}/4): ${loc.name}`,
          narrative: `Shub-Niggurath draws bottom Summoning card ${String(drawNumber)}/4: ${loc.name} (${TOWNS[loc.town].name}; Shoggoth-move icon ignored).`,
          affectedLocations: [locId],
          affectedTowns: [loc.town],
          affectedOldOne: 'shub_niggurath',
          cardRevealed: {
            deck: 'summoning',
            label: loc.name,
            town: loc.town,
            locationId: locId,
            hasShoggothMove: SUMMONING_CARDS[locId].hasShoggothMove,
          },
        });

        const frames: ResolutionContinuation[] = [
          {
            kind: 'place_cultists',
            locationId: locId,
            countRemaining: 1,
            source: `Shub-Niggurath (${String(drawNumber)}/4)`,
          },
        ];
        if (top!.remainingDraws > 1) {
          frames.push({
            kind: 'shub_niggurath_draws',
            remainingDraws: top!.remainingDraws - 1,
          });
        }
        cur = pushContinuations(cur, ...frames);
        break;
      }

      case 'shoggoth_move_wave': {
        if (top!.remainingShoggothLocations.length === 0) {
          break;
        }
        const [fromLoc, ...remainingShogs] = top!.remainingShoggothLocations;
        if (cur.locations[fromLoc!].shoggoths <= 0) {
          // Already consumed by a nested Hastur wave
          if (remainingShogs.length > 0) {
            cur = pushContinuations(cur, {
              kind: 'shoggoth_move_wave',
              remainingShoggothLocations: remainingShogs,
              context: top!.context,
            });
          }
          break;
        }

        const analysis = getShoggothNextSteps(fromLoc!, cur.gates);
        if (analysis.onOpenGate) {
          const beforeConsume = createBoardSnapshot(cur);
          cur = updateLocation(
            { ...cur, shoggothSupply: cur.shoggothSupply + 1 },
            fromLoc!,
            { shoggoths: cur.locations[fromLoc!].shoggoths - 1 },
          );
          if (top!.context === 'hastur_effect') {
            cur = syncOuterShoggothWaves(cur, fromLoc!, null);
          }
          cur = recordEvent(beforeConsume, cur, events, {
            kind: 'shoggoth_moved',
            severity: 'danger',
            title: `Shoggoth Enters Open Gate at ${LOCATIONS[fromLoc!].name}`,
            narrative: `The Shoggoth on ${LOCATIONS[fromLoc!].name} slips through the open Gate, returning to supply and triggering a Rite of Awakening!`,
            affectedLocations: [fromLoc!],
            affectedTowns: [LOCATIONS[fromLoc!].town],
          });
          if (remainingShogs.length > 0) {
            cur = pushContinuations(cur, {
              kind: 'shoggoth_move_wave',
              remainingShoggothLocations: remainingShogs,
              context: top!.context,
            });
          }
          cur = resolveRiteOfAwakening(
            cur,
            `Rite of Awakening (Shoggoth entered Gate at ${LOCATIONS[fromLoc!].name})`,
            `Shoggoth on open Gate ${LOCATIONS[fromLoc!].name} (${TOWNS[LOCATIONS[fromLoc!].town].name}) crossed the threshold, triggering a Rite of Awakening`,
            fromLoc!,
            events,
          );
        } else if (analysis.optimalNextLocations.length === 1) {
          const dest = analysis.optimalNextLocations[0]!;
          const beforeMove = createBoardSnapshot(cur);
          cur = updateLocation(cur, fromLoc!, {
            shoggoths: cur.locations[fromLoc!].shoggoths - 1,
          });
          cur = updateLocation(cur, dest, {
            shoggoths: cur.locations[dest].shoggoths + 1,
          });
          if (top!.context === 'hastur_effect') {
            cur = syncOuterShoggothWaves(cur, fromLoc!, dest);
          }
          cur = recordEvent(beforeMove, cur, events, {
            kind: 'shoggoth_moved',
            severity: 'warning',
            title: `Shoggoth Advances to ${LOCATIONS[dest].name}`,
            narrative: `A Shoggoth slithers from ${LOCATIONS[fromLoc!].name} toward the nearest open Gate at ${LOCATIONS[dest].name}.`,
            affectedLocations: [fromLoc!, dest],
            affectedRoute: [fromLoc!, dest],
            affectedTowns: [LOCATIONS[dest].town],
          });

          const frames: ResolutionContinuation[] = [];
          const occupants = getInvestigatorsAtLocation(cur, dest);
          if (occupants.length > 0) {
            frames.push({
              kind: 'sanity_rolls',
              rolls: occupants.map((inv) => ({
                investigatorId: inv.id,
                reason: 'shoggoth_entered_location',
              })),
            });
          }
          if (remainingShogs.length > 0) {
            frames.push({
              kind: 'shoggoth_move_wave',
              remainingShoggothLocations: remainingShogs,
              context: top!.context,
            });
          }
          cur = pushContinuations(cur, ...frames);
        } else if (analysis.optimalNextLocations.length >= 2) {
          const active = getActiveInvestigator(cur);
          cur = pushPromptFront(
            cur,
            {
              kind: 'shoggoth_tie_break',
              shoggothFrom: fromLoc!,
              candidateNextLocations: analysis.optimalNextLocations,
              remainingShoggothsToMove: remainingShogs,
              resumeContext: top!.context,
            },
            events,
            'Shoggoth Shortest-Path Tie-Break',
            `Choose which equidistant step the Shoggoth at ${LOCATIONS[fromLoc!].name} takes toward an open Gate.`,
            [fromLoc!, ...analysis.optimalNextLocations],
            [active.id],
          );
        }
        break;
      }

      case 'post_draw_finalize': {
        const actor = getInvestigator(cur, top!.actorId);
        const limit = getInvestigatorHandLimit(actor);
        if (actor.hand.length > limit) {
          cur = pushContinuations(cur, top!);
          cur = pushPromptFront(
            cur,
            {
              kind: 'hand_limit_discard',
              investigatorId: actor.id,
              mustReduceTo: limit,
            },
            events,
            `Hand Limit Exceeded (${String(actor.hand.length)}/${String(limit)})`,
            `${actor.displayName} must discard cards or play legal Relics until holding at most ${String(limit)} cards.`,
            [actor.locationId],
            [actor.id],
          );
        } else {
          cur = { ...cur, turnPhase: 'summon' };
          if (events.length > 0) {
            const last = events[events.length - 1]!;
            events[events.length - 1] = { ...last, after: createBoardSnapshot(cur) };
          }
        }
        break;
      }

      case 'resume_summoning_step': {
        const prog = cur.summoningProgress;
        if (prog === null) {
          break;
        }
        if (prog.pendingShoggothMoves > 0) {
          cur = {
            ...cur,
            summoningProgress: {
              ...prog,
              pendingShoggothMoves: prog.pendingShoggothMoves - 1,
            },
          };
          const shogs = getShoggothLocationsInOrder(cur.locations);
          const frames: ResolutionContinuation[] = [];
          if (shogs.length > 0) {
            frames.push({
              kind: 'shoggoth_move_wave',
              remainingShoggothLocations: shogs,
              context: 'summoning_step',
            });
          }
          frames.push({ kind: 'resume_summoning_step' });
          cur = pushContinuations(cur, ...frames);
        } else if (prog.awaitingCardWindow === true) {
          // Rulebook p. 8 (D1): offer Relic/free-trade window between resolved Summoning
          // cards and after the last card before turn handoff, auto-skipping if none exist.
          if (prog.cardsRemainingToDraw > 0) {
            cur = {
              ...cur,
              summoningProgress: { ...prog, awaitingCardWindow: false },
            };
            cur = pushContinuations(cur, { kind: 'resume_summoning_step' });
            if (hasAnyVoluntaryRelicOrFreeTradeWindowAction(cur)) {
              cur = {
                ...cur,
                pendingPromptQueue: [
                  {
                    kind: 'between_summoning_cards',
                    cardsRemainingToDraw: prog.cardsRemainingToDraw,
                  },
                  ...cur.pendingPromptQueue,
                ],
              };
            }
          } else {
            cur = { ...cur, summoningProgress: null };
            if (hasAnyVoluntaryRelicOrFreeTradeWindowAction(cur)) {
              cur = {
                ...cur,
                pendingPromptQueue: [
                  { kind: 'post_summoning_window' },
                  ...cur.pendingPromptQueue,
                ],
              };
            }
          }
        } else if (prog.cardsRemainingToDraw > 0) {
          // Empty Summoning Deck Mid-Step: reshuffle discard EXCLUDING cards revealed this step
          if (cur.summoningDeck.length === 0) {
            const revealedSet = new Set(prog.revealedThisStep);
            const reshufflePool = cur.summoningDiscard.filter((id) => !revealedSet.has(id));
            const keptDiscard = cur.summoningDiscard.filter((id) => revealedSet.has(id));
            const beforeReshuffle = createBoardSnapshot(cur);
            const shuffled = shuffle(reshufflePool, cur.rngState);
            cur = {
              ...cur,
              rngState: shuffled.rngState,
              summoningDeck: shuffled.items,
              summoningDiscard: keptDiscard,
            };
            cur = recordEvent(beforeReshuffle, cur, events, {
              kind: 'summoning_discard_reshuffled',
              severity: 'warning',
              title: 'Summoning Deck Replenished Mid-Step',
              narrative: `Reshuffled ${String(shuffled.items.length)} earlier Summoning discards (excluding cards revealed this step).`,
              affectedLocations: [],
            });
          }

          const locId = cur.summoningDeck[0]!;
          const loc = LOCATIONS[locId];
          const hasMoveIcon = SUMMONING_CARDS[locId].hasShoggothMove;
          const beforeCard = createBoardSnapshot(cur);
          cur = {
            ...cur,
            summoningDeck: cur.summoningDeck.slice(1),
            summoningDiscard: [...cur.summoningDiscard, locId],
            summoningProgress: {
              ...prog,
              cardsRemainingToDraw: prog.cardsRemainingToDraw - 1,
              revealedThisStep: [...prog.revealedThisStep, locId],
              pendingShoggothMoves: prog.pendingShoggothMoves + (hasMoveIcon ? 1 : 0),
              awaitingCardWindow: true,
            },
          };
          cur = recordEvent(beforeCard, cur, events, {
            kind: 'summoning_card_revealed',
            severity: hasMoveIcon ? 'warning' : 'info',
            title: `Summoning: ${loc.name}${hasMoveIcon ? ' (Shoggoths Move)' : ''}`,
            narrative: `Revealed ${loc.name} (${TOWNS[loc.town].name})${hasMoveIcon ? ' with the Shoggoth-move icon!' : '.'}`,
            affectedLocations: [locId],
            affectedTowns: [loc.town],
            cardRevealed: {
              deck: 'summoning',
              label: loc.name,
              town: loc.town,
              locationId: locId,
              hasShoggothMove: hasMoveIcon,
            },
          });

          cur = pushContinuations(
            cur,
            {
              kind: 'place_cultists',
              locationId: locId,
              countRemaining: 1,
              source: `Summoning (${loc.name})`,
            },
            { kind: 'resume_summoning_step' },
          );
        } else {
          cur = { ...cur, summoningProgress: null };
        }
        break;
      }

      case 'resume_atlach_nacha': {
        if (top!.pendingInvestigatorIds.length > 0) {
          cur = {
            ...cur,
            pendingPromptQueue: [
              {
                kind: 'atlach_nacha_choice',
                pendingInvestigatorIds: top!.pendingInvestigatorIds,
              },
              ...cur.pendingPromptQueue,
            ],
          };
        }
        break;
      }

      case 'finish_turn': {
        const active = getActiveInvestigator(cur);
        if (mustPlayRelicBeforeTurnEnds(active)) {
          cur = pushContinuations(cur, { kind: 'finish_turn' });
          cur = pushPromptFront(
            cur,
            { kind: 'insane_illusionist_must_play_relic', investigatorId: active.id },
            events,
            'Insane Antiquarian Illusionist Must Play a Relic',
            `${active.displayName} holds a Relic and has not played one this turn — play a Relic before turn handoff.`,
            [active.locationId],
            [active.id],
          );
          break;
        }

        // Check Caulked Iron Strongbox expiry at end of its owner's turn
        let nextStrongbox = cur.activeRelicEffects.strongboxImmunity;
        if (nextStrongbox !== null && nextStrongbox.ownerId === active.id) {
          const nextEnded = nextStrongbox.ownerTurnsEndedSincePlay + 1;
          const expireThreshold = nextStrongbox.playedDuringOwnerTurn ? 2 : 1;
          nextStrongbox =
            nextEnded >= expireThreshold
              ? null
              : { ...nextStrongbox, ownerTurnsEndedSincePlay: nextEnded };
        }

        const nextPlayerIndex = (cur.activePlayerIndex + 1) % cur.investigators.length;
        const resetInvestigators = cur.investigators.map((inv) => ({
          ...inv,
          usedSlayerDiscountThisTurn: false,
          triggeredInsaneSlayerCheckThisTurn: false,
          usedInsaneCorrespondentFreeTakeThisTurn: false,
          playedRelicThisTurn: false,
          defeatedCultistAtLocationThisTurn: null,
        }));
        const nextActive = resetInvestigators[nextPlayerIndex]!;
        const beforeTurn = createBoardSnapshot(cur);
        cur = {
          ...cur,
          turnNumber: cur.turnNumber + 1,
          activePlayerIndex: nextPlayerIndex,
          turnPhase: 'actions',
          actionsRemaining: getInvestigatorMaxActions(nextActive),
          actionsTakenThisTurn: 0,
          bonusActionsThisTurn: 0,
          investigators: resetInvestigators,
          activeRelicEffects: {
            ...cur.activeRelicEffects,
            strongboxImmunity: nextStrongbox,
          },
        };
        cur = recordEvent(beforeTurn, cur, events, {
          kind: 'turn_started',
          severity: 'info',
          title: `Turn ${String(cur.turnNumber)}: ${nextActive.displayName}`,
          narrative: `${nextActive.displayName} (${INVESTIGATORS[nextActive.id].name}) begins Turn ${String(cur.turnNumber)} with ${String(cur.actionsRemaining)} actions.`,
          actorId: nextActive.id,
          affectedLocations: [nextActive.locationId],
          affectedInvestigators: [nextActive.id],
        });
        break;
      }

      case 'check_hand_limit': {
        const inv = getInvestigator(cur, top!.investigatorId);
        const limit = getInvestigatorHandLimit(inv);
        if (inv.hand.length > limit) {
          cur = pushPromptFront(
            cur,
            {
              kind: 'hand_limit_discard',
              investigatorId: inv.id,
              mustReduceTo: limit,
            },
            events,
            `Hand Limit Exceeded (${String(inv.hand.length)}/${String(limit)})`,
            `${inv.displayName} exceeds their hand limit and must discard or play a legal Relic.`,
            [inv.locationId],
            [inv.id],
          );
        }
        break;
      }

      case 'post_sanctuary_arrival': {
        if (cur.locations[top!.sanctuary].shoggoths > 0) {
          cur = pushContinuations(cur, {
            kind: 'sanity_rolls',
            rolls: [
              {
                investigatorId: top!.investigatorId,
                reason: 'entered_shoggoth_location',
              },
            ],
          });
        }
        break;
      }
    }
  }

  return cur;
}

// ---------------------------------------------------------------------------
// Movement Arrival Helper (Shoggoth + Insane Harpooner Checks)
// ---------------------------------------------------------------------------

function applyMovementArrivalRolls(
  state: GameState,
  investigatorId: InvestigatorId,
  destination: LocationId,
  movedFromOtherLocation: boolean,
  extraLeadingRoll?: SanityRollReason,
): GameState {
  let cur = state;
  const inv = getInvestigator(cur, investigatorId);
  const rolls: { readonly investigatorId: InvestigatorId; readonly reason: SanityRollReason }[] = [];

  if (extraLeadingRoll !== undefined) {
    rolls.push({ investigatorId, reason: extraLeadingRoll });
  }

  if (cur.locations[destination].shoggoths > 0) {
    rolls.push({ investigatorId, reason: 'entered_shoggoth_location' });
  }

  if (
    shouldTriggerInsaneSlayerEmptySpaceCheck(
      inv,
      cur.locations[destination].cultists,
      movedFromOtherLocation,
    )
  ) {
    cur = updateInvestigator(cur, investigatorId, (i) => ({
      ...i,
      triggeredInsaneSlayerCheckThisTurn: true,
    }));
    rolls.push({ investigatorId, reason: 'insane_slayer_empty_space' });
  }

  if (rolls.length > 0) {
    cur = pushContinuations(cur, { kind: 'sanity_rolls', rolls });
  }
  return cur;
}

// ---------------------------------------------------------------------------
// Setup (`pickRandomInvestigators`, `createGame`, `createInitialState`)
// ---------------------------------------------------------------------------

export function pickRandomInvestigators(
  count: PlayerCount,
  seed: number,
): readonly InvestigatorId[] {
  const rng = normalizeSeed(seed);
  const shuffled = shuffle(INVESTIGATOR_IDS, rng);
  return shuffled.items.slice(0, count);
}

/**
 * Create a new Elder Seals game following Official Setup Steps 1–8 verbatim,
 * returning both the initial `GameState` and setup `ResolutionEvent[]` (including
 * any immediate Union Station Shoggoth Sanity rolls).
 */
export function createGame(config: SetupConfig): EngineStepResult {
  if (config.players.length < 2 || config.players.length > 4) {
    throw new Error(
      `Elder Seals requires 2, 3, or 4 investigators, received ${String(config.players.length)}.`,
    );
  }
  const playerCount = config.players.length as PlayerCount;
  const seenRoles = new Set<InvestigatorId>();
  for (const p of config.players) {
    if (!INVESTIGATORS[p.investigatorId]) {
      throw new Error(`Unknown investigatorId "${p.investigatorId}".`);
    }
    if (seenRoles.has(p.investigatorId)) {
      throw new Error(`Duplicate investigatorId "${p.investigatorId}" in setup config.`);
    }
    seenRoles.add(p.investigatorId);
  }
  const diffConfig = DIFFICULTIES[config.difficulty];
  if (!diffConfig) {
    throw new Error(`Unknown difficulty "${config.difficulty}".`);
  }

  let rngState = normalizeSeed(config.seed);

  // 1. Old Ones Track (6 random + Cthulhu always slot 6; 5 unused)
  const shuffledOldOnes = shuffle(RANDOMIZABLE_OLD_ONE_IDS, rngState);
  rngState = shuffledOldOnes.rngState;
  const activeOldOnes = shuffledOldOnes.items.slice(0, 6);
  const unusedOldOnes = shuffledOldOnes.items.slice(6);
  const oldOneTrack: OldOneTrackSlot[] = [
    ...activeOldOnes.map((oldOneId, idx) => ({
      slotIndex: idx,
      oldOneId,
      revealed: false,
      canceledBySigil: false,
      summoningRatePrinted: OLD_ONE_SLOT_PRINTED_RATES[idx]!,
    })),
    {
      slotIndex: 6,
      oldOneId: 'cthulhu',
      revealed: false,
      canceledBySigil: false,
      summoningRatePrinted: 'X',
    },
  ];

  // 2. Empty Locations & Open Gates
  const locations = {} as Record<LocationId, LocationState>;
  for (const id of LOCATION_IDS) {
    locations[id] = { id, cultists: 0, shoggoths: 0 };
  }
  const gates = {} as Record<TownId, GateState>;
  for (const town of TOWN_IDS) {
    gates[town] = {
      town,
      locationId: TOWNS[town].gateLocationId,
      sealed: false,
      warded: false,
    };
  }

  // 3. Initial Board Seeding from shuffled 24-card Summoning Deck
  const shuffledSummon = shuffle(LOCATION_IDS, rngState);
  rngState = shuffledSummon.rngState;
  const setupCards = shuffledSummon.items.slice(0, 7);
  const summoningDeck = shuffledSummon.items.slice(7);
  const summoningDiscard = [...setupCards];

  locations[setupCards[0]!] = { ...locations[setupCards[0]!], cultists: 3 };
  locations[setupCards[1]!] = { ...locations[setupCards[1]!], cultists: 3 };
  locations[setupCards[2]!] = { ...locations[setupCards[2]!], cultists: 2 };
  locations[setupCards[3]!] = { ...locations[setupCards[3]!], cultists: 2 };
  locations[setupCards[4]!] = { ...locations[setupCards[4]!], cultists: 1 };
  locations[setupCards[5]!] = { ...locations[setupCards[5]!], cultists: 1 };
  const initialShoggothLocation = setupCards[6]!;
  locations[initialShoggothLocation] = {
    ...locations[initialShoggothLocation],
    shoggoths: 1,
  };

  const cultistSupply = TOTAL_CULTIST_SUPPLY - 12; // 14
  const shoggothSupply = TOTAL_SHOGGOTH_SUPPLY - 1; // 2

  // 4. Difficulty-Adjusted Clues (44 / 40 / 36) & Relics (4 / 5 / 6 in deck, rest in reserve)
  const cluesPerTown = CLUES_PER_TOWN_FULL - diffConfig.cluesRemovedPerTown;
  const activeClues: HandCard[] = [];
  for (const town of TOWN_IDS) {
    const townClues = FULL_CLUE_DECK.filter((c) => c.town === town).slice(0, cluesPerTown);
    activeClues.push(...townClues);
  }

  const allRelics: RelicCard[] = RELIC_IDS.map((relicId) => ({
    uid: `relic_${relicId}`,
    kind: 'relic',
    relicId,
  }));
  const shuffledRelics = shuffle(allRelics, rngState);
  rngState = shuffledRelics.rngState;
  const pcConfig = PLAYER_COUNTS[playerCount];
  const relicsForDeck = shuffledRelics.items.slice(0, pcConfig.relicsInPlayerDeck);
  let relicReserve: readonly RelicCard[] = shuffledRelics.items.slice(
    pcConfig.relicsInPlayerDeck,
  );

  // 5. Shuffle pre-crisis Player Deck & Deal Starting Hands
  const preCrisisShuffle = shuffle<HandCard>([...activeClues, ...relicsForDeck], rngState);
  rngState = preCrisisShuffle.rngState;
  let dealCursor = 0;
  const investigators: InvestigatorState[] = config.players.map((p, idx) => {
    const hand: HandCard[] = preCrisisShuffle.items.slice(
      dealCursor,
      dealCursor + pcConfig.startingHandSize,
    );
    dealCursor += pcConfig.startingHandSize;

    // Antiquarian Illusionist starts with 1 Relic drawn from the Relic Reserve Pile
    if (p.investigatorId === 'illusionist' && relicReserve.length > 0) {
      hand.push(relicReserve[0]!);
      relicReserve = relicReserve.slice(1);
    }

    return {
      id: p.investigatorId,
      playerIndex: idx,
      displayName: p.displayName.trim() || INVESTIGATORS[p.investigatorId].personaName,
      locationId: START_LOCATION_ID,
      sanity: STARTING_SANITY,
      maxSanity: MAX_SANITY,
      isInsane: false,
      hand,
      usedSlayerDiscountThisTurn: false,
      triggeredInsaneSlayerCheckThisTurn: false,
      usedInsaneCorrespondentFreeTakeThisTurn: false,
      playedRelicThisTurn: false,
      defeatedCultistAtLocationThisTurn: null,
    };
  });

  // 6. Divide Remaining Player Deck into 4 Piles (larger on top, smaller on bottom), shuffle 1 Dread Rising into each
  const remainingCards = preCrisisShuffle.items.slice(dealCursor);
  const basePileSize = Math.floor(remainingCards.length / TOTAL_DREAD_RISING_CARDS);
  const extraCount = remainingCards.length % TOTAL_DREAD_RISING_CARDS;
  const finalPlayerDeck: PlayerCard[] = [];
  let pileOffset = 0;

  for (let p = 0; p < TOTAL_DREAD_RISING_CARDS; p += 1) {
    const pileSize = basePileSize + (p < extraCount ? 1 : 0);
    const slice = remainingCards.slice(pileOffset, pileOffset + pileSize);
    pileOffset += pileSize;
    const dreadCard: DreadRisingCard = {
      uid: `dread_rising_${String(p + 1)}`,
      kind: 'dread_rising',
    };
    const pileShuffled = shuffle<PlayerCard>([...slice, dreadCard], rngState);
    rngState = pileShuffled.rngState;
    finalPlayerDeck.push(...pileShuffled.items);
  }

  let state: GameState = {
    version: 1,
    seed: config.seed,
    rngState,
    difficulty: config.difficulty,
    turnNumber: 1,
    activePlayerIndex: 0,
    turnPhase: 'actions',
    actionsRemaining: getInvestigatorMaxActions(investigators[0]!),
    actionsTakenThisTurn: 0,
    bonusActionsThisTurn: 0,
    locations,
    gates,
    investigators,
    oldOneTrack,
    unusedOldOnes,
    cultistSupply,
    azathothRemovedCultists: 0,
    shoggothSupply,
    playerDeck: finalPlayerDeck,
    playerDiscard: [],
    relicReserve,
    removedRelics: [],
    removedDreadRisingCount: 0,
    knownTopDeck: [],
    totalPlayerDeckDraws: 0,
    dreadRisingDrawIndices: [],
    summoningDeck,
    summoningDiscard,
    activeRelicEffects: {
      skipNextSummoningStep: false,
      nextGateSealCostReduction: 0,
      strongboxImmunity: null,
    },
    summoningProgress: null,
    pendingPromptQueue: [],
    continuationStack: [],
    outcome: { status: 'ongoing' },
    eventSeq: 0,
  };

  const events: ResolutionEvent[] = [];
  const snapshot = createBoardSnapshot(state);
  const setupSummary = [
    `Setup Summoning: +3 Cultists at ${LOCATIONS[setupCards[0]!].name} and ${LOCATIONS[setupCards[1]!].name}`,
    `+2 Cultists at ${LOCATIONS[setupCards[2]!].name} and ${LOCATIONS[setupCards[3]!].name}`,
    `+1 Cultist at ${LOCATIONS[setupCards[4]!].name} and ${LOCATIONS[setupCards[5]!].name}`,
    `Shoggoth at ${LOCATIONS[initialShoggothLocation].name}`,
  ].join('; ');
  state = recordEvent(snapshot, state, events, {
    kind: 'game_setup',
    severity: 'info',
    title: 'Setup Summoning: Expedition Arrives at Union Station',
    narrative: `${String(playerCount)} investigators arrive in Portland (${diffConfig.label}). ${setupSummary}.`,
    actorId: investigators[0]!.id,
    affectedLocations: [...setupCards, START_LOCATION_ID],
    affectedInvestigators: investigators.map((i) => i.id),
  });

  // Setup Edge Case: Initial Shoggoth placed on Union Station forces every starting investigator to roll Sanity Die
  if (initialShoggothLocation === START_LOCATION_ID) {
    state = pushContinuations(state, {
      kind: 'sanity_rolls',
      rolls: state.investigators.map((inv) => ({
        investigatorId: inv.id,
        reason: 'shoggoth_entered_location',
      })),
    });
    state = drainContinuations(state, events);
  }

  return { state, events };
}

export function createInitialState(config: SetupConfig): GameState {
  return createGame(config).state;
}

// ---------------------------------------------------------------------------
// Primary Reducer (`applyAction`)
// ---------------------------------------------------------------------------

function recomputeActiveActionsRemaining(state: GameState): GameState {
  if (state.turnPhase !== 'actions') {
    return state;
  }
  const active = getActiveInvestigator(state);
  const remaining = Math.max(
    0,
    getInvestigatorMaxActions(active) + state.bonusActionsThisTurn - state.actionsTakenThisTurn,
  );
  if (remaining === state.actionsRemaining) {
    return state;
  }
  return { ...state, actionsRemaining: remaining };
}

function spendActions(state: GameState, cost: number): GameState {
  const nextTaken = state.actionsTakenThisTurn + cost;
  const active = getActiveInvestigator(state);
  const nextRemaining = Math.max(
    0,
    getInvestigatorMaxActions(active) + state.bonusActionsThisTurn - nextTaken,
  );
  return {
    ...state,
    actionsTakenThisTurn: nextTaken,
    actionsRemaining: nextRemaining,
  };
}

/**
 * Normalize a `GameState` (including legacy pre-V2 JSON saves) so strictly
 * public table-history memory and turn-action accounting fields always have
 * valid defaults. Returns `state` unchanged by reference when already normalized.
 */
export function normalizeGameState(state: GameState): GameState {
  const raw = state as Partial<GameState>;
  const hasKnownTopDeck = Array.isArray(raw.knownTopDeck);
  const hasTotalDraws =
    typeof raw.totalPlayerDeckDraws === 'number' &&
    Number.isInteger(raw.totalPlayerDeckDraws) &&
    raw.totalPlayerDeckDraws >= 0;
  const hasDreadIndices = Array.isArray(raw.dreadRisingDrawIndices);
  const hasActionsTaken =
    typeof raw.actionsTakenThisTurn === 'number' &&
    Number.isInteger(raw.actionsTakenThisTurn) &&
    raw.actionsTakenThisTurn >= 0;
  const hasBonusActions =
    typeof raw.bonusActionsThisTurn === 'number' &&
    Number.isInteger(raw.bonusActionsThisTurn) &&
    raw.bonusActionsThisTurn >= 0;

  const active = state.investigators[state.activePlayerIndex];
  const maxActions = active ? getInvestigatorMaxActions(active) : 4;
  let actionsTaken = hasActionsTaken
    ? raw.actionsTakenThisTurn!
    : state.turnPhase === 'actions'
      ? Math.max(0, maxActions - state.actionsRemaining)
      : 0;
  let bonusActions = hasBonusActions
    ? raw.bonusActionsThisTurn!
    : state.turnPhase === 'actions'
      ? Math.max(0, state.actionsRemaining - maxActions)
      : 0;

  // Keep manually-patched test states consistent when external code modifies
  // actionsRemaining or isInsane directly without updating actionsTakenThisTurn.
  let syncedBudget = false;
  if (state.turnPhase === 'actions' && active !== undefined) {
    const computed = Math.max(0, maxActions + bonusActions - actionsTaken);
    if (computed !== state.actionsRemaining) {
      syncedBudget = true;
      if (state.actionsRemaining <= maxActions + bonusActions) {
        actionsTaken = maxActions + bonusActions - state.actionsRemaining;
      } else {
        bonusActions = state.actionsRemaining + actionsTaken - maxActions;
      }
    }
  }

  if (
    hasKnownTopDeck &&
    hasTotalDraws &&
    hasDreadIndices &&
    hasActionsTaken &&
    hasBonusActions &&
    !syncedBudget
  ) {
    return state;
  }

  return {
    ...state,
    knownTopDeck: hasKnownTopDeck ? raw.knownTopDeck! : [],
    totalPlayerDeckDraws: hasTotalDraws ? raw.totalPlayerDeckDraws! : 0,
    dreadRisingDrawIndices: hasDreadIndices ? raw.dreadRisingDrawIndices! : [],
    actionsTakenThisTurn: actionsTaken,
    bonusActionsThisTurn: bonusActions,
  };
}

/**
 * Strictly validate and apply `action` to `state`, returning the new immutable
 * `GameState` and the exact ordered sequence of atomic `ResolutionEvent`s.
 * Throws loudly if `action` is illegal.
 */
export function applyAction(state: GameState, action: GameAction): EngineStepResult {
  const normalizedState = normalizeGameState(state);
  const err = validateAction(normalizedState, action);
  if (err !== null) {
    throw new Error(`Illegal action "${action.type}": ${err}`);
  }

  const events: ResolutionEvent[] = [];
  let cur = normalizedState;
  const active = getActiveInvestigator(cur);

  switch (action.type) {
    case 'walk': {
      const prevLoc = active.locationId;
      const before = createBoardSnapshot(cur);
      const route: LocationId[] =
        action.via !== undefined ? [prevLoc, action.via, action.to] : [prevLoc, action.to];
      cur = updateInvestigator(
        spendActions(cur, 1),
        active.id,
        (inv) => ({
          ...inv,
          locationId: action.to,
          defeatedCultistAtLocationThisTurn: null,
        }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'investigator_moved',
        severity: 'info',
        title: `${active.displayName} Walks to ${LOCATIONS[action.to].name}`,
        narrative:
          action.via !== undefined
            ? `${active.displayName} drives from ${LOCATIONS[prevLoc].name} via ${LOCATIONS[action.via].name} to ${LOCATIONS[action.to].name}.`
            : `${active.displayName} walks from ${LOCATIONS[prevLoc].name} to ${LOCATIONS[action.to].name}.`,
        actorId: active.id,
        affectedLocations: [prevLoc, action.to],
        affectedRoute: route,
        affectedInvestigators: [active.id],
      });
      cur = applyMovementArrivalRolls(cur, active.id, action.to, action.to !== prevLoc);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'take_bus': {
      const prevLoc = active.locationId;
      const card = active.hand.find((c) => c.uid === action.discardCardUid)!;
      const before = createBoardSnapshot(cur);
      cur = updateInvestigator(
        {
          ...spendActions(cur, 1),
          playerDiscard: [...cur.playerDiscard, card],
        },
        active.id,
        (inv) => ({
          ...inv,
          locationId: action.to,
          hand: inv.hand.filter((c) => c.uid !== card.uid),
          defeatedCultistAtLocationThisTurn: null,
        }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'investigator_moved',
        severity: 'info',
        title: `${active.displayName} Rides Bus to ${LOCATIONS[action.to].name}`,
        narrative: `${active.displayName} discards ${formatCardLabel(card)} at ${LOCATIONS[prevLoc].name} to travel to ${LOCATIONS[action.to].name}.`,
        actorId: active.id,
        affectedLocations: [prevLoc, action.to],
        affectedRoute: [prevLoc, action.to],
        affectedInvestigators: [active.id],
      });
      cur = applyMovementArrivalRolls(cur, active.id, action.to, true);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'correspondent_bus_hop': {
      const prevLoc = active.locationId;
      const before = createBoardSnapshot(cur);
      cur = updateInvestigator(
        spendActions(cur, 1),
        active.id,
        (inv) => ({
          ...inv,
          locationId: action.to,
          defeatedCultistAtLocationThisTurn: null,
        }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'investigator_moved',
        severity: 'info',
        title: `${active.displayName} Hops Bus Stop to ${LOCATIONS[action.to].name}`,
        narrative: `${active.displayName} travels directly from ${LOCATIONS[prevLoc].name} to ${LOCATIONS[action.to].name} without discarding a Clue.`,
        actorId: active.id,
        affectedLocations: [prevLoc, action.to],
        affectedRoute: [prevLoc, action.to],
        affectedInvestigators: [active.id],
      });
      cur = applyMovementArrivalRolls(cur, active.id, action.to, true);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'use_gate': {
      const prevLoc = active.locationId;
      const before = createBoardSnapshot(cur);
      cur = updateInvestigator(
        spendActions(cur, 1),
        active.id,
        (inv) => ({
          ...inv,
          locationId: action.to,
          defeatedCultistAtLocationThisTurn: null,
        }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'investigator_moved',
        severity: 'warning',
        title: `${active.displayName} Traverses Gate to ${LOCATIONS[action.to].name}`,
        narrative: `${active.displayName} steps through the open threshold from ${LOCATIONS[prevLoc].name} to ${LOCATIONS[action.to].name}.`,
        actorId: active.id,
        affectedLocations: [prevLoc, action.to],
        affectedRoute: [prevLoc, action.to],
        affectedInvestigators: [active.id],
      });
      // Gate Sanity roll first, then Shoggoth entry roll if destination has a Shoggoth, then Insane Harpooner check
      cur = applyMovementArrivalRolls(cur, active.id, action.to, true, 'use_gate');
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'defeat_cultist': {
      const locId = active.locationId;
      const present = cur.locations[locId].cultists;
      const removed = getDefeatCultistRemovalCount(active, present);
      const before = createBoardSnapshot(cur);
      cur = updateLocation(
        {
          ...spendActions(cur, 1),
          cultistSupply: cur.cultistSupply + removed,
        },
        locId,
        { cultists: present - removed },
      );
      cur = updateInvestigator(cur, active.id, (inv) => ({
        ...inv,
        defeatedCultistAtLocationThisTurn: locId,
      }));
      cur = recordEvent(before, cur, events, {
        kind: 'cultist_defeated',
        severity: 'info',
        title: `${active.displayName} Defeats ${String(removed)} Cultist${removed === 1 ? '' : 's'}`,
        narrative: `${active.displayName} removes ${String(removed)} Cultist${removed === 1 ? '' : 's'} at ${LOCATIONS[locId].name}.`,
        actorId: active.id,
        affectedLocations: [locId],
        affectedTowns: [LOCATIONS[locId].town],
        affectedInvestigators: [active.id],
      });
      return { state: cur, events };
    }

    case 'defeat_shoggoth': {
      const locId = active.locationId;
      const cost = getDefeatShoggothActionCost(active);
      const usedSlayerDiscount =
        active.id === 'slayer' && !active.isInsane && !active.usedSlayerDiscountThisTurn;
      const before = createBoardSnapshot(cur);
      cur = updateLocation(
        {
          ...spendActions(cur, cost),
          shoggothSupply: cur.shoggothSupply + 1,
        },
        locId,
        { shoggoths: cur.locations[locId].shoggoths - 1 },
      );
      if (usedSlayerDiscount) {
        cur = updateInvestigator(cur, active.id, (inv) => ({
          ...inv,
          usedSlayerDiscountThisTurn: true,
        }));
      }
      cur = recordEvent(before, cur, events, {
        kind: 'shoggoth_defeated',
        severity: 'triumph',
        title: `${active.displayName} Banishes Shoggoth!`,
        narrative: `${active.displayName} spends ${String(cost)} action${cost === 1 ? '' : 's'} to defeat a Shoggoth at ${LOCATIONS[locId].name}.`,
        actorId: active.id,
        affectedLocations: [locId],
        affectedTowns: [LOCATIONS[locId].town],
        affectedInvestigators: [active.id],
      });

      if (cur.relicReserve.length > 0) {
        const gained = cur.relicReserve[0]!;
        const beforeRelic = createBoardSnapshot(cur);
        cur = updateInvestigator(
          { ...cur, relicReserve: cur.relicReserve.slice(1) },
          active.id,
          (inv) => ({ ...inv, hand: [...inv.hand, gained] }),
        );
        cur = recordEvent(beforeRelic, cur, events, {
          kind: 'relic_gained',
          severity: 'triumph',
          title: `Relic Recovered: ${RELICS[gained.relicId].name}`,
          narrative: `${active.displayName} claims ${RELICS[gained.relicId].name} from the Relic Reserve.`,
          actorId: active.id,
          affectedLocations: [locId],
          affectedInvestigators: [active.id],
          affectedRelic: gained.relicId,
          cardRevealed: {
            deck: 'relic',
            label: RELICS[gained.relicId].name,
            relicId: gained.relicId,
          },
        });
        cur = pushCheckHandLimit(cur, active.id);
        cur = drainContinuations(cur, events);
      }

      return { state: cur, events };
    }

    case 'give_clue': {
      const target = getInvestigator(cur, action.toInvestigatorId);
      const card = active.hand.find((c) => c.uid === action.cardUid)!;
      const cost =
        (active.id === 'investigator' && active.isInsane) ||
        (target.id === 'investigator' && target.isInsane)
          ? 2
          : 1;
      const before = createBoardSnapshot(cur);
      cur = spendActions(cur, cost);
      cur = updateInvestigator(cur, active.id, (inv) => ({
        ...inv,
        hand: inv.hand.filter((c) => c.uid !== card.uid),
      }));
      cur = updateInvestigator(cur, target.id, (inv) => ({
        ...inv,
        hand: [...inv.hand, card],
      }));
      cur = recordEvent(before, cur, events, {
        kind: 'card_traded',
        severity: 'info',
        title: `${active.displayName} Gives ${formatCardLabel(card)}`,
        narrative: `${active.displayName} gives ${formatCardLabel(card)} to ${target.displayName} at ${LOCATIONS[active.locationId].name}.`,
        actorId: active.id,
        affectedLocations: [active.locationId],
        affectedInvestigators: [active.id, target.id],
      });
      cur = pushCheckHandLimit(cur, target.id);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'take_clue': {
      const source = getInvestigator(cur, action.fromInvestigatorId);
      const card = source.hand.find((c) => c.uid === action.cardUid)!;
      const cost =
        (active.id === 'investigator' && active.isInsane) ||
        (source.id === 'investigator' && source.isInsane)
          ? 2
          : 1;
      const before = createBoardSnapshot(cur);
      cur = spendActions(cur, cost);
      cur = updateInvestigator(cur, source.id, (inv) => ({
        ...inv,
        hand: inv.hand.filter((c) => c.uid !== card.uid),
      }));
      cur = updateInvestigator(cur, active.id, (inv) => ({
        ...inv,
        hand: [...inv.hand, card],
      }));
      cur = recordEvent(before, cur, events, {
        kind: 'card_traded',
        severity: 'info',
        title: `${active.displayName} Takes ${formatCardLabel(card)}`,
        narrative: `${active.displayName} takes ${formatCardLabel(card)} from ${source.displayName} at ${LOCATIONS[active.locationId].name}.`,
        actorId: active.id,
        affectedLocations: [active.locationId],
        affectedInvestigators: [source.id, active.id],
      });
      cur = pushCheckHandLimit(cur, active.id);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'give_relic': {
      const actor = getInvestigator(cur, action.actorId);
      const target = getInvestigator(cur, action.toInvestigatorId);
      const card = actor.hand.find((c) => c.uid === action.cardUid) as RelicCard;
      const isFree = canFreeTradeRelic(actor);
      const before = createBoardSnapshot(cur);
      if (!isFree) {
        cur = spendActions(cur, 1);
      }
      cur = updateInvestigator(cur, actor.id, (inv) => ({
        ...inv,
        hand: inv.hand.filter((c) => c.uid !== card.uid),
      }));
      cur = updateInvestigator(cur, target.id, (inv) => ({
        ...inv,
        hand: [...inv.hand, card],
      }));
      cur = recordEvent(before, cur, events, {
        kind: 'card_traded',
        severity: 'info',
        title: `${actor.displayName} Gives ${RELICS[card.relicId].name}`,
        narrative: `${actor.displayName} transfers ${RELICS[card.relicId].name} to ${target.displayName}${isFree ? ' (free Illusionist ability)' : ''}.`,
        actorId: actor.id,
        affectedLocations: [actor.locationId],
        affectedInvestigators: [actor.id, target.id],
        affectedRelic: card.relicId,
      });
      cur = pushCheckHandLimit(cur, target.id);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'take_relic': {
      const actor = getInvestigator(cur, action.actorId);
      const giver = getInvestigator(cur, action.fromInvestigatorId);
      const card = giver.hand.find((c) => c.uid === action.cardUid) as RelicCard;
      const isFree = canFreeTradeRelic(actor);
      const before = createBoardSnapshot(cur);
      if (!isFree) {
        cur = spendActions(cur, 1);
      }
      cur = updateInvestigator(cur, giver.id, (inv) => ({
        ...inv,
        hand: inv.hand.filter((c) => c.uid !== card.uid),
      }));
      cur = updateInvestigator(cur, actor.id, (inv) => ({
        ...inv,
        hand: [...inv.hand, card],
      }));
      cur = recordEvent(before, cur, events, {
        kind: 'card_traded',
        severity: 'info',
        title: `${actor.displayName} Takes ${RELICS[card.relicId].name}`,
        narrative: `${actor.displayName} takes ${RELICS[card.relicId].name} from ${giver.displayName}${isFree ? ' (free Illusionist ability)' : ''}.`,
        actorId: actor.id,
        affectedLocations: [actor.locationId],
        affectedInvestigators: [giver.id, actor.id],
        affectedRelic: card.relicId,
      });
      cur = pushCheckHandLimit(cur, actor.id);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'seal_gate': {
      const gateLoc = active.locationId;
      const town = LOCATIONS[gateLoc].town;
      const discardSet = new Set(action.discardCardUids);
      const discardedCards = active.hand.filter((c) => discardSet.has(c.uid));
      const beforeSeal = createBoardSnapshot(cur);

      cur = updateInvestigator(
        {
          ...spendActions(cur, 1),
          playerDiscard: [...cur.playerDiscard, ...discardedCards],
          gates: {
            ...cur.gates,
            [town]: { ...cur.gates[town], sealed: true },
          },
          activeRelicEffects: {
            ...cur.activeRelicEffects,
            nextGateSealCostReduction: 0,
          },
        },
        active.id,
        (inv) => ({
          ...inv,
          hand: inv.hand.filter((c) => !discardSet.has(c.uid)),
        }),
      );

      cur = recordEvent(beforeSeal, cur, events, {
        kind: 'gate_sealed',
        severity: 'triumph',
        title: `${TOWNS[town].name} Gate Sealed!`,
        narrative: `${active.displayName} seals the threshold at ${LOCATIONS[gateLoc].name} using ${String(discardedCards.length)} Clue cards!`,
        actorId: active.id,
        affectedLocations: [gateLoc],
        affectedTowns: [town],
        affectedInvestigators: [active.id],
      });

      // Immediate victory if all 4 Gates are now sealed
      if (TOWN_IDS.every((t) => cur.gates[t].sealed)) {
        const beforeWin = createBoardSnapshot(cur);
        cur = {
          ...cur,
          turnPhase: 'game_over',
          outcome: { status: 'won', turnNumber: cur.turnNumber },
          pendingPromptQueue: [],
          continuationStack: [],
          summoningProgress: null,
        };
        cur = recordEvent(beforeWin, cur, events, {
          kind: 'game_won',
          severity: 'triumph',
          title: 'All Four Thresholds Sealed — Victory!',
          narrative: `The investigators seal all four Maine thresholds on Turn ${String(cur.turnNumber)}, holding back the Sleeper beneath the tides.`,
          actorId: active.id,
          affectedLocations: [...GATE_LOCATIONS],
          affectedTowns: [...TOWN_IDS],
          affectedInvestigators: cur.investigators.map((i) => i.id),
        });
        return { state: cur, events };
      }

      // Remove 1 Cultist from each location in the sealed town that has >= 1 Cultist
      const townLocs = getTownLocations(town);
      const clearedLocs = townLocs.filter((id) => cur.locations[id].cultists > 0);
      if (clearedLocs.length > 0) {
        const beforeClear = createBoardSnapshot(cur);
        let returned = 0;
        for (const locId of clearedLocs) {
          cur = updateLocation(cur, locId, {
            cultists: cur.locations[locId].cultists - 1,
          });
          returned += 1;
        }
        cur = { ...cur, cultistSupply: cur.cultistSupply + returned };
        cur = recordEvent(beforeClear, cur, events, {
          kind: 'cultist_defeated',
          severity: 'triumph',
          title: `Seal Cleanses ${TOWNS[town].name}`,
          narrative: `Sealing ${TOWNS[town].name}'s Gate banishes ${String(returned)} Cultist${returned === 1 ? '' : 's'} across the town.`,
          actorId: active.id,
          affectedLocations: clearedLocs,
          affectedTowns: [town],
        });
      }

      // Mandatory Insanity Cure if the sealing investigator is Insane
      if (active.isInsane) {
        cur = pushPromptFront(
          cur,
          {
            kind: 'insane_seal_sanctuary',
            investigatorId: active.id,
            choices: ['cedar_chapel', 'passamaquoddy_infirmary'],
          },
          events,
          `${active.displayName} Must Recover at a Sanctuary`,
          `Choose Cedar Chapel or Quoddy Infirmary to teleport to, cure Insanity, and immediately gain +1 action.`,
          ['cedar_chapel', 'passamaquoddy_infirmary'],
          [active.id],
        );
      }

      return { state: cur, events };
    }

    case 'esotericist_move_cultist': {
      const before = createBoardSnapshot(cur);
      const route: LocationId[] =
        action.via !== undefined ? [action.from, action.via, action.to] : [action.from, action.to];
      cur = spendActions(cur, 1);
      cur = updateLocation(cur, action.from, {
        cultists: cur.locations[action.from].cultists - 1,
      });
      cur = updateLocation(cur, action.to, {
        cultists: cur.locations[action.to].cultists + 1,
      });
      cur = recordEvent(before, cur, events, {
        kind: 'cultist_moved',
        severity: 'info',
        title: `Cultist Shifted to ${LOCATIONS[action.to].name}`,
        narrative: `${active.displayName} bends the lantern beam, moving 1 Cultist from ${LOCATIONS[action.from].name} to ${LOCATIONS[action.to].name}.`,
        actorId: active.id,
        affectedLocations: [action.from, action.to],
        affectedRoute: route,
        affectedInvestigators: [active.id],
      });
      return { state: cur, events };
    }

    case 'esotericist_move_shoggoth': {
      const before = createBoardSnapshot(cur);
      cur = spendActions(cur, 2);
      cur = updateLocation(cur, action.from, {
        shoggoths: cur.locations[action.from].shoggoths - 1,
      });
      cur = updateLocation(cur, action.to, {
        shoggoths: cur.locations[action.to].shoggoths + 1,
      });
      cur = recordEvent(before, cur, events, {
        kind: 'shoggoth_moved',
        severity: 'warning',
        title: `Shoggoth Shifted to ${LOCATIONS[action.to].name}`,
        narrative: `${active.displayName} spends 2 actions to lure a Shoggoth from ${LOCATIONS[action.from].name} to ${LOCATIONS[action.to].name}.`,
        actorId: active.id,
        affectedLocations: [action.from, action.to],
        affectedRoute: [action.from, action.to],
        affectedInvestigators: [active.id],
      });

      const occupants = getInvestigatorsAtLocation(cur, action.to);
      if (occupants.length > 0) {
        cur = pushContinuations(cur, {
          kind: 'sanity_rolls',
          rolls: occupants.map((inv) => ({
            investigatorId: inv.id,
            reason: 'shoggoth_entered_location',
          })),
        });
        cur = drainContinuations(cur, events);
      }
      return { state: cur, events };
    }

    case 'esotericist_insane_move_cultists': {
      // Apply net deltas atomically when a chain/swap touches a 3-Cultist space
      // so intermediate snapshots never temporarily exceed 3 Cultists.
      const before = createBoardSnapshot(cur);
      cur = spendActions(cur, 1);
      const deltas = new Map<LocationId, number>();
      for (const move of action.moves) {
        deltas.set(move.from, (deltas.get(move.from) ?? 0) - 1);
        deltas.set(move.to, (deltas.get(move.to) ?? 0) + 1);
      }
      for (const [locId, delta] of deltas.entries()) {
        if (delta !== 0) {
          cur = updateLocation(cur, locId, {
            cultists: cur.locations[locId].cultists + delta,
          });
        }
      }
      const affectedLocs = Array.from(
        new Set(action.moves.flatMap((m) => [m.from, m.to])),
      );
      const lastMove = action.moves[action.moves.length - 1]!;
      cur = recordEvent(before, cur, events, {
        kind: 'cultist_moved',
        severity: 'info',
        title:
          action.moves.length === 1
            ? `Cultist Shifted to ${LOCATIONS[lastMove.to].name}`
            : `2 Cultists Shifted`,
        narrative: action.moves
          .map(
            (m) =>
              `Insane ${active.displayName} shifts 1 Cultist from ${LOCATIONS[m.from].name} to ${LOCATIONS[m.to].name}.`,
          )
          .join(' '),
        actorId: active.id,
        affectedLocations: affectedLocs,
        affectedRoute: [action.moves[0]!.from, action.moves[0]!.to],
        affectedInvestigators: [active.id],
      });
      return { state: cur, events };
    }

    case 'correspondent_insane_recover_clue': {
      const card = cur.playerDiscard.find((c) => c.uid === action.cardUid)!;
      const before = createBoardSnapshot(cur);
      cur = updateInvestigator(
        {
          ...cur,
          playerDiscard: cur.playerDiscard.filter((c) => c.uid !== card.uid),
        },
        active.id,
        (inv) => ({
          ...inv,
          hand: [...inv.hand, card],
          usedInsaneCorrespondentFreeTakeThisTurn: true,
        }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'cards_drawn',
        severity: 'info',
        title: `${active.displayName} Reclaims ${formatCardLabel(card)}`,
        narrative: `Insane Gazette Correspondent freely recovers ${formatCardLabel(card)} from the Player discard pile.`,
        actorId: active.id,
        affectedLocations: [active.locationId],
        affectedInvestigators: [active.id],
      });
      cur = pushCheckHandLimit(cur, active.id);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'play_relic': {
      const actor = getInvestigator(cur, action.actorId);
      const relicCard = actor.hand.find((c) => c.uid === action.cardUid) as RelicCard;
      const relicDef = RELICS[relicCard.relicId];
      const topPrompt = cur.pendingPromptQueue[0];

      // Pop hand_limit_discard or insane_illusionist_must_play_relic if this Relic answers it
      if (
        topPrompt?.kind === 'hand_limit_discard' &&
        topPrompt.investigatorId === actor.id
      ) {
        cur = {
          ...cur,
          pendingPromptQueue: cur.pendingPromptQueue.slice(1),
        };
        cur = pushCheckHandLimit(cur, actor.id);
      } else if (
        topPrompt?.kind === 'insane_illusionist_must_play_relic' &&
        topPrompt.investigatorId === actor.id
      ) {
        cur = {
          ...cur,
          pendingPromptQueue: cur.pendingPromptQueue.slice(1),
        };
      }

      const beforePlay = createBoardSnapshot(cur);
      const grantsScrimshawActions =
        action.payload.relicId === 'scrimshaw_idol' &&
        cur.turnPhase === 'actions' &&
        action.payload.mode !== 'noop';
      const nextBonus = grantsScrimshawActions
        ? cur.bonusActionsThisTurn + 3
        : cur.bonusActionsThisTurn;
      cur = updateInvestigator(
        {
          ...cur,
          bonusActionsThisTurn: nextBonus,
          removedRelics: [...cur.removedRelics, relicCard.relicId],
        },
        actor.id,
        (inv) => ({
          ...inv,
          hand: inv.hand.filter((c) => c.uid !== relicCard.uid),
          playedRelicThisTurn:
            inv.id === active.id ? true : inv.playedRelicThisTurn,
        }),
      );
      if (grantsScrimshawActions) {
        cur = recomputeActiveActionsRemaining(cur);
      }
      cur = recordEvent(beforePlay, cur, events, {
        kind: 'relic_played',
        severity: 'info',
        title: `${actor.displayName} Plays ${relicDef.name}`,
        narrative: grantsScrimshawActions
          ? `${actor.displayName} invokes ${relicDef.name}: ${active.displayName} gains +3 actions this turn.`
          : `${actor.displayName} invokes ${relicDef.name} (removed from the game).`,
        actorId: actor.id,
        affectedLocations: [actor.locationId],
        affectedInvestigators: [actor.id],
        affectedRelic: relicCard.relicId,
      });

      const needsPostSanityRoll =
        relicDef.requiresSanityRoll && !isExemptFromRelicSanityRoll(actor);
      let deferPostSanityToFolioPrompt = false;

      // Apply the Relic's specific effect
      switch (action.payload.relicId) {
        case 'beacon_lamp': {
          if (action.payload.mode === 'cultists') {
            const before = createBoardSnapshot(cur);
            for (const targetLoc of action.payload.targets) {
              cur = updateLocation(cur, targetLoc, {
                cultists: cur.locations[targetLoc].cultists - 1,
              });
            }
            cur = {
              ...cur,
              cultistSupply: cur.cultistSupply + action.payload.targets.length,
            };
            cur = recordEvent(before, cur, events, {
              kind: 'cultist_defeated',
              severity: 'triumph',
              title: `Beacon Lamp Purges ${String(action.payload.targets.length)} Cultist${action.payload.targets.length === 1 ? '' : 's'}`,
              narrative: `${relicDef.name} burns away ${String(action.payload.targets.length)} Cultist${action.payload.targets.length === 1 ? '' : 's'}.`,
              actorId: actor.id,
              affectedLocations: [...new Set(action.payload.targets)],
              affectedRelic: 'beacon_lamp',
            });
          } else if (action.payload.mode === 'shoggoth') {
            const locId = action.payload.targetLocation;
            const before = createBoardSnapshot(cur);
            cur = updateLocation(
              { ...cur, shoggothSupply: cur.shoggothSupply + 1 },
              locId,
              { shoggoths: cur.locations[locId].shoggoths - 1 },
            );
            cur = recordEvent(before, cur, events, {
              kind: 'shoggoth_defeated',
              severity: 'triumph',
              title: `Beacon Lamp Banishes Shoggoth`,
              narrative: `${relicDef.name} destroys a Shoggoth at ${LOCATIONS[locId].name} (no Relic reward).`,
              actorId: actor.id,
              affectedLocations: [locId],
              affectedRelic: 'beacon_lamp',
            });
          }
          break;
        }

        case 'scrimshaw_idol': {
          // +3 actions already applied atomically during relic_played above
          break;
        }

        case 'granite_fetish': {
          cur = {
            ...cur,
            activeRelicEffects: {
              ...cur.activeRelicEffects,
              skipNextSummoningStep: true,
            },
          };
          break;
        }

        case 'bowdoin_folio': {
          const peekCount = Math.min(4, cur.playerDeck.length);
          if (peekCount >= 2) {
            deferPostSanityToFolioPrompt = true;
            const peekedCards = cur.playerDeck.slice(0, peekCount);
            cur = pushPromptFront(
              cur,
              {
                kind: 'bowdoin_folio_order',
                actorId: actor.id,
                peekedCards,
                requiresPostSanityRoll: needsPostSanityRoll,
              },
              events,
              'Bowdoin Folio: Reorder Top Player Cards',
              `Rearrange the top ${String(peekCount)} cards of the Player deck.`,
              [actor.locationId],
              [actor.id],
            );
          } else if (peekCount === 1) {
            cur = {
              ...cur,
              knownTopDeck: cur.playerDeck.slice(0, 1),
            };
          } else {
            cur = {
              ...cur,
              knownTopDeck: [],
            };
          }
          break;
        }

        case 'granite_ward_stone': {
          if (action.payload.town !== null) {
            const town = action.payload.town;
            const before = createBoardSnapshot(cur);
            cur = {
              ...cur,
              gates: {
                ...cur.gates,
                [town]: { ...cur.gates[town], warded: true },
              },
            };
            cur = recordEvent(before, cur, events, {
              kind: 'gate_sealed',
              severity: 'triumph',
              title: `${TOWNS[town].name} Warded by Granite Ward Stone`,
              narrative: `No new Cultist or Shoggoth may ever be placed in ${TOWNS[town].name}.`,
              actorId: actor.id,
              affectedLocations: [TOWNS[town].gateLocationId],
              affectedTowns: [town],
              affectedRelic: 'granite_ward_stone',
            });
          }
          break;
        }

        case 'mariners_sandglass': {
          const targetCardUid = action.payload.cardUid;
          if (targetCardUid !== null) {
            const recovered = cur.playerDiscard.find(
              (c) => c.uid === targetCardUid,
            )!;
            const before = createBoardSnapshot(cur);
            cur = updateInvestigator(
              {
                ...cur,
                playerDiscard: cur.playerDiscard.filter((c) => c.uid !== recovered.uid),
              },
              active.id,
              (inv) => ({ ...inv, hand: [...inv.hand, recovered] }),
            );
            cur = recordEvent(before, cur, events, {
              kind: 'cards_drawn',
              severity: 'info',
              title: `${active.displayName} Recovers ${formatCardLabel(recovered)}`,
              narrative: `${relicDef.name} restores ${formatCardLabel(recovered)} from the discard pile to ${active.displayName}.`,
              actorId: actor.id,
              affectedLocations: [active.locationId],
              affectedInvestigators: [active.id],
              affectedRelic: 'mariners_sandglass',
            });
            // Check active investigator's hand limit AFTER the Relic's Sanity roll completes
            cur = pushCheckHandLimit(cur, active.id);
          }
          break;
        }

        case 'fresnel_lens': {
          cur = {
            ...cur,
            activeRelicEffects: {
              ...cur.activeRelicEffects,
              nextGateSealCostReduction:
                cur.activeRelicEffects.nextGateSealCostReduction + 1,
            },
          };
          break;
        }

        case 'sigil_of_leng': {
          if (action.payload.targetOldOneId !== null) {
            const targetId = action.payload.targetOldOneId;
            const before = createBoardSnapshot(cur);
            const returnAzathoth = targetId === 'azathoth' ? cur.azathothRemovedCultists : 0;
            cur = {
              ...cur,
              oldOneTrack: cur.oldOneTrack.map((slot) =>
                slot.oldOneId === targetId ? { ...slot, canceledBySigil: true } : slot,
              ),
              cultistSupply: cur.cultistSupply + returnAzathoth,
              azathothRemovedCultists:
                targetId === 'azathoth' ? 0 : cur.azathothRemovedCultists,
            };
            cur = recordEvent(before, cur, events, {
              kind: 'old_one_canceled',
              severity: 'triumph',
              title: `${OLD_ONES[targetId].name} Canceled by Sigil of Leng`,
              narrative: `${OLD_ONES[targetId].name}'s permanent effect is negated for the rest of the game${returnAzathoth > 0 ? ` (${String(returnAzathoth)} Cultists returned to supply)` : ''}.`,
              actorId: actor.id,
              affectedLocations: [],
              affectedOldOne: targetId,
              affectedRelic: 'sigil_of_leng',
            });
          }
          break;
        }

        case 'silver_harbor_key': {
          const prevLoc = active.locationId;
          const dest = action.payload.to;
          const before = createBoardSnapshot(cur);
          cur = updateInvestigator(cur, active.id, (inv) => ({
            ...inv,
            locationId: dest,
            defeatedCultistAtLocationThisTurn:
              dest !== prevLoc ? null : inv.defeatedCultistAtLocationThisTurn,
          }));
          cur = recordEvent(before, cur, events, {
            kind: 'investigator_moved',
            severity: 'info',
            title: `${active.displayName} Teleports to ${LOCATIONS[dest].name}`,
            narrative: `${relicDef.name} whisks ${active.displayName} from ${LOCATIONS[prevLoc].name} to ${LOCATIONS[dest].name}.`,
            actorId: actor.id,
            affectedLocations: [prevLoc, dest],
            affectedRoute: [prevLoc, dest],
            affectedInvestigators: [active.id],
            affectedRelic: 'silver_harbor_key',
          });

          // Post-Relic Sanity roll goes UNDER the arrival Shoggoth roll so arrival triggers first
          if (needsPostSanityRoll) {
            cur = pushContinuations(cur, {
              kind: 'sanity_rolls',
              rolls: [{ investigatorId: actor.id, reason: 'relic_play' }],
            });
          }
          if (dest !== prevLoc) {
            cur = applyMovementArrivalRolls(cur, active.id, dest, true);
          }
          cur = drainContinuations(cur, events);
          return { state: cur, events };
        }

        case 'fog_bell_chime': {
          const targets =
            action.payload.mode === 'all_plus_one'
              ? cur.investigators.map((i) => i.id)
              : [action.payload.targetInvestigatorId];
          for (const targetId of targets) {
            const targetInv = getInvestigator(cur, targetId);
            const newSanity =
              action.payload.mode === 'all_plus_one'
                ? Math.min(targetInv.maxSanity, targetInv.sanity + 1)
                : targetInv.maxSanity;
            if (newSanity === targetInv.sanity && !targetInv.isInsane) {
              continue;
            }
            const wasInsane = targetInv.isInsane;
            const beforeHeal = createBoardSnapshot(cur);
            cur = updateInvestigator(cur, targetId, (inv) => ({
              ...inv,
              sanity: newSanity,
              isInsane: false,
            }));
            const prevRem = cur.actionsRemaining;
            if (wasInsane && targetId === active.id && cur.turnPhase === 'actions') {
              cur = recomputeActiveActionsRemaining(cur);
            }
            const gainedAction = cur.actionsRemaining > prevRem;
            cur = recordEvent(beforeHeal, cur, events, {
              kind: wasInsane ? 'investigator_cured' : 'sanity_changed',
              severity: 'triumph',
              title: wasInsane
                ? `${targetInv.displayName} Cured of Insanity!`
                : `${targetInv.displayName} Restores Sanity`,
              narrative: wasInsane
                ? `${relicDef.name} restores ${targetInv.displayName} to Sanity (${String(newSanity)}/${String(targetInv.maxSanity)})${gainedAction ? ' and grants +1 action!' : '.'}`
                : `${targetInv.displayName} recovers Sanity (${String(targetInv.sanity)} → ${String(newSanity)}).`,
              actorId: actor.id,
              affectedLocations: [targetInv.locationId],
              affectedInvestigators: [targetId],
              affectedRelic: 'fog_bell_chime',
            });
          }
          break;
        }

        case 'caulked_iron_box': {
          cur = {
            ...cur,
            activeRelicEffects: {
              ...cur.activeRelicEffects,
              strongboxImmunity: {
                ownerId: actor.id,
                playedDuringOwnerTurn: actor.id === active.id,
                ownerTurnsEndedSincePlay: 0,
              },
            },
          };
          break;
        }

        case 'binnacle_mirror': {
          if (!('mode' in action.payload)) {
            const { myClueUid, otherInvestigatorId, theirClueUid } = action.payload;
            const updatedActor = getInvestigator(cur, actor.id);
            const other = getInvestigator(cur, otherInvestigatorId);
            const myClue = updatedActor.hand.find((c) => c.uid === myClueUid)!;
            const theirClue = other.hand.find((c) => c.uid === theirClueUid)!;
            const before = createBoardSnapshot(cur);
            cur = updateInvestigator(cur, actor.id, (inv) => ({
              ...inv,
              hand: [...inv.hand.filter((c) => c.uid !== myClueUid), theirClue],
            }));
            cur = updateInvestigator(cur, other.id, (inv) => ({
              ...inv,
              hand: [...inv.hand.filter((c) => c.uid !== theirClueUid), myClue],
            }));
            cur = recordEvent(before, cur, events, {
              kind: 'card_traded',
              severity: 'info',
              title: `Binnacle Mirror Swaps Clues`,
              narrative: `${actor.displayName} swaps ${formatCardLabel(myClue)} with ${other.displayName}'s ${formatCardLabel(theirClue)}.`,
              actorId: actor.id,
              affectedLocations: [actor.locationId, other.locationId],
              affectedInvestigators: [actor.id, other.id],
              affectedRelic: 'binnacle_mirror',
            });
          }
          break;
        }
      }

      if (needsPostSanityRoll && !deferPostSanityToFolioPrompt) {
        cur = pushContinuations(cur, {
          kind: 'sanity_rolls',
          rolls: [{ investigatorId: actor.id, reason: 'relic_play' }],
        });
      }

      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'end_actions': {
      cur = { ...cur, turnPhase: 'draw', actionsRemaining: 0 };
      return { state: cur, events };
    }

    case 'advance_draw': {
      if (cur.playerDeck.length < 2) {
        cur = triggerDefeat(
          cur,
          'player_deck_exhausted',
          'Player Deck Exhausted',
          `Only ${String(cur.playerDeck.length)} card${cur.playerDeck.length === 1 ? '' : 's'} remain in the Player deck; the investigators run out of time.`,
          events,
        );
        return { state: cur, events };
      }

      const drawn = cur.playerDeck.slice(0, 2);
      const keptCards = drawn.filter((c): c is HandCard => c.kind !== 'dread_rising');
      const dreadCount = drawn.length - keptCards.length;

      let nextTotalDraws = cur.totalPlayerDeckDraws;
      const nextDreadIndices = [...cur.dreadRisingDrawIndices];
      for (const card of drawn) {
        nextTotalDraws += 1;
        if (card.kind === 'dread_rising') {
          nextDreadIndices.push(nextTotalDraws);
        }
      }
      const nextKnownTopDeck = cur.knownTopDeck.slice(drawn.length);

      const beforeDraw = createBoardSnapshot(cur);
      cur = updateInvestigator(
        {
          ...cur,
          playerDeck: cur.playerDeck.slice(2),
          knownTopDeck: nextKnownTopDeck,
          totalPlayerDeckDraws: nextTotalDraws,
          dreadRisingDrawIndices: nextDreadIndices,
          removedDreadRisingCount: cur.removedDreadRisingCount + dreadCount,
        },
        active.id,
        (inv) => ({ ...inv, hand: [...inv.hand, ...keptCards] }),
      );
      cur = recordEvent(beforeDraw, cur, events, {
        kind: 'cards_drawn',
        severity: dreadCount > 0 ? 'danger' : 'info',
        title: `${active.displayName} Draws 2 Player Cards`,
        narrative: `${active.displayName} draws: ${drawn.map(formatCardLabel).join(' & ')}.`,
        actorId: active.id,
        affectedLocations: [active.locationId],
        affectedInvestigators: [active.id],
        cardRevealed: {
          deck: 'player',
          label: drawn.map(formatCardLabel).join(' & '),
          isDreadRising: dreadCount > 0,
        },
      });

      // Schedule post-draw finalization (Hand Limit + transition to Summoning) underneath any Dread Rising steps
      cur = pushContinuations(cur, { kind: 'post_draw_finalize', actorId: active.id });

      if (dreadCount > 0) {
        const beforeDread = createBoardSnapshot(cur);
        cur = recordEvent(beforeDread, cur, events, {
          kind: 'dread_rising_triggered',
          severity: 'danger',
          title: 'Dread Rising!',
          narrative: `Dread Rising strikes (${String(dreadCount)} card${dreadCount === 1 ? '' : 's'} drawn): Fight the Madness, Awakening, A Shoggoth Appears, Cultists Regroup!`,
          actorId: active.id,
          affectedLocations: [active.locationId],
          affectedInvestigators: [active.id],
          cardRevealed: { deck: 'player', label: 'Dread Rising', isDreadRising: true },
        });
        cur = pushContinuations(
          cur,
          {
            kind: 'sanity_rolls',
            rolls: [{ investigatorId: active.id, reason: 'dread_rising' }],
          },
          {
            kind: 'dread_rising_step',
            nextStep: 2,
            remainingDreadRisingAfterThis: dreadCount - 1,
            activeActorId: active.id,
          },
        );
      }

      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'continue_after_dread_rising': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'between_dread_rising') {
        throw new Error('Expected between_dread_rising prompt.');
      }
      cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };

      const beforeDread = createBoardSnapshot(cur);
      cur = recordEvent(beforeDread, cur, events, {
        kind: 'dread_rising_triggered',
        severity: 'danger',
        title: 'Second Dread Rising Card Triggers!',
        narrative: 'Resolving the next Dread Rising card: Fight the Madness, Awakening, A Shoggoth Appears, Cultists Regroup!',
        actorId: active.id,
        affectedLocations: [active.locationId],
        affectedInvestigators: [active.id],
        cardRevealed: { deck: 'player', label: 'Dread Rising', isDreadRising: true },
      });

      cur = pushContinuations(
        cur,
        {
          kind: 'sanity_rolls',
          rolls: [{ investigatorId: active.id, reason: 'dread_rising' }],
        },
        {
          kind: 'dread_rising_step',
          nextStep: 2,
          remainingDreadRisingAfterThis: prompt.remainingDreadRisingCount - 1,
          activeActorId: active.id,
        },
      );

      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'advance_summon': {
      const topPrompt = cur.pendingPromptQueue[0];
      if (
        topPrompt?.kind === 'between_summoning_cards' ||
        topPrompt?.kind === 'post_summoning_window'
      ) {
        cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };
        cur = drainContinuations(cur, events);
        return { state: cur, events };
      }

      if (cur.activeRelicEffects.skipNextSummoningStep) {
        const beforeSkip = createBoardSnapshot(cur);
        cur = {
          ...cur,
          activeRelicEffects: {
            ...cur.activeRelicEffects,
            skipNextSummoningStep: false,
          },
        };
        cur = recordEvent(beforeSkip, cur, events, {
          kind: 'summoning_step_skipped',
          severity: 'triumph',
          title: 'Summoning Phase Skipped',
          narrative: 'Granite Sea-Fetish stills the tide: 0 Summoning cards are drawn this turn.',
          actorId: active.id,
          affectedLocations: [],
          affectedRelic: 'granite_fetish',
        });
        cur = pushContinuations(cur, { kind: 'finish_turn' });
        cur = drainContinuations(cur, events);
        return { state: cur, events };
      }

      const lockedRate = getCurrentSummoningRate(cur);
      cur = {
        ...cur,
        summoningProgress: {
          lockedRate,
          cardsRemainingToDraw: lockedRate,
          revealedThisStep: [],
          pendingShoggothMoves: 0,
          awaitingCardWindow: false,
        },
      };
      cur = pushContinuations(
        cur,
        { kind: 'resume_summoning_step' },
        { kind: 'finish_turn' },
      );
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_hand_limit_discard': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'hand_limit_discard') {
        throw new Error('Expected hand_limit_discard prompt.');
      }
      const inv = getInvestigator(cur, action.investigatorId);
      const card = inv.hand.find((c) => c.uid === action.cardUid)!;
      const before = createBoardSnapshot(cur);

      cur = updateInvestigator(
        {
          ...cur,
          pendingPromptQueue: cur.pendingPromptQueue.slice(1),
          playerDiscard: [...cur.playerDiscard, card],
        },
        inv.id,
        (i) => ({ ...i, hand: i.hand.filter((c) => c.uid !== card.uid) }),
      );
      cur = recordEvent(before, cur, events, {
        kind: 'card_discarded',
        severity: 'info',
        title: `${inv.displayName} Discards ${formatCardLabel(card)}`,
        narrative: `${inv.displayName} discards ${formatCardLabel(card)} for Hand Limit.`,
        actorId: inv.id,
        affectedLocations: [inv.locationId],
        affectedInvestigators: [inv.id],
      });

      const updatedInv = getInvestigator(cur, inv.id);
      if (updatedInv.hand.length > prompt.mustReduceTo) {
        cur = {
          ...cur,
          pendingPromptQueue: [
            {
              kind: 'hand_limit_discard',
              investigatorId: inv.id,
              mustReduceTo: prompt.mustReduceTo,
            },
            ...cur.pendingPromptQueue,
          ],
        };
      }

      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_shoggoth_tie_break': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'shoggoth_tie_break') {
        throw new Error('Expected shoggoth_tie_break prompt.');
      }
      const from = prompt.shoggothFrom;
      const dest = action.chosenNextLocation;
      const before = createBoardSnapshot(cur);

      cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };
      cur = updateLocation(cur, from, { shoggoths: cur.locations[from].shoggoths - 1 });
      cur = updateLocation(cur, dest, { shoggoths: cur.locations[dest].shoggoths + 1 });
      if (prompt.resumeContext === 'hastur_effect') {
        cur = syncOuterShoggothWaves(cur, from, dest);
      }
      cur = recordEvent(before, cur, events, {
        kind: 'shoggoth_moved',
        severity: 'warning',
        title: `Shoggoth Advances to ${LOCATIONS[dest].name}`,
        narrative: `Active investigator guides tie-break: Shoggoth moves from ${LOCATIONS[from].name} to ${LOCATIONS[dest].name}.`,
        actorId: active.id,
        affectedLocations: [from, dest],
        affectedRoute: [from, dest],
        affectedTowns: [LOCATIONS[dest].town],
      });

      const frames: ResolutionContinuation[] = [];
      const occupants = getInvestigatorsAtLocation(cur, dest);
      if (occupants.length > 0) {
        frames.push({
          kind: 'sanity_rolls',
          rolls: occupants.map((inv) => ({
            investigatorId: inv.id,
            reason: 'shoggoth_entered_location',
          })),
        });
      }
      if (prompt.remainingShoggothsToMove.length > 0) {
        frames.push({
          kind: 'shoggoth_move_wave',
          remainingShoggothLocations: prompt.remainingShoggothsToMove,
          context: prompt.resumeContext,
        });
      }
      cur = pushContinuations(cur, ...frames);
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_insane_sanctuary': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'insane_seal_sanctuary') {
        throw new Error('Expected insane_seal_sanctuary prompt.');
      }
      const inv = getInvestigator(cur, action.investigatorId);
      const prevLoc = inv.locationId;
      const before = createBoardSnapshot(cur);

      cur = updateInvestigator(
        {
          ...cur,
          pendingPromptQueue: cur.pendingPromptQueue.slice(1),
        },
        inv.id,
        (i) => ({
          ...i,
          locationId: action.sanctuary,
          sanity: i.maxSanity,
          isInsane: false,
          defeatedCultistAtLocationThisTurn: null,
        }),
      );
      if (inv.id === active.id && cur.turnPhase === 'actions') {
        cur = recomputeActiveActionsRemaining(cur);
      }
      cur = recordEvent(before, cur, events, {
        kind: 'investigator_cured',
        severity: 'triumph',
        title: `${inv.displayName} Cured at ${LOCATIONS[action.sanctuary].name}!`,
        narrative: `${inv.displayName} teleports from ${LOCATIONS[prevLoc].name} to ${LOCATIONS[action.sanctuary].name}, restores full Sanity (4/4), and gains +1 action!`,
        actorId: inv.id,
        affectedLocations: [prevLoc, action.sanctuary],
        affectedRoute: [prevLoc, action.sanctuary],
        affectedInvestigators: [inv.id],
      });

      if (prevLoc !== action.sanctuary) {
        cur = pushContinuations(cur, {
          kind: 'post_sanctuary_arrival',
          investigatorId: inv.id,
          sanctuary: action.sanctuary,
        });
      }
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_atlach_nacha': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'atlach_nacha_choice') {
        throw new Error('Expected atlach_nacha_choice prompt.');
      }
      const restIds = prompt.pendingInvestigatorIds.slice(1);
      cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };

      // Push remaining Atlach-Nacha investigators onto continuationStack BELOW any inner
      // Old One (e.g. Hastur + shoggoth_tie_break) or hand-limit frames so inner effects
      // finish completely before the next investigator chooses (Rulebook p. 8).
      if (restIds.length > 0) {
        cur = pushContinuations(cur, {
          kind: 'resume_atlach_nacha',
          pendingInvestigatorIds: restIds,
        });
      }

      if (action.choice === 'lose_sanity') {
        cur = applySanityLoss(cur, action.investigatorId, 1, 'Atlach-Nacha', events);
        cur = drainContinuations(cur, events);
        return { state: cur, events };
      }

      const inv = getInvestigator(cur, action.investigatorId);
      const forcedCultist = !canChooseLoseSanityForAtlachNacha(inv);
      cur = pushContinuations(cur, {
        kind: 'place_cultists',
        locationId: inv.locationId,
        countRemaining: 1,
        source: `Atlach-Nacha (${inv.displayName}${forcedCultist ? ', forced' : ''})`,
      });
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_shudde_mell': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'shudde_mell_loss') {
        throw new Error('Expected shudde_mell_loss prompt.');
      }
      cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };

      for (const inv of cur.investigators) {
        const loss = action.allocations[inv.id] ?? 0;
        if (loss > 0 && cur.outcome.status === 'ongoing') {
          cur = applySanityLoss(cur, inv.id, loss, "Shudde M'ell", events);
        }
      }
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_tsathoggua': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'tsathoggua_discard') {
        throw new Error('Expected tsathoggua_discard prompt.');
      }
      cur = { ...cur, pendingPromptQueue: cur.pendingPromptQueue.slice(1) };

      for (const item of action.discards) {
        const inv = getInvestigator(cur, item.investigatorId);
        const card = inv.hand.find((c) => c.uid === item.cardUid)!;
        const before = createBoardSnapshot(cur);
        cur = updateInvestigator(
          { ...cur, playerDiscard: [...cur.playerDiscard, card] },
          inv.id,
          (i) => ({ ...i, hand: i.hand.filter((c) => c.uid !== card.uid) }),
        );
        cur = recordEvent(before, cur, events, {
          kind: 'card_discarded',
          severity: 'warning',
          title: `${inv.displayName} Discards ${formatCardLabel(card)}`,
          narrative: `Tsathoggua claims ${formatCardLabel(card)} from ${inv.displayName}.`,
          actorId: inv.id,
          affectedLocations: [inv.locationId],
          affectedInvestigators: [inv.id],
          affectedOldOne: 'tsathoggua',
        });
      }
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }

    case 'resolve_folio_order': {
      const prompt = cur.pendingPromptQueue[0]!;
      if (prompt.kind !== 'bowdoin_folio_order') {
        throw new Error('Expected bowdoin_folio_order prompt.');
      }
      const cardByUid = new Map(prompt.peekedCards.map((c) => [c.uid, c]));
      const reordered = action.orderedCardUids.map((uid) => cardByUid.get(uid)!);
      const before = createBoardSnapshot(cur);
      cur = {
        ...cur,
        pendingPromptQueue: cur.pendingPromptQueue.slice(1),
        playerDeck: [...reordered, ...cur.playerDeck.slice(reordered.length)],
        knownTopDeck: reordered,
      };
      cur = recordEvent(before, cur, events, {
        kind: 'relic_played',
        severity: 'info',
        title: 'Bowdoin Folio Reordered Deck',
        narrative: `Top ${String(reordered.length)} cards of the Player deck rearranged.`,
        actorId: prompt.actorId,
        affectedLocations: [getInvestigator(cur, prompt.actorId).locationId],
        affectedInvestigators: [prompt.actorId],
        affectedRelic: 'bowdoin_folio',
      });

      if (prompt.requiresPostSanityRoll) {
        cur = pushContinuations(cur, {
          kind: 'sanity_rolls',
          rolls: [{ investigatorId: prompt.actorId, reason: 'relic_play' }],
        });
      }
      cur = drainContinuations(cur, events);
      return { state: cur, events };
    }
  }
}
