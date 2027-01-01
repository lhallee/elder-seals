/**
 * All 12 Maine Relic cards: timing windows, Yog-Sothoth & Insane Illusionist rules,
 * strict payload validation, and compact legal-payload enumeration.
 */

import {
  LOCATION_IDS,
  LOCATIONS,
  OLD_ONES,
  RELICS,
  TOWN_IDS,
  TOWNS,
} from './catalog';
import {
  getActiveInvestigator,
  getClueCardsInHand,
  getInvestigator,
  getRelicCardsInHand,
} from './investigators';
import { getCancelablePermanentOldOnes, isYogSothothActive } from './oldOnes';
import type {
  BlockedReasonCode,
  ClueCard,
  GameState,
  InvestigatorId,
  LocationId,
  RelicId,
  RelicPlayPayload,
} from './types';

export interface RelicTimingCheckAllowed {
  readonly allowed: true;
  readonly isForcedIllusionistNoopWindow: boolean;
}

export interface RelicTimingCheckBlocked {
  readonly allowed: false;
  readonly code: BlockedReasonCode;
  readonly title: string;
  readonly explanation: string;
  readonly ruleSource: string;
}

export type RelicTimingCheck = RelicTimingCheckAllowed | RelicTimingCheckBlocked;

export interface LegalRelicPayloadOption {
  readonly payload: RelicPlayPayload;
  readonly label: string;
  readonly summary: string;
}

/**
 * Check whether an Insane Antiquarian Illusionist may currently play a Relic
 * with a no-op payload when no valid targets exist ("even if its effect does nothing").
 */
export function isForcedNoopRelicAllowed(state: GameState, actorId: InvestigatorId): boolean {
  const topPrompt = state.pendingPromptQueue[0];
  if (
    topPrompt?.kind === 'insane_illusionist_must_play_relic' &&
    topPrompt.investigatorId === actorId
  ) {
    return true;
  }
  const active = getActiveInvestigator(state);
  return (
    actorId === active.id &&
    active.id === 'illusionist' &&
    active.isInsane &&
    !active.playedRelicThisTurn
  );
}

/**
 * Verify whether `actorId` is permitted to play `relicId` in the current game
 * phase / prompt state (before checking target payload validity).
 */
export function checkRelicTiming(
  state: GameState,
  actorId: InvestigatorId,
  relicId: RelicId,
): RelicTimingCheck {
  if (state.outcome.status !== 'ongoing') {
    return {
      allowed: false,
      code: 'game_over',
      title: 'Game Over',
      explanation: 'Relics cannot be played after the game has ended.',
      ruleSource: 'Game Outcome',
    };
  }

  const active = getActiveInvestigator(state);
  const relicDef = RELICS[relicId];
  const topPrompt = state.pendingPromptQueue[0];

  if (topPrompt !== undefined) {
    if (topPrompt.kind === 'insane_illusionist_must_play_relic') {
      if (actorId !== topPrompt.investigatorId) {
        return {
          allowed: false,
          code: 'pending_interaction_required',
          title: 'Insane Illusionist Must Play a Relic',
          explanation:
            'The Insane Antiquarian Illusionist must play a Relic before the turn ends.',
          ruleSource: 'Antiquarian Illusionist (Insane)',
        };
      }
      // Rulebook p. 11: Scrimshaw Idol (Actions-phase-only) no-op escape is allowed
      // ONLY if the Insane Illusionist holds no other legally playable Relic in hand.
      if (relicId === 'scrimshaw_idol' && state.turnPhase !== 'actions') {
        const actor = getInvestigator(state, actorId);
        const hasOtherRelic = getRelicCardsInHand(actor).some(
          (card) => card.relicId !== 'scrimshaw_idol',
        );
        if (hasOtherRelic) {
          return {
            allowed: false,
            code: 'relic_actions_phase_only',
            title: `${relicDef.name} — Actions Phase Only`,
            explanation: `${relicDef.name} cannot be played as an end-of-turn no-op while you hold another playable Relic.`,
            ruleSource: relicDef.name,
          };
        }
      }
      return { allowed: true, isForcedIllusionistNoopWindow: true };
    }

    if (topPrompt.kind === 'hand_limit_discard') {
      if (actorId !== topPrompt.investigatorId) {
        return {
          allowed: false,
          code: 'pending_interaction_required',
          title: 'Hand Limit Resolution Pending',
          explanation:
            'Resolve the pending Hand Limit discard before other investigators play Relics.',
          ruleSource: 'Hand Limit (7 Cards)',
        };
      }
      if (
        (state.summoningProgress !== null && state.summoningProgress.awaitingCardWindow === true) ||
        state.continuationStack.some((f) => f.kind === 'dread_rising_step')
      ) {
        return {
          allowed: false,
          code: 'relic_timing_blocked',
          title: 'Card Resolution In Progress',
          explanation:
            'Relics cannot be played while a Dread Rising or Summoning card is mid-resolution; discard a card instead.',
          ruleSource: 'Relic Timing Rules',
        };
      }
      if (relicDef.actionsPhaseOnly && state.turnPhase !== 'actions') {
        return {
          allowed: false,
          code: 'relic_actions_phase_only',
          title: `${relicDef.name} — Actions Phase Only`,
          explanation: `${relicDef.name} can only be played during the Actions phase.`,
          ruleSource: relicDef.name,
        };
      }
      if (isYogSothothActive(state) && actorId !== active.id) {
        return {
          allowed: false,
          code: 'yog_sothoth_active_player_only',
          title: 'Blocked by Yog-Sothoth',
          explanation:
            'Yog-Sothoth is awake: only the active investigator may play Relic cards.',
          ruleSource: 'Old One: Yog-Sothoth',
        };
      }
      return { allowed: true, isForcedIllusionistNoopWindow: false };
    }

    if (
      topPrompt.kind === 'between_dread_rising' ||
      topPrompt.kind === 'between_summoning_cards' ||
      topPrompt.kind === 'post_summoning_window'
    ) {
      if (relicDef.actionsPhaseOnly) {
        return {
          allowed: false,
          code: 'relic_actions_phase_only',
          title: `${relicDef.name} — Actions Phase Only`,
          explanation: `${relicDef.name} can only be played during the Actions phase.`,
          ruleSource: relicDef.name,
        };
      }
      if (isYogSothothActive(state) && actorId !== active.id) {
        return {
          allowed: false,
          code: 'yog_sothoth_active_player_only',
          title: 'Blocked by Yog-Sothoth',
          explanation:
            'Yog-Sothoth is awake: only the active investigator may play Relic cards.',
          ruleSource: 'Old One: Yog-Sothoth',
        };
      }
      return { allowed: true, isForcedIllusionistNoopWindow: false };
    }

    return {
      allowed: false,
      code: 'pending_interaction_required',
      title: 'Card Resolution In Progress',
      explanation:
        'Relics cannot interrupt an active card, Shoggoth tie-break, or Old One resolution.',
      ruleSource: 'Relic Timing Rules',
    };
  }

  // No pending prompt: must not be mid-Summoning step or mid-continuation
  if (state.summoningProgress !== null || state.continuationStack.length > 0) {
    return {
      allowed: false,
      code: 'relic_timing_blocked',
      title: 'Card Resolution In Progress',
      explanation: 'Relics cannot be played while Summoning or multi-step effects are resolving.',
      ruleSource: 'Relic Timing Rules',
    };
  }

  if (relicDef.actionsPhaseOnly && state.turnPhase !== 'actions') {
    return {
      allowed: false,
      code: 'relic_actions_phase_only',
      title: `${relicDef.name} — Actions Phase Only`,
      explanation: `${relicDef.name} can only be played during the Actions phase.`,
      ruleSource: relicDef.name,
    };
  }

  if (isYogSothothActive(state) && actorId !== active.id) {
    return {
      allowed: false,
      code: 'yog_sothoth_active_player_only',
      title: 'Blocked by Yog-Sothoth',
      explanation:
        'Yog-Sothoth is awake: only the active investigator may play Relic cards.',
      ruleSource: 'Old One: Yog-Sothoth',
    };
  }

  return { allowed: true, isForcedIllusionistNoopWindow: false };
}

/**
 * Strictly validate a Relic's payload against the current `GameState`.
 * Returns `null` if valid, or a clear error message if invalid.
 */
export function validateRelicPayload(
  state: GameState,
  actorId: InvestigatorId,
  payload: RelicPlayPayload,
): string | null {
  const allowNoop = isForcedNoopRelicAllowed(state, actorId);

  switch (payload.relicId) {
    case 'beacon_lamp': {
      const totalCultists = LOCATION_IDS.reduce(
        (sum, id) => sum + state.locations[id].cultists,
        0,
      );
      const totalShoggoths = LOCATION_IDS.reduce(
        (sum, id) => sum + state.locations[id].shoggoths,
        0,
      );

      if (payload.mode === 'noop') {
        if (totalCultists > 0 || totalShoggoths > 0) {
          return "Keeper's Beacon Lamp cannot be played as a no-op while Cultists or Shoggoths remain on the board.";
        }
        if (!allowNoop) {
          return "Keeper's Beacon Lamp has no Cultists or Shoggoths to remove.";
        }
        return null;
      }

      if (payload.mode === 'shoggoth') {
        if (!LOCATIONS[payload.targetLocation]) {
          return `Invalid target location "${payload.targetLocation}" for Keeper's Beacon Lamp.`;
        }
        if (state.locations[payload.targetLocation].shoggoths < 1) {
          return `No Shoggoth present at ${LOCATIONS[payload.targetLocation].name}.`;
        }
        return null;
      }

      // mode === 'cultists'
      if (payload.targets.length < 1 || payload.targets.length > 4) {
        return `Keeper's Beacon Lamp must target between 1 and 4 Cultists, got ${String(payload.targets.length)}.`;
      }
      const counts = new Map<LocationId, number>();
      for (const loc of payload.targets) {
        if (!LOCATIONS[loc]) {
          return `Invalid location "${loc}" in Keeper's Beacon Lamp targets.`;
        }
        counts.set(loc, (counts.get(loc) ?? 0) + 1);
      }
      for (const [loc, req] of counts.entries()) {
        const present = state.locations[loc].cultists;
        if (req > present) {
          return `Cannot remove ${String(req)} Cultists from ${LOCATIONS[loc].name} (only ${String(present)} present).`;
        }
      }
      return null;
    }

    case 'scrimshaw_idol': {
      const inActions = state.turnPhase === 'actions';
      const mode = payload.mode ?? (inActions ? 'extra_actions' : 'noop');
      if (inActions && mode === 'noop') {
        return 'Scrimshaw Idol grants +3 actions during the Actions phase and cannot be played as a no-op.';
      }
      if (!inActions && mode !== 'noop') {
        return 'Scrimshaw Idol cannot grant extra actions outside the Actions phase; use mode: "noop" only when forced by Insane Antiquarian Illusionist.';
      }
      return null;
    }

    case 'granite_fetish':
    case 'bowdoin_folio':
    case 'fresnel_lens':
    case 'caulked_iron_box':
      return null;

    case 'granite_ward_stone': {
      const validTowns = TOWN_IDS.filter(
        (town) => state.gates[town].sealed && !state.gates[town].warded,
      );
      if (payload.town === null) {
        if (validTowns.length > 0) {
          return 'Granite Ward Stone must target a town with a sealed, unwarded Gate when one is available.';
        }
        if (!allowNoop) {
          return 'No town currently has a sealed, unwarded Gate for Granite Ward Stone.';
        }
        return null;
      }
      if (!state.gates[payload.town]) {
        return `Invalid town "${payload.town}" for Granite Ward Stone.`;
      }
      if (!state.gates[payload.town].sealed) {
        return `${TOWNS[payload.town].name}'s Gate is not sealed yet.`;
      }
      if (state.gates[payload.town].warded) {
        return `${TOWNS[payload.town].name} is already protected by a Granite Ward Stone.`;
      }
      return null;
    }

    case 'mariners_sandglass': {
      const discardClues = state.playerDiscard.filter(
        (c): c is ClueCard => c.kind === 'clue',
      );
      if (payload.cardUid === null) {
        if (discardClues.length > 0) {
          return "Mariner's Sandglass must select a Clue card from the Player discard pile when one is available.";
        }
        if (!allowNoop) {
          return 'No Clue cards exist in the Player discard pile.';
        }
        return null;
      }
      const match = discardClues.find((c) => c.uid === payload.cardUid);
      if (!match) {
        return `Clue card "${payload.cardUid}" is not in the Player discard pile.`;
      }
      return null;
    }

    case 'sigil_of_leng': {
      const cancelable = getCancelablePermanentOldOnes(state);
      if (payload.targetOldOneId === null) {
        if (cancelable.length > 0) {
          return 'Sigil of Leng must target a revealed Permanent Old One when one is available.';
        }
        if (!allowNoop) {
          return 'No revealed Permanent Old One is available to cancel with Sigil of Leng.';
        }
        return null;
      }
      if (!cancelable.includes(payload.targetOldOneId)) {
        return `${OLD_ONES[payload.targetOldOneId]?.name ?? payload.targetOldOneId} is not an active revealed Permanent Old One.`;
      }
      return null;
    }

    case 'silver_harbor_key': {
      if (!LOCATIONS[payload.to]) {
        return `Invalid destination "${payload.to}" for Silver Lighthouse Key.`;
      }
      return null;
    }

    case 'fog_bell_chime': {
      if (payload.mode === 'all_plus_one') {
        return null;
      }
      const targetExists = state.investigators.some(
        (inv) => inv.id === payload.targetInvestigatorId,
      );
      if (!targetExists) {
        return `Target investigator "${payload.targetInvestigatorId}" is not in play.`;
      }
      return null;
    }

    case 'binnacle_mirror': {
      const actor = getInvestigator(state, actorId);
      const actorClues = getClueCardsInHand(actor);
      const otherPlayersWithClues = state.investigators.filter(
        (inv) => inv.id !== actorId && getClueCardsInHand(inv).length > 0,
      );

      if ('mode' in payload) {
        if (actorClues.length > 0 && otherPlayersWithClues.length > 0) {
          return 'Binnacle Mirror cannot be played as a no-op when a valid Clue swap exists.';
        }
        if (!allowNoop) {
          return 'No valid Clue card swap is available for Binnacle Mirror.';
        }
        return null;
      }

      if (payload.otherInvestigatorId === actorId) {
        return 'Binnacle Mirror must swap Clues with another investigator.';
      }
      const other = state.investigators.find(
        (inv) => inv.id === payload.otherInvestigatorId,
      );
      if (!other) {
        return `Target investigator "${payload.otherInvestigatorId}" is not in play.`;
      }
      if (!actorClues.some((c) => c.uid === payload.myClueUid)) {
        return `Clue card "${payload.myClueUid}" is not in ${actor.displayName}'s hand.`;
      }
      const theirClues = getClueCardsInHand(other);
      if (!theirClues.some((c) => c.uid === payload.theirClueUid)) {
        return `Clue card "${payload.theirClueUid}" is not in ${other.displayName}'s hand.`;
      }
      return null;
    }
  }
}

/**
 * Enumerate compact, canonical legal payloads for a Relic card held by `actorId`.
 */
export function enumerateLegalRelicPayloads(
  state: GameState,
  actorId: InvestigatorId,
  relicId: RelicId,
  forceAllowNoop?: boolean,
): readonly LegalRelicPayloadOption[] {
  const allowNoop = forceAllowNoop ?? isForcedNoopRelicAllowed(state, actorId);
  const relicName = RELICS[relicId].name;

  switch (relicId) {
    case 'beacon_lamp': {
      const options: LegalRelicPayloadOption[] = [];
      for (const locId of LOCATION_IDS) {
        if (state.locations[locId].shoggoths > 0) {
          options.push({
            payload: { relicId: 'beacon_lamp', mode: 'shoggoth', targetLocation: locId },
            label: `${relicName}: Banish Shoggoth at ${LOCATIONS[locId].name}`,
            summary: `Remove 1 Shoggoth from ${LOCATIONS[locId].name} (no Relic reward).`,
          });
        }
      }

      // Build greedy up-to-4 hotspot removal across highest-cultist locations
      const cultistLocs = LOCATION_IDS.filter((id) => state.locations[id].cultists > 0).sort(
        (a, b) => state.locations[b].cultists - state.locations[a].cultists,
      );
      if (cultistLocs.length > 0) {
        const greedyTargets: LocationId[] = [];
        for (const locId of cultistLocs) {
          const count = state.locations[locId].cultists;
          for (let i = 0; i < count && greedyTargets.length < 4; i += 1) {
            greedyTargets.push(locId);
          }
        }
        options.push({
          payload: { relicId: 'beacon_lamp', mode: 'cultists', targets: greedyTargets },
          label: `${relicName}: Purge ${String(greedyTargets.length)} Cultist${greedyTargets.length === 1 ? '' : 's'}`,
          summary: `Remove ${String(greedyTargets.length)} Cultists from highest-threat locations.`,
        });

        // Spread 1 off top up-to-4 distinct hotspots to defuse multiple 3-Cultist flashpoints
        let spreadTargets: readonly LocationId[] | null = null;
        if (cultistLocs.length >= 2) {
          const candidateSpread = cultistLocs.slice(0, 4);
          const sameAsGreedy =
            candidateSpread.length === greedyTargets.length &&
            candidateSpread.every((t, idx) => t === greedyTargets[idx]);
          if (!sameAsGreedy) {
            spreadTargets = candidateSpread;
            options.push({
              payload: { relicId: 'beacon_lamp', mode: 'cultists', targets: candidateSpread },
              label: `${relicName}: Spread Purge (${String(candidateSpread.length)} Hotspots)`,
              summary: `Remove 1 Cultist from each of the top ${String(candidateSpread.length)} highest-threat locations.`,
            });
          }
        }

        // Also offer focused single-location clears for distinct hotspots
        for (const locId of cultistLocs) {
          const count = state.locations[locId].cultists;
          const singleTargets = Array.from({ length: Math.min(4, count) }, () => locId);
          const sameAsGreedy =
            singleTargets.length === greedyTargets.length &&
            singleTargets.every((t, idx) => t === greedyTargets[idx]);
          const sameAsSpread =
            spreadTargets !== null &&
            singleTargets.length === spreadTargets.length &&
            singleTargets.every((t, idx) => t === spreadTargets[idx]);
          if (!sameAsGreedy && !sameAsSpread) {
            options.push({
              payload: { relicId: 'beacon_lamp', mode: 'cultists', targets: singleTargets },
              label: `${relicName}: Clear ${LOCATIONS[locId].name}`,
              summary: `Remove ${String(singleTargets.length)} Cultist${singleTargets.length === 1 ? '' : 's'} from ${LOCATIONS[locId].name}.`,
            });
          }
        }
      }

      if (options.length === 0 && allowNoop) {
        options.push({
          payload: { relicId: 'beacon_lamp', mode: 'noop' },
          label: `${relicName} (No Valid Targets)`,
          summary: 'Play for no effect to satisfy Insane Antiquarian Illusionist compulsion.',
        });
      }
      return options;
    }

    case 'scrimshaw_idol': {
      const inActions = state.turnPhase === 'actions';
      return [
        {
          payload: {
            relicId: 'scrimshaw_idol',
            mode: inActions ? 'extra_actions' : 'noop',
          },
          label: inActions ? `${relicName} (+3 Actions)` : `${relicName} (No Effect)`,
          summary: inActions
            ? 'Active investigator gains 3 extra actions this turn.'
            : 'Played outside Actions phase to satisfy Insane Illusionist compulsion (no effect).',
        },
      ];
    }

    case 'granite_fetish':
      return [
        {
          payload: { relicId: 'granite_fetish' },
          label: `${relicName} (Skip Summoning)`,
          summary: 'Skip the next Summoning step entirely (draw 0 Summoning cards).',
        },
      ];

    case 'bowdoin_folio':
      return [
        {
          payload: { relicId: 'bowdoin_folio' },
          label: `${relicName} (Reorder Top 4)`,
          summary: 'Inspect and reorder up to the top 4 cards of the Player deck.',
        },
      ];

    case 'granite_ward_stone': {
      const validTowns = TOWN_IDS.filter(
        (town) => state.gates[town].sealed && !state.gates[town].warded,
      );
      if (validTowns.length === 0) {
        if (!allowNoop) {
          return [];
        }
        return [
          {
            payload: { relicId: 'granite_ward_stone', town: null },
            label: `${relicName} (No Sealed Gate)`,
            summary: 'Play for no effect to satisfy Insane Illusionist compulsion.',
          },
        ];
      }
      return validTowns.map((town) => ({
        payload: { relicId: 'granite_ward_stone', town },
        label: `${relicName}: Ward ${TOWNS[town].name}`,
        summary: `Flip ${TOWNS[town].name}'s Seal to Warded; block all future Cultist and Shoggoth placements there.`,
      }));
    }

    case 'mariners_sandglass': {
      const seenTowns = new Set<string>();
      const options: LegalRelicPayloadOption[] = [];
      for (const card of state.playerDiscard) {
        if (card.kind !== 'clue' || seenTowns.has(card.town)) {
          continue;
        }
        seenTowns.add(card.town);
        options.push({
          payload: { relicId: 'mariners_sandglass', cardUid: card.uid },
          label: `${relicName}: Recover ${TOWNS[card.town].name} Clue`,
          summary: `Active investigator takes a ${TOWNS[card.town].name} Clue from the discard pile.`,
        });
      }
      if (options.length === 0 && allowNoop) {
        options.push({
          payload: { relicId: 'mariners_sandglass', cardUid: null },
          label: `${relicName} (No Discarded Clues)`,
          summary: 'Play for no effect to satisfy Insane Illusionist compulsion.',
        });
      }
      return options;
    }

    case 'fresnel_lens':
      return [
        {
          payload: { relicId: 'fresnel_lens' },
          label: `${relicName} (-1 Seal Clue)`,
          summary: 'The next Gate sealed requires 1 fewer Clue card.',
        },
      ];

    case 'sigil_of_leng': {
      const cancelable = getCancelablePermanentOldOnes(state);
      if (cancelable.length === 0) {
        if (!allowNoop) {
          return [];
        }
        return [
          {
            payload: { relicId: 'sigil_of_leng', targetOldOneId: null },
            label: `${relicName} (No Permanent Old One)`,
            summary: 'Play for no effect to satisfy Insane Illusionist compulsion.',
          },
        ];
      }
      return cancelable.map((oldOneId) => ({
        payload: { relicId: 'sigil_of_leng', targetOldOneId: oldOneId },
        label: `${relicName}: Cancel ${OLD_ONES[oldOneId].name}`,
        summary: `Permanently cancel ${OLD_ONES[oldOneId].name}'s effect.`,
      }));
    }

    case 'silver_harbor_key': {
      const active = getActiveInvestigator(state);
      return LOCATION_IDS.filter((id) => id !== active.locationId).map((locId) => ({
        payload: { relicId: 'silver_harbor_key', to: locId },
        label: `${relicName}: Move to ${LOCATIONS[locId].name}`,
        summary: `Teleport ${active.displayName} immediately to ${LOCATIONS[locId].name}.`,
      }));
    }

    case 'fog_bell_chime': {
      const options: LegalRelicPayloadOption[] = [
        {
          payload: { relicId: 'fog_bell_chime', mode: 'all_plus_one' },
          label: `${relicName}: All +1 Sanity`,
          summary: 'Every investigator regains 1 Sanity token (no Sanity roll).',
        },
      ];
      for (const inv of state.investigators) {
        options.push({
          payload: {
            relicId: 'fog_bell_chime',
            mode: 'one_full',
            targetInvestigatorId: inv.id,
          },
          label: `${relicName}: Restore ${inv.displayName}`,
          summary: `${inv.displayName} regains full Sanity (no Sanity roll).`,
        });
      }
      return options;
    }

    case 'caulked_iron_box':
      return [
        {
          payload: { relicId: 'caulked_iron_box' },
          label: `${relicName} (Sanity Shield)`,
          summary:
            'Suppress all Sanity Die rolls until the end of your next turn (no Sanity roll).',
        },
      ];

    case 'binnacle_mirror': {
      const actor = getInvestigator(state, actorId);
      const myCluesByTown = new Map<string, ClueCard>();
      for (const clue of getClueCardsInHand(actor)) {
        if (!myCluesByTown.has(clue.town)) {
          myCluesByTown.set(clue.town, clue);
        }
      }

      const options: LegalRelicPayloadOption[] = [];
      for (const other of state.investigators) {
        if (other.id === actorId) {
          continue;
        }
        const theirCluesByTown = new Map<string, ClueCard>();
        for (const clue of getClueCardsInHand(other)) {
          if (!theirCluesByTown.has(clue.town)) {
            theirCluesByTown.set(clue.town, clue);
          }
        }
        for (const myClue of myCluesByTown.values()) {
          for (const theirClue of theirCluesByTown.values()) {
            options.push({
              payload: {
                relicId: 'binnacle_mirror',
                myClueUid: myClue.uid,
                otherInvestigatorId: other.id,
                theirClueUid: theirClue.uid,
              },
              label: `${relicName}: Swap ${TOWNS[myClue.town].name} ↔ ${TOWNS[theirClue.town].name} (${other.displayName})`,
              summary: `Trade your ${TOWNS[myClue.town].name} Clue with ${other.displayName}'s ${TOWNS[theirClue.town].name} Clue.`,
            });
          }
        }
      }

      if (options.length === 0 && allowNoop) {
        options.push({
          payload: { relicId: 'binnacle_mirror', mode: 'noop' },
          label: `${relicName} (No Clues to Swap)`,
          summary: 'Play for no effect to satisfy Insane Illusionist compulsion.',
        });
      }
      return options;
    }
  }
}
