import {
  BOARD_ADJACENCY,
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  OLD_ONE_IDS,
  START_LOCATION_ID,
  TOWNS,
  TOWN_IDS,
} from '../../src/engine/catalog';
import type {
  BlockedActionReason,
  EngineStepResult,
  GameAction,
  GameState,
  GateState,
  InvestigatorId,
  InvestigatorState,
  LegalAction,
  LocationId,
  LocationState,
  OldOneTrackSlot,
  ResolutionEvent,
  SetupConfig,
  TownId,
} from '../../src/engine/types';
import type { StorageLike, StoragePair } from '../../src/auth/wardGate';
import { createBoardVisualSnapshot, type EngineAdapter } from '../../src/net/engineAdapter';

export class MemoryStorage implements StorageLike {
  private readonly store = new Map<string, string>();

  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.store.set(key, value);
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  clear(): void {
    this.store.clear();
  }

  keys(): string[] {
    return [...this.store.keys()];
  }
}

export function createMemoryStoragePair(): {
  readonly session: MemoryStorage;
  readonly local: MemoryStorage;
  readonly pair: StoragePair;
} {
  const session = new MemoryStorage();
  const local = new MemoryStorage();
  return { session, local, pair: { session, local } };
}

/**
 * Lightweight, invariant-valid deterministic EngineAdapter for unit testing
 * `src/net/` and `src/state/` independently of the full rules engine.
 */
export function createStubEngineAdapter(): EngineAdapter {
  function buildState(config: SetupConfig): GameState {
    const locations = {} as Record<LocationId, LocationState>;
    for (const id of LOCATION_IDS) {
      locations[id] = { id, cultists: id === 'observatory_hill' ? 1 : 0, shoggoths: 0 };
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

    const investigators: InvestigatorState[] = config.players.map((p, idx) => ({
      id: p.investigatorId,
      playerIndex: idx,
      displayName: p.displayName,
      locationId: START_LOCATION_ID,
      sanity: 4,
      maxSanity: 4,
      isInsane: false,
      hand: [
        { uid: `clue_portland_0${idx + 1}`, kind: 'clue', town: 'portland' },
        ...(idx === 0
          ? [{ uid: 'relic_granite_fetish', kind: 'relic' as const, relicId: 'granite_fetish' as const }]
          : []),
      ],
      usedSlayerDiscountThisTurn: false,
      triggeredInsaneSlayerCheckThisTurn: false,
      usedInsaneCorrespondentFreeTakeThisTurn: false,
      playedRelicThisTurn: false,
      defeatedCultistAtLocationThisTurn: null,
    }));

    const oldOneTrack: OldOneTrackSlot[] = [
      { slotIndex: 0, oldOneId: 'dagon', revealed: false, canceledBySigil: false, summoningRatePrinted: 2 },
      { slotIndex: 1, oldOneId: 'azathoth', revealed: false, canceledBySigil: false, summoningRatePrinted: 2 },
      { slotIndex: 2, oldOneId: 'ithaqua', revealed: false, canceledBySigil: false, summoningRatePrinted: 2 },
      { slotIndex: 3, oldOneId: 'hastur', revealed: false, canceledBySigil: false, summoningRatePrinted: 3 },
      { slotIndex: 4, oldOneId: 'yig', revealed: false, canceledBySigil: false, summoningRatePrinted: 3 },
      { slotIndex: 5, oldOneId: 'yog_sothoth', revealed: false, canceledBySigil: false, summoningRatePrinted: 3 },
      { slotIndex: 6, oldOneId: 'cthulhu', revealed: false, canceledBySigil: false, summoningRatePrinted: 'X' },
    ];

    const usedOldOnes = new Set(oldOneTrack.map((s) => s.oldOneId));
    const unusedOldOnes = OLD_ONE_IDS.filter((id) => !usedOldOnes.has(id));

    return {
      version: 1,
      seed: config.seed,
      rngState: config.seed >>> 0,
      difficulty: config.difficulty,
      turnNumber: 1,
      activePlayerIndex: 0,
      turnPhase: 'actions',
      actionsRemaining: INVESTIGATORS[config.players[0]!.investigatorId].sane.maxActions,
      actionsTakenThisTurn: 0,
      bonusActionsThisTurn: 0,
      locations,
      gates,
      investigators,
      oldOneTrack,
      unusedOldOnes,
      cultistSupply: 25,
      azathothRemovedCultists: 0,
      shoggothSupply: 3,
      playerDeck: [
        { uid: 'clue_bangor_01', kind: 'clue', town: 'bangor' },
        { uid: 'clue_eastport_01', kind: 'clue', town: 'eastport' },
      ],
      playerDiscard: [],
      relicReserve: [],
      removedRelics: [],
      removedDreadRisingCount: 0,
      knownTopDeck: [],
      totalPlayerDeckDraws: 0,
      dreadRisingDrawIndices: [],
      summoningDeck: ['observatory_hill', 'caribou_bog'],
      summoningDiscard: [],
      activeRelicEffects: {
        skipNextSummoningStep: false,
        nextGateSealCostReduction: 0,
        strongboxImmunity: null,
      },
      summoningProgress: null,
      pendingPromptQueue: [],
      continuationStack: [],
      outcome: { status: 'ongoing' },
      eventSeq: 1,
    };
  }

  return {
    createGame(config: SetupConfig): EngineStepResult {
      const state = buildState(config);
      const snap = createBoardVisualSnapshot(state);
      const setupEvent: ResolutionEvent = {
        seq: 1,
        kind: 'game_setup',
        severity: 'info',
        title: 'Expedition Begins at Union Station',
        narrative: 'Investigators gather along Casco Bay.',
        affectedLocations: [START_LOCATION_ID],
        before: snap,
        after: snap,
      };
      return { state, events: [setupEvent] };
    },

    getLegalActions(state: GameState, playerId?: InvestigatorId): readonly LegalAction[] {
      if (state.outcome.status !== 'ongoing') return [];
      const active = state.investigators[state.activePlayerIndex]!;
      const actions: LegalAction[] = [];

      if (!playerId || playerId === active.id) {
        if (state.turnPhase === 'actions') {
          if (state.actionsRemaining > 0) {
            for (const neighbor of BOARD_ADJACENCY[active.locationId]) {
              actions.push({
                action: { type: 'walk', to: neighbor },
                category: 'walk',
                actionCost: 1,
                label: `Walk to ${LOCATIONS[neighbor].name}`,
                summary: `Move to ${LOCATIONS[neighbor].name}.`,
              });
            }
            if (state.locations[active.locationId].cultists > 0) {
              actions.push({
                action: { type: 'defeat_cultist' },
                category: 'defeat_cultist',
                actionCost: 1,
                label: 'Defeat Cultist',
                summary: 'Remove 1 cultist.',
              });
            }
          }
          actions.push({
            action: { type: 'end_actions' },
            category: 'end_actions',
            actionCost: 0,
            label: 'End Actions',
            summary: 'Proceed to Draw phase.',
          });
        } else if (state.turnPhase === 'draw') {
          actions.push({
            action: { type: 'advance_draw' },
            category: 'advance_phase',
            actionCost: 0,
            label: 'Draw Player Cards',
            summary: 'Draw 2 cards and advance.',
          });
        } else if (state.turnPhase === 'summon') {
          actions.push({
            action: { type: 'advance_summon' },
            category: 'advance_phase',
            actionCost: 0,
            label: 'Resolve Summoning',
            summary: 'Reveal summoning cards and pass turn.',
          });
        }
      }

      // Allow any investigator holding a relic to play it (tests off-turn Relic authority)
      for (const inv of state.investigators) {
        if (playerId && playerId !== inv.id) continue;
        for (const card of inv.hand) {
          if (card.kind === 'relic' && card.relicId === 'granite_fetish') {
            actions.push({
              action: {
                type: 'play_relic',
                actorId: inv.id,
                cardUid: card.uid,
                payload: { relicId: 'granite_fetish' },
              },
              category: 'play_relic',
              actionCost: 0,
              label: 'Play Granite Sea-Fetish',
              summary: 'Skip the next Summoning step.',
            });
          }
        }
      }

      return actions;
    },

    getBlockedReasons(state: GameState): readonly BlockedActionReason[] {
      const active = state.investigators[state.activePlayerIndex]!;
      const reasons: BlockedActionReason[] = [];
      if (state.locations[active.locationId].cultists === 0) {
        reasons.push({
          category: 'defeat_cultist',
          code: 'no_cultists_here',
          title: 'No Cultists Present',
          explanation: 'There are no Cultists at your current location.',
          ruleSource: 'Actions Reference §6.2',
        });
      }
      return reasons;
    },

    applyAction(state: GameState, action: GameAction): EngineStepResult {
      const active = state.investigators[state.activePlayerIndex]!;
      const before = createBoardVisualSnapshot(state);

      if (action.type === 'walk') {
        if (!BOARD_ADJACENCY[active.locationId].includes(action.to)) {
          throw new Error(`Illegal walk from ${active.locationId} to ${action.to}`);
        }
        if (state.actionsRemaining <= 0) {
          throw new Error('No actions remaining');
        }
        const nextInvestigators = state.investigators.map((inv, idx) =>
          idx === state.activePlayerIndex ? { ...inv, locationId: action.to } : inv,
        );
        const nextSeq = state.eventSeq + 1;
        const nextState: GameState = {
          ...state,
          actionsRemaining: state.actionsRemaining - 1,
          investigators: nextInvestigators,
          eventSeq: nextSeq,
        };
        const after = createBoardVisualSnapshot(nextState);
        return {
          state: nextState,
          events: [
            {
              seq: nextSeq,
              kind: 'investigator_moved',
              severity: 'info',
              title: `${active.displayName} walked to ${LOCATIONS[action.to].name}`,
              narrative: `Moved along Maine route to ${LOCATIONS[action.to].name}.`,
              actorId: active.id,
              affectedLocations: [active.locationId, action.to],
              affectedRoute: [active.locationId, action.to],
              affectedInvestigators: [active.id],
              before,
              after,
            },
          ],
        };
      }

      if (action.type === 'end_actions') {
        const nextPlayerIdx = (state.activePlayerIndex + 1) % state.investigators.length;
        const nextActive = state.investigators[nextPlayerIdx]!;
        const seq1 = state.eventSeq + 1;
        const seq2 = state.eventSeq + 2;

        const midState: GameState = {
          ...state,
          turnPhase: 'summon',
          locations: {
            ...state.locations,
            caribou_bog: {
              ...state.locations.caribou_bog,
              cultists: state.locations.caribou_bog.cultists + 1,
            },
          },
          cultistSupply: state.cultistSupply - 1,
          eventSeq: seq1,
        };
        const midSnap = createBoardVisualSnapshot(midState);

        const nextState: GameState = {
          ...midState,
          turnNumber: state.turnNumber + 1,
          activePlayerIndex: nextPlayerIdx,
          turnPhase: 'actions',
          actionsRemaining: INVESTIGATORS[nextActive.id].sane.maxActions,
          eventSeq: seq2,
        };
        const endSnap = createBoardVisualSnapshot(nextState);

        return {
          state: nextState,
          events: [
            {
              seq: seq1,
              kind: 'cultist_placed',
              severity: 'warning',
              title: 'Cultist arrives at Caribou Bog',
              narrative: 'A hooded cultist emerges from the Penobscot mist.',
              affectedLocations: ['caribou_bog'],
              before,
              after: midSnap,
            },
            {
              seq: seq2,
              kind: 'turn_started',
              severity: 'info',
              title: `${nextActive.displayName}'s Turn`,
              narrative: `Turn ${nextState.turnNumber} begins.`,
              actorId: nextActive.id,
              affectedLocations: [nextActive.locationId],
              affectedInvestigators: [nextActive.id],
              before: midSnap,
              after: endSnap,
            },
          ],
        };
      }

      if (action.type === 'play_relic') {
        const actor = state.investigators.find((i) => i.id === action.actorId);
        if (!actor) throw new Error('Unknown actor');
        const nextSeq = state.eventSeq + 1;
        const nextInvestigators = state.investigators.map((inv) =>
          inv.id === action.actorId
            ? { ...inv, hand: inv.hand.filter((c) => c.uid !== action.cardUid) }
            : inv,
        );
        const nextState: GameState = {
          ...state,
          investigators: nextInvestigators,
          activeRelicEffects: {
            ...state.activeRelicEffects,
            skipNextSummoningStep: true,
          },
          removedRelics: [...state.removedRelics, action.payload.relicId],
          eventSeq: nextSeq,
        };
        const after = createBoardVisualSnapshot(nextState);
        return {
          state: nextState,
          events: [
            {
              seq: nextSeq,
              kind: 'relic_played',
              severity: 'triumph',
              title: `${actor.displayName} invoked Granite Sea-Fetish`,
              narrative: 'The tide recoils; next Summoning phase is skipped.',
              actorId: actor.id,
              affectedLocations: [actor.locationId],
              affectedRelic: 'granite_fetish',
              before,
              after,
            },
          ],
        };
      }

      throw new Error(`Unsupported stub action: ${action.type}`);
    },
  };
}
