/**
 * Core domain types for Elder Seals — The Four Thresholds of Maine.
 *
 * All state, action, prompt, and event structures are strictly JSON-serializable
 * (no Map, Set, Date, or class instances) to support deterministic seeded replay,
 * WebRTC peer synchronization, and property-based fuzz verification.
 */

// ---------------------------------------------------------------------------
// Primitive Identifiers
// ---------------------------------------------------------------------------

export type TownId = 'portland' | 'bangor' | 'eastport' | 'bar_harbor';

export type LocationId =
  // Portland — Casco Bay (SW, canonical Arkham) (6)
  | 'union_station'
  | 'observatory_hill'
  | 'old_port_precinct'
  | 'portland_head_light'
  | 'custom_house_lodge'
  | 'munjoy_wharf'
  // Bangor — Penobscot Woods (NW, canonical Dunwich) (6)
  | 'kenduskeag_cafe'
  | 'sawmill_ruins'
  | 'cedar_chapel'
  | 'penobscot_inn'
  | 'timber_homestead'
  | 'caribou_bog'
  // Eastport — Passamaquoddy (NE, canonical Innsmouth) (6)
  | 'quoddy_shipyard'
  | 'passamaquoddy_infirmary'
  | 'sardine_cannery'
  | 'old_sow_promenade'
  | 'tidewater_curios'
  | 'tidal_wharves'
  // Bar Harbor — Mount Desert (SE, canonical Kingsport) (6)
  | 'acadia_pines'
  | 'jordan_pond_lodge'
  | 'harbor_fish_market'
  | 'thunder_hole_wharf'
  | 'criterion_theater'
  | 'bass_harbor_light';

export type SanctuaryLocationId = 'cedar_chapel' | 'passamaquoddy_infirmary';

export type InvestigatorId =
  | 'investigator'
  | 'physician'
  | 'chauffeur'
  | 'slayer'
  | 'illusionist'
  | 'esotericist'
  | 'correspondent';

export type OldOneId =
  | 'cthulhu'
  | 'azathoth'
  | 'atlach_nacha'
  | 'dagon'
  | 'hastur'
  | 'ithaqua'
  | 'nyarlathotep'
  | 'shub_niggurath'
  | 'shudde_mell'
  | 'tsathoggua'
  | 'yig'
  | 'yog_sothoth';

export type RelicId =
  | 'beacon_lamp'
  | 'scrimshaw_idol'
  | 'granite_fetish'
  | 'bowdoin_folio'
  | 'granite_ward_stone'
  | 'mariners_sandglass'
  | 'fresnel_lens'
  | 'sigil_of_leng'
  | 'silver_harbor_key'
  | 'fog_bell_chime'
  | 'caulked_iron_box'
  | 'binnacle_mirror';

export type Difficulty = 'introductory' | 'standard' | 'expert';

export type PlayerCount = 2 | 3 | 4;

export type SanityDieFace =
  | 'blank'
  | 'lose_1_sanity'
  | 'lose_2_sanity'
  | 'spawn_2_cultists';

export type TurnPhase = 'actions' | 'draw' | 'summon' | 'game_over';

export type SanityRollReason =
  | 'use_gate'
  | 'relic_play'
  | 'entered_shoggoth_location'
  | 'shoggoth_entered_location'
  | 'dread_rising'
  | 'insane_slayer_empty_space';

export type EdgeRouteStyle = 'road' | 'rail' | 'sea_route';

// ---------------------------------------------------------------------------
// Static Catalog Definitions
// ---------------------------------------------------------------------------

export interface MapCoordinate {
  /** Normalized X coordinate in [0, 1000]. */
  readonly x: number;
  /** Normalized Y coordinate in [0, 700]. */
  readonly y: number;
}

export interface TownDefinition {
  readonly id: TownId;
  readonly name: string;
  readonly region: string;
  readonly canonicalTown: 'Arkham' | 'Dunwich' | 'Innsmouth' | 'Kingsport';
  readonly compassQuadrant: 'SW' | 'NW' | 'NE' | 'SE';
  readonly subtitle: string;
  readonly gateLocationId: LocationId;
  readonly busStopIds: readonly LocationId[];
  readonly connectedTowns: readonly TownId[];
  readonly accentHex: string;
  readonly surfaceHex: string;
  readonly labelPosition: MapCoordinate;
}

export interface LocationDefinition {
  readonly id: LocationId;
  readonly name: string;
  readonly canonicalName: string;
  readonly town: TownId;
  readonly isGate: boolean;
  readonly isBusStop: boolean;
  readonly isStart: boolean;
  readonly isSanctuary: boolean;
  readonly hasShoggothMoveIcon: boolean;
  readonly coords: MapCoordinate;
}

export interface BoardEdge {
  readonly from: LocationId;
  readonly to: LocationId;
  readonly crossTown: boolean;
  readonly routeStyle: EdgeRouteStyle;
  readonly routeLabel?: string;
  /** Optional intermediate control waypoints for curved coastal/sea lanes. */
  readonly waypoints?: readonly MapCoordinate[];
}

export interface BoardTopology {
  readonly width: 1360;
  readonly height: 680;
  readonly towns: Readonly<Record<TownId, TownDefinition>>;
  readonly locations: Readonly<Record<LocationId, LocationDefinition>>;
  readonly edges: readonly BoardEdge[];
  readonly adjacency: Readonly<Record<LocationId, readonly LocationId[]>>;
}

export interface InvestigatorSideRules {
  readonly maxActions: number;
  readonly handLimit: number;
  readonly summary: string;
  readonly rulesBullets: readonly string[];
}

export interface InvestigatorDefinition {
  readonly id: InvestigatorId;
  readonly name: string;
  readonly personaName: string;
  readonly hometown: string;
  readonly canonicalRole: string;
  readonly tagline: string;
  readonly accentHex: string;
  readonly startingSanity: number;
  readonly sane: InvestigatorSideRules;
  readonly insane: InvestigatorSideRules;
}

export type OldOneKind = 'instant' | 'permanent' | 'final_boss';

export interface OldOneDefinition {
  readonly id: OldOneId;
  readonly name: string;
  readonly epithet: string;
  readonly kind: OldOneKind;
  readonly rulesText: string;
  readonly clarification?: string;
}

export interface RelicDefinition {
  readonly id: RelicId;
  readonly name: string;
  readonly canonicalName: string;
  readonly flavorText: string;
  readonly requiresSanityRoll: boolean;
  readonly actionsPhaseOnly: boolean;
  readonly rulesText: string;
  readonly clarification?: string;
}

export interface SummoningCardDefinition {
  readonly id: LocationId;
  readonly locationName: string;
  readonly town: TownId;
  readonly hasShoggothMove: boolean;
}

export interface SanityDieFaceDefinition {
  readonly face: SanityDieFace;
  readonly label: string;
  readonly canonicalLabel: string;
  readonly countOutOfSix: number;
  readonly effectText: string;
}

export interface DifficultyConfig {
  readonly id: Difficulty;
  readonly label: string;
  readonly cluesRemovedPerTown: number;
  readonly totalClueCards: number;
  readonly dreadRisingCount: 4;
  readonly description: string;
}

export interface PlayerCountConfig {
  readonly playerCount: PlayerCount;
  readonly startingHandSize: number;
  readonly relicsInPlayerDeck: number;
  readonly relicsInReserve: number;
  readonly shuddeMellSanityLoss: number;
  readonly tsathogguaDiscardCount: number;
}

export interface CardDefinitions {
  readonly investigators: Readonly<Record<InvestigatorId, InvestigatorDefinition>>;
  readonly oldOnes: Readonly<Record<OldOneId, OldOneDefinition>>;
  readonly relics: Readonly<Record<RelicId, RelicDefinition>>;
  readonly summoningCards: Readonly<Record<LocationId, SummoningCardDefinition>>;
  readonly sanityDieFaces: readonly SanityDieFaceDefinition[];
  readonly summoningRateTrack: readonly [number, number, number, number, number, number, number];
  readonly difficulties: Readonly<Record<Difficulty, DifficultyConfig>>;
  readonly playerCounts: Readonly<Record<PlayerCount, PlayerCountConfig>>;
}

// ---------------------------------------------------------------------------
// Dynamic Card Instances & Setup
// ---------------------------------------------------------------------------

export interface ClueCard {
  readonly uid: string;
  readonly kind: 'clue';
  readonly town: TownId;
}

export interface RelicCard {
  readonly uid: string;
  readonly kind: 'relic';
  readonly relicId: RelicId;
}

export interface DreadRisingCard {
  readonly uid: string;
  readonly kind: 'dread_rising';
}

export type HandCard = ClueCard | RelicCard;
export type PlayerCard = HandCard | DreadRisingCard;

export interface SetupPlayerConfig {
  readonly investigatorId: InvestigatorId;
  readonly displayName: string;
}

export interface SetupConfig {
  readonly seed: number;
  readonly difficulty: Difficulty;
  readonly players: readonly SetupPlayerConfig[];
}

// ---------------------------------------------------------------------------
// Runtime Game State
// ---------------------------------------------------------------------------

export interface LocationState {
  readonly id: LocationId;
  readonly cultists: number;
  readonly shoggoths: number;
}

export interface GateState {
  readonly town: TownId;
  readonly locationId: LocationId;
  readonly sealed: boolean;
  /** True once flipped by Granite Ward Stone (Elder Sign). */
  readonly warded: boolean;
}

export interface InvestigatorState {
  readonly id: InvestigatorId;
  readonly playerIndex: number;
  readonly displayName: string;
  readonly locationId: LocationId;
  readonly sanity: number;
  readonly maxSanity: number;
  readonly isInsane: boolean;
  readonly hand: readonly HandCard[];
  readonly usedSlayerDiscountThisTurn: boolean;
  readonly triggeredInsaneSlayerCheckThisTurn: boolean;
  readonly usedInsaneCorrespondentFreeTakeThisTurn: boolean;
  readonly playedRelicThisTurn: boolean;
  /** Tracks whether this investigator already defeated a cultist at their current location this turn (for Ithaqua). */
  readonly defeatedCultistAtLocationThisTurn: LocationId | null;
}

export interface OldOneTrackSlot {
  readonly slotIndex: number;
  readonly oldOneId: OldOneId;
  readonly revealed: boolean;
  readonly canceledBySigil: boolean;
  readonly summoningRatePrinted: number | 'X';
}

export interface StrongboxImmunityState {
  readonly ownerId: InvestigatorId;
  readonly playedDuringOwnerTurn: boolean;
  readonly ownerTurnsEndedSincePlay: number;
}

export interface ActiveRelicEffects {
  readonly skipNextSummoningStep: boolean;
  readonly nextGateSealCostReduction: number;
  readonly strongboxImmunity: StrongboxImmunityState | null;
}

export type LossReason =
  | 'cthulhu_awakened'
  | 'no_cultists_in_supply'
  | 'no_shoggoths_in_supply'
  | 'player_deck_exhausted'
  | 'all_investigators_insane';

export type GameOutcome =
  | { readonly status: 'ongoing' }
  | { readonly status: 'won'; readonly turnNumber: number }
  | { readonly status: 'lost'; readonly reason: LossReason; readonly turnNumber: number };

// ---------------------------------------------------------------------------
// Pending Mid-Resolution Interactive Prompts
// ---------------------------------------------------------------------------

/**
 * Recipient may resolve via `resolve_hand_limit_discard` OR any legal `play_relic`,
 * repeating until `hand.length <= mustReduceTo`.
 */
export interface PendingHandLimitPrompt {
  readonly kind: 'hand_limit_discard';
  readonly investigatorId: InvestigatorId;
  readonly mustReduceTo: number;
}

/**
 * `remainingShoggothsToMove` may contain duplicate `LocationId` entries when 2+
 * Shoggoths occupy the same location; each Shoggoth moves 1 at a time with
 * immediate Sanity rolls upon entering an occupied location.
 */
export interface PendingShoggothTieBreakPrompt {
  readonly kind: 'shoggoth_tie_break';
  readonly shoggothFrom: LocationId;
  readonly candidateNextLocations: readonly LocationId[];
  readonly remainingShoggothsToMove: readonly LocationId[];
  readonly resumeContext: 'summoning_step' | 'hastur_effect';
}

export interface PendingInsaneSanctuaryPrompt {
  readonly kind: 'insane_seal_sanctuary';
  readonly investigatorId: InvestigatorId;
  readonly choices: readonly [SanctuaryLocationId, SanctuaryLocationId];
}

export interface PendingAtlachNachaPrompt {
  readonly kind: 'atlach_nacha_choice';
  readonly pendingInvestigatorIds: readonly InvestigatorId[];
}

export interface PendingShuddeMellPrompt {
  readonly kind: 'shudde_mell_loss';
  readonly totalSanityToLose: number;
}

export interface PendingTsathogguaPrompt {
  readonly kind: 'tsathoggua_discard';
  readonly totalCardsToDiscard: number;
}

export interface PendingFolioOrderPrompt {
  readonly kind: 'bowdoin_folio_order';
  readonly actorId: InvestigatorId;
  readonly peekedCards: readonly PlayerCard[];
  readonly requiresPostSanityRoll: boolean;
}

export interface PendingBetweenDreadRisingPrompt {
  readonly kind: 'between_dread_rising';
  readonly remainingDreadRisingCount: number;
}

export interface PendingBetweenSummoningCardsPrompt {
  readonly kind: 'between_summoning_cards';
  readonly cardsRemainingToDraw: number;
}

export interface PendingPostSummoningWindowPrompt {
  readonly kind: 'post_summoning_window';
}

export interface PendingInsaneIllusionistRelicPrompt {
  readonly kind: 'insane_illusionist_must_play_relic';
  readonly investigatorId: InvestigatorId;
}

export type PendingInteraction =
  | PendingHandLimitPrompt
  | PendingShoggothTieBreakPrompt
  | PendingInsaneSanctuaryPrompt
  | PendingAtlachNachaPrompt
  | PendingShuddeMellPrompt
  | PendingTsathogguaPrompt
  | PendingFolioOrderPrompt
  | PendingBetweenDreadRisingPrompt
  | PendingBetweenSummoningCardsPrompt
  | PendingPostSummoningWindowPrompt
  | PendingInsaneIllusionistRelicPrompt;

/**
 * Resume bookkeeping for multi-step Summoning flows paused by a prompt
 * (e.g. a Shoggoth tie-break, inter-card Relic window, or an Old One choice).
 */
export interface SummoningStepProgress {
  readonly lockedRate: number;
  readonly cardsRemainingToDraw: number;
  readonly revealedThisStep: readonly LocationId[];
  readonly pendingShoggothMoves: number;
  /** True right after drawing a Summoning card until its inter/post-card Relic window runs. */
  readonly awaitingCardWindow?: boolean;
}

/**
 * LIFO continuation frames enabling exact resumption of nested multi-step
 * effects (Dread Rising, Dagon, Shub-Niggurath, Hastur, Ambush, Shoggoth waves,
 * multi-investigator Sanity rolls, hand limits, and Summoning) across prompts.
 */
export type ResolutionContinuation =
  | {
      readonly kind: 'dread_rising_step';
      readonly nextStep: 2 | 3 | 4;
      readonly remainingDreadRisingAfterThis: number;
      readonly activeActorId: InvestigatorId;
    }
  | {
      readonly kind: 'place_cultists';
      readonly locationId: LocationId;
      readonly countRemaining: number;
      readonly source: string;
    }
  | {
      readonly kind: 'dagon_gates';
      readonly remainingGateLocations: readonly LocationId[];
    }
  | {
      readonly kind: 'shub_niggurath_draws';
      readonly remainingDraws: number;
    }
  | {
      readonly kind: 'shoggoth_move_wave';
      readonly remainingShoggothLocations: readonly LocationId[];
      readonly context: 'summoning_step' | 'hastur_effect';
    }
  | {
      readonly kind: 'sanity_rolls';
      readonly rolls: readonly {
        readonly investigatorId: InvestigatorId;
        readonly reason: SanityRollReason;
      }[];
    }
  | {
      readonly kind: 'post_draw_finalize';
      readonly actorId: InvestigatorId;
    }
  | { readonly kind: 'resume_summoning_step' }
  | { readonly kind: 'finish_turn' }
  | {
      readonly kind: 'check_hand_limit';
      readonly investigatorId: InvestigatorId;
    }
  | {
      readonly kind: 'post_sanctuary_arrival';
      readonly investigatorId: InvestigatorId;
      readonly sanctuary: SanctuaryLocationId;
    }
  | {
      readonly kind: 'resume_atlach_nacha';
      readonly pendingInvestigatorIds: readonly InvestigatorId[];
    };

export interface GameState {
  readonly version: 1;
  readonly seed: number;
  readonly rngState: number;
  readonly difficulty: Difficulty;
  readonly turnNumber: number;
  readonly activePlayerIndex: number;
  readonly turnPhase: TurnPhase;
  readonly actionsRemaining: number;
  /** Total paid action points spent by the active investigator this turn (0 at turn start). */
  readonly actionsTakenThisTurn: number;
  /** Bonus action points granted to the active investigator this turn (e.g., +3 from Scrimshaw Idol). */
  readonly bonusActionsThisTurn: number;
  readonly locations: Readonly<Record<LocationId, LocationState>>;
  readonly gates: Readonly<Record<TownId, GateState>>;
  readonly investigators: readonly InvestigatorState[];
  readonly oldOneTrack: readonly OldOneTrackSlot[];
  readonly unusedOldOnes: readonly OldOneId[];
  readonly cultistSupply: number;
  readonly azathothRemovedCultists: number;
  readonly shoggothSupply: number;
  readonly playerDeck: readonly PlayerCard[];
  readonly playerDiscard: readonly HandCard[];
  readonly relicReserve: readonly RelicCard[];
  readonly removedRelics: readonly RelicId[];
  readonly removedDreadRisingCount: number;
  /**
   * Public table memory of the top Player deck cards revealed via Bowdoin Folio
   * (`resolve_folio_order`, or immediate peek when 1 card remains). Always an
   * exact prefix of `playerDeck` (length 0..4); pops element 0 per card drawn.
   */
  readonly knownTopDeck: readonly PlayerCard[];
  /**
   * Total number of cards drawn from `playerDeck` since initial setup
   * (0 after starting hands are dealt; increments by 1 per drawn card).
   */
  readonly totalPlayerDeckDraws: number;
  /**
   * 1-based draw indices (`totalPlayerDeckDraws` after each card draw) at which
   * Dread Rising cards were drawn from `playerDeck` (max length 4).
   */
  readonly dreadRisingDrawIndices: readonly number[];
  readonly summoningDeck: readonly LocationId[];
  readonly summoningDiscard: readonly LocationId[];
  readonly activeRelicEffects: ActiveRelicEffects;
  readonly summoningProgress: SummoningStepProgress | null;
  readonly pendingPromptQueue: readonly PendingInteraction[];
  readonly continuationStack: readonly ResolutionContinuation[];
  readonly outcome: GameOutcome;
  readonly eventSeq: number;
}

// ---------------------------------------------------------------------------
// Relic Play Payloads & Player Actions
// ---------------------------------------------------------------------------

export type RelicPlayPayload =
  | {
      readonly relicId: 'beacon_lamp';
      readonly mode: 'cultists';
      readonly targets: readonly LocationId[];
    }
  | {
      readonly relicId: 'beacon_lamp';
      readonly mode: 'shoggoth';
      readonly targetLocation: LocationId;
    }
  | { readonly relicId: 'beacon_lamp'; readonly mode: 'noop' }
  | { readonly relicId: 'scrimshaw_idol'; readonly mode?: 'extra_actions' | 'noop' }
  | { readonly relicId: 'granite_fetish' }
  | { readonly relicId: 'bowdoin_folio' }
  | { readonly relicId: 'granite_ward_stone'; readonly town: TownId | null }
  | { readonly relicId: 'mariners_sandglass'; readonly cardUid: string | null }
  | { readonly relicId: 'fresnel_lens' }
  | { readonly relicId: 'sigil_of_leng'; readonly targetOldOneId: OldOneId | null }
  | { readonly relicId: 'silver_harbor_key'; readonly to: LocationId }
  | { readonly relicId: 'fog_bell_chime'; readonly mode: 'all_plus_one' }
  | {
      readonly relicId: 'fog_bell_chime';
      readonly mode: 'one_full';
      readonly targetInvestigatorId: InvestigatorId;
    }
  | { readonly relicId: 'caulked_iron_box' }
  | {
      readonly relicId: 'binnacle_mirror';
      readonly myClueUid: string;
      readonly otherInvestigatorId: InvestigatorId;
      readonly theirClueUid: string;
    }
  | { readonly relicId: 'binnacle_mirror'; readonly mode: 'noop' };

export type GameAction =
  | { readonly type: 'walk'; readonly to: LocationId; readonly via?: LocationId }
  | { readonly type: 'take_bus'; readonly to: LocationId; readonly discardCardUid: string }
  | { readonly type: 'correspondent_bus_hop'; readonly to: LocationId }
  | { readonly type: 'use_gate'; readonly to: LocationId }
  | { readonly type: 'defeat_cultist' }
  | { readonly type: 'defeat_shoggoth' }
  | {
      readonly type: 'give_clue';
      readonly toInvestigatorId: InvestigatorId;
      readonly cardUid: string;
    }
  | {
      readonly type: 'take_clue';
      readonly fromInvestigatorId: InvestigatorId;
      readonly cardUid: string;
    }
  | {
      readonly type: 'give_relic';
      readonly actorId: InvestigatorId;
      readonly toInvestigatorId: InvestigatorId;
      readonly cardUid: string;
      readonly asFreeIllusionistAction?: boolean;
    }
  | {
      readonly type: 'take_relic';
      readonly actorId: InvestigatorId;
      readonly fromInvestigatorId: InvestigatorId;
      readonly cardUid: string;
      readonly asFreeIllusionistAction?: boolean;
    }
  | { readonly type: 'seal_gate'; readonly discardCardUids: readonly string[] }
  | {
      readonly type: 'esotericist_move_cultist';
      readonly from: LocationId;
      readonly to: LocationId;
      readonly via?: LocationId;
    }
  | {
      readonly type: 'esotericist_move_shoggoth';
      readonly from: LocationId;
      readonly to: LocationId;
    }
  | {
      readonly type: 'esotericist_insane_move_cultists';
      readonly moves: readonly { readonly from: LocationId; readonly to: LocationId }[];
    }
  | { readonly type: 'correspondent_insane_recover_clue'; readonly cardUid: string }
  | {
      readonly type: 'play_relic';
      readonly actorId: InvestigatorId;
      readonly cardUid: string;
      readonly payload: RelicPlayPayload;
    }
  | { readonly type: 'end_actions' }
  | { readonly type: 'advance_draw' }
  | { readonly type: 'continue_after_dread_rising' }
  | { readonly type: 'advance_summon' }
  | {
      readonly type: 'resolve_hand_limit_discard';
      readonly investigatorId: InvestigatorId;
      readonly cardUid: string;
    }
  | {
      readonly type: 'resolve_shoggoth_tie_break';
      readonly chosenNextLocation: LocationId;
    }
  | {
      readonly type: 'resolve_insane_sanctuary';
      readonly investigatorId: InvestigatorId;
      readonly sanctuary: SanctuaryLocationId;
    }
  | {
      readonly type: 'resolve_atlach_nacha';
      readonly investigatorId: InvestigatorId;
      readonly choice: 'lose_sanity' | 'place_cultist';
    }
  | {
      readonly type: 'resolve_shudde_mell';
      readonly allocations: Readonly<Record<string, number>>;
    }
  | {
      readonly type: 'resolve_tsathoggua';
      readonly discards: readonly {
        readonly investigatorId: InvestigatorId;
        readonly cardUid: string;
      }[];
    }
  | {
      readonly type: 'resolve_folio_order';
      readonly orderedCardUids: readonly string[];
    };

// ---------------------------------------------------------------------------
// Legal Actions & "Why Is This Locked?" Diagnostics
// ---------------------------------------------------------------------------

export type ActionCategory =
  | 'walk'
  | 'take_bus'
  | 'correspondent_bus_hop'
  | 'use_gate'
  | 'defeat_cultist'
  | 'defeat_shoggoth'
  | 'trade_clue'
  | 'trade_relic'
  | 'seal_gate'
  | 'role_ability'
  | 'play_relic'
  | 'end_actions'
  | 'advance_phase'
  | 'resolve_prompt';

export interface LegalAction {
  readonly action: GameAction;
  readonly category: ActionCategory;
  readonly actionCost: number;
  readonly label: string;
  readonly summary: string;
}

export type BlockedReasonCode =
  | 'not_actions_phase'
  | 'pending_interaction_required'
  | 'insufficient_actions'
  | 'ithaqua_must_defeat_cultist_first'
  | 'chauffeur_insane_must_walk_two'
  | 'not_at_bus_stop'
  | 'correspondent_insane_cannot_bus'
  | 'no_clue_cards_for_bus'
  | 'nyarlathotep_blocks_gates'
  | 'not_at_open_gate'
  | 'no_other_open_gate'
  | 'no_cultists_here'
  | 'no_shoggoth_here'
  | 'not_same_location'
  | 'no_matching_town_clue_to_trade'
  | 'illusionist_insane_cannot_give_relic'
  | 'insufficient_matching_clues'
  | 'yig_requires_connected_town_clue'
  | 'gate_already_sealed'
  | 'yog_sothoth_active_player_only'
  | 'relic_actions_phase_only'
  | 'relic_timing_blocked'
  | 'illusionist_insane_must_play_relic_before_end'
  | 'ability_already_used_this_turn'
  | 'no_valid_target'
  | 'game_over';

export interface BlockedActionReason {
  readonly category: ActionCategory;
  readonly code: BlockedReasonCode;
  readonly title: string;
  readonly explanation: string;
  readonly ruleSource: string;
}

// ---------------------------------------------------------------------------
// Atomic Paced Playback Events (Event Resolution Theater)
// ---------------------------------------------------------------------------

export interface InvestigatorSnapshot {
  readonly id: InvestigatorId;
  readonly locationId: LocationId;
  readonly sanity: number;
  readonly isInsane: boolean;
  readonly handCount: number;
}

export interface BoardVisualSnapshot {
  readonly locations: Readonly<Record<LocationId, LocationState>>;
  readonly gates: Readonly<Record<TownId, GateState>>;
  readonly investigators: Readonly<Partial<Record<InvestigatorId, InvestigatorSnapshot>>>;
  readonly cultistSupply: number;
  readonly shoggothSupply: number;
  readonly revealedOldOnesCount: number;
  readonly summoningRate: number;
  readonly actionsRemaining: number;
  readonly turnPhase: TurnPhase;
  readonly outcome: GameOutcome;
}

export type ResolutionEventKind =
  | 'game_setup'
  | 'turn_started'
  | 'investigator_moved'
  | 'cultist_defeated'
  | 'shoggoth_defeated'
  | 'card_traded'
  | 'gate_sealed'
  | 'relic_played'
  | 'relic_gained'
  | 'cards_drawn'
  | 'card_discarded'
  | 'dread_rising_triggered'
  | 'sanity_die_rolled'
  | 'sanity_changed'
  | 'investigator_insane'
  | 'investigator_cured'
  | 'summoning_card_revealed'
  | 'cultist_placed'
  | 'cultist_moved'
  | 'shoggoth_placed'
  | 'shoggoth_moved'
  | 'ward_blocked_spawn'
  | 'rite_of_awakening'
  | 'old_one_awakened'
  | 'old_one_canceled'
  | 'summoning_discard_reshuffled'
  | 'summoning_step_skipped'
  | 'prompt_opened'
  | 'game_won'
  | 'game_lost';

export interface RevealedCardSummary {
  readonly deck: 'player' | 'summoning' | 'relic';
  readonly label: string;
  readonly town?: TownId;
  readonly relicId?: RelicId;
  readonly locationId?: LocationId;
  readonly isDreadRising?: boolean;
  readonly hasShoggothMove?: boolean;
}

export interface ResolutionEvent {
  readonly seq: number;
  readonly kind: ResolutionEventKind;
  readonly severity: 'info' | 'warning' | 'danger' | 'triumph';
  readonly title: string;
  readonly narrative: string;
  readonly actorId?: InvestigatorId;
  readonly affectedLocations: readonly LocationId[];
  readonly affectedRoute?: readonly LocationId[];
  readonly affectedTowns?: readonly TownId[];
  readonly affectedInvestigators?: readonly InvestigatorId[];
  readonly affectedOldOne?: OldOneId;
  readonly affectedRelic?: RelicId;
  readonly sanityDieRoll?: SanityDieFace;
  readonly cardRevealed?: RevealedCardSummary;
  readonly before: BoardVisualSnapshot;
  readonly after: BoardVisualSnapshot;
}

export interface EngineStepResult {
  readonly state: GameState;
  readonly events: readonly ResolutionEvent[];
}
