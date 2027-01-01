/**
 * Core domain types for Isles of Casco (100% Base 3-4 Player 5th Edition
 * mechanically isomorphic rules engine).
 *
 * Every state, action, prompt, event, and history record is strictly
 * JSON-serializable (no Map, Set, Date, or class instances) to guarantee
 * bit-exact deterministic replay, host-authoritative WebRTC sync with
 * per-viewer hidden-hand redaction, and 1:1 Numba RL simulator parity.
 */

import type { DieFace } from './rng';

// ---------------------------------------------------------------------------
// Primitive & Persistent Identifiers
// ---------------------------------------------------------------------------

export type ResourceId = 'timber' | 'granite' | 'wool' | 'wheat' | 'iron';

export type TerrainId = ResourceId | 'barren';

export type HarborType = 'generic' | ResourceId;

export type DevCardType =
  | 'coast_guard'
  | 'maritime_charter'
  | 'road_works'
  | 'bountiful_catch'
  | 'harbor_monopoly';

export type PlayableDevCardType = Exclude<DevCardType, 'maritime_charter'>;

export type BuildingKind = 'outpost' | 'port_city';

export type PlayerIndex = 0 | 1 | 2 | 3;

export type PlayerCount = 2 | 3 | 4;

export type OfficialPlayerCount = 3 | 4;

export type PlayerColorId = 'crimson' | 'navy' | 'ochre' | 'ivory';

export type BoardLayout = 'beginner' | 'variable';

export type HexSide = 'NE' | 'E' | 'SE' | 'SW' | 'W' | 'NW';

export type CatanPhase =
  | 'setup_round_1'
  | 'setup_round_2'
  | 'pre_roll'
  | 'main'
  | 'finished';

export type HexPersistentId =
  | 'H00' | 'H01' | 'H02' | 'H03' | 'H04' | 'H05' | 'H06'
  | 'H07' | 'H08' | 'H09' | 'H10' | 'H11' | 'H12' | 'H13'
  | 'H14' | 'H15' | 'H16' | 'H17' | 'H18';

export type VertexPersistentId = `V${string}`;

export type EdgePersistentId = `E${string}`;

export type HarborPersistentId =
  | 'P0' | 'P1' | 'P2' | 'P3' | 'P4' | 'P5' | 'P6' | 'P7' | 'P8';

export type ResourcePersistentId = 'RES0' | 'RES1' | 'RES2' | 'RES3' | 'RES4';

export type DevCardPersistentId = 'DEV0' | 'DEV1' | 'DEV2' | 'DEV3' | 'DEV4';

export type PlayerPersistentId = 'PL0' | 'PL1' | 'PL2' | 'PL3';

export type CatanPersistentEntityKind =
  | 'hex'
  | 'vertex'
  | 'edge'
  | 'harbor'
  | 'resource'
  | 'dev_card'
  | 'player';

export type CatanPersistentEntityId =
  | HexPersistentId
  | VertexPersistentId
  | EdgePersistentId
  | HarborPersistentId
  | ResourcePersistentId
  | DevCardPersistentId
  | PlayerPersistentId;

export interface CatanPersistentEntityRecord {
  readonly persistentId: CatanPersistentEntityId;
  readonly kind: CatanPersistentEntityKind;
  readonly canonicalIndex: number;
  readonly engineId: string;
}

// ---------------------------------------------------------------------------
// Resource & Catalog Structures
// ---------------------------------------------------------------------------

export interface ResourceCounts {
  readonly timber: number;
  readonly granite: number;
  readonly wool: number;
  readonly wheat: number;
  readonly iron: number;
}

export interface ResourceDisplayMetadata {
  readonly id: ResourceId;
  readonly persistentId: ResourcePersistentId;
  readonly displayName: string;
  readonly terrainName: string;
}

export interface DevCardDisplayMetadata {
  readonly id: DevCardType;
  readonly persistentId: DevCardPersistentId;
  readonly displayName: string;
  readonly shortDescription: string;
}

// ---------------------------------------------------------------------------
// Static Board Topology
// ---------------------------------------------------------------------------

export interface StaticHexTopology {
  readonly index: number;
  readonly persistentId: HexPersistentId;
  readonly q: number;
  readonly r: number;
  readonly s: number;
  /** Unit-radius (R=1) SVG pixel center (y-down). */
  readonly pixelX: number;
  readonly pixelY: number;
  /** Six corner vertex indices clockwise from North (N, NE, SE, S, SW, NW). */
  readonly vertexIndices: readonly [number, number, number, number, number, number];
  /** Six side edge indices clockwise from NE (NE, E, SE, SW, W, NW). */
  readonly edgeIndices: readonly [number, number, number, number, number, number];
  /** Adjacent land hex indices in clockwise direction order (NE, E, SE, SW, W, NW). */
  readonly neighborHexIndices: readonly number[];
}

export interface StaticVertexTopology {
  readonly index: number;
  readonly persistentId: VertexPersistentId;
  /** Exact integer lattice coordinate eliminating floating-point rounding drift. */
  readonly latticeX: number;
  readonly latticeY: number;
  /** Unit-radius (R=1) SVG pixel coordinate (y-down). */
  readonly pixelX: number;
  readonly pixelY: number;
  readonly adjacentVertexIndices: readonly number[];
  readonly incidentEdgeIndices: readonly number[];
  readonly adjacentHexIndices: readonly number[];
  readonly harborIndex: number | null;
}

export interface StaticEdgeTopology {
  readonly index: number;
  readonly persistentId: EdgePersistentId;
  readonly vertices: readonly [number, number];
  readonly adjacentHexIndices: readonly number[];
  readonly isCoastal: boolean;
  readonly harborIndex: number | null;
}

export interface StaticHarborTopology {
  readonly index: number;
  readonly persistentId: HarborPersistentId;
  readonly hexIndex: number;
  readonly side: HexSide;
  readonly edgeIndex: number;
  readonly vertices: readonly [number, number];
  readonly seaHex: readonly [number, number];
  readonly beginnerType: HarborType;
}

export interface CatanBoardTopology {
  readonly orientation: 'pointy_top';
  readonly hexes: readonly StaticHexTopology[];
  readonly vertices: readonly StaticVertexTopology[];
  readonly edges: readonly StaticEdgeTopology[];
  readonly harbors: readonly StaticHarborTopology[];
  /** Official 6 counter-clockwise inward spirals starting from the 6 outer corners. */
  readonly spiralOrders: readonly (readonly number[])[];
}

// ---------------------------------------------------------------------------
// Runtime Game State Structures
// ---------------------------------------------------------------------------

export interface HexState {
  readonly index: number;
  readonly persistentId: HexPersistentId;
  readonly terrain: TerrainId;
  readonly numberToken: number | null;
}

export interface HarborState {
  readonly index: number;
  readonly persistentId: HarborPersistentId;
  readonly type: HarborType;
  readonly hexIndex: number;
  readonly side: HexSide;
  readonly edgeIndex: number;
  readonly vertices: readonly [number, number];
  readonly seaHex: readonly [number, number];
}

export interface VertexBuilding {
  readonly owner: PlayerIndex;
  readonly kind: BuildingKind;
}

export interface CatanDevCard {
  readonly id: string;
  readonly type: DevCardType;
  readonly boughtTurn: number;
}

export interface CatanPlayerState {
  readonly seatIndex: PlayerIndex;
  readonly persistentId: PlayerPersistentId;
  readonly displayName: string;
  readonly color: PlayerColorId;
  /** PRIVATE to owning seat (redacted for opponents & spectators in network views). */
  readonly resources: ResourceCounts;
  /** PUBLIC total number of resource cards currently in hand. */
  readonly resourceCount: number;
  /** PRIVATE to owning seat (winner's maritime_charter cards revealed on win). */
  readonly unplayedDevCards: readonly CatanDevCard[];
  /** PUBLIC count of unplayed development cards held. */
  readonly unplayedDevCount: number;
  /** PUBLIC ordered list of played active development cards. */
  readonly playedDevCards: readonly PlayableDevCardType[];
  /** PUBLIC count of played Coast Guard (Knight) cards. */
  readonly playedKnights: number;
  readonly roadsBuilt: number;
  readonly outpostsBuilt: number;
  readonly citiesBuilt: number;
  readonly longestRoadLength: number;
  readonly hasLongestRoad: boolean;
  readonly hasLargestArmy: boolean;
  /** Unique harbor types currently owned by this player, in canonical order. */
  readonly harbors: readonly HarborType[];
  /** PUBLIC victory points (buildings + awards; excludes unrevealed VP dev cards). */
  readonly publicVictoryPoints: number;
}

export interface CatanTradeResponse {
  readonly playerIndex: PlayerIndex;
  readonly status: 'accepted' | 'declined' | 'countered';
  /** Terms from active proposer's perspective: proposer gives `give`, receives `want`. */
  readonly give: ResourceCounts;
  readonly want: ResourceCounts;
}

export interface CatanTradeOffer {
  readonly proposerIndex: PlayerIndex;
  readonly give: ResourceCounts;
  readonly want: ResourceCounts;
  readonly targetPlayerIndex: PlayerIndex | null;
  readonly pendingResponders: readonly PlayerIndex[];
  readonly responses: readonly CatanTradeResponse[];
}

export type CatanPendingPrompt =
  | {
      readonly kind: 'setup_outpost';
      readonly playerIndex: PlayerIndex;
    }
  | {
      readonly kind: 'setup_road';
      readonly playerIndex: PlayerIndex;
      readonly anchorVertex: number;
    }
  | {
      readonly kind: 'discard_seven';
      readonly playerIndex: PlayerIndex;
      readonly remaining: number;
      readonly requiredTotal: number;
    }
  | {
      readonly kind: 'move_robber';
      readonly playerIndex: PlayerIndex;
      readonly returnPhase: 'pre_roll' | 'main';
      readonly reason: 'seven' | 'coast_guard';
    }
  | {
      readonly kind: 'steal_resource';
      readonly playerIndex: PlayerIndex;
      readonly hexIndex: number;
      readonly victims: readonly PlayerIndex[];
      readonly returnPhase: 'pre_roll' | 'main';
    }
  | {
      readonly kind: 'road_building';
      readonly playerIndex: PlayerIndex;
      readonly roadsRemaining: number;
      readonly returnPhase: 'pre_roll' | 'main';
    }
  | {
      readonly kind: 'year_of_plenty';
      readonly playerIndex: PlayerIndex;
      readonly picksRemaining: number;
      readonly returnPhase: 'pre_roll' | 'main';
    }
  | {
      readonly kind: 'trade_response';
      readonly playerIndex: PlayerIndex;
      readonly offer: CatanTradeOffer;
    }
  | {
      readonly kind: 'trade_confirm';
      readonly playerIndex: PlayerIndex;
      readonly offer: CatanTradeOffer;
    };

export type CatanOutcome =
  | { readonly status: 'ongoing' }
  | {
      readonly status: 'won';
      readonly winnerIndex: PlayerIndex;
      readonly reason: 'victory_points';
      readonly revealedVpCards: number;
    };

export interface DiceRollRecord {
  readonly die1: DieFace;
  readonly die2: DieFace;
  readonly sum: number;
}

/**
 * Strictly public, zero-leakage event summary retained in a fixed-cap ring
 * buffer on `CatanGameState` so card-counting featurizers (TS & Numba) and
 * reconnected peers have identical public memory without ever exposing private
 * hands, stolen resource identities, or hidden dev card draws.
 */
export type CatanPublicHistoryEntry =
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'roll';
      readonly actorIndex: PlayerIndex;
      readonly die1: DieFace;
      readonly die2: DieFace;
      readonly sum: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'production';
      readonly actorIndex: PlayerIndex;
      readonly sum: number;
      readonly gainedByPlayer: readonly ResourceCounts[];
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'discard';
      readonly actorIndex: PlayerIndex;
      readonly resource: ResourceId;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'robber_move';
      readonly actorIndex: PlayerIndex;
      readonly toHexIndex: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'robber_steal';
      readonly actorIndex: PlayerIndex;
      readonly victimIndex: PlayerIndex;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'maritime_trade';
      readonly actorIndex: PlayerIndex;
      readonly giveResource: ResourceId;
      readonly giveAmount: number;
      readonly receiveResource: ResourceId;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'domestic_trade';
      readonly actorIndex: PlayerIndex;
      readonly partnerIndex: PlayerIndex;
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'build';
      readonly actorIndex: PlayerIndex;
      readonly structure: 'road' | 'outpost' | 'port_city';
      readonly targetIndex: number;
      readonly free: boolean;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'buy_dev_card';
      readonly actorIndex: PlayerIndex;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'play_dev_card';
      readonly actorIndex: PlayerIndex;
      readonly cardType: PlayableDevCardType;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'year_of_plenty';
      readonly actorIndex: PlayerIndex;
      readonly resource: ResourceId;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'harbor_monopoly';
      readonly actorIndex: PlayerIndex;
      readonly resource: ResourceId;
      readonly totalStolen: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly kind: 'victory';
      readonly actorIndex: PlayerIndex;
      readonly totalVictoryPoints: number;
    };

export interface CatanGameState {
  readonly version: 1;
  readonly seed: number;
  /** HOST-ONLY PRNG state (redacted to 0 for non-host clients). */
  readonly rngState: number;
  readonly boardLayout: BoardLayout;
  readonly playerCount: PlayerCount;
  readonly victoryPointsToWin: number;
  readonly turnNumber: number;
  readonly phase: CatanPhase;
  readonly activePlayerIndex: PlayerIndex;
  readonly hexes: readonly HexState[];
  readonly harbors: readonly HarborState[];
  readonly vertices: readonly (VertexBuilding | null)[];
  readonly edges: readonly (PlayerIndex | null)[];
  readonly robberHexIndex: number;
  readonly bank: ResourceCounts;
  /** HOST-ONLY ordered development deck (index 0 = next card drawn; redacted to [] for clients). */
  readonly devDeck: readonly DevCardType[];
  /** PUBLIC remaining card count in the development deck. */
  readonly devDeckRemaining: number;
  readonly nextDevCardSerial: number;
  readonly players: readonly CatanPlayerState[];
  readonly longestRoadOwner: PlayerIndex | null;
  readonly longestRoadLength: number;
  readonly largestArmyOwner: PlayerIndex | null;
  readonly largestArmySize: number;
  readonly devCardPlayedThisTurn: boolean;
  readonly domesticTradeOffersThisTurn: number;
  readonly lastRoll: DiceRollRecord | null;
  readonly promptQueue: readonly CatanPendingPrompt[];
  readonly outcome: CatanOutcome;
  readonly eventSeq: number;
  /** Strictly public zero-leakage history ring buffer. */
  readonly publicHistory: readonly CatanPublicHistoryEntry[];
}

// ---------------------------------------------------------------------------
// Setup Configuration
// ---------------------------------------------------------------------------

export interface CatanPlayerSetup {
  readonly seatIndex: PlayerIndex;
  readonly displayName: string;
  readonly color?: PlayerColorId;
}

export interface CatanSetupConfig {
  readonly seed: number;
  readonly playerCount: PlayerCount;
  readonly boardLayout?: BoardLayout;
  readonly players?: readonly CatanPlayerSetup[];
  readonly victoryPointsToWin?: number;
}

// ---------------------------------------------------------------------------
// Canonical 24-Action Discriminated Union
// ---------------------------------------------------------------------------

export type CatanAction =
  | { readonly type: 'place_setup_outpost'; readonly vertexIndex: number }
  | { readonly type: 'place_setup_road'; readonly edgeIndex: number }
  | { readonly type: 'roll_dice' }
  | { readonly type: 'discard_resource'; readonly resource: ResourceId }
  | { readonly type: 'move_robber'; readonly hexIndex: number }
  | { readonly type: 'steal_resource'; readonly victimIndex: PlayerIndex }
  | {
      readonly type: 'maritime_trade';
      readonly giveResource: ResourceId;
      readonly receiveResource: ResourceId;
    }
  | {
      readonly type: 'propose_trade';
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
      readonly targetPlayerIndex?: PlayerIndex | null;
    }
  | { readonly type: 'accept_trade' }
  | { readonly type: 'decline_trade' }
  | {
      readonly type: 'counter_trade';
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
    }
  | { readonly type: 'confirm_trade'; readonly partnerIndex: PlayerIndex }
  | { readonly type: 'cancel_trade' }
  | { readonly type: 'build_road'; readonly edgeIndex: number }
  | { readonly type: 'build_outpost'; readonly vertexIndex: number }
  | { readonly type: 'build_city'; readonly vertexIndex: number }
  | { readonly type: 'buy_dev_card' }
  | { readonly type: 'play_coast_guard' }
  | { readonly type: 'play_road_works' }
  | { readonly type: 'place_road_building_road'; readonly edgeIndex: number }
  | { readonly type: 'play_bountiful_catch' }
  | { readonly type: 'take_year_of_plenty_resource'; readonly resource: ResourceId }
  | { readonly type: 'play_harbor_monopoly'; readonly resource: ResourceId }
  | { readonly type: 'end_turn' };

export type CatanActionType = CatanAction['type'];

// ---------------------------------------------------------------------------
// Rich Visual & Audio Event Beats
// ---------------------------------------------------------------------------

export interface HexProductionPayout {
  readonly playerIndex: PlayerIndex;
  readonly vertexIndex: number;
  readonly buildingKind: BuildingKind;
  readonly amount: number;
}

export interface HexProductionRecord {
  readonly hexIndex: number;
  readonly resource: ResourceId;
  readonly payouts: readonly HexProductionPayout[];
}

export interface BankShortageRecord {
  readonly resource: ResourceId;
  readonly totalOwed: number;
  readonly bankAvailable: number;
  readonly recipientCount: number;
  readonly soleRecipientIndex: PlayerIndex | null;
  readonly soleRecipientGrant: number;
}

export type CatanEvent =
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'game_started';
      readonly seed: number;
      readonly playerCount: PlayerCount;
      readonly boardLayout: BoardLayout;
      readonly robberHexIndex: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'setup_outpost_placed';
      readonly playerIndex: PlayerIndex;
      readonly vertexIndex: number;
      readonly round: 1 | 2;
      readonly startingResources: ResourceCounts;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'setup_road_placed';
      readonly playerIndex: PlayerIndex;
      readonly edgeIndex: number;
      readonly round: 1 | 2;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'dice_rolled';
      readonly playerIndex: PlayerIndex;
      readonly die1: DieFace;
      readonly die2: DieFace;
      readonly sum: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'resources_produced';
      readonly sum: number;
      readonly perHex: readonly HexProductionRecord[];
      readonly totalsByPlayer: readonly ResourceCounts[];
      readonly shortages: readonly BankShortageRecord[];
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'seven_rolled';
      readonly playerIndex: PlayerIndex;
      readonly discardQueue: readonly {
        readonly playerIndex: PlayerIndex;
        readonly count: number;
      }[];
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'resource_discarded';
      readonly playerIndex: PlayerIndex;
      readonly resource: ResourceId;
      readonly remaining: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'robber_moved';
      readonly playerIndex: PlayerIndex;
      readonly fromHexIndex: number;
      readonly toHexIndex: number;
      readonly reason: 'seven' | 'coast_guard';
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'robber_stole';
      readonly thiefIndex: PlayerIndex;
      readonly victimIndex: PlayerIndex;
      readonly hexIndex: number;
      /** PRIVATE: visible ONLY to thiefIndex & victimIndex; redacted to `null` for others. */
      readonly stolenResource: ResourceId | null;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'maritime_trade_completed';
      readonly playerIndex: PlayerIndex;
      readonly giveResource: ResourceId;
      readonly giveAmount: number;
      readonly receiveResource: ResourceId;
      readonly receiveAmount: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'trade_proposed';
      readonly proposerIndex: PlayerIndex;
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
      readonly targetPlayerIndex: PlayerIndex | null;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'trade_responded';
      readonly responderIndex: PlayerIndex;
      readonly status: 'accepted' | 'declined' | 'countered';
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'trade_completed';
      readonly proposerIndex: PlayerIndex;
      readonly partnerIndex: PlayerIndex;
      readonly give: ResourceCounts;
      readonly want: ResourceCounts;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'trade_cancelled';
      readonly proposerIndex: PlayerIndex;
      readonly reason: 'all_declined' | 'cancelled_by_proposer';
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'road_built';
      readonly playerIndex: PlayerIndex;
      readonly edgeIndex: number;
      readonly free: boolean;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'outpost_built';
      readonly playerIndex: PlayerIndex;
      readonly vertexIndex: number;
      readonly harborGained: HarborType | null;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'city_built';
      readonly playerIndex: PlayerIndex;
      readonly vertexIndex: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'dev_card_bought';
      readonly playerIndex: PlayerIndex;
      /** PRIVATE: visible ONLY to playerIndex; redacted to `null` for others. */
      readonly cardType: DevCardType | null;
      readonly devDeckRemaining: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'dev_card_played';
      readonly playerIndex: PlayerIndex;
      readonly cardType: PlayableDevCardType;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'year_of_plenty_taken';
      readonly playerIndex: PlayerIndex;
      readonly resource: ResourceId;
      readonly picksRemaining: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'harbor_monopoly_resolved';
      readonly playerIndex: PlayerIndex;
      readonly resource: ResourceId;
      readonly totalStolen: number;
      readonly fromPlayers: readonly {
        readonly playerIndex: PlayerIndex;
        readonly count: number;
      }[];
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'longest_road_changed';
      readonly previousOwner: PlayerIndex | null;
      readonly newOwner: PlayerIndex | null;
      readonly newLength: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'largest_army_changed';
      readonly previousOwner: PlayerIndex | null;
      readonly newOwner: PlayerIndex | null;
      readonly newSize: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'turn_ended';
      readonly previousPlayerIndex: PlayerIndex;
      readonly nextPlayerIndex: PlayerIndex;
      readonly nextTurnNumber: number;
    }
  | {
      readonly seq: number;
      readonly turnNumber: number;
      readonly type: 'victory';
      readonly winnerIndex: PlayerIndex;
      readonly totalVictoryPoints: number;
      readonly revealedVpCards: number;
    };

export interface CatanTransitionResult {
  readonly state: CatanGameState;
  readonly events: readonly CatanEvent[];
}
