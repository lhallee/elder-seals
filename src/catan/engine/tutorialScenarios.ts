/**
 * Curated, deterministic, strictly `assertInvariants`-valid Tutorial Mode
 * scenarios for Isles of Casco.
 *
 * Intentionally NOT re-exported from `src/catan/engine/index.ts` so Tutorial
 * Mode stays lazy-loaded (`0 KB` cold bundle overhead).
 */

import { evaluateLongestRoadAward } from './board';
import {
  BANK_SUPPLY_PER_RESOURCE,
  createResourceCounts,
  FULL_DEV_CARD_POOL,
  subtractResources,
  totalResources,
} from './catalog';
import {
  assertInvariants,
  computePublicVictoryPoints,
  getPlayerHarbors,
} from './invariants';
import { RESOURCE_IDS } from './persistentIds';
import { createCatanGame } from './resolver';
import { roll2d6 } from './rng';
import type {
  CatanAction,
  CatanDevCard,
  CatanGameState,
  CatanPhase,
  CatanPlayerSetup,
  DevCardType,
  PlayableDevCardType,
  PlayerCount,
  PlayerIndex,
  ResourceCounts,
  VertexBuilding,
} from './types';

export type CatanTutorialModuleId = 'm1' | 'm2' | 'm3';

export type CatanTutorialScenarioId =
  | 'catan_tut_m1_ui'
  | 'catan_tut_m2_1_setup'
  | 'catan_tut_m2_2_production'
  | 'catan_tut_m2_3_robber'
  | 'catan_tut_m2_4_trading'
  | 'catan_tut_m2_5_building'
  | 'catan_tut_m2_6_dev_and_awards'
  | 'catan_tut_m3_1_opening'
  | 'catan_tut_m3_2_midgame'
  | 'catan_tut_m3_3_endgame';

export const CATAN_TUTORIAL_SCENARIO_IDS: readonly CatanTutorialScenarioId[] = Object.freeze([
  'catan_tut_m1_ui',
  'catan_tut_m2_1_setup',
  'catan_tut_m2_2_production',
  'catan_tut_m2_3_robber',
  'catan_tut_m2_4_trading',
  'catan_tut_m2_5_building',
  'catan_tut_m2_6_dev_and_awards',
  'catan_tut_m3_1_opening',
  'catan_tut_m3_2_midgame',
  'catan_tut_m3_3_endgame',
]);

export interface CatanTutorialScenario {
  readonly id: CatanTutorialScenarioId;
  readonly module: CatanTutorialModuleId;
  readonly playerCount: PlayerCount;
  readonly title: string;
  readonly summary: string;
  readonly coachingTip: string;
  readonly state: CatanGameState;
  /** Verified deterministic legal action sequence demonstrating the scenario's target mechanic. */
  readonly expectedScriptedActions: readonly CatanAction[];
}

// ---------------------------------------------------------------------------
// Deterministic Invariant-Safe Scenario Builder
// ---------------------------------------------------------------------------

function findRngForDiceSum(targetSum: number, startRng = 1): number {
  for (let s = startRng; s < 50000; s += 1) {
    if (roll2d6(s).sum === targetSum) {
      return s;
    }
  }
  throw new Error(`Could not find Mulberry32 rngState rolling sum ${String(targetSum)}`);
}

interface ScenarioPatch {
  readonly playerCount: PlayerCount;
  readonly phase: CatanPhase;
  readonly activePlayerIndex?: PlayerIndex;
  readonly turnNumber?: number;
  readonly robberHexIndex?: number;
  readonly rngState?: number;
  readonly outposts?: Partial<Record<PlayerIndex, readonly number[]>>;
  readonly cities?: Partial<Record<PlayerIndex, readonly number[]>>;
  readonly roads?: Partial<Record<PlayerIndex, readonly number[]>>;
  readonly hands?: Partial<Record<PlayerIndex, Partial<ResourceCounts>>>;
  readonly unplayedDevCards?: Partial<
    Record<PlayerIndex, readonly { readonly type: DevCardType; readonly boughtTurn: number }[]>
  >;
  readonly playedKnights?: Partial<Record<PlayerIndex, number>>;
  readonly devDeckTop?: readonly DevCardType[];
  readonly longestRoadOwner?: PlayerIndex | null;
  readonly largestArmyOwner?: PlayerIndex | null;
}

function buildCuratedState(patch: ScenarioPatch): CatanGameState {
  const defaultPlayers: readonly CatanPlayerSetup[] = [
    { seatIndex: 0, displayName: 'You (Captain)', color: 'crimson' },
    { seatIndex: 1, displayName: 'Capt. Winslow', color: 'navy' },
    { seatIndex: 2, displayName: 'Capt. Abbott', color: 'ochre' },
    { seatIndex: 3, displayName: 'Capt. Lowell', color: 'ivory' },
  ];
  const base = createCatanGame({
    seed: 1848,
    playerCount: patch.playerCount,
    boardLayout: 'beginner',
    players: defaultPlayers.slice(0, patch.playerCount),
  }).state;

  const vertices: (VertexBuilding | null)[] = Array.from({ length: 54 }, () => null);
  const edges: (PlayerIndex | null)[] = Array.from({ length: 72 }, () => null);

  for (let p = 0; p < patch.playerCount; p += 1) {
    const seat = p as PlayerIndex;
    for (const v of patch.outposts?.[seat] ?? []) {
      vertices[v] = { owner: seat, kind: 'outpost' };
    }
    for (const v of patch.cities?.[seat] ?? []) {
      vertices[v] = { owner: seat, kind: 'port_city' };
    }
    for (const e of patch.roads?.[seat] ?? []) {
      edges[e] = seat;
    }
  }

  // Exact Bank + Hands conservation
  let bank = createResourceCounts({
    timber: BANK_SUPPLY_PER_RESOURCE,
    granite: BANK_SUPPLY_PER_RESOURCE,
    wool: BANK_SUPPLY_PER_RESOURCE,
    wheat: BANK_SUPPLY_PER_RESOURCE,
    iron: BANK_SUPPLY_PER_RESOURCE,
  });
  const hands: ResourceCounts[] = [];
  for (let p = 0; p < patch.playerCount; p += 1) {
    const h = createResourceCounts(patch.hands?.[p as PlayerIndex]);
    hands.push(h);
    bank = subtractResources(bank, h);
  }
  for (const r of RESOURCE_IDS) {
    if (bank[r] < 0) {
      throw new Error(`Tutorial scenario hand sum exceeded 19 for ${r}`);
    }
  }

  // Exact 25-card Dev Deck conservation
  const pool = [...FULL_DEV_CARD_POOL];
  const removeFromPool = (dt: DevCardType): void => {
    const idx = pool.indexOf(dt);
    if (idx < 0) {
      throw new Error(`Tutorial scenario exceeded 25-card pool for ${dt}`);
    }
    pool.splice(idx, 1);
  };

  let serial = 1;
  const unplayedByPlayer: CatanDevCard[][] = [];
  const playedByPlayer: PlayableDevCardType[][] = [];
  for (let p = 0; p < patch.playerCount; p += 1) {
    const seat = p as PlayerIndex;
    const unplayed: CatanDevCard[] = [];
    for (const c of patch.unplayedDevCards?.[seat] ?? []) {
      removeFromPool(c.type);
      unplayed.push({ id: `tut_dev_${String(serial)}`, type: c.type, boughtTurn: c.boughtTurn });
      serial += 1;
    }
    unplayedByPlayer.push(unplayed);

    const kCount = patch.playedKnights?.[seat] ?? 0;
    const played: PlayableDevCardType[] = [];
    for (let k = 0; k < kCount; k += 1) {
      removeFromPool('coast_guard');
      played.push('coast_guard');
    }
    playedByPlayer.push(played);
  }

  const deckTop: DevCardType[] = [];
  for (const dt of patch.devDeckTop ?? []) {
    removeFromPool(dt);
    deckTop.push(dt);
  }
  const devDeck: readonly DevCardType[] = [...deckTop, ...pool];

  // Recompute awards cleanly
  const lrEval = evaluateLongestRoadAward(
    vertices,
    edges,
    patch.playerCount,
    patch.longestRoadOwner ?? null,
  );

  let largestArmyOwner: PlayerIndex | null = patch.largestArmyOwner ?? null;
  let largestArmySize = 0;
  if (largestArmyOwner !== null) {
    largestArmySize = playedByPlayer[largestArmyOwner]!.length;
  } else {
    let bestK = 2;
    for (let p = 0; p < patch.playerCount; p += 1) {
      const k = playedByPlayer[p]!.length;
      if (k > bestK) {
        bestK = k;
        largestArmyOwner = p as PlayerIndex;
        largestArmySize = k;
      }
    }
  }

  const players = base.players.map((pl, idx) => {
    const seat = idx as PlayerIndex;
    const outpostsBuilt = vertices.filter((b) => b?.owner === seat && b.kind === 'outpost').length;
    const citiesBuilt = vertices.filter((b) => b?.owner === seat && b.kind === 'port_city').length;
    const roadsBuilt = edges.filter((e) => e === seat).length;
    const hasLongestRoad = lrEval.owner === seat;
    const hasLargestArmy = largestArmyOwner === seat;
    const harbors = getPlayerHarbors(vertices, base.harbors, seat);
    const res = hands[idx]!;
    const unplayed = unplayedByPlayer[idx]!;
    const played = playedByPlayer[idx]!;
    return {
      ...pl,
      resources: res,
      resourceCount: totalResources(res),
      unplayedDevCards: unplayed,
      unplayedDevCount: unplayed.length,
      playedDevCards: played,
      playedKnights: played.length,
      roadsBuilt,
      outpostsBuilt,
      citiesBuilt,
      longestRoadLength: lrEval.lengthsByPlayer[idx]!,
      hasLongestRoad,
      hasLargestArmy,
      harbors,
      publicVictoryPoints: computePublicVictoryPoints(
        outpostsBuilt,
        citiesBuilt,
        hasLongestRoad,
        hasLargestArmy,
      ),
    };
  });

  const activePlayerIndex = patch.activePlayerIndex ?? 0;
  const isSetup = patch.phase === 'setup_round_1' || patch.phase === 'setup_round_2';
  const state: CatanGameState = {
    ...base,
    rngState: patch.rngState ?? base.rngState,
    turnNumber: patch.turnNumber ?? (isSetup ? 0 : 6),
    phase: patch.phase,
    activePlayerIndex,
    vertices,
    edges,
    robberHexIndex: patch.robberHexIndex ?? base.robberHexIndex,
    bank,
    devDeck,
    devDeckRemaining: devDeck.length,
    nextDevCardSerial: serial,
    players,
    longestRoadOwner: lrEval.owner,
    longestRoadLength: lrEval.length,
    largestArmyOwner,
    largestArmySize,
    promptQueue: isSetup ? [{ kind: 'setup_outpost', playerIndex: activePlayerIndex }] : [],
  };

  assertInvariants(state);
  return state;
}

// ---------------------------------------------------------------------------
// Curated Scenario Definitions
// ---------------------------------------------------------------------------

function buildScenarioById(id: CatanTutorialScenarioId): CatanTutorialScenario {
  switch (id) {
    case 'catan_tut_m1_ui':
      return {
        id,
        module: 'm1',
        playerCount: 3,
        title: 'Module 1: Charting Casco Bay (UI Mastery)',
        summary:
          'Inspect hex yields, red 6/8 probability pips, coastal 2:1 & 3:1 wharves, your private hand, and the build controls.',
        coachingTip:
          'Red 6 and 8 tokens carry 5 probability pips (5/36 odds). Your hand and unplayed Charters stay hidden from rivals.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'main',
          turnNumber: 4,
          outposts: { 0: [12, 34], 1: [14, 40], 2: [24, 46] },
          roads: { 0: [12, 41], 1: [15, 57], 2: [29, 61] },
          hands: {
            0: { timber: 2, granite: 1, wool: 1, wheat: 1, iron: 0 },
            1: { timber: 1, granite: 0, wool: 2, wheat: 0, iron: 1 },
            2: { timber: 0, granite: 1, wool: 0, wheat: 2, iron: 1 },
          },
        }),
        expectedScriptedActions: [{ type: 'build_road', edgeIndex: 13 }, { type: 'end_turn' }],
      };

    case 'catan_tut_m2_1_setup':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.1: Opening Snake Draft & Distance Rule',
        summary:
          'Place your opening Outposts at least 2 edges apart from every other building; your 2nd Outpost immediately harvests 1 card from each touching terrain hex.',
        coachingTip:
          'Target 3-hex intersections with diverse resources and high pip totals (10-13 pips).',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'setup_round_1',
          turnNumber: 0,
        }),
        expectedScriptedActions: [
          { type: 'place_setup_outpost', vertexIndex: 12 },
          { type: 'place_setup_road', edgeIndex: 12 },
        ],
      };

    case 'catan_tut_m2_2_production':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.2: Rolling 2d6 & Coastal Production',
        summary:
          'Every roll other than 7 triggers all unblocked hexes matching the sum: Outposts harvest 1 card and Port Cities harvest 2.',
        coachingTip:
          'If the Bank lacks enough cards for multiple players on one resource, nobody gets that resource; if only one player is owed, they take what remains.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'pre_roll',
          turnNumber: 5,
          rngState: findRngForDiceSum(6),
          outposts: { 0: [8], 1: [40] },
          cities: { 0: [18] },
          roads: { 0: [7, 20], 1: [57] },
        }),
        expectedScriptedActions: [{ type: 'roll_dice' }, { type: 'end_turn' }],
      };

    case 'catan_tut_m2_3_robber':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.3: Rolling 7 & The Brigand Raid',
        summary:
          'When a 7 is rolled, anyone holding more than 7 cards discards half (rounded down), then the roller moves the Brigand to a new hex and steals 1 random card from an adjacent rival.',
        coachingTip:
          'Stay at or below 7 cards before ending your turn so a 7-roll never strips half your hand.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'pre_roll',
          turnNumber: 7,
          robberHexIndex: 9,
          rngState: findRngForDiceSum(7),
          outposts: { 0: [16], 1: [8], 2: [40] },
          roads: { 0: [24], 1: [7], 2: [57] },
          hands: {
            0: { timber: 4, granite: 4, wool: 0, wheat: 0, iron: 0 },
            1: { timber: 0, granite: 0, wool: 0, wheat: 3, iron: 0 },
            2: { timber: 0, granite: 0, wool: 2, wheat: 0, iron: 0 },
          },
        }),
        expectedScriptedActions: [
          { type: 'roll_dice' },
          { type: 'discard_resource', resource: 'timber' },
          { type: 'discard_resource', resource: 'timber' },
          { type: 'discard_resource', resource: 'granite' },
          { type: 'discard_resource', resource: 'granite' },
          { type: 'move_robber', hexIndex: 4 },
        ],
      };

    case 'catan_tut_m2_4_trading':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.4: Coastal Wharves & Domestic Trade',
        summary:
          'Trade with the Bank at 4:1 (or 3:1 / 2:1 on owned Wharves — usable the same turn built!) and negotiate direct swaps with rivals on your turn.',
        coachingTip:
          'Use a 2:1 specialized wharf to turn abundant single-resource production into exact build pieces without feeding rivals.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'main',
          turnNumber: 8,
          outposts: { 0: [1, 34], 1: [14, 40], 2: [24, 46] },
          roads: { 0: [3, 41], 1: [15, 57], 2: [29, 61] },
          hands: {
            0: { timber: 1, granite: 0, wool: 0, wheat: 2, iron: 0 },
            1: { timber: 0, granite: 1, wool: 0, wheat: 0, iron: 1 },
          },
        }),
        expectedScriptedActions: [
          { type: 'maritime_trade', giveResource: 'wheat', receiveResource: 'granite' },
          { type: 'build_road', edgeIndex: 42 },
        ],
      };

    case 'catan_tut_m2_5_building':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.5: Roads, Outposts, Road Splits & Port Cities',
        summary:
          'Build connected Timber Roads, expand to legal Outpost vertices (splitting rival roads!), and upgrade Outposts into double-yield Port Cities.',
        coachingTip:
          'Upgrading an Outpost to a Port City returns that Outpost piece to your 5-piece supply so you can settle again.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'main',
          turnNumber: 9,
          outposts: { 0: [16], 1: [14], 2: [40] },
          roads: { 0: [24, 25], 1: [15], 2: [57] },
          hands: {
            0: { timber: 1, granite: 1, wool: 1, wheat: 3, iron: 3 },
          },
        }),
        expectedScriptedActions: [
          { type: 'build_outpost', vertexIndex: 17 },
          { type: 'build_city', vertexIndex: 16 },
        ],
      };

    case 'catan_tut_m2_6_dev_and_awards':
      return {
        id,
        module: 'm2',
        playerCount: 3,
        title: 'Module 2.6: Development Cards, Pre-Roll Coast Guard & Awards',
        summary:
          'Play a Coast Guard before rolling to unblock your hex and claim Largest Watch (3+ played, +2 VP); Maritime Charters stay hidden until you reach 10 VP on your turn.',
        coachingTip:
          'Non-VP Development Cards cannot be played the same turn bought (max 1/turn), but Maritime Charters win immediately even on the turn bought.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'pre_roll',
          turnNumber: 10,
          robberHexIndex: 4,
          rngState: findRngForDiceSum(8),
          outposts: { 0: [12, 34], 1: [14, 40], 2: [24, 46] },
          roads: { 0: [12, 41], 1: [15, 57], 2: [29, 61] },
          playedKnights: { 0: 2 },
          unplayedDevCards: {
            0: [{ type: 'coast_guard', boughtTurn: 5 }],
          },
          hands: {
            1: { timber: 0, granite: 0, wool: 1, wheat: 0, iron: 0 },
          },
        }),
        expectedScriptedActions: [
          { type: 'play_coast_guard' },
          { type: 'move_robber', hexIndex: 5 },
          { type: 'steal_resource', victimIndex: 1 },
          { type: 'roll_dice' },
        ],
      };

    case 'catan_tut_m3_1_opening':
      return {
        id,
        module: 'm3',
        playerCount: 3,
        title: 'Module 3.1: AI Coach Drill — High-Pip Opening Placement',
        summary:
          'Seat 0 picks second in Round 2 after strong rivals claimed two interior spots. Maximize pip diversity and secure wheat + iron access.',
        coachingTip:
          'Compare total pips and missing resource coverage before committing your Round 2 Outpost.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'setup_round_2',
          activePlayerIndex: 0,
          turnNumber: 0,
          outposts: { 0: [12], 1: [14, 40], 2: [34, 31] },
          roads: { 0: [12], 1: [15, 57], 2: [41, 47] },
        }),
        expectedScriptedActions: [
          { type: 'place_setup_outpost', vertexIndex: 18 },
          { type: 'place_setup_road', edgeIndex: 20 },
        ],
      };

    case 'catan_tut_m3_2_midgame':
      return {
        id,
        module: 'm3',
        playerCount: 3,
        title: 'Module 3.2: AI Coach Drill — Harbor Expansion vs Road Race',
        summary:
          'You hold resources for either a Port City upgrade or a 5th road claiming Longest Trade Route (+2 VP). Weigh immediate VP tempo against income.',
        coachingTip:
          'Claiming Longest Trade Route (+2 VP) while upgrading a 12-pip Outpost accelerates your win clock.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'main',
          turnNumber: 12,
          outposts: { 0: [16, 34], 1: [14, 40], 2: [24, 46] },
          roads: { 0: [24, 25, 26, 27], 1: [15, 21, 30], 2: [29, 61] },
          hands: {
            0: { timber: 1, granite: 1, wool: 0, wheat: 2, iron: 3 },
          },
        }),
        expectedScriptedActions: [
          { type: 'build_city', vertexIndex: 34 },
          { type: 'build_road', edgeIndex: 28 },
        ],
      };

    case 'catan_tut_m3_3_endgame':
      return {
        id,
        module: 'm3',
        playerCount: 3,
        title: 'Module 3.3: AI Coach Drill — 10-VP Endgame Closeout',
        summary:
          'You sit at 7 public VP with 1 hidden Maritime Charter (8 total VP) and a Road Works card from an earlier turn. Claim Longest Trade Route to win on the spot!',
        coachingTip:
          'Always count hidden Maritime Charters + award swings before ending your turn — victory triggers immediately on your turn at 10 VP.',
        state: buildCuratedState({
          playerCount: 3,
          phase: 'main',
          turnNumber: 16,
          cities: { 0: [0, 2, 51], 1: [14, 40] },
          outposts: { 0: [16], 1: [46], 2: [24, 34] },
          roads: { 0: [24, 25, 26, 27], 1: [15, 21, 30, 37], 2: [29, 41] },
          unplayedDevCards: {
            0: [
              { type: 'maritime_charter', boughtTurn: 4 },
              { type: 'road_works', boughtTurn: 9 },
            ],
          },
        }),
        expectedScriptedActions: [
          { type: 'play_road_works' },
          { type: 'place_road_building_road', edgeIndex: 28 },
        ],
      };
  }
}

export function getCatanTutorialScenario(id: CatanTutorialScenarioId): CatanTutorialScenario {
  return buildScenarioById(id);
}

export function getAllCatanTutorialScenarios(): readonly CatanTutorialScenario[] {
  return CATAN_TUTORIAL_SCENARIO_IDS.map((id) => buildScenarioById(id));
}
