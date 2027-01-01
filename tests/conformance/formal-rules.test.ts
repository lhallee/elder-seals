/**
 * Primary-source formal rules conformance suite for Elder Seals <->
 * Pandemic: Reign of Cthulhu (2016).
 *
 * Drives 100% of static table checks and declarative state-machine transitions
 * directly from `tests/conformance/canonical-2016.json` (which is also consumed
 * identically by `rl/tests/test_formal_conformance.py`).
 */

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  BASE_GATE_SEAL_CLUES,
  BASE_HAND_LIMIT,
  BOARD_ADJACENCY,
  BOARD_EDGES,
  createGame,
  DIFFICULTIES,
  getLegalActions,
  getRevealedOldOnesCount,
  getShoggothNextSteps,
  INVESTIGATOR_GATE_SEAL_CLUES,
  INVESTIGATOR_IDS,
  INVESTIGATOR_PERSISTENT_IDS,
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATION_PERSISTENT_IDS,
  LOCATIONS,
  MAX_CULTISTS_PER_LOCATION,
  MAX_SANITY,
  OLD_ONE_IDS,
  OLD_ONE_PERSISTENT_IDS,
  OLD_ONE_SLOT_PRINTED_RATES,
  OLD_ONES,
  OLD_ONES_ON_TRACK,
  PLAYER_COUNTS,
  RELIC_IDS,
  RELIC_PERSISTENT_IDS,
  RELICS,
  SANE_ILLUSIONIST_HAND_LIMIT,
  SANITY_DIE_DEFINITIONS,
  SHOGGOTH_DEFEAT_COST,
  SHOGGOTH_MOVE_SUMMONING_IDS,
  SLAYER_SHOGGOTH_DEFEAT_COST,
  STARTING_SANITY,
  SUMMONING_CARDS,
  SUMMONING_RATE_TRACK,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_DREAD_RISING_CARDS,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWN_IDS,
  TOWN_PERSISTENT_IDS,
  TOWNS,
  validateAction,
} from '../../src/engine';
import type {
  Difficulty,
  GameAction,
  GameState,
  GateState,
  InvestigatorId,
  InvestigatorState,
  LocationId,
  OldOneId,
  PlayerCard,
  PlayerCount,
  RelicId,
  SanityDieFace,
  TownId,
  TurnPhase,
} from '../../src/engine';
import {
  arrangeCards,
  arrangeSummoningDeck,
  findRngStateForDieSequence,
  isClueOf,
  isDreadRising,
  isRelicOf,
  makeCleanGame,
  setBoardMonsters,
  withGates,
  withInvestigatorPatch,
  withOldOneTrack,
} from '../engine/helpers';

// ---------------------------------------------------------------------------
// Load Declarative Primary-Source Spec (`canonical-2016.json`)
// ---------------------------------------------------------------------------

interface ConformanceCaseGiven {
  readonly players: readonly InvestigatorId[];
  readonly difficulty?: Difficulty;
  readonly turnPhase?: TurnPhase;
  readonly activePlayerIndex?: number;
  readonly actionsRemaining?: number;
  readonly actionsTakenThisTurn?: number;
  readonly bonusActionsThisTurn?: number;
  readonly oldOnes?: readonly OldOneId[];
  readonly revealedOldOnes?: number;
  readonly gates?: Partial<Record<TownId, Partial<Pick<GateState, 'sealed' | 'warded'>>>>;
  readonly cultists?: Partial<Record<LocationId, number>>;
  readonly shoggoths?: Partial<Record<LocationId, number>>;
  readonly azathothRemovedCultists?: number;
  readonly investigators?: Partial<Record<InvestigatorId, Partial<InvestigatorState>>>;
  readonly hands?: Partial<Record<InvestigatorId, readonly string[]>>;
  readonly playerDeckTop?: readonly string[];
  readonly playerDeckExactSize?: number;
  readonly playerDiscard?: readonly string[];
  readonly summoningDeckTop?: readonly LocationId[];
  readonly summoningDeckBottom?: readonly LocationId[];
  readonly summoningDeckCount?: number;
  readonly activeRelicEffects?: Partial<GameState['activeRelicEffects']>;
  readonly dieSequence?: readonly SanityDieFace[];
}

interface ConformanceCaseStep {
  readonly action: Record<string, unknown>;
  readonly expectIllegal?: boolean;
}

interface ConformanceCaseExpect {
  readonly outcomeStatus?: 'ongoing' | 'won' | 'lost';
  readonly lossReason?: string | null;
  readonly turnPhase?: TurnPhase;
  readonly turnNumber?: number;
  readonly activePlayerIndex?: number;
  readonly actionsRemaining?: number;
  readonly actionsTakenThisTurn?: number;
  readonly bonusActionsThisTurn?: number;
  readonly topPromptKind?: string;
  readonly promptQueueLength?: number;
  readonly cultistSupply?: number;
  readonly shoggothSupply?: number;
  readonly azathothRemovedCultists?: number;
  readonly revealedOldOnes?: number;
  readonly canceledOldOnes?: readonly OldOneId[];
  readonly knownTopDeckLength?: number;
  readonly strongboxActive?: boolean;
  readonly cultists?: Partial<Record<LocationId, number>>;
  readonly shoggoths?: Partial<Record<LocationId, number>>;
  readonly gates?: Partial<Record<TownId, Partial<Pick<GateState, 'sealed' | 'warded'>>>>;
  readonly investigators?: Partial<
    Record<
      InvestigatorId,
      {
        readonly locationId?: LocationId;
        readonly sanity?: number;
        readonly isInsane?: boolean;
        readonly handSize?: number;
      }
    >
  >;
  readonly legalActionTypesExclude?: readonly string[];
}

interface ConformanceCase {
  readonly id: string;
  readonly category: string;
  readonly source: string;
  readonly given: ConformanceCaseGiven;
  readonly steps: readonly ConformanceCaseStep[];
  readonly expect: ConformanceCaseExpect;
}

interface CanonicalSpec2016 {
  readonly schemaVersion: number;
  readonly setup: {
    readonly cultistSupply: number;
    readonly shoggothSupply: number;
    readonly startingSanity: number;
    readonly maxSanity: number;
    readonly baseHandLimit: number;
    readonly saneMagicianHandLimit: number;
    readonly baseGateSealClues: number;
    readonly detectiveGateSealClues: number;
    readonly shoggothDefeatCost: number;
    readonly hunterFirstShoggothCost: number;
    readonly maxCultistsPerLocation: number;
    readonly dreadRisingCount: number;
    readonly oldOnesOnTrack: number;
    readonly cthulhuSlotIndex: number;
    readonly summoningRateByRevealedCount: readonly number[];
    readonly printedSlotRates: readonly (number | 'X')[];
    readonly initialBoardCultists: readonly number[];
    readonly initialBoardShoggoths: number;
    readonly sanityDieFaces: Readonly<Record<SanityDieFace, number>>;
    readonly difficulties: Readonly<
      Record<Difficulty, { readonly cluesRemovedPerTown: number; readonly totalClues: number }>
    >;
    readonly playerCounts: Readonly<
      Record<
        string,
        {
          readonly startingHandSize: number;
          readonly relicsInPlayerDeck: number;
          readonly relicsInReserve: number;
          readonly shuddeMellSanityLoss: number;
          readonly tsathogguaDiscardCount: number;
        }
      >
    >;
  };
  readonly towns: readonly {
    readonly persistentId: string;
    readonly id: TownId;
    readonly canonicalName: string;
    readonly gateLocationId: LocationId;
    readonly connectedTowns: readonly TownId[];
    readonly source: string;
  }[];
  readonly locations: readonly {
    readonly persistentId: string;
    readonly id: LocationId;
    readonly canonicalName: string;
    readonly town: TownId;
    readonly isGate: boolean;
    readonly isBusStop: boolean;
    readonly isSanctuary: boolean;
    readonly isStart: boolean;
    readonly hasShoggothMoveIcon: boolean;
    readonly source: string;
  }[];
  readonly edges: readonly { readonly from: LocationId; readonly to: LocationId; readonly source: string }[];
  readonly expectedDegreeDistribution: Readonly<Record<string, number>>;
  readonly rulebookPathExamples: readonly {
    readonly id: string;
    readonly source: string;
    readonly from: LocationId;
    readonly sealedTowns: readonly TownId[];
    readonly expectedNextSteps: readonly LocationId[];
    readonly expectedDistance: number;
  }[];
  readonly investigators: readonly {
    readonly persistentId: string;
    readonly id: InvestigatorId;
    readonly canonicalRole: string;
    readonly saneMaxActions: number;
    readonly insaneMaxActions: number;
    readonly saneHandLimit: number;
    readonly insaneHandLimit: number;
    readonly source: string;
  }[];
  readonly oldOnes: readonly {
    readonly persistentId: string;
    readonly id: OldOneId;
    readonly canonicalName: string;
    readonly kind: 'final_boss' | 'permanent' | 'instant';
    readonly fixedSlotIndex: number | null;
    readonly source: string;
  }[];
  readonly relics: readonly {
    readonly persistentId: string;
    readonly id: RelicId;
    readonly canonicalName: string;
    readonly requiresSanityRoll: boolean;
    readonly actionsPhaseOnly: boolean;
    readonly source: string;
  }[];
  readonly cases: readonly ConformanceCase[];
}

const SPEC_PATH = join(dirname(fileURLToPath(import.meta.url)), 'canonical-2016.json');
const SPEC = JSON.parse(readFileSync(SPEC_PATH, 'utf8')) as CanonicalSpec2016;

// ---------------------------------------------------------------------------
// Declarative Case Builder & Action Placeholder Resolver
// ---------------------------------------------------------------------------

function cardSpecToPredicate(spec: string): (card: PlayerCard) => boolean {
  if (spec === 'dread_rising') {
    return isDreadRising;
  }
  if (spec.startsWith('clue:')) {
    return isClueOf(spec.slice('clue:'.length) as TownId);
  }
  if (spec.startsWith('relic:')) {
    return isRelicOf(spec.slice('relic:'.length) as RelicId);
  }
  throw new Error(`Unknown card spec "${spec}" in canonical-2016.json`);
}

function buildStateFromGiven(given: ConformanceCaseGiven): GameState {
  let state = makeCleanGame(given.players, given.difficulty ?? 'standard');

  if (given.oldOnes !== undefined) {
    state = withOldOneTrack(
      state,
      given.oldOnes as readonly [OldOneId, OldOneId, OldOneId, OldOneId, OldOneId, OldOneId],
      given.revealedOldOnes ?? 0,
    );
  }
  if (given.gates !== undefined) {
    state = withGates(state, given.gates);
  }
  if (
    given.cultists !== undefined ||
    given.shoggoths !== undefined ||
    given.azathothRemovedCultists !== undefined
  ) {
    state = setBoardMonsters(
      state,
      given.cultists ?? {},
      given.shoggoths ?? {},
      given.azathothRemovedCultists ?? 0,
    );
  }
  if (given.investigators !== undefined) {
    for (const [id, patch] of Object.entries(given.investigators) as [
      InvestigatorId,
      Partial<InvestigatorState>,
    ][]) {
      state = withInvestigatorPatch(state, id, patch);
    }
  }
  if (
    given.hands !== undefined ||
    given.playerDeckTop !== undefined ||
    given.playerDiscard !== undefined
  ) {
    const handsPreds: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>> = {};
    if (given.hands !== undefined) {
      for (const [id, specs] of Object.entries(given.hands) as [
        InvestigatorId,
        readonly string[],
      ][]) {
        handsPreds[id] = specs.map(cardSpecToPredicate);
      }
    }
    state = arrangeCards(state, {
      hands: given.hands !== undefined ? handsPreds : undefined,
      topOfDeck: given.playerDeckTop?.map(cardSpecToPredicate),
      discard: given.playerDiscard?.map(cardSpecToPredicate),
    });
  }
  if (given.playerDeckExactSize !== undefined) {
    const keep = state.playerDeck.slice(0, given.playerDeckExactSize);
    const excess = state.playerDeck.slice(given.playerDeckExactSize);
    let removedDread = state.removedDreadRisingCount;
    const extraDiscard: PlayerCard[] = [];
    for (const card of excess) {
      if (card.kind === 'dread_rising') {
        removedDread += 1;
      } else {
        extraDiscard.push(card);
      }
    }
    state = {
      ...state,
      playerDeck: keep,
      playerDiscard: [
        ...state.playerDiscard,
        ...extraDiscard.filter((c): c is Exclude<PlayerCard, { kind: 'dread_rising' }> => c.kind !== 'dread_rising'),
      ],
      removedDreadRisingCount: removedDread,
    };
  }
  if (
    given.summoningDeckTop !== undefined ||
    given.summoningDeckBottom !== undefined ||
    given.summoningDeckCount !== undefined
  ) {
    state = arrangeSummoningDeck(state, {
      top: given.summoningDeckTop,
      bottom: given.summoningDeckBottom,
      deckCount: given.summoningDeckCount,
    });
  }
  if (given.activeRelicEffects !== undefined) {
    state = {
      ...state,
      activeRelicEffects: { ...state.activeRelicEffects, ...given.activeRelicEffects },
    };
  }
  if (given.activePlayerIndex !== undefined) {
    state = { ...state, activePlayerIndex: given.activePlayerIndex };
  }
  if (given.turnPhase !== undefined) {
    state = { ...state, turnPhase: given.turnPhase };
  }
  if (given.actionsRemaining !== undefined) {
    state = { ...state, actionsRemaining: given.actionsRemaining };
  }
  if (given.actionsTakenThisTurn !== undefined) {
    state = { ...state, actionsTakenThisTurn: given.actionsTakenThisTurn };
  }
  if (given.bonusActionsThisTurn !== undefined) {
    state = { ...state, bonusActionsThisTurn: given.bonusActionsThisTurn };
  }
  if (given.dieSequence !== undefined) {
    state = { ...state, rngState: findRngStateForDieSequence(given.dieSequence) };
  }

  assertInvariants(state);
  return state;
}

function resolvePlaceholder(value: unknown, state: GameState): unknown {
  if (typeof value === 'string') {
    if (value.startsWith('@hand:')) {
      const [, invId, idxStr] = value.split(':');
      const inv = state.investigators.find((i) => i.id === invId);
      const card = inv?.hand[Number(idxStr)];
      if (!card) {
        throw new Error(`Placeholder "${value}" could not resolve in hand of ${String(invId)}.`);
      }
      return card.uid;
    }
    if (value.startsWith('@discard:')) {
      const idx = Number(value.slice('@discard:'.length));
      const card = state.playerDiscard[idx];
      if (!card) {
        throw new Error(`Placeholder "${value}" out of range in playerDiscard.`);
      }
      return card.uid;
    }
    if (value.startsWith('@peek:')) {
      const idx = Number(value.slice('@peek:'.length));
      const top = state.pendingPromptQueue[0];
      if (!top || top.kind !== 'bowdoin_folio_order') {
        throw new Error(`Placeholder "${value}" requires active bowdoin_folio_order prompt.`);
      }
      const card = top.peekedCards[idx];
      if (!card) {
        throw new Error(`Placeholder "${value}" out of range in peekedCards.`);
      }
      return card.uid;
    }
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => resolvePlaceholder(item, state));
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = resolvePlaceholder(v, state);
    }
    return out;
  }
  return value;
}

// ---------------------------------------------------------------------------
// 1. Static 2016 Primary-Source Catalog, Graph & Setup Conformance
// ---------------------------------------------------------------------------

describe('2016 Pandemic: Reign of Cthulhu Formal Static Specification (canonical-2016.json)', () => {
  it('matches all official supply, difficulty, player-count, Sanity die, and Summoning Rate constants', () => {
    const s = SPEC.setup;
    expect(TOTAL_CULTIST_SUPPLY).toBe(s.cultistSupply);
    expect(TOTAL_SHOGGOTH_SUPPLY).toBe(s.shoggothSupply);
    expect(STARTING_SANITY).toBe(s.startingSanity);
    expect(MAX_SANITY).toBe(s.maxSanity);
    expect(BASE_HAND_LIMIT).toBe(s.baseHandLimit);
    expect(SANE_ILLUSIONIST_HAND_LIMIT).toBe(s.saneMagicianHandLimit);
    expect(BASE_GATE_SEAL_CLUES).toBe(s.baseGateSealClues);
    expect(INVESTIGATOR_GATE_SEAL_CLUES).toBe(s.detectiveGateSealClues);
    expect(SHOGGOTH_DEFEAT_COST).toBe(s.shoggothDefeatCost);
    expect(SLAYER_SHOGGOTH_DEFEAT_COST).toBe(s.hunterFirstShoggothCost);
    expect(MAX_CULTISTS_PER_LOCATION).toBe(s.maxCultistsPerLocation);
    expect(TOTAL_DREAD_RISING_CARDS).toBe(s.dreadRisingCount);
    expect(OLD_ONES_ON_TRACK).toBe(s.oldOnesOnTrack);
    expect([...SUMMONING_RATE_TRACK]).toEqual([...s.summoningRateByRevealedCount]);
    expect([...OLD_ONE_SLOT_PRINTED_RATES]).toEqual([...s.printedSlotRates]);

    const dieCounts: Record<string, number> = {};
    for (const def of SANITY_DIE_DEFINITIONS) {
      dieCounts[def.face] = def.countOutOfSix;
    }
    expect(dieCounts).toEqual(s.sanityDieFaces);

    for (const [diff, cfg] of Object.entries(s.difficulties) as [
      Difficulty,
      { cluesRemovedPerTown: number; totalClues: number },
    ][]) {
      expect(DIFFICULTIES[diff].cluesRemovedPerTown).toBe(cfg.cluesRemovedPerTown);
      expect(DIFFICULTIES[diff].totalClueCards).toBe(cfg.totalClues);
    }

    for (const [pcStr, cfg] of Object.entries(s.playerCounts)) {
      const pc = Number(pcStr) as PlayerCount;
      expect(PLAYER_COUNTS[pc].startingHandSize).toBe(cfg.startingHandSize);
      expect(PLAYER_COUNTS[pc].relicsInPlayerDeck).toBe(cfg.relicsInPlayerDeck);
      expect(PLAYER_COUNTS[pc].relicsInReserve).toBe(cfg.relicsInReserve);
      expect(PLAYER_COUNTS[pc].shuddeMellSanityLoss).toBe(cfg.shuddeMellSanityLoss);
      expect(PLAYER_COUNTS[pc].tsathogguaDiscardCount).toBe(cfg.tsathogguaDiscardCount);
    }
  });

  it('matches all 4 towns, 24 locations, 31 undirected edges, degree sequence [4x3, 3x9, 2x11, 1x1], and exact 8 Shoggoth icons', () => {
    expect(SPEC.towns).toHaveLength(4);
    expect(TOWN_IDS).toHaveLength(4);
    for (const t of SPEC.towns) {
      expect(TOWN_PERSISTENT_IDS[t.id]).toBe(t.persistentId);
      expect(TOWNS[t.id].canonicalTown).toBe(t.canonicalName);
      expect(TOWNS[t.id].gateLocationId).toBe(t.gateLocationId);
      expect([...TOWNS[t.id].connectedTowns].sort()).toEqual([...t.connectedTowns].sort());
    }

    expect(SPEC.locations).toHaveLength(24);
    expect(LOCATION_IDS).toHaveLength(24);
    const iconsByTown: Record<TownId, number> = {
      portland: 0,
      bangor: 0,
      eastport: 0,
      bar_harbor: 0,
    };
    for (const loc of SPEC.locations) {
      const actual = LOCATIONS[loc.id];
      expect(LOCATION_PERSISTENT_IDS[loc.id]).toBe(loc.persistentId);
      expect(actual.canonicalName).toBe(loc.canonicalName);
      expect(actual.town).toBe(loc.town);
      expect(actual.isGate).toBe(loc.isGate);
      expect(actual.isBusStop).toBe(loc.isBusStop);
      expect(actual.isSanctuary).toBe(loc.isSanctuary);
      expect(actual.isStart).toBe(loc.isStart);
      expect(actual.hasShoggothMoveIcon).toBe(loc.hasShoggothMoveIcon);
      expect(SUMMONING_CARDS[loc.id].hasShoggothMove).toBe(loc.hasShoggothMoveIcon);
      if (loc.hasShoggothMoveIcon) {
        expect(loc.isGate).toBe(false);
        iconsByTown[loc.town] += 1;
      }
    }
    expect(SHOGGOTH_MOVE_SUMMONING_IDS).toHaveLength(8);
    expect(iconsByTown).toEqual({ portland: 2, bangor: 2, eastport: 2, bar_harbor: 2 });

    // Exact 31 undirected edges & symmetry
    const canonicalKey = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`);
    const specEdgeSet = new Set(SPEC.edges.map((e) => canonicalKey(e.from, e.to)));
    const catalogEdgeSet = new Set(BOARD_EDGES.map((e) => canonicalKey(e.from, e.to)));
    expect(specEdgeSet.size).toBe(31);
    expect(catalogEdgeSet).toEqual(specEdgeSet);

    // Exact degree distribution [4x3, 3x9, 2x11, 1x1] (sum 62 = 2*31)
    const degreeHist: Record<string, number> = {};
    for (const id of LOCATION_IDS) {
      const deg = String(BOARD_ADJACENCY[id].length);
      degreeHist[deg] = (degreeHist[deg] ?? 0) + 1;
    }
    expect(degreeHist).toEqual(SPEC.expectedDegreeDistribution);
    expect(BOARD_ADJACENCY.sawmill_ruins).toEqual(['cedar_chapel']);
  });

  it('matches all 7 Investigators, 12 Old Ones, 12 Relics, and Rulebook p.10 Shoggoth pathfinding examples', () => {
    expect(SPEC.investigators).toHaveLength(7);
    expect(INVESTIGATOR_IDS).toHaveLength(7);
    for (const inv of SPEC.investigators) {
      const actual = INVESTIGATORS[inv.id];
      expect(INVESTIGATOR_PERSISTENT_IDS[inv.id]).toBe(inv.persistentId);
      expect(actual.canonicalRole).toBe(inv.canonicalRole);
      expect(actual.sane.maxActions).toBe(inv.saneMaxActions);
      expect(actual.insane.maxActions).toBe(inv.insaneMaxActions);
      expect(actual.sane.handLimit).toBe(inv.saneHandLimit);
      expect(actual.insane.handLimit).toBe(inv.insaneHandLimit);
    }

    expect(SPEC.oldOnes).toHaveLength(12);
    expect(OLD_ONE_IDS).toHaveLength(12);
    for (const oo of SPEC.oldOnes) {
      const actual = OLD_ONES[oo.id];
      expect(OLD_ONE_PERSISTENT_IDS[oo.id]).toBe(oo.persistentId);
      expect(actual.kind).toBe(oo.kind);
    }

    expect(SPEC.relics).toHaveLength(12);
    expect(RELIC_IDS).toHaveLength(12);
    for (const rel of SPEC.relics) {
      const actual = RELICS[rel.id];
      expect(RELIC_PERSISTENT_IDS[rel.id]).toBe(rel.persistentId);
      expect(actual.canonicalName).toBe(rel.canonicalName);
      expect(actual.requiresSanityRoll).toBe(rel.requiresSanityRoll);
      expect(actual.actionsPhaseOnly).toBe(rel.actionsPhaseOnly);
    }

    // Rulebook p.10 Shoggoth shortest-path examples
    for (const ex of SPEC.rulebookPathExamples) {
      const gates = {} as Record<TownId, GateState>;
      for (const town of TOWN_IDS) {
        gates[town] = {
          town,
          locationId: TOWNS[town].gateLocationId,
          sealed: ex.sealedTowns.includes(town),
          warded: false,
        };
      }
      const res = getShoggothNextSteps(ex.from, gates);
      expect(res.distance).toBe(ex.expectedDistance);
      expect([...res.optimalNextLocations].sort()).toEqual([...ex.expectedNextSteps].sort());
    }
  });

  it('verifies all 5 Official Setup invariants (2P/3P/4P, Magician reserve Relic, Train Station setup Shoggoth roll)', () => {
    const setups: readonly {
      readonly players: readonly InvestigatorId[];
      readonly difficulty: Difficulty;
      readonly expectedHand: number;
      readonly expectedReserve: number;
      readonly expectedClues: number;
    }[] = [
      { players: ['investigator', 'physician'], difficulty: 'introductory', expectedHand: 4, expectedReserve: 8, expectedClues: 44 },
      { players: ['investigator', 'physician', 'slayer'], difficulty: 'standard', expectedHand: 3, expectedReserve: 7, expectedClues: 40 },
      { players: ['investigator', 'physician', 'slayer', 'chauffeur'], difficulty: 'expert', expectedHand: 2, expectedReserve: 6, expectedClues: 36 },
    ];

    for (const cfg of setups) {
      const { state } = createGame({
        seed: 201601,
        difficulty: cfg.difficulty,
        players: cfg.players.map((id) => ({ investigatorId: id, displayName: id })),
      });
      assertInvariants(state);
      expect(state.oldOneTrack[6]!.oldOneId).toBe('cthulhu');
      expect(state.cultistSupply).toBe(14);
      expect(state.shoggothSupply).toBe(2);
      expect(state.summoningDiscard).toHaveLength(7);
      expect(state.summoningDeck).toHaveLength(17);
      expect(state.relicReserve).toHaveLength(cfg.expectedReserve);
      for (const inv of state.investigators) {
        expect(inv.hand).toHaveLength(cfg.expectedHand);
      }
      const totalClues =
        state.playerDeck.filter((c) => c.kind === 'clue').length +
        state.investigators.reduce(
          (sum, inv) => sum + inv.hand.filter((c) => c.kind === 'clue').length,
          0,
        );
      expect(totalClues).toBe(cfg.expectedClues);
    }

    // Magician starts with +1 Reserve Relic
    const mag = createGame({
      seed: 201602,
      difficulty: 'standard',
      players: [
        { investigatorId: 'illusionist', displayName: 'illusionist' },
        { investigatorId: 'physician', displayName: 'physician' },
      ],
    });
    assertInvariants(mag.state);
    expect(mag.state.investigators[0]!.hand).toHaveLength(5);
    expect(mag.state.relicReserve).toHaveLength(7);

    // Find a deterministic seed where the 7th setup Summoning card is `union_station` -> rolls Sanity Die for all players!
    let foundSetupShoggoth = false;
    for (let seed = 1; seed <= 500; seed += 1) {
      const res = createGame({
        seed,
        difficulty: 'standard',
        players: [
          { investigatorId: 'investigator', displayName: 'investigator' },
          { investigatorId: 'physician', displayName: 'physician' },
        ],
      });
      if (res.state.locations.union_station.shoggoths === 1) {
        const rolls = res.events.filter((e) => e.kind === 'sanity_die_rolled');
        expect(rolls).toHaveLength(2);
        foundSetupShoggoth = true;
        break;
      }
    }
    expect(foundSetupShoggoth).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 2. Declarative State-Machine Transition Matrix (78 Primary-Source Cases)
// ---------------------------------------------------------------------------

describe(`2016 Formal Rules State-Machine Conformance (${String(SPEC.cases.length)} declarative cases)`, () => {
  it('loads all primary-source declarative transition cases with unique IDs and non-empty citations', () => {
    expect(SPEC.cases.length).toBeGreaterThanOrEqual(75);
    const ids = new Set<string>();
    for (const c of SPEC.cases) {
      expect(c.source.trim().length).toBeGreaterThan(0);
      expect(ids.has(c.id)).toBe(false);
      ids.add(c.id);
    }
  });

  for (const tc of SPEC.cases) {
    it(`[${tc.category}] ${tc.id} (${tc.source})`, () => {
      let state = buildStateFromGiven(tc.given);

      for (const step of tc.steps) {
        const resolved = resolvePlaceholder(step.action, state) as GameAction;
        const err = validateAction(state, resolved);
        if (step.expectIllegal) {
          expect(err).not.toBeNull();
        } else {
          expect(err).toBeNull();
          const res = applyAction(state, resolved);
          state = res.state;
          assertInvariants(state);
        }
      }

      const exp = tc.expect;
      if (exp.outcomeStatus !== undefined) {
        expect(state.outcome.status).toBe(exp.outcomeStatus);
      }
      if (exp.lossReason !== undefined) {
        if (exp.lossReason === null) {
          expect(state.outcome.status).not.toBe('lost');
        } else {
          expect(state.outcome.status).toBe('lost');
          if (state.outcome.status === 'lost') {
            expect(state.outcome.reason).toBe(exp.lossReason);
          }
        }
      }
      if (exp.turnPhase !== undefined) {
        expect(state.turnPhase).toBe(exp.turnPhase);
      }
      if (exp.turnNumber !== undefined) {
        expect(state.turnNumber).toBe(exp.turnNumber);
      }
      if (exp.activePlayerIndex !== undefined) {
        expect(state.activePlayerIndex).toBe(exp.activePlayerIndex);
      }
      if (exp.actionsRemaining !== undefined) {
        expect(state.actionsRemaining).toBe(exp.actionsRemaining);
      }
      if (exp.actionsTakenThisTurn !== undefined) {
        expect(state.actionsTakenThisTurn).toBe(exp.actionsTakenThisTurn);
      }
      if (exp.bonusActionsThisTurn !== undefined) {
        expect(state.bonusActionsThisTurn).toBe(exp.bonusActionsThisTurn);
      }
      if (exp.topPromptKind !== undefined) {
        expect(state.pendingPromptQueue[0]?.kind).toBe(exp.topPromptKind);
      }
      if (exp.promptQueueLength !== undefined) {
        expect(state.pendingPromptQueue).toHaveLength(exp.promptQueueLength);
      }
      if (exp.cultistSupply !== undefined) {
        expect(state.cultistSupply).toBe(exp.cultistSupply);
      }
      if (exp.shoggothSupply !== undefined) {
        expect(state.shoggothSupply).toBe(exp.shoggothSupply);
      }
      if (exp.azathothRemovedCultists !== undefined) {
        expect(state.azathothRemovedCultists).toBe(exp.azathothRemovedCultists);
      }
      if (exp.revealedOldOnes !== undefined) {
        expect(getRevealedOldOnesCount(state)).toBe(exp.revealedOldOnes);
      }
      if (exp.canceledOldOnes !== undefined) {
        const canceled = state.oldOneTrack
          .filter((slot) => slot.canceledBySigil)
          .map((slot) => slot.oldOneId);
        expect(canceled).toEqual(exp.canceledOldOnes);
      }
      if (exp.knownTopDeckLength !== undefined) {
        expect(state.knownTopDeck).toHaveLength(exp.knownTopDeckLength);
      }
      if (exp.strongboxActive !== undefined) {
        expect(state.activeRelicEffects.strongboxImmunity !== null).toBe(exp.strongboxActive);
      }
      if (exp.cultists !== undefined) {
        for (const [loc, cnt] of Object.entries(exp.cultists) as [LocationId, number][]) {
          expect(state.locations[loc].cultists).toBe(cnt);
        }
      }
      if (exp.shoggoths !== undefined) {
        for (const [loc, cnt] of Object.entries(exp.shoggoths) as [LocationId, number][]) {
          expect(state.locations[loc].shoggoths).toBe(cnt);
        }
      }
      if (exp.gates !== undefined) {
        for (const [town, gateExp] of Object.entries(exp.gates) as [
          TownId,
          Partial<Pick<GateState, 'sealed' | 'warded'>>,
        ][]) {
          if (gateExp.sealed !== undefined) {
            expect(state.gates[town].sealed).toBe(gateExp.sealed);
          }
          if (gateExp.warded !== undefined) {
            expect(state.gates[town].warded).toBe(gateExp.warded);
          }
        }
      }
      if (exp.investigators !== undefined) {
        for (const [id, invExp] of Object.entries(exp.investigators) as [
          InvestigatorId,
          { locationId?: LocationId; sanity?: number; isInsane?: boolean; handSize?: number },
        ][]) {
          const inv = state.investigators.find((i) => i.id === id);
          expect(inv).toBeDefined();
          if (invExp.locationId !== undefined) expect(inv!.locationId).toBe(invExp.locationId);
          if (invExp.sanity !== undefined) expect(inv!.sanity).toBe(invExp.sanity);
          if (invExp.isInsane !== undefined) expect(inv!.isInsane).toBe(invExp.isInsane);
          if (invExp.handSize !== undefined) expect(inv!.hand).toHaveLength(invExp.handSize);
        }
      }
      if (exp.legalActionTypesExclude !== undefined) {
        const legalTypes = new Set(getLegalActions(state).map((la) => la.action.type));
        for (const forbidden of exp.legalActionTypesExclude) {
          expect(legalTypes.has(forbidden as GameAction['type'])).toBe(false);
        }
      }
    });
  }

  it('[abilities] fix05_occultist_insane_enumerates_swap_chain_and_accepts_both_orders (#203 Fix 5)', () => {
    let state = makeCleanGame(['esotericist', 'physician']);
    state = setBoardMonsters(state, { union_station: 1, observatory_hill: 3 }, {});
    state = withInvestigatorPatch(state, 'esotericist', { sanity: 0, isInsane: true });
    state = { ...state, actionsRemaining: 3 };
    assertInvariants(state);

    // Order A->B then B->C AND Order B->C then A->B must BOTH validate!
    expect(
      validateAction(state, {
        type: 'esotericist_insane_move_cultists',
        moves: [
          { from: 'union_station', to: 'observatory_hill' },
          { from: 'observatory_hill', to: 'portland_head_light' },
        ],
      }),
    ).toBeNull();
    expect(
      validateAction(state, {
        type: 'esotericist_insane_move_cultists',
        moves: [
          { from: 'observatory_hill', to: 'portland_head_light' },
          { from: 'union_station', to: 'observatory_hill' },
        ],
      }),
    ).toBeNull();

    // Legal enumeration MUST include a swap-chain touching 3-Cultist `observatory_hill`!
    const legal = getLegalActions(state);
    const hasSwapChain = legal.some(
      (la) =>
        la.action.type === 'esotericist_insane_move_cultists' &&
        la.action.moves.length === 2 &&
        la.action.moves.some((m) => m.from === 'union_station' && m.to === 'observatory_hill') &&
        la.action.moves.some((m) => m.from === 'observatory_hill' && m.to === 'portland_head_light'),
    );
    expect(hasSwapChain).toBe(true);
  });

  it('[relics] fix10_beacon_lamp_enumerates_spread_purge_4_hotspot_bundle (#203 Fix 10)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(
      state,
      { union_station: 3, observatory_hill: 3, old_port_precinct: 3, kenduskeag_cafe: 3 },
      {},
    );
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('beacon_lamp')], physician: [isClueOf('bangor')] },
    });
    assertInvariants(state);

    const legal = getLegalActions(state);
    const beaconActions = legal.filter(
      (la) => la.action.type === 'play_relic' && la.action.payload.relicId === 'beacon_lamp',
    );
    const hasSpreadPurge = beaconActions.some(
      (la) =>
        la.action.type === 'play_relic' &&
        la.action.payload.relicId === 'beacon_lamp' &&
        la.action.payload.mode === 'cultists' &&
        new Set(la.action.payload.targets).size === 4,
    );
    expect(hasSpreadPurge).toBe(true);
  });
});
