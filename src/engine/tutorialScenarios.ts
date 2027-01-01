/**
 * Curated, deterministic, strictly `assertInvariants`-valid tutorial scenarios
 * for Elder Seals Interactive Tutorial Mode (`docs/TUTORIAL_MODE_SPEC.md`).
 *
 * Intentionally NOT re-exported from `src/engine/index.ts` so the lazy-loaded
 * `src/tutorial/` bundle adds 0 KB to initial Ward Gate and Lobby loads.
 */

import {
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  MAX_SANITY,
  OLD_ONE_SLOT_PRINTED_RATES,
  SANITY_DIE_FACES_6,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWNS,
} from './catalog';
import { assertInvariants } from './invariants';
import { applyAction, createBoardSnapshot, createGame } from './resolver';
import { nextInt } from './rng';
import type {
  ClueCard,
  Difficulty,
  GameAction,
  GameState,
  HandCard,
  InvestigatorId,
  InvestigatorState,
  LocationId,
  OldOneId,
  OldOneTrackSlot,
  PlayerCard,
  PlayerCount,
  RelicCard,
  RelicId,
  ResolutionEvent,
  SanityDieFace,
  TownId,
} from './types';

export type TutorialModuleId = 'm1' | 'm2' | 'm3';
export type TutorialDrillKind = 'opening' | 'triage' | 'endgame';

export type TutorialScenarioId =
  | 'tutorial_m1_ui'
  | 'tutorial_m2_1'
  | 'tutorial_m2_2'
  | 'tutorial_m2_3'
  | 'tutorial_m2_4'
  | 'tutorial_m2_5'
  | 'tutorial_m2_6'
  | 'tutorial_m2_7'
  | 'tutorial_m2_8'
  | 'tutorial_m3_2p_opening'
  | 'tutorial_m3_2p_triage'
  | 'tutorial_m3_2p_endgame'
  | 'tutorial_m3_3p_opening'
  | 'tutorial_m3_3p_triage'
  | 'tutorial_m3_3p_endgame'
  | 'tutorial_m3_4p_opening'
  | 'tutorial_m3_4p_triage'
  | 'tutorial_m3_4p_endgame';

export const TUTORIAL_SCENARIO_IDS: readonly TutorialScenarioId[] = [
  'tutorial_m1_ui',
  'tutorial_m2_1',
  'tutorial_m2_2',
  'tutorial_m2_3',
  'tutorial_m2_4',
  'tutorial_m2_5',
  'tutorial_m2_6',
  'tutorial_m2_7',
  'tutorial_m2_8',
  'tutorial_m3_2p_opening',
  'tutorial_m3_2p_triage',
  'tutorial_m3_2p_endgame',
  'tutorial_m3_3p_opening',
  'tutorial_m3_3p_triage',
  'tutorial_m3_3p_endgame',
  'tutorial_m3_4p_opening',
  'tutorial_m3_4p_triage',
  'tutorial_m3_4p_endgame',
];

export interface TutorialScenario {
  readonly id: TutorialScenarioId;
  readonly module: TutorialModuleId;
  readonly playerCount: PlayerCount;
  readonly drillKind?: TutorialDrillKind;
  readonly title: string;
  readonly summary: string;
  readonly state: GameState;
  readonly initialEvents: readonly ResolutionEvent[];
  /** Optional 2-beat sample Summoning trace used by Module 1 Step 1.3 Preview Beat. */
  readonly previewEvents?: readonly ResolutionEvent[];
  /** Deterministic legal action sequence demonstrating the step's target mechanic(s). */
  readonly expectedScriptedActions?: readonly GameAction[];
}

export function getModule3DrillScenarioId(
  playerCount: PlayerCount,
  drillKind: TutorialDrillKind,
): TutorialScenarioId {
  return `tutorial_m3_${String(playerCount)}p_${drillKind}` as TutorialScenarioId;
}

// ---------------------------------------------------------------------------
// Internal Invariant-Preserving Scenario Construction Helpers
// ---------------------------------------------------------------------------

const ALL_NON_CTHULHU: readonly OldOneId[] = [
  'azathoth',
  'atlach_nacha',
  'dagon',
  'hastur',
  'ithaqua',
  'nyarlathotep',
  'shub_niggurath',
  'shudde_mell',
  'tsathoggua',
  'yig',
  'yog_sothoth',
];

const isClueOf =
  (town: TownId) =>
  (card: PlayerCard): boolean =>
    card.kind === 'clue' && card.town === town;

const isRelicOf =
  (relicId: RelicId) =>
  (card: PlayerCard): boolean =>
    card.kind === 'relic' && card.relicId === relicId;

const isDreadRising = (card: PlayerCard): boolean => card.kind === 'dread_rising';

function findRngStateForDieSequence(faces: readonly SanityDieFace[]): number {
  for (let candidate = 1; candidate < 500_000; candidate += 1) {
    let rng = candidate >>> 0;
    let ok = true;
    for (const desired of faces) {
      const r = nextInt(rng, SANITY_DIE_FACES_6.length);
      rng = r.rngState;
      if (SANITY_DIE_FACES_6[r.value] !== desired) {
        ok = false;
        break;
      }
    }
    if (ok) {
      return candidate >>> 0;
    }
  }
  throw new Error(`Could not find deterministic rngState for die sequence [${faces.join(', ')}].`);
}

function makeBaseTutorialState(
  roles: readonly InvestigatorId[],
  options: { readonly seed?: number; readonly difficulty?: Difficulty } = {},
): { state: GameState; setupEvents: readonly ResolutionEvent[] } {
  const created = createGame({
    seed: options.seed ?? 1926,
    difficulty: options.difficulty ?? 'standard',
    players: roles.map((id) => ({
      investigatorId: id,
      displayName: INVESTIGATORS[id].personaName,
    })),
  });
  return { state: created.state, setupEvents: created.events };
}

function setBoardMonsters(
  state: GameState,
  cultistsByLoc: Partial<Record<LocationId, number>>,
  shoggothsByLoc: Partial<Record<LocationId, number>>,
  azathothRemoved = 0,
): GameState {
  const locations = {} as Record<LocationId, { id: LocationId; cultists: number; shoggoths: number }>;
  let totalCultists = 0;
  let totalShoggoths = 0;

  for (const id of LOCATION_IDS) {
    const cultists = cultistsByLoc[id] ?? 0;
    const shoggoths = shoggothsByLoc[id] ?? 0;
    locations[id] = { id, cultists, shoggoths };
    totalCultists += cultists;
    totalShoggoths += shoggoths;
  }

  return {
    ...state,
    locations,
    cultistSupply: TOTAL_CULTIST_SUPPLY - totalCultists - azathothRemoved,
    azathothRemovedCultists: azathothRemoved,
    shoggothSupply: TOTAL_SHOGGOTH_SUPPLY - totalShoggoths,
  };
}

function withGates(
  state: GameState,
  spec: Partial<Record<TownId, { readonly sealed?: boolean; readonly warded?: boolean }>>,
): GameState {
  const gates = { ...state.gates };
  for (const town of Object.keys(spec) as TownId[]) {
    const patch = spec[town]!;
    gates[town] = {
      town,
      locationId: TOWNS[town].gateLocationId,
      sealed: patch.sealed ?? gates[town].sealed,
      warded: patch.warded ?? gates[town].warded,
    };
  }
  return { ...state, gates };
}

function withOldOneTrack(
  state: GameState,
  sixOldOnes: readonly [OldOneId, OldOneId, OldOneId, OldOneId, OldOneId, OldOneId],
  revealedCount: number,
  canceledIds: readonly OldOneId[] = [],
): GameState {
  const onTrack = new Set<OldOneId>(sixOldOnes);
  const unusedOldOnes = ALL_NON_CTHULHU.filter((id) => !onTrack.has(id));
  const canceled = new Set<OldOneId>(canceledIds);

  const oldOneTrack: OldOneTrackSlot[] = [
    ...sixOldOnes.map((oldOneId, idx) => ({
      slotIndex: idx,
      oldOneId,
      revealed: idx < revealedCount,
      canceledBySigil: idx < revealedCount && canceled.has(oldOneId),
      summoningRatePrinted: OLD_ONE_SLOT_PRINTED_RATES[idx]!,
    })),
    {
      slotIndex: 6,
      oldOneId: 'cthulhu',
      revealed: revealedCount >= 7,
      canceledBySigil: false,
      summoningRatePrinted: 'X',
    },
  ];

  return { ...state, oldOneTrack, unusedOldOnes };
}

function patchInvestigator(
  state: GameState,
  id: InvestigatorId,
  patch: Partial<InvestigatorState>,
): GameState {
  return {
    ...state,
    investigators: state.investigators.map((inv) => {
      if (inv.id !== id) return inv;
      const next = { ...inv, ...patch };
      const sanity = next.sanity;
      return {
        ...next,
        maxSanity: MAX_SANITY,
        isInsane: sanity === 0,
      };
    }),
  };
}

/**
 * Re-assign specific Clue, Relic, and Dread Rising cards across hands, discard,
 * reserve, removed relics, and Player deck while maintaining exact 100% card
 * conservation across every zone.
 */
function arrangePlayerCards(
  state: GameState,
  spec: {
    readonly hands?: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>>;
    readonly discard?: readonly ((c: PlayerCard) => boolean)[];
    readonly reserveTop?: readonly RelicId[];
    readonly removedRelics?: readonly RelicId[];
    readonly topOfDeck?: readonly ((c: PlayerCard) => boolean)[];
    readonly exactDeck?: readonly ((c: PlayerCard) => boolean)[];
    readonly deckLengthTarget?: number;
  },
): GameState {
  const pool: PlayerCard[] = [
    ...state.playerDeck,
    ...state.playerDiscard,
    ...state.relicReserve,
    ...state.investigators.flatMap((inv) => inv.hand),
  ];

  const take = (pred: (c: PlayerCard) => boolean, label: string): PlayerCard => {
    const idx = pool.findIndex(pred);
    if (idx < 0) {
      throw new Error(`Tutorial card arrangement could not find matching card (${label}).`);
    }
    return pool.splice(idx, 1)[0]!;
  };

  const removedIds: RelicId[] = [...state.removedRelics];
  for (const rid of spec.removedRelics ?? []) {
    if (!removedIds.includes(rid)) {
      take(isRelicOf(rid), `removedRelic:${rid}`);
      removedIds.push(rid);
    }
  }

  const reservePinned: RelicCard[] = (spec.reserveTop ?? []).map(
    (rid) => take(isRelicOf(rid), `reserveTop:${rid}`) as RelicCard,
  );

  const topCards: PlayerCard[] = (spec.topOfDeck ?? []).map((pred, i) =>
    take(pred, `topOfDeck[${String(i)}]`),
  );

  const exactDeckCards: PlayerCard[] | null = spec.exactDeck
    ? spec.exactDeck.map((pred, i) => take(pred, `exactDeck[${String(i)}]`))
    : null;

  const nextInvestigators = state.investigators.map((inv) => {
    const preds = spec.hands?.[inv.id];
    if (!preds) {
      return { ...inv, hand: [] as HandCard[] };
    }
    const cards = preds.map(
      (pred, i) =>
        take((c) => c.kind !== 'dread_rising' && pred(c), `hand(${inv.id})[${String(i)}]`) as HandCard,
    );
    return { ...inv, hand: cards };
  });

  const nextDiscard: HandCard[] = (spec.discard ?? []).map(
    (pred, i) =>
      take((c) => c.kind !== 'dread_rising' && pred(c), `discard[${String(i)}]`) as HandCard,
  );

  if (exactDeckCards !== null) {
    const extraRelics: RelicCard[] = [];
    const extraClues: HandCard[] = [];
    const extraDreads: PlayerCard[] = [];
    for (const c of pool) {
      if (c.kind === 'relic') extraRelics.push(c);
      else if (c.kind === 'clue') extraClues.push(c);
      else extraDreads.push(c);
    }
    return {
      ...state,
      investigators: nextInvestigators,
      playerDiscard: [...nextDiscard, ...extraClues],
      relicReserve: [...reservePinned, ...extraRelics],
      removedRelics: removedIds,
      playerDeck: exactDeckCards,
      knownTopDeck: [],
      removedDreadRisingCount: state.removedDreadRisingCount + extraDreads.length,
    };
  }

  const desiredReserveCount = Math.max(reservePinned.length, state.relicReserve.length);
  const nextReserve: RelicCard[] = [...reservePinned];
  for (let i = pool.length - 1; i >= 0 && nextReserve.length < desiredReserveCount; i -= 1) {
    if (pool[i]!.kind === 'relic') {
      nextReserve.push(pool.splice(i, 1)[0] as RelicCard);
    }
  }

  let nextDeck: PlayerCard[] = [...topCards, ...pool];
  let removedDreadCount = state.removedDreadRisingCount;
  const finalDiscard = [...nextDiscard];

  if (spec.deckLengthTarget !== undefined && nextDeck.length > spec.deckLengthTarget) {
    const keepHead = Math.max(topCards.length, spec.deckLengthTarget);
    const trimmed = nextDeck.slice(keepHead);
    nextDeck = nextDeck.slice(0, keepHead);
    for (const c of trimmed) {
      if (c.kind === 'dread_rising') {
        removedDreadCount += 1;
      } else {
        finalDiscard.push(c);
      }
    }
  }

  return {
    ...state,
    investigators: nextInvestigators,
    playerDiscard: finalDiscard,
    relicReserve: nextReserve,
    removedRelics: removedIds,
    playerDeck: nextDeck,
    knownTopDeck: [],
    removedDreadRisingCount: removedDreadCount,
  };
}

function arrangeSummoningDeck(
  state: GameState,
  spec: {
    readonly top?: readonly LocationId[];
    readonly bottom?: readonly LocationId[];
    readonly discard?: readonly LocationId[];
  },
): GameState {
  const used = new Set<LocationId>([
    ...(spec.top ?? []),
    ...(spec.bottom ?? []),
    ...(spec.discard ?? []),
  ]);
  const rest = LOCATION_IDS.filter((id) => !used.has(id));
  return {
    ...state,
    summoningDeck: [...(spec.top ?? []), ...rest, ...(spec.bottom ?? [])],
    summoningDiscard: [...(spec.discard ?? [])],
  };
}

function makeEmptySetupEvent(
  state: GameState,
  title: string,
  narrative: string,
  affectedLocations: readonly LocationId[],
  affectedInvestigators: readonly InvestigatorId[],
): ResolutionEvent {
  const baseSnap = createBoardSnapshot(state);
  const emptyLocs = {} as Record<
    LocationId,
    { readonly id: LocationId; readonly cultists: number; readonly shoggoths: number }
  >;
  for (const id of LOCATION_IDS) {
    emptyLocs[id] = { id, cultists: 0, shoggoths: 0 };
  }
  const emptySnap = { ...baseSnap, locations: emptyLocs };
  return {
    seq: 1,
    kind: 'game_setup',
    severity: 'info',
    title,
    narrative,
    affectedLocations,
    affectedInvestigators,
    before: emptySnap,
    after: emptySnap,
  };
}

function makeSyntheticHistoryEvent(
  state: GameState,
  seq: number,
  partial: Omit<ResolutionEvent, 'seq' | 'before' | 'after'>,
): ResolutionEvent {
  const snap = createBoardSnapshot(state);
  return {
    seq,
    before: snap,
    after: snap,
    ...partial,
  };
}

function getClueUid(state: GameState, invId: InvestigatorId, town: TownId): string {
  const inv = state.investigators.find((i) => i.id === invId)!;
  const card = inv.hand.find((c): c is ClueCard => c.kind === 'clue' && c.town === town);
  if (!card) {
    throw new Error(`Expected ${invId} to hold a ${town} Clue.`);
  }
  return card.uid;
}

// ---------------------------------------------------------------------------
// Module 1 - UI Mastery (`tutorial_m1_ui`)
// ---------------------------------------------------------------------------

function buildM1UiScenario(): TutorialScenario {
  const { state: raw } = makeBaseTutorialState(['esotericist', 'slayer', 'correspondent'], {
    seed: 192601,
    difficulty: 'standard',
  });

  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 3,
      portland_head_light: 2,
      quoddy_shipyard: 2,
      harbor_fish_market: 2,
      kenduskeag_cafe: 1,
    },
    {
      portland_head_light: 1,
      thunder_hole_wharf: 1,
    },
  );
  state = withGates(state, { bangor: { sealed: true, warded: false } });
  state = withOldOneTrack(
    state,
    ['dagon', 'yig', 'hastur', 'ithaqua', 'nyarlathotep', 'yog_sothoth'],
    2,
  );
  state = patchInvestigator(state, 'esotericist', { locationId: 'old_port_precinct', sanity: 4 });
  state = patchInvestigator(state, 'slayer', { locationId: 'portland_head_light', sanity: 4 });
  state = patchInvestigator(state, 'correspondent', { locationId: 'penobscot_inn', sanity: 4 });

  const wave1Top: readonly LocationId[] = [
    'observatory_hill',
    'portland_head_light',
    'quoddy_shipyard',
    'harbor_fish_market',
  ];
  const discardCards: readonly LocationId[] = [
    'caribou_bog',
    'tidewater_curios',
    'jordan_pond_lodge',
  ];
  state = arrangeSummoningDeck(state, { top: wave1Top, discard: discardCards });
  state = arrangePlayerCards(state, {
    hands: {
      esotericist: [isClueOf('portland'), isClueOf('portland'), isRelicOf('fresnel_lens')],
      slayer: [isClueOf('portland'), isClueOf('bar_harbor')],
      correspondent: [
        isClueOf('portland'),
        isClueOf('portland'),
        isRelicOf('granite_ward_stone'),
      ],
    },
    discard: [isClueOf('bangor'), isClueOf('bangor'), isClueOf('bangor'), isClueOf('bangor'), isClueOf('bangor')],
    deckLengthTarget: 26,
  });

  // Align public draw history with Dread Rising removal count
  const removedDreads = state.removedDreadRisingCount;
  state = {
    ...state,
    turnNumber: 5,
    actionsRemaining: 4,
    totalPlayerDeckDraws: 12,
    dreadRisingDrawIndices: removedDreads > 0
      ? Array.from({ length: removedDreads }, (_, i) => 4 + i * 3)
      : [],
    eventSeq: 9,
  };
  assertInvariants(state);

  // Build authentic public history so Summoning Waves shows Wave 1 (4 cards) + Discard (3 cards)
  const initialEvents: ResolutionEvent[] = [
    makeEmptySetupEvent(
      state,
      'Expedition Underway Across Maine',
      'Bangor Gate is sealed; Portland and Bar Harbor remain under heavy pressure.',
      ['union_station'],
      ['esotericist', 'slayer', 'correspondent'],
    ),
    ...wave1Top.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 2 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} was drawn earlier in the expedition.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
    makeSyntheticHistoryEvent(state, 6, {
      kind: 'summoning_discard_reshuffled',
      severity: 'warning',
      title: 'Cultists Regroup',
      narrative: 'Four previously discarded Summoning cards were reshuffled onto the top of the deck as Wave 1.',
      affectedLocations: [...wave1Top],
      affectedInvestigators: [],
    }),
    ...discardCards.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 7 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} now rests in the Summoning discard pile.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
  ];

  // Generate 2 real atomic Summoning beat events for Step 1.3 Preview Beat without mutating `state`
  const previewBase: GameState = {
    ...state,
    turnPhase: 'summon',
    actionsRemaining: 0,
  };
  const previewStep = applyAction(previewBase, { type: 'advance_summon' });
  const previewEvents = previewStep.events.slice(0, 4);

  return {
    id: 'tutorial_m1_ui',
    module: 'm1',
    playerCount: 3,
    title: 'Module 1: Chart, Lenses & Expedition UI',
    summary:
      'Explore the Maine chart, Threat Lens, Teamwork Inventory, Deck Ledger (Wave 1 vs Discard), Safe Undo, Map Pings, and AI Strategy Coach.',
    state,
    initialEvents,
    previewEvents,
    expectedScriptedActions: [{ type: 'walk', to: 'custom_house_lodge' }],
  };
}

// ---------------------------------------------------------------------------
// Module 2 - 8 Scripted Core-Rules Micro-Turns (`tutorial_m2_1` .. `tutorial_m2_8`)
// ---------------------------------------------------------------------------

function buildM2Step1(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192621,
  });
  let state = setBoardMonsters(
    raw,
    {
      old_port_precinct: 1,
      timber_homestead: 1,
      quoddy_shipyard: 1,
      acadia_pines: 1,
    },
    { caribou_bog: 1 },
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'union_station', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'kenduskeag_cafe', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [isClueOf('bangor'), isClueOf('portland')],
      physician: [isClueOf('eastport')],
    },
  });
  state = { ...state, actionsRemaining: 4 };
  assertInvariants(state);

  const bangorUid = getClueUid(state, 'investigator', 'bangor');
  return {
    id: 'tutorial_m2_1',
    module: 'm2',
    playerCount: 2,
    title: '2.1 Actions, Walk & Take Bus',
    summary:
      'Spend 1 action to walk along a coastal road, return to a Bus Stop, and spend a Bangor Clue to ride directly to Penobscot Inn.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [
      { type: 'walk', to: 'observatory_hill' },
      { type: 'walk', to: 'union_station' },
      { type: 'take_bus', to: 'penobscot_inn', discardCardUid: bangorUid },
    ],
  };
}

function buildM2Step2(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192622,
  });
  let state = setBoardMonsters(
    raw,
    { observatory_hill: 1, kenduskeag_cafe: 1, quoddy_shipyard: 1 },
    { caribou_bog: 1 },
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'sawmill_ruins', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'union_station', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [isClueOf('portland'), isClueOf('portland')],
      physician: [isClueOf('bangor')],
    },
  });
  state = {
    ...state,
    actionsRemaining: 4,
    rngState: findRngStateForDieSequence(['lose_1_sanity']),
  };
  assertInvariants(state);

  return {
    id: 'tutorial_m2_2',
    module: 'm2',
    playerCount: 2,
    title: '2.2 Traverse Gate & Sanity Die',
    summary:
      'Step through the open Bangor Gate directly to Portland Head Light and resolve the mandatory Sanity Die roll.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [{ type: 'use_gate', to: 'portland_head_light' }],
  };
}

function buildM2Step3(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['slayer', 'physician'], {
    seed: 192623,
  });
  let state = setBoardMonsters(
    raw,
    { munjoy_wharf: 2, timber_homestead: 1, quoddy_shipyard: 1 },
    { munjoy_wharf: 1 },
  );
  state = patchInvestigator(state, 'slayer', { locationId: 'munjoy_wharf', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'union_station', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      slayer: [isClueOf('portland')],
      physician: [isClueOf('bangor')],
    },
    reserveTop: ['beacon_lamp'],
  });
  state = { ...state, actionsRemaining: 4 };
  assertInvariants(state);

  return {
    id: 'tutorial_m2_3',
    module: 'm2',
    playerCount: 2,
    title: '2.3 Defeating Cultists & Shoggoths',
    summary:
      'Clear Cultists at Munjoy Wharf, then slay the Shoggoth (1 action once/turn as Sane Harpooner) to claim a Reserve Relic.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [{ type: 'defeat_cultist' }, { type: 'defeat_shoggoth' }],
  };
}

function buildM2Step4(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192624,
  });
  let state = setBoardMonsters(
    raw,
    { old_port_precinct: 1, timber_homestead: 1, quoddy_shipyard: 1 },
    { portland_head_light: 1 },
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'observatory_hill', sanity: 1 });
  state = patchInvestigator(state, 'physician', { locationId: 'cedar_chapel', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('portland'),
      ],
      physician: [isClueOf('bangor')],
    },
  });
  state = {
    ...state,
    actionsRemaining: 4,
    rngState: findRngStateForDieSequence(['lose_1_sanity']),
  };
  assertInvariants(state);

  const portlandUids = state.investigators[0]!.hand.map((c) => c.uid);
  return {
    id: 'tutorial_m2_4',
    module: 'm2',
    playerCount: 2,
    title: '2.4 Insanity Flip & Sanctuary Cure',
    summary:
      'Enter Portland Head Light at 1 Sanity to experience an Insanity flip, then seal the Gate to trigger the Sanctuary Cure prompt.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [
      { type: 'walk', to: 'portland_head_light' },
      { type: 'seal_gate', discardCardUids: portlandUids },
      {
        type: 'resolve_insane_sanctuary',
        investigatorId: 'investigator',
        sanctuary: 'cedar_chapel',
      },
    ],
  };
}

function buildM2Step5(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192625,
  });
  let state = setBoardMonsters(
    raw,
    { observatory_hill: 1, timber_homestead: 1, quoddy_shipyard: 1 },
    { caribou_bog: 1 },
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'old_port_precinct', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'old_port_precinct', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [isClueOf('portland'), isRelicOf('fresnel_lens')],
      physician: [isClueOf('portland'), isClueOf('bangor')],
    },
  });
  state = {
    ...state,
    actionsRemaining: 4,
    rngState: findRngStateForDieSequence(['blank']),
  };
  assertInvariants(state);

  const physPortlandUid = getClueUid(state, 'physician', 'portland');
  return {
    id: 'tutorial_m2_5',
    module: 'm2',
    playerCount: 2,
    title: '2.5 Sharing Cards & Playing Relics',
    summary:
      'Trade a matching Portland Clue at Old Port Precinct, then play Abyssal Fresnel Lens for 0 actions (rolling Sanity) to discount the next Gate Seal.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [
      { type: 'take_clue', fromInvestigatorId: 'physician', cardUid: physPortlandUid },
      {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_fresnel_lens',
        payload: { relicId: 'fresnel_lens' },
      },
    ],
  };
}

function buildM2Step6(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['physician', 'slayer'], {
    seed: 192626,
  });
  let state = setBoardMonsters(
    raw,
    { observatory_hill: 2, old_port_precinct: 1, munjoy_wharf: 1 },
    { caribou_bog: 1 },
  );
  state = withGates(state, {
    bangor: { sealed: true, warded: true },
    eastport: { sealed: true, warded: false },
  });
  state = patchInvestigator(state, 'physician', { locationId: 'portland_head_light', sanity: 4 });
  state = patchInvestigator(state, 'slayer', { locationId: 'union_station', sanity: 4 });
  state = arrangePlayerCards(state, {
    hands: {
      physician: [
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('portland'),
      ],
      slayer: [isClueOf('bangor')],
    },
    removedRelics: ['fresnel_lens', 'granite_ward_stone'],
  });
  state = {
    ...state,
    actionsRemaining: 4,
    activeRelicEffects: {
      ...state.activeRelicEffects,
      nextGateSealCostReduction: 1,
    },
  };
  assertInvariants(state);

  const portlandUids = state.investigators[0]!.hand.map((c) => c.uid);
  return {
    id: 'tutorial_m2_6',
    module: 'm2',
    playerCount: 2,
    title: '2.6 Sealing a Gate',
    summary:
      'Use active Abyssal Fresnel Lens (-1 Clue) to seal Portland Head Light (Gate 3 of 4), watching the Gate flip Sealed and clearing 1 Cultist from every Portland location.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [
      { type: 'seal_gate', discardCardUids: portlandUids },
    ],
  };
}

function buildM2Step7(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192627,
  });
  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 2,
      quoddy_shipyard: 2,
      harbor_fish_market: 1,
    },
    { timber_homestead: 1 },
  );
  state = withOldOneTrack(
    state,
    ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'azathoth'],
    0,
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'union_station', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'kenduskeag_cafe', sanity: 4 });
  state = arrangeSummoningDeck(state, {
    discard: ['observatory_hill', 'quoddy_shipyard', 'harbor_fish_market'],
    bottom: ['caribou_bog'],
  });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('bangor'),
        isClueOf('bangor'),
        isClueOf('eastport'),
        isClueOf('eastport'),
        isClueOf('bar_harbor'),
      ],
      physician: [isClueOf('bangor')],
    },
    topOfDeck: [isDreadRising, isClueOf('bar_harbor')],
  });
  state = {
    ...state,
    turnPhase: 'actions',
    actionsRemaining: 0,
    rngState: findRngStateForDieSequence(['lose_1_sanity']),
  };
  assertInvariants(state);

  const discardUid = state.investigators[0]!.hand[6]!.uid;
  return {
    id: 'tutorial_m2_7',
    module: 'm2',
    playerCount: 2,
    title: '2.7 Draw 2 Cards, Dread Rising & Hand Limit',
    summary:
      'End Actions and draw 2 Player Cards (Dread Rising + 1 Clue) to walk through all 4 Dread Rising steps (including Cultists Regroup) and discard down to 7 cards.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [
      { type: 'end_actions' },
      { type: 'advance_draw' },
      {
        type: 'resolve_hand_limit_discard',
        investigatorId: 'investigator',
        cardUid: discardUid,
      },
    ],
  };
}

function buildM2Step8(): TutorialScenario {
  const { state: raw, setupEvents } = makeBaseTutorialState(['investigator', 'physician'], {
    seed: 192628,
  });
  // Seal Bangor & Eastport so tidal_wharves -> acadia_pines -> harbor_fish_market is a unique
  // tie-free shortest path toward open Bar Harbor Gate (bass_harbor_light).
  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 3,
      old_port_precinct: 1,
      harbor_fish_market: 1,
    },
    { tidal_wharves: 1 },
  );
  state = withGates(state, {
    bangor: { sealed: true, warded: false },
    eastport: { sealed: true, warded: false },
  });
  state = withOldOneTrack(
    state,
    ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'azathoth'],
    3,
  );
  state = patchInvestigator(state, 'investigator', { locationId: 'union_station', sanity: 4 });
  state = patchInvestigator(state, 'physician', { locationId: 'kenduskeag_cafe', sanity: 4 });
  state = arrangeSummoningDeck(state, {
    top: ['jordan_pond_lodge', 'observatory_hill'],
    discard: ['quoddy_shipyard', 'caribou_bog'],
  });
  state = arrangePlayerCards(state, {
    hands: {
      investigator: [isClueOf('portland'), isClueOf('bar_harbor')],
      physician: [isClueOf('bar_harbor')],
    },
  });
  state = {
    ...state,
    turnNumber: 7,
    turnPhase: 'summon',
    actionsRemaining: 0,
    totalPlayerDeckDraws: 12,
  };
  assertInvariants(state);

  return {
    id: 'tutorial_m2_8',
    module: 'm2',
    playerCount: 2,
    title: '2.8 Summoning Phase & 5 Loss Conditions',
    summary:
      'Reveal 2 Summoning cards: Jordan Pond Lodge advances the Shoggoth toward Bass Harbor Light, and Observatory Hill (3 Cultists) triggers a Rite of Awakening jumping the rate from 2 to 3.',
    state,
    initialEvents: setupEvents,
    expectedScriptedActions: [{ type: 'advance_summon' }],
  };
}

// ---------------------------------------------------------------------------
// Module 3 - 2P / 3P / 4P Live V2 Coach Practice Drills
// ---------------------------------------------------------------------------

function getModule3Roster(playerCount: PlayerCount): readonly InvestigatorId[] {
  if (playerCount === 2) return ['investigator', 'slayer'];
  if (playerCount === 3) return ['investigator', 'slayer', 'esotericist'];
  return ['investigator', 'slayer', 'esotericist', 'correspondent'];
}

function buildM3OpeningDrill(playerCount: PlayerCount): TutorialScenario {
  const roles = getModule3Roster(playerCount);
  const { state: raw, setupEvents } = makeBaseTutorialState(roles, {
    seed: 192630 + playerCount,
    difficulty: 'standard',
  });

  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 3,
      quoddy_shipyard: 3,
      timber_homestead: 2,
      harbor_fish_market: 2,
      old_port_precinct: 1,
      jordan_pond_lodge: 1,
    },
    { caribou_bog: 1 },
  );
  state = withOldOneTrack(
    state,
    ['dagon', 'yig', 'hastur', 'ithaqua', 'nyarlathotep', 'yog_sothoth'],
    0,
  );
  for (const id of roles) {
    state = patchInvestigator(state, id, { locationId: 'union_station', sanity: 4 });
  }

  const hands: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>> =
    playerCount === 2
      ? {
          investigator: [
            isClueOf('portland'),
            isClueOf('portland'),
            isClueOf('bangor'),
            isClueOf('eastport'),
          ],
          slayer: [
            isClueOf('portland'),
            isClueOf('portland'),
            isClueOf('bar_harbor'),
            isRelicOf('fresnel_lens'),
          ],
        }
      : playerCount === 3
        ? {
            investigator: [isClueOf('portland'), isClueOf('portland'), isClueOf('bangor')],
            slayer: [isClueOf('portland'), isClueOf('bar_harbor'), isRelicOf('beacon_lamp')],
            esotericist: [isClueOf('portland'), isClueOf('eastport'), isClueOf('bangor')],
          }
        : {
            investigator: [isClueOf('portland'), isClueOf('portland')],
            slayer: [isClueOf('portland'), isClueOf('bar_harbor')],
            esotericist: [isClueOf('portland'), isClueOf('bangor')],
            correspondent: [isClueOf('eastport'), isRelicOf('granite_ward_stone')],
          };

  state = arrangeSummoningDeck(state, {
    discard: [
      'observatory_hill',
      'quoddy_shipyard',
      'timber_homestead',
      'harbor_fish_market',
      'old_port_precinct',
      'jordan_pond_lodge',
      'caribou_bog',
    ],
  });
  state = arrangePlayerCards(state, { hands });
  state = { ...state, turnNumber: 1, actionsRemaining: 4, totalPlayerDeckDraws: 0 };
  assertInvariants(state);

  return {
    id: getModule3DrillScenarioId(playerCount, 'opening'),
    module: 'm3',
    playerCount,
    drillKind: 'opening',
    title: `Drill A (${String(playerCount)}P): Opening Consolidation`,
    summary:
      'Turn 1 decision drill: balance immediate co-located Portland Clue consolidation against clearing the 3-Cultist Observatory Hill cluster.',
    state,
    initialEvents: setupEvents,
  };
}

function buildM3TriageDrill(playerCount: PlayerCount): TutorialScenario {
  const roles = getModule3Roster(playerCount);
  const { state: raw } = makeBaseTutorialState(roles, {
    seed: 192640 + playerCount,
    difficulty: 'standard',
  });

  // Cultist supply = 26 - 16 = 10 (< 12!), Wave-1 flashpoint at observatory_hill (3),
  // Shoggoth 1 step from open Gate bass_harbor_light at thunder_hole_wharf!
  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 3,
      old_port_precinct: 2,
      munjoy_wharf: 2,
      quoddy_shipyard: 3,
      tidewater_curios: 2,
      harbor_fish_market: 2,
      acadia_pines: 2,
    },
    {
      thunder_hole_wharf: 1,
      timber_homestead: 1,
    },
  );
  state = withGates(state, { bangor: { sealed: true, warded: false } });
  state = withOldOneTrack(
    state,
    ['dagon', 'yig', 'hastur', 'ithaqua', 'nyarlathotep', 'yog_sothoth'],
    2,
  );

  state = patchInvestigator(state, 'investigator', { locationId: 'old_port_precinct', sanity: 3 });
  state = patchInvestigator(state, 'slayer', { locationId: 'harbor_fish_market', sanity: 3 });
  if (playerCount >= 3) {
    state = patchInvestigator(state, 'esotericist', { locationId: 'quoddy_shipyard', sanity: 4 });
  }
  if (playerCount === 4) {
    state = patchInvestigator(state, 'correspondent', {
      locationId: 'portland_head_light',
      sanity: 3,
    });
  }

  const wave1: readonly LocationId[] = [
    'observatory_hill',
    'quoddy_shipyard',
    'harbor_fish_market',
    'old_port_precinct',
  ];
  const discard: readonly LocationId[] = ['caribou_bog', 'timber_homestead', 'acadia_pines'];
  state = arrangeSummoningDeck(state, { top: wave1, discard });

  const hands: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>> = {
    investigator: [
      isClueOf('portland'),
      isClueOf('portland'),
      isClueOf('portland'),
      isRelicOf('beacon_lamp'),
    ],
    slayer: [isClueOf('bar_harbor'), isClueOf('bar_harbor'), isClueOf('portland')],
    ...(playerCount >= 3
      ? {
          esotericist: [
            isClueOf('eastport'),
            isClueOf('eastport'),
            isRelicOf('granite_ward_stone'),
          ],
        }
      : {}),
    ...(playerCount === 4
      ? { correspondent: [isClueOf('portland'), isClueOf('eastport'), isClueOf('bar_harbor')] }
      : {}),
  };

  state = arrangePlayerCards(state, {
    hands,
    discard: [
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
    ],
    deckLengthTarget: 22,
  });

  const remDread = state.removedDreadRisingCount;
  state = {
    ...state,
    turnNumber: 6,
    actionsRemaining: 4,
    totalPlayerDeckDraws: 12,
    dreadRisingDrawIndices:
      remDread > 0 ? Array.from({ length: remDread }, (_, i) => 4 + i * 3) : [],
    eventSeq: 9,
  };
  assertInvariants(state);

  const initialEvents: ResolutionEvent[] = [
    makeEmptySetupEvent(
      state,
      'Midgame Crisis: Turn 6',
      'Cultist supply is down to 10; Observatory Hill sits in Wave 1 with 3 Cultists.',
      ['observatory_hill', 'thunder_hole_wharf'],
      [...roles],
    ),
    ...wave1.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 2 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} was previously summoned.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
    makeSyntheticHistoryEvent(state, 6, {
      kind: 'summoning_discard_reshuffled',
      severity: 'warning',
      title: 'Cultists Regroup',
      narrative: 'Observatory Hill and three other flashpoints are now stacked on top of the Summoning deck.',
      affectedLocations: [...wave1],
      affectedInvestigators: [],
    }),
    ...discard.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 7 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} is in the Summoning discard pile.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
  ];

  return {
    id: getModule3DrillScenarioId(playerCount, 'triage'),
    module: 'm3',
    playerCount,
    drillKind: 'triage',
    title: `Drill B (${String(playerCount)}P): Hot-Wave & Shoggoth Triage`,
    summary:
      'Turn 6 triage drill: defuse a Wave-1 3-Cultist flashpoint, stop a Shoggoth 1 step from Bass Harbor Light, and protect a low Cultist supply (10 left).',
    state,
    initialEvents,
  };
}

function buildM3EndgameDrill(playerCount: PlayerCount): TutorialScenario {
  const roles = getModule3Roster(playerCount);
  const { state: raw } = makeBaseTutorialState(roles, {
    seed: 192650 + playerCount,
    difficulty: 'standard',
  });

  let state = setBoardMonsters(
    raw,
    {
      observatory_hill: 2,
      old_port_precinct: 2,
      harbor_fish_market: 3,
      criterion_theater: 2,
      acadia_pines: 2,
      munjoy_wharf: 1,
    },
    {
      thunder_hole_wharf: 1,
      jordan_pond_lodge: 1,
    },
  );
  state = withGates(state, {
    bangor: { sealed: true, warded: true },
    eastport: { sealed: true, warded: false },
  });
  state = withOldOneTrack(
    state,
    ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
    4,
  );

  // Co-locate Detective & Slayer at Portland Head Light so immediate Clue trade + Fresnel Lens + Seal Gate 3 is legal!
  state = patchInvestigator(state, 'investigator', { locationId: 'portland_head_light', sanity: 2 });
  state = patchInvestigator(state, 'slayer', { locationId: 'portland_head_light', sanity: 3 });
  if (playerCount >= 3) {
    state = patchInvestigator(state, 'esotericist', { locationId: 'bass_harbor_light', sanity: 2 });
  }
  if (playerCount === 4) {
    state = patchInvestigator(state, 'correspondent', {
      locationId: 'harbor_fish_market',
      sanity: 3,
    });
  }

  const wave1: readonly LocationId[] = [
    'harbor_fish_market',
    'observatory_hill',
    'criterion_theater',
  ];
  const discard: readonly LocationId[] = ['acadia_pines', 'munjoy_wharf'];
  state = arrangeSummoningDeck(state, { top: wave1, discard });

  const hands: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>> = {
    investigator: [
      isClueOf('portland'),
      isClueOf('portland'),
      isClueOf('portland'),
      isClueOf('bar_harbor'),
      isRelicOf('fresnel_lens'),
    ],
    slayer: [
      isClueOf('portland'),
      isClueOf('bar_harbor'),
      isClueOf('bar_harbor'),
      isRelicOf('caulked_iron_box'),
    ],
    ...(playerCount >= 3
      ? {
          esotericist: [
            isClueOf('bar_harbor'),
            isClueOf('bar_harbor'),
            isClueOf('bar_harbor'),
            isRelicOf('granite_ward_stone'),
          ],
        }
      : {}),
    ...(playerCount === 4
      ? { correspondent: [isClueOf('bar_harbor'), isClueOf('bar_harbor'), isRelicOf('granite_fetish')] }
      : {}),
  };

  state = arrangePlayerCards(state, {
    hands,
    discard: [
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('bangor'),
      isClueOf('eastport'),
      isClueOf('eastport'),
      isClueOf('eastport'),
      isClueOf('eastport'),
      isClueOf('eastport'),
    ],
    deckLengthTarget: 12,
  });

  const remDread = state.removedDreadRisingCount;
  state = {
    ...state,
    turnNumber: 11,
    actionsRemaining: 4,
    totalPlayerDeckDraws: 22,
    dreadRisingDrawIndices:
      remDread > 0 ? Array.from({ length: remDread }, (_, i) => 5 + i * 5) : [],
    eventSeq: 7,
  };
  assertInvariants(state);

  const initialEvents: ResolutionEvent[] = [
    makeEmptySetupEvent(
      state,
      'Endgame Gate Race: Turn 11',
      'Two Gates are sealed and four Old Ones have awakened (Rate 3). Sequence Relics and Clue trades to close the final two Gates.',
      ['portland_head_light', 'bass_harbor_light'],
      [...roles],
    ),
    ...wave1.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 2 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} was summoned earlier.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
    makeSyntheticHistoryEvent(state, 5, {
      kind: 'summoning_discard_reshuffled',
      severity: 'warning',
      title: 'Cultists Regroup',
      narrative: 'Harbor Fish Market (3 Cultists) sits near the top of Wave 1.',
      affectedLocations: [...wave1],
      affectedInvestigators: [],
    }),
    ...discard.map((locId, idx) =>
      makeSyntheticHistoryEvent(state, 6 + idx, {
        kind: 'summoning_card_revealed',
        severity: 'info',
        title: `Summoning Card: ${LOCATIONS[locId].name}`,
        narrative: `${LOCATIONS[locId].name} is in the Summoning discard pile.`,
        affectedLocations: [locId],
        affectedInvestigators: [],
        cardRevealed: { deck: 'summoning', label: LOCATIONS[locId].name, locationId: locId },
      }),
    ),
  ];

  return {
    id: getModule3DrillScenarioId(playerCount, 'endgame'),
    module: 'm3',
    playerCount,
    drillKind: 'endgame',
    title: `Drill C (${String(playerCount)}P): Endgame Gate Race & Relic Timing`,
    summary:
      'Turn 11 endgame drill: sequence Relic timing (Abyssal Fresnel Lens, Caulked Iron Strongbox, Granite Ward Stone) and Gate traversal before deck exhaustion or Cthulhu awakens.',
    state,
    initialEvents,
  };
}

// ---------------------------------------------------------------------------
// Public On-Demand Scenario Factory
// ---------------------------------------------------------------------------

/**
 * Build a fresh, deterministic, `assertInvariants`-verified `TutorialScenario`
 * for any Module 1, Module 2, or Module 3 step. Safe to call repeatedly for
 * instant `Reset Step` rollback.
 */
export function buildTutorialScenario(id: TutorialScenarioId): TutorialScenario {
  switch (id) {
    case 'tutorial_m1_ui':
      return buildM1UiScenario();
    case 'tutorial_m2_1':
      return buildM2Step1();
    case 'tutorial_m2_2':
      return buildM2Step2();
    case 'tutorial_m2_3':
      return buildM2Step3();
    case 'tutorial_m2_4':
      return buildM2Step4();
    case 'tutorial_m2_5':
      return buildM2Step5();
    case 'tutorial_m2_6':
      return buildM2Step6();
    case 'tutorial_m2_7':
      return buildM2Step7();
    case 'tutorial_m2_8':
      return buildM2Step8();
    case 'tutorial_m3_2p_opening':
      return buildM3OpeningDrill(2);
    case 'tutorial_m3_2p_triage':
      return buildM3TriageDrill(2);
    case 'tutorial_m3_2p_endgame':
      return buildM3EndgameDrill(2);
    case 'tutorial_m3_3p_opening':
      return buildM3OpeningDrill(3);
    case 'tutorial_m3_3p_triage':
      return buildM3TriageDrill(3);
    case 'tutorial_m3_3p_endgame':
      return buildM3EndgameDrill(3);
    case 'tutorial_m3_4p_opening':
      return buildM3OpeningDrill(4);
    case 'tutorial_m3_4p_triage':
      return buildM3TriageDrill(4);
    case 'tutorial_m3_4p_endgame':
      return buildM3EndgameDrill(4);
  }
}
