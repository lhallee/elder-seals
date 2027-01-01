/**
 * Eight rich, strictly invariant-valid fixture scenarios and real atomic
 * `ResolutionEvent[]` traces for visual inspection, Storybook/showcase mode,
 * Event Resolution Theater verification, and automated tests.
 */

import {
  LOCATION_IDS,
  OLD_ONE_SLOT_PRINTED_RATES,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWNS,
} from './catalog';
import { getLegalActions } from './actions';
import { assertInvariants } from './invariants';
import { applyAction, createGame } from './resolver';
import type {
  ClueCard,
  GameState,
  HandCard,
  InvestigatorId,
  LocationId,
  OldOneId,
  OldOneTrackSlot,
  PlayerCard,
  RelicCard,
  RelicId,
  ResolutionEvent,
  TownId,
} from './types';

export type FixtureId =
  | 'setup'
  | 'midgame_crisis'
  | 'shoggoth_at_gate'
  | 'dread_rising_cascade'
  | 'insane_investigator'
  | 'relic_interrupt'
  | 'victory'
  | 'defeat';

export interface GameFixture {
  readonly id: FixtureId;
  readonly label: string;
  readonly description: string;
  readonly state: GameState;
  readonly sampleEvents: readonly ResolutionEvent[];
}

// ---------------------------------------------------------------------------
// Internal Invariant-Preserving Builders
// ---------------------------------------------------------------------------

function makeEmptyLocations(): Record<LocationId, { id: LocationId; cultists: number; shoggoths: number }> {
  const locs = {} as Record<LocationId, { id: LocationId; cultists: number; shoggoths: number }>;
  for (const id of LOCATION_IDS) {
    locs[id] = { id, cultists: 0, shoggoths: 0 };
  }
  return locs;
}

function setBoardMonsters(
  state: GameState,
  cultistsByLoc: Partial<Record<LocationId, number>>,
  shoggothsByLoc: Partial<Record<LocationId, number>>,
  azathothRemoved = 0,
): GameState {
  const locations = makeEmptyLocations();
  let totalCultists = 0;
  let totalShoggoths = 0;

  for (const [id, count] of Object.entries(cultistsByLoc) as [LocationId, number][]) {
    locations[id] = { ...locations[id], cultists: count };
    totalCultists += count;
  }
  for (const [id, count] of Object.entries(shoggothsByLoc) as [LocationId, number][]) {
    locations[id] = { ...locations[id], shoggoths: count };
    totalShoggoths += count;
  }

  return {
    ...state,
    locations,
    cultistSupply: TOTAL_CULTIST_SUPPLY - totalCultists - azathothRemoved,
    azathothRemovedCultists: azathothRemoved,
    shoggothSupply: TOTAL_SHOGGOTH_SUPPLY - totalShoggoths,
  };
}

function buildOldOneTrack(
  sixOldOnes: readonly [OldOneId, OldOneId, OldOneId, OldOneId, OldOneId, OldOneId],
  revealedCount: number,
  canceledIds: readonly OldOneId[] = [],
): { readonly oldOneTrack: readonly OldOneTrackSlot[]; readonly unusedOldOnes: readonly OldOneId[] } {
  const allNonCthulhu: OldOneId[] = [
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
  const onTrack = new Set<OldOneId>(sixOldOnes);
  const unusedOldOnes = allNonCthulhu.filter((id) => !onTrack.has(id));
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
  return { oldOneTrack, unusedOldOnes };
}

/**
 * Re-assign specific Clue / Relic cards to investigator hands, discard, and
 * top-of-deck while preserving exact 100% card conservation across all zones.
 */
function arrangeCards(
  state: GameState,
  spec: {
    readonly hands?: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>>;
    readonly discard?: readonly ((c: PlayerCard) => boolean)[];
    readonly topOfDeck?: readonly ((c: PlayerCard) => boolean)[];
  },
): GameState {
  // Gather every HandCard from deck, discard, hands, and reserve; keep Dread Rising cards separately
  const pool: PlayerCard[] = [
    ...state.playerDeck,
    ...state.playerDiscard,
    ...state.relicReserve,
    ...state.investigators.flatMap((inv) => inv.hand),
  ];

  const takeMatching = (pred: (c: PlayerCard) => boolean): PlayerCard => {
    const idx = pool.findIndex(pred);
    if (idx === -1) {
      throw new Error('Fixture card arrangement could not find matching card in pool.');
    }
    const [card] = pool.splice(idx, 1);
    return card!;
  };

  // Reserve top-of-deck first (so Dread Rising cards can be placed cleanly on top)
  const topCards: PlayerCard[] = (spec.topOfDeck ?? []).map(takeMatching);

  const nextInvestigators = state.investigators.map((inv) => {
    const preds = spec.hands?.[inv.id];
    if (!preds) {
      return { ...inv, hand: [] as HandCard[] };
    }
    const cards = preds.map((p) => {
      const c = takeMatching((x) => x.kind !== 'dread_rising' && p(x));
      return c as HandCard;
    });
    return { ...inv, hand: cards };
  });

  const nextDiscard: HandCard[] = (spec.discard ?? []).map(
    (p) => takeMatching((x) => x.kind !== 'dread_rising' && p(x)) as HandCard,
  );

  // Put unused relics back in relicReserve up to original reserve size (or whatever relics remain)
  const desiredReserveCount = state.relicReserve.length;
  const nextReserve: RelicCard[] = [];
  for (let i = pool.length - 1; i >= 0 && nextReserve.length < desiredReserveCount; i -= 1) {
    if (pool[i]!.kind === 'relic') {
      nextReserve.push(pool.splice(i, 1)[0] as RelicCard);
    }
  }

  // Remaining pool forms the rest of playerDeck
  const nextPlayerDeck: PlayerCard[] = [...topCards, ...pool];

  return {
    ...state,
    investigators: nextInvestigators,
    playerDiscard: nextDiscard,
    relicReserve: nextReserve,
    playerDeck: nextPlayerDeck,
    knownTopDeck: [],
  };
}

const isClueOf = (town: TownId) => (c: PlayerCard): boolean =>
  c.kind === 'clue' && c.town === town;
const isRelicOf = (relicId: RelicId) => (c: PlayerCard): boolean =>
  c.kind === 'relic' && c.relicId === relicId;
const isDreadRising = (c: PlayerCard): boolean => c.kind === 'dread_rising';

// ---------------------------------------------------------------------------
// Fixture Constructors (All Verified by `assertInvariants`)
// ---------------------------------------------------------------------------

function buildSetupFixture(): GameFixture {
  const created = createGame({
    seed: 192601,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
      { investigatorId: 'physician', displayName: 'Dr. Clara Whitmore' },
      { investigatorId: 'slayer', displayName: 'Evelyn Crowe' },
      { investigatorId: 'illusionist', displayName: 'Julian Vance' },
    ],
  });
  assertInvariants(created.state);
  return {
    id: 'setup',
    label: 'Fresh Expedition Setup',
    description:
      'Turn 1 at Union Station (Portland) with 4 investigators, 12 seeded Cultists, and 1 Shoggoth.',
    state: created.state,
    sampleEvents: created.events,
  };
}

function buildMidgameCrisisFixture(): GameFixture {
  const base = createGame({
    seed: 192602,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
      { investigatorId: 'physician', displayName: 'Dr. Clara Whitmore' },
      { investigatorId: 'slayer', displayName: 'Evelyn Crowe' },
      { investigatorId: 'esotericist', displayName: 'Miriam Holloway' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['ithaqua', 'nyarlathotep', 'azathoth', 'yig', 'hastur', 'dagon'],
    3,
  );

  let state: GameState = {
    ...base,
    turnNumber: 14,
    activePlayerIndex: 0,
    turnPhase: 'actions',
    actionsRemaining: 3,
    oldOneTrack,
    unusedOldOnes,
    gates: {
      portland: { town: 'portland', locationId: TOWNS.portland.gateLocationId, sealed: true, warded: true },
      bangor: { town: 'bangor', locationId: TOWNS.bangor.gateLocationId, sealed: true, warded: false },
      eastport: { town: 'eastport', locationId: TOWNS.eastport.gateLocationId, sealed: false, warded: false },
      bar_harbor: { town: 'bar_harbor', locationId: TOWNS.bar_harbor.gateLocationId, sealed: false, warded: false },
    },
    investigators: base.investigators.map((inv) => {
      if (inv.id === 'investigator') {
        return { ...inv, locationId: 'sardine_cannery', sanity: 2 };
      }
      if (inv.id === 'physician') {
        return { ...inv, locationId: 'passamaquoddy_infirmary', sanity: 3 };
      }
      if (inv.id === 'slayer') {
        return { ...inv, locationId: 'harbor_fish_market', sanity: 1 };
      }
      return { ...inv, locationId: 'cedar_chapel', sanity: 4 };
    }),
  };

  state = setBoardMonsters(
    state,
    {
      sardine_cannery: 2, // Ithaqua blocks Arthur from walking out until defeating 1 Cultist!
      passamaquoddy_infirmary: 3,
      tidewater_curios: 2,
      old_sow_promenade: 1,
      harbor_fish_market: 2,
      bass_harbor_light: 3,
      acadia_pines: 2,
      caribou_bog: 1,
    },
    {
      tidal_wharves: 1,
      thunder_hole_wharf: 1,
    },
    3, // Azathoth active removed 3 Cultists from supply
  );

  state = arrangeCards(state, {
    hands: {
      investigator: [
        isClueOf('eastport'),
        isClueOf('eastport'),
        isClueOf('eastport'),
        isClueOf('bar_harbor'),
        isRelicOf('sigil_of_leng'),
      ],
      physician: [
        isClueOf('eastport'),
        isClueOf('bar_harbor'),
        isClueOf('bar_harbor'),
        isRelicOf('fog_bell_chime'),
      ],
      slayer: [isClueOf('bar_harbor'), isClueOf('bar_harbor'), isRelicOf('beacon_lamp')],
      esotericist: [isClueOf('bangor'), isClueOf('portland'), isRelicOf('silver_harbor_key')],
    },
    discard: [isClueOf('portland'), isClueOf('portland'), isClueOf('bangor'), isClueOf('bangor')],
  });

  // Remove Granite Ward Stone from reserve/deck -> moved to removedRelics since Portland is warded
  const wardInDeck = state.playerDeck.find(isRelicOf('granite_ward_stone'));
  const wardInRes = state.relicReserve.find(isRelicOf('granite_ward_stone'));
  if (wardInDeck) {
    state = {
      ...state,
      playerDeck: state.playerDeck.filter((c) => c.uid !== wardInDeck.uid),
      removedRelics: [...state.removedRelics, 'granite_ward_stone'],
    };
  } else if (wardInRes) {
    state = {
      ...state,
      relicReserve: state.relicReserve.filter((c) => c.uid !== wardInRes.uid),
      removedRelics: [...state.removedRelics, 'granite_ward_stone'],
    };
  }

  // Generate sample trace: Arthur defeats 1 Cultist at Sardine Cannery to lift Ithaqua, then walks to Passamaquoddy Infirmary
  const step1 = applyAction(state, { type: 'defeat_cultist' });
  const step2 = applyAction(step1.state, { type: 'walk', to: 'passamaquoddy_infirmary' });
  assertInvariants(state);
  assertInvariants(step2.state);

  return {
    id: 'midgame_crisis',
    label: 'Midgame Coastal Crisis',
    description:
      'Turn 14: 2 Gates sealed (Portland Granite-Warded), Ithaqua + Nyarlathotep + Azathoth awake, 2 Shoggoths closing on open Gates.',
    state,
    sampleEvents: [...step1.events, ...step2.events],
  };
}

function buildShoggothAtGateFixture(): GameFixture {
  const base = createGame({
    seed: 192603,
    difficulty: 'standard',
    players: [
      { investigatorId: 'chauffeur', displayName: 'Silas Oakhurst' },
      { investigatorId: 'correspondent', displayName: 'Nora Halstead' },
      { investigatorId: 'slayer', displayName: 'Evelyn Crowe' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['dagon', 'ithaqua', 'yig', 'yog_sothoth', 'nyarlathotep', 'azathoth'],
    1,
  );

  // Place 1 Shoggoth directly on open Gate `portland_head_light`, 1 Shoggoth on `harbor_fish_market`
  // (exact equidistant tie-break: `criterion_theater` vs `thunder_hole_wharf` -> both dist 1 from `bass_harbor_light`!)
  // Top Summoning card: `acadia_pines` (hasShoggothMoveIcon === true!)
  const summonWithoutAcadia = [...base.summoningDeck, ...base.summoningDiscard].filter(
    (id) => id !== 'acadia_pines' && id !== 'tidal_wharves',
  );

  let preSummon: GameState = {
    ...base,
    turnNumber: 9,
    activePlayerIndex: 0,
    turnPhase: 'summon',
    actionsRemaining: 0,
    oldOneTrack,
    unusedOldOnes,
    summoningDeck: ['acadia_pines', 'tidal_wharves', ...summonWithoutAcadia.slice(0, 14)],
    summoningDiscard: summonWithoutAcadia.slice(14),
    investigators: base.investigators.map((inv) => {
      if (inv.id === 'chauffeur') {
        return { ...inv, locationId: 'observatory_hill', sanity: 3 };
      }
      if (inv.id === 'correspondent') {
        return { ...inv, locationId: 'thunder_hole_wharf', sanity: 2 };
      }
      return { ...inv, locationId: 'old_port_precinct', sanity: 4 };
    }),
  };

  preSummon = setBoardMonsters(
    preSummon,
    {
      acadia_pines: 1,
      portland_head_light: 2,
      bass_harbor_light: 2,
      sawmill_ruins: 1,
      passamaquoddy_infirmary: 2,
    },
    {
      portland_head_light: 1, // Open Gate! Moving it triggers Rite of Awakening -> Ithaqua!
      harbor_fish_market: 1, // Exact tie-break between criterion_theater and thunder_hole_wharf!
    },
  );

  assertInvariants(preSummon);
  // Execute real `advance_summon` so the fixture pauses right on the real `shoggoth_tie_break` prompt!
  const step = applyAction(preSummon, { type: 'advance_summon' });
  assertInvariants(step.state);

  return {
    id: 'shoggoth_at_gate',
    label: 'Shoggoth at Open Gate & Tie-Break',
    description:
      'A Shoggoth slipped through Portland Head Light (awakening Ithaqua) and a second Shoggoth pauses at Harbor Market for a shortest-path tie-break.',
    state: step.state,
    sampleEvents: step.events,
  };
}

function buildDreadRisingCascadeFixture(): GameFixture {
  const base = createGame({
    seed: 192604,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
      { investigatorId: 'illusionist', displayName: 'Julian Vance' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['dagon', 'ithaqua', 'yig', 'yog_sothoth', 'nyarlathotep', 'azathoth'],
    0,
  );

  let preDraw: GameState = {
    ...base,
    turnNumber: 6,
    activePlayerIndex: 0,
    turnPhase: 'draw',
    actionsRemaining: 0,
    oldOneTrack,
    unusedOldOnes,
    investigators: base.investigators.map((inv) =>
      inv.id === 'investigator'
        ? { ...inv, locationId: 'old_port_precinct', sanity: 3 }
        : { ...inv, locationId: 'union_station', sanity: 4 },
    ),
  };

  preDraw = setBoardMonsters(
    preDraw,
    {
      portland_head_light: 2,
      sawmill_ruins: 2,
      passamaquoddy_infirmary: 2,
      bass_harbor_light: 1,
      old_port_precinct: 1,
    },
    { caribou_bog: 1 },
  );

  // Stack 2 Dread Rising cards on top of Player Deck so `advance_draw` resolves full 4-step DR #1
  // (Fight the Madness -> Dagon -> Shoggoth Appears -> Cultists Regroup) and pauses on `between_dread_rising`!
  preDraw = arrangeCards(preDraw, {
    topOfDeck: [isDreadRising, isDreadRising],
    hands: {
      investigator: [isClueOf('portland'), isClueOf('portland'), isRelicOf('caulked_iron_box')],
      illusionist: [isClueOf('bangor'), isClueOf('eastport'), isRelicOf('granite_fetish')],
    },
  });

  assertInvariants(preDraw);
  const step = applyAction(preDraw, { type: 'advance_draw' });
  assertInvariants(step.state);

  return {
    id: 'dread_rising_cascade',
    label: 'Double Dread Rising Cascade',
    description:
      'Two Dread Rising cards drawn together: full 4-step cascade resolved (awakening Dagon), paused in the Relic window before Dread Rising #2.',
    state: step.state,
    sampleEvents: step.events,
  };
}

function buildInsaneInvestigatorFixture(): GameFixture {
  const base = createGame({
    seed: 192605,
    difficulty: 'standard',
    players: [
      { investigatorId: 'slayer', displayName: 'Evelyn Crowe' },
      { investigatorId: 'physician', displayName: 'Dr. Clara Whitmore' },
      { investigatorId: 'correspondent', displayName: 'Nora Halstead' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['ithaqua', 'yig', 'dagon', 'nyarlathotep', 'hastur', 'azathoth'],
    1,
  );

  let state: GameState = {
    ...base,
    turnNumber: 11,
    activePlayerIndex: 0,
    turnPhase: 'actions',
    actionsRemaining: 3, // Insane Harpooner max 3 actions
    oldOneTrack,
    unusedOldOnes,
    investigators: base.investigators.map((inv) => {
      if (inv.id === 'slayer') {
        return { ...inv, locationId: 'sawmill_ruins', sanity: 0, isInsane: true };
      }
      if (inv.id === 'physician') {
        return { ...inv, locationId: 'cedar_chapel', sanity: 2, isInsane: false };
      }
      return { ...inv, locationId: 'munjoy_wharf', sanity: 0, isInsane: true };
    }),
  };

  state = setBoardMonsters(
    state,
    {
      sawmill_ruins: 2,
      cedar_chapel: 1,
      timber_homestead: 2,
      penobscot_inn: 1,
      observatory_hill: 2,
    },
    { caribou_bog: 1 },
  );

  state = arrangeCards(state, {
    hands: {
      slayer: [
        isClueOf('bangor'),
        isClueOf('bangor'),
        isClueOf('bangor'),
        isClueOf('bangor'),
        isClueOf('bangor'),
      ],
      physician: [isClueOf('portland'), isClueOf('eastport'), isRelicOf('fog_bell_chime')],
      correspondent: [isClueOf('portland'), isClueOf('bar_harbor')],
    },
    discard: [isClueOf('portland'), isClueOf('bangor')],
  });

  // Sample trace: Insane Harpooner seals Bangor Gate -> opens mandatory Sanctuary prompt -> teleports to Cedar Chapel & cures (+1 action!)
  const sealAction = getLegalActions(state, 'slayer').find((a) => a.action.type === 'seal_gate')!;
  const step1 = applyAction(state, sealAction.action);
  const step2 = applyAction(step1.state, {
    type: 'resolve_insane_sanctuary',
    investigatorId: 'slayer',
    sanctuary: 'cedar_chapel',
  });

  assertInvariants(state);
  assertInvariants(step2.state);

  return {
    id: 'insane_investigator',
    label: 'Insane Investigator at Open Gate',
    description:
      'Insane Deepwater Harpooner stands on Old Sawmill with 5 Bangor Clues ready to Seal the Gate, cure Insanity at Cedar Chapel, and gain +1 action.',
    state,
    sampleEvents: [...step1.events, ...step2.events],
  };
}

function buildRelicInterruptFixture(): GameFixture {
  const base = createGame({
    seed: 192606,
    difficulty: 'standard',
    players: [
      { investigatorId: 'illusionist', displayName: 'Julian Vance' },
      { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
      { investigatorId: 'physician', displayName: 'Dr. Clara Whitmore' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['yig', 'ithaqua', 'nyarlathotep', 'azathoth', 'dagon', 'hastur'],
    2,
  );

  let state: GameState = {
    ...base,
    turnNumber: 10,
    activePlayerIndex: 0,
    turnPhase: 'actions',
    actionsRemaining: 4,
    oldOneTrack,
    unusedOldOnes,
    gates: {
      portland: { town: 'portland', locationId: TOWNS.portland.gateLocationId, sealed: true, warded: false },
      bangor: { town: 'bangor', locationId: TOWNS.bangor.gateLocationId, sealed: false, warded: false },
      eastport: { town: 'eastport', locationId: TOWNS.eastport.gateLocationId, sealed: false, warded: false },
      bar_harbor: { town: 'bar_harbor', locationId: TOWNS.bar_harbor.gateLocationId, sealed: false, warded: false },
    },
    investigators: base.investigators.map((inv) => {
      if (inv.id === 'illusionist') {
        return { ...inv, locationId: 'observatory_hill', sanity: 3 };
      }
      if (inv.id === 'investigator') {
        return { ...inv, locationId: 'observatory_hill', sanity: 1 };
      }
      return { ...inv, locationId: 'jordan_pond_lodge', sanity: 0, isInsane: true };
    }),
  };

  state = setBoardMonsters(
    state,
    {
      observatory_hill: 2,
      caribou_bog: 3,
      tidal_wharves: 2,
      acadia_pines: 2,
    },
    { timber_homestead: 1 },
  );

  state = arrangeCards(state, {
    hands: {
      illusionist: [
        isRelicOf('sigil_of_leng'),
        isRelicOf('granite_ward_stone'),
        isRelicOf('caulked_iron_box'),
        isClueOf('bangor'),
        isClueOf('bangor'),
      ],
      investigator: [
        isRelicOf('fog_bell_chime'),
        isRelicOf('fresnel_lens'),
        isClueOf('eastport'),
      ],
      physician: [isRelicOf('beacon_lamp'), isClueOf('bar_harbor'), isClueOf('bar_harbor')],
    },
  });

  // Sample trace: Illusionist plays Caulked Iron Strongbox (no Sanity roll!), then cancels Yig with Sigil of Leng (protected by Strongbox!),
  // then Physician plays Chime of the Fog Bell to cure herself!
  const step1 = applyAction(state, {
    type: 'play_relic',
    actorId: 'illusionist',
    cardUid: 'relic_caulked_iron_box',
    payload: { relicId: 'caulked_iron_box' },
  });
  const step2 = applyAction(step1.state, {
    type: 'play_relic',
    actorId: 'illusionist',
    cardUid: 'relic_sigil_of_leng',
    payload: { relicId: 'sigil_of_leng', targetOldOneId: 'yig' },
  });
  const step3 = applyAction(step2.state, {
    type: 'play_relic',
    actorId: 'investigator',
    cardUid: 'relic_fog_bell_chime',
    payload: { relicId: 'fog_bell_chime', mode: 'all_plus_one' },
  });

  assertInvariants(state);
  assertInvariants(step3.state);

  return {
    id: 'relic_interrupt',
    label: 'Relic Combo & Free Illusionist Trades',
    description:
      'Sane Antiquarian Illusionist co-located with Harbor Detective holding Caulked Iron Strongbox, Sigil of Leng (vs Yig), and Granite Ward Stone.',
    state,
    sampleEvents: [...step1.events, ...step2.events, ...step3.events],
  };
}

function buildVictoryFixture(): GameFixture {
  const base = createGame({
    seed: 192607,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
      { investigatorId: 'physician', displayName: 'Dr. Clara Whitmore' },
    ],
  }).state;

  let preWin: GameState = {
    ...base,
    turnNumber: 18,
    activePlayerIndex: 0,
    turnPhase: 'actions',
    actionsRemaining: 2,
    gates: {
      portland: { town: 'portland', locationId: TOWNS.portland.gateLocationId, sealed: true, warded: false },
      bangor: { town: 'bangor', locationId: TOWNS.bangor.gateLocationId, sealed: true, warded: false },
      eastport: { town: 'eastport', locationId: TOWNS.eastport.gateLocationId, sealed: true, warded: false },
      bar_harbor: { town: 'bar_harbor', locationId: TOWNS.bar_harbor.gateLocationId, sealed: false, warded: false },
    },
    investigators: base.investigators.map((inv) =>
      inv.id === 'investigator'
        ? { ...inv, locationId: 'bass_harbor_light', sanity: 2 }
        : { ...inv, locationId: 'harbor_fish_market', sanity: 3 },
    ),
  };

  preWin = setBoardMonsters(
    preWin,
    { bass_harbor_light: 2, thunder_hole_wharf: 2, criterion_theater: 1 },
    { acadia_pines: 1 },
  );

  // Harbor Detective only needs 4 Bar Harbor Clues to seal the 4th and final Gate!
  preWin = arrangeCards(preWin, {
    hands: {
      investigator: [
        isClueOf('bar_harbor'),
        isClueOf('bar_harbor'),
        isClueOf('bar_harbor'),
        isClueOf('bar_harbor'),
      ],
      physician: [isClueOf('portland'), isClueOf('eastport')],
    },
  });

  assertInvariants(preWin);
  const sealUids = preWin.investigators[0]!.hand
    .filter((c): c is ClueCard => c.kind === 'clue' && c.town === 'bar_harbor')
    .slice(0, 4)
    .map((c) => c.uid);
  const winStep = applyAction(preWin, { type: 'seal_gate', discardCardUids: sealUids });
  assertInvariants(winStep.state);

  return {
    id: 'victory',
    label: 'Victory — All Four Thresholds Sealed',
    description:
      'Harbor Detective seals Bass Harbor Light as the fourth and final Gate on Turn 18, winning the expedition.',
    state: winStep.state,
    sampleEvents: winStep.events,
  };
}

function buildDefeatFixture(): GameFixture {
  const base = createGame({
    seed: 192608,
    difficulty: 'expert',
    players: [
      { investigatorId: 'chauffeur', displayName: 'Silas Oakhurst' },
      { investigatorId: 'correspondent', displayName: 'Nora Halstead' },
    ],
  }).state;

  const { oldOneTrack, unusedOldOnes } = buildOldOneTrack(
    ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'azathoth'],
    6, // All 6 Old Ones revealed — next Rite of Awakening reveals Cthulhu!
  );

  const allSummon = [...base.summoningDeck, ...base.summoningDiscard].filter(
    (id) => id !== 'bass_harbor_light',
  );

  let preLoss: GameState = {
    ...base,
    turnNumber: 16,
    activePlayerIndex: 0,
    turnPhase: 'summon',
    actionsRemaining: 0,
    oldOneTrack,
    unusedOldOnes,
    summoningDeck: ['bass_harbor_light', ...allSummon.slice(0, 14)],
    summoningDiscard: allSummon.slice(14),
    investigators: base.investigators.map((inv) =>
      inv.id === 'chauffeur'
        ? { ...inv, locationId: 'criterion_theater', sanity: 1 }
        : { ...inv, locationId: 'observatory_hill', sanity: 2 },
    ),
  };

  preLoss = setBoardMonsters(
    preLoss,
    {
      bass_harbor_light: 3, // 4th Cultist here triggers Rite of Awakening #7 -> Cthulhu!
      portland_head_light: 2,
      sawmill_ruins: 2,
      passamaquoddy_infirmary: 2,
      acadia_pines: 2,
      tidal_wharves: 2,
    },
    { thunder_hole_wharf: 1, caribou_bog: 1 },
    3, // Azathoth active
  );

  assertInvariants(preLoss);
  const lossStep = applyAction(preLoss, { type: 'advance_summon' });
  assertInvariants(lossStep.state);

  return {
    id: 'defeat',
    label: 'Defeat — Cthulhu Awakens',
    description:
      'Summoning draws Bass Harbor Light (already at 3 Cultists), triggering the 7th Rite of Awakening and rousing Cthulhu.',
    state: lossStep.state,
    sampleEvents: lossStep.events,
  };
}

// ---------------------------------------------------------------------------
// Exported Registry of All 8 Fixtures & Event Traces
// ---------------------------------------------------------------------------

export const GAME_FIXTURES: Readonly<Record<FixtureId, GameFixture>> = {
  setup: buildSetupFixture(),
  midgame_crisis: buildMidgameCrisisFixture(),
  shoggoth_at_gate: buildShoggothAtGateFixture(),
  dread_rising_cascade: buildDreadRisingCascadeFixture(),
  insane_investigator: buildInsaneInvestigatorFixture(),
  relic_interrupt: buildRelicInterruptFixture(),
  victory: buildVictoryFixture(),
  defeat: buildDefeatFixture(),
};

export const FIXTURE_IDS: readonly FixtureId[] = [
  'setup',
  'midgame_crisis',
  'shoggoth_at_gate',
  'dread_rising_cascade',
  'insane_investigator',
  'relic_interrupt',
  'victory',
  'defeat',
];

export const FIXTURE_TRACES: Readonly<Record<FixtureId, readonly ResolutionEvent[]>> = {
  setup: GAME_FIXTURES.setup.sampleEvents,
  midgame_crisis: GAME_FIXTURES.midgame_crisis.sampleEvents,
  shoggoth_at_gate: GAME_FIXTURES.shoggoth_at_gate.sampleEvents,
  dread_rising_cascade: GAME_FIXTURES.dread_rising_cascade.sampleEvents,
  insane_investigator: GAME_FIXTURES.insane_investigator.sampleEvents,
  relic_interrupt: GAME_FIXTURES.relic_interrupt.sampleEvents,
  victory: GAME_FIXTURES.victory.sampleEvents,
  defeat: GAME_FIXTURES.defeat.sampleEvents,
};
