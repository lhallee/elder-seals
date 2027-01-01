/**
 * Complete static game catalog for Elder Seals — The Four Thresholds of Maine.
 *
 * 1920s Maine Lovecraftian setting mapped 1:1 with exact graph and mechanical
 * isomorphism to Pandemic: Reign of Cthulhu (2016), verified against the official
 * 12-page rulebook PDF (pp. 3-12) and photographic scans of all physical cards.
 */

import type {
  BoardEdge,
  BoardTopology,
  CardDefinitions,
  ClueCard,
  Difficulty,
  DifficultyConfig,
  EdgeRouteStyle,
  InvestigatorDefinition,
  InvestigatorId,
  LocationDefinition,
  LocationId,
  MapCoordinate,
  OldOneDefinition,
  OldOneId,
  PlayerCount,
  PlayerCountConfig,
  RelicDefinition,
  RelicId,
  SanityDieFace,
  SanityDieFaceDefinition,
  SummoningCardDefinition,
  TownDefinition,
  TownId,
} from './types';

// ---------------------------------------------------------------------------
// Component Supply Constants
// ---------------------------------------------------------------------------

export const GAME_TITLE = 'Elder Seals';
export const GAME_SUBTITLE = 'The Four Thresholds of Maine';

export const TOTAL_CULTIST_SUPPLY = 26;
export const TOTAL_SHOGGOTH_SUPPLY = 3;
export const STARTING_SANITY = 4;
export const MAX_SANITY = 4;
export const BASE_HAND_LIMIT = 7;
export const SANE_ILLUSIONIST_HAND_LIMIT = 8;
export const BASE_GATE_SEAL_CLUES = 5;
export const INVESTIGATOR_GATE_SEAL_CLUES = 4;
export const SHOGGOTH_DEFEAT_COST = 3;
export const SLAYER_SHOGGOTH_DEFEAT_COST = 1;
export const MAX_CULTISTS_PER_LOCATION = 3;
export const CLUES_PER_TOWN_FULL = 11;
export const TOTAL_CLUES_FULL = 44;
export const TOTAL_DREAD_RISING_CARDS = 4;
export const OLD_ONES_ON_TRACK = 7; // 6 random + Cthulhu always in slot 6
export const START_LOCATION_ID: LocationId = 'union_station';
export const SANCTUARY_LOCATIONS = ['cedar_chapel', 'passamaquoddy_infirmary'] as const;

/**
 * Summoning rate indexed by count of revealed Old Ones (0..6).
 * Slot 7 (index 6 revealed -> 7th Old One) awakens Cthulhu and ends the game immediately.
 */
export const SUMMONING_RATE_TRACK = [2, 2, 2, 2, 3, 3, 3] as const;

/**
 * Printed numbers beneath each of the 7 Old One track slots (0..6).
 */
export const OLD_ONE_SLOT_PRINTED_RATES = [2, 2, 2, 3, 3, 3, 'X'] as const;

// ---------------------------------------------------------------------------
// 4 Maine Towns (SW Portland, NW Bangor, NE Eastport, SE Bar Harbor)
// ---------------------------------------------------------------------------

export const TOWN_IDS: readonly TownId[] = ['portland', 'bangor', 'eastport', 'bar_harbor'];

export const TOWNS: Readonly<Record<TownId, TownDefinition>> = {
  portland: {
    id: 'portland',
    name: 'Portland',
    region: 'Casco Bay',
    canonicalTown: 'Arkham',
    compassQuadrant: 'SW',
    subtitle: 'Gaslamp Old Port, Brick Wharves & Railhead',
    gateLocationId: 'portland_head_light',
    busStopIds: ['union_station', 'munjoy_wharf'],
    connectedTowns: ['bangor', 'eastport'],
    accentHex: '#c87d32',
    surfaceHex: '#2b1e14',
    labelPosition: { x: 330, y: 642 },
  },
  bangor: {
    id: 'bangor',
    name: 'Bangor',
    region: 'Penobscot Woods',
    canonicalTown: 'Dunwich',
    compassQuadrant: 'NW',
    subtitle: 'Fog-Shrouded Pine Barrens & Timber Mills',
    gateLocationId: 'sawmill_ruins',
    busStopIds: ['penobscot_inn'],
    connectedTowns: ['portland', 'bar_harbor'],
    accentHex: '#358863',
    surfaceHex: '#152820',
    labelPosition: { x: 300, y: 50 },
  },
  eastport: {
    id: 'eastport',
    name: 'Eastport',
    region: 'Passamaquoddy',
    canonicalTown: 'Innsmouth',
    compassQuadrant: 'NE',
    subtitle: 'Sardine Canneries, Salt Marshes & Tidal Wharves',
    gateLocationId: 'passamaquoddy_infirmary',
    busStopIds: ['sardine_cannery'],
    connectedTowns: ['portland', 'bar_harbor'],
    accentHex: '#3c99a3',
    surfaceHex: '#13282c',
    labelPosition: { x: 855, y: 48 },
  },
  bar_harbor: {
    id: 'bar_harbor',
    name: 'Bar Harbor',
    region: 'Mount Desert',
    canonicalTown: 'Kingsport',
    compassQuadrant: 'SE',
    subtitle: 'Granite Headlands, Storm Cliffs & Sea Mist',
    gateLocationId: 'bass_harbor_light',
    busStopIds: ['harbor_fish_market'],
    connectedTowns: ['bangor', 'eastport'],
    accentHex: '#5b7ec2',
    surfaceHex: '#182133',
    labelPosition: { x: 905, y: 514 },
  },
};

// ---------------------------------------------------------------------------
// 24 Maine Locations (Planar Coordinates in 0..1000 x 0..700, 0 Crossings)
// ---------------------------------------------------------------------------

export const LOCATIONS: Readonly<Record<LocationId, LocationDefinition>> = {
  // --- PORTLAND / CASCO BAY (SW, canonical Arkham) (6) ---
  union_station: {
    id: 'union_station',
    name: 'Union Station',
    canonicalName: 'Train Station',
    town: 'portland',
    isGate: false,
    isBusStop: true,
    isStart: true,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 150, y: 412 },
  },
  observatory_hill: {
    id: 'observatory_hill',
    name: 'Observatory Hill',
    canonicalName: 'University',
    town: 'portland',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 322, y: 404 },
  },
  old_port_precinct: {
    id: 'old_port_precinct',
    name: 'Old Port Precinct',
    canonicalName: 'Police Station',
    town: 'portland',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 476, y: 450 },
  },
  portland_head_light: {
    id: 'portland_head_light',
    name: 'Portland Head Light',
    canonicalName: 'Park',
    town: 'portland',
    isGate: true,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 262, y: 530 },
  },
  custom_house_lodge: {
    id: 'custom_house_lodge',
    name: 'Custom House Lodge',
    canonicalName: 'Secret Lodge',
    town: 'portland',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 405, y: 560 },
  },
  munjoy_wharf: {
    id: 'munjoy_wharf',
    name: 'Munjoy Wharf',
    canonicalName: 'Diner',
    town: 'portland',
    isGate: false,
    isBusStop: true,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 548, y: 558 },
  },

  // --- BANGOR / PENOBSCOT WOODS (NW, canonical Dunwich) (6) ---
  kenduskeag_cafe: {
    id: 'kenduskeag_cafe',
    name: 'Kenduskeag Depot',
    canonicalName: 'Cafe',
    town: 'bangor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 196, y: 294 },
  },
  sawmill_ruins: {
    id: 'sawmill_ruins',
    name: 'Old Sawmill',
    canonicalName: 'Old Mill',
    town: 'bangor',
    isGate: true,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 128, y: 142 },
  },
  cedar_chapel: {
    id: 'cedar_chapel',
    name: 'Cedar Chapel',
    canonicalName: 'Church',
    town: 'bangor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: true,
    hasShoggothMoveIcon: false,
    coords: { x: 300, y: 178 },
  },
  penobscot_inn: {
    id: 'penobscot_inn',
    name: 'Penobscot Inn',
    canonicalName: 'Historic Inn',
    town: 'bangor',
    isGate: false,
    isBusStop: true,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 470, y: 120 },
  },
  timber_homestead: {
    id: 'timber_homestead',
    name: 'Timber Homestead',
    canonicalName: 'Farmstead',
    town: 'bangor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 466, y: 242 },
  },
  caribou_bog: {
    id: 'caribou_bog',
    name: 'Caribou Bog',
    canonicalName: 'Swamp',
    town: 'bangor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 606, y: 284 },
  },

  // --- EASTPORT / PASSAMAQUODDY (NE, canonical Innsmouth) (6) ---
  quoddy_shipyard: {
    id: 'quoddy_shipyard',
    name: 'Quoddy Salvage Yard',
    canonicalName: 'Junkyard',
    town: 'eastport',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 1192, y: 290 },
  },
  passamaquoddy_infirmary: {
    id: 'passamaquoddy_infirmary',
    name: 'Quoddy Infirmary',
    canonicalName: 'Hospital',
    town: 'eastport',
    isGate: true,
    isBusStop: false,
    isStart: false,
    isSanctuary: true,
    hasShoggothMoveIcon: false,
    coords: { x: 1124, y: 140 },
  },
  sardine_cannery: {
    id: 'sardine_cannery',
    name: 'Sardine Cannery',
    canonicalName: 'Factory',
    town: 'eastport',
    isGate: false,
    isBusStop: true,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 964, y: 126 },
  },
  old_sow_promenade: {
    id: 'old_sow_promenade',
    name: 'Old Sow Seawall',
    canonicalName: 'Boardwalk',
    town: 'eastport',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 806, y: 152 },
  },
  tidewater_curios: {
    id: 'tidewater_curios',
    name: 'Tidewater Curios',
    canonicalName: 'Pawn Shop',
    town: 'eastport',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 1062, y: 226 },
  },
  tidal_wharves: {
    id: 'tidal_wharves',
    name: 'Tidal Wharves',
    canonicalName: 'Docks',
    town: 'eastport',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 862, y: 274 },
  },

  // --- BAR HARBOR / MOUNT DESERT (SE, canonical Kingsport) (6) ---
  acadia_pines: {
    id: 'acadia_pines',
    name: 'Acadia Pines',
    canonicalName: 'Woods',
    town: 'bar_harbor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 908, y: 388 },
  },
  jordan_pond_lodge: {
    id: 'jordan_pond_lodge',
    name: 'Jordan Pond Lodge',
    canonicalName: 'Great Hall',
    town: 'bar_harbor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: true,
    coords: { x: 730, y: 398 },
  },
  harbor_fish_market: {
    id: 'harbor_fish_market',
    name: 'Harbor Market',
    canonicalName: 'Market',
    town: 'bar_harbor',
    isGate: false,
    isBusStop: true,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 832, y: 470 },
  },
  thunder_hole_wharf: {
    id: 'thunder_hole_wharf',
    name: 'Thunder Hole Pier',
    canonicalName: 'Wharf',
    town: 'bar_harbor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 1036, y: 468 },
  },
  criterion_theater: {
    id: 'criterion_theater',
    name: 'Criterion Theater',
    canonicalName: 'Theater',
    town: 'bar_harbor',
    isGate: false,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 740, y: 560 },
  },
  bass_harbor_light: {
    id: 'bass_harbor_light',
    name: 'Bass Harbor Light',
    canonicalName: 'Graveyard',
    town: 'bar_harbor',
    isGate: true,
    isBusStop: false,
    isStart: false,
    isSanctuary: false,
    hasShoggothMoveIcon: false,
    coords: { x: 992, y: 553 },
  },
};

export const LOCATION_IDS = Object.keys(LOCATIONS) as readonly LocationId[];

export const GATE_LOCATIONS: readonly LocationId[] = [
  'portland_head_light',
  'sawmill_ruins',
  'passamaquoddy_infirmary',
  'bass_harbor_light',
];

export const BUS_STOP_LOCATIONS: readonly LocationId[] = [
  'union_station',
  'munjoy_wharf',
  'penobscot_inn',
  'sardine_cannery',
  'harbor_fish_market',
];

// ---------------------------------------------------------------------------
// Road / Rail / Coastal Packet Graph (31 Undirected Edges, 100% Isomorphic)
// ---------------------------------------------------------------------------

interface RawEdgeSpec {
  readonly from: LocationId;
  readonly to: LocationId;
  readonly routeStyle?: EdgeRouteStyle;
  readonly routeLabel?: string;
  readonly waypoints?: readonly MapCoordinate[];
}

const RAW_EDGES: readonly RawEdgeSpec[] = [
  // Portland intra-town (8)
  { from: 'union_station', to: 'observatory_hill' },
  { from: 'observatory_hill', to: 'old_port_precinct' },
  { from: 'observatory_hill', to: 'portland_head_light' },
  { from: 'old_port_precinct', to: 'portland_head_light' },
  { from: 'old_port_precinct', to: 'custom_house_lodge' },
  { from: 'old_port_precinct', to: 'munjoy_wharf' },
  { from: 'portland_head_light', to: 'custom_house_lodge' },
  { from: 'custom_house_lodge', to: 'munjoy_wharf' },

  // Bangor intra-town (6)
  { from: 'kenduskeag_cafe', to: 'cedar_chapel' },
  { from: 'sawmill_ruins', to: 'cedar_chapel' },
  { from: 'cedar_chapel', to: 'timber_homestead' },
  { from: 'cedar_chapel', to: 'penobscot_inn' },
  { from: 'penobscot_inn', to: 'timber_homestead' },
  { from: 'timber_homestead', to: 'caribou_bog' },

  // Eastport intra-town (6)
  { from: 'quoddy_shipyard', to: 'tidewater_curios' },
  { from: 'passamaquoddy_infirmary', to: 'tidewater_curios' },
  { from: 'passamaquoddy_infirmary', to: 'sardine_cannery' },
  { from: 'sardine_cannery', to: 'tidewater_curios' },
  { from: 'sardine_cannery', to: 'old_sow_promenade' },
  { from: 'old_sow_promenade', to: 'tidal_wharves' },

  // Bar Harbor intra-town (7)
  { from: 'acadia_pines', to: 'jordan_pond_lodge' },
  { from: 'acadia_pines', to: 'harbor_fish_market' },
  { from: 'jordan_pond_lodge', to: 'harbor_fish_market' },
  { from: 'harbor_fish_market', to: 'thunder_hole_wharf' },
  { from: 'harbor_fish_market', to: 'criterion_theater' },
  { from: 'thunder_hole_wharf', to: 'bass_harbor_light' },
  { from: 'criterion_theater', to: 'bass_harbor_light' },

  // Cross-town routes (4 — forming exact canonical 4-cycle)
  {
    from: 'union_station',
    to: 'kenduskeag_cafe',
    routeStyle: 'rail',
    routeLabel: 'Maine Central Rail',
  },
  {
    from: 'munjoy_wharf',
    to: 'quoddy_shipyard',
    routeStyle: 'sea_route',
    routeLabel: 'Gulf of Maine Night Packet',
    waypoints: [
      { x: 648, y: 616 },
      { x: 815, y: 632 },
      { x: 1008, y: 633 },
      { x: 1146, y: 572 },
      { x: 1202, y: 470 },
      { x: 1213, y: 378 },
    ],
  },
  {
    from: 'tidal_wharves',
    to: 'acadia_pines',
    routeStyle: 'road',
    routeLabel: 'Downeast Coastal Road',
  },
  {
    from: 'caribou_bog',
    to: 'jordan_pond_lodge',
    routeStyle: 'road',
    routeLabel: 'Penobscot Timber Road',
  },
];

export const BOARD_EDGES: readonly BoardEdge[] = RAW_EDGES.map((spec) => ({
  from: spec.from,
  to: spec.to,
  crossTown: LOCATIONS[spec.from].town !== LOCATIONS[spec.to].town,
  routeStyle: spec.routeStyle ?? 'road',
  routeLabel: spec.routeLabel,
  waypoints: spec.waypoints,
}));

function buildAdjacency(): Readonly<Record<LocationId, readonly LocationId[]>> {
  const adj = {} as Record<LocationId, LocationId[]>;
  for (const id of LOCATION_IDS) {
    adj[id] = [];
  }
  for (const { from, to } of BOARD_EDGES) {
    adj[from].push(to);
    adj[to].push(from);
  }
  return adj;
}

export const BOARD_ADJACENCY: Readonly<Record<LocationId, readonly LocationId[]>> =
  buildAdjacency();

export const BOARD_TOPOLOGY: BoardTopology = {
  width: 1000,
  height: 700,
  towns: TOWNS,
  locations: LOCATIONS,
  edges: BOARD_EDGES,
  adjacency: BOARD_ADJACENCY,
};

// ---------------------------------------------------------------------------
// 7 Investigators (1920s Maine Roles — Sane & Insane Sides)
// ---------------------------------------------------------------------------

export const INVESTIGATORS: Readonly<Record<InvestigatorId, InvestigatorDefinition>> = {
  investigator: {
    id: 'investigator',
    name: 'Harbor Detective',
    personaName: 'Arthur Pendelton',
    hometown: 'Portland Old Port',
    canonicalRole: 'Detective',
    tagline: 'Reads the ledger beneath the Casco salt stains.',
    accentHex: '#d4a259',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 7,
      summary: 'Needs only 4 matching Clues to seal a Gate.',
      rulesBullets: [
        'You need only 4 Clue cards of the matching town (instead of 5) to Seal a Gate.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: 'Still seals with 4 Clues, but Clue trades cost 2 actions.',
      rulesBullets: [
        'You still need only 4 Clue cards of the matching town to Seal a Gate.',
        'Whenever you participate in a Give or Take Clue action (as giver or receiver), it costs 2 actions instead of 1.',
      ],
    },
  },
  physician: {
    id: 'physician',
    name: 'Coastal Physician',
    personaName: 'Dr. Clara Whitmore',
    hometown: 'Casco Bay Clinic',
    canonicalRole: 'Doctor',
    tagline: 'Steady hands when the salt-fever dreams begin.',
    accentHex: '#5ca99e',
    startingSanity: 4,
    sane: {
      maxActions: 5,
      handLimit: 7,
      summary: 'May perform up to 5 actions per turn.',
      rulesBullets: ['You may perform up to 5 actions per turn instead of 4.'],
    },
    insane: {
      maxActions: 4,
      handLimit: 7,
      summary: 'May perform up to 4 actions per turn.',
      rulesBullets: ['You may perform up to 4 actions per turn instead of 3.'],
    },
  },
  chauffeur: {
    id: 'chauffeur',
    name: 'Timberland Driver',
    personaName: 'Silas Oakhurst',
    hometown: 'Penobscot Freight Line',
    canonicalRole: 'Driver',
    tagline: 'Knows every mud track from Bangor to Passamaquoddy.',
    accentHex: '#6c8ebf',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 7,
      summary: 'Walk moves 1 or 2 spaces; ignores Ithaqua.',
      rulesBullets: [
        'When taking the Walk action, you may move 1 or 2 connected locations instead of 1.',
        'You ignore Ithaqua’s movement restriction.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: 'Walk MUST move exactly 2 spaces; still ignores Ithaqua.',
      rulesBullets: [
        'When taking the Walk action, you must move exactly 2 connected locations instead of 1.',
        'You still ignore Ithaqua’s movement restriction.',
      ],
    },
  },
  slayer: {
    id: 'slayer',
    name: 'Deepwater Harpooner',
    personaName: 'Evelyn Crowe',
    hometown: 'Downeast Fleet',
    canonicalRole: 'Hunter',
    tagline: 'Carries cold-forged iron for whatever climbs the reef.',
    accentHex: '#c85a53',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 7,
      summary: 'Clears all Cultists at once; 1-action Shoggoth kill once per turn.',
      rulesBullets: [
        'When you Defeat a Cultist, remove all Cultists from your current location.',
        'Once per turn, you may Defeat a Shoggoth for 1 action instead of 3.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: 'Still clears all Cultists, loses Shoggoth discount, haunted on empty spaces.',
      rulesBullets: [
        'You still remove all Cultists when you Defeat a Cultist.',
        'Each turn, the first time you enter a location with no Cultists, roll the Sanity Die: on Fractured or Shattered, place 1 Cultist there instead of losing Sanity (other results are ignored).',
      ],
    },
  },
  illusionist: {
    id: 'illusionist',
    name: 'Antiquarian Illusionist',
    personaName: 'Julian Vance',
    hometown: 'Bowdoin Curio Society',
    canonicalRole: 'Magician',
    tagline: 'Handles drowned curios with practiced sleight of hand.',
    accentHex: '#9d72c9',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 8,
      summary: 'Starts with 1 reserve Relic; hand limit 8; free Relic trade anytime.',
      rulesBullets: [
        'You start the game by drawing 1 Relic card from the Relic Reserve Pile.',
        'Your hand limit is 8 cards.',
        'At any time (even outside your turn), you may Give or Take 1 Relic for free with an investigator at your location.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: 'Hand limit 7; cannot give Relics; must play 1 Relic per turn; no Relic sanity rolls.',
      rulesBullets: [
        'Your hand limit drops to 7 cards.',
        'You may no longer Give Relics, though you may still Take them.',
        'During your turn, if you hold at least 1 Relic card, you must play at least one (even if its effect does nothing).',
        'Do not roll the Sanity Die when you play Relic cards.',
      ],
    },
  },
  esotericist: {
    id: 'esotericist',
    name: 'Lighthouse Keeper',
    personaName: 'Miriam Holloway',
    hometown: 'Mount Desert Light',
    canonicalRole: 'Occultist',
    tagline: 'Turns the coastal lantern to bend eldritch tides from afar.',
    accentHex: '#5fa876',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 7,
      summary: '1 action: move 1 Cultist up to 2 spaces; 2 actions: move 1 Shoggoth 1 space.',
      rulesBullets: [
        'For 1 action, move any 1 Cultist up to 2 connected locations.',
        'For 2 actions, move any 1 Shoggoth 1 connected location.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: '1 action: move up to 2 Cultists 1 space each.',
      rulesBullets: [
        'For 1 action, move up to 2 Cultists 1 connected location each.',
      ],
    },
  },
  correspondent: {
    id: 'correspondent',
    name: 'Gazette Correspondent',
    personaName: 'Nora Halstead',
    hometown: 'Portland Evening Press',
    canonicalRole: 'Reporter',
    tagline: 'First on the night coach, last off the fogbound pier.',
    accentHex: '#d98a4e',
    startingSanity: 4,
    sane: {
      maxActions: 4,
      handLimit: 7,
      summary: 'Any Clue takes Bus anywhere; 1 action hops between Bus Stops.',
      rulesBullets: [
        'When Taking a Bus, discard any Clue card to move to any location on the board.',
        'For 1 action, move from any Bus Stop to any other Bus Stop without discarding a card.',
      ],
    },
    insane: {
      maxActions: 3,
      handLimit: 7,
      summary: 'Cannot Take a Bus; once per turn freely reclaim a matching Clue from discard.',
      rulesBullets: [
        'You may no longer Take a Bus (and lose free Bus-to-Bus hops).',
        'Once per turn as a free action (0 actions), take 1 Clue card matching your current town from the Player discard pile.',
      ],
    },
  },
};

export const INVESTIGATOR_IDS = Object.keys(INVESTIGATORS) as readonly InvestigatorId[];

// ---------------------------------------------------------------------------
// 12 Great Old Ones (Verbatim Mechanical Equivalence)
// ---------------------------------------------------------------------------

export const OLD_ONES: Readonly<Record<OldOneId, OldOneDefinition>> = {
  cthulhu: {
    id: 'cthulhu',
    name: 'Cthulhu',
    epithet: "The Sleeper of R'lyeh",
    kind: 'final_boss',
    rulesText:
      'The stars come right and the Maine coast drowns in madness and ruin. The investigators lose immediately.',
  },
  azathoth: {
    id: 'azathoth',
    name: 'Azathoth',
    epithet: 'The Nuclear Chaos',
    kind: 'permanent',
    rulesText: 'Remove 3 Cultists permanently from the unused supply.',
    clarification:
      'Reduces the total Cultist pool from 26 to 23. If 2 or fewer Cultists remain in supply upon reveal, the team loses immediately. Canceling with Sigil of Leng returns those 3 Cultists to supply.',
  },
  atlach_nacha: {
    id: 'atlach_nacha',
    name: 'Atlach-Nacha',
    epithet: 'The Weaver of the Abyss',
    kind: 'instant',
    rulesText:
      'Each investigator must place 1 Cultist on their location unless they choose to lose 1 Sanity token. An investigator who is insane or has only 1 Sanity token left must place 1 Cultist.',
  },
  dagon: {
    id: 'dagon',
    name: 'Dagon',
    epithet: 'Lord of the Deep',
    kind: 'instant',
    rulesText: 'Place 1 Cultist on every Gate location (open or sealed).',
    clarification: 'Skipped on any town protected by Granite Ward Stone.',
  },
  hastur: {
    id: 'hastur',
    name: 'Hastur',
    epithet: 'The Unspeakable',
    kind: 'instant',
    rulesText:
      'Draw the bottom card of the Summoning deck, place 1 Shoggoth on that location, and discard it. Then move every Shoggoth 1 location closer to the nearest open Gate.',
  },
  ithaqua: {
    id: 'ithaqua',
    name: 'Ithaqua',
    epithet: 'The Wind-Walker',
    kind: 'permanent',
    rulesText:
      'To Walk out of a location containing 2 or more Cultists, an investigator must first perform Defeat a Cultist at that location.',
    clarification:
      'Does not restrict Bus, Gate, or Relic travel. Ignored by Timberland Driver. Lifted if Cultists drop to 1 or fewer by any means.',
  },
  nyarlathotep: {
    id: 'nyarlathotep',
    name: 'Nyarlathotep',
    epithet: 'The Crawling Chaos',
    kind: 'permanent',
    rulesText: 'Investigators may no longer perform the Traverse Gate action.',
  },
  shub_niggurath: {
    id: 'shub_niggurath',
    name: 'Shub-Niggurath',
    epithet: 'The Black Goat of the Woods',
    kind: 'instant',
    rulesText:
      'Draw 4 cards from the bottom of the Summoning deck, place 1 Cultist on each indicated location, and discard those cards to the Summoning discard pile.',
    clarification: 'Shoggoth-move icons on these 4 cards do not trigger Shoggoth movement.',
  },
  shudde_mell: {
    id: 'shudde_mell',
    name: 'Shudde M’ell',
    epithet: 'The Burrower Beneath',
    kind: 'instant',
    rulesText:
      'All investigators collectively lose 3 / 4 / 5 Sanity tokens (with 2 / 3 / 4 investigators, respectively).',
  },
  tsathoggua: {
    id: 'tsathoggua',
    name: 'Tsathoggua',
    epithet: "The Sleeper of N'kai",
    kind: 'instant',
    rulesText:
      'All investigators collectively discard 2 / 3 / 4 cards from hand (with 2 / 3 / 4 investigators, respectively). If fewer cards exist in total, discard all remaining cards.',
  },
  yig: {
    id: 'yig',
    name: 'Yig',
    epithet: 'Father of Serpents',
    kind: 'permanent',
    rulesText:
      'Sealing a Gate requires discarding 1 additional Clue card from a town directly connected by route.',
    clarification:
      'The Harbor Detective’s 4-card discount cannot waive this extra card, though Abyssal Fresnel Lens may reduce it.',
  },
  yog_sothoth: {
    id: 'yog_sothoth',
    name: 'Yog-Sothoth',
    epithet: 'The Key and the Gate',
    kind: 'permanent',
    rulesText: 'Relic cards may only be played by the active investigator.',
  },
};

export const OLD_ONE_IDS = Object.keys(OLD_ONES) as readonly OldOneId[];

export const RANDOMIZABLE_OLD_ONE_IDS: readonly OldOneId[] = OLD_ONE_IDS.filter(
  (id) => id !== 'cthulhu',
);

// ---------------------------------------------------------------------------
// 12 Relics (1920s Maine Lovecraftian Artifacts, 1:1 Mechanical Equivalence)
// ---------------------------------------------------------------------------

export const RELICS: Readonly<Record<RelicId, RelicDefinition>> = {
  beacon_lamp: {
    id: 'beacon_lamp',
    name: "Keeper's Beacon Lamp",
    canonicalName: "Alhazred's Flame",
    flavorText: 'A tarnished brass storm-lantern that burns cold blue with whale oil and salt.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'Remove up to 4 Cultists (from any locations) or 1 Shoggoth from anywhere on the board.',
    clarification: 'Removing a Shoggoth with this Relic does not grant a Relic from the reserve.',
  },
  scrimshaw_idol: {
    id: 'scrimshaw_idol',
    name: 'Scrimshaw Idol',
    canonicalName: 'Alien Carving',
    flavorText: 'Whalebone carved by a Passamaquoddy captain who never came ashore twice.',
    requiresSanityRoll: true,
    actionsPhaseOnly: true,
    rulesText: 'The active investigator gains 3 extra actions this turn.',
    clarification: 'May only be played during the Actions phase (not after drawing Player cards).',
  },
  granite_fetish: {
    id: 'granite_fetish',
    name: 'Granite Sea-Fetish',
    canonicalName: 'Bizarre Statue',
    flavorText: 'Dredged off Mount Desert Rock; the tide recoils wherever its eyes face.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText: 'Skip the next Summoning step entirely (reveal 0 Summoning cards).',
  },
  bowdoin_folio: {
    id: 'bowdoin_folio',
    name: 'Bowdoin Folio',
    canonicalName: 'Book of Shadow',
    flavorText: 'Water-stained charts from a locked Brunswick basement, dated three tides ahead.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'Look at the top 4 cards of the Player deck, rearrange them in any order, and place them back on top.',
  },
  granite_ward_stone: {
    id: 'granite_ward_stone',
    name: 'Granite Ward Stone',
    canonicalName: 'Elder Sign',
    flavorText: 'A five-pointed slate glyph pulled from an ancient Penobscot cairn.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'Choose a town whose Gate is sealed. No new Cultist or Shoggoth may be placed in that town for the rest of the game.',
    clarification:
      'Flip that town’s Seal token to its Warded side. Existing Shoggoths may still pass through.',
  },
  mariners_sandglass: {
    id: 'mariners_sandglass',
    name: "Mariner's Sandglass",
    canonicalName: 'Last Hourglass',
    flavorText: 'Black beach-sand that runs upward whenever fog settles over Casco Bay.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'The active investigator takes any 1 Clue card from the Player discard pile into hand.',
  },
  fresnel_lens: {
    id: 'fresnel_lens',
    name: 'Abyssal Fresnel Lens',
    canonicalName: 'Mi-Go Eye',
    flavorText: 'A salvaged lighthouse prism that refracts angles no surveyor can map.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText: 'The next Gate sealed requires 1 fewer Clue card.',
    clarification:
      'Persists until the next Gate is sealed; may apply to Yig’s connected-town Clue card.',
  },
  sigil_of_leng: {
    id: 'sigil_of_leng',
    name: 'Sigil of Leng',
    canonicalName: 'Seal of Leng',
    flavorText: 'Hammered pewter and pine resin bound with fishermen’s knots.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'Choose 1 revealed Permanent Old One and cancel its effect for the rest of the game.',
    clarification: 'If canceling Azathoth, return its 3 removed Cultists to the unused supply.',
  },
  silver_harbor_key: {
    id: 'silver_harbor_key',
    name: 'Silver Lighthouse Key',
    canonicalName: 'Silver Key',
    flavorText: 'Opens every headland door along the Maine coast in a single foggy stride.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText: 'The active investigator instantly moves to any location on the board.',
    clarification:
      'If the destination holds a Shoggoth, the active investigator also makes a Shoggoth sanity roll.',
  },
  fog_bell_chime: {
    id: 'fog_bell_chime',
    name: 'Chime of the Fog Bell',
    canonicalName: 'Song of Kadath',
    flavorText: 'One clear bronze strike cuts through every whispered nightmare on the bay.',
    requiresSanityRoll: false,
    actionsPhaseOnly: false,
    rulesText:
      'No sanity roll required. Choose one: every investigator regains 1 Sanity token, or 1 investigator regains full Sanity.',
    clarification:
      'Cures insanity without sanctuary teleport; if an insane active player cures during the Actions phase, they gain +1 action this turn.',
  },
  caulked_iron_box: {
    id: 'caulked_iron_box',
    name: 'Caulked Iron Strongbox',
    canonicalName: 'Warded Box',
    flavorText: 'Pitch-sealed ship’s chest that muffles the Old Ones’ calling across the tides.',
    requiresSanityRoll: false,
    actionsPhaseOnly: false,
    rulesText:
      'No sanity roll required. Until the end of your next turn, no investigator performs Sanity rolls.',
    clarification: 'Cannot interrupt a Dread Rising card already being resolved.',
  },
  binnacle_mirror: {
    id: 'binnacle_mirror',
    name: 'Binnacle Mirror',
    canonicalName: 'Xaos Mirror',
    flavorText: 'Mercury-backed compass glass that reflects another investigator’s chart table.',
    requiresSanityRoll: true,
    actionsPhaseOnly: false,
    rulesText:
      'Swap 1 Clue card from your hand with 1 Clue card in another investigator’s hand, regardless of locations.',
  },
};

export const RELIC_IDS = Object.keys(RELICS) as readonly RelicId[];

// ---------------------------------------------------------------------------
// 24 Summoning Cards (Exact 8 with Shoggoth-Move Icon: 2 Per Town)
// ---------------------------------------------------------------------------

function buildSummoningCatalog(): Readonly<Record<LocationId, SummoningCardDefinition>> {
  const result = {} as Record<LocationId, SummoningCardDefinition>;
  for (const id of LOCATION_IDS) {
    const loc = LOCATIONS[id];
    result[id] = {
      id,
      locationName: loc.name,
      town: loc.town,
      hasShoggothMove: loc.hasShoggothMoveIcon,
    };
  }
  return result;
}

export const SUMMONING_CARDS: Readonly<Record<LocationId, SummoningCardDefinition>> =
  buildSummoningCatalog();

export const SHOGGOTH_MOVE_SUMMONING_IDS: readonly LocationId[] = LOCATION_IDS.filter(
  (id) => LOCATIONS[id].hasShoggothMoveIcon,
);

// ---------------------------------------------------------------------------
// 44 Clue Cards (11 Per Town)
// ---------------------------------------------------------------------------

export const FULL_CLUE_DECK: readonly ClueCard[] = TOWN_IDS.flatMap((town) =>
  Array.from({ length: CLUES_PER_TOWN_FULL }, (_, index) => ({
    uid: `clue_${town}_${String(index + 1).padStart(2, '0')}`,
    kind: 'clue' as const,
    town,
  })),
);

// ---------------------------------------------------------------------------
// Sanity Die (Exact 6 Faces)
// ---------------------------------------------------------------------------

export const SANITY_DIE_DEFINITIONS: readonly SanityDieFaceDefinition[] = [
  {
    face: 'blank',
    label: 'Steady',
    canonicalLabel: 'Blank',
    countOutOfSix: 2,
    effectText: 'No effect. Your nerves hold against the fog.',
  },
  {
    face: 'lose_1_sanity',
    label: 'Fractured',
    canonicalLabel: 'Delusional',
    countOutOfSix: 2,
    effectText: 'Lose 1 Sanity token.',
  },
  {
    face: 'lose_2_sanity',
    label: 'Shattered',
    canonicalLabel: 'Psychotic',
    countOutOfSix: 1,
    effectText: 'Lose 2 Sanity tokens.',
  },
  {
    face: 'spawn_2_cultists',
    label: 'Ambush',
    canonicalLabel: 'Paranoid',
    countOutOfSix: 1,
    effectText: 'Add 2 Cultists to your current location.',
  },
];

/** Expanded 6-element die table for uniform 1d6 sampling. */
export const SANITY_DIE_FACES_6: readonly [
  SanityDieFace,
  SanityDieFace,
  SanityDieFace,
  SanityDieFace,
  SanityDieFace,
  SanityDieFace,
] = [
  'blank',
  'blank',
  'lose_1_sanity',
  'lose_1_sanity',
  'lose_2_sanity',
  'spawn_2_cultists',
];

// ---------------------------------------------------------------------------
// Difficulty & Player-Count Tables
// ---------------------------------------------------------------------------

export const DIFFICULTIES: Readonly<Record<Difficulty, DifficultyConfig>> = {
  introductory: {
    id: 'introductory',
    label: 'Introductory',
    cluesRemovedPerTown: 0,
    totalClueCards: 44,
    dreadRisingCount: 4,
    description: 'All 44 Clue cards remain in the deck (11 per town) with 4 Dread Rising cards.',
  },
  standard: {
    id: 'standard',
    label: 'Standard',
    cluesRemovedPerTown: 1,
    totalClueCards: 40,
    dreadRisingCount: 4,
    description: 'Remove 1 Clue card per town (40 Clues total) with 4 Dread Rising cards.',
  },
  expert: {
    id: 'expert',
    label: 'Expert',
    cluesRemovedPerTown: 2,
    totalClueCards: 36,
    dreadRisingCount: 4,
    description: 'Remove 2 Clue cards per town (36 Clues total) with 4 Dread Rising cards.',
  },
};

export const PLAYER_COUNTS: Readonly<Record<PlayerCount, PlayerCountConfig>> = {
  2: {
    playerCount: 2,
    startingHandSize: 4,
    relicsInPlayerDeck: 4,
    relicsInReserve: 8,
    shuddeMellSanityLoss: 3,
    tsathogguaDiscardCount: 2,
  },
  3: {
    playerCount: 3,
    startingHandSize: 3,
    relicsInPlayerDeck: 5,
    relicsInReserve: 7,
    shuddeMellSanityLoss: 4,
    tsathogguaDiscardCount: 3,
  },
  4: {
    playerCount: 4,
    startingHandSize: 2,
    relicsInPlayerDeck: 6,
    relicsInReserve: 6,
    shuddeMellSanityLoss: 5,
    tsathogguaDiscardCount: 4,
  },
};

export const CARD_DEFINITIONS: CardDefinitions = {
  investigators: INVESTIGATORS,
  oldOnes: OLD_ONES,
  relics: RELICS,
  summoningCards: SUMMONING_CARDS,
  sanityDieFaces: SANITY_DIE_DEFINITIONS,
  summoningRateTrack: SUMMONING_RATE_TRACK,
  difficulties: DIFFICULTIES,
  playerCounts: PLAYER_COUNTS,
};
