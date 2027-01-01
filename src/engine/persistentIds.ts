/**
 * Frozen, theme-agnostic Persistent IDs for Elder Seals.
 *
 * Every mechanical entity in the game (4 Towns, 24 Locations, 7 Investigators,
 * 12 Old Ones, 12 Relics, 44 Clue cards, 4 Dread Rising cards, 24 Summoning
 * cards) has an immutable opaque Persistent ID (`T0..T3`, `L00..L23`, `I0..I6`,
 * `O00..O11`, `R00..R11`, `C00..C43`, `D0..D3`, `S00..S23`) mapped 1:1 to its
 * canonical integer index (shared verbatim with `rl/sim/catalog.py`) and engine
 * key (`TownId`, `LocationId`, `InvestigatorId`, `OldOneId`, `RelicId`, card
 * UID).
 *
 * NEVER renumber or reassign any Persistent ID in this file once assigned;
 * theme reskins may freely change display strings (`name`, `title`, `subtitle`,
 * `displayName`, `flavorText`) while Persistent IDs, engine mechanics, save
 * bundles, and V2 RL tensors remain 100% invariant.
 */

import {
  CLUES_PER_TOWN_FULL,
  FULL_CLUE_DECK,
  INVESTIGATOR_IDS,
  LOCATION_IDS,
  OLD_ONE_IDS,
  RELIC_IDS,
  TOTAL_DREAD_RISING_CARDS,
  TOWN_IDS,
} from './catalog';
import type {
  InvestigatorId,
  LocationId,
  OldOneId,
  PlayerCard,
  RelicId,
  TownId,
} from './types';

export const PERSISTENT_ID_SCHEMA_VERSION = 1 as const;

export type TownPersistentId = 'T0' | 'T1' | 'T2' | 'T3';

export type LocationPersistentId =
  | 'L00' | 'L01' | 'L02' | 'L03' | 'L04' | 'L05'
  | 'L06' | 'L07' | 'L08' | 'L09' | 'L10' | 'L11'
  | 'L12' | 'L13' | 'L14' | 'L15' | 'L16' | 'L17'
  | 'L18' | 'L19' | 'L20' | 'L21' | 'L22' | 'L23';

export type InvestigatorPersistentId = 'I0' | 'I1' | 'I2' | 'I3' | 'I4' | 'I5' | 'I6';

export type OldOnePersistentId =
  | 'O00' | 'O01' | 'O02' | 'O03' | 'O04' | 'O05'
  | 'O06' | 'O07' | 'O08' | 'O09' | 'O10' | 'O11';

export type RelicPersistentId =
  | 'R00' | 'R01' | 'R02' | 'R03' | 'R04' | 'R05'
  | 'R06' | 'R07' | 'R08' | 'R09' | 'R10' | 'R11';

export type CluePersistentId = `C${string}`;
export type DreadRisingPersistentId = 'D0' | 'D1' | 'D2' | 'D3';
export type SummoningPersistentId =
  | 'S00' | 'S01' | 'S02' | 'S03' | 'S04' | 'S05'
  | 'S06' | 'S07' | 'S08' | 'S09' | 'S10' | 'S11'
  | 'S12' | 'S13' | 'S14' | 'S15' | 'S16' | 'S17'
  | 'S18' | 'S19' | 'S20' | 'S21' | 'S22' | 'S23';

export type PersistentEntityKind =
  | 'town'
  | 'location'
  | 'investigator'
  | 'old_one'
  | 'relic'
  | 'clue'
  | 'dread_rising'
  | 'summoning';

export type PersistentEntityId =
  | TownPersistentId
  | LocationPersistentId
  | InvestigatorPersistentId
  | OldOnePersistentId
  | RelicPersistentId
  | CluePersistentId
  | DreadRisingPersistentId
  | SummoningPersistentId;

export interface PersistentEntityRecord {
  readonly persistentId: PersistentEntityId;
  readonly kind: PersistentEntityKind;
  readonly canonicalIndex: number;
  readonly engineId: string;
}

// ---------------------------------------------------------------------------
// Frozen 1:1 Forward Tables (Engine ID -> Persistent ID)
// ---------------------------------------------------------------------------

export const TOWN_PERSISTENT_IDS: Readonly<Record<TownId, TownPersistentId>> = Object.freeze({
  portland: 'T0',
  bangor: 'T1',
  eastport: 'T2',
  bar_harbor: 'T3',
});

export const LOCATION_PERSISTENT_IDS: Readonly<Record<LocationId, LocationPersistentId>> =
  Object.freeze({
    union_station: 'L00',
    observatory_hill: 'L01',
    old_port_precinct: 'L02',
    portland_head_light: 'L03',
    custom_house_lodge: 'L04',
    munjoy_wharf: 'L05',
    kenduskeag_cafe: 'L06',
    sawmill_ruins: 'L07',
    cedar_chapel: 'L08',
    penobscot_inn: 'L09',
    timber_homestead: 'L10',
    caribou_bog: 'L11',
    quoddy_shipyard: 'L12',
    passamaquoddy_infirmary: 'L13',
    sardine_cannery: 'L14',
    old_sow_promenade: 'L15',
    tidewater_curios: 'L16',
    tidal_wharves: 'L17',
    acadia_pines: 'L18',
    jordan_pond_lodge: 'L19',
    harbor_fish_market: 'L20',
    thunder_hole_wharf: 'L21',
    criterion_theater: 'L22',
    bass_harbor_light: 'L23',
  });

export const INVESTIGATOR_PERSISTENT_IDS: Readonly<
  Record<InvestigatorId, InvestigatorPersistentId>
> = Object.freeze({
  investigator: 'I0',
  physician: 'I1',
  chauffeur: 'I2',
  slayer: 'I3',
  illusionist: 'I4',
  esotericist: 'I5',
  correspondent: 'I6',
});

export const OLD_ONE_PERSISTENT_IDS: Readonly<Record<OldOneId, OldOnePersistentId>> =
  Object.freeze({
    cthulhu: 'O00',
    azathoth: 'O01',
    atlach_nacha: 'O02',
    dagon: 'O03',
    hastur: 'O04',
    ithaqua: 'O05',
    nyarlathotep: 'O06',
    shub_niggurath: 'O07',
    shudde_mell: 'O08',
    tsathoggua: 'O09',
    yig: 'O10',
    yog_sothoth: 'O11',
  });

export const RELIC_PERSISTENT_IDS: Readonly<Record<RelicId, RelicPersistentId>> = Object.freeze({
  beacon_lamp: 'R00',
  scrimshaw_idol: 'R01',
  granite_fetish: 'R02',
  bowdoin_folio: 'R03',
  granite_ward_stone: 'R04',
  mariners_sandglass: 'R05',
  fresnel_lens: 'R06',
  sigil_of_leng: 'R07',
  silver_harbor_key: 'R08',
  fog_bell_chime: 'R09',
  caulked_iron_box: 'R10',
  binnacle_mirror: 'R11',
});

export const SUMMONING_PERSISTENT_IDS: Readonly<Record<LocationId, SummoningPersistentId>> =
  Object.freeze({
    union_station: 'S00',
    observatory_hill: 'S01',
    old_port_precinct: 'S02',
    portland_head_light: 'S03',
    custom_house_lodge: 'S04',
    munjoy_wharf: 'S05',
    kenduskeag_cafe: 'S06',
    sawmill_ruins: 'S07',
    cedar_chapel: 'S08',
    penobscot_inn: 'S09',
    timber_homestead: 'S10',
    caribou_bog: 'S11',
    quoddy_shipyard: 'S12',
    passamaquoddy_infirmary: 'S13',
    sardine_cannery: 'S14',
    old_sow_promenade: 'S15',
    tidewater_curios: 'S16',
    tidal_wharves: 'S17',
    acadia_pines: 'S18',
    jordan_pond_lodge: 'S19',
    harbor_fish_market: 'S20',
    thunder_hole_wharf: 'S21',
    criterion_theater: 'S22',
    bass_harbor_light: 'S23',
  });

export const DREAD_RISING_PERSISTENT_IDS: Readonly<Record<string, DreadRisingPersistentId>> =
  Object.freeze({
    dread_rising_1: 'D0',
    dread_rising_2: 'D1',
    dread_rising_3: 'D2',
    dread_rising_4: 'D3',
  });

function buildCluePersistentIds(): Readonly<Record<string, CluePersistentId>> {
  const out: Record<string, CluePersistentId> = {};
  let idx = 0;
  for (const town of TOWN_IDS) {
    for (let n = 1; n <= CLUES_PER_TOWN_FULL; n += 1) {
      const uid = `clue_${town}_${String(n).padStart(2, '0')}`;
      out[uid] = `C${String(idx).padStart(2, '0')}`;
      idx += 1;
    }
  }
  return Object.freeze(out);
}

export const CLUE_PERSISTENT_IDS: Readonly<Record<string, CluePersistentId>> =
  buildCluePersistentIds();

// ---------------------------------------------------------------------------
// Reverse Tables (Persistent ID -> Engine ID)
// ---------------------------------------------------------------------------

function invertRecord<K extends string, V extends string>(
  record: Readonly<Record<K, V>>,
): Readonly<Record<V, K>> {
  const inv = {} as Record<V, K>;
  for (const [k, v] of Object.entries(record) as [K, V][]) {
    inv[v] = k;
  }
  return Object.freeze(inv);
}

export const PERSISTENT_ID_TO_TOWN: Readonly<Record<TownPersistentId, TownId>> =
  invertRecord(TOWN_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_LOCATION: Readonly<Record<LocationPersistentId, LocationId>> =
  invertRecord(LOCATION_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_INVESTIGATOR: Readonly<
  Record<InvestigatorPersistentId, InvestigatorId>
> = invertRecord(INVESTIGATOR_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_OLD_ONE: Readonly<Record<OldOnePersistentId, OldOneId>> =
  invertRecord(OLD_ONE_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_RELIC: Readonly<Record<RelicPersistentId, RelicId>> =
  invertRecord(RELIC_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_SUMMONING: Readonly<Record<SummoningPersistentId, LocationId>> =
  invertRecord(SUMMONING_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_DREAD_RISING: Readonly<Record<DreadRisingPersistentId, string>> =
  invertRecord(DREAD_RISING_PERSISTENT_IDS);
export const PERSISTENT_ID_TO_CLUE: Readonly<Record<CluePersistentId, string>> =
  invertRecord(CLUE_PERSISTENT_IDS);

// ---------------------------------------------------------------------------
// Complete Frozen Schema Manifest & Helper Lookups
// ---------------------------------------------------------------------------

function buildManifest(): readonly PersistentEntityRecord[] {
  const records: PersistentEntityRecord[] = [];
  TOWN_IDS.forEach((id, idx) => {
    records.push({
      persistentId: TOWN_PERSISTENT_IDS[id],
      kind: 'town',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  LOCATION_IDS.forEach((id, idx) => {
    records.push({
      persistentId: LOCATION_PERSISTENT_IDS[id],
      kind: 'location',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  INVESTIGATOR_IDS.forEach((id, idx) => {
    records.push({
      persistentId: INVESTIGATOR_PERSISTENT_IDS[id],
      kind: 'investigator',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  OLD_ONE_IDS.forEach((id, idx) => {
    records.push({
      persistentId: OLD_ONE_PERSISTENT_IDS[id],
      kind: 'old_one',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  RELIC_IDS.forEach((id, idx) => {
    records.push({
      persistentId: RELIC_PERSISTENT_IDS[id],
      kind: 'relic',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  FULL_CLUE_DECK.forEach((card, idx) => {
    records.push({
      persistentId: CLUE_PERSISTENT_IDS[card.uid]!,
      kind: 'clue',
      canonicalIndex: idx,
      engineId: card.uid,
    });
  });
  for (let i = 0; i < TOTAL_DREAD_RISING_CARDS; i += 1) {
    const uid = `dread_rising_${String(i + 1)}`;
    records.push({
      persistentId: DREAD_RISING_PERSISTENT_IDS[uid]!,
      kind: 'dread_rising',
      canonicalIndex: i,
      engineId: uid,
    });
  }
  LOCATION_IDS.forEach((id, idx) => {
    records.push({
      persistentId: SUMMONING_PERSISTENT_IDS[id],
      kind: 'summoning',
      canonicalIndex: idx,
      engineId: id,
    });
  });
  return Object.freeze(records);
}

export const PERSISTENT_ID_MANIFEST: readonly PersistentEntityRecord[] = buildManifest();

const RECORD_BY_PERSISTENT_ID: ReadonlyMap<string, PersistentEntityRecord> = new Map(
  PERSISTENT_ID_MANIFEST.map((rec) => [rec.persistentId, rec]),
);

/** Resolve any `PlayerCard` (Clue, Relic, or Dread Rising) to its frozen Persistent ID. */
export function getPlayerCardPersistentId(
  card: PlayerCard,
): CluePersistentId | RelicPersistentId | DreadRisingPersistentId {
  if (card.kind === 'clue') {
    const pid = CLUE_PERSISTENT_IDS[card.uid];
    if (!pid) {
      throw new Error(`Unknown Clue card UID "${card.uid}" has no persistent ID.`);
    }
    return pid;
  }
  if (card.kind === 'relic') {
    return RELIC_PERSISTENT_IDS[card.relicId];
  }
  const pid = DREAD_RISING_PERSISTENT_IDS[card.uid];
  if (!pid) {
    throw new Error(`Unknown Dread Rising card UID "${card.uid}" has no persistent ID.`);
  }
  return pid;
}

/** Resolve any Summoning card (`LocationId`) to its frozen Persistent ID (`S00..S23`). */
export function getSummoningPersistentId(locationId: LocationId): SummoningPersistentId {
  return SUMMONING_PERSISTENT_IDS[locationId];
}

/** Look up full frozen schema metadata for any Persistent ID. */
export function lookupPersistentEntity(
  persistentId: string,
): PersistentEntityRecord | undefined {
  return RECORD_BY_PERSISTENT_ID.get(persistentId);
}
