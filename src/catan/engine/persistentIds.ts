/**
 * Frozen, theme-agnostic Persistent IDs for Isles of Casco.
 *
 * Every mechanical entity (19 Hexes, 54 Vertices, 72 Edges, 9 Harbors,
 * 5 Resources, 5 Dev Card Types, 4 Player Slots = 168 entities) owns an
 * immutable opaque Persistent ID (`H00..H18`, `V00..V53`, `E00..E71`,
 * `P0..P8`, `RES0..RES4`, `DEV0..DEV4`, `PL0..PL3`) mapped 1:1 to its
 * canonical 0-based integer index (shared verbatim with `rl_catan/sim/catalog.py`
 * and `tests/catan/canonical-catan-5e.json`).
 *
 * NEVER renumber or reassign any Persistent ID once frozen. Theme display
 * metadata (`RESOURCE_DISPLAY`, `DEV_CARD_DISPLAY`, `HARBOR_DISPLAY`,
 * `TERRAIN_DISPLAY`) lives in mutable presentation tables completely decoupled
 * from engine transitions, saves, network keys, and RL tensors.
 */

import type {
  CatanPersistentEntityId,
  CatanPersistentEntityRecord,
  DevCardDisplayMetadata,
  DevCardPersistentId,
  DevCardType,
  EdgePersistentId,
  HarborPersistentId,
  HarborType,
  HexPersistentId,
  PlayableDevCardType,
  PlayerColorId,
  PlayerIndex,
  PlayerPersistentId,
  ResourceDisplayMetadata,
  ResourceId,
  ResourcePersistentId,
  TerrainId,
  VertexPersistentId,
} from './types';

export const PERSISTENT_ID_SCHEMA_VERSION = 1 as const;

export const HEX_COUNT = 19 as const;
export const VERTEX_COUNT = 54 as const;
export const EDGE_COUNT = 72 as const;
export const HARBOR_COUNT = 9 as const;
export const RESOURCE_COUNT = 5 as const;
export const DEV_CARD_TYPE_COUNT = 5 as const;
export const MAX_PLAYER_SLOTS = 4 as const;

// ---------------------------------------------------------------------------
// Canonical Engine Enumerations (Index-Locked)
// ---------------------------------------------------------------------------

export const RESOURCE_IDS: readonly ResourceId[] = Object.freeze([
  'timber',
  'granite',
  'wool',
  'wheat',
  'iron',
]);

export const TERRAIN_IDS: readonly TerrainId[] = Object.freeze([
  'timber',
  'granite',
  'wool',
  'wheat',
  'iron',
  'barren',
]);

export const DEV_CARD_TYPES: readonly DevCardType[] = Object.freeze([
  'coast_guard',
  'maritime_charter',
  'road_works',
  'bountiful_catch',
  'harbor_monopoly',
]);

export const PLAYABLE_DEV_CARD_TYPES: readonly PlayableDevCardType[] = Object.freeze([
  'coast_guard',
  'road_works',
  'bountiful_catch',
  'harbor_monopoly',
]);

export const HARBOR_TYPES: readonly HarborType[] = Object.freeze([
  'generic',
  'timber',
  'granite',
  'wool',
  'wheat',
  'iron',
]);

export const PLAYER_SLOT_INDICES: readonly PlayerIndex[] = Object.freeze([0, 1, 2, 3]);

// ---------------------------------------------------------------------------
// Frozen Forward & Reverse Tables
// ---------------------------------------------------------------------------

export const HEX_PERSISTENT_IDS: readonly HexPersistentId[] = Object.freeze(
  Array.from(
    { length: HEX_COUNT },
    (_, i) => `H${String(i).padStart(2, '0')}` as HexPersistentId,
  ),
);

export const VERTEX_PERSISTENT_IDS: readonly VertexPersistentId[] = Object.freeze(
  Array.from(
    { length: VERTEX_COUNT },
    (_, i) => `V${String(i).padStart(2, '0')}` as VertexPersistentId,
  ),
);

export const EDGE_PERSISTENT_IDS: readonly EdgePersistentId[] = Object.freeze(
  Array.from(
    { length: EDGE_COUNT },
    (_, i) => `E${String(i).padStart(2, '0')}` as EdgePersistentId,
  ),
);

export const HARBOR_PERSISTENT_IDS: readonly HarborPersistentId[] = Object.freeze(
  Array.from({ length: HARBOR_COUNT }, (_, i) => `P${String(i)}` as HarborPersistentId),
);

export const RESOURCE_PERSISTENT_IDS: Readonly<Record<ResourceId, ResourcePersistentId>> =
  Object.freeze({
    timber: 'RES0',
    granite: 'RES1',
    wool: 'RES2',
    wheat: 'RES3',
    iron: 'RES4',
  });

export const RESOURCE_INDEX: Readonly<Record<ResourceId, number>> = Object.freeze({
  timber: 0,
  granite: 1,
  wool: 2,
  wheat: 3,
  iron: 4,
});

export const PERSISTENT_ID_TO_RESOURCE: Readonly<Record<ResourcePersistentId, ResourceId>> =
  Object.freeze({
    RES0: 'timber',
    RES1: 'granite',
    RES2: 'wool',
    RES3: 'wheat',
    RES4: 'iron',
  });

export const DEV_CARD_PERSISTENT_IDS: Readonly<Record<DevCardType, DevCardPersistentId>> =
  Object.freeze({
    coast_guard: 'DEV0',
    maritime_charter: 'DEV1',
    road_works: 'DEV2',
    bountiful_catch: 'DEV3',
    harbor_monopoly: 'DEV4',
  });

export const DEV_CARD_INDEX: Readonly<Record<DevCardType, number>> = Object.freeze({
  coast_guard: 0,
  maritime_charter: 1,
  road_works: 2,
  bountiful_catch: 3,
  harbor_monopoly: 4,
});

export const PERSISTENT_ID_TO_DEV_CARD: Readonly<Record<DevCardPersistentId, DevCardType>> =
  Object.freeze({
    DEV0: 'coast_guard',
    DEV1: 'maritime_charter',
    DEV2: 'road_works',
    DEV3: 'bountiful_catch',
    DEV4: 'harbor_monopoly',
  });

export const PLAYER_PERSISTENT_IDS: readonly PlayerPersistentId[] = Object.freeze([
  'PL0',
  'PL1',
  'PL2',
  'PL3',
]);

export const PERSISTENT_ID_TO_PLAYER_INDEX: Readonly<Record<PlayerPersistentId, PlayerIndex>> =
  Object.freeze({
    PL0: 0,
    PL1: 1,
    PL2: 2,
    PL3: 3,
  });

export const PERSISTENT_ID_TO_HEX_INDEX: Readonly<Record<HexPersistentId, number>> = Object.freeze(
  Object.fromEntries(HEX_PERSISTENT_IDS.map((pid, idx) => [pid, idx])) as Record<
    HexPersistentId,
    number
  >,
);

export const PERSISTENT_ID_TO_VERTEX_INDEX: Readonly<Record<VertexPersistentId, number>> =
  Object.freeze(
    Object.fromEntries(VERTEX_PERSISTENT_IDS.map((pid, idx) => [pid, idx])) as Record<
      VertexPersistentId,
      number
    >,
  );

export const PERSISTENT_ID_TO_EDGE_INDEX: Readonly<Record<EdgePersistentId, number>> =
  Object.freeze(
    Object.fromEntries(EDGE_PERSISTENT_IDS.map((pid, idx) => [pid, idx])) as Record<
      EdgePersistentId,
      number
    >,
  );

export const PERSISTENT_ID_TO_HARBOR_INDEX: Readonly<Record<HarborPersistentId, number>> =
  Object.freeze(
    Object.fromEntries(HARBOR_PERSISTENT_IDS.map((pid, idx) => [pid, idx])) as Record<
      HarborPersistentId,
      number
    >,
  );

// ---------------------------------------------------------------------------
// Unified 168-Entity Manifest & Lookup
// ---------------------------------------------------------------------------

const MANIFEST_ENTRIES: CatanPersistentEntityRecord[] = [
  ...HEX_PERSISTENT_IDS.map((pid, idx) => ({
    persistentId: pid,
    kind: 'hex' as const,
    canonicalIndex: idx,
    engineId: pid,
  })),
  ...VERTEX_PERSISTENT_IDS.map((pid, idx) => ({
    persistentId: pid,
    kind: 'vertex' as const,
    canonicalIndex: idx,
    engineId: pid,
  })),
  ...EDGE_PERSISTENT_IDS.map((pid, idx) => ({
    persistentId: pid,
    kind: 'edge' as const,
    canonicalIndex: idx,
    engineId: pid,
  })),
  ...HARBOR_PERSISTENT_IDS.map((pid, idx) => ({
    persistentId: pid,
    kind: 'harbor' as const,
    canonicalIndex: idx,
    engineId: pid,
  })),
  ...RESOURCE_IDS.map((res, idx) => ({
    persistentId: RESOURCE_PERSISTENT_IDS[res],
    kind: 'resource' as const,
    canonicalIndex: idx,
    engineId: res,
  })),
  ...DEV_CARD_TYPES.map((dev, idx) => ({
    persistentId: DEV_CARD_PERSISTENT_IDS[dev],
    kind: 'dev_card' as const,
    canonicalIndex: idx,
    engineId: dev,
  })),
  ...PLAYER_PERSISTENT_IDS.map((pid, idx) => ({
    persistentId: pid,
    kind: 'player' as const,
    canonicalIndex: idx,
    engineId: pid,
  })),
];

export const CATAN_PERSISTENT_ID_MANIFEST: readonly CatanPersistentEntityRecord[] = Object.freeze(
  MANIFEST_ENTRIES.map((entry) => Object.freeze(entry)),
);

const MANIFEST_BY_ID: Readonly<Record<string, CatanPersistentEntityRecord>> = Object.freeze(
  Object.fromEntries(CATAN_PERSISTENT_ID_MANIFEST.map((rec) => [rec.persistentId, rec])),
);

export function lookupCatanPersistentEntity(
  persistentId: CatanPersistentEntityId | string,
): CatanPersistentEntityRecord | null {
  return MANIFEST_BY_ID[persistentId] ?? null;
}

export function getHexPersistentId(hexIndex: number): HexPersistentId {
  const pid = HEX_PERSISTENT_IDS[hexIndex];
  if (pid === undefined) {
    throw new Error(`Invalid hexIndex: ${String(hexIndex)}`);
  }
  return pid;
}

export function getVertexPersistentId(vertexIndex: number): VertexPersistentId {
  const pid = VERTEX_PERSISTENT_IDS[vertexIndex];
  if (pid === undefined) {
    throw new Error(`Invalid vertexIndex: ${String(vertexIndex)}`);
  }
  return pid;
}

export function getEdgePersistentId(edgeIndex: number): EdgePersistentId {
  const pid = EDGE_PERSISTENT_IDS[edgeIndex];
  if (pid === undefined) {
    throw new Error(`Invalid edgeIndex: ${String(edgeIndex)}`);
  }
  return pid;
}

export function getHarborPersistentId(harborIndex: number): HarborPersistentId {
  const pid = HARBOR_PERSISTENT_IDS[harborIndex];
  if (pid === undefined) {
    throw new Error(`Invalid harborIndex: ${String(harborIndex)}`);
  }
  return pid;
}

export function getPlayerPersistentId(playerIndex: PlayerIndex): PlayerPersistentId {
  const pid = PLAYER_PERSISTENT_IDS[playerIndex];
  if (pid === undefined) {
    throw new Error(`Invalid playerIndex: ${String(playerIndex)}`);
  }
  return pid;
}

// ---------------------------------------------------------------------------
// Decoupled Presentation Labels (Mutable Theme Layer - Never Read by Engine)
// ---------------------------------------------------------------------------

export const RESOURCE_DISPLAY: Record<ResourceId, ResourceDisplayMetadata> = {
  timber: {
    id: 'timber',
    persistentId: 'RES0',
    displayName: 'Timber',
    terrainName: 'Spruce Forest',
  },
  granite: {
    id: 'granite',
    persistentId: 'RES1',
    displayName: 'Granite',
    terrainName: 'Red Granite Quarry',
  },
  wool: {
    id: 'wool',
    persistentId: 'RES2',
    displayName: 'Wool',
    terrainName: 'Coastal Pasture',
  },
  wheat: {
    id: 'wheat',
    persistentId: 'RES3',
    displayName: 'Wheat',
    terrainName: 'River Wheat',
  },
  iron: {
    id: 'iron',
    persistentId: 'RES4',
    displayName: 'Iron',
    terrainName: 'Katahdin Iron Crags',
  },
};

export const TERRAIN_DISPLAY_NAMES: Record<TerrainId, string> = {
  timber: 'Spruce Forest',
  granite: 'Red Granite Quarry',
  wool: 'Coastal Pasture',
  wheat: 'River Wheat',
  iron: 'Katahdin Iron Crags',
  barren: 'Fogbound Barrens',
};

export const DEV_CARD_DISPLAY: Record<DevCardType, DevCardDisplayMetadata> = {
  coast_guard: {
    id: 'coast_guard',
    persistentId: 'DEV0',
    displayName: 'Coast Guard',
    shortDescription: 'Move the Brigand and steal 1 resource from an adjacent rival.',
  },
  maritime_charter: {
    id: 'maritime_charter',
    persistentId: 'DEV1',
    displayName: 'Maritime Charter',
    shortDescription: 'Hidden +1 Victory Point. Auto-reveals when you reach 10 VP on your turn.',
  },
  road_works: {
    id: 'road_works',
    persistentId: 'DEV2',
    displayName: 'Road Works',
    shortDescription: 'Build up to 2 free Timber Roads immediately.',
  },
  bountiful_catch: {
    id: 'bountiful_catch',
    persistentId: 'DEV3',
    displayName: 'Bountiful Catch',
    shortDescription: 'Take any 2 resource cards of your choice from the Bank.',
  },
  harbor_monopoly: {
    id: 'harbor_monopoly',
    persistentId: 'DEV4',
    displayName: 'Harbor Monopoly',
    shortDescription: 'Name 1 resource; every rival gives you all cards of that type.',
  },
};

export const HARBOR_DISPLAY_NAMES: Record<HarborType, string> = {
  generic: '3:1 General Wharf',
  timber: '2:1 Timber Wharf',
  granite: '2:1 Granite Wharf',
  wool: '2:1 Wool Wharf',
  wheat: '2:1 Wheat Wharf',
  iron: '2:1 Iron Wharf',
};

export const PLAYER_COLOR_DISPLAY_NAMES: Record<PlayerColorId, string> = {
  crimson: 'Boothbay Crimson',
  navy: 'Casco Navy',
  ochre: 'Kennebec Ochre',
  ivory: 'Penobscot Ivory',
};
