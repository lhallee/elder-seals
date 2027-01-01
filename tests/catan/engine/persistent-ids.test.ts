/**
 * Verifies Isles of Casco's Frozen Theme-Agnostic Persistent IDs
 * (`H00..H18`, `V00..V53`, `E00..E71`, `P0..P8`, `RES0..RES4`, `DEV0..DEV4`,
 * `PL0..PL3`) and proves that mutating ALL display strings leaves engine
 * transitions, canonical action keys, JSON saves, and integer IDs 100%
 * bit-identical. Also verifies every curated Tutorial Mode scenario.
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  canonicalActionKey,
  CATAN_PERSISTENT_ID_MANIFEST,
  chooseHeuristicAction,
  createCatanGame,
  DEV_CARD_DISPLAY,
  DEV_CARD_INDEX,
  DEV_CARD_PERSISTENT_IDS,
  DEV_CARD_TYPES,
  EDGE_PERSISTENT_IDS,
  getLegalActions,
  HARBOR_DISPLAY_NAMES,
  HARBOR_PERSISTENT_IDS,
  HEX_PERSISTENT_IDS,
  lookupCatanPersistentEntity,
  PERSISTENT_ID_SCHEMA_VERSION,
  PERSISTENT_ID_TO_DEV_CARD,
  PERSISTENT_ID_TO_EDGE_INDEX,
  PERSISTENT_ID_TO_HARBOR_INDEX,
  PERSISTENT_ID_TO_HEX_INDEX,
  PERSISTENT_ID_TO_PLAYER_INDEX,
  PERSISTENT_ID_TO_RESOURCE,
  PERSISTENT_ID_TO_VERTEX_INDEX,
  PLAYER_COLOR_DISPLAY_NAMES,
  PLAYER_PERSISTENT_IDS,
  RESOURCE_DISPLAY,
  RESOURCE_IDS,
  RESOURCE_INDEX,
  RESOURCE_PERSISTENT_IDS,
  TERRAIN_DISPLAY_NAMES,
  validateAction,
  VERTEX_PERSISTENT_IDS,
} from '../../../src/catan/engine';
import type { CatanGameState } from '../../../src/catan/engine';
import {
  CATAN_TUTORIAL_SCENARIO_IDS,
  getAllCatanTutorialScenarios,
} from '../../../src/catan/engine/tutorialScenarios';

function stripDisplayNames(state: CatanGameState): unknown {
  return {
    ...state,
    players: state.players.map((p) => ({
      ...p,
      displayName: '<STRIPPED>',
    })),
  };
}

describe('Frozen Theme-Agnostic Persistent IDs (src/catan/engine/persistentIds.ts)', () => {
  it('maintains a collision-free 1:1 bijection across all 168 canonical Catan entities', () => {
    expect(PERSISTENT_ID_SCHEMA_VERSION).toBe(1);
    // 19 hexes + 54 vertices + 72 edges + 9 harbors + 5 resources + 5 dev types + 4 players = 168
    expect(CATAN_PERSISTENT_ID_MANIFEST).toHaveLength(168);

    const uniqueIds = new Set(CATAN_PERSISTENT_ID_MANIFEST.map((r) => r.persistentId));
    expect(uniqueIds.size).toBe(168);

    for (const rec of CATAN_PERSISTENT_ID_MANIFEST) {
      expect(lookupCatanPersistentEntity(rec.persistentId)).toEqual(rec);
    }

    HEX_PERSISTENT_IDS.forEach((pid, idx) => {
      expect(pid).toBe(`H${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_HEX_INDEX[pid]).toBe(idx);
    });

    VERTEX_PERSISTENT_IDS.forEach((pid, idx) => {
      expect(pid).toBe(`V${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_VERTEX_INDEX[pid]).toBe(idx);
    });

    EDGE_PERSISTENT_IDS.forEach((pid, idx) => {
      expect(pid).toBe(`E${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_EDGE_INDEX[pid]).toBe(idx);
    });

    HARBOR_PERSISTENT_IDS.forEach((pid, idx) => {
      expect(pid).toBe(`P${String(idx)}`);
      expect(PERSISTENT_ID_TO_HARBOR_INDEX[pid]).toBe(idx);
    });

    RESOURCE_IDS.forEach((res, idx) => {
      const pid = RESOURCE_PERSISTENT_IDS[res];
      expect(pid).toBe(`RES${String(idx)}`);
      expect(RESOURCE_INDEX[res]).toBe(idx);
      expect(PERSISTENT_ID_TO_RESOURCE[pid]).toBe(res);
    });

    DEV_CARD_TYPES.forEach((dev, idx) => {
      const pid = DEV_CARD_PERSISTENT_IDS[dev];
      expect(pid).toBe(`DEV${String(idx)}`);
      expect(DEV_CARD_INDEX[dev]).toBe(idx);
      expect(PERSISTENT_ID_TO_DEV_CARD[pid]).toBe(dev);
    });

    PLAYER_PERSISTENT_IDS.forEach((pid, idx) => {
      expect(pid).toBe(`PL${String(idx)}`);
      expect(PERSISTENT_ID_TO_PLAYER_INDEX[pid]).toBe(idx);
    });
  });

  it('produces 100% bit-identical transitions, action keys, saves, and IDs when ALL display labels are mutated', () => {
    // Baseline run before mutating display tables
    const runPlayout = (names: readonly [string, string, string, string]): {
      readonly finalState: unknown;
      readonly actionKeys: readonly string[];
      readonly eventTypes: readonly string[];
    } => {
      const init = createCatanGame({
        seed: 202701,
        playerCount: 4,
        boardLayout: 'variable',
        players: names.map((displayName, idx) => ({
          seatIndex: idx as 0 | 1 | 2 | 3,
          displayName,
        })),
      });
      let state = init.state;
      const actionKeys: string[] = [];
      const eventTypes: string[] = init.events.map((e) => e.type);

      for (let step = 0; step < 80 && state.phase !== 'finished'; step += 1) {
        const legalKeys = getLegalActions(state).map(canonicalActionKey);
        expect(new Set(legalKeys).size).toBe(legalKeys.length);
        const action = chooseHeuristicAction(state);
        actionKeys.push(canonicalActionKey(action));
        const res = applyAction(state, action);
        state = res.state;
        assertInvariants(state);
        for (const evt of res.events) {
          eventTypes.push(evt.type);
        }
      }

      return {
        finalState: JSON.parse(JSON.stringify(stripDisplayNames(state))),
        actionKeys,
        eventTypes,
      };
    };

    const before = runPlayout(['Capt. A', 'Capt. B', 'Capt. C', 'Capt. D']);

    // Snapshot & aggressively mutate EVERY mutable display table
    const savedRes = structuredClone(RESOURCE_DISPLAY);
    const savedTerrain = structuredClone(TERRAIN_DISPLAY_NAMES);
    const savedDev = structuredClone(DEV_CARD_DISPLAY);
    const savedHarbor = structuredClone(HARBOR_DISPLAY_NAMES);
    const savedColor = structuredClone(PLAYER_COLOR_DISPLAY_NAMES);

    try {
      for (const r of RESOURCE_IDS) {
        RESOURCE_DISPLAY[r] = {
          ...RESOURCE_DISPLAY[r],
          displayName: `RENAMED_RES_${r.toUpperCase()}`,
          terrainName: `RENAMED_TERRAIN_${r.toUpperCase()}`,
        };
        TERRAIN_DISPLAY_NAMES[r] = `MUTATED_${r}`;
      }
      TERRAIN_DISPLAY_NAMES.barren = 'MUTATED_BARREN';
      for (const dt of DEV_CARD_TYPES) {
        DEV_CARD_DISPLAY[dt] = {
          ...DEV_CARD_DISPLAY[dt],
          displayName: `RENAMED_DEV_${dt}`,
          shortDescription: `RENAMED_DESC_${dt}`,
        };
      }
      HARBOR_DISPLAY_NAMES.generic = 'RENAMED_GENERIC_PIER';
      PLAYER_COLOR_DISPLAY_NAMES.crimson = 'RENAMED_CRIMSON';

      const after = runPlayout(['Admiral X', 'Navigator Y', 'Pilot Z', 'Bosun W']);

      expect(after.actionKeys).toEqual(before.actionKeys);
      expect(after.eventTypes).toEqual(before.eventTypes);
      expect(after.finalState).toEqual(before.finalState);
    } finally {
      Object.assign(RESOURCE_DISPLAY, savedRes);
      Object.assign(TERRAIN_DISPLAY_NAMES, savedTerrain);
      Object.assign(DEV_CARD_DISPLAY, savedDev);
      Object.assign(HARBOR_DISPLAY_NAMES, savedHarbor);
      Object.assign(PLAYER_COLOR_DISPLAY_NAMES, savedColor);
    }
  });
});

describe('Curated Tutorial Mode Scenarios (src/catan/engine/tutorialScenarios.ts)', () => {
  it('validates all 10 curated scenarios and executes every scripted action cleanly', () => {
    const scenarios = getAllCatanTutorialScenarios();
    expect(scenarios).toHaveLength(CATAN_TUTORIAL_SCENARIO_IDS.length);

    for (const sc of scenarios) {
      assertInvariants(sc.state);
      expect(sc.expectedScriptedActions.length).toBeGreaterThan(0);

      let state = sc.state;
      for (const action of sc.expectedScriptedActions) {
        const err = validateAction(state, action);
        expect(err, `Tutorial ${sc.id} action ${action.type} failed: ${String(err)}`).toBeNull();
        const res = applyAction(state, action);
        state = res.state;
        assertInvariants(state);
      }

      if (sc.id === 'catan_tut_m3_3_endgame') {
        expect(state.phase).toBe('finished');
        expect(state.outcome.status).toBe('won');
      }
    }
  });
});
