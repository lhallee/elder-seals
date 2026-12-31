import { describe, expect, it } from 'vitest';
import {
  BOARD_ADJACENCY,
  BOARD_EDGES,
  BOARD_TOPOLOGY,
  BUS_STOP_LOCATIONS,
  DIFFICULTIES,
  FULL_CLUE_DECK,
  GAME_SUBTITLE,
  GAME_TITLE,
  GATE_LOCATIONS,
  INVESTIGATOR_IDS,
  INVESTIGATORS,
  LOCATION_IDS,
  LOCATIONS,
  OLD_ONE_IDS,
  OLD_ONES,
  PLAYER_COUNTS,
  RANDOMIZABLE_OLD_ONE_IDS,
  RELIC_IDS,
  RELICS,
  SANCTUARY_LOCATIONS,
  SANITY_DIE_DEFINITIONS,
  SANITY_DIE_FACES_6,
  SHOGGOTH_MOVE_SUMMONING_IDS,
  START_LOCATION_ID,
  SUMMONING_CARDS,
  SUMMONING_RATE_TRACK,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_DREAD_RISING_CARDS,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWN_IDS,
  TOWNS,
} from '../src/engine/catalog';
import type { LocationId } from '../src/engine/types';

describe('Elder Seals (Maine) static catalog integrity', () => {
  it('defines exact official component counts and Maine title', () => {
    expect(GAME_TITLE).toBe('Elder Seals');
    expect(GAME_SUBTITLE).toBe('The Four Thresholds of Maine');
    expect(TOWN_IDS).toEqual(['portland', 'bangor', 'eastport', 'bar_harbor']);
    expect(LOCATION_IDS).toHaveLength(24);
    expect(BOARD_EDGES).toHaveLength(31);
    expect(GATE_LOCATIONS).toHaveLength(4);
    expect(BUS_STOP_LOCATIONS).toHaveLength(5);
    expect(START_LOCATION_ID).toBe('union_station');
    expect(SANCTUARY_LOCATIONS).toEqual(['cedar_chapel', 'passamaquoddy_infirmary']);
    expect(INVESTIGATOR_IDS).toHaveLength(7);
    expect(OLD_ONE_IDS).toHaveLength(12);
    expect(RANDOMIZABLE_OLD_ONE_IDS).toHaveLength(11);
    expect(RELIC_IDS).toHaveLength(12);
    expect(Object.keys(SUMMONING_CARDS)).toHaveLength(24);
    expect(FULL_CLUE_DECK).toHaveLength(44);
    expect(TOTAL_CULTIST_SUPPLY).toBe(26);
    expect(TOTAL_SHOGGOTH_SUPPLY).toBe(3);
    expect(TOTAL_DREAD_RISING_CARDS).toBe(4);
    expect(SANITY_DIE_FACES_6).toHaveLength(6);
    expect(SUMMONING_RATE_TRACK).toEqual([2, 2, 2, 2, 3, 3, 3]);
  });

  it('has 6 locations per town, 1 gate per town, 2 Shoggoth-move Summoning cards per town, and 4-cycle town adjacency', () => {
    for (const townId of TOWN_IDS) {
      const locs = LOCATION_IDS.filter((id) => LOCATIONS[id].town === townId);
      expect(locs).toHaveLength(6);

      const gates = locs.filter((id) => LOCATIONS[id].isGate);
      expect(gates).toHaveLength(1);
      expect(gates[0]).toBe(TOWNS[townId].gateLocationId);

      const shoggothCards = locs.filter((id) => SUMMONING_CARDS[id].hasShoggothMove);
      expect(shoggothCards).toHaveLength(2);
      for (const sid of shoggothCards) {
        expect(LOCATIONS[sid].isGate).toBe(false);
      }

      const clues = FULL_CLUE_DECK.filter((c) => c.town === townId);
      expect(clues).toHaveLength(11);

      expect(TOWNS[townId].connectedTowns).toHaveLength(2);
    }
    expect(SHOGGOTH_MOVE_SUMMONING_IDS).toHaveLength(8);
    expect(TOWNS.portland.connectedTowns).toEqual(['bangor', 'eastport']);
    expect(TOWNS.bangor.connectedTowns).toEqual(['portland', 'bar_harbor']);
    expect(TOWNS.eastport.connectedTowns).toEqual(['portland', 'bar_harbor']);
    expect(TOWNS.bar_harbor.connectedTowns).toEqual(['bangor', 'eastport']);
  });

  it('forms a symmetric, simple, connected 24-node graph with planar Maine coordinates inside bounds', () => {
    const seenEdges = new Set<string>();
    for (const edge of BOARD_EDGES) {
      expect(edge.from).not.toBe(edge.to);
      const key = [edge.from, edge.to].sort().join('--');
      expect(seenEdges.has(key)).toBe(false);
      seenEdges.add(key);
      expect(BOARD_ADJACENCY[edge.from]).toContain(edge.to);
      expect(BOARD_ADJACENCY[edge.to]).toContain(edge.from);
    }

    // BFS connectivity from union_station
    const visited = new Set<LocationId>(['union_station']);
    const queue: LocationId[] = ['union_station'];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const nxt of BOARD_ADJACENCY[cur]) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          queue.push(nxt);
        }
      }
    }
    expect(visited.size).toBe(24);

    // Coordinates within 0..1000 x 0..700
    for (const id of LOCATION_IDS) {
      const { x, y } = LOCATIONS[id].coords;
      expect(x).toBeGreaterThanOrEqual(50);
      expect(x).toBeLessThanOrEqual(BOARD_TOPOLOGY.width - 50);
      expect(y).toBeGreaterThanOrEqual(50);
      expect(y).toBeLessThanOrEqual(BOARD_TOPOLOGY.height - 50);
    }
  });

  it('matches official Rulebook p. 10 shortest-path proof (Sardine Cannery -> Portland Head Light = 5 via Tidewater Curios)', () => {
    function shortestDist(start: LocationId, target: LocationId): number {
      const dist = new Map<LocationId, number>([[start, 0]]);
      const q: LocationId[] = [start];
      while (q.length > 0) {
        const u = q.shift()!;
        const d = dist.get(u)!;
        if (u === target) return d;
        for (const v of BOARD_ADJACENCY[u]) {
          if (!dist.has(v)) {
            dist.set(v, d + 1);
            q.push(v);
          }
        }
      }
      return Infinity;
    }

    // Canonical Factory -> Park = 5 uniquely via Pawn Shop (dist 4), while Hospital -> Park = 5
    expect(shortestDist('sardine_cannery', 'portland_head_light')).toBe(5);
    expect(shortestDist('tidewater_curios', 'portland_head_light')).toBe(4);
    expect(shortestDist('passamaquoddy_infirmary', 'portland_head_light')).toBe(5);
    // Canonical Factory -> Graveyard = 6
    expect(shortestDist('sardine_cannery', 'bass_harbor_light')).toBe(6);
    // Canonical Factory -> Old Mill = 8 (via Boardwalk -> Docks -> Woods -> Great Hall -> Swamp -> Farmstead -> Church -> Old Mill)
    expect(shortestDist('sardine_cannery', 'sawmill_ruins')).toBe(8);
  });

  it('has exact Old One, Relic, Investigator, Sanity Die, and Difficulty invariants', () => {
    const permanentOldOnes = OLD_ONE_IDS.filter((id) => OLD_ONES[id].kind === 'permanent');
    const instantOldOnes = OLD_ONE_IDS.filter((id) => OLD_ONES[id].kind === 'instant');
    const bossOldOnes = OLD_ONE_IDS.filter((id) => OLD_ONES[id].kind === 'final_boss');
    expect(permanentOldOnes).toHaveLength(5);
    expect(instantOldOnes).toHaveLength(6);
    expect(bossOldOnes).toEqual(['cthulhu']);

    const freeRollRelics = RELIC_IDS.filter((id) => !RELICS[id].requiresSanityRoll);
    expect(freeRollRelics.sort()).toEqual(['caulked_iron_box', 'fog_bell_chime']);

    expect(INVESTIGATORS.physician.sane.maxActions).toBe(5);
    expect(INVESTIGATORS.physician.insane.maxActions).toBe(4);
    expect(INVESTIGATORS.illusionist.sane.handLimit).toBe(8);
    expect(INVESTIGATORS.illusionist.insane.handLimit).toBe(7);

    const totalFaces = SANITY_DIE_DEFINITIONS.reduce((acc, f) => acc + f.countOutOfSix, 0);
    expect(totalFaces).toBe(6);

    expect(DIFFICULTIES.introductory.totalClueCards).toBe(44);
    expect(DIFFICULTIES.standard.totalClueCards).toBe(40);
    expect(DIFFICULTIES.expert.totalClueCards).toBe(36);
    expect(PLAYER_COUNTS[2].relicsInPlayerDeck + PLAYER_COUNTS[2].relicsInReserve).toBe(12);
    expect(PLAYER_COUNTS[3].relicsInPlayerDeck + PLAYER_COUNTS[3].relicsInReserve).toBe(12);
    expect(PLAYER_COUNTS[4].relicsInPlayerDeck + PLAYER_COUNTS[4].relicsInReserve).toBe(12);
  });
});
