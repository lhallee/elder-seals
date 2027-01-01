import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  CLUE_PERSISTENT_IDS,
  createGame,
  DREAD_RISING_PERSISTENT_IDS,
  FULL_CLUE_DECK,
  getLegalActions,
  getPlayerCardPersistentId,
  getSummoningPersistentId,
  INVESTIGATOR_IDS,
  INVESTIGATOR_PERSISTENT_IDS,
  LOCATION_IDS,
  LOCATION_PERSISTENT_IDS,
  lookupPersistentEntity,
  OLD_ONE_IDS,
  OLD_ONE_PERSISTENT_IDS,
  PERSISTENT_ID_MANIFEST,
  PERSISTENT_ID_SCHEMA_VERSION,
  PERSISTENT_ID_TO_CLUE,
  PERSISTENT_ID_TO_DREAD_RISING,
  PERSISTENT_ID_TO_INVESTIGATOR,
  PERSISTENT_ID_TO_LOCATION,
  PERSISTENT_ID_TO_OLD_ONE,
  PERSISTENT_ID_TO_RELIC,
  PERSISTENT_ID_TO_SUMMONING,
  PERSISTENT_ID_TO_TOWN,
  RELIC_IDS,
  RELIC_PERSISTENT_IDS,
  SUMMONING_PERSISTENT_IDS,
  TOWN_IDS,
  TOWN_PERSISTENT_IDS,
} from '../../src/engine';
import type { GameState } from '../../src/engine';
import { featurizePublicV2, PUBLIC_OBS_KEYS_V2 } from '../../src/ai/featurizerV2';
import {
  canonicalActionKey,
  createSavedGameBundle,
  parseSavedGameBundle,
  serializeSavedGameBundle,
} from '../../src/net';
import type { LobbyState } from '../../src/net';

function stripPresentationFields(state: GameState): unknown {
  return {
    ...state,
    investigators: state.investigators.map((inv) => ({
      ...inv,
      displayName: '<STRIPPED>',
    })),
  };
}

describe('Frozen Theme-Agnostic Persistent IDs (src/engine/persistentIds.ts)', () => {
  it('maintains an exact, collision-free bijection across all 131 canonical game entities', () => {
    expect(PERSISTENT_ID_SCHEMA_VERSION).toBe(1);
    // 4 towns + 24 locations + 7 investigators + 12 old ones + 12 relics + 44 clues + 4 dread + 24 summoning = 131
    expect(PERSISTENT_ID_MANIFEST).toHaveLength(131);

    const uniquePids = new Set(PERSISTENT_ID_MANIFEST.map((r) => r.persistentId));
    expect(uniquePids.size).toBe(131);

    for (const rec of PERSISTENT_ID_MANIFEST) {
      expect(lookupPersistentEntity(rec.persistentId)).toEqual(rec);
    }

    // Towns T0..T3
    TOWN_IDS.forEach((id, idx) => {
      const pid = TOWN_PERSISTENT_IDS[id];
      expect(pid).toBe(`T${String(idx)}`);
      expect(PERSISTENT_ID_TO_TOWN[pid]).toBe(id);
    });

    // Locations L00..L23 & Summoning cards S00..S23
    LOCATION_IDS.forEach((id, idx) => {
      const lpid = LOCATION_PERSISTENT_IDS[id];
      const spid = SUMMONING_PERSISTENT_IDS[id];
      expect(lpid).toBe(`L${String(idx).padStart(2, '0')}`);
      expect(spid).toBe(`S${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_LOCATION[lpid]).toBe(id);
      expect(PERSISTENT_ID_TO_SUMMONING[spid]).toBe(id);
      expect(getSummoningPersistentId(id)).toBe(spid);
    });

    // Investigators I0..I6
    INVESTIGATOR_IDS.forEach((id, idx) => {
      const pid = INVESTIGATOR_PERSISTENT_IDS[id];
      expect(pid).toBe(`I${String(idx)}`);
      expect(PERSISTENT_ID_TO_INVESTIGATOR[pid]).toBe(id);
    });

    // Old Ones O00..O11
    OLD_ONE_IDS.forEach((id, idx) => {
      const pid = OLD_ONE_PERSISTENT_IDS[id];
      expect(pid).toBe(`O${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_OLD_ONE[pid]).toBe(id);
    });

    // Relics R00..R11
    RELIC_IDS.forEach((id, idx) => {
      const pid = RELIC_PERSISTENT_IDS[id];
      expect(pid).toBe(`R${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_RELIC[pid]).toBe(id);
    });

    // Clues C00..C43
    FULL_CLUE_DECK.forEach((card, idx) => {
      const pid = CLUE_PERSISTENT_IDS[card.uid]!;
      expect(pid).toBe(`C${String(idx).padStart(2, '0')}`);
      expect(PERSISTENT_ID_TO_CLUE[pid]).toBe(card.uid);
      expect(getPlayerCardPersistentId(card)).toBe(pid);
    });

    // Dread Rising D0..D3
    for (let i = 0; i < 4; i += 1) {
      const uid = `dread_rising_${String(i + 1)}`;
      const pid = DREAD_RISING_PERSISTENT_IDS[uid]!;
      expect(pid).toBe(`D${String(i)}`);
      expect(PERSISTENT_ID_TO_DREAD_RISING[pid]).toBe(uid);
      expect(getPlayerCardPersistentId({ uid, kind: 'dread_rising' })).toBe(pid);
    }
  });

  it('freezes golden boundary IDs matching rl/sim/catalog.py integer indices verbatim', () => {
    expect(TOWN_PERSISTENT_IDS.portland).toBe('T0');
    expect(TOWN_PERSISTENT_IDS.bar_harbor).toBe('T3');
    expect(LOCATION_PERSISTENT_IDS.union_station).toBe('L00');
    expect(LOCATION_PERSISTENT_IDS.sawmill_ruins).toBe('L07');
    expect(LOCATION_PERSISTENT_IDS.passamaquoddy_infirmary).toBe('L13');
    expect(LOCATION_PERSISTENT_IDS.bass_harbor_light).toBe('L23');
    expect(INVESTIGATOR_PERSISTENT_IDS.investigator).toBe('I0');
    expect(INVESTIGATOR_PERSISTENT_IDS.illusionist).toBe('I4');
    expect(INVESTIGATOR_PERSISTENT_IDS.correspondent).toBe('I6');
    expect(OLD_ONE_PERSISTENT_IDS.cthulhu).toBe('O00');
    expect(OLD_ONE_PERSISTENT_IDS.yog_sothoth).toBe('O11');
    expect(RELIC_PERSISTENT_IDS.beacon_lamp).toBe('R00');
    expect(RELIC_PERSISTENT_IDS.binnacle_mirror).toBe('R11');
    expect(CLUE_PERSISTENT_IDS.clue_portland_01).toBe('C00');
    expect(CLUE_PERSISTENT_IDS.clue_bar_harbor_11).toBe('C43');
    expect(DREAD_RISING_PERSISTENT_IDS.dread_rising_1).toBe('D0');
    expect(DREAD_RISING_PERSISTENT_IDS.dread_rising_4).toBe('D3');
    expect(SUMMONING_PERSISTENT_IDS.union_station).toBe('S00');
    expect(SUMMONING_PERSISTENT_IDS.bass_harbor_light).toBe('S23');
  });

  it('proves engine transitions, action payloads, save bundles, and V2 RL tensors are 100% invariant to display strings', () => {
    const gA = createGame({
      seed: 424242,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Arthur Pendelton' },
        { investigatorId: 'illusionist', displayName: 'Zelda Vance' },
        { investigatorId: 'esotericist', displayName: 'Miriam Holloway' },
      ],
    });
    const gB = createGame({
      seed: 424242,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'RENAMED_THEME_HERO_0' },
        { investigatorId: 'illusionist', displayName: 'RENAMED_THEME_HERO_1' },
        { investigatorId: 'esotericist', displayName: 'RENAMED_THEME_HERO_2' },
      ],
    });

    let stateA = gA.state;
    let stateB = gB.state;
    const eventsA = [...gA.events];
    const eventsB = [...gB.events];

    for (let step = 0; step < 18 && stateA.outcome.status === 'ongoing'; step += 1) {
      assertInvariants(stateA);
      assertInvariants(stateB);

      const legalA = getLegalActions(stateA);
      const legalB = getLegalActions(stateB);
      expect(legalA.map((la) => canonicalActionKey(la.action))).toEqual(
        legalB.map((la) => canonicalActionKey(la.action)),
      );

      // Bitwise-exact V2 RL observation and action tensors regardless of displayName
      const featA = featurizePublicV2(stateA, legalA, eventsA);
      const featB = featurizePublicV2(stateB, legalB, eventsB);
      expect(featA.legalCount).toBe(featB.legalCount);
      for (const key of PUBLIC_OBS_KEYS_V2) {
        expect(Array.from(featA[key])).toEqual(Array.from(featB[key]));
      }

      // Every player card in hands & decks resolves to a valid frozen Persistent ID
      for (const inv of stateA.investigators) {
        for (const card of inv.hand) {
          expect(lookupPersistentEntity(getPlayerCardPersistentId(card))).toBeDefined();
        }
      }

      const pick = legalA[step % legalA.length]!.action;
      const resA = applyAction(stateA, pick);
      const resB = applyAction(stateB, pick);
      stateA = resA.state;
      stateB = resB.state;
      eventsA.push(...resA.events);
      eventsB.push(...resB.events);
      expect(stripPresentationFields(stateA)).toEqual(stripPresentationFields(stateB));
    }

    // Save bundle round-trip preserves exact mechanical state independent of display strings
    const minimalLobby: LobbyState = {
      roomCode: 'TEST01',
      hostPlayerId: 'p1',
      mode: 'local',
      phase: 'in_game',
      difficulty: 'standard',
      targetPlayerCount: 3,
      seed: 424242,
      players: [],
      spectators: [],
      updatedAt: 1,
    };
    const bundleJson = serializeSavedGameBundle(
      createSavedGameBundle({
        roomCode: 'TEST01',
        stateSeq: 18,
        lobby: minimalLobby,
        state: stateA,
        eventHistory: eventsA,
      }),
    );
    const parsedA = parseSavedGameBundle(bundleJson);
    expect(parsedA.ok).toBe(true);
    if (parsedA.ok) {
      expect(stripPresentationFields(parsedA.bundle.state)).toEqual(
        stripPresentationFields(stateB),
      );
    }
  });
});
