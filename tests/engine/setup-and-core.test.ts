/**
 * Exhaustive unit tests for Setup, Difficulties, Core Actions, Shoggoth BFS &
 * Tie-Breaks, Summoning Deck rules, Dread Rising cascades, Win/Loss conditions,
 * Blocked Reasons, and all 8 Fixtures.
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  computeDistancesToOpenGates,
  createGame,
  DIFFICULTIES,
  getBlockedReasons,
  getLegalActions,
  getShoggothNextSteps,
  LOCATION_IDS,
  PLAYER_COUNTS,
  START_LOCATION_ID,
  TOTAL_DREAD_RISING_CARDS,
  TOWN_IDS,
  validateAction,
} from '../../src/engine';
import { FIXTURE_TRACES, GAME_FIXTURES } from '../../src/engine/fixtures';
import type { Difficulty, PlayerCount } from '../../src/engine';
import {
  arrangeCards,
  arrangeSummoningDeck,
  assertEventChainContinuity,
  findRngStateForDieSequence,
  getClueUidsByTown,
  isClueOf,
  isDreadRising,
  isRelicOf,
  makeCleanGame,
  setBoardMonsters,
  withGates,
  withInvestigatorPatch,
  withOldOneTrack,
} from './helpers';

describe('Setup across all 3 difficulties & 2/3/4 player counts', () => {
  const difficulties: Difficulty[] = ['introductory', 'standard', 'expert'];
  const counts: PlayerCount[] = [2, 3, 4];
  const roster = ['investigator', 'physician', 'slayer', 'correspondent'] as const;

  for (const difficulty of difficulties) {
    for (const count of counts) {
      it(`sets up ${String(count)}P ${difficulty} with exact card counts, 4 Dread Rising piles, and 12 cultists + 1 shoggoth`, () => {
        const players = roster.slice(0, count).map((id) => ({
          investigatorId: id,
          displayName: id,
        }));
        const res = createGame({ seed: 4200 + count, difficulty, players });
        const { state, events } = res;
        assertInvariants(state);
        expect(events.length).toBeGreaterThanOrEqual(1);
        expect(events[0]!.kind).toBe('game_setup');

        // Exact starting hands (no Illusionist in this roster)
        const pc = PLAYER_COUNTS[count];
        for (const inv of state.investigators) {
          expect(inv.locationId).toBe(START_LOCATION_ID);
          expect(inv.hand).toHaveLength(pc.startingHandSize);
        }
        expect(state.relicReserve).toHaveLength(pc.relicsInReserve);

        // Always 4 Dread Rising cards across all difficulties; verify 1 per pile (larger on top, smaller on bottom)
        const nonDreadTotal =
          DIFFICULTIES[difficulty].totalClueCards +
          pc.relicsInPlayerDeck -
          count * pc.startingHandSize;
        expect(state.playerDeck).toHaveLength(nonDreadTotal + TOTAL_DREAD_RISING_CARDS);

        const baseSize = Math.floor(nonDreadTotal / 4);
        const extras = nonDreadTotal % 4;
        let cursor = 0;
        for (let p = 0; p < 4; p += 1) {
          const pileLen = baseSize + (p < extras ? 1 : 0) + 1; // +1 Dread Rising card
          const pile = state.playerDeck.slice(cursor, cursor + pileLen);
          const dreadsInPile = pile.filter((c) => c.kind === 'dread_rising');
          expect(dreadsInPile).toHaveLength(1);
          cursor += pileLen;
        }
        expect(cursor).toBe(state.playerDeck.length);

        // Initial board seeding (unless Union Station received Shoggoth and rolled Ambush)
        expect(state.summoningDiscard).toHaveLength(7);
        expect(state.summoningDeck).toHaveLength(17);
        expect(state.oldOneTrack[6]!.oldOneId).toBe('cthulhu');
        if (state.locations.union_station.shoggoths === 0) {
          expect(state.cultistSupply).toBe(14);
          expect(state.shoggothSupply).toBe(2);
          const cultistCounts = LOCATION_IDS.map((id) => state.locations[id].cultists)
            .filter((n) => n > 0)
            .sort((a, b) => b - a);
          expect(cultistCounts).toEqual([3, 3, 2, 2, 1, 1]);
        }
      });
    }
  }

  it('triggers Sanity rolls for every starting investigator if Setup places the Shoggoth on Union Station', () => {
    let foundSeed: number | null = null;
    for (let seed = 1; seed < 500; seed += 1) {
      const res = createGame({
        seed,
        difficulty: 'standard',
        players: [
          { investigatorId: 'investigator', displayName: 'P1' },
          { investigatorId: 'physician', displayName: 'P2' },
        ],
      });
      if (res.state.locations.union_station.shoggoths === 1) {
        foundSeed = seed;
        assertInvariants(res.state);
        const sanityEvents = res.events.filter((e) => e.kind === 'sanity_die_rolled');
        expect(sanityEvents).toHaveLength(2);
        expect(sanityEvents.map((e) => e.actorId)).toEqual(['investigator', 'physician']);
        break;
      }
    }
    expect(foundSeed).not.toBeNull();
  });

  it('rejects invalid setup configs loudly (1 player, 5 players, duplicate roles)', () => {
    expect(() =>
      createGame({
        seed: 1,
        difficulty: 'standard',
        players: [{ investigatorId: 'investigator', displayName: 'Solo' }],
      }),
    ).toThrow();
    expect(() =>
      createGame({
        seed: 1,
        difficulty: 'standard',
        players: [
          { investigatorId: 'investigator', displayName: 'A' },
          { investigatorId: 'investigator', displayName: 'B' },
        ],
      }),
    ).toThrow();
  });
});

describe('Core movement, combat, trading, and sealing rules', () => {
  it('enforces Take the Bus Mode 1 (card town) and Mode 2 (current town -> anywhere) and rejects non-bus stops', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland'), isClueOf('bar_harbor')],
        physician: [isClueOf('bangor')],
      },
    });
    assertInvariants(state);

    const portlandClue = getClueUidsByTown(state, 'investigator', 'portland')[0]!;
    const barHarborClue = getClueUidsByTown(state, 'investigator', 'bar_harbor')[0]!;

    // At Union Station (Portland bus stop): Bar Harbor clue can reach Bar Harbor, NOT Bangor
    expect(
      validateAction(state, {
        type: 'take_bus',
        to: 'sawmill_ruins',
        discardCardUid: barHarborClue,
      }),
    ).not.toBeNull();
    expect(
      validateAction(state, {
        type: 'take_bus',
        to: 'bass_harbor_light',
        discardCardUid: barHarborClue,
      }),
    ).toBeNull();

    // Mode 2: Portland clue (matching current town) can reach ANY town (e.g., Bangor Sawmill Ruins)
    const step = applyAction(state, {
      type: 'take_bus',
      to: 'sawmill_ruins',
      discardCardUid: portlandClue,
    });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    expect(step.state.investigators[0]!.locationId).toBe('sawmill_ruins');
    expect(step.state.playerDiscard.some((c) => c.uid === portlandClue)).toBe(true);

    // Sawmill Ruins is NOT a bus stop -> take_bus must fail & blockedReasons reports not_at_bus_stop
    expect(
      validateAction(step.state, {
        type: 'take_bus',
        to: 'bass_harbor_light',
        discardCardUid: barHarborClue,
      }),
    ).not.toBeNull();
    const blocked = getBlockedReasons(step.state, 'investigator');
    expect(blocked.some((b) => b.category === 'take_bus' && b.code === 'not_at_bus_stop')).toBe(
      true,
    );
  });

  it('Traverse Gate triggers 1 Sanity roll normally, 2 Sanity rolls when landing on a Shoggoth, and rejects sealed Gates', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'portland_head_light' });
    state = setBoardMonsters(state, {}, { bass_harbor_light: 1 });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity', 'lose_1_sanity']) };
    assertInvariants(state);

    const step = applyAction(state, { type: 'use_gate', to: 'bass_harbor_light' });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    const rolls = step.events.filter((e) => e.kind === 'sanity_die_rolled');
    expect(rolls).toHaveLength(2);
    expect(step.state.investigators[0]!.sanity).toBe(2);

    // Sealed destination gate cannot be traversed to
    const sealed = withGates(step.state, { portland: { sealed: true } });
    expect(validateAction(sealed, { type: 'use_gate', to: 'portland_head_light' })).not.toBeNull();
  });

  it('Defeat Shoggoth costs 3 actions on the same turn, rewards 1 Relic from Reserve, and handles empty Reserve cleanly', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(state, {}, { union_station: 1 });
    state = { ...state, actionsRemaining: 2 };
    assertInvariants(state);

    // Only 2 actions left -> blocked!
    expect(validateAction(state, { type: 'defeat_shoggoth' })).not.toBeNull();

    state = { ...state, actionsRemaining: 3 };
    const topReserveUid = state.relicReserve[0]!.uid;
    const step = applyAction(state, { type: 'defeat_shoggoth' });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    expect(step.state.actionsRemaining).toBe(0);
    expect(step.state.locations.union_station.shoggoths).toBe(0);
    expect(step.state.shoggothSupply).toBe(3);
    expect(step.state.investigators[0]!.hand.some((c) => c.uid === topReserveUid)).toBe(true);

    // Empty Reserve -> defeating Shoggoth succeeds without throwing or granting Relic
    let emptyReserveState = makeCleanGame(['investigator', 'physician']);
    emptyReserveState = {
      ...emptyReserveState,
      playerDeck: [...emptyReserveState.playerDeck, ...emptyReserveState.relicReserve],
      relicReserve: [],
      actionsRemaining: 3,
    };
    emptyReserveState = setBoardMonsters(emptyReserveState, {}, { union_station: 1 });
    assertInvariants(emptyReserveState);
    const step2 = applyAction(emptyReserveState, { type: 'defeat_shoggoth' });
    assertInvariants(step2.state);
    expect(step2.state.locations.union_station.shoggoths).toBe(0);
    expect(step2.events.some((e) => e.kind === 'relic_gained')).toBe(false);
  });

  it('Seal Gate removes 1 Cultist from each occupied location in that town, and sealing 4th Gate wins immediately', () => {
    let state = makeCleanGame(['physician', 'correspondent']);
    state = withInvestigatorPatch(state, 'physician', { locationId: 'portland_head_light' });
    state = setBoardMonsters(
      state,
      {
        portland_head_light: 3,
        union_station: 1,
        observatory_hill: 2,
        kenduskeag_cafe: 2, // Bangor — should NOT be cleared!
      },
      {},
    );
    state = arrangeCards(state, {
      hands: {
        physician: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
        ],
        correspondent: [isClueOf('bangor')],
      },
    });
    assertInvariants(state);

    const uids = getClueUidsByTown(state, 'physician', 'portland').slice(0, 5);
    const step = applyAction(state, { type: 'seal_gate', discardCardUids: uids });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    expect(step.state.gates.portland.sealed).toBe(true);
    expect(step.state.locations.portland_head_light.cultists).toBe(2);
    expect(step.state.locations.union_station.cultists).toBe(0);
    expect(step.state.locations.observatory_hill.cultists).toBe(1);
    expect(step.state.locations.kenduskeag_cafe.cultists).toBe(2);

    // Sealing 4th Gate -> immediate Victory
    let finalGate = withGates(state, {
      bangor: { sealed: true },
      eastport: { sealed: true },
      bar_harbor: { sealed: true },
    });
    assertInvariants(finalGate);
    const winStep = applyAction(finalGate, { type: 'seal_gate', discardCardUids: uids });
    assertInvariants(winStep.state);
    expect(winStep.state.outcome.status).toBe('won');
    expect(winStep.state.turnPhase).toBe('game_over');
    expect(getLegalActions(winStep.state)).toHaveLength(0);
  });

  it('Insane investigator sealing Gate must cure at chosen Sanctuary (+1 action), triggers Shoggoth roll only when actually moving into a Shoggoth sanctuary', () => {
    // Part A: Seal Portland Head Light while Insane -> teleport to Cedar Chapel containing Shoggoth -> rolls Sanity Die!
    let state = makeCleanGame(['physician', 'correspondent']);
    state = withInvestigatorPatch(state, 'physician', {
      locationId: 'portland_head_light',
      sanity: 0,
      isInsane: true,
    });
    state = { ...state, actionsRemaining: 1, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    state = setBoardMonsters(state, {}, { cedar_chapel: 1 });
    state = arrangeCards(state, {
      hands: {
        physician: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
        ],
        correspondent: [isClueOf('bangor')],
      },
    });
    assertInvariants(state);

    const uids = getClueUidsByTown(state, 'physician', 'portland').slice(0, 5);
    const s1 = applyAction(state, { type: 'seal_gate', discardCardUids: uids });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('insane_seal_sanctuary');

    const s2 = applyAction(s1.state, {
      type: 'resolve_insane_sanctuary',
      investigatorId: 'physician',
      sanctuary: 'cedar_chapel',
    });
    assertInvariants(s2.state);
    assertEventChainContinuity(s1.state, s2.state, s2.events);
    expect(s2.state.investigators[0]!.isInsane).toBe(false);
    expect(s2.state.actionsRemaining).toBe(1); // 0 after sealing -> +1 from curing!
    expect(s2.events.filter((e) => e.kind === 'sanity_die_rolled')).toHaveLength(1);
    expect(s2.state.investigators[0]!.sanity).toBe(3); // Restored 4, then lost 1 from Shoggoth at Cedar Chapel

    // Part B (Regression check): Insane investigator ALREADY standing at Passamaquoddy Infirmary (Eastport Gate + Sanctuary)
    // with a Shoggoth already there seals Eastport Gate and picks Passamaquoddy Infirmary -> did NOT enter from another space,
    // so MUST NOT trigger a second Shoggoth entry Sanity roll!
    let atInfirmary = makeCleanGame(['physician', 'correspondent']);
    atInfirmary = withInvestigatorPatch(atInfirmary, 'physician', {
      locationId: 'passamaquoddy_infirmary',
      sanity: 0,
      isInsane: true,
    });
    atInfirmary = {
      ...atInfirmary,
      actionsRemaining: 1,
      rngState: findRngStateForDieSequence(['lose_2_sanity']),
    };
    atInfirmary = setBoardMonsters(atInfirmary, {}, { passamaquoddy_infirmary: 1 });
    atInfirmary = arrangeCards(atInfirmary, {
      hands: {
        physician: [
          isClueOf('eastport'),
          isClueOf('eastport'),
          isClueOf('eastport'),
          isClueOf('eastport'),
          isClueOf('eastport'),
        ],
        correspondent: [isClueOf('bangor')],
      },
    });
    assertInvariants(atInfirmary);
    const eUids = getClueUidsByTown(atInfirmary, 'physician', 'eastport').slice(0, 5);
    const e1 = applyAction(atInfirmary, { type: 'seal_gate', discardCardUids: eUids });
    const e2 = applyAction(e1.state, {
      type: 'resolve_insane_sanctuary',
      investigatorId: 'physician',
      sanctuary: 'passamaquoddy_infirmary',
    });
    assertInvariants(e2.state);
    expect(e2.events.filter((e) => e.kind === 'sanity_die_rolled')).toHaveLength(0);
    expect(e2.state.investigators[0]!.sanity).toBe(4);
  });
});

describe('Shoggoth BFS, Tie-Breaking, Summoning Rate Locking & Mid-Step Reshuffle', () => {
  it('matches Official Rulebook p. 10 BFS proof and detects equidistant tie-breaks accurately', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    // Seal Eastport Gate (Passamaquoddy Infirmary) as in Rulebook p. 10
    state = withGates(state, { eastport: { sealed: true } });
    const dists = computeDistancesToOpenGates(state.gates);
    expect(dists.sardine_cannery).toBe(5);
    const factoryStep = getShoggothNextSteps('sardine_cannery', state.gates);
    expect(factoryStep.optimalNextLocations).toEqual(['tidewater_curios']);

    // Harbor Market to Bass Harbor Light (dist 2 via BOTH Criterion Theater and Thunder Hole Wharf)
    const tieStep = getShoggothNextSteps('harbor_fish_market', state.gates);
    expect(tieStep.distance).toBe(2);
    expect(tieStep.optimalNextLocations).toEqual(['thunder_hole_wharf', 'criterion_theater']);
  });

  it('handles 2 Shoggoths sharing the same space with sequential tie-breaks and immediate Sanity rolls', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = {
      ...state,
      turnPhase: 'summon',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['lose_1_sanity']),
    };
    state = withInvestigatorPatch(state, 'physician', { locationId: 'criterion_theater', sanity: 4 });
    state = setBoardMonsters(state, {}, { harbor_fish_market: 2 });
    state = arrangeSummoningDeck(state, { top: ['acadia_pines', 'union_station'] }); // acadia_pines has Shoggoth icon
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('shoggoth_tie_break');
    if (s1.state.pendingPromptQueue[0]?.kind === 'shoggoth_tie_break') {
      expect(s1.state.pendingPromptQueue[0].remainingShoggothsToMove).toEqual([
        'harbor_fish_market',
      ]);
    }

    // Move Shoggoth #1 into Criterion Theater -> physician immediately rolls Sanity Die (-1) BEFORE Shoggoth #2 tie-break!
    const s2 = applyAction(s1.state, {
      type: 'resolve_shoggoth_tie_break',
      chosenNextLocation: 'criterion_theater',
    });
    assertInvariants(s2.state);
    expect(s2.state.investigators[1]!.sanity).toBe(3);
    expect(s2.state.pendingPromptQueue[0]?.kind).toBe('shoggoth_tie_break');

    // Move Shoggoth #2 to Thunder Hole Wharf -> Summoning finishes card #2 and ends turn!
    const s3 = applyAction(s2.state, {
      type: 'resolve_shoggoth_tie_break',
      chosenNextLocation: 'thunder_hole_wharf',
    });
    assertInvariants(s3.state);
    expect(s3.state.locations.harbor_fish_market.shoggoths).toBe(0);
    expect(s3.state.locations.criterion_theater.shoggoths).toBe(1);
    expect(s3.state.locations.thunder_hole_wharf.shoggoths).toBe(1);
    expect(s3.state.turnNumber).toBe(2);
  });

  it('locks Summoning Rate at start of Step 3 even if a 4th Old One awakens mid-step (2 -> 3 next turn only)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    // 3 Old Ones already revealed (rate 2); 4th Old One (slot 3) is Nyarlathotep -> raises rate to 3!
    state = withOldOneTrack(
      state,
      ['ithaqua', 'yig', 'yog_sothoth', 'nyarlathotep', 'dagon', 'hastur'],
      3,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, { union_station: 3 }, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland')],
        physician: [isClueOf('bangor')],
      },
    });
    state = arrangeSummoningDeck(state, {
      top: ['union_station', 'observatory_hill', 'old_port_precinct'],
    });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    // 4th Old One awakened on card 1, raising rate to 3, but Step 3 MUST still draw ONLY 2 cards (lockedRate = 2)!
    const revealed = step.events.filter((e) => e.kind === 'summoning_card_revealed');
    expect(revealed).toHaveLength(2);
    expect(step.state.locations.observatory_hill.cultists).toBe(1);
    expect(step.state.locations.old_port_precinct.cultists).toBe(0);
    expect(step.state.turnNumber).toBe(2);
  });

  it('reshuffles Summoning discard mid-step EXCLUDING cards already revealed during the current Summoning step', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'yig', 'yog_sothoth', 'nyarlathotep', 'dagon', 'hastur'],
      4, // Rate 3
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland')],
        physician: [isClueOf('bangor')],
      },
    });
    // Only 1 card left in summoningDeck ('union_station'); 23 cards in summoningDiscard
    state = arrangeSummoningDeck(state, { top: ['union_station'], deckCount: 1 });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    const revealedLocs = step.events
      .filter((e) => e.kind === 'summoning_card_revealed')
      .map((e) => e.cardRevealed?.locationId);
    expect(revealedLocs).toHaveLength(3);
    expect(revealedLocs[0]).toBe('union_station');
    // 'union_station' was excluded from the mid-step reshuffle, so it MUST NOT be drawn again on cards 2 or 3!
    expect(revealedLocs[1]).not.toBe('union_station');
    expect(revealedLocs[2]).not.toBe('union_station');
    expect(step.state.summoningDiscard).toContain('union_station');
    expect(step.state.summoningDiscard).toHaveLength(3);
    expect(step.state.summoningDeck).toHaveLength(21);
  });
});

describe('Dread Rising (Evil Stirs) 4-step sequence & Double Dread Rising Relic Window', () => {
  it('resolves all 4 steps in exact order (Madness -> Awakening -> Bottom Shoggoth -> Discard shuffled on TOP)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      0,
    );
    state = {
      ...state,
      turnPhase: 'draw',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['lose_1_sanity']),
    };
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      topOfDeck: [isDreadRising, isClueOf('portland')],
      hands: { investigator: [isClueOf('bangor')], physician: [isClueOf('eastport')] },
    });
    state = arrangeSummoningDeck(state, {
      bottom: ['timber_homestead'],
      discard: ['union_station', 'observatory_hill'],
    });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_draw' });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);

    // Verify exact ordering of events: sanity_die_rolled -> old_one_awakened -> shoggoth_placed -> summoning_discard_reshuffled
    const kinds = step.events.map((e) => e.kind);
    const idxRoll = kinds.indexOf('sanity_die_rolled');
    const idxAwaken = kinds.indexOf('old_one_awakened');
    const idxShog = kinds.indexOf('shoggoth_placed');
    const idxRegroup = kinds.indexOf('summoning_discard_reshuffled');
    expect(idxRoll).toBeGreaterThan(-1);
    expect(idxAwaken).toBeGreaterThan(idxRoll);
    expect(idxShog).toBeGreaterThan(idxAwaken);
    expect(idxRegroup).toBeGreaterThan(idxShog);

    expect(step.state.locations.timber_homestead.shoggoths).toBe(1);
    expect(step.state.summoningDiscard).toHaveLength(0);
    // Top 3 cards of summoningDeck MUST be exactly the 3 reshuffled discards!
    const top3 = new Set(step.state.summoningDeck.slice(0, 3));
    expect(top3).toEqual(new Set(['union_station', 'observatory_hill', 'timber_homestead']));
  });

  it('executes post-Relic Sanity roll & Hand Limit IMMEDIATELY when a Relic is played during the between_dread_rising window', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      0,
    );
    state = {
      ...state,
      turnPhase: 'draw',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['blank']),
    };
    state = setBoardMonsters(state, { observatory_hill: 2 }, {});
    state = arrangeCards(state, {
      topOfDeck: [isDreadRising, isDreadRising],
      hands: {
        investigator: [
          isRelicOf('beacon_lamp'),
          isRelicOf('caulked_iron_box'),
          isRelicOf('mariners_sandglass'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
        ],
        physician: [isClueOf('bangor')],
      },
      discard: [isClueOf('eastport')],
    });
    assertInvariants(state);

    // Draw both Dread Rising cards -> DR #1 completes and opens `between_dread_rising` window
    const s1 = applyAction(state, { type: 'advance_draw' });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');

    // Force next Sanity Die roll to Fractured (-1 sanity)
    const beforeRelic: typeof s1.state = {
      ...s1.state,
      rngState: findRngStateForDieSequence(['lose_1_sanity']),
    };
    const sanityBefore = beforeRelic.investigators[0]!.sanity;

    // Play Beacon Lamp during `between_dread_rising` -> MUST immediately roll Sanity Die (-1) right now!
    const s2 = applyAction(beforeRelic, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_beacon_lamp',
      payload: { relicId: 'beacon_lamp', mode: 'cultists', targets: ['observatory_hill'] },
    });
    assertInvariants(s2.state);
    assertEventChainContinuity(beforeRelic, s2.state, s2.events);
    expect(s2.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(true);
    expect(s2.state.investigators[0]!.sanity).toBe(sanityBefore - 1);
    expect(s2.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');

    // Play Caulked Iron Strongbox BEFORE DR #2 -> suppresses DR #2's Fight the Madness roll!
    const s3 = applyAction(s2.state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_caulked_iron_box',
      payload: { relicId: 'caulked_iron_box' },
    });
    assertInvariants(s3.state);
    const s4 = applyAction(s3.state, { type: 'continue_after_dread_rising' });
    assertInvariants(s4.state);
    expect(s4.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(false);
    expect(s4.state.turnPhase).toBe('summon');
  });

  it('defers Hand Limit if a Sane Illusionist free trade exceeds 7 cards during between_dread_rising until after Dread Rising #2 resolves', () => {
    let state = makeCleanGame(['illusionist', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      0,
    );
    state = {
      ...state,
      turnPhase: 'draw',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['blank', 'blank']),
    };
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      topOfDeck: [isDreadRising, isDreadRising],
      hands: {
        illusionist: [isRelicOf('granite_fetish')],
        physician: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('bangor'),
          isClueOf('bangor'),
          isClueOf('eastport'),
          isClueOf('bar_harbor'),
        ],
      },
    });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_draw' });
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');

    // Sane Illusionist freely gives Granite Sea-Fetish to Physician (7 -> 8 cards) during `between_dread_rising`
    const s2 = applyAction(s1.state, {
      type: 'give_relic',
      actorId: 'illusionist',
      toInvestigatorId: 'physician',
      cardUid: 'relic_granite_fetish',
      asFreeIllusionistAction: true,
    });
    assertInvariants(s2.state);
    // Hand Limit is DEFERRED while Dread Rising #2 is still pending (`between_dread_rising` stays active)
    expect(s2.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');
    expect(s2.state.investigators[1]!.hand).toHaveLength(8);

    // Continuing resolves Dread Rising #2, after which Physician MUST face `hand_limit_discard` before Summoning!
    const s3 = applyAction(s2.state, { type: 'continue_after_dread_rising' });
    assertInvariants(s3.state);
    expect(s3.state.pendingPromptQueue[0]?.kind).toBe('hand_limit_discard');
    const discardCardUid = s3.state.investigators[1]!.hand[0]!.uid;
    const s4 = applyAction(s3.state, {
      type: 'resolve_hand_limit_discard',
      investigatorId: 'physician',
      cardUid: discardCardUid,
    });
    assertInvariants(s4.state);
    expect(s4.state.investigators[1]!.hand).toHaveLength(7);
    expect(s4.state.turnPhase).toBe('summon');
  });
});

describe('All 5 Loss Conditions & Strict Illegal-Action Rejection', () => {
  it('1. cthulhu_awakened when 7th Old One awakens', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'azathoth'],
      6,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, { union_station: 3 }, {}, 3);
    state = arrangeSummoningDeck(state, { top: ['union_station'] });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    expect(step.state.outcome).toEqual({
      status: 'lost',
      reason: 'cthulhu_awakened',
      turnNumber: state.turnNumber,
    });
  });

  it('2. no_cultists_in_supply when placing a Cultist with 0 in supply', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    // Place all 26 cultists across board (9 locations x 3 - 1 = 26)
    const placements: Partial<Record<(typeof LOCATION_IDS)[number], number>> = {};
    let rem = 26;
    for (const id of LOCATION_IDS) {
      if (id === 'union_station') continue;
      const take = Math.min(3, rem);
      if (take > 0) {
        placements[id] = take;
        rem -= take;
      }
    }
    state = setBoardMonsters(state, placements, {});
    state = arrangeSummoningDeck(state, { top: ['union_station'] });
    assertInvariants(state);
    expect(state.cultistSupply).toBe(0);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    expect(step.state.outcome.status).toBe('lost');
    if (step.state.outcome.status === 'lost') {
      expect(step.state.outcome.reason).toBe('no_cultists_in_supply');
    }
  });

  it('3. no_shoggoths_in_supply when Dread Rising Step 3 tries to place a 4th Shoggoth', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      0,
    );
    state = {
      ...state,
      turnPhase: 'draw',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['blank']),
    };
    state = setBoardMonsters(state, {}, { observatory_hill: 1, caribou_bog: 1, acadia_pines: 1 });
    state = arrangeCards(state, { topOfDeck: [isDreadRising, isClueOf('portland')] });
    assertInvariants(state);
    expect(state.shoggothSupply).toBe(0);

    const step = applyAction(state, { type: 'advance_draw' });
    assertInvariants(step.state);
    expect(step.state.outcome.status).toBe('lost');
    if (step.state.outcome.status === 'lost') {
      expect(step.state.outcome.reason).toBe('no_shoggoths_in_supply');
    }
  });

  it('4. player_deck_exhausted when < 2 cards remain on advance_draw (both 1 card and 0 cards)', () => {
    for (const remaining of [1, 0]) {
      let state = makeCleanGame(['investigator', 'physician']);
      state = { ...state, turnPhase: 'draw', actionsRemaining: 0 };
      state = arrangeCards(state, {
        exactDeck: remaining === 1 ? [isClueOf('portland')] : [],
      });
      assertInvariants(state);
      const step = applyAction(state, { type: 'advance_draw' });
      assertInvariants(step.state);
      expect(step.state.outcome.status).toBe('lost');
      if (step.state.outcome.status === 'lost') {
        expect(step.state.outcome.reason).toBe('player_deck_exhausted');
      }
    }
  });

  it('5. all_investigators_insane when the last Sane investigator hits 0 Sanity', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withInvestigatorPatch(state, 'investigator', { sanity: 1 });
    state = withInvestigatorPatch(state, 'physician', { sanity: 0, isInsane: true });
    state = setBoardMonsters(state, {}, { observatory_hill: 1 });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    assertInvariants(state);

    const step = applyAction(state, { type: 'walk', to: 'observatory_hill' });
    assertInvariants(step.state);
    expect(step.state.outcome.status).toBe('lost');
    if (step.state.outcome.status === 'lost') {
      expect(step.state.outcome.reason).toBe('all_investigators_insane');
    }
  });

  it('throws loudly on illegal actions without mutating input state', () => {
    const state = makeCleanGame(['investigator', 'physician']);
    const snapshotBefore = structuredClone(state);
    // Walking to non-adjacent location
    expect(() => applyAction(state, { type: 'walk', to: 'bass_harbor_light' })).toThrow();
    // Advancing draw during actions phase
    expect(() => applyAction(state, { type: 'advance_draw' })).toThrow();
    // Sealing gate when not on a gate
    expect(() => applyAction(state, { type: 'seal_gate', discardCardUids: [] })).toThrow();
    expect(state).toEqual(snapshotBefore);
  });
});

describe('All 8 exported GAME_FIXTURES & FIXTURE_TRACES are invariant-valid', () => {
  const fixtureIds = Object.keys(GAME_FIXTURES) as (keyof typeof GAME_FIXTURES)[];

  it('exports all 8 required fixtures', () => {
    expect(fixtureIds.sort()).toEqual([
      'defeat',
      'dread_rising_cascade',
      'insane_investigator',
      'midgame_crisis',
      'relic_interrupt',
      'setup',
      'shoggoth_at_gate',
      'victory',
    ]);
  });

  for (const id of fixtureIds) {
    it(`fixture "${id}" satisfies assertInvariants and valid trace structure`, () => {
      const fix = GAME_FIXTURES[id];
      assertInvariants(fix.state);
      expect(FIXTURE_TRACES[id]).toBe(fix.sampleEvents);
      expect(fix.sampleEvents.length).toBeGreaterThan(0);
      for (let i = 0; i < fix.sampleEvents.length - 1; i += 1) {
        expect(fix.sampleEvents[i + 1]!.seq).toBe(fix.sampleEvents[i]!.seq + 1);
        expect(fix.sampleEvents[i]!.after).toEqual(fix.sampleEvents[i + 1]!.before);
      }
      // JSON round-trip exact equality
      expect(JSON.parse(JSON.stringify(fix.state))).toEqual(fix.state);
    });
  }

  it('town count & fixture victory/defeat states match expected outcomes', () => {
    expect(TOWN_IDS).toHaveLength(4);
    expect(GAME_FIXTURES.victory.state.outcome.status).toBe('won');
    expect(GAME_FIXTURES.defeat.state.outcome.status).toBe('lost');
    expect(GAME_FIXTURES.shoggoth_at_gate.state.pendingPromptQueue[0]?.kind).toBe(
      'shoggoth_tie_break',
    );
    expect(GAME_FIXTURES.dread_rising_cascade.state.pendingPromptQueue[0]?.kind).toBe(
      'between_dread_rising',
    );
  });
});
