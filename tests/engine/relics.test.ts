/**
 * Exhaustive unit tests for ALL 12 Maine Relic cards, timing rules,
 * Sanity roll exemptions, and Caulked Iron Strongbox exact turn-expiry semantics.
 */

import { describe, expect, it } from 'vitest';
import { applyAction, assertInvariants, validateAction } from '../../src/engine';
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

describe('All 12 Maine Relic Cards', () => {
  it("1. Keeper's Beacon Lamp (beacon_lamp): removes up to 4 Cultists across locations OR 1 Shoggoth (NO Relic reward!) + Sanity roll", () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(
      state,
      { union_station: 2, observatory_hill: 2 },
      { old_port_precinct: 1 },
    );
    state = arrangeCards(state, {
      hands: {
        investigator: [isRelicOf('beacon_lamp')],
        physician: [isClueOf('bangor')],
      },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    assertInvariants(state);

    // Mode A: remove 4 Cultists across 2 locations -> triggers post-Relic Sanity roll (-1)
    const sCult = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_beacon_lamp',
      payload: {
        relicId: 'beacon_lamp',
        mode: 'cultists',
        targets: ['union_station', 'union_station', 'observatory_hill', 'observatory_hill'],
      },
    });
    assertInvariants(sCult.state);
    expect(sCult.state.locations.union_station.cultists).toBe(0);
    expect(sCult.state.locations.observatory_hill.cultists).toBe(0);
    expect(sCult.state.removedRelics).toContain('beacon_lamp');
    expect(sCult.state.investigators[0]!.sanity).toBe(3);

    // Mode B: remove 1 Shoggoth -> NO Relic gained from Reserve!
    const reserveBefore = state.relicReserve.length;
    const sShog = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_beacon_lamp',
      payload: { relicId: 'beacon_lamp', mode: 'shoggoth', targetLocation: 'old_port_precinct' },
    });
    assertInvariants(sShog.state);
    expect(sShog.state.locations.old_port_precinct.shoggoths).toBe(0);
    expect(sShog.state.relicReserve).toHaveLength(reserveBefore);
    expect(sShog.events.some((e) => e.kind === 'relic_gained')).toBe(false);
  });

  it('2. Scrimshaw Idol (scrimshaw_idol): +3 actions during Actions phase, rejected outside Actions phase (except Insane Illusionist forced prompt)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('scrimshaw_idol')], physician: [isClueOf('bangor')] },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_scrimshaw_idol',
      payload: { relicId: 'scrimshaw_idol' },
    });
    assertInvariants(s1.state);
    expect(s1.state.actionsRemaining).toBe(7);

    // Outside Actions phase (draw) -> strictly rejected!
    const drawState = { ...state, turnPhase: 'draw' as const, actionsRemaining: 0 };
    expect(
      validateAction(drawState, {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_scrimshaw_idol',
        payload: { relicId: 'scrimshaw_idol' },
      }),
    ).not.toBeNull();
  });

  it('3. Granite Sea-Fetish (granite_fetish): skips entire next Summoning step (0 cards drawn)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = {
      ...state,
      turnPhase: 'summon',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['blank']),
    };
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('granite_fetish')], physician: [isClueOf('bangor')] },
    });
    assertInvariants(state);

    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_granite_fetish',
      payload: { relicId: 'granite_fetish' },
    });
    expect(s1.state.activeRelicEffects.skipNextSummoningStep).toBe(true);

    const summonDeckBefore = s1.state.summoningDeck;
    const s2 = applyAction(s1.state, { type: 'advance_summon' });
    assertInvariants(s2.state);
    expect(s2.state.summoningDeck).toEqual(summonDeckBefore);
    expect(s2.state.activeRelicEffects.skipNextSummoningStep).toBe(false);
    expect(s2.events.some((e) => e.kind === 'summoning_step_skipped')).toBe(true);
    expect(s2.state.turnNumber).toBe(2);
  });

  it('4. Bowdoin Folio (bowdoin_folio): reorders top 4 Player Deck cards, handles <4 & 0 cards, and defers post-Relic Sanity roll until after reorder (including during between_dread_rising)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('bowdoin_folio')], physician: [isClueOf('bangor')] },
      topOfDeck: [
        isClueOf('portland'),
        isClueOf('bangor'),
        isClueOf('eastport'),
        isClueOf('bar_harbor'),
      ],
    });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    assertInvariants(state);

    const top4Before = state.playerDeck.slice(0, 4).map((c) => c.uid);
    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_bowdoin_folio',
      payload: { relicId: 'bowdoin_folio' },
    });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('bowdoin_folio_order');
    // Sanity roll has NOT fired yet!
    expect(s1.state.investigators[0]!.sanity).toBe(4);

    const reversed = [...top4Before].reverse();
    const s2 = applyAction(s1.state, {
      type: 'resolve_folio_order',
      orderedCardUids: reversed,
    });
    assertInvariants(s2.state);
    assertEventChainContinuity(s1.state, s2.state, s2.events);
    expect(s2.state.playerDeck.slice(0, 4).map((c) => c.uid)).toEqual(reversed);
    // Post-Relic Sanity roll fired AFTER reorder!
    expect(s2.state.investigators[0]!.sanity).toBe(3);

    // Edge case: 0 cards left in Player Deck -> legal no-op, skips prompt, still triggers post-Relic Sanity roll!
    let emptyDeck = arrangeCards(state, {
      hands: { investigator: [isRelicOf('bowdoin_folio')], physician: [isClueOf('bangor')] },
      exactDeck: [],
    });
    emptyDeck = { ...emptyDeck, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    assertInvariants(emptyDeck);
    const sEmpty = applyAction(emptyDeck, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_bowdoin_folio',
      payload: { relicId: 'bowdoin_folio' },
    });
    assertInvariants(sEmpty.state);
    expect(sEmpty.state.pendingPromptQueue).toHaveLength(0);
    expect(sEmpty.state.investigators[0]!.sanity).toBe(3);

    // Edge case: Bowdoin Folio played DURING `between_dread_rising` -> reorder MUST trigger Sanity roll IMMEDIATELY before DR #2!
    let drState = makeCleanGame(['investigator', 'physician']);
    drState = withOldOneTrack(
      drState,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      0,
    );
    drState = {
      ...drState,
      turnPhase: 'draw',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['blank']),
    };
    drState = setBoardMonsters(drState, {}, {});
    drState = arrangeCards(drState, {
      topOfDeck: [isDreadRising, isDreadRising, isClueOf('portland'), isClueOf('bangor')],
      hands: { investigator: [isRelicOf('bowdoin_folio')], physician: [isClueOf('eastport')] },
    });
    const dr1 = applyAction(drState, { type: 'advance_draw' });
    expect(dr1.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');
    const dr2 = applyAction(
      { ...dr1.state, rngState: findRngStateForDieSequence(['lose_1_sanity']) },
      {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_bowdoin_folio',
        payload: { relicId: 'bowdoin_folio' },
      },
    );
    expect(dr2.state.pendingPromptQueue[0]?.kind).toBe('bowdoin_folio_order');
    const peekedUids =
      dr2.state.pendingPromptQueue[0]?.kind === 'bowdoin_folio_order'
        ? dr2.state.pendingPromptQueue[0].peekedCards.map((c) => c.uid)
        : [];
    const dr3 = applyAction(dr2.state, {
      type: 'resolve_folio_order',
      orderedCardUids: [...peekedUids].reverse(),
    });
    assertInvariants(dr3.state);
    expect(dr3.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(true);
    expect(dr3.state.investigators[0]!.sanity).toBe(3);
    expect(dr3.state.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');
  });

  it('5. Granite Ward Stone (granite_ward_stone): wards a sealed Gate, blocks Cultist & Shoggoth placements, allows existing Shoggoth movement through town', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withGates(state, { eastport: { sealed: true } });
    state = setBoardMonsters(state, {}, { sardine_cannery: 1 });
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('granite_ward_stone')], physician: [isClueOf('bangor')] },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    // Unsealed Portland rejected
    expect(
      validateAction(state, {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_granite_ward_stone',
        payload: { relicId: 'granite_ward_stone', town: 'portland' },
      }),
    ).not.toBeNull();

    // Sealed Eastport warded!
    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_granite_ward_stone',
      payload: { relicId: 'granite_ward_stone', town: 'eastport' },
    });
    assertInvariants(s1.state);
    expect(s1.state.gates.eastport.warded).toBe(true);

    // Summoning card `tidal_wharves` (Eastport + Shoggoth-move icon):
    // 1) Ward BLOCKS placing the Cultist on tidal_wharves
    // 2) Existing Shoggoth at sardine_cannery STILL moves through Warded Eastport to tidewater_curios!
    let summonState: typeof s1.state = { ...s1.state, turnPhase: 'summon', actionsRemaining: 0 };
    summonState = arrangeSummoningDeck(summonState, {
      top: ['tidal_wharves', 'quoddy_shipyard'],
    });
    const s2 = applyAction(summonState, { type: 'advance_summon' });
    assertInvariants(s2.state);
    expect(s2.state.locations.tidal_wharves.cultists).toBe(0);
    expect(s2.state.locations.quoddy_shipyard.cultists).toBe(0);
    expect(s2.events.filter((e) => e.kind === 'ward_blocked_spawn')).toHaveLength(2);
    expect(s2.state.locations.sardine_cannery.shoggoths).toBe(0);
    expect(s2.state.locations.tidewater_curios.shoggoths).toBe(1);
  });

  it("6. Mariner's Sandglass (mariners_sandglass): non-active player plays it -> Clue goes to ACTIVE player & triggers Hand Limit on active player", () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = arrangeCards(state, {
      hands: {
        investigator: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('bangor'),
          isClueOf('bangor'),
          isClueOf('eastport'),
          isClueOf('eastport'),
          isClueOf('bar_harbor'),
        ], // 7 cards!
        physician: [isRelicOf('mariners_sandglass')],
      },
      discard: [isClueOf('bar_harbor')],
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    const discardClueUid = state.playerDiscard[0]!.uid;
    // Physician (non-active) plays Mariner's Sandglass -> Active Investigator gets Clue (7 -> 8) -> Hand Limit prompt!
    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'physician',
      cardUid: 'relic_mariners_sandglass',
      payload: { relicId: 'mariners_sandglass', cardUid: discardClueUid },
    });
    assertInvariants(s1.state);
    expect(s1.state.investigators[0]!.hand).toHaveLength(8);
    expect(s1.state.pendingPromptQueue[0]).toEqual({
      kind: 'hand_limit_discard',
      investigatorId: 'investigator',
      mustReduceTo: 7,
    });
  });

  it('7 & 8. Abyssal Fresnel Lens (fresnel_lens) & Sigil of Leng (sigil_of_leng): reject Instant Old Ones, stack Lens with Detective (4 -> 3 Clues)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['dagon', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'azathoth'],
      1, // Only Instant Dagon revealed!
    );
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'portland_head_light' });
    state = arrangeCards(state, {
      hands: {
        investigator: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isRelicOf('fresnel_lens'),
          isRelicOf('sigil_of_leng'),
        ],
        physician: [isClueOf('bangor')],
      },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    // Sigil of Leng CANNOT target Instant Old One Dagon!
    expect(
      validateAction(state, {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_sigil_of_leng',
        payload: { relicId: 'sigil_of_leng', targetOldOneId: 'dagon' },
      }),
    ).not.toBeNull();

    // Detective + Fresnel Lens seals Gate with 3 Clues!
    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_fresnel_lens',
      payload: { relicId: 'fresnel_lens' },
    });
    const uids = getClueUidsByTown(s1.state, 'investigator', 'portland');
    expect(uids).toHaveLength(3);
    const s2 = applyAction(s1.state, { type: 'seal_gate', discardCardUids: uids });
    assertInvariants(s2.state);
    expect(s2.state.gates.portland.sealed).toBe(true);
  });

  it('9. Silver Lighthouse Key (silver_harbor_key): teleports active player to any location, fires Shoggoth arrival roll BEFORE post-Relic roll', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(state, {}, { bass_harbor_light: 1 });
    state = arrangeCards(state, {
      hands: { investigator: [isClueOf('portland')], physician: [isRelicOf('silver_harbor_key')] },
    });
    // Roll 1 (Shoggoth arrival for active investigator) = lose_1_sanity; Roll 2 (post-Relic for physician) = lose_2_sanity
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity', 'lose_2_sanity']) };
    assertInvariants(state);

    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'physician',
      cardUid: 'relic_silver_harbor_key',
      payload: { relicId: 'silver_harbor_key', to: 'bass_harbor_light' },
    });
    assertInvariants(s1.state);
    assertEventChainContinuity(state, s1.state, s1.events);
    expect(s1.state.investigators[0]!.locationId).toBe('bass_harbor_light');
    expect(s1.state.investigators[0]!.sanity).toBe(3); // Active investigator lost 1 from Shoggoth
    expect(s1.state.investigators[1]!.sanity).toBe(2); // Physician lost 2 from Relic play
  });

  it('10. Chime of the Fog Bell (fog_bell_chime): NO Sanity roll, cures Insanity in-place without Sanctuary move, grants +1 action ONLY during Actions phase (even at 0 actions)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withInvestigatorPatch(state, 'investigator', {
      locationId: 'timber_homestead',
      sanity: 0,
      isInsane: true,
    });
    state = withInvestigatorPatch(state, 'physician', { sanity: 2 });
    state = { ...state, actionsRemaining: 0, rngState: findRngStateForDieSequence(['lose_2_sanity']) };
    state = arrangeCards(state, {
      hands: { investigator: [isClueOf('portland')], physician: [isRelicOf('fog_bell_chime')] },
    });
    assertInvariants(state);

    // Mode all_plus_one during Actions at 0 actions remaining -> cures investigator (sanity 1, stays at timber_homestead, +1 action!), heals physician (2->3), ZERO Sanity roll!
    const sAll = applyAction(state, {
      type: 'play_relic',
      actorId: 'physician',
      cardUid: 'relic_fog_bell_chime',
      payload: { relicId: 'fog_bell_chime', mode: 'all_plus_one' },
    });
    assertInvariants(sAll.state);
    expect(sAll.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(false);
    expect(sAll.state.investigators[0]!.isInsane).toBe(false);
    expect(sAll.state.investigators[0]!.sanity).toBe(1);
    expect(sAll.state.investigators[0]!.locationId).toBe('timber_homestead'); // No Sanctuary teleport!
    expect(sAll.state.actionsRemaining).toBe(1); // +1 action granted even from 0!
    expect(sAll.state.investigators[1]!.sanity).toBe(3);

    // Mode one_full during Draw phase -> cures investigator to 4 sanity, NO extra actions granted!
    const drawState = { ...state, turnPhase: 'draw' as const, actionsRemaining: 0 };
    const sDraw = applyAction(drawState, {
      type: 'play_relic',
      actorId: 'physician',
      cardUid: 'relic_fog_bell_chime',
      payload: {
        relicId: 'fog_bell_chime',
        mode: 'one_full',
        targetInvestigatorId: 'investigator',
      },
    });
    assertInvariants(sDraw.state);
    expect(sDraw.state.investigators[0]!.sanity).toBe(4);
    expect(sDraw.state.actionsRemaining).toBe(0);
  });

  it('11. Caulked Iron Strongbox (caulked_iron_box): NO Sanity roll, suppresses ALL rolls, expires at exact end of owner NEXT turn (both own-turn & other-turn play)', () => {
    // Case A: P0 plays Strongbox on P0's OWN turn (Turn 1) -> stays active through Turn 1 (P0), Turn 2 (P1), Turn 3 (P0), expires at end of Turn 3!
    let state = makeCleanGame(['investigator', 'physician']);
    state = setBoardMonsters(state, {}, { observatory_hill: 1 });
    state = arrangeCards(state, {
      topOfDeck: [
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('bangor'),
        isClueOf('bangor'),
        isClueOf('eastport'),
        isClueOf('eastport'),
      ],
      hands: { investigator: [isRelicOf('caulked_iron_box')], physician: [isClueOf('bar_harbor')] },
    });
    state = arrangeSummoningDeck(state, {
      top: [
        'union_station',
        'old_port_precinct',
        'munjoy_wharf',
        'kenduskeag_cafe',
        'cedar_chapel',
        'timber_homestead',
      ],
    });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_2_sanity']) };
    assertInvariants(state);

    let cur = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_caulked_iron_box',
      payload: { relicId: 'caulked_iron_box' },
    }).state;
    expect(cur.activeRelicEffects.strongboxImmunity).not.toBeNull();

    // Turn 1: Walk onto Shoggoth -> suppressed!
    const w1 = applyAction(cur, { type: 'walk', to: 'observatory_hill' });
    expect(w1.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(false);
    cur = w1.state;

    // End Turn 1 (P0) -> STILL active!
    cur = applyAction(cur, { type: 'end_actions' }).state;
    cur = applyAction(cur, { type: 'advance_draw' }).state;
    cur = applyAction(cur, { type: 'advance_summon' }).state;
    expect(cur.turnNumber).toBe(2);
    expect(cur.activeRelicEffects.strongboxImmunity).not.toBeNull();

    // End Turn 2 (P1) -> STILL active!
    cur = applyAction(cur, { type: 'end_actions' }).state;
    cur = applyAction(cur, { type: 'advance_draw' }).state;
    cur = applyAction(cur, { type: 'advance_summon' }).state;
    expect(cur.turnNumber).toBe(3);
    expect(cur.activeRelicEffects.strongboxImmunity).not.toBeNull();

    // End Turn 3 (P0's NEXT turn!) -> EXPIRES to null!
    cur = applyAction(cur, { type: 'end_actions' }).state;
    cur = applyAction(cur, { type: 'advance_draw' }).state;
    cur = applyAction(cur, { type: 'advance_summon' }).state;
    assertInvariants(cur);
    expect(cur.turnNumber).toBe(4);
    expect(cur.activeRelicEffects.strongboxImmunity).toBeNull();

    // Case B: P1 plays Strongbox on P0's turn (Turn 1) -> stays active through Turn 1 (P0) & Turn 2 (P1), expires at end of Turn 2!
    let otherState = arrangeCards(state, {
      topOfDeck: [
        isClueOf('portland'),
        isClueOf('portland'),
        isClueOf('bangor'),
        isClueOf('bangor'),
      ],
      hands: { investigator: [isClueOf('bar_harbor')], physician: [isRelicOf('caulked_iron_box')] },
    });
    let curB = applyAction(otherState, {
      type: 'play_relic',
      actorId: 'physician',
      cardUid: 'relic_caulked_iron_box',
      payload: { relicId: 'caulked_iron_box' },
    }).state;
    // End Turn 1 (P0) -> STILL active!
    curB = applyAction(curB, { type: 'end_actions' }).state;
    curB = applyAction(curB, { type: 'advance_draw' }).state;
    curB = applyAction(curB, { type: 'advance_summon' }).state;
    expect(curB.turnNumber).toBe(2);
    expect(curB.activeRelicEffects.strongboxImmunity).not.toBeNull();
    // End Turn 2 (P1's next turn!) -> EXPIRES to null!
    curB = applyAction(curB, { type: 'end_actions' }).state;
    curB = applyAction(curB, { type: 'advance_draw' }).state;
    curB = applyAction(curB, { type: 'advance_summon' }).state;
    assertInvariants(curB);
    expect(curB.turnNumber).toBe(3);
    expect(curB.activeRelicEffects.strongboxImmunity).toBeNull();
  });

  it('12. Binnacle Mirror (binnacle_mirror): swaps 1 Clue with ANY investigator anywhere on the board regardless of town or location', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'union_station' });
    state = withInvestigatorPatch(state, 'physician', { locationId: 'bass_harbor_light' });
    state = arrangeCards(state, {
      hands: {
        investigator: [isRelicOf('binnacle_mirror'), isClueOf('eastport')],
        physician: [isClueOf('bangor')],
      },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    const myUid = getClueUidsByTown(state, 'investigator', 'eastport')[0]!;
    const theirUid = getClueUidsByTown(state, 'physician', 'bangor')[0]!;
    const s1 = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_binnacle_mirror',
      payload: {
        relicId: 'binnacle_mirror',
        myClueUid: myUid,
        otherInvestigatorId: 'physician',
        theirClueUid: theirUid,
      },
    });
    assertInvariants(s1.state);
    expect(s1.state.investigators[0]!.hand.some((c) => c.uid === theirUid)).toBe(true);
    expect(s1.state.investigators[1]!.hand.some((c) => c.uid === myUid)).toBe(true);
  });

  it('13. Regression: 120 free Illusionist Relic ping-pong trades inside between_dread_rising keep continuationStack deduplicated and bounded (<= 5)', () => {
    let state = makeCleanGame(['illusionist', 'physician']);
    state = withInvestigatorPatch(state, 'illusionist', { locationId: 'union_station' });
    state = withInvestigatorPatch(state, 'physician', { locationId: 'union_station' });
    state = arrangeCards(state, {
      topOfDeck: [(c) => c.kind === 'dread_rising', (c) => c.kind === 'dread_rising'],
      hands: {
        illusionist: [isRelicOf('granite_fetish')],
        physician: [isClueOf('portland')],
      },
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank', 'blank']) };
    assertInvariants(state);

    let cur = applyAction(state, { type: 'end_actions' }).state;
    cur = applyAction(cur, { type: 'advance_draw' }).state;
    expect(cur.pendingPromptQueue[0]?.kind).toBe('between_dread_rising');

    for (let step = 0; step < 120; step += 1) {
      const illHasRelic = cur.investigators[0]!.hand.some((c) => c.uid === 'relic_granite_fetish');
      cur = applyAction(
        cur,
        illHasRelic
          ? {
              type: 'give_relic',
              actorId: 'illusionist',
              toInvestigatorId: 'physician',
              cardUid: 'relic_granite_fetish',
              asFreeIllusionistAction: true,
            }
          : {
              type: 'take_relic',
              actorId: 'illusionist',
              fromInvestigatorId: 'physician',
              cardUid: 'relic_granite_fetish',
              asFreeIllusionistAction: true,
            },
      ).state;
      expect(cur.continuationStack.length).toBeLessThanOrEqual(5);
      // Most recently receiving investigator sits at index 0 (exact LIFO dedup)
      const topFrame = cur.continuationStack[0];
      expect(topFrame?.kind).toBe('check_hand_limit');
      if (topFrame?.kind === 'check_hand_limit') {
        expect(topFrame.investigatorId).toBe(illHasRelic ? 'physician' : 'illusionist');
      }
    }

    assertInvariants(cur);
    cur = applyAction(cur, { type: 'continue_after_dread_rising' }).state;
    assertInvariants(cur);
    expect(cur.pendingPromptQueue.some((p) => p.kind === 'between_dread_rising')).toBe(false);
  });
});
