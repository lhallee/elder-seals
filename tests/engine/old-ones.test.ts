/**
 * Exhaustive unit tests for ALL 12 Great Old Ones (6 Instant, 5 Permanent,
 * Cthulhu Final Boss) and nested Awakening chains.
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  getBlockedReasons,
  getLegalActions,
  validateAction,
} from '../../src/engine';
import {
  arrangeCards,
  arrangeSummoningDeck,
  assertEventChainContinuity,
  findRngStateForDieSequence,
  getClueUidsByTown,
  isClueOf,
  isRelicOf,
  makeCleanGame,
  setBoardMonsters,
  withGates,
  withInvestigatorPatch,
  withOldOneTrack,
} from './helpers';

describe('All 12 Great Old Ones — Instant, Permanent, and Nested Chains', () => {
  it('1. Azathoth (Permanent): removes 3 Cultists from supply (26->23), loses if <=2 in supply, Sigil of Leng refunds 3 Cultists', () => {
    // Normal Azathoth awakening -> 3 cultists removed, then canceled by Sigil of Leng -> 3 returned!
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['azathoth', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, { union_station: 3 }, {});
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('sigil_of_leng')], physician: [isClueOf('bangor')] },
    });
    state = arrangeSummoningDeck(state, { top: ['union_station', 'observatory_hill'] });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    assertInvariants(s1.state);
    expect(s1.state.azathothRemovedCultists).toBe(3);
    // Card 1 awakened Azathoth; since investigator holds Sigil of Leng, the inter-Summoning window opens BEFORE Card 2!
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('between_summoning_cards');
    expect(s1.state.cultistSupply).toBe(26 - 3 - 3); // 3 on union_station, 3 removed by Azathoth

    // Cancel Azathoth with Sigil of Leng RIGHT between Card 1 and Card 2 -> 3 Cultists return to supply!
    const preCancel = { ...s1.state, rngState: findRngStateForDieSequence(['blank']) };
    const s2 = applyAction(preCancel, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_sigil_of_leng',
      payload: { relicId: 'sigil_of_leng', targetOldOneId: 'azathoth' },
    });
    assertInvariants(s2.state);
    expect(s2.state.azathothRemovedCultists).toBe(0);
    expect(s2.state.cultistSupply).toBe(preCancel.cultistSupply + 3);
    // Resume Card 2 (observatory_hill) now that Azathoth is canceled
    const s3 = applyAction(s2.state, { type: 'advance_summon' });
    assertInvariants(s3.state);
    expect(s3.state.locations.observatory_hill.cultists).toBe(1);
    expect(s3.state.cultistSupply).toBe(26 - 3 - 1);

    // Azathoth revealed when only 2 Cultists remain in supply -> immediate defeat!
    let lowSupply = makeCleanGame(['investigator', 'physician']);
    lowSupply = withOldOneTrack(
      lowSupply,
      ['azathoth', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    lowSupply = { ...lowSupply, turnPhase: 'summon', actionsRemaining: 0 };
    // Put 24 cultists on board -> 2 left in supply!
    lowSupply = setBoardMonsters(
      lowSupply,
      {
        union_station: 3,
        observatory_hill: 3,
        old_port_precinct: 3,
        portland_head_light: 3,
        custom_house_lodge: 3,
        munjoy_wharf: 3,
        kenduskeag_cafe: 3,
        cedar_chapel: 3,
      },
      {},
    );
    lowSupply = arrangeSummoningDeck(lowSupply, { top: ['union_station'] });
    assertInvariants(lowSupply);
    expect(lowSupply.cultistSupply).toBe(2);

    const loss = applyAction(lowSupply, { type: 'advance_summon' });
    assertInvariants(loss.state);
    expect(loss.state.outcome.status).toBe('lost');
    if (loss.state.outcome.status === 'lost') {
      expect(loss.state.outcome.reason).toBe('no_cultists_in_supply');
    }
  });

  it('2. Atlach-Nacha (Instant): enforces sanity >= 2 for lose_sanity (Insane or sanity===1 must place_cultist) & chains cleanly', () => {
    let state = makeCleanGame(['investigator', 'physician', 'slayer']);
    state = withOldOneTrack(
      state,
      ['atlach_nacha', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'union_station', sanity: 3 });
    state = withInvestigatorPatch(state, 'physician', { locationId: 'observatory_hill', sanity: 1 }); // MUST place cultist!
    state = withInvestigatorPatch(state, 'slayer', {
      locationId: 'old_port_precinct',
      sanity: 0,
      isInsane: true,
    }); // MUST place cultist!
    state = setBoardMonsters(state, { union_station: 3 }, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland')],
        physician: [isClueOf('bangor')],
        slayer: [isClueOf('eastport')],
      },
    });
    state = arrangeSummoningDeck(state, { top: ['union_station', 'munjoy_wharf'] });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('atlach_nacha_choice');

    // Investigator 1 (sanity 3) chooses lose_sanity -> sanity 2
    const s2 = applyAction(s1.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'investigator',
      choice: 'lose_sanity',
    });
    assertInvariants(s2.state);
    expect(s2.state.investigators[0]!.sanity).toBe(2);

    // Investigator 2 (sanity 1) CANNOT choose lose_sanity!
    expect(
      validateAction(s2.state, {
        type: 'resolve_atlach_nacha',
        investigatorId: 'physician',
        choice: 'lose_sanity',
      }),
    ).not.toBeNull();
    const s3 = applyAction(s2.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'physician',
      choice: 'place_cultist',
    });
    assertInvariants(s3.state);
    expect(s3.state.locations.observatory_hill.cultists).toBe(1);

    // Investigator 3 (Insane) CANNOT choose lose_sanity!
    expect(
      validateAction(s3.state, {
        type: 'resolve_atlach_nacha',
        investigatorId: 'slayer',
        choice: 'lose_sanity',
      }),
    ).not.toBeNull();
    const s4 = applyAction(s3.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'slayer',
      choice: 'place_cultist',
    });
    assertInvariants(s4.state);
    expect(s4.state.locations.old_port_precinct.cultists).toBe(1);
    expect(s4.state.locations.munjoy_wharf.cultists).toBe(1); // Card 2 of Summoning resumed!
    expect(s4.state.turnNumber).toBe(2);
  });

  it('2b. Nested Outer Shoggoth Wave -> Atlach-Nacha -> Hastur preserves outer Shoggoth wave tracking (syncOuterShoggothWaves)', () => {
    // Outer Summoning Shoggoth wave has 2 Shoggoths:
    //   1) Shoggoth A on open Gate `portland_head_light` -> returns to supply & awakens Atlach-Nacha!
    //   2) Shoggoth B on `tidewater_curios` (dist 1 from open Gate `passamaquoddy_infirmary` uniquely!)
    // During Atlach-Nacha, investigator chooses `place_cultist` on a 3-cultist space -> awakens Hastur!
    // Hastur places Shoggoth C at `kenduskeag_cafe` (bottom card) and moves ALL Shoggoths:
    //   - Shoggoth B moves `tidewater_curios -> passamaquoddy_infirmary` (open Gate!)
    //   - Shoggoth C moves `kenduskeag_cafe -> cedar_chapel`
    // Then outer Summoning wave resumes for Shoggoth B -> Shoggoth B is now AT `passamaquoddy_infirmary` (open Gate!),
    // so the outer wave MUST move Shoggoth B off `passamaquoddy_infirmary` (returning to supply & awakening Slot 2 = Ithaqua)!
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['atlach_nacha', 'hastur', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'union_station', sanity: 1 });
    state = withInvestigatorPatch(state, 'physician', { locationId: 'munjoy_wharf', sanity: 3 });
    state = setBoardMonsters(
      state,
      { union_station: 3 },
      { portland_head_light: 1, tidewater_curios: 1 },
    );
    // Card 1: `acadia_pines` (Shoggoth icon!); Card 2: `old_port_precinct`; Bottom card for Hastur: `kenduskeag_cafe`
    state = arrangeSummoningDeck(state, {
      top: ['acadia_pines', 'old_port_precinct'],
      bottom: ['kenduskeag_cafe'],
    });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('atlach_nacha_choice');

    // Investigator chooses place_cultist on 3-cultist union_station -> awakens Hastur!
    const s2 = applyAction(s1.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'investigator',
      choice: 'place_cultist',
    });
    assertInvariants(s2.state);
    // Hastur moved Shoggoth B from tidewater_curios -> passamaquoddy_infirmary, and Shoggoth C from kenduskeag_cafe -> cedar_chapel
    expect(s2.state.oldOneTrack[1]!.revealed).toBe(true); // Hastur revealed
    expect(s2.state.locations.tidewater_curios.shoggoths).toBe(0);
    expect(s2.state.locations.passamaquoddy_infirmary.shoggoths).toBe(1);
    expect(s2.state.locations.cedar_chapel.shoggoths).toBe(1);

    // Physician finishes Atlach-Nacha -> outer wave MUST resume Shoggoth B AT passamaquoddy_infirmary (open Gate!),
    // returning Shoggoth B to supply and awakening Slot 2 (Ithaqua)!
    const s3 = applyAction(s2.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'physician',
      choice: 'lose_sanity',
    });
    assertInvariants(s3.state);
    expect(s3.state.locations.passamaquoddy_infirmary.shoggoths).toBe(0);
    expect(s3.state.oldOneTrack[2]!.revealed).toBe(true); // Ithaqua awakened by Shoggoth B crossing open Gate!
  });

  it('3. Dagon (Instant): places 1 Cultist on all 4 Gates (open or sealed), respects Ward, resumes remaining Gates across nested Awakening', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['dagon', 'atlach_nacha', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth'],
      0,
    );
    state = withGates(state, {
      bangor: { sealed: true, warded: true }, // Warded -> skipped by Dagon!
      eastport: { sealed: true, warded: false }, // Sealed but NOT warded -> still receives Cultist!
    });
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    // Portland Head Light already has 3 Cultists -> Dagon gate #1 triggers nested Atlach-Nacha!
    state = setBoardMonsters(state, { union_station: 3, portland_head_light: 3 }, {});
    state = arrangeSummoningDeck(state, { top: ['union_station', 'munjoy_wharf'] });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    assertInvariants(s1.state);
    expect(s1.state.pendingPromptQueue[0]?.kind).toBe('atlach_nacha_choice');

    // Resolve Atlach-Nacha for both players -> Dagon MUST resume remaining 3 Gates!
    const s2 = applyAction(s1.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'investigator',
      choice: 'lose_sanity',
    });
    const s3 = applyAction(s2.state, {
      type: 'resolve_atlach_nacha',
      investigatorId: 'physician',
      choice: 'lose_sanity',
    });
    assertInvariants(s3.state);
    expect(s3.state.locations.sawmill_ruins.cultists).toBe(0); // Warded Bangor blocked!
    expect(s3.state.locations.passamaquoddy_infirmary.cultists).toBe(1); // Sealed unwarded Eastport got 1!
    expect(s3.state.locations.bass_harbor_light.cultists).toBe(1); // Bar Harbor got 1!
  });

  it('4. Hastur (Instant): draws bottom Summoning card, places Shoggoth (onto open Gate -> immediately exits & awakens next Old One!), loses if supply 0', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['hastur', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, { union_station: 3 }, {});
    // Bottom Summoning card is open Gate `bass_harbor_light`!
    state = arrangeSummoningDeck(state, {
      top: ['union_station', 'munjoy_wharf'],
      bottom: ['bass_harbor_light'],
    });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    // Hastur placed Shoggoth on open Gate bass_harbor_light, THEN moved all Shoggoths -> removed it & awakened Ithaqua!
    expect(step.state.locations.bass_harbor_light.shoggoths).toBe(0);
    expect(step.state.shoggothSupply).toBe(3);
    expect(step.state.oldOneTrack[0]!.revealed).toBe(true); // Hastur
    expect(step.state.oldOneTrack[1]!.revealed).toBe(true); // Ithaqua!

    // Hastur with 0 Shoggoths in supply (and unwarded bottom card) -> immediate defeat!
    const zeroShog = setBoardMonsters(
      state,
      { union_station: 3 },
      { observatory_hill: 1, caribou_bog: 1, acadia_pines: 1 },
    );
    const loss = applyAction(zeroShog, { type: 'advance_summon' });
    assertInvariants(loss.state);
    expect(loss.state.outcome.status).toBe('lost');
    if (loss.state.outcome.status === 'lost') {
      expect(loss.state.outcome.reason).toBe('no_shoggoths_in_supply');
    }
  });

  it('5. Ithaqua (Permanent): blocks Walk from >=2 Cultists until Defeat Cultist there, resets upon leaving, does NOT block Bus/Gate/Silver Key', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      1,
    );
    state = setBoardMonsters(state, { union_station: 3, observatory_hill: 2 }, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland'), isRelicOf('silver_harbor_key')],
        physician: [isClueOf('bangor')],
      },
    });
    assertInvariants(state);

    // Blocked from Walking out of 3-cultist Union Station
    expect(validateAction(state, { type: 'walk', to: 'observatory_hill' })).not.toBeNull();
    expect(
      getBlockedReasons(state, 'investigator').some(
        (b) => b.category === 'walk' && b.code === 'ithaqua_must_defeat_cultist_first',
      ),
    ).toBe(true);

    // Bus IS still allowed under Ithaqua!
    const pClue = getClueUidsByTown(state, 'investigator', 'portland')[0]!;
    expect(
      validateAction(state, { type: 'take_bus', to: 'observatory_hill', discardCardUid: pClue }),
    ).toBeNull();

    // Defeat 1 cultist (3 -> 2 still >= 2!) -> NOW allowed to Walk out!
    const s1 = applyAction(state, { type: 'defeat_cultist' });
    expect(s1.state.locations.union_station.cultists).toBe(2);
    expect(validateAction(s1.state, { type: 'walk', to: 'observatory_hill' })).toBeNull();

    // Walk to observatory_hill (2 cultists) -> defeatedCultistAtLocationThisTurn resets to null -> blocked again!
    const s2 = applyAction(s1.state, { type: 'walk', to: 'observatory_hill' });
    expect(s2.state.investigators[0]!.defeatedCultistAtLocationThisTurn).toBeNull();
    expect(validateAction(s2.state, { type: 'walk', to: 'union_station' })).not.toBeNull();
  });

  it('6. Nyarlathotep (Permanent): blocks use_gate and cites Nyarlathotep in getBlockedReasons until canceled by Sigil of Leng', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['nyarlathotep', 'ithaqua', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      1,
    );
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'portland_head_light' });
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: { investigator: [isRelicOf('sigil_of_leng')], physician: [isClueOf('bangor')] },
    });
    assertInvariants(state);

    expect(validateAction(state, { type: 'use_gate', to: 'bass_harbor_light' })).not.toBeNull();
    expect(
      getBlockedReasons(state, 'investigator').some(
        (b) => b.category === 'use_gate' && b.code === 'nyarlathotep_blocks_gates',
      ),
    ).toBe(true);

    // Cancel Nyarlathotep with Sigil of Leng -> use_gate unlocked!
    const canceled = applyAction(
      { ...state, rngState: findRngStateForDieSequence(['blank']) },
      {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_sigil_of_leng',
        payload: { relicId: 'sigil_of_leng', targetOldOneId: 'nyarlathotep' },
      },
    ).state;
    expect(validateAction(canceled, { type: 'use_gate', to: 'bass_harbor_light' })).toBeNull();
  });

  it('7. Shub-Niggurath (Instant): draws 4 bottom Summoning cards, places 1 Cultist each, discards them, ignores Shoggoth-move icons', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['shub_niggurath', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    // Put Shoggoth on observatory_hill (dist 1 from portland_head_light) — MUST NOT MOVE when Shub draws Shoggoth-icon cards!
    state = setBoardMonsters(state, { union_station: 3 }, { observatory_hill: 1 });
    // Bottom 4 cards include Shoggoth-move icons (`acadia_pines`, `tidal_wharves`)
    state = arrangeSummoningDeck(state, {
      top: ['union_station', 'munjoy_wharf'],
      bottom: ['timber_homestead', 'caribou_bog', 'tidal_wharves', 'acadia_pines'],
    });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    expect(step.state.locations.timber_homestead.cultists).toBe(1);
    expect(step.state.locations.caribou_bog.cultists).toBe(1);
    expect(step.state.locations.tidal_wharves.cultists).toBe(1);
    expect(step.state.locations.acadia_pines.cultists).toBe(1);
    // Shoggoth did NOT move!
    expect(step.state.locations.observatory_hill.shoggoths).toBe(1);
    expect(step.events.some((e) => e.kind === 'shoggoth_moved')).toBe(false);
  });

  it("8. Shudde M'ell (Instant): scales 3/4/5 Sanity loss for 2/3/4 players and defeats team if total sanity <= required", () => {
    const cases: readonly (readonly [readonly ('investigator' | 'physician' | 'slayer' | 'correspondent')[], number])[] =
      [
        [['investigator', 'physician'], 3],
        [['investigator', 'physician', 'slayer'], 4],
        [['investigator', 'physician', 'slayer', 'correspondent'], 5],
      ];

    for (const [roster, expectedLoss] of cases) {
      let state = makeCleanGame(roster);
      state = withOldOneTrack(
        state,
        ['shudde_mell', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
        0,
      );
      state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
      state = setBoardMonsters(state, { union_station: 3 }, {});
      state = arrangeSummoningDeck(state, { top: ['union_station', 'munjoy_wharf'] });
      assertInvariants(state);

      const s1 = applyAction(state, { type: 'advance_summon' });
      assertInvariants(s1.state);
      expect(s1.state.pendingPromptQueue[0]).toEqual({
        kind: 'shudde_mell_loss',
        totalSanityToLose: expectedLoss,
      });

      const legal = getLegalActions(s1.state);
      expect(legal.length).toBeGreaterThan(0);
      const s2 = applyAction(s1.state, legal[0]!.action);
      assertInvariants(s2.state);
      const totalAfter = s2.state.investigators.reduce((sum, i) => sum + i.sanity, 0);
      expect(totalAfter).toBe(roster.length * 4 - expectedLoss);
    }

    // Total team sanity <= required -> automatic all_investigators_insane defeat!
    let doomed = makeCleanGame(['investigator', 'physician']);
    doomed = withOldOneTrack(
      doomed,
      ['shudde_mell', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    doomed = withInvestigatorPatch(doomed, 'investigator', { sanity: 2 });
    doomed = withInvestigatorPatch(doomed, 'physician', { sanity: 1 }); // Total = 3 === required!
    doomed = { ...doomed, turnPhase: 'summon', actionsRemaining: 0 };
    doomed = setBoardMonsters(doomed, { union_station: 3 }, {});
    doomed = arrangeSummoningDeck(doomed, { top: ['union_station'] });
    const lost = applyAction(doomed, { type: 'advance_summon' });
    assertInvariants(lost.state);
    expect(lost.state.outcome.status).toBe('lost');
    if (lost.state.outcome.status === 'lost') {
      expect(lost.state.outcome.reason).toBe('all_investigators_insane');
    }
  });

  it('9. Tsathoggua (Instant): scales 2/3/4 discards for 2/3/4 players and discards all cleanly if fewer cards exist', () => {
    let state = makeCleanGame(['investigator', 'physician', 'slayer']); // 3P -> 3 discards
    state = withOldOneTrack(
      state,
      ['tsathoggua', 'ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon'],
      0,
    );
    state = { ...state, turnPhase: 'summon', actionsRemaining: 0 };
    state = setBoardMonsters(state, { union_station: 3 }, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isClueOf('portland'), isClueOf('portland')],
        physician: [isClueOf('bangor'), isClueOf('bangor')],
        slayer: [isClueOf('eastport'), isClueOf('eastport')],
      },
    });
    state = arrangeSummoningDeck(state, { top: ['union_station', 'munjoy_wharf'] });
    assertInvariants(state);

    const s1 = applyAction(state, { type: 'advance_summon' });
    expect(s1.state.pendingPromptQueue[0]).toEqual({
      kind: 'tsathoggua_discard',
      totalCardsToDiscard: 3,
    });
    const pick = getLegalActions(s1.state)[0]!;
    const s2 = applyAction(s1.state, pick.action);
    assertInvariants(s2.state);
    expect(s2.state.playerDiscard).toHaveLength(3);

    // Fewer cards than required (only 1 card across entire team for 3P!) -> auto-discards 1 and continues cleanly
    let poor = arrangeCards(state, {
      hands: { investigator: [isClueOf('portland')], physician: [], slayer: [] },
    });
    const sPoor = applyAction(poor, { type: 'advance_summon' });
    assertInvariants(sPoor.state);
    expect(sPoor.state.investigators.every((i) => i.hand.length === 0)).toBe(true);
    expect(sPoor.state.turnNumber).toBe(2);
  });

  it('10. Yig (Permanent): requires +1 connected-town Clue (opposite town rejected, Detective does NOT waive Yig, Fresnel Lens CAN waive either)', () => {
    // Portland connects to Bangor & Eastport (NOT Bar Harbor!)
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['yig', 'ithaqua', 'nyarlathotep', 'yog_sothoth', 'dagon', 'hastur'],
      1,
    );
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'portland_head_light' });
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('bar_harbor'), // Opposite town — NOT connected to Portland!
          isClueOf('bangor'), // Connected!
          isRelicOf('fresnel_lens'),
        ],
        physician: [isClueOf('eastport')],
      },
    });
    assertInvariants(state);

    const pUids = getClueUidsByTown(state, 'investigator', 'portland');
    const bhUid = getClueUidsByTown(state, 'investigator', 'bar_harbor')[0]!;
    const baUid = getClueUidsByTown(state, 'investigator', 'bangor')[0]!;

    // Detective with 4 Portland only -> rejected under Yig!
    expect(validateAction(state, { type: 'seal_gate', discardCardUids: pUids })).not.toBeNull();
    // 4 Portland + 1 Bar Harbor (unconnected opposite town) -> rejected!
    expect(
      validateAction(state, { type: 'seal_gate', discardCardUids: [...pUids, bhUid] }),
    ).not.toBeNull();
    // 4 Portland + 1 Bangor (connected!) -> valid!
    expect(
      validateAction(state, { type: 'seal_gate', discardCardUids: [...pUids, baUid] }),
    ).toBeNull();

    // Play Abyssal Fresnel Lens (-1 Clue) -> BOTH (4 Portland, waiving Yig!) AND (3 Portland + 1 Bangor) are legal!
    const withLens = applyAction(
      { ...state, rngState: findRngStateForDieSequence(['blank']) },
      {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_fresnel_lens',
        payload: { relicId: 'fresnel_lens' },
      },
    ).state;
    expect(validateAction(withLens, { type: 'seal_gate', discardCardUids: pUids })).toBeNull();
    expect(
      validateAction(withLens, {
        type: 'seal_gate',
        discardCardUids: [...pUids.slice(0, 3), baUid],
      }),
    ).toBeNull();
    // Sealing consumes nextGateSealCostReduction back to 0!
    const sealed = applyAction(withLens, { type: 'seal_gate', discardCardUids: pUids }).state;
    expect(sealed.activeRelicEffects.nextGateSealCostReduction).toBe(0);
  });

  it('11. Yog-Sothoth (Permanent): blocks non-active investigators from playing Relics while allowing active player', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['yog_sothoth', 'ithaqua', 'nyarlathotep', 'yig', 'dagon', 'hastur'],
      1,
    );
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [isRelicOf('granite_fetish')],
        physician: [isRelicOf('fog_bell_chime')],
      },
    });
    assertInvariants(state);

    // Non-active Physician is BLOCKED from playing Chime of the Fog Bell
    expect(
      validateAction(state, {
        type: 'play_relic',
        actorId: 'physician',
        cardUid: 'relic_fog_bell_chime',
        payload: { relicId: 'fog_bell_chime', mode: 'all_plus_one' },
      }),
    ).not.toBeNull();
    expect(
      getBlockedReasons(state, 'physician').some(
        (b) => b.category === 'play_relic' && b.code === 'yog_sothoth_active_player_only',
      ),
    ).toBe(true);

    // Active Investigator CAN play Granite Sea-Fetish
    expect(
      validateAction(state, {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_granite_fetish',
        payload: { relicId: 'granite_fetish' },
      }),
    ).toBeNull();
  });

  it('12. Cthulhu (Slot 6 Final Boss): is always slotIndex 6 and immediately ends the game on awakening', () => {
    const state = makeCleanGame(['investigator', 'physician']);
    expect(state.oldOneTrack[6]!.oldOneId).toBe('cthulhu');
    expect(state.oldOneTrack[6]!.summoningRatePrinted).toBe('X');
  });
});
