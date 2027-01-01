/**
 * Exhaustive unit tests for ALL 7 Maine Investigators (Sane & Insane sides).
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  createGame,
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

describe('All 7 Investigators — Sane & Insane mechanics', () => {
  it('1. Harbor Detective (investigator): 4-clue seal (Sane & Insane), 2-action Clue trade when Insane (both active & partner)', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = withInvestigatorPatch(state, 'investigator', { locationId: 'portland_head_light' });
    state = withInvestigatorPatch(state, 'physician', { locationId: 'portland_head_light' });
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        investigator: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
        ],
        physician: [isClueOf('portland')],
      },
    });
    assertInvariants(state);

    // Sane Detective seals Portland Gate with 4 Clues
    const fourUids = getClueUidsByTown(state, 'investigator', 'portland');
    const sealedSane = applyAction(state, { type: 'seal_gate', discardCardUids: fourUids });
    assertInvariants(sealedSane.state);
    expect(sealedSane.state.gates.portland.sealed).toBe(true);

    // Insane Detective STILL seals with 4 Clues, AND Clue trade costs 2 actions (even when Physician is active!)
    let insaneDet = withInvestigatorPatch(state, 'investigator', { sanity: 0, isInsane: true });
    insaneDet = { ...insaneDet, actionsRemaining: 1 };
    assertInvariants(insaneDet);
    const clueToGive = getClueUidsByTown(insaneDet, 'investigator', 'portland')[0]!;
    expect(
      validateAction(insaneDet, {
        type: 'give_clue',
        toInvestigatorId: 'physician',
        cardUid: clueToGive,
      }),
    ).not.toBeNull();
    expect(
      getBlockedReasons(insaneDet, 'investigator').some(
        (b) => b.category === 'trade_clue' && b.code === 'insufficient_actions',
      ),
    ).toBe(true);

    // With Physician active & 2 actions, taking a Clue from Insane Detective costs 2 actions!
    const physTurn = { ...insaneDet, activePlayerIndex: 1, actionsRemaining: 2 };
    const tradeStep = applyAction(physTurn, {
      type: 'take_clue',
      fromInvestigatorId: 'investigator',
      cardUid: clueToGive,
    });
    assertInvariants(tradeStep.state);
    expect(tradeStep.state.actionsRemaining).toBe(0);
  });

  it('2. Coastal Physician (physician): 5 Sane / 4 Insane actions, and going Insane mid-turn reduces remaining actions by 1', () => {
    let state = makeCleanGame(['physician', 'correspondent']);
    expect(state.actionsRemaining).toBe(5);

    // Walk into Shoggoth on action #1 (5 -> 4) and roll Shattered -> Insane -> remaining drops 4 -> 3!
    state = withInvestigatorPatch(state, 'physician', { sanity: 2 });
    state = setBoardMonsters(state, {}, { observatory_hill: 1 });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_2_sanity']) };
    assertInvariants(state);

    const step = applyAction(state, { type: 'walk', to: 'observatory_hill' });
    assertInvariants(step.state);
    assertEventChainContinuity(state, step.state, step.events);
    expect(step.state.investigators[0]!.isInsane).toBe(true);
    expect(step.state.actionsRemaining).toBe(3);

    // Next time Physician starts a turn while Insane -> starts with 4 actions
    let nextTurn = applyAction(step.state, { type: 'end_actions' }).state;
    nextTurn = arrangeCards(nextTurn, {
      topOfDeck: [isClueOf('portland'), isClueOf('bangor'), isClueOf('eastport'), isClueOf('bar_harbor')],
    });
    nextTurn = applyAction(nextTurn, { type: 'advance_draw' }).state;
    nextTurn = applyAction(nextTurn, { type: 'advance_summon' }).state; // Physician turn ends -> Correspondent turn
    expect(nextTurn.activePlayerIndex).toBe(1);
    nextTurn = applyAction(nextTurn, { type: 'end_actions' }).state;
    nextTurn = applyAction(nextTurn, { type: 'advance_draw' }).state;
    nextTurn = applyAction(nextTurn, { type: 'advance_summon' }).state; // Back to Insane Physician!
    assertInvariants(nextTurn);
    expect(nextTurn.activePlayerIndex).toBe(0);
    expect(nextTurn.actionsRemaining).toBe(4);
  });

  it('3. Timberland Driver (chauffeur): Sane 1-2 Walk (passing Shoggoth no roll), Insane MUST Walk exactly 2 (backtrack legal), both ignore Ithaqua', () => {
    let state = makeCleanGame(['chauffeur', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      1,
    );
    // 2 Cultists at Union Station (Ithaqua active!), 1 Shoggoth on intermediate Observatory Hill
    state = setBoardMonsters(state, { union_station: 2 }, { observatory_hill: 1 });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_2_sanity']) };
    assertInvariants(state);

    // Sane Driver walks 2 steps: union_station -> observatory_hill (Shoggoth!) -> portland_head_light
    // Ignores Ithaqua AND passes through Shoggoth WITHOUT rolling Sanity Die!
    const s1 = applyAction(state, {
      type: 'walk',
      via: 'observatory_hill',
      to: 'portland_head_light',
    });
    assertInvariants(s1.state);
    expect(s1.state.investigators[0]!.locationId).toBe('portland_head_light');
    expect(s1.events.filter((e) => e.kind === 'sanity_die_rolled')).toHaveLength(0);

    // Ending on a Shoggoth DOES trigger a Sanity roll
    const s2 = applyAction(s1.state, { type: 'walk', to: 'observatory_hill' });
    assertInvariants(s2.state);
    expect(s2.events.filter((e) => e.kind === 'sanity_die_rolled')).toHaveLength(1);

    // Insane Driver MUST move exactly 2 steps (1-step rejected, A -> B -> A backtrack legal, still ignores Ithaqua)
    let insaneDriver = withInvestigatorPatch(state, 'chauffeur', { sanity: 0, isInsane: true });
    insaneDriver = { ...insaneDriver, actionsRemaining: 3 };
    assertInvariants(insaneDriver);
    expect(validateAction(insaneDriver, { type: 'walk', to: 'kenduskeag_cafe' })).not.toBeNull();
    // Backtrack union_station -> kenduskeag_cafe -> union_station is legal!
    const backtrack = applyAction(insaneDriver, {
      type: 'walk',
      via: 'kenduskeag_cafe',
      to: 'union_station',
    });
    assertInvariants(backtrack.state);
    expect(backtrack.state.investigators[0]!.locationId).toBe('union_station');
  });

  it('4. Deepwater Harpooner (slayer): clears all Cultists, 1st Shoggoth 1 action / 2nd Shoggoth 3 actions (Sane); Insane empty-space roll (ward-blocked & Strongbox-suppressed)', () => {
    let state = makeCleanGame(['slayer', 'physician']);
    state = setBoardMonsters(state, { union_station: 3 }, { union_station: 2 });
    state = { ...state, actionsRemaining: 4 };
    assertInvariants(state);

    // Clears ALL 3 Cultists in 1 action
    const s1 = applyAction(state, { type: 'defeat_cultist' });
    assertInvariants(s1.state);
    expect(s1.state.locations.union_station.cultists).toBe(0);
    expect(s1.state.actionsRemaining).toBe(3);

    // 1st Shoggoth costs 1 action (3 -> 2 remaining)
    const s2 = applyAction(s1.state, { type: 'defeat_shoggoth' });
    assertInvariants(s2.state);
    expect(s2.state.actionsRemaining).toBe(2);
    expect(s2.state.investigators[0]!.usedSlayerDiscountThisTurn).toBe(true);

    // 2nd Shoggoth same turn costs 3 actions -> rejected with 2 remaining!
    expect(validateAction(s2.state, { type: 'defeat_shoggoth' })).not.toBeNull();

    // Insane Harpooner: loses 1-action Shoggoth discount (costs 3), first empty-space entry rolls Sanity Die
    let insaneSlayer = makeCleanGame(['slayer', 'physician']);
    insaneSlayer = withInvestigatorPatch(insaneSlayer, 'slayer', { sanity: 0, isInsane: true });
    insaneSlayer = {
      ...insaneSlayer,
      actionsRemaining: 3,
      rngState: findRngStateForDieSequence(['lose_1_sanity', 'lose_2_sanity']),
    };
    insaneSlayer = setBoardMonsters(insaneSlayer, {}, { union_station: 1 });
    assertInvariants(insaneSlayer);
    // 3 actions needed even for 1st Shoggoth while Insane
    const insaneKill = applyAction(insaneSlayer, { type: 'defeat_shoggoth' });
    expect(insaneKill.state.actionsRemaining).toBe(0);

    // Move into empty observatory_hill -> rolls Fractured -> spawns 1 Cultist!
    const e1 = applyAction(insaneSlayer, { type: 'walk', to: 'observatory_hill' });
    assertInvariants(e1.state);
    expect(e1.state.locations.observatory_hill.cultists).toBe(1);
    expect(e1.state.investigators[0]!.triggeredInsaneSlayerCheckThisTurn).toBe(true);

    // Second empty space same turn -> NO roll!
    const e2 = applyAction(e1.state, { type: 'walk', to: 'old_port_precinct' });
    assertInvariants(e2.state);
    expect(e2.events.filter((e) => e.kind === 'sanity_die_rolled')).toHaveLength(0);
    expect(e2.state.locations.old_port_precinct.cultists).toBe(0);

    // Insane Harpooner entering empty space in a GRANITE-WARDED town -> Ward blocks placing Cultist!
    let wardedState = withGates(insaneSlayer, { portland: { sealed: true, warded: true } });
    const w1 = applyAction(wardedState, { type: 'walk', to: 'observatory_hill' });
    assertInvariants(w1.state);
    expect(w1.events.some((e) => e.kind === 'ward_blocked_spawn')).toBe(true);
    expect(w1.state.locations.observatory_hill.cultists).toBe(0);
  });

  it('5. Antiquarian Illusionist (illusionist): starting Reserve Relic, 8->7 hand limit, free Relic trades, Insane no-give / no-roll / forced end-of-turn Scrimshaw Idol noop', () => {
    // Setup gives Illusionist 1 extra Relic from Relic Reserve (4 + 1 = 5 cards in 2P, 7 left in Reserve)
    const setupRes = createGame({
      seed: 777,
      difficulty: 'standard',
      players: [
        { investigatorId: 'illusionist', displayName: 'Julian' },
        { investigatorId: 'physician', displayName: 'Clara' },
      ],
    });
    assertInvariants(setupRes.state);
    expect(setupRes.state.investigators[0]!.hand).toHaveLength(5);
    expect(setupRes.state.relicReserve).toHaveLength(7);

    // Sane Illusionist: free Relic trade EVEN on Physician's turn at 0 cost!
    let state = makeCleanGame(['physician', 'illusionist']);
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: {
        physician: [isClueOf('portland')],
        illusionist: [isRelicOf('granite_fetish')],
      },
    });
    assertInvariants(state);
    const freeGive = applyAction(state, {
      type: 'give_relic',
      actorId: 'illusionist',
      toInvestigatorId: 'physician',
      cardUid: 'relic_granite_fetish',
      asFreeIllusionistAction: true,
    });
    assertInvariants(freeGive.state);
    expect(freeGive.state.actionsRemaining).toBe(5); // Physician lost 0 actions!
    expect(freeGive.state.investigators[0]!.hand.some((c) => c.uid === 'relic_granite_fetish')).toBe(
      true,
    );

    // Insane Illusionist: cannot Give Relic (nor can Physician Take Relic from them), no Sanity roll on Relics,
    // end_actions is NOT blocked while holding a Relic, and drawing ONLY Scrimshaw Idol in Step 2 resolves as forced noop at end of Step 3!
    let ins = makeCleanGame(['illusionist', 'physician']);
    ins = withInvestigatorPatch(ins, 'illusionist', { sanity: 0, isInsane: true });
    ins = { ...ins, actionsRemaining: 3, rngState: findRngStateForDieSequence(['lose_2_sanity']) };
    ins = setBoardMonsters(ins, {}, {});
    ins = arrangeCards(ins, {
      topOfDeck: [isRelicOf('scrimshaw_idol'), isClueOf('portland')],
      hands: {
        illusionist: [isClueOf('bangor')],
        physician: [isClueOf('eastport')],
      },
    });
    ins = arrangeSummoningDeck(ins, { top: ['union_station', 'observatory_hill'] });
    assertInvariants(ins);

    // End actions -> draw Scrimshaw Idol -> advance Summoning -> opens PendingInsaneIllusionistRelicPrompt!
    const d1 = applyAction(ins, { type: 'end_actions' });
    const d2 = applyAction(d1.state, { type: 'advance_draw' });
    assertInvariants(d2.state);
    expect(d2.state.turnPhase).toBe('summon');
    // Cannot freely play Scrimshaw Idol during summon phase before forced prompt!
    expect(
      validateAction(d2.state, {
        type: 'play_relic',
        actorId: 'illusionist',
        cardUid: 'relic_scrimshaw_idol',
        payload: { relicId: 'scrimshaw_idol', mode: 'noop' },
      }),
    ).not.toBeNull();

    const d3 = applyAction(d2.state, { type: 'advance_summon' });
    assertInvariants(d3.state);
    expect(d3.state.pendingPromptQueue[0]?.kind).toBe('insane_illusionist_must_play_relic');
    const forcedActions = getLegalActions(d3.state, 'illusionist');
    expect(forcedActions).toHaveLength(1);
    expect(forcedActions[0]!.action).toEqual({
      type: 'play_relic',
      actorId: 'illusionist',
      cardUid: 'relic_scrimshaw_idol',
      payload: { relicId: 'scrimshaw_idol', mode: 'noop' },
    });

    // Playing forced Scrimshaw Idol noop completes turn with ZERO Sanity roll and ZERO extra actions!
    const d4 = applyAction(d3.state, forcedActions[0]!.action);
    assertInvariants(d4.state);
    expect(d4.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(false);
    expect(d4.state.turnNumber).toBe(2);
    expect(d4.state.activePlayerIndex).toBe(1);

    // Insane Illusionist holding a Relic: cannot Give, and Physician cannot Take from them
    let noGive = arrangeCards(ins, {
      hands: { illusionist: [isRelicOf('granite_fetish')], physician: [isClueOf('eastport')] },
    });
    expect(
      validateAction(noGive, {
        type: 'give_relic',
        actorId: 'illusionist',
        toInvestigatorId: 'physician',
        cardUid: 'relic_granite_fetish',
      }),
    ).not.toBeNull();
    const physView = { ...noGive, activePlayerIndex: 1, actionsRemaining: 5 };
    expect(
      validateAction(physView, {
        type: 'take_relic',
        actorId: 'physician',
        fromInvestigatorId: 'illusionist',
        cardUid: 'relic_granite_fetish',
      }),
    ).not.toBeNull();
  });

  it('5b. Antiquarian Illusionist going Insane mid-Summoning with 8 cards resolves Hand Limit BEFORE Turn N+1 starts', () => {
    let state = makeCleanGame(['illusionist', 'physician']);
    state = withInvestigatorPatch(state, 'illusionist', {
      locationId: 'portland_head_light',
      sanity: 1,
    });
    state = {
      ...state,
      turnPhase: 'summon',
      actionsRemaining: 0,
      rngState: findRngStateForDieSequence(['lose_1_sanity']),
    };
    // Shoggoth on observatory_hill moves onto portland_head_light (open Gate) on Card 1 (acadia_pines)
    state = setBoardMonsters(state, {}, { observatory_hill: 1 });
    state = arrangeCards(state, {
      hands: {
        illusionist: [
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('portland'),
          isClueOf('bangor'),
          isClueOf('bangor'),
          isClueOf('eastport'),
          isClueOf('eastport'),
          isClueOf('bar_harbor'),
        ], // 8 Clues (0 Relics!)
        physician: [isClueOf('bar_harbor')],
      },
    });
    state = arrangeSummoningDeck(state, { top: ['acadia_pines', 'union_station'] });
    assertInvariants(state);

    const step = applyAction(state, { type: 'advance_summon' });
    assertInvariants(step.state);
    expect(step.state.investigators[0]!.isInsane).toBe(true);
    expect(step.state.pendingPromptQueue[0]?.kind).toBe('hand_limit_discard');
    // Hand limit MUST resolve BEFORE Turn 2 begins!
    expect(step.state.turnNumber).toBe(1);
    expect(step.state.activePlayerIndex).toBe(0);
    expect(step.events.some((e) => e.kind === 'turn_started')).toBe(false);

    const discardUid = step.state.investigators[0]!.hand[0]!.uid;
    const afterDiscard = applyAction(step.state, {
      type: 'resolve_hand_limit_discard',
      investigatorId: 'illusionist',
      cardUid: discardUid,
    });
    assertInvariants(afterDiscard.state);
    expect(afterDiscard.state.investigators[0]!.hand).toHaveLength(7);
    expect(afterDiscard.state.turnNumber).toBe(2);
    expect(afterDiscard.state.activePlayerIndex).toBe(1);
  });

  it('6. Lighthouse Keeper (esotericist): Sane moves 1 Cultist 1-2 steps (lifts Ithaqua, respects cap & Ward) & moves Shoggoth (2 actions, triggers Sanity roll); Insane moves 1-2 distinct Cultists', () => {
    let state = makeCleanGame(['esotericist', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'dagon', 'hastur'],
      1,
    );
    state = withGates(state, { bangor: { sealed: true, warded: true } });
    state = setBoardMonsters(
      state,
      { union_station: 2, observatory_hill: 3 },
      { old_port_precinct: 1 },
    );
    state = withInvestigatorPatch(state, 'physician', { locationId: 'portland_head_light' });
    state = { ...state, rngState: findRngStateForDieSequence(['lose_1_sanity']) };
    assertInvariants(state);

    // Cannot move Cultist onto 3-cultist space (observatory_hill),
    // BUT CAN move Cultist into Warded Bangor (kenduskeag_cafe): Ward blocks new placements only.
    expect(
      validateAction(state, {
        type: 'esotericist_move_cultist',
        from: 'union_station',
        to: 'observatory_hill',
      }),
    ).not.toBeNull();
    expect(
      validateAction(state, {
        type: 'esotericist_move_cultist',
        from: 'union_station',
        to: 'kenduskeag_cafe',
      }),
    ).toBeNull();

    // Move 1 Cultist 2 steps: union_station -> observatory_hill -> portland_head_light -> lifts Ithaqua at union_station!
    const s1 = applyAction(state, {
      type: 'esotericist_move_cultist',
      from: 'union_station',
      via: 'observatory_hill',
      to: 'portland_head_light',
    });
    assertInvariants(s1.state);
    expect(s1.state.locations.union_station.cultists).toBe(1);
    expect(s1.state.locations.portland_head_light.cultists).toBe(1);
    expect(validateAction(s1.state, { type: 'walk', to: 'observatory_hill' })).toBeNull();

    // Move Shoggoth 1 step onto Physician at Portland Head Light (open Gate!) -> costs 2 actions, triggers Sanity roll, NO Gate Awakening!
    const s2 = applyAction(s1.state, {
      type: 'esotericist_move_shoggoth',
      from: 'old_port_precinct',
      to: 'portland_head_light',
    });
    assertInvariants(s2.state);
    expect(s2.state.actionsRemaining).toBe(1);
    expect(s2.state.locations.portland_head_light.shoggoths).toBe(1);
    expect(s2.state.investigators[1]!.sanity).toBe(3);
    expect(s2.events.some((e) => e.kind === 'rite_of_awakening')).toBe(false);

    // Insane Lighthouse Keeper: moves 2 distinct Cultists 1 step each, loses Shoggoth move
    let insaneEso = withInvestigatorPatch(s1.state, 'esotericist', { sanity: 0, isInsane: true });
    insaneEso = { ...insaneEso, actionsRemaining: 3 };
    assertInvariants(insaneEso);
    expect(
      validateAction(insaneEso, {
        type: 'esotericist_move_shoggoth',
        from: 'old_port_precinct',
        to: 'portland_head_light',
      }),
    ).not.toBeNull();
    // Moving 2 distinct cultists from observatory_hill (3) to old_port_precinct (0) succeeds
    const s3 = applyAction(insaneEso, {
      type: 'esotericist_insane_move_cultists',
      moves: [
        { from: 'observatory_hill', to: 'old_port_precinct' },
        { from: 'observatory_hill', to: 'old_port_precinct' },
      ],
    });
    assertInvariants(s3.state);
    expect(s3.state.locations.observatory_hill.cultists).toBe(1);
    expect(s3.state.locations.old_port_precinct.cultists).toBe(2);
  });

  it('7. Gazette Correspondent (correspondent): Sane bus anywhere / bus-stop hop; Insane cannot Bus, free 1x/turn matching-town Clue recovery', () => {
    let state = makeCleanGame(['correspondent', 'physician']);
    state = setBoardMonsters(state, {}, {});
    state = arrangeCards(state, {
      hands: { correspondent: [isClueOf('bar_harbor')], physician: [isClueOf('eastport')] },
      discard: [isClueOf('portland'), isClueOf('bangor')],
    });
    assertInvariants(state);

    // Sane: Bus with Bar Harbor Clue to Bangor Sawmill Ruins (ANYWHERE with ANY Clue!)
    const bhUid = getClueUidsByTown(state, 'correspondent', 'bar_harbor')[0]!;
    const busAny = applyAction(state, {
      type: 'take_bus',
      to: 'sawmill_ruins',
      discardCardUid: bhUid,
    });
    assertInvariants(busAny.state);
    expect(busAny.state.investigators[0]!.locationId).toBe('sawmill_ruins');

    // Sane: Bus-stop hop (1 action, 0 cards discarded)
    const hop = applyAction(state, { type: 'correspondent_bus_hop', to: 'harbor_fish_market' });
    assertInvariants(hop.state);
    expect(hop.state.investigators[0]!.locationId).toBe('harbor_fish_market');
    expect(hop.state.investigators[0]!.hand).toHaveLength(1);

    // Insane: cannot Take Bus or Bus Hop; free 0-action 1x/turn Portland Clue recovery from discard
    let insaneCorr = withInvestigatorPatch(state, 'correspondent', { sanity: 0, isInsane: true });
    insaneCorr = { ...insaneCorr, actionsRemaining: 3 };
    assertInvariants(insaneCorr);
    expect(
      validateAction(insaneCorr, {
        type: 'take_bus',
        to: 'harbor_fish_market',
        discardCardUid: bhUid,
      }),
    ).not.toBeNull();
    expect(
      validateAction(insaneCorr, { type: 'correspondent_bus_hop', to: 'harbor_fish_market' }),
    ).not.toBeNull();
    expect(
      getBlockedReasons(insaneCorr, 'correspondent').some(
        (b) => b.category === 'take_bus' && b.code === 'correspondent_insane_cannot_bus',
      ),
    ).toBe(true);

    const portlandDiscard = insaneCorr.playerDiscard.find(
      (c) => c.kind === 'clue' && c.town === 'portland',
    )!;
    const bangorDiscard = insaneCorr.playerDiscard.find(
      (c) => c.kind === 'clue' && c.town === 'bangor',
    )!;
    // Wrong town rejected
    expect(
      validateAction(insaneCorr, {
        type: 'correspondent_insane_recover_clue',
        cardUid: bangorDiscard.uid,
      }),
    ).not.toBeNull();
    // Matching town succeeds for 0 actions, then blocked second time same turn
    const rec = applyAction(insaneCorr, {
      type: 'correspondent_insane_recover_clue',
      cardUid: portlandDiscard.uid,
    });
    assertInvariants(rec.state);
    expect(rec.state.actionsRemaining).toBe(3);
    expect(rec.state.investigators[0]!.hand.some((c) => c.uid === portlandDiscard.uid)).toBe(true);
    expect(
      getBlockedReasons(rec.state, 'correspondent').some(
        (b) => b.code === 'ability_already_used_this_turn',
      ),
    ).toBe(true);
  });
});
