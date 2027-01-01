/**
 * Exhaustive invariant, determinism, and scripted-step playback tests for all
 * 18 curated Interactive Tutorial Mode scenarios (`src/engine/tutorialScenarios.ts`).
 */

import { describe, expect, it } from 'vitest';
import { computeSummoningWaveDepths } from '../../src/ai';
import {
  applyAction,
  assertInvariants,
  getCurrentSummoningRate,
  getLegalActions,
  LOCATION_IDS,
  validateAction,
  type GameState,
  type PlayerCount,
  type ResolutionEvent,
} from '../../src/engine';
import {
  buildTutorialScenario,
  getModule3DrillScenarioId,
  TUTORIAL_SCENARIO_IDS,
  type TutorialDrillKind,
  type TutorialScenario,
} from '../../src/engine/tutorialScenarios';

function runExpectedScript(scenario: TutorialScenario): {
  finalState: GameState;
  allEvents: ResolutionEvent[];
} {
  const actions = scenario.expectedScriptedActions ?? [];
  expect(actions.length).toBeGreaterThan(0);

  let state = scenario.state;
  const allEvents: ResolutionEvent[] = [];
  for (const action of actions) {
    expect(validateAction(state, action)).toBeNull();
    const step = applyAction(state, action);
    state = step.state;
    allEvents.push(...step.events);
    assertInvariants(state);
  }
  return { finalState: state, allEvents };
}

describe('Interactive Tutorial Mode engine scenarios (src/engine/tutorialScenarios.ts)', () => {
  it('builds all 18 deterministic, invariant-valid scenarios with non-empty legal actions', () => {
    expect(TUTORIAL_SCENARIO_IDS).toHaveLength(18);

    for (const id of TUTORIAL_SCENARIO_IDS) {
      const a = buildTutorialScenario(id);
      const b = buildTutorialScenario(id);

      expect(a.id).toBe(id);
      expect(a.state).toEqual(b.state);
      expect(a.state.investigators.length).toBe(a.playerCount);
      expect(() => assertInvariants(a.state)).not.toThrow();
      expect(getLegalActions(a.state).length).toBeGreaterThan(0);
      expect(a.initialEvents.length).toBeGreaterThan(0);
    }
  });

  it('Module 1 (tutorial_m1_ui): exposes real Wave 1 Hot Top-Deck (4 cards), Discard (3 cards), preview beat, and legal Step 1.6 walk', () => {
    const scenario = buildTutorialScenario('tutorial_m1_ui');
    expect(scenario.module).toBe('m1');
    expect(scenario.playerCount).toBe(3);
    expect(scenario.state.gates.bangor.sealed).toBe(true);
    expect(scenario.state.locations.observatory_hill.cultists).toBe(3);
    expect(scenario.state.oldOneTrack.filter((s) => s.revealed)).toHaveLength(2);
    expect(scenario.previewEvents && scenario.previewEvents.length).toBeGreaterThanOrEqual(2);

    // Verify Summoning Wave depths match spec: 4 Wave-1 hot cards and 3 Discard cards
    const depths = computeSummoningWaveDepths(
      scenario.initialEvents,
      scenario.state.summoningDiscard,
    );
    let wave1Count = 0;
    let discardCount = 0;
    for (let i = 0; i < LOCATION_IDS.length; i += 1) {
      if (depths[i] === 1) wave1Count += 1;
      if (depths[i] === -1) discardCount += 1;
    }
    expect(wave1Count).toBe(4);
    expect(discardCount).toBe(3);

    // Step 1.6 guided walk Miriam -> custom_house_lodge
    const { finalState, allEvents } = runExpectedScript(scenario);
    expect(finalState.investigators[0]!.locationId).toBe('custom_house_lodge');
    expect(allEvents.some((e) => e.kind === 'investigator_moved')).toBe(true);
  });

  it('Module 2.1 (Actions, Walk & Take Bus): walks to Observatory Hill, returns to Union Station, and rides bus to Penobscot Inn', () => {
    const scenario = buildTutorialScenario('tutorial_m2_1');
    const { finalState, allEvents } = runExpectedScript(scenario);

    expect(finalState.investigators[0]!.locationId).toBe('penobscot_inn');
    expect(finalState.actionsRemaining).toBe(1);
    expect(allEvents.filter((e) => e.kind === 'investigator_moved')).toHaveLength(3);
  });

  it('Module 2.2 (Traverse Gate & Sanity Die): traverses sawmill_ruins -> portland_head_light with deterministic Fractured (-1) roll', () => {
    const scenario = buildTutorialScenario('tutorial_m2_2');
    const { finalState, allEvents } = runExpectedScript(scenario);

    expect(finalState.investigators[0]!.locationId).toBe('portland_head_light');
    expect(finalState.investigators[0]!.sanity).toBe(3);
    const dieEvent = allEvents.find((e) => e.kind === 'sanity_die_rolled');
    expect(dieEvent?.sanityDieRoll).toBe('lose_1_sanity');
  });

  it('Module 2.3 (Defeating Cultists & Shoggoths): Harpooner clears all Cultists, slays Shoggoth for 1 action, and gains Reserve Relic', () => {
    const scenario = buildTutorialScenario('tutorial_m2_3');
    const startRelicsInHand = scenario.state.investigators[0]!.hand.filter(
      (c) => c.kind === 'relic',
    ).length;

    const { finalState, allEvents } = runExpectedScript(scenario);
    expect(finalState.locations.munjoy_wharf.cultists).toBe(0);
    expect(finalState.locations.munjoy_wharf.shoggoths).toBe(0);
    expect(finalState.actionsRemaining).toBe(2);
    expect(
      finalState.investigators[0]!.hand.filter((c) => c.kind === 'relic').length,
    ).toBe(startRelicsInHand + 1);
    expect(allEvents.some((e) => e.kind === 'cultist_defeated')).toBe(true);
    expect(allEvents.some((e) => e.kind === 'shoggoth_defeated')).toBe(true);
    expect(allEvents.some((e) => e.kind === 'relic_gained')).toBe(true);
  });

  it('Module 2.4 (Insanity Flip & Sanctuary Cure): flips Insane entering Shoggoth space, then seals Gate and cures at Cedar Chapel', () => {
    const scenario = buildTutorialScenario('tutorial_m2_4');
    const [walkAction, sealAction, cureAction] = scenario.expectedScriptedActions!;

    // Step A: Walk into Shoggoth at 1 Sanity -> flips Insane!
    const stepWalk = applyAction(scenario.state, walkAction!);
    expect(stepWalk.state.investigators[0]!.isInsane).toBe(true);
    expect(stepWalk.state.investigators[0]!.sanity).toBe(0);
    expect(stepWalk.events.some((e) => e.kind === 'investigator_insane')).toBe(true);
    assertInvariants(stepWalk.state);

    // Step B: Seal Portland Gate while Insane -> opens insane_seal_sanctuary prompt!
    const stepSeal = applyAction(stepWalk.state, sealAction!);
    expect(stepSeal.state.gates.portland.sealed).toBe(true);
    expect(stepSeal.state.pendingPromptQueue[0]?.kind).toBe('insane_seal_sanctuary');
    assertInvariants(stepSeal.state);

    // Step C: Resolve Sanctuary Cure -> moves to Cedar Chapel at 4 Sanity, Sane!
    const stepCure = applyAction(stepSeal.state, cureAction!);
    expect(stepCure.state.investigators[0]!.locationId).toBe('cedar_chapel');
    expect(stepCure.state.investigators[0]!.isInsane).toBe(false);
    expect(stepCure.state.investigators[0]!.sanity).toBe(4);
    expect(stepCure.events.some((e) => e.kind === 'investigator_cured')).toBe(true);
    assertInvariants(stepCure.state);
  });

  it('Module 2.5 (Sharing Cards & Relics): trades Portland Clue and plays Abyssal Fresnel Lens for 0 actions', () => {
    const scenario = buildTutorialScenario('tutorial_m2_5');
    const { finalState, allEvents } = runExpectedScript(scenario);

    expect(finalState.actionsRemaining).toBe(3); // 1 action for Clue trade, 0 for Relic play
    expect(finalState.activeRelicEffects.nextGateSealCostReduction).toBe(1);
    expect(allEvents.some((e) => e.kind === 'card_traded')).toBe(true);
    expect(allEvents.some((e) => e.kind === 'relic_played' && e.affectedRelic === 'fresnel_lens')).toBe(
      true,
    );
    expect(allEvents.some((e) => e.kind === 'sanity_die_rolled')).toBe(true);
  });

  it('Module 2.6 (Sealing a Gate): seals Gate 3 with Fresnel discount and clears 1 Cultist from every Portland location', () => {
    const scenario = buildTutorialScenario('tutorial_m2_6');
    const { finalState, allEvents } = runExpectedScript(scenario);

    expect(finalState.gates.portland.sealed).toBe(true);
    expect(finalState.locations.observatory_hill.cultists).toBe(1); // 2 -> 1
    expect(finalState.locations.old_port_precinct.cultists).toBe(0); // 1 -> 0
    expect(finalState.locations.munjoy_wharf.cultists).toBe(0); // 1 -> 0
    expect(finalState.outcome.status).toBe('ongoing');
    expect(allEvents.some((e) => e.kind === 'gate_sealed')).toBe(true);
    expect(allEvents.some((e) => e.kind === 'cultist_defeated')).toBe(true);
  });

  it('Module 2.7 (Draw 2, Dread Rising 4-Step Cascade & Hand Limit): runs all 4 Dread beats, Cultists Regroup, and 8->7 hand discard', () => {
    const scenario = buildTutorialScenario('tutorial_m2_7');
    const [endAction, drawAction, discardAction] = scenario.expectedScriptedActions!;

    const s1 = applyAction(scenario.state, endAction!).state;
    const stepDraw = applyAction(s1, drawAction!);

    expect(stepDraw.state.totalPlayerDeckDraws).toBe(2);
    expect(stepDraw.state.dreadRisingDrawIndices).toEqual([1]);
    expect(stepDraw.events.some((e) => e.kind === 'dread_rising_triggered')).toBe(true);
    expect(stepDraw.events.some((e) => e.kind === 'sanity_die_rolled')).toBe(true);
    expect(
      stepDraw.events.some(
        (e) => e.kind === 'old_one_awakened' && e.affectedOldOne === 'ithaqua',
      ),
    ).toBe(true);
    expect(stepDraw.events.some((e) => e.kind === 'shoggoth_placed')).toBe(true);
    expect(stepDraw.events.some((e) => e.kind === 'summoning_discard_reshuffled')).toBe(true);
    expect(stepDraw.state.pendingPromptQueue[0]?.kind).toBe('hand_limit_discard');
    expect(stepDraw.state.investigators[0]!.hand).toHaveLength(8);
    assertInvariants(stepDraw.state);

    const stepDiscard = applyAction(stepDraw.state, discardAction!);
    expect(stepDiscard.state.investigators[0]!.hand).toHaveLength(7);
    expect(stepDiscard.state.pendingPromptQueue).toEqual([]);
    expect(stepDiscard.state.turnPhase).toBe('summon');
    assertInvariants(stepDiscard.state);
  });

  it('Module 2.8 (Summoning Phase & Awakening Rate Jump): advances Shoggoth toward Bass Harbor Light and triggers Rite of Awakening (Rate 2 -> 3)', () => {
    const scenario = buildTutorialScenario('tutorial_m2_8');
    expect(getCurrentSummoningRate(scenario.state)).toBe(2);

    const { finalState, allEvents } = runExpectedScript(scenario);
    expect(getCurrentSummoningRate(finalState)).toBe(3);
    expect(finalState.locations.harbor_fish_market.shoggoths).toBe(1);
    expect(allEvents.some((e) => e.kind === 'shoggoth_moved')).toBe(true);
    expect(allEvents.some((e) => e.kind === 'rite_of_awakening')).toBe(true);
    expect(
      allEvents.some(
        (e) => e.kind === 'old_one_awakened' && e.affectedOldOne === 'yog_sothoth',
      ),
    ).toBe(true);
  });

  it('Module 3 (2P/3P/4P Opening, Triage & Endgame Drills): meets strategic invariants and plays forward cleanly with zero deadlocks', () => {
    const playerCounts: readonly PlayerCount[] = [2, 3, 4];
    const drillKinds: readonly TutorialDrillKind[] = ['opening', 'triage', 'endgame'];

    for (const pc of playerCounts) {
      for (const kind of drillKinds) {
        const id = getModule3DrillScenarioId(pc, kind);
        const scenario = buildTutorialScenario(id);
        expect(scenario.module).toBe('m3');
        expect(scenario.playerCount).toBe(pc);
        expect(scenario.drillKind).toBe(kind);

        const legal = getLegalActions(scenario.state);
        if (kind === 'opening') {
          expect(scenario.state.turnNumber).toBe(1);
          expect(legal.some((la) => la.action.type === 'take_clue' || la.action.type === 'give_clue')).toBe(
            true,
          );
          expect(scenario.state.locations.observatory_hill.cultists).toBe(3);
        } else if (kind === 'triage') {
          expect(scenario.state.turnNumber).toBe(6);
          expect(scenario.state.cultistSupply).toBe(10);
          expect(scenario.state.locations.thunder_hole_wharf.shoggoths).toBe(1);
          const depths = computeSummoningWaveDepths(
            scenario.initialEvents,
            scenario.state.summoningDiscard,
          );
          expect(depths[LOCATION_IDS.indexOf('observatory_hill')]).toBe(1);
        } else {
          expect(scenario.state.turnNumber).toBe(11);
          expect(scenario.state.playerDeck).toHaveLength(12);
          expect(scenario.state.oldOneTrack.filter((s) => s.revealed)).toHaveLength(4);
          expect(legal.some((la) => la.action.type === 'play_relic')).toBe(true);
          expect(legal.some((la) => la.action.type === 'take_clue' || la.action.type === 'give_clue')).toBe(
            true,
          );
        }

        // Play 6 deterministic legal steps forward without deadlocks or invariant violations
        let cur = scenario.state;
        for (let step = 0; step < 6; step += 1) {
          if (cur.outcome.status !== 'ongoing') break;
          const stepLegal = getLegalActions(cur);
          expect(stepLegal.length).toBeGreaterThan(0);
          cur = applyAction(cur, stepLegal[0]!.action).state;
          assertInvariants(cur);
        }
      }
    }
  });
});
