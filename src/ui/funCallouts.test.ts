import { describe, expect, it } from 'vitest';
import { getLegalActions } from '../engine/actions';
import { FIXTURE_IDS, FIXTURE_TRACES, GAME_FIXTURES } from '../engine/fixtures';
import { applyAction } from '../engine/resolver';
import type { BoardVisualSnapshot, ResolutionEvent } from '../engine/types';
import { CALLOUT_IDS, classifyCallout, sampleBurst } from './FunCallouts';

const table = GAME_FIXTURES.midgame_crisis.state;
const snap = (patch: Partial<BoardVisualSnapshot> = {}): BoardVisualSnapshot => ({
  locations: table.locations, gates: table.gates, investigators: {}, cultistSupply: 10, shoggothSupply: 2, revealedOldOnesCount: 1, summoningRate: 2, actionsRemaining: 3, turnPhase: 'actions', outcome: { status: 'ongoing' }, ...patch,
});
const event = (patch: Partial<ResolutionEvent> & Pick<ResolutionEvent, 'kind'>): ResolutionEvent => ({
  seq: 1, severity: 'info', title: '', narrative: '', affectedLocations: ['cedar_chapel'], before: snap(), after: snap(), ...patch,
});
const idOf = (e: ResolutionEvent) => classifyCallout(e)?.id ?? null;

describe('classifyCallout', () => {
  it('slashes once for one Cultist, without a banner, and calls a sweep for two or more', () => {
    expect(classifyCallout(event({ kind: 'cultist_defeated', after: snap({ cultistSupply: 11 }) }))).toMatchObject({ id: 'cultist', stamp: null, locations: ['cedar_chapel'] });
    expect(classifyCallout(event({ kind: 'cultist_defeated', after: snap({ cultistSupply: 13 }) }))).toMatchObject({ id: 'clean_sweep', stamp: 'CLEAN SWEEP!' });
  });

  it('takes the Lighthouse Keeper’s own move and no other', () => {
    const route = ['cedar_chapel', 'penobscot_inn'] as const;
    const moved = (patch: Partial<ResolutionEvent>) => event({ kind: 'shoggoth_moved', affectedLocations: route, affectedRoute: route, before: snap({ turnPhase: 'summon' }), ...patch });
    expect(classifyCallout(moved({ actorId: 'esotericist', title: 'Shoggoth Shifted to Penobscot Inn' }))).toMatchObject({ id: 'move_shoggoth', stamp: 'MOVE THAT SHOGGOTH!', route });
    expect(idOf(moved({ actorId: 'esotericist', before: snap() }))).toBe('move_shoggoth');
    expect(idOf(moved({ title: 'Shoggoth Advances to Penobscot Inn' }))).toBeNull();
    expect(idOf(moved({ actorId: 'esotericist', title: 'Shoggoth Advances to Penobscot Inn' }))).toBeNull();
    expect(idOf(moved({ actorId: 'slayer', title: 'Shoggoth Advances to Penobscot Inn', before: snap() }))).toBeNull();
  });

  it('cries out once for an Old One, and by name for Cthulhu', () => {
    expect(classifyCallout(event({ kind: 'old_one_awakened', severity: 'danger', affectedOldOne: 'azathoth' }))).toMatchObject({ id: 'old_one', stamp: 'OH @#$%!' });
    expect(idOf(event({ kind: 'old_one_awakened', severity: 'warning', affectedOldOne: 'azathoth' }))).toBeNull();
    expect(classifyCallout(event({ kind: 'old_one_awakened', severity: 'danger', affectedOldOne: 'cthulhu' }))).toMatchObject({ id: 'cthulhu', stamp: 'OH @#$% — CTHULHU!' });
  });

  it('reads the remaining kinds, and only a blank face as steady', () => {
    expect(classifyCallout(event({ kind: 'shoggoth_defeated' }))?.stamp).toBe('SHOGGOTH DOWN!');
    expect(classifyCallout(event({ kind: 'gate_sealed' }))?.stamp).toBe('SEALED IT!');
    expect(classifyCallout(event({ kind: 'investigator_insane' }))?.stamp).toBe('LOSING IT!');
    expect(classifyCallout(event({ kind: 'dread_rising_triggered' }))?.stamp).toBe('HERE COMES TROUBLE!');
    expect(classifyCallout(event({ kind: 'summoning_step_skipped', affectedLocations: [] }))).toMatchObject({ stamp: 'NOT TODAY!', locations: [] });
    expect(classifyCallout(event({ kind: 'sanity_die_rolled', sanityDieRoll: 'blank' }))?.stamp).toBe('NERVES OF STEEL!');
    expect(idOf(event({ kind: 'sanity_die_rolled', sanityDieRoll: 'lose_1_sanity' }))).toBeNull();
    expect(idOf(event({ kind: 'turn_started' }))).toBeNull();
  });

  it('survives an event whose snapshots were trimmed away', () => {
    expect(idOf({ ...event({ kind: 'cultist_defeated' }), before: undefined, after: undefined } as unknown as ResolutionEvent)).toBe('cultist');
  });

  it('answers what the engine really emits', () => {
    const seen = new Set<string>();
    for (const id of FIXTURE_IDS) {
      for (const e of FIXTURE_TRACES[id]) seen.add(idOf(e) ?? '');
      const { state } = GAME_FIXTURES[id];
      if (state.outcome.status !== 'ongoing') continue;
      for (const { action } of getLegalActions(state)) {
        const step = applyAction(state, action);
        for (const e of step.events) {
          const burst = classifyCallout(e);
          if (!burst) continue;
          seen.add(burst.id);
          if (burst.id === 'move_shoggoth') expect(action.type).toBe('esotericist_move_shoggoth');
          if (action.type === 'defeat_cultist' && e.kind === 'cultist_defeated') {
            const at = burst.locations[0]!;
            expect(burst.id).toBe(state.locations[at].cultists - step.state.locations[at].cultists > 1 ? 'clean_sweep' : 'cultist');
          }
        }
      }
    }
    expect([...seen]).toEqual(expect.arrayContaining(['dread_rising', 'old_one']));
  });

  it('offers every burst by name, each short and finite', () => {
    for (const id of CALLOUT_IDS) {
      const burst = sampleBurst(id);
      expect(burst.durationMs).toBeGreaterThanOrEqual(550);
      expect(burst.durationMs).toBeLessThanOrEqual(1750);
      expect(burst.route === null).toBe(id !== 'move_shoggoth');
    }
  });
});
