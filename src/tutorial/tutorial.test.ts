import { describe, expect, it, vi } from 'vitest';
import type { StorageLike } from '../auth/wardGate';
import { getLegalActions } from '../engine/actions';
import { applyAction } from '../engine/resolver';
import { TUTORIAL_SCENARIO_IDS, buildTutorialScenario, type TutorialScenarioId } from '../engine/tutorialScenarios';
import type { GameAction } from '../engine/types';
import type { StateUpdatedEvent } from '../net';
import { SOUND_MUTED_KEY } from '../state';
import { TutorialTransport, tutorialMemoryStorage, type TutorialSignal } from './TutorialTransport';
import { remarkOn } from './coachRemark';
import { FALLBACK_STRATEGY_DECK, VERDICTS, parseStrategyDeck } from './strategyDeck';
import { EMPTY_PROGRESS, TUTORIAL_PROGRESS_KEY, completeModule, completeStep, loadTutorialProgress, saveTutorialProgress, visitStep } from './tutorialProgress';
import { TUTORIAL_STEPS, goalsFor, nextRequest, stepOf } from './tutorialSteps';

/** Storage that keeps a record of every key written to it. */
function spyStorage(seed: Readonly<Record<string, string>> = {}) {
  const items = new Map(Object.entries(seed));
  const writes: string[] = [];
  const storage: StorageLike = { getItem: (k) => items.get(k) ?? null, setItem: (k, v) => { writes.push(k); items.set(k, v); }, removeItem: (k) => { writes.push(k); items.delete(k); } };
  return { storage, writes, items };
}

function open(scenarioId: TutorialScenarioId, script: 'scenario' | null | readonly GameAction[] = 'scenario', anyOrder = false) {
  const memory = tutorialMemoryStorage();
  const transport = new TutorialTransport({ playerId: 'learner', playerName: 'Learner', scenarioId, storage: memory.local });
  const updates: StateUpdatedEvent[] = [];
  const signals: TutorialSignal[] = [];
  transport.subscribe('stateUpdated', (u) => updates.push(u));
  transport.startGame();
  transport.present(scenarioId, script, { anyOrder });
  transport.onSignal((s) => signals.push(s));
  return { transport, updates, signals, memory, state: () => transport.getLatestState()!.state };
}

const scriptOf = (id: TutorialScenarioId) => buildTutorialScenario(id).expectedScriptedActions!;
/** A legal first walk of step 2.1 that its script does not ask for. */
const stray = getLegalActions(buildTutorialScenario('tutorial_m2_1').state).map((l) => l.action).find((a) => a.type === 'walk' && a.to !== 'observatory_hill')!;

describe('The tutorial sandbox', () => {
  it('leaves the browser’s own storage alone, save for reading the player’s preferences', async () => {
    const real = spyStorage({ [SOUND_MUTED_KEY]: 'true', 'elder_seals.mirror.latest.v1': 'a live game', 'elder_seals.telemetry_archive.v1': '[1]' });
    vi.stubGlobal('window', { localStorage: real.storage, sessionStorage: real.storage });
    try {
      const memory = tutorialMemoryStorage(real.storage);
      expect(memory.local.getItem(SOUND_MUTED_KEY)).toBe('true');
      expect(memory.local.getItem('elder_seals.mirror.latest.v1')).toBeNull();
      const transport = new TutorialTransport({ playerId: 'learner', playerName: 'Learner', scenarioId: 'tutorial_m2_1', storage: memory.local });
      transport.startGame();
      for (const action of scriptOf('tutorial_m2_1')) expect((await transport.sendAction(action)).ok).toBe(true);
      expect(real.writes).toEqual([]);
      expect(real.items.get('elder_seals.mirror.latest.v1')).toBe('a live game');
      expect(real.items.get('elder_seals.telemetry_archive.v1')).toBe('[1]');
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('opens every board as its scenario sets it, offline, with the whole party in the learner’s hands', () => {
    for (const id of TUTORIAL_SCENARIO_IDS) {
      const { transport, state } = open(id, null);
      const scenario = buildTutorialScenario(id);
      expect(state().locations).toEqual(scenario.state.locations);
      expect(state().rngState).toBe(scenario.state.rngState);
      expect(transport.getConnectionInfo()).toMatchObject({ mode: 'solo', roomCode: null, inviteUrl: null });
      expect(transport.getLobby().players.flatMap((p) => p.assignedInvestigatorIds)).toEqual(scenario.state.investigators.map((i) => i.id));
      expect(transport.getEventHistory()).toHaveLength(scenario.initialEvents.length);
    }
  });
});

describe('The script', () => {
  it('holds back a legal move out of turn without touching the board, and says so as a signal', async () => {
    const { transport, signals, state } = open('tutorial_m2_1');
    const before = state();
    const result = await transport.sendAction(stray);
    expect(result).toMatchObject({ ok: false, reason: TutorialTransport.HELD });
    expect(state()).toBe(before);
    expect(signals).toEqual([{ kind: 'held' }]);
  });

  it('lets any legal move through once it is lifted, and takes up again after a reset', async () => {
    const { transport, state } = open('tutorial_m2_1');
    transport.setExploring(true);
    expect((await transport.sendAction(stray)).ok).toBe(true);
    transport.resetStep();
    expect(state().investigators[0]!.locationId).toBe('union_station');
    expect((await transport.sendAction(stray)).ok).toBe(false);
  });

  it('plays all 8 core-rules steps through, with one goal for every scripted action', async () => {
    for (const step of TUTORIAL_STEPS.m2) {
      const { transport, signals } = open(step.scenarioId!, 'scenario', step.anyOrder);
      const script = scriptOf(step.scenarioId!);
      expect(step.goals.filter((g) => g.until.kind === 'act')).toHaveLength(script.length);
      for (const action of script) expect(await transport.sendAction(action)).toMatchObject({ ok: true });
      expect(signals.flatMap((s) => (s.kind === 'acted' ? [s.part] : []))).toEqual(script.map((_, i) => i));
    }
  });

  it('takes the trade and the Relic of step 2.5 in either order', async () => {
    const { transport, signals } = open('tutorial_m2_5', 'scenario', true);
    for (const action of [...scriptOf('tutorial_m2_5')].reverse()) expect((await transport.sendAction(action)).ok).toBe(true);
    expect(signals.flatMap((s) => (s.kind === 'acted' ? [s.part] : []))).toEqual([1, 0]);
  });

  it('tells of a move before the table shows it, so the coach is asked about the board as it was', async () => {
    const { transport } = open('tutorial_m3_2p_opening', null);
    const order: string[] = [];
    transport.onSignal((s) => order.push(s.kind));
    transport.subscribe('stateUpdated', () => order.push('shown'));
    await transport.sendAction({ type: 'end_actions' });
    expect(order).toEqual(['acted', 'shown']);
  });

  it('lets nothing move while a step only looks around', async () => {
    const { transport } = open('tutorial_m1_ui', []);
    expect((await transport.sendAction({ type: 'walk', to: 'custom_house_lodge' })).ok).toBe(false);
  });

  it('gives back the walk of step 1.6 and its place in the script', async () => {
    const { transport, signals, state } = open('tutorial_m1_ui');
    await transport.sendAction({ type: 'walk', to: 'custom_house_lodge' });
    expect(transport.getUndoStatus().canUndo).toBe(true);
    expect((await transport.sendUndo()).ok).toBe(true);
    expect(state().investigators[0]!.locationId).toBe('old_port_precinct');
    expect(signals.at(-1)).toEqual({ kind: 'undone' });
    expect((await transport.sendAction({ type: 'walk', to: 'custom_house_lodge' })).ok).toBe(true);
  });
});

describe('The sample beat and the rewind', () => {
  it('plays a sample that changes nothing and that no later event can be mistaken for', async () => {
    const { transport, updates, signals, state } = open('tutorial_m1_ui');
    const before = state();
    const history = transport.getEventHistory();
    expect(transport.triggerPreviewBeat()).toBe(true);
    expect(transport.triggerPreviewBeat()).toBe(false);
    const sample = updates.at(-1)!;
    expect(sample.isInitialSync).toBe(false);
    expect(sample.events.length).toBeGreaterThanOrEqual(2);
    expect(sample.state).toBe(before);
    expect(Math.min(...sample.events.map((e) => e.seq))).toBeGreaterThan(before.eventSeq + 1000);
    transport.settlePreview();
    expect(updates.at(-1)).toMatchObject({ isInitialSync: true, events: [] });
    expect(transport.getEventHistory()).toEqual(history);
    expect(signals).toEqual([{ kind: 'previewed' }]);
  });

  it('rewinds a drill past a roll that undo refuses, luck and all', async () => {
    const { transport, signals, state } = open('tutorial_m2_2', null);
    const before = state();
    const cross: GameAction = { type: 'use_gate', to: 'portland_head_light' };
    await transport.sendAction(cross);
    const after = state();
    expect(after.investigators[0]!.sanity).toBe(3);
    expect(transport.getUndoStatus().canUndo).toBe(false);
    expect(transport.canRewind).toBe(true);
    expect(transport.rewindDrillStep()).toBe(true);
    expect(state()).toEqual(before);
    expect(signals.at(-1)).toEqual({ kind: 'rewound' });
    expect(transport.rewindDrillStep()).toBe(false);
    await transport.sendAction(cross);
    expect(state()).toEqual(after);
    expect(applyAction(before, cross).state).toEqual(after);
  });
});

describe('Lessons', () => {
  it('has 7, 8 and 3 steps, each worded for a mouse and for a thumb', () => {
    expect([TUTORIAL_STEPS.m1.length, TUTORIAL_STEPS.m2.length, TUTORIAL_STEPS.m3.length]).toEqual([7, 8, 3]);
    for (const step of [...TUTORIAL_STEPS.m1, ...TUTORIAL_STEPS.m2]) {
      expect(goalsFor(step, false).length).toBeGreaterThan(0);
      for (const g of goalsFor(step, false)) expect(g.desktop.length).toBeGreaterThan(10);
      for (const g of goalsFor(step, true)) { expect(g.phone.length).toBeGreaterThan(10); expect(g.phone).not.toMatch(/\b(click|hover|press [A-Z]\b|Ctrl)/i); }
    }
    for (const step of TUTORIAL_STEPS.m3) for (const n of [2, 3, 4] as const) expect(step.briefs![n].desktop).toMatch(/^Turn \d+\./);
  });

  it('walks each module to its end, and keeps the party size through the drills', () => {
    expect(nextRequest({ module: 'm1', step: 6 })).toEqual({ module: 'm1', step: 7 });
    expect(nextRequest({ module: 'm1', step: 7 })).toBeNull();
    expect(nextRequest({ module: 'm3', players: 3, drill: 'triage' })).toEqual({ module: 'm3', players: 3, drill: 'endgame' });
    expect(stepOf({ module: 'm2', step: 99 }).id).toBe('m2.8');
  });
});

describe('Progress', () => {
  it('keeps what was finished under one small key', () => {
    const { storage, writes, items } = spyStorage();
    const progress = completeModule(completeStep(visitStep(EMPTY_PROGRESS, 'm1', 'm1.7'), 'm1.7'), 'm1');
    saveTutorialProgress(progress, storage);
    expect(writes).toEqual([TUTORIAL_PROGRESS_KEY]);
    expect(items.get(TUTORIAL_PROGRESS_KEY)!.length).toBeLessThan(300);
    expect(loadTutorialProgress(storage)).toEqual(progress);
    expect(completeStep(progress, 'm1.7')).toBe(progress);
  });

  it('starts afresh on anything damaged, and survives a browser that refuses storage', () => {
    for (const bad of ['{', '[]', '7', '{"version":9}', 'null']) expect(loadTutorialProgress(spyStorage({ [TUTORIAL_PROGRESS_KEY]: bad }).storage)).toEqual(EMPTY_PROGRESS);
    const refusing: StorageLike = { getItem: () => { throw new Error('denied'); }, setItem: () => { throw new Error('denied'); }, removeItem: () => undefined };
    expect(loadTutorialProgress(refusing)).toEqual(EMPTY_PROGRESS);
    expect(() => saveTutorialProgress(EMPTY_PROGRESS, refusing)).not.toThrow();
  });
});

describe('The coach’s remark', () => {
  const walk: GameAction = { type: 'walk', to: 'observatory_hill' };
  const was = { winProb: 0.34, suggestions: [{ action: { type: 'defeat_cultist' } as GameAction, label: 'Defeat Cultist', prob: 0.6, reason: '' }] };
  it('tells a strong line from a risky one, and blames no one for the draw', () => {
    expect(remarkOn(walk, was, 0.39)).toMatchObject({ verdict: 'strong', delta: 5, text: 'Strong line — Win Prob 34% → 39% (+5pp).' });
    expect(remarkOn(walk, was, 0.27)).toMatchObject({ verdict: 'risky', delta: -7, text: 'Risky line — Win Prob 34% → 27% (-7pp). Coach preferred Defeat Cultist.' });
    expect(remarkOn(walk, { ...was, winProb: 0.012 }, 0.0081).text).toContain('Win Prob 1.2% → 0.8% (-0.4pp)');
    expect(remarkOn({ type: 'defeat_cultist' }, was, 0.3).verdict).toBe('strong');
    expect(remarkOn({ type: 'advance_draw' }, was, 0.2).verdict).toBe('fate');
  });
});

describe('The first strategy deck', () => {
  it('is a valid deck of 27 cards, 3 for each verdict at each party size', () => {
    expect(parseStrategyDeck(JSON.parse(JSON.stringify(FALLBACK_STRATEGY_DECK)))).toEqual(FALLBACK_STRATEGY_DECK);
    expect(FALLBACK_STRATEGY_DECK.cards).toHaveLength(27);
    for (const n of [2, 3, 4] as const) for (const v of VERDICTS) expect(FALLBACK_STRATEGY_DECK.cards.filter((c) => c.playerCount === n && c.verdict === v)).toHaveLength(3);
    for (const c of FALLBACK_STRATEGY_DECK.cards) { expect(c.headline.length).toBeLessThanOrEqual(48); expect(c.practiceDrillId).toBeDefined(); }
  });

  it('turns away a deck that is malformed, from another schema, or short of a party size', () => {
    const { cards } = FALLBACK_STRATEGY_DECK;
    expect(parseStrategyDeck(null)).toBeNull();
    expect(parseStrategyDeck({ ...FALLBACK_STRATEGY_DECK, schemaVersion: 2 })).toBeNull();
    expect(parseStrategyDeck({ ...FALLBACK_STRATEGY_DECK, cards: cards.filter((c) => c.playerCount !== 4) })).toBeNull();
    expect(parseStrategyDeck({ ...FALLBACK_STRATEGY_DECK, cards: [...cards, { ...cards[0], verdict: 'maybe', id: 'x' }] })).toBeNull();
  });
});
