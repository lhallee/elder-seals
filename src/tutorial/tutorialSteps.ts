/** Every lesson, step by step. The boards come from the engine's curated scenarios. Only the teaching is here. */
import type { TutorialDrillKind, TutorialModuleId, TutorialScenarioId } from '../engine/tutorialScenarios';
import type { TutorialGoal, TutorialSessionRequest, TutorialStepDef } from './types';

const node = (id: string) => `[data-node="${id}"]`;
const FIT = '[data-map-control="fit"]';
/** A place under a thumb: its card's own key once that is open, then the place, or whatever keeps it out of sight. */
const thumbed = (id: string, key: 'walk' | 'ping') => [`[data-peek="${id}"] [data-peek-${key}]`, node(id), '[data-peek] [aria-label="Close"]', FIT];
/** A desktop command. Its title ends in its hotkey for as long as it is legal. */
const command = (key: string) => `[aria-label="Actions"] button[title$="(${key})"]`;
const key = (category: string) => `[data-action="${category}"]`;
const sheet = (name: string) => `[data-sheet-tab="${name}"]`;
const confirm = '[role="dialog"] .gilt-btn:not(:disabled)';
const everywhere = (selector: string) => ({ desktop: selector, phone: selector });

const act = (ask: string, desktop: string, desktopTargets: readonly string[], phone: string, phoneTargets: readonly string[]): TutorialGoal => ({ until: { kind: 'act' }, ask, desktop, desktopTargets, phone, phoneTargets });

/* ------------------------------------ Module 1: the table itself ------------------------------------ */

const M1: readonly Omit<TutorialStepDef, 'module' | 'number' | 'id' | 'scenarioId'>[] = [
  {
    title: 'Read the Chart',
    takeaway: 'Every place tells you its Cultists, its distance from you, and where its Shoggoth is heading.',
    goals: [
      {
        until: { kind: 'see', desktop: '[data-inspected="portland_head_light"]', phone: '[data-peek="portland_head_light"]' }, ask: 'look at Portland Head Light',
        desktop: 'Rest the pointer on Portland Head Light. Its card gives Cultists, roads from you, and the Shoggoth’s path to an open Gate.', desktopTargets: [node('portland_head_light')],
        phone: 'Tap Portland Head Light to open its card: Cultists, roads from you, and the Shoggoth’s path.', phoneTargets: [node('portland_head_light'), FIT],
      },
      {
        until: { kind: 'tap', selector: '[data-map-control]' }, phoneOnly: true, ask: 'try the map keys',
        desktop: '', desktopTargets: [],
        phone: 'Now tap + to zoom, Fit for the whole chart, or Me to find your investigator. Pinching works too.', phoneTargets: [FIT, '[data-map-control="in"]'],
      },
    ],
  },
  {
    title: 'Raise the Threat Lens',
    takeaway: 'One glance shows the places due to be hit again, every 3-Cultist flashpoint, and each Shoggoth’s next step.',
    goals: [
      {
        until: { kind: 'see', ...everywhere('[data-lens-legend]') }, ask: 'turn the Threat Lens on',
        desktop: 'Press V, hold Alt, or click Threat Lens above. It lights hot cards, 3-Cultist flashpoints, and Shoggoth moves together.', desktopTargets: ['[data-lens-toggle]'],
        phone: 'Open Tools, then tap Threat Lens to light every danger on the chart.', phoneTargets: ['[data-lens-toggle]', sheet('tools')],
      },
      {
        until: { kind: 'gone', selector: '[data-lens-legend]' }, inOrder: true, ask: 'turn the Threat Lens off again',
        desktop: 'Study the legend at the foot of the chart, then press V again to lower the lens.', desktopTargets: ['[data-lens-toggle]'],
        phone: 'Close Tools and look around. Then tap the lit eye on this stage to lower the lens.', phoneTargets: ['[data-lens-off]', '[data-sheet] [aria-label="Close"]'],
      },
    ],
  },
  {
    title: 'Set the Pace of Events',
    takeaway: 'Events always play on this stage, at your speed, and the chart below never moves.',
    goals: [{
      until: { kind: 'preview' }, ask: 'watch the sample beat',
      desktop: 'Pick Norm or Fast, then click Preview Beat. Use Pause, Step Next, or Skip All while the sample Summoning plays.', desktopTargets: ['[data-tutorial-preview]'],
      phone: 'Tap Preview to play a sample Summoning. Use Step Next or Skip All as it runs. Event speed is under Tools.', phoneTargets: ['[data-tutorial-preview]'],
    }],
  },
  {
    title: 'See Every Hand',
    takeaway: 'Hands are open. A Gate is ready when one investigator can gather 5 Clues of its town, or 4 as the Detective.',
    goals: [{
      until: { kind: 'see', ...everywhere('[data-hand-column]') }, ask: 'open All Hands',
      desktop: 'Hover Portland in the four-town strip at the right to light its Gate, then press I or click All Hands.', desktopTargets: ['[data-all-hands]'],
      phone: 'Tap Team for seal readiness and who can trade now, then tap All Hands.', phoneTargets: ['[data-all-hands]', sheet('team')],
    }],
  },
  {
    title: 'Count Both Decks',
    takeaway: 'Wave 1 is what Cultists Regroup put back on top. Those exact places are hit next.',
    goals: [
      {
        until: { kind: 'see', ...everywhere('[data-ledger-tab="summoning"][aria-selected="true"]') }, ask: 'open the Deck Ledger',
        desktop: 'Click Discard at the top to open the Deck Ledger on Summoning Waves: hot cards, the discard pile, and the deep deck.', desktopTargets: ['[data-ledger-tab="summoning"]', '[data-open-discard]'],
        phone: 'Tap the monolith at the top, then Summoning, to see hot cards, the discard pile, and the deep deck.', phoneTargets: ['[data-ledger-tab="summoning"]', '[data-sheet="old_ones"] .gilt-btn', '[data-open-old-ones]'],
      },
      {
        until: { kind: 'see', ...everywhere('[data-ledger-tab="player"][aria-selected="true"]') }, ask: 'open the Player Discard tab',
        desktop: 'Now open the Player Discard tab for the Clues still to come and how soon Dread Rising is due.', desktopTargets: ['[data-ledger-tab="player"]', '[data-deck-gauge]'],
        phone: 'Now tap Player Discard for the Clues still to come and how soon Dread Rising is due.', phoneTargets: ['[data-ledger-tab="player"]', '[data-open-old-ones]'],
      },
    ],
  },
  {
    title: 'Undo Safely, Ping Freely',
    takeaway: 'Undo works until a die is rolled or a card is revealed. A ping spends nothing and everyone sees it.',
    goals: [
      act('walk Miriam to Custom House Lodge', 'Click Custom House Lodge to walk Miriam there for 1 action.', [node('custom_house_lodge')], 'Tap Custom House Lodge, then Walk Here.', thumbed('custom_house_lodge', 'walk')),
      {
        until: { kind: 'undo' }, inOrder: true, ask: 'take that walk back with Undo',
        desktop: 'Press Ctrl+Z or click Undo. No die was rolled, so the step and its action both come back.', desktopTargets: ['[data-undo]'],
        phone: 'Tap Undo on this stage. No die was rolled, so the step and its action both come back.', phoneTargets: ['[data-quick-undo]'],
      },
      {
        until: { kind: 'ping', at: 'observatory_hill' }, ask: 'ping Observatory Hill',
        desktop: 'Right-click Observatory Hill, or Shift+Click it, to ping it for the whole table.', desktopTargets: [node('observatory_hill')],
        phone: 'Press and hold Observatory Hill, or tap it and then Ping, to point it out to the table.', phoneTargets: thumbed('observatory_hill', 'ping'),
      },
    ],
  },
  {
    title: 'Ask the AI Coach',
    takeaway: 'The coach reads only what the table can see. Turn it off and it leaves nothing behind.',
    goals: [{
      until: { kind: 'see', ...everywhere('[data-coach-expand][aria-expanded="true"]') }, ask: 'open the AI Strategy Coach',
      desktop: 'Open the session menu at the top right, switch AI Strategy Coach on, close the menu, and expand the brass plate.', desktopTargets: ['[data-coach-expand]', '[data-ai-coach-toggle="false"]', '[data-session]'],
      phone: 'Open Menu, switch AI Strategy Coach on, close the menu, then tap the brass plate for its ranked advice.', phoneTargets: ['[data-coach-expand]', '[data-ai-coach-toggle="false"]', '[data-open-menu]'],
    }],
  },
];

/* ------------------------------------- Module 2: the rules in play ------------------------------------- */

const M2: readonly Omit<TutorialStepDef, 'module' | 'number' | 'id' | 'scenarioId'>[] = [
  {
    title: 'Walk, Then Take the Bus',
    takeaway: 'You have 4 actions Sane, 3 Insane. At a Bus Stop a Clue buys a ride to its town, or anywhere if it matches the town you are in.',
    goals: [
      act('walk to Observatory Hill', 'Click Observatory Hill, one road away, to walk there for 1 action.', [node('observatory_hill')], 'Tap Observatory Hill, then Walk Here, to spend 1 action.', thumbed('observatory_hill', 'walk')),
      act('walk back to Union Station', 'Walk back to Union Station. It is a Bus Stop, and only a Bus Stop offers the bus.', [node('union_station')], 'Walk back to Union Station. Only a Bus Stop offers the bus.', thumbed('union_station', 'walk')),
      act('ride to Penobscot Inn on the Bangor Clue', 'Press B for Take Bus, choose the Bangor Clue, then click Penobscot Inn.', ['[aria-label*="Bangor"][aria-pressed="false"]', '[data-hot="penobscot_inn"]', command('B')], 'Tap Bus, pick the Bangor Clue, then Penobscot Inn.', ['[data-fare="bangor"][aria-pressed="false"]', '[data-hot="penobscot_inn"]', '[data-destination="penobscot_inn"]', key('take_bus')]),
    ],
  },
  {
    title: 'Step Through a Gate',
    takeaway: 'Any open Gate leads to any other for 1 action, and always costs a Sanity roll: 2 faces in 6 are safe.',
    goals: [act('cross to Portland Head Light by Gate', 'Press G for Traverse Gate, then click Portland Head Light. Watch the Sanity Die land.', ['[data-hot="portland_head_light"]', command('G')], 'Tap Gate, then Portland Head Light. Watch the Sanity Die land.', ['[data-destination="portland_head_light"]', '[data-hot="portland_head_light"]', key('use_gate')])],
  },
  {
    title: 'Clear the Wharf',
    takeaway: 'Cultists never block a road, but a fourth in one place awakens an Old One. A slain Shoggoth gives a Relic.',
    anyOrder: true,
    goals: [
      act('defeat the Cultists here', 'Press C to Defeat Cultist. The Harpooner clears them all for 1 action. Others remove 1 at a time.', [command('C')], 'Tap Cultist. The Harpooner clears them all for 1 action. Others remove 1 at a time.', [key('defeat_cultist')]),
      act('defeat the Shoggoth here', 'Press S to Defeat Shoggoth. It costs the Harpooner 1 action once a turn, and everyone else 3.', [command('S')], 'Tap Shoggoth. It costs the Harpooner 1 action once a turn, and everyone else 3.', [key('defeat_shoggoth')]),
    ],
  },
  {
    title: 'Lose Your Mind, Then Mend It',
    takeaway: 'At 0 Sanity you lose 1 action a turn and your power changes. Sealing a Gate cures you. If everyone is Insane at once, you lose.',
    goals: [
      act('enter Portland Head Light', 'You have 1 Sanity. Click Portland Head Light, read the warning, and choose Proceed Anyway.', ['[data-guard-confirm]', node('portland_head_light')], 'You have 1 Sanity. Tap Portland Head Light, Walk Here, then Proceed Anyway.', ['[data-guard-confirm]', ...thumbed('portland_head_light', 'walk')]),
      act('seal the Gate you stand on', 'You are Insane, with the card below flipped. Press L and seal this Gate with your 4 Portland Clues.', [confirm, command('L')], 'You are Insane. Tap Seal and close this Gate with your 4 Portland Clues.', [confirm, key('seal_gate')]),
      act('choose a Sanctuary', 'Sealing cures you. Choose the Sanctuary where you wake, at full Sanity and with 1 more action.', ['[data-stage="prompt"] .gilt-btn'], 'Sealing cures you. Choose the Sanctuary where you wake.', ['[data-prompt-choices] .gilt-btn']),
    ],
  },
  {
    title: 'Trade a Clue, Play a Relic',
    takeaway: 'A Clue changes hands only inside its own town. Relics pass anywhere two investigators meet.',
    anyOrder: true,
    goals: [
      act('take the Portland Clue from Clara', 'Press T for Share Card and take Clara’s Portland Clue for 1 action.', ['[data-share-mate] button[aria-label^="Take"]', command('T')], 'Tap Share and take Clara’s Portland Clue for 1 action.', ['[data-share-mate] button[aria-label^="Take"]', key('trade_clue')]),
      act('play the Abyssal Fresnel Lens', 'Click the Abyssal Fresnel Lens in your hand. Its tags read Any Time and Roll Sanity. Play it for no action.', [confirm, '[data-relic-pill="fresnel_lens"]'], 'Open Hand and play the Abyssal Fresnel Lens. It costs no action, only a Sanity roll.', [confirm, '[data-hand-card="relic_fresnel_lens"]', sheet('hand')]),
    ],
  },
  {
    title: 'Seal a Gate',
    takeaway: 'Seal all 4 and you win at once. Each seal also clears 1 Cultist from every place in that town.',
    goals: [act('seal Portland Head Light', 'The Lens is at work, so 4 Portland Clues will do. Press L for Seal Gate and confirm. This is Gate 3 of 4.', [confirm, command('L')], 'The Lens is at work, so 4 Portland Clues will do. Tap Seal and confirm.', [confirm, key('seal_gate')])],
  },
  {
    title: 'Draw, and Dread Rising',
    takeaway: 'Never forget step 4. The places just discarded go back on top of the Summoning deck. Check them in the Deck Ledger.',
    goals: [
      act('end your actions', 'No actions are left. Press E for End Actions.', [command('E')], 'No actions are left. Tap End.', [key('end_actions')]),
      act('draw your 2 cards', 'Draw 2 Player Cards. One is Dread Rising: a Sanity roll, an Old One, a Shoggoth, then Cultists Regroup.', ['[data-phase-command]'], 'Draw 2 Cards. One is Dread Rising. Step through all 4 of its beats.', ['[data-phase-command]']),
      act('discard down to 7 cards', 'You hold 8 cards and the limit is 7. Choose one to discard.', [], 'You hold 8 cards and the limit is 7. Choose one to discard.', []),
    ],
  },
  {
    title: 'The Summoning, and How You Lose',
    takeaway: 'The fourth Old One lifts the Summoning rate from 2 to 3. Learn the 5 ways an expedition ends.',
    goals: [act('reveal the Summoning cards', 'Reveal Summoning Cards. The first moves a Shoggoth toward a Gate. The second strikes a place already holding 3 Cultists.', ['[data-phase-command]'], 'Tap Reveal Summoning. One card moves a Shoggoth. The other strikes 3 Cultists.', ['[data-phase-command]'])],
  },
];

/* -------------------------------------- Module 3: playing to win -------------------------------------- */

const M3: readonly (Omit<TutorialStepDef, 'module' | 'number' | 'id' | 'scenarioId' | 'goals'> & { readonly drill: TutorialDrillKind })[] = [
  {
    title: 'Opening Consolidation', drill: 'opening',
    takeaway: 'Openings that trade a Clue on Turn 1 win more often than openings that only walk.',
    briefs: {
      2: { desktop: 'Turn 1. Both hands hold 2 Portland Clues and you share a space in Portland. Trade now, or clear Observatory Hill first?', phone: 'Turn 1. You both hold 2 Portland Clues, side by side. Trade now, or clear Observatory Hill?' },
      3: { desktop: 'Turn 1. Four Portland Clues sit in three hands at one table. Who should carry them, and who clears Observatory Hill?', phone: 'Turn 1. Four Portland Clues in three hands. Who carries them, and who clears Observatory Hill?' },
      4: { desktop: 'Turn 1. Four Portland Clues are split across four small hands. Gather them before the party scatters, or fight first?', phone: 'Turn 1. Four Portland Clues across four small hands. Gather them, or fight first?' },
    },
  },
  {
    title: 'Hot-Wave & Shoggoth Triage', drill: 'triage',
    takeaway: 'Answer what is certain first: a hot card on 3 Cultists, then a Shoggoth 1 step from a Gate.',
    briefs: {
      2: { desktop: 'Turn 6. Observatory Hill has 3 Cultists and tops the deck, a Shoggoth stands 1 step from a Gate, and 10 Cultists remain. Two of you must choose.', phone: 'Turn 6. A hot 3-stack, a Shoggoth 1 step from a Gate, and 10 Cultists left.' },
      3: { desktop: 'Turn 6. Observatory Hill and the Salvage Yard both hold 3 Cultists in Wave 1, and a Shoggoth is 1 step from a Gate. Split the work.', phone: 'Turn 6. Two hot 3-stacks and a Shoggoth 1 step from a Gate. Split the work.' },
      4: { desktop: 'Turn 6. Two hot 3-stacks, a Shoggoth 1 step from a Gate, and 10 Cultists left. With four turns between yours, what cannot wait?', phone: 'Turn 6. Two hot 3-stacks and a near Shoggoth. What cannot wait four turns?' },
    },
  },
  {
    title: 'Endgame Gate Race', drill: 'endgame',
    takeaway: 'Play the Fresnel Lens before the seal it is meant for, and count the turns the Player deck has left.',
    briefs: {
      2: { desktop: 'Turn 11. Two Gates remain. You hold 3 Portland Clues and the Fresnel Lens, and Evelyn stands beside you with a fourth. What order wins?', phone: 'Turn 11. 3 Portland Clues, the Lens, and a fourth Clue beside you. What order wins?' },
      3: { desktop: 'Turn 11. Two Gates remain. Portland can close this turn, and Miriam waits at Bass Harbor Light with 3 Clues. Sequence the Relics.', phone: 'Turn 11. Portland can close now, and Miriam waits at Bass Harbor Light. Sequence the Relics.' },
      4: { desktop: 'Turn 11. Two Gates remain and the deck is thin. Portland can close now. Who carries the last Bar Harbor Clues to Miriam?', phone: 'Turn 11. Portland can close now. Who brings Miriam the last Bar Harbor Clues?' },
    },
  },
];

const numbered = (module: 'm1' | 'm2', steps: typeof M1): readonly TutorialStepDef[] => steps.map((s, i) => ({ ...s, module, number: i + 1, id: `${module}.${i + 1}`, scenarioId: (module === 'm1' ? 'tutorial_m1_ui' : `tutorial_m2_${i + 1}`) as TutorialScenarioId }));

export const TUTORIAL_STEPS: Readonly<Record<TutorialModuleId, readonly TutorialStepDef[]>> = {
  m1: numbered('m1', M1),
  m2: numbered('m2', M2),
  m3: M3.map((s, i) => ({ ...s, module: 'm3', number: i + 1, id: `m3.${s.drill}`, scenarioId: null, goals: [] })),
};

export interface TutorialModuleInfo { readonly id: TutorialModuleId; readonly numeral: string; readonly title: string; readonly minutes: number; readonly blurb: string }

export const TUTORIAL_MODULES: readonly TutorialModuleInfo[] = [
  { id: 'm1', numeral: 'I', title: 'UI Mastery', minutes: 3, blurb: 'The chart, the Threat Lens, open hands, both decks, Undo, pings, and the AI Coach.' },
  { id: 'm2', numeral: 'II', title: 'Core Rules', minutes: 6, blurb: 'Play every kind of turn for yourself, from your first walk to Dread Rising.' },
  { id: 'm3', numeral: 'III', title: 'Winning Strategy', minutes: 5, blurb: 'Live drills where the AI Coach weighs each move, and cards on what wins and loses.' },
];

/** A drill holds for 2 full turns, or until the expedition ends. */
export const DRILL_TURNS = 2;

export const LOSS_CONDITIONS: readonly { readonly title: string; readonly text: string }[] = [
  { title: 'Cthulhu awakens', text: 'The seventh Old One turns over.' },
  { title: 'Cultists run out', text: 'One must be placed and none are left.' },
  { title: 'Shoggoths run out', text: 'One must be placed and none are left.' },
  { title: 'The deck runs dry', text: 'Fewer than 2 Player cards are left to draw.' },
  { title: 'Every mind is lost', text: 'All investigators are Insane at once.' },
];

/** The step a request opens. A number out of range lands on the nearest step. */
export function stepOf(request: Exclude<TutorialSessionRequest, { module: 'hub' }>): TutorialStepDef {
  const steps = TUTORIAL_STEPS[request.module];
  return request.module === 'm3' ? steps.find((s) => s.drill === request.drill)! : steps[Math.max(0, Math.min(steps.length - 1, Math.floor(request.step) - 1))]!;
}

/** What follows a step, or null at the end of its module. */
export function nextRequest(request: Exclude<TutorialSessionRequest, { module: 'hub' }>): TutorialSessionRequest | null {
  const step = stepOf(request);
  const next = TUTORIAL_STEPS[request.module][step.number];
  if (!next) return null;
  return request.module === 'm3' ? { ...request, drill: next.drill! } : { module: request.module, step: next.number };
}

/** The parts of a step this screen asks for. */
export const goalsFor = (step: TutorialStepDef, isPhone: boolean): readonly TutorialGoal[] => step.goals.filter((g) => isPhone || !g.phoneOnly);
