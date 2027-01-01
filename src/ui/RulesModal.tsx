import { GraduationCap, Search, X } from 'lucide-react';
import { Suspense, lazy, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { InvestigatorPawnSvg, OldOneArtworkSvg, RelicArtworkSvg, SanityDieSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { DIFFICULTIES, INVESTIGATORS, LOCATIONS, OLD_ONES, RELICS, SANITY_DIE_DEFINITIONS, TOWNS } from '../engine/catalog';
import type { TutorialSessionRequest } from '../tutorial/types';
import type { PlayerCount } from '../engine/types';
import { useEscape } from './useEscape';

/** The measured cards come with the tutorial, and are fetched only when their tab is opened. */
const StrategyCardsView = lazy(() => import('../tutorial/StrategyCardsView').then((m) => ({ default: m.StrategyCardsView })));

export const RULE_TABS = ['Turn Flow', 'Actions & Sanity', 'Dread Rising & Awakening', 'Investigators', 'Great Old Ones', 'Relics', 'Strategy Guide', 'Hotkeys'] as const;
export type RuleTab = (typeof RULE_TABS)[number];

interface Entry { readonly tab: RuleTab; readonly title: string; readonly note?: string; readonly body: readonly string[]; readonly art?: ReactNode; /** Alternatives, each a chord of keycaps. */ readonly keys?: readonly (readonly string[])[] }

const e = (tab: RuleTab, title: string, body: readonly string[], note?: string, art?: ReactNode): Entry => ({ tab, title, body, note, art });

const k = (title: string, keys: readonly (readonly string[])[], body: string): Entry => ({ tab: 'Hotkeys', title, keys, body: [body] });

const HOTKEYS: readonly Entry[] = [
  k('Walk', [['W']], 'Aim a Walk'), k('Take Bus', [['B']], 'Aim a ride'), k('Traverse Gate', [['G']], 'Aim a crossing'),
  k('Defeat Cultist', [['C']], 'At your location'), k('Defeat Shoggoth', [['S']], 'At your location'), k('Share Card', [['T']], 'Trade a Clue or Relic'),
  k('Seal Gate', [['L']], 'Spend matching Clues'), k('Role Ability', [['R']], 'Your role’s command'), k('End Actions', [['E']], 'Move on to drawing'),
  k('All Hands', [['I']], 'Every hand, face up'), k('Threat Lens', [['V'], ['hold Alt']], 'Light every danger on the map'), k('Undo', [['Ctrl', 'Z']], 'Until a roll or card reveal'),
  k('Map Ping', [['Right-click'], ['Shift', 'Click']], 'Point a teammate at a location'), k('Pause or Resume', [['Space']], 'While events play'), k('Hotkeys', [['?']], 'This page'), k('Cancel or Close', [['Esc']], 'Stop aiming, or close a window'),
];

function KeyCaps({ keys }: { keys: NonNullable<Entry['keys']> }) {
  return (
    <span className="flex items-center gap-1.5">
      {keys.map((chord, i) => (
        <span key={chord.join()} className="flex items-center gap-1">{i > 0 && <span className="text-[13px] italic">or</span>}{chord.map((cap, j) => <span key={cap} className="flex items-center gap-1">{j > 0 && <span className="text-[13px]">+</span>}<kbd className="num inline-flex h-[27px] min-w-[27px] items-center justify-center whitespace-nowrap rounded-[4px] px-1.5 text-[13px] font-semibold text-[#ffe9b8]" style={{ background: 'linear-gradient(180deg,#4a402c,#241e13)', boxShadow: 'inset 0 0 0 1px #b89347, 0 2px 0 #120d05' }}>{cap}</kbd></span>)}</span>
      ))}
    </span>
  );
}

const ENTRIES: readonly Entry[] = [
  ...HOTKEYS,
  e('Turn Flow', '1. Actions', ['Take up to 4 actions while Sane, or 3 while Insane. The Coastal Physician has 5 and 4. Repeat actions freely, or stop early.']),
  e('Turn Flow', '2. Draw Cards', ['Draw 2 cards together from the Player deck. If fewer than 2 remain, the expedition is lost.', 'Resolve any Dread Rising card completely, then discard or play Relics down to the hand limit of 7.']),
  e('Turn Flow', '3. Summoning', ['Reveal Summoning cards one at a time, equal to the Summoning rate locked at the start of this step.', 'Each places 1 Cultist on its location. If it carries the Shoggoth-move icon, every Shoggoth then moves 1 location toward the nearest open Gate.']),
  e('Turn Flow', 'Victory', ['Seal all 4 Gates. The expedition wins at once.']),
  e('Turn Flow', 'Defeat', ['Cthulhu awakens, a Cultist or Shoggoth must be placed and none remain, the Player deck cannot supply 2 cards, or every investigator is Insane.']),
  e('Turn Flow', 'Difficulty', Object.values(DIFFICULTIES).map((d) => `${d.label}: ${d.description}`)),
  ...Object.values(TOWNS).map((t) => e('Turn Flow', t.name, [`${t.subtitle}.`, `Gate at ${LOCATIONS[t.gateLocationId].name}. Bus Stop at ${t.busStopIds.map((b) => LOCATIONS[b].name).join(' and ')}. Connected to ${t.connectedTowns.map((c) => TOWNS[c].name).join(' and ')}.`], t.region, <TownEmblemSvg town={t.id} size={54} />)),
  e('Actions & Sanity', 'Walk', ['Move to a location joined by road, rail, or packet line.'], '1 action'),
  e('Actions & Sanity', 'Take the Bus', ['From a Bus Stop, discard a Clue to reach any location in that Clue’s town. Discard a Clue matching the town you stand in to reach any location at all.'], '1 action'),
  e('Actions & Sanity', 'Traverse Gate', ['From an open Gate, move to any other open Gate, then roll the Sanity Die.'], '1 action'),
  e('Actions & Sanity', 'Defeat Cultist', ['Remove 1 Cultist from your location.'], '1 action'),
  e('Actions & Sanity', 'Defeat Shoggoth', ['Spend all 3 actions in the same turn to remove 1 Shoggoth from your location, then draw a Relic from the reserve.'], '3 actions'),
  e('Actions & Sanity', 'Share a Clue or Relic', ['Two investigators in the same location may pass 1 card. A Clue must match the town you are both in. A Relic may be passed anywhere.'], '1 action'),
  e('Actions & Sanity', 'Seal a Gate', ['On an open Gate, discard 5 Clues matching its town. Then remove 1 Cultist from each location in that town.', 'An Insane investigator who seals a Gate moves to Cedar Chapel or Quoddy Infirmary, recovers fully, and gains 1 action.'], '1 action'),
  e('Actions & Sanity', 'When to roll', ['Roll after traversing a Gate, after playing most Relics, when you enter a Shoggoth’s location or one enters yours, and at the start of each Dread Rising card.', 'At 0 Sanity you become Insane. Flip your card and lose 1 action per turn.']),
  ...SANITY_DIE_DEFINITIONS.map((d) => e('Actions & Sanity', d.label, [d.effectText], `${d.countOutOfSix} of 6 faces`, <SanityDieSvg face={d.face} size={58} />)),
  e('Dread Rising & Awakening', '1. Fight the Madness', ['The active investigator rolls the Sanity Die.']),
  e('Dread Rising & Awakening', '2. Awakening', ['Turn over the next Old One on the track and apply its effect at once.']),
  e('Dread Rising & Awakening', '3. A Shoggoth Appears', ['Draw the bottom Summoning card, place 1 Shoggoth there, and discard the card. A warded town turns it away.']),
  e('Dread Rising & Awakening', '4. Cultists Regroup', ['Shuffle the Summoning discard pile and place it on top of the Summoning deck. The same places will be hit again.']),
  e('Dread Rising & Awakening', 'Rite of Awakening', ['If a location holding 3 Cultists would receive another, do not place it. Awaken the next Old One instead.', 'A Shoggoth already on an open Gate that must move leaves the board and also awakens the next Old One.']),
  e('Dread Rising & Awakening', 'Summoning rate', ['The rate is 2 until the fourth Old One awakens, then 3. The seventh is Cthulhu, and the expedition is lost.']),
  ...Object.values(INVESTIGATORS).map((i) => e('Investigators', i.name, [`Sane, ${i.sane.maxActions} actions: ${i.sane.rulesBullets.join(' ')}`, `Insane, ${i.insane.maxActions} actions: ${i.insane.rulesBullets.join(' ')}`], `${i.personaName}, ${i.hometown}`, <InvestigatorPawnSvg id={i.id} size={56} />)),
  ...Object.values(OLD_ONES).map((o) => e('Great Old Ones', o.name, [o.rulesText, ...(o.clarification ? [o.clarification] : [])], `${o.epithet}. ${o.kind === 'permanent' ? 'Permanent ∞' : o.kind === 'instant' ? 'Instant' : 'Ends the game'}`, <span className="flex h-[62px] w-[62px] items-center justify-center rounded-[3px] bg-[#38101a]"><OldOneArtworkSvg oldOneId={o.id} size={54} /></span>)),
  ...Object.values(RELICS).map((r) => e('Relics', r.name, [r.rulesText, ...(r.clarification ? [r.clarification] : [])], `${r.actionsPhaseOnly ? 'Actions Only' : 'Any Time'}, ${r.requiresSanityRoll ? 'Roll Sanity' : 'No Roll'}`, <RelicArtworkSvg relicId={r.id} size={66} />)),
];

export interface RulesModalProps { readonly initialTab?: RuleTab; /** Opens the tutorial, at its hub or at one drill, once the manual has closed. */ readonly onOpenTutorial?: (request: TutorialSessionRequest) => void; /** How many are at the table, whose cards are shown first. */ readonly players?: PlayerCount; readonly onClose: () => void }

export function RulesModal({ initialTab = 'Turn Flow', onOpenTutorial, players, onClose }: RulesModalProps) {
  const [tab, setTab] = useState<RuleTab>(initialTab);
  const [query, setQuery] = useState('');
  useEscape(onClose);
  const q = query.trim().toLowerCase();
  // On a phone the tabs run past the edge, so the one in use is brought into the row's view.
  const row = useRef<HTMLDivElement>(null);
  useEffect(() => { row.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ inline: 'center', block: 'nearest' }); }, [tab]);
  const shown = useMemo(() => ENTRIES.filter((x) => (q ? `${x.title} ${x.note ?? ''} ${x.body.join(' ')}`.toLowerCase().includes(q) : x.tab === tab)), [q, tab]);
  return (
    <div className="absolute inset-0 z-[80] flex items-center justify-center bg-[#050302]/75 p-6 phone:px-1.5 phone:pb-[max(6px,env(safe-area-inset-bottom))] phone:pt-[max(6px,env(safe-area-inset-top))]" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Field manual" onClick={(ev) => ev.stopPropagation()} className="parchment a-rise flex h-[800px] max-h-full w-[1120px] max-w-full flex-col rounded-[4px] p-7 phone:max-h-[min(100%,92dvh)] phone:p-3" style={{ border: '3px solid #8d6d30', boxShadow: '0 30px 80px rgb(0 0 0 / .8)' }}>
        <div className="flex items-center justify-between gap-6 phone:flex-col phone:items-stretch phone:gap-1.5 lying:flex-row lying:items-center">
          <div><h2 className="font-display text-[28px] font-bold leading-none phone:text-[20px]">Field Manual, 1926</h2><p className="mt-1.5 text-[16px] italic text-[#7a2c24] phone:hidden">For investigators on the coast of Maine</p></div>
          <div className="flex items-center gap-3 phone:gap-1">{onOpenTutorial && <button type="button" data-open-tutorial onClick={() => onOpenTutorial({ module: 'hub' })} className="brass-btn flex h-10 flex-none items-center gap-2 whitespace-nowrap px-3.5 text-[15px] font-semibold text-[#eadfc8] phone:h-11 phone:px-2.5 phone:text-[14px]"><GraduationCap size={18} /><span><span className="phone:hidden lying:inline">Interactive </span>Tutorial</span></button>}<div className="relative w-[290px] phone:w-auto phone:flex-1"><Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2" /><input className="field h-10 pl-9 text-[16px]" style={{ paddingLeft: 36 }} placeholder="Search every rule" aria-label="Search the rules" value={query} onChange={(ev) => setQuery(ev.target.value)} /></div><button type="button" onClick={onClose} aria-label="Close the manual" className="rounded p-1.5 hover:bg-black/10 phone:flex phone:items-center phone:justify-center"><X size={24} /></button></div>
        </div>
        <div ref={row} className="thumb-row mt-5 flex-none gap-1 border-b-2 border-[#241b13] phone:mt-2 phone:[&>button]:flex-none phone:[&>button]:px-3" role="tablist">
          {RULE_TABS.map((t) => <button key={t} type="button" role="tab" aria-selected={!q && t === tab} onClick={() => { setTab(t); setQuery(''); }} className="flex-1 whitespace-nowrap rounded-t-[3px] px-2 py-2 font-display text-[13.500px] font-bold" style={!q && t === tab ? { background: '#241b13', color: '#f3dda0' } : { background: 'rgb(90 62 28 / .16)' }}>{t}</button>)}
        </div>
        {!q && tab === 'Strategy Guide' ? (
          <div className="mt-4 flex min-h-0 flex-1 flex-col phone:mt-2.5" role="tabpanel"><Suspense fallback={<p className="py-16 text-center text-[17px] italic">Fetching the cards.</p>}><StrategyCardsView initialPlayers={players} onPractice={onOpenTutorial && ((n, drill) => onOpenTutorial({ module: 'm3', players: n, drill }))} /></Suspense></div>
        ) : <div className="scroll-brass mt-4 grid min-h-0 flex-1 auto-rows-min grid-cols-2 gap-x-10 gap-y-5 short:gap-y-3.5 overflow-y-auto pr-3 phone:mt-2.5 phone:grid-cols-1 phone:overscroll-contain phone:pr-1 lying:grid-cols-2 lying:gap-x-5" role="tabpanel">
          {shown.map((x) => x.keys ? (
            <section key={x.tab + x.title} data-hotkey className="flex items-center justify-between gap-4 border-b border-[#241b13]/25 pb-3 short:pb-1.5">
              <div className="min-w-0"><h3 className="font-display text-[16px] font-bold leading-tight">{x.title}</h3><p className="text-[15px] leading-[18px]">{x.body[0]}</p></div>
              <KeyCaps keys={x.keys} />
            </section>
          ) : (
            <section key={x.tab + x.title} className="flex gap-4 border-b border-[#241b13]/25 pb-4">
              {x.art && <div className="flex w-[66px] flex-none items-start justify-center pt-1">{x.art}</div>}
              <div><h3 className="font-display text-[17px] font-bold leading-tight">{x.title}</h3>{x.note && <div className="text-[14.500px] italic text-[#7a2c24]">{x.note}</div>}{x.body.map((b) => <p key={b} className="mt-1 text-[16px] leading-[20px]">{b}</p>)}</div>
            </section>
          ))}
          {shown.length === 0 && <p className="col-span-2 phone:col-span-1 py-16 text-center text-[17px] italic">No rule mentions “{query}”. Try a shorter word, such as seal or bus.</p>}
        </div>}
      </div>
    </div>
  );
}
