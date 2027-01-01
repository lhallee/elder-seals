/**
 * The phone's table. A slim bar and one fixed stage sit above the chart, and everything a hand
 * needs sits below it, in reach of one thumb. Turned on its side, the dock becomes a right-hand panel.
 */
import { Bus, Eye, HandHelping, Hand, Lock, Menu, RefreshCw, Undo2, Users, Wrench, X } from 'lucide-react';
import { memo, useEffect, useState, type CSSProperties, type ReactNode } from 'react';
import { ActionLanternSvg, CultistTokenSvg, ElderCrestSvg, InvestigatorPawnSvg, RelicArtworkSvg, SanityOrbSvg, ShoggothTokenSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { LOCATIONS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type { ActionCategory, BlockedActionReason, GameState, HandCard, InvestigatorState, LegalAction, LocationId, RelicId, TurnPhase } from '../engine/types';
import type { SpectatorPeer } from '../net';
import { DOCK_BUTTONS, TradeCount, type DockButton, type PhaseCommand } from './ActionDock';
import { PhoneTheater, type EventTheaterProps } from './EventTheater';
import type { StageGuard } from './GameStageBar';
import { HandCount, sideRules } from './InvestigatorSheet';
import type { PromptBrief, PromptChoice } from './PendingPromptModal';
import { PhoneWatcherBadge, WatchPills, type WatchLens } from './Spectators';
import type { TargetingTrayProps } from './TargetingTray';
import { FREE_HOP, actionsOf, nextLooseMoves } from './targeting';
import { TOWN_SHORT, type SealReadiness } from './teamInventory';

export type PhoneSheet = 'hand' | 'team' | 'tools' | 'old_ones' | 'menu';

/* ------------------------------------ Top bar ------------------------------------ */

const PHASE_SHORT: Readonly<Record<TurnPhase, string>> = { actions: 'ACT', draw: 'DRAW', summon: 'SUMMON', game_over: 'OVER' };

export interface MobileTopBarProps {
  readonly landscape: boolean;
  readonly turnNumber: number;
  readonly phase: TurnPhase;
  readonly gates: GameState['gates'];
  readonly cultistSupply: number;
  readonly shoggothSupply: number;
  readonly deckCount: number;
  readonly summoningRate: number;
  readonly awake: number;
  /** Set online, where the line to the other players can drop. */
  readonly lineInk: string | null;
  /** Shown only while someone is watching, where the crest would stand. */
  readonly spectators: readonly SpectatorPeer[];
  readonly spectatorCount: number;
  readonly onOpenOldOnes: () => void;
  readonly onOpenMenu: () => void;
  /** Set while the line is poor: one tap fetches the board afresh. It stands where the crest did, and goes when the line mends. */
  readonly onResync: (() => void) | null;
}

function MiniGauge({ icon, value, label, low }: { icon: ReactNode; value: number; label: string; low: boolean }) {
  return <span className="flex w-[29px] flex-col items-center justify-center leading-none" role="img" aria-label={`${label}: ${value}`}><span className="flex h-[20px] items-center">{icon}</span><span className="num mt-[2px] text-[13px] font-semibold leading-[13px]" style={{ color: low ? '#ff8d92' : '#f3e6c6' }}>{value}</span></span>;
}

const DeckGlyph = () => <svg viewBox="0 0 22 28" width="14" height="18" aria-hidden><path d="M5 1H21V23H5z" fill="#785c26" stroke="#120c04" /><path d="M1 5H17V27H1z" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.3" /><path d="M9 10L13 16 9 22 5 16z" fill="none" stroke="#7a2c24" strokeWidth="1.5" /></svg>;
const RateGlyph = () => <svg viewBox="-10 -10 20 20" width="18" height="18" aria-hidden><circle r="9" fill="#7a1a20" stroke="#e9a94c" strokeWidth="1.4" /><path d="M-6 0Q0-5.500 6 0 0 5.500-6 0z" fill="#ffe3b2" /><circle r="2.300" fill="#2a0712" /></svg>;

export const MobileTopBar = memo(function MobileTopBar(p: MobileTopBarProps) {
  const sealed = TOWN_IDS.filter((t) => p.gates[t].sealed).length;
  const button = 'brass-btn relative flex h-11 w-11 flex-none items-center justify-center';
  return (
    <header className="iron safe-top relative z-30 flex-none" data-phone-top>
      <div className={`flex items-center justify-between gap-1 pl-2 pr-1.5 ${p.landscape ? 'h-[42px]' : 'h-[50px]'}`}>
        <div className="flex min-w-0 items-center gap-1.5">
          {p.onResync ? <button type="button" data-quick-resync onClick={p.onResync} aria-label="Resync with the table" className={`flex flex-none flex-col items-center justify-center gap-px rounded-[6px] text-[11.5px] font-bold leading-[12px] text-[#2b1804] active:brightness-125 ${p.landscape ? '!h-[38px] !min-h-0 w-[46px]' : 'h-11 w-[46px]'}`} style={{ background: 'linear-gradient(180deg,#ffcf78,#d9963a)', boxShadow: '0 0 0 1px #5a3a0c' }}><RefreshCw size={16} />Resync</button>
            : p.spectatorCount > 0 ? <PhoneWatcherBadge spectators={p.spectators} landscape={p.landscape} /> : <ElderCrestSvg size={p.landscape ? 30 : 32} className="flex-none" />}
          <div className="leading-none">
            <div className="flex items-center gap-[3px]" role="img" aria-label={`${sealed} of 4 Gates sealed`}>
              {TOWN_IDS.map((t) => <span key={t} className="h-[10px] w-[10px] rounded-full" style={{ background: p.gates[t].sealed ? 'radial-gradient(circle at 35% 30%,#a5f5d2,#2c8c6e 60%,#0c3a2e)' : 'radial-gradient(circle,#d2527a,#4b2286 65%,#150a2b)', boxShadow: `0 0 0 1px ${p.gates[t].warded ? '#fff3c9' : '#b89347'}` }} />)}
              <span className="num ml-[2px] text-[12px] font-semibold text-[#f3e6c6]">{sealed}/4</span>
            </div>
            <div className="mt-[4px] whitespace-nowrap text-[12.5px] font-semibold leading-[13px] text-[#f3dda0]" aria-label={`Turn ${p.turnNumber}`}><span className="num text-[12px]">T{p.turnNumber}</span> · {PHASE_SHORT[p.phase]}</div>
          </div>
        </div>
        <div className="flex flex-none items-center gap-[2px]">
          <MiniGauge icon={<CultistTokenSvg size={20} />} value={p.cultistSupply} label="Cultists left in supply" low={p.cultistSupply <= 6} />
          <MiniGauge icon={<ShoggothTokenSvg size={21} />} value={p.shoggothSupply} label="Shoggoths left in supply" low={p.shoggothSupply <= 1} />
          <MiniGauge icon={<DeckGlyph />} value={p.deckCount} label="Cards left in the Player deck" low={p.deckCount <= 8} />
          <MiniGauge icon={<RateGlyph />} value={p.summoningRate} label="Summoning cards each turn" low={p.summoningRate > 2} />
        </div>
        <div className="flex flex-none gap-1">
          <button type="button" data-open-old-ones className={button} onClick={p.onOpenOldOnes} aria-label="Old Ones & Decks" title="Old Ones & Decks">
            <svg viewBox="0 0 24 26" width="21" height="23" aria-hidden><path d="M5 2H19L22 7V25H2V7Z" fill="#3b3833" stroke="#d9b563" strokeWidth="1.5" /><path d="M6 14Q12 8.500 18 14 12 19.500 6 14z" fill={p.awake > 0 ? '#ffb547' : 'none'} stroke="#ffe3b2" strokeWidth="1.3" /><circle cx="12" cy="14" r="2.100" fill="#17040a" /></svg>
            {p.awake > 0 && <span className="num absolute -right-[3px] -top-[2px] flex h-[17px] min-w-[17px] items-center justify-center rounded-full bg-[#9c1530] px-1 text-[12px] font-semibold leading-none text-[#ffe9d8]" style={{ boxShadow: '0 0 0 1px #e9a94c' }}>{p.awake}</span>}
          </button>
          <button type="button" data-open-menu className={button} onClick={p.onOpenMenu} aria-label="Menu" title="Menu"><Menu size={21} />{p.lineInk && <span className="absolute right-[5px] top-[5px] h-[9px] w-[9px] rounded-full" style={{ background: p.lineInk, boxShadow: '0 0 0 1.500px #17130c' }} />}</button>
        </div>
      </div>
    </header>
  );
});

/* ------------------------------------- Stage ------------------------------------- */

export interface MobileStageProps {
  readonly landscape: boolean;
  readonly theater: EventTheaterProps | null;
  readonly guard: StageGuard | null;
  readonly onCancelGuard: () => void;
  readonly prompt: PromptBrief | null;
  readonly actor: InvestigatorState;
  readonly heading: string;
  readonly hint: string;
  /** Relics now at work on the whole table. */
  readonly atWork: readonly { readonly relicId: RelicId; readonly label: string }[];
  readonly lensOn: boolean;
  readonly onToggleLens: () => void;
  readonly canUndo: boolean;
  readonly onUndo: () => void;
  /** A lesson's own strip. It stands in for the guide, and gives way to everything else as the guide does. */
  readonly tutorial?: ReactNode;
}

function Strip({ tone, art, title, text, landscape, children }: { tone: CSSProperties; art: ReactNode; title: string; text: string; landscape: boolean; children?: ReactNode }) {
  // Beside two buttons an upright phone has room for four short lines, and a long title takes them all.
  const tight = children !== undefined && !landscape;
  const alone = tight && title.length >= 34;
  return (
    <div className="a-stage absolute inset-0 flex items-center gap-2 px-2" style={tone}>
      {art && <div className="flex w-[48px] flex-none justify-center">{art}</div>}
      <div className="min-w-0 flex-1">
        <h2 className={`font-display font-bold text-[#ffe0a8] ${tight ? 'text-[13px] leading-[15px]' : 'text-[14px] leading-[16px]'} ${alone ? 'line-clamp-4' : tight ? 'line-clamp-2' : 'line-clamp-1'}`}>{title}</h2>
        {!alone && <p className={`mt-px text-[13px] leading-[15px] text-[#f1e6cc] ${tight || landscape ? 'line-clamp-2' : 'line-clamp-3'}`}>{text}</p>}
      </div>
      {children}
    </div>
  );
}

/** One height in every phase, as on the desktop, so the chart beneath never moves. */
export const MobileStage = memo(function MobileStage(p: MobileStageProps) {
  const mode = p.theater ? 'theater' : p.guard ? 'guard' : p.prompt ? 'prompt' : p.tutorial ? 'tutorial' : 'guide';
  const idle = mode === 'guide' || mode === 'tutorial';
  return (
    <div data-stage={mode} className={`iron relative w-full flex-none ${mode === 'tutorial' ? 'z-[42]' : 'z-20'} ${p.landscape ? 'h-[54px]' : 'h-[72px]'}`} style={{ boxShadow: '0 5px 14px rgb(0 0 0 / .45)' }}>
      <div inert={!idle} className="absolute inset-0 flex items-center gap-2 pl-2 pr-1.5" style={{ opacity: idle ? 1 : 0, boxShadow: 'inset 0 1px 0 rgb(184 147 71 / .5), inset 0 -2px 0 rgb(184 147 71 / .55)' }}>
        {!p.tutorial && <InvestigatorPawnSvg id={p.actor.id} isInsane={p.actor.isInsane} size={p.landscape ? 42 : 50} className="flex-none" />}
        {!p.tutorial && <div className="min-w-0 flex-1" role="status">
          <div className="truncate font-display text-[15px] font-bold leading-[18px] text-[#f8e9c4]">{p.heading}</div>
          <div className={`text-[13.5px] leading-[16px] text-[#dcc899] ${p.landscape ? 'line-clamp-1' : 'line-clamp-2'}`}>{p.hint}</div>
        </div>}
        {!p.tutorial && p.atWork.length > 0 && <div className="flex flex-none flex-col items-center gap-[2px]">{p.atWork.slice(0, p.landscape ? 1 : 2).map((w) => <span key={w.relicId} role="img" aria-label={w.label} title={w.label} className="parchment flex h-[28px] w-[28px] items-center justify-center rounded-[4px]"><RelicArtworkSvg relicId={w.relicId} size={25} /></span>)}</div>}
        {p.lensOn && <button type="button" data-lens-off onClick={p.onToggleLens} aria-label="Threat Lens is on. Turn it off" className="brass-btn is-on flex h-11 w-11 flex-none items-center justify-center"><Eye size={19} /></button>}
        {p.canUndo && <button type="button" data-quick-undo onClick={p.onUndo} className="brass-btn flex h-11 flex-none flex-col items-center justify-center px-1.5 text-[12px] font-semibold leading-[13px]"><Undo2 size={17} />Undo</button>}
        {/* The lesson's own key stays at the right edge, where a thumb already is, whatever comes and goes before it. */}
        {p.tutorial}
      </div>
      {mode === 'theater' && p.theater && <PhoneTheater {...p.theater} landscape={p.landscape} />}
      {mode === 'guard' && p.guard && (
        <section role="alertdialog" aria-label={`${p.guard.title} ${p.guard.text}`} data-guard>
          <Strip landscape={p.landscape} tone={{ background: 'linear-gradient(180deg,#4b1a3c,#1d0a1b)', boxShadow: 'inset 0 -3px 0 #de4c60' }} art={null} title={p.guard.title} text={p.guard.text}>
            <button type="button" data-guard-confirm onClick={p.guard.onConfirm} className="brass-btn h-[46px] max-w-[82px] flex-none px-2 lying:max-w-none text-[14px] font-semibold leading-[16px]">{p.guard.confirmLabel}</button>
            <button type="button" data-guard-cancel onClick={p.onCancelGuard} className="gilt-btn h-[46px] max-w-[78px] flex-none px-2 lying:max-w-none text-[14px] font-semibold leading-[16px]">{p.guard.cancelLabel}</button>
          </Strip>
        </section>
      )}
      {mode === 'prompt' && p.prompt && <section role="region" aria-label={p.prompt.title}><Strip landscape={p.landscape} tone={{ background: 'linear-gradient(180deg,#40261a,#1a0f0a)', boxShadow: 'inset 0 -3px 0 #f0a44c' }} art={p.prompt.art} title={p.prompt.title} text={p.prompt.text} /></section>}
    </div>
  );
});

/* ----------------------------------- Thumb dock ----------------------------------- */

const BRIEF_LABEL: Readonly<Partial<Record<ActionCategory, string>>> = {
  walk: 'Walk', take_bus: 'Bus', use_gate: 'Gate', defeat_cultist: 'Cultist', defeat_shoggoth: 'Shoggoth', trade_clue: 'Share', seal_gate: 'Seal', role_ability: 'Role', end_actions: 'End',
};

const LOCKED: CSSProperties = { background: 'linear-gradient(180deg,#26231d,#191713)', color: '#a99f88' };

export interface MobileDockProps {
  readonly landscape: boolean;
  readonly playing: { readonly beat: number; readonly total: number; readonly isPaused: boolean; readonly onSkip: () => void } | null;
  readonly choices: readonly PromptChoice[];
  readonly phaseCommand: PhaseCommand | null;
  readonly waiting: string | null;
  /** Goes back to a window the player stepped out of to study the board. */
  readonly onReopenPrompt: (() => void) | null;
  readonly reopenLabel: string;
  readonly legal: readonly LegalAction[];
  readonly blockedReasons: readonly BlockedActionReason[];
  readonly activeMode: ActionCategory | null;
  readonly onSelectMode: (category: ActionCategory) => void;
  readonly roleName: string | undefined;
  readonly roleNote: string;
  /** Set while an action waits for its target. */
  readonly aim: TargetingTrayProps | null;
  readonly investigator: InvestigatorState;
  readonly actionsRemaining: number;
  readonly seals: readonly SealReadiness[];
  readonly toolsLit: boolean;
  readonly sheet: PhoneSheet | null;
  readonly onSheet: (sheet: PhoneSheet) => void;
  /** Set for a spectator, whose lens takes the place of every command. */
  readonly watch: WatchLens | null;
  /** Cards that could change hands right now. */
  readonly tradeCount: number;
  /** An action is on its way to the host, so nothing here answers until it lands. */
  readonly busy: boolean;
}

const pill = 'flex h-[46px] flex-none items-center gap-1.5 whitespace-nowrap px-3 text-[14.5px] font-semibold leading-[16px]';

function Destination({ id, state, onPick }: { id: LocationId; state: GameState; onPick: (id: LocationId) => void }) {
  const { cultists, shoggoths } = state.locations[id];
  return (
    <button type="button" data-destination={id} onClick={() => onPick(id)} className={`gilt-btn ${pill} pl-2 lying:min-w-[116px] lying:flex-1 lying:whitespace-normal lying:px-1.5 lying:text-left lying:text-[13.5px] lying:leading-[15px]`}>
      <TownEmblemSvg town={LOCATIONS[id].town} size={24} />{LOCATIONS[id].name}
      {shoggoths > 0 ? <ShoggothTokenSvg size={25} /> : cultists > 0 && <span className="num flex items-center text-[12px]"><CultistTokenSvg size={20} />{cultists}</span>}
    </button>
  );
}

/** Every lit place on the chart, as buttons under the thumb. */
function AimRow({ aim, landscape }: { aim: TargetingTrayProps; landscape: boolean }) {
  const { mode, view, state, legal, hand, onMode, onLocation, onAct } = aim;
  const toggle = `brass-btn ${pill}`;
  const places = TOWN_IDS.flatMap((t) => view.reachable.filter((id) => LOCATIONS[id].town === t)).map((id) => <Destination key={id} id={id} state={state} onPick={onLocation} />);
  const rule = <span className="mx-0.5 h-8 w-px flex-none self-center bg-[#b89347]/60" />;
  let lead: ReactNode = null;
  let confirm: ReactNode = null;
  if (mode.kind === 'bus') {
    const listed = new Set(actionsOf(legal, 'take_bus').map((a) => a.discardCardUid));
    const fares = hand.filter((c): c is Extract<HandCard, { kind: 'clue' }> => c.kind === 'clue' && listed.has(c.uid));
    const free = actionsOf(legal, 'correspondent_bus_hop').length > 0;
    // With one way to pay there is nothing to choose, and the places come first.
    if (fares.length + (free ? 1 : 0) > 1) lead = (
      <>
        {free && <button type="button" aria-pressed={mode.uid === FREE_HOP} onClick={() => onMode({ kind: 'bus', uid: FREE_HOP })} className={`${toggle} ${mode.uid === FREE_HOP ? 'is-on' : ''}`}><Bus size={17} />Free Hop</button>}
        {fares.map((c) => <button key={c.uid} type="button" data-fare={c.town} aria-pressed={mode.uid === c.uid} aria-label={`Spend a ${TOWNS[c.town].name} Clue`} onClick={() => onMode({ kind: 'bus', uid: c.uid })} className={`${toggle} !px-2 ${mode.uid === c.uid ? 'is-on' : ''}`}><TownEmblemSvg town={c.town} size={24} />{TOWN_SHORT[c.town]}</button>)}
        {rule}
      </>
    );
  } else if (mode.kind === 'shift') {
    const offer = (what: 'cultist' | 'shoggoth', label: string, art: ReactNode) => actionsOf(legal, what === 'cultist' ? 'esotericist_move_cultist' : 'esotericist_move_shoggoth').length > 0 && <button type="button" aria-pressed={mode.what === what} onClick={() => onMode({ kind: 'shift', what, from: null })} className={`${toggle} ${mode.what === what ? 'is-on' : ''}`}>{art}{label}</button>;
    lead = <>{mode.from ? <button type="button" className={toggle} onClick={() => onMode({ ...mode, from: null })}>From {LOCATIONS[mode.from].name}<X size={15} /></button> : <>{offer('cultist', 'Cultist, 1 action', <CultistTokenSvg size={22} />)}{offer('shoggoth', 'Shoggoth, 2 actions', <ShoggothTokenSvg size={24} />)}</>}{rule}</>;
  } else if (mode.kind === 'loose') {
    const more = nextLooseMoves(state, mode.moves).length > 0;
    lead = mode.from ? <><button type="button" className={toggle} onClick={() => onMode({ ...mode, from: null })}>From {LOCATIONS[mode.from].name}<X size={15} /></button>{rule}</>
      : mode.moves.length > 0 && <><button type="button" className={toggle} onClick={() => onMode({ kind: 'loose', moves: mode.moves.slice(0, -1), from: null })}><Undo2 size={15} />Take back {LOCATIONS[mode.moves.at(-1)!.to].name}</button>{more && rule}</>;
    if (mode.moves.length > 0) confirm = <button type="button" data-loose-confirm className={`gilt-btn a-beckon ${pill} justify-center`} onClick={() => onAct({ type: 'esotericist_insane_move_cultists', moves: mode.moves })}>Move {mode.moves.length === 2 ? 'Both' : '1'}</button>;
  }
  const cancel = <button type="button" data-cancel-aim onClick={() => onMode(null)} className={`brass-btn ${pill} justify-center`} style={{ background: 'linear-gradient(180deg,#6a2130,#33101a)' }}><X size={16} />Cancel</button>;
  if (landscape) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-1.5" data-aim={mode.kind}>
        <div className="scroll-brass flex min-h-0 flex-1 flex-wrap content-start gap-1.5 overflow-y-auto overflow-x-hidden">{lead}{places}</div>
        <div className="flex flex-none gap-1.5 [&>*]:flex-1">{confirm}{cancel}</div>
      </div>
    );
  }
  return (
    <>
      <div className="thumb-row thumb-fade min-w-0 flex-1 items-center gap-1.5 pr-5" data-aim={mode.kind}>{lead}{places}</div>
      <div className="flex flex-none gap-1">{confirm}{cancel}</div>
    </>
  );
}

function ActionKey({ button, legal, on, name, wide, trades, onPress }: { button: DockButton; legal: readonly LegalAction[]; on: boolean; name: string; wide: boolean; trades: number; onPress: () => void }) {
  const { category, Icon } = button;
  const locked = legal.length === 0;
  const cost = locked ? 0 : Math.min(...legal.map((a) => a.actionCost));
  return (
    <button
      type="button" data-action={category} aria-label={name} aria-disabled={locked} aria-pressed={on} onClick={onPress}
      className={`${category === 'end_actions' && !locked ? 'gilt-btn' : 'brass-btn'} ${on ? 'is-on' : ''} relative flex h-[50px] flex-none flex-col items-center justify-center gap-[2px] px-1.5 text-[13px] font-semibold leading-[14px] ${wide ? 'w-full' : 'min-w-[60px]'}`}
      style={locked ? LOCKED : undefined}
    >
      {locked ? <Lock size={16} /> : <Icon size={20} />}{BRIEF_LABEL[category]}
      {cost > 1 && <span className="num absolute right-[3px] top-[3px] rounded-[2px] bg-black/55 px-1 text-[12px] leading-[14px] text-[#ffe08a]">{cost}</span>}
      {category === 'trade_clue' && !locked && trades > 0 && <TradeCount count={trades} className="right-[3px] top-[3px]" />}
    </button>
  );
}

/** What hovering a locked action says on the desktop, for a screen that cannot be hovered. */
function WhyLocked({ why, landscape, onClose }: { why: { readonly title: string; readonly text: string; readonly source?: string }; landscape: boolean; onClose: () => void }) {
  useEffect(() => {
    const timer = setTimeout(onClose, 7000);
    return () => clearTimeout(timer);
  }, [why, onClose]);
  return (
    <div role="status" data-blocked-toast className={`parchment a-stage absolute z-40 rounded-[6px] py-2 pl-3 pr-1 ${landscape ? 'bottom-2 right-full mr-2 w-[330px]' : 'inset-x-2 bottom-full mb-2'}`} style={{ border: '2px solid #b08a3f', boxShadow: '0 12px 30px rgb(0 0 0 / .8)' }}>
      <div className="flex items-start gap-2">
        <Lock size={17} className="mt-[3px] flex-none text-[#8d2333]" />
        <div className="min-w-0 flex-1 py-px"><div className="font-display text-[15px] font-bold leading-[18px]">{why.title}</div><p className="mt-0.5 text-[14.5px] leading-[18px]">{why.text}</p>{why.source && <p className="mt-0.5 text-[13px] font-medium italic leading-[16px] text-[#7a2c24]">{why.source}</p>}</div>
        <button type="button" onClick={onClose} aria-label="Dismiss" className="-my-1.5 flex h-11 w-11 flex-none items-center justify-center rounded active:bg-black/10"><X size={19} /></button>
      </div>
    </div>
  );
}

const SEAL_DOT: Readonly<Record<SealReadiness['status'], string>> = { open: '#3a3226', ready: '#ffe08a', sealed: '#54c8a0', warded: '#54c8a0' };

function SheetTab({ name, label, on, onOpen, children }: { name: PhoneSheet; label: string; on: boolean; onOpen: (sheet: PhoneSheet) => void; children: ReactNode }) {
  return <button type="button" data-sheet-tab={name} aria-label={label} aria-expanded={on} onClick={() => onOpen(name)} className={`brass-btn ${on ? 'is-on' : ''} flex h-[46px] min-w-0 flex-1 flex-col items-center justify-center gap-[3px] px-1 text-[13.5px] font-semibold leading-[14px]`}>{children}</button>;
}

export const MobileDock = memo(function MobileDock(p: MobileDockProps) {
  const { landscape, legal, investigator: inv, busy } = p;
  const choose = (category: ActionCategory) => { if (!busy) p.onSelectMode(category); };
  const [asked, setAsked] = useState<ActionCategory | null>(null);
  useEffect(() => setAsked(null), [legal, p.activeMode, p.sheet]);
  const [close] = useState(() => () => setAsked(null));
  const commanding = !p.playing && !p.waiting && !p.phaseCommand && p.choices.length === 0;
  const rules = sideRules(inv);
  const lanterns = Math.max(rules.maxActions, p.actionsRemaining);
  const canTradeRelic = legal.some((a) => a.category === 'trade_relic');
  const nameOf = (b: DockButton) => (b.category === 'role_ability' ? p.roleName ?? b.label : b.label);
  const offers = (b: DockButton) => legal.filter((a) => b.covers.includes(a.category));

  const button = asked && DOCK_BUTTONS.find((b) => b.category === asked);
  const blocked = button && p.blockedReasons.find((b) => button.covers.includes(b.category));
  const why = button && commanding && offers(button).length === 0
    ? { title: blocked?.title ?? `${nameOf(button)} is not available`, text: blocked?.explanation ?? (asked === 'role_ability' ? `Nothing to trigger here. This role works on its own: ${p.roleNote}` : 'It has no legal target right now.'), source: blocked?.ruleSource }
    : null;

  const key = (b: DockButton) => <ActionKey key={b.category} button={b} legal={offers(b)} on={p.activeMode !== null && b.covers.includes(p.activeMode)} name={nameOf(b)} wide={landscape} trades={p.tradeCount} onPress={() => { if (offers(b).length > 0) choose(b.category); else setAsked((a) => (a === b.category ? null : b.category)); }} />;
  const keys = DOCK_BUTTONS.slice(0, -1);
  const end = DOCK_BUTTONS.at(-1)!;
  const calm = `flex min-w-0 flex-1 ${landscape ? 'flex-col items-stretch justify-center gap-2 text-center' : 'items-center gap-2'}`;
  const trade = canTradeRelic && <button type="button" onClick={() => choose('trade_clue')} className={`brass-btn ${pill} justify-center`}><HandHelping size={17} />Trade Relic</button>;

  const row = p.watch && !p.onReopenPrompt ? <WatchPills lens={p.watch} landscape={landscape} /> : p.playing ? (
    <div className={calm} data-playing>
      <p className="min-w-0 flex-1 font-display text-[14px] font-semibold leading-[17px] text-[#f3dda0] lying:flex-none" role="status">{p.playing.isPaused ? 'Paused' : 'Events unfold'}<span className="num ml-2 text-[13px] font-normal text-[#dcc899]" data-beat>{p.playing.beat} of {p.playing.total}</span></p>
      <button type="button" onClick={p.playing.onSkip} className={`brass-btn ${pill} justify-center`}>Skip All</button>
    </div>
  ) : p.choices.length > 0 ? (
    <div className={landscape ? 'scroll-brass flex min-h-0 flex-1 flex-col justify-center gap-2 overflow-y-auto' : 'flex min-w-0 flex-1 gap-1.5'} data-prompt-choices>
      {p.choices.map((c) => (
        <button key={c.key} type="button" disabled={c.run === null} onClick={() => { if (!busy) c.run?.(); }} className="gilt-btn flex h-[50px] min-w-0 flex-1 items-center justify-center gap-1.5 px-2 text-[14.5px] font-semibold leading-[16px] lying:flex-none">{c.icon && <span className="flex-none">{c.icon}</span>}<span className="min-w-0"><span className="line-clamp-2">{c.label}</span>{c.note && <span className="block truncate text-[12.5px] font-medium leading-[14px] text-[#4a2a10]">{c.note}</span>}</span></button>
      ))}
    </div>
  ) : p.aim ? <AimRow aim={p.aim} landscape={landscape} /> : p.phaseCommand && !p.waiting ? (
    <div className={calm}>
      <button type="button" data-phase-command aria-label={p.phaseCommand.label} onClick={() => { if (!busy) p.phaseCommand!.onRun(); }} className="gilt-btn a-beckon h-[50px] min-w-0 flex-1 px-3 font-display text-[17px] font-bold lying:flex-none">{p.phaseCommand.brief}</button>
      {trade}
    </div>
  ) : p.waiting ? (
    <div className={calm}>
      <p className="min-w-0 flex-1 font-display text-[14px] font-semibold leading-[17px] text-[#f3dda0] lying:flex-none" role="status">{p.waiting}</p>
      {p.onReopenPrompt && <button type="button" onClick={p.onReopenPrompt} className={`gilt-btn ${pill} justify-center`}>{p.reopenLabel}</button>}
      {trade}
    </div>
  ) : landscape ? <div className="grid flex-1 grid-cols-3 content-center gap-1.5">{DOCK_BUTTONS.map(key)}</div> : (
    <>
      <div className="thumb-row thumb-fade min-w-0 flex-1 gap-1.5 pr-5">{keys.map(key)}</div>
      {key(end)}
    </>
  );

  return (
    <section data-phone-dock aria-label={p.watch ? 'Spectating' : `${rules.maxActions} actions a turn`} className={`iron safe-right relative z-30 flex-none ${landscape ? 'safe-top safe-bottom h-full' : 'safe-bottom safe-left'}`} style={landscape ? { borderLeft: '3px solid #8d6d30' } : { borderTop: '3px solid #8d6d30' }}>
      <div className={landscape ? 'flex h-full w-[284px] flex-col gap-2 p-2' : ''}>
        <div role="toolbar" aria-label={p.watch ? 'Spectator lens' : 'Actions'} aria-busy={busy || undefined} className={`can-busy ${landscape ? 'flex min-h-0 flex-1 flex-col' : 'flex h-[60px] items-center gap-1.5 px-2 pt-1'}`}>{row}</div>
        <div className={landscape ? 'flex flex-none flex-col gap-2' : 'flex h-[56px] items-center gap-2 px-2 pb-1'}>
          <div className="flex flex-none items-center gap-1.5" data-crew={inv.id}>
            <InvestigatorPawnSvg id={inv.id} isActive isInsane={inv.isInsane} size={40} className="flex-none" />
            <div className="leading-none">
              <span className="flex gap-[2px]" role="img" aria-label={`Sanity ${inv.sanity} of ${inv.maxSanity}`}>{Array.from({ length: inv.maxSanity }, (_, i) => <SanityOrbSvg key={i} filled={i < inv.sanity} size={14} />)}</span>
              <span className="mt-[3px] flex items-center" role="img" aria-label={`${p.actionsRemaining} of ${lanterns} actions left`}>{Array.from({ length: lanterns }, (_, i) => <ActionLanternSvg key={i} lit={i < p.actionsRemaining} size={15} />)}<span className="num ml-[3px] text-[12px] text-[#ffe08a]">{p.actionsRemaining}/{lanterns}</span></span>
            </div>
            {landscape && <span className="ml-1 min-w-0 truncate text-[14px] italic text-[#dcc899]">{inv.displayName}</span>}
          </div>
          <div className="flex min-w-0 flex-1 gap-1.5 lying:flex-none">
            <SheetTab name="hand" label={`Hand, ${inv.hand.length} cards`} on={p.sheet === 'hand'} onOpen={p.onSheet}><span className="flex items-center gap-1"><Hand size={15} />Hand</span><HandCount held={inv.hand.length} limit={rules.handLimit} className="!leading-[15px]" /></SheetTab>
            <SheetTab name="team" label={`Team. ${p.seals.filter((s) => s.status === 'ready').length} Gates ready to seal`} on={p.sheet === 'team'} onOpen={p.onSheet}>
              <span className="flex items-center gap-1"><Users size={15} />Team</span>
              <span className="flex h-[15px] items-center gap-[4px]">{p.seals.map((s) => <span key={s.town} data-seal-dot={s.status} className="h-[10px] w-[10px] rounded-full" style={{ background: SEAL_DOT[s.status], boxShadow: `0 0 0 1.500px ${TOWNS[s.town].accentHex}${s.status === 'ready' ? ', 0 0 8px #ffe08a' : ''}` }} />)}</span>
            </SheetTab>
            <SheetTab name="tools" label="Tools" on={p.sheet === 'tools'} onOpen={p.onSheet}><Wrench size={17} style={p.toolsLit ? { color: '#ffe08a' } : undefined} />Tools</SheetTab>
          </div>
        </div>
      </div>
      {why && <WhyLocked why={why} landscape={landscape} onClose={close} />}
    </section>
  );
});
