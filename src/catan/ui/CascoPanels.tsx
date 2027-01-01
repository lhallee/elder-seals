/**
 * The furniture round the Isles of Casco board: the bars above it, the captains beside it, the hand below it, and the
 * pages laid over it. Every private hand is read through `getOwnHand`, which opens for the viewer's own seat alone.
 */
import { Anchor, ArrowLeft, BookOpen, ChevronDown, Compass, Download, Eye, Github, Hammer, Hand, Hourglass, Menu, RefreshCw, Repeat2, RotateCcw, ScrollText, Users, Volume2, VolumeX, Wrench, X } from 'lucide-react';
import { useRef, useState, type ReactNode } from 'react';
import {
  AwardMedallionSvg, CASCO_PLAYER_PALETTE, CascoCrestSvg, DevCardIconSvg, DieSvg, PlayerEmblemSvg, RESOURCE_META, ResourceCardArtSvg, ResourceIconSvg,
} from '../assets/cascoArtwork';
import { BUILD_COSTS, DEV_CARD_DECK_COUNTS, LARGEST_ARMY_MIN_KNIGHTS, LONGEST_ROAD_MIN_LENGTH, MAX_CITIES_PER_PLAYER, MAX_OUTPOSTS_PER_PLAYER, MAX_ROADS_PER_PLAYER, SEVEN_DISCARD_THRESHOLD } from '../engine/catalog';
import { DEV_CARD_DISPLAY, DEV_CARD_TYPES, HARBOR_DISPLAY_NAMES, RESOURCE_DISPLAY, RESOURCE_IDS } from '../engine/persistentIds';
import type { CatanAction, CatanActionType, CatanGameState, CatanPlayerState, DevCardType, PlayerIndex, ResourceCounts } from '../engine/types';
import { CascoDialog, CascoSheet } from './CascoTradePanel';
import { CASCO_TONE_INK, describePublicHistoryEntry, formatBundle, getOwnHand, getVisibleScore, harborPillLabel, phaseLabel, seatColor, seatName, type CascoBuildMode, type CascoOwnHand } from './cascoViewHelpers';

/* ------------------------------------ Top bars ------------------------------------ */

export interface CascoTopBarProps {
  readonly state: CatanGameState;
  readonly spectatorCount: number;
  readonly isMuted: boolean;
  readonly isSessionOpen: boolean;
  /** What the session button says: a room code online, or "Table" at home. */
  readonly roomLabel?: string;
  readonly onBackToHub: () => void;
  readonly onToggleMute: () => void;
  readonly onOpenRules: () => void;
  readonly onToggleSession: () => void;
  /** Set while the line is poor: one press fetches the board afresh. */
  readonly onResync: (() => void) | null;
}

const LOW_BANK = 3;
const turnText = (state: CatanGameState): string => (state.turnNumber > 0 ? `Turn ${state.turnNumber}` : 'Setup');

const DeckGlyph = ({ height }: { height: number }) => <svg viewBox="0 0 22 28" width={(height * 22) / 28} height={height} aria-hidden><path d="M5 1H21V23H5z" fill="#785c26" stroke="#120c04" /><path d="M1 5H17V27H1z" fill="#eadfc8" stroke="#241b13" strokeWidth="1.3" /><path d="M9 9L10.700 13.800 15 16 10.700 18.200 9 23 7.300 18.200 3 16 7.300 13.800z" fill="#1f5d78" /></svg>;

function BankStrip({ state, phone }: { state: CatanGameState; phone: boolean }) {
  const cell = phone ? 'flex w-[25px] flex-col items-center leading-none lying:w-auto lying:flex-row lying:gap-[3px]' : 'flex items-center gap-1.5';
  const figure = (low: boolean) => ({ color: low ? '#ff9b8a' : '#f3e6c6' });
  return (
    <div className={`flex flex-none items-center ${phone ? 'gap-px lying:gap-2.5' : 'gap-3.5 rounded-[5px] px-3.5 py-1 narrow:gap-2.5 narrow:px-2.5'}`} style={phone ? undefined : { background: 'rgb(8 6 3 / .45)', boxShadow: 'inset 0 0 0 1px rgb(184 147 71 / .5)' }} role="group" aria-label="Bank supply" data-catan-bank>
      {!phone && <span className="font-display text-[13.5px] font-bold text-[#d9b563]">Bank</span>}
      {RESOURCE_IDS.map((r) => {
        const low = state.bank[r] <= LOW_BANK;
        return <span key={r} className={cell} role="img" aria-label={`${RESOURCE_DISPLAY[r].displayName} in the Bank: ${state.bank[r]}${low ? ', running low' : ''}`} title={`${RESOURCE_DISPLAY[r].displayName}: ${state.bank[r]} left`}><ResourceIconSvg resource={r} size={phone ? 20 : 27} /><span className={`num font-semibold ${phone ? 'text-[12.5px]' : 'text-[15.5px]'}`} style={figure(low)}>{state.bank[r]}</span></span>;
      })}
      <span className={`${cell} ${phone ? '' : 'border-l border-[#b89347]/40 pl-3.5 narrow:pl-2.5'}`} role="img" aria-label={`Development Cards left: ${state.devDeckRemaining}`} title={`${state.devDeckRemaining} Development Cards left`}><span className="flex h-[20px] items-center"><DeckGlyph height={phone ? 18 : 24} /></span><span className={`num font-semibold ${phone ? 'text-[12.5px]' : 'text-[15.5px]'}`} style={figure(state.devDeckRemaining <= LOW_BANK)}>{state.devDeckRemaining}</span></span>
    </div>
  );
}

const RESYNC = { background: 'linear-gradient(180deg,#ffcf78,#d9963a)', color: '#2b1804', boxShadow: '0 0 0 1px #5d3a0c, 0 2px 6px rgb(0 0 0 / .5)' } as const;

export function CascoTopBar(p: CascoTopBarProps) {
  const button = 'brass-btn flex h-[36px] flex-none items-center gap-1.5 whitespace-nowrap px-2.5 text-[14px] font-semibold';
  return (
    <header className="iron relative z-30 flex h-[56px] w-full flex-none items-center justify-between gap-4 px-4 narrow:gap-2.5 narrow:px-3" style={{ boxShadow: 'inset 0 -2px 0 #6b5122, 0 3px 10px rgb(0 0 0 / .5)' }} data-catan-top>
      <div className="flex min-w-0 flex-1 items-center gap-3 narrow:gap-2">
        <button type="button" data-back-to-hub onClick={p.onBackToHub} title="Back to the Parlor Hub" className={button}><ArrowLeft size={16} />Parlor</button>
        <CascoCrestSvg size={42} className="flex-none" />
        <div className="min-w-0 leading-tight"><div className="truncate font-display text-[17px] font-bold text-[#f3dda0] narrow:text-[15.5px]">Isles of Casco</div><div className="truncate text-[13.5px] text-[#dcc899]">{turnText(p.state)} · {phaseLabel(p.state)}</div></div>
      </div>
      <BankStrip state={p.state} phone={false} />
      <div className="flex flex-1 items-center justify-end gap-2 narrow:gap-1.5">
        {p.onResync && <button type="button" data-catan-resync onClick={p.onResync} className="flex h-[34px] flex-none items-center gap-1.5 rounded-full px-3 text-[13.5px] font-bold hover:brightness-110" style={RESYNC}><RefreshCw size={14} />Resync</button>}
        {p.spectatorCount > 0 && <span className="flex h-[30px] flex-none items-center gap-1.5 rounded-full bg-[#1f5d78] px-2.5 text-[13.5px] font-semibold text-[#e6f6ff]" role="img" aria-label={`${p.spectatorCount} watching`}><Eye size={15} /><span className="num">{p.spectatorCount}</span></span>}
        <button type="button" aria-pressed={p.isMuted} aria-label={p.isMuted ? 'Turn sound on' : 'Mute sound'} title={p.isMuted ? 'Turn sound on' : 'Mute sound'} onClick={p.onToggleMute} className={button}>{p.isMuted ? <VolumeX size={17} /> : <Volume2 size={17} />}</button>
        <button type="button" data-catan-rules onClick={p.onOpenRules} className={button}><BookOpen size={16} />Rules</button>
        <button type="button" data-catan-session-menu aria-expanded={p.isSessionOpen} onClick={p.onToggleSession} className={`${button} ${p.isSessionOpen ? 'is-on' : ''}`}><Menu size={16} /><span className="max-w-[120px] truncate">{p.roomLabel ?? 'Table'}</span></button>
      </div>
    </header>
  );
}

export function CascoMobileTopBar(p: CascoTopBarProps) {
  const button = 'brass-btn relative flex h-11 w-[39px] min-w-0 flex-none items-center justify-center lying:h-[38px] lying:min-h-0 lying:w-11';
  return (
    <header className="iron safe-top relative z-30 w-full flex-none" data-catan-top>
      <div className="flex h-[50px] items-center justify-between gap-1 px-1.5 lying:h-[42px]">
        <div className="flex min-w-0 items-center gap-1.5">
          <button type="button" data-back-to-hub aria-label="Back to the Parlor Hub" onClick={p.onBackToHub} className={button}><ArrowLeft size={19} /></button>
          <span className="hidden lying:block"><CascoCrestSvg size={30} /></span>
          <div className="min-w-0 leading-none"><div className="num whitespace-nowrap text-[13px] font-semibold text-[#f3e6c6]">{p.state.turnNumber > 0 ? `T${p.state.turnNumber}` : 'Setup'}</div><div className="mt-[3px] max-w-[52px] truncate text-[12px] font-semibold text-[#f3dda0] lying:max-w-none">{{ setup_round_1: 'Round 1', setup_round_2: 'Round 2', pre_roll: 'Roll', main: 'Build', finished: 'Over' }[p.state.phase]}</div></div>
        </div>
        <BankStrip state={p.state} phone />
        <div className="flex flex-none items-center gap-[3px]">
          {/* On a narrow phone a poor line matters more than the sound, so one gives its place to the other. */}
          {p.onResync
            ? <button type="button" data-catan-resync onClick={p.onResync} aria-label="Resync with the table" className="flex h-[38px] min-h-0 w-[39px] min-w-0 items-center justify-center rounded-[6px]" style={RESYNC}><RefreshCw size={18} /></button>
            : <button type="button" aria-pressed={p.isMuted} aria-label={p.isMuted ? 'Turn sound on' : 'Mute sound'} onClick={p.onToggleMute} className={`${button} max-[379px]:hidden`}>{p.isMuted ? <VolumeX size={18} /> : <Volume2 size={18} />}</button>}
          <button type="button" data-catan-rules aria-label="Rules" onClick={p.onOpenRules} className={button}><BookOpen size={18} /></button>
          <button type="button" data-catan-session-menu aria-label={p.spectatorCount > 0 ? `Table menu, ${p.spectatorCount} watching` : 'Table menu'} aria-expanded={p.isSessionOpen} onClick={p.onToggleSession} className={button}><Menu size={20} />{p.spectatorCount > 0 && <span className="num absolute -right-[3px] -top-[3px] flex h-[17px] min-w-[17px] items-center justify-center rounded-full bg-[#1f5d78] px-1 text-[11.5px] font-semibold leading-none text-[#e6f6ff]" style={{ boxShadow: '0 0 0 1px #9fd6ec' }}>{p.spectatorCount}</span>}</button>
        </div>
      </div>
    </header>
  );
}

/* ------------------------------------ Captains ------------------------------------ */

export interface CascoSeatTags { readonly isBot?: boolean; readonly isAway?: boolean; readonly isHost?: boolean }

export interface CascoPlayersProps {
  readonly state: CatanGameState;
  readonly viewerSeat: PlayerIndex | null;
  readonly seatTags?: Readonly<Partial<Record<PlayerIndex, CascoSeatTags>>>;
}

const Tag = ({ ground, ink, children }: { ground: string; ink: string; children: ReactNode }) => <span className="flex-none rounded-full px-1.5 text-[11.5px] font-bold leading-[16px]" style={{ background: ground, color: ink }}>{children}</span>;

function ScoreBadge({ state, seat, viewerSeat }: { state: CatanGameState; seat: PlayerIndex; viewerSeat: PlayerIndex | null }) {
  const score = getVisibleScore(state, seat, viewerSeat);
  return (
    <span className="flex flex-none flex-col items-center rounded-[4px] px-1.5 py-[2px] leading-none text-[#221706]" style={{ background: 'linear-gradient(180deg,#f6e0a0,#d0a850 55%,#a37e38)', boxShadow: 'inset 0 1px 0 rgb(255 250 222 / .85), 0 0 0 1px #3d2c0c' }} title={score.hidden > 0 ? `${score.shown + score.hidden} in all. Rivals see only ${score.shown}.` : undefined} aria-label={`${score.label} Victory Points`} role="img">
      <span className="flex items-baseline gap-0.5"><span className="num text-[15.5px] font-bold leading-[16px]">{score.shown}</span><span className="text-[11px] font-bold">VP</span></span>{score.hidden > 0 && <span className="whitespace-nowrap text-[10px] font-bold leading-[10.5px]">+{score.hidden} secret</span>}
    </span>
  );
}

/** One captain. Only what the whole table may know is drawn here, on every strip alike. */
function PlayerStrip({ state, player: p, viewerSeat, tags }: { state: CatanGameState; player: CatanPlayerState; viewerSeat: PlayerIndex | null; tags: CascoSeatTags | undefined }) {
  const color = seatColor(state, p.seatIndex);
  const ink = CASCO_PLAYER_PALETTE[color];
  const active = state.outcome.status === 'ongoing' && state.activePlayerIndex === p.seatIndex;
  const stat = (name: string, value: number, lit: boolean) => <span key={name} className="flex flex-col items-center rounded-[3px] bg-black/30 py-[3px] leading-none short:py-[2px]"><span className="num text-[15.5px] font-bold" style={{ color: lit ? '#ffb19e' : '#fff3d6' }}>{value}</span><span className="mt-[2px] text-[12px] text-[#cdb98c]">{name}</span></span>;
  return (
    <section data-player-strip={p.seatIndex} data-active={active || undefined} aria-label={p.displayName} className="relative flex-none overflow-hidden rounded-[6px] py-1.5 pl-3 pr-2 short:py-1" style={{ background: active ? 'linear-gradient(180deg,#4a3b1f,#261c0e)' : 'linear-gradient(180deg,#2e271b,#1a150d)', boxShadow: active ? 'inset 0 0 0 2px #ffe08a, 0 0 12px rgb(255 214 110 / .35)' : 'inset 0 0 0 1px rgb(184 147 71 / .45)' }}>
      <span className="absolute inset-y-0 left-0 w-[5px]" style={{ background: `linear-gradient(180deg,${ink.light},${ink.base} 40%,${ink.dark})` }} />
      <div className="flex items-center gap-1.5">
        <PlayerEmblemSvg color={color} size={21} className="flex-none" />
        <span className="min-w-0 flex-1 truncate font-display text-[14px] font-bold text-[#fbeecb]" title={p.displayName}>{p.displayName}</span>
        {p.seatIndex === viewerSeat && <span className="flex flex-none narrow:hidden phone:flex"><Tag ground="#f3dda0" ink="#2b1a05">You</Tag></span>}
        {tags?.isHost && <Tag ground="#1f5d78" ink="#e6f6ff">Host</Tag>}
        {tags?.isBot && <Tag ground="#b89347" ink="#2a1d08">Bot</Tag>}
        {tags?.isAway && <Tag ground="#6a1424" ink="#ffd9dc">Away</Tag>}
        <ScoreBadge state={state} seat={p.seatIndex} viewerSeat={viewerSeat} />
      </div>
      <div className="mt-1.5 grid grid-cols-4 gap-1 short:mt-1">{[stat('Cards', p.resourceCount, p.resourceCount > SEVEN_DISCARD_THRESHOLD), stat('Dev', p.unplayedDevCount, false), stat('Watch', p.playedKnights, false), stat('Route', p.longestRoadLength, false)]}</div>
      <div className="mt-1 flex min-h-[24px] flex-wrap short:mt-[3px] items-center gap-1">
        {p.hasLongestRoad && <span className="flex items-center gap-1 text-[12px] font-bold text-[#ffe08a]" title="Longest Trade Route, +2 Victory Points"><AwardMedallionSvg kind="longest_route" size={24} /><span><span className="short:hidden phone:inline">Longest Trade Route </span>+2</span></span>}
        {p.hasLargestArmy && <span className="flex items-center gap-1 text-[12px] font-bold text-[#ffe08a]" title="Largest Watch, +2 Victory Points"><AwardMedallionSvg kind="largest_watch" size={24} /><span><span className="short:hidden phone:inline">Largest Watch </span>+2</span></span>}
        {p.harbors.map((h) => <span key={h} className="rounded-full px-1.5 text-[12px] font-bold leading-[17px]" title={HARBOR_DISPLAY_NAMES[h]} style={h === 'generic' ? { background: '#d9b563', color: '#2b1a05' } : { background: RESOURCE_META[h].color, color: RESOURCE_META[h].ink }}>{harborPillLabel(h)}</span>)}
        {!p.hasLongestRoad && !p.hasLargestArmy && p.harbors.length === 0 && <span className="text-[12.5px] text-[#a9986f]">No harbor or award yet</span>}
      </div>
      <p className="text-[12.5px] leading-[15px] text-[#cdb98c] short:hidden phone:block">{p.roadsBuilt} {p.roadsBuilt === 1 ? 'road' : 'roads'} · {p.outpostsBuilt} {p.outpostsBuilt === 1 ? 'outpost' : 'outposts'} · {p.citiesBuilt} {p.citiesBuilt === 1 ? 'city' : 'cities'}</p>
    </section>
  );
}

const strips = (p: CascoPlayersProps) => p.state.players.map((pl) => <PlayerStrip key={pl.seatIndex} state={p.state} player={pl} viewerSeat={p.viewerSeat} tags={p.seatTags?.[pl.seatIndex]} />);

export function CascoPlayersRail(p: CascoPlayersProps) {
  return <aside aria-label="Captains" className="oak scroll-brass flex h-full w-[280px] flex-none flex-col gap-2 overflow-y-auto p-2 narrow:w-[248px] short:gap-1.5 short:p-1.5" style={{ boxShadow: 'inset 2px 0 0 #6b5122' }}>{strips(p)}</aside>;
}

export function CascoPlayersSheet({ onClose, ...p }: CascoPlayersProps & { readonly onClose: () => void }) {
  return <CascoSheet name="players" title="Captains" onClose={onClose}><div className="grid gap-2 lying:grid-cols-2">{strips(p)}</div></CascoSheet>;
}

/* ------------------------------------ The hand ------------------------------------ */

export interface CascoHandDockProps {
  readonly state: CatanGameState;
  readonly viewerSeat: PlayerIndex | null;
  readonly legalActions: readonly CatanAction[];
  readonly canAct: boolean;
  readonly watching: boolean;
  readonly buildMode: CascoBuildMode;
  readonly onSetBuildMode: (mode: CascoBuildMode) => void;
  readonly onAct: (action: CatanAction) => void;
  readonly onOpenTrade: () => void;
  readonly onOpenChronicle: () => void;
  /** Offered to a watcher, where the captains are not already in sight. */
  readonly onOpenPlayers?: () => void;
}

const has = (actions: readonly CatanAction[], type: CatanActionType): boolean => actions.some((a) => a.type === type);

function Dice({ state, size }: { state: CatanGameState; size: number }) {
  const roll = state.lastRoll;
  return <span className="flex flex-none items-center gap-1" style={{ opacity: roll ? 1 : 0.4 }} role="img" aria-label={roll ? `Last roll: ${roll.die1} and ${roll.die2}, ${roll.sum}` : 'Not rolled yet'}><DieSvg value={roll?.die1 ?? 0} size={size} /><DieSvg value={roll?.die2 ?? 0} size={size} tone="mahogany" /></span>;
}

/** Roll, then end the turn. One button in one place, so the hand never hunts for it. */
function PrimaryButton({ legalActions, canAct, onAct, className }: Pick<CascoHandDockProps, 'legalActions' | 'canAct' | 'onAct'> & { className: string }) {
  const roll = canAct && has(legalActions, 'roll_dice');
  const end = canAct && has(legalActions, 'end_turn');
  return (
    <button type="button" data-catan-primary={roll ? 'roll' : end ? 'end' : 'wait'} disabled={!roll && !end} onClick={() => onAct({ type: roll ? 'roll_dice' : 'end_turn' })} className={`gilt-btn flex items-center justify-center gap-1.5 whitespace-nowrap font-display font-bold ${roll ? 'a-beckon' : ''} ${className}`}>
      {roll ? 'Roll Dice' : end ? 'End Turn' : <><Hourglass size={16} />Waiting</>}
    </button>
  );
}

const BUILDS = [
  { mode: 'road', name: 'Road', action: 'build_road', cost: BUILD_COSTS.road, left: (p: CatanPlayerState) => MAX_ROADS_PER_PLAYER - p.roadsBuilt },
  { mode: 'outpost', name: 'Outpost', action: 'build_outpost', cost: BUILD_COSTS.outpost, left: (p: CatanPlayerState) => MAX_OUTPOSTS_PER_PLAYER - p.outpostsBuilt },
  { mode: 'port_city', name: 'Port City', action: 'build_city', cost: BUILD_COSTS.port_city, left: (p: CatanPlayerState) => MAX_CITIES_PER_PLAYER - p.citiesBuilt },
] as const;

/** The price in goods. What the hand still lacks is faded, so the missing card is plain to see. */
function CostPips({ cost, hand, size }: { cost: ResourceCounts; hand?: ResourceCounts; size: number }) {
  return <span className="flex items-center gap-px">{RESOURCE_IDS.flatMap((r) => Array.from({ length: cost[r] }, (_, i) => <span key={`${r}${i}`} style={{ opacity: !hand || hand[r] > i ? 1 : 0.32 }}><ResourceIconSvg resource={r} size={size} /></span>))}</span>;
}

function BuildButtons({ own, phone, after, ...p }: Pick<CascoHandDockProps, 'state' | 'legalActions' | 'canAct' | 'buildMode' | 'onSetBuildMode' | 'onAct' | 'onOpenTrade'> & { own: CascoOwnHand; phone: boolean; after?: () => void }) {
  const hand = own.resources;
  const face = (key: string, name: string, left: number, cost: ResourceCounts, open: boolean, on: boolean, press: () => void) => (
    <button key={key} type="button" data-catan-build={key} disabled={!open} aria-pressed={on} onClick={() => { press(); after?.(); }} title={`${name}: ${formatBundle(cost)}. ${left} left.`} className={`brass-btn flex min-w-0 flex-col items-center justify-center gap-1 px-1 disabled:opacity-60 ${phone ? 'h-[60px]' : 'h-[62px] short:h-[54px]'} ${on ? 'is-on' : ''}`}>
      <span className="flex items-center gap-1.5 text-[14.5px] font-bold leading-none">{name}<span className="num rounded-full bg-black/45 px-1.5 text-[12px] leading-[17px] text-[#ffe9b8]">{left}</span></span>
      <CostPips cost={cost} hand={hand} size={18} />
    </button>
  );
  return (
    <div className={`grid flex-none grid-cols-3 gap-1.5 ${phone ? '' : 'w-[336px]'}`} role="group" aria-label="Build and trade">
      {BUILDS.map((b) => face(b.mode, b.name, b.left(own.player), b.cost, p.canAct && has(p.legalActions, b.action), p.buildMode === b.mode, () => p.onSetBuildMode(p.buildMode === b.mode ? null : b.mode)))}
      {face('dev_card', 'Buy Dev', p.state.devDeckRemaining, BUILD_COSTS.dev_card, p.canAct && has(p.legalActions, 'buy_dev_card'), false, () => p.onAct({ type: 'buy_dev_card' }))}
      <button type="button" data-catan-trade disabled={!p.canAct || p.state.phase !== 'main' || p.state.promptQueue.length > 0} onClick={() => { after?.(); p.onOpenTrade(); }} className={`brass-btn col-span-2 flex items-center justify-center gap-2 font-display text-[16px] font-bold disabled:opacity-60 ${phone ? 'h-[60px]' : 'h-[62px] short:h-[54px]'}`}><Repeat2 size={19} />Trade</button>
    </div>
  );
}

const PLAY: Readonly<Record<Exclude<DevCardType, 'maritime_charter'>, CatanActionType>> = { coast_guard: 'play_coast_guard', road_works: 'play_road_works', bountiful_catch: 'play_bountiful_catch', harbor_monopoly: 'play_harbor_monopoly' };

/** The viewer's own unplayed cards. Cards alike and bought alike are told once, with their number. */
function DevChips({ own, state, legalActions, canAct, onAct, onSetBuildMode, after }: Pick<CascoHandDockProps, 'state' | 'legalActions' | 'canAct' | 'onAct' | 'onSetBuildMode'> & { own: CascoOwnHand; after?: () => void }) {
  const stacks = DEV_CARD_TYPES.flatMap((type) => [false, true].flatMap((fresh) => {
    const count = own.devCards.filter((c) => c.type === type && (type !== 'maritime_charter' && c.boughtTurn >= state.turnNumber) === fresh).length;
    return count > 0 ? [{ type, fresh, count }] : [];
  }));
  if (!stacks.length) return <p className="self-center text-[14.5px] italic leading-[18px] text-[#b9a67c]">No Development Cards in hand.</p>;
  return (
    <>
      {stacks.map(({ type, fresh, count }) => {
        const open = type !== 'maritime_charter' && !fresh && canAct && has(legalActions, PLAY[type]);
        const play = () => {
          if (type === 'maritime_charter') return;
          if (type === 'harbor_monopoly') onSetBuildMode('monopoly');
          else onAct({ type: ({ coast_guard: 'play_coast_guard', road_works: 'play_road_works', bountiful_catch: 'play_bountiful_catch' } as const)[type] });
          after?.();
        };
        const note = type === 'maritime_charter' ? (count > 1 ? '+1 VP each' : '+1 VP') : fresh ? 'Next turn' : open ? 'Play now' : state.devCardPlayedThisTurn && state.activePlayerIndex === own.player.seatIndex ? 'One a turn' : 'Ready';
        return (
          <button key={`${type}${fresh}`} type="button" data-dev-card={type} disabled={!open} onClick={play} title={DEV_CARD_DISPLAY[type].shortDescription} className="parchment flex h-[44px] min-w-0 flex-none items-center gap-1.5 rounded-[5px] pl-1 pr-2 text-left enabled:hover:brightness-110" style={{ boxShadow: open ? 'inset 0 0 0 2px #1f8f68, 0 0 0 2px #ffe08a' : 'inset 0 0 0 1.5px #8d6d30', opacity: fresh ? 0.72 : 1 }}>
            <DevCardIconSvg kind={type} size={33} className="flex-none" />
            <span className="min-w-0 leading-none"><span className="block whitespace-nowrap text-[13.5px] font-bold">{DEV_CARD_DISPLAY[type].displayName}{count > 1 && <span className="num"> ×{count}</span>}</span><span className="mt-[3px] block text-[12.5px] font-bold" style={{ color: open || type === 'maritime_charter' ? '#17604a' : fresh ? '#8d1f31' : '#55432f' }}>{note}</span></span>
          </button>
        );
      })}
    </>
  );
}

const countBadge = (n: number) => <span className="num absolute -right-[5px] -top-[6px] flex h-[25px] min-w-[25px] items-center justify-center rounded-full px-1 text-[16px] font-bold leading-none" style={n > 0 ? { background: 'linear-gradient(180deg,#f6e0a0,#d0a850)', color: '#221706', boxShadow: '0 0 0 2px #3d2c0c' } : { background: '#2a241a', color: '#9c8c68', boxShadow: '0 0 0 1.5px #5d4b28' }}>{n}</span>;

function WatcherNote({ state }: { state: CatanGameState }) {
  const seat = state.outcome.status === 'won' ? state.outcome.winnerIndex : state.activePlayerIndex;
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <PlayerEmblemSvg color={seatColor(state, seat)} size={30} className="flex-none" />
      <div className="min-w-0"><p className="font-display text-[16px] font-bold leading-[20px] text-[#9fd6ec] phone:text-[13.5px] phone:leading-[16px]">Spectator View — Player Hands Hidden</p><p className="truncate text-[15px] leading-[19px] text-[#f1e6cc] phone:text-[13px] phone:leading-[16px]">{seatName(state, seat)}{state.outcome.status === 'won' ? ' has won' : `'s turn · ${phaseLabel(state)}`}</p></div>
    </div>
  );
}

export function CascoHandDock(p: CascoHandDockProps) {
  const own = p.watching ? null : getOwnHand(p.state, p.viewerSeat);
  const shell = 'oak relative z-20 flex h-[156px] w-full flex-none items-center gap-4 px-4 short:h-[138px] narrow:gap-3 narrow:px-3';
  const edge = { boxShadow: 'inset 0 3px 0 #b89347, inset 0 5px 10px rgb(0 0 0 / .5)' };
  if (!own) {
    return (
      <footer className={`${shell} justify-between`} style={edge} data-catan-dock="watching">
        <WatcherNote state={p.state} />
        <BankStrip state={p.state} phone={false} />
        <div className="flex flex-none items-center gap-2"><Dice state={p.state} size={44} />{p.onOpenPlayers && <button type="button" onClick={p.onOpenPlayers} className="brass-btn flex h-[42px] items-center gap-1.5 px-3.5 text-[15px] font-semibold"><Users size={17} />Players</button>}<button type="button" onClick={p.onOpenChronicle} className="brass-btn flex h-[42px] items-center gap-1.5 px-3.5 text-[15px] font-semibold"><ScrollText size={17} />Chronicle</button></div>
      </footer>
    );
  }
  return (
    <footer className={shell} style={edge} data-catan-dock="hand">
      <div className="flex flex-none gap-2.5 narrow:gap-2" role="group" aria-label={`Your hand, ${own.player.resourceCount} cards`}>
        {RESOURCE_IDS.map((r) => <span key={r} data-own-resource={r} role="img" aria-label={`${own.resources[r]} ${RESOURCE_DISPLAY[r].displayName}`} className="relative h-[112px] short:h-[96px] [&_svg]:block [&>span>svg]:h-[112px] [&>span>svg]:w-[80px] short:[&>span>svg]:h-[96px] short:[&>span>svg]:w-[68px]"><span className="block" style={{ opacity: own.resources[r] > 0 ? 1 : 0.36 }}><ResourceCardArtSvg resource={r} width={80} height={112} /></span>{countBadge(own.resources[r])}</span>)}
      </div>
      <div className="scroll-brass flex h-[116px] min-w-0 flex-1 flex-wrap content-start gap-1.5 overflow-y-auto p-1 short:h-[104px]" role="group" aria-label="Your Development Cards"><DevChips {...p} own={own} /></div>
      <BuildButtons {...p} own={own} phone={false} />
      <div className="flex w-[142px] flex-none flex-col items-center gap-2 short:gap-1.5"><Dice state={p.state} size={56} /><PrimaryButton {...p} className="h-[50px] w-full text-[17px] short:h-[44px]" /></div>
    </footer>
  );
}

/* ------------------------------------ The phone's dock ------------------------------------ */

export type CascoPhoneSheet = 'hand' | 'trade' | 'build' | 'players' | 'tools';

export interface CascoMobileDockProps extends Omit<CascoHandDockProps, 'onOpenTrade' | 'onOpenPlayers'> {
  /** On its side the dock becomes a panel under the right thumb. */
  readonly landscape: boolean;
  readonly openSheet: CascoPhoneSheet | null;
  readonly onOpenSheet: (sheet: CascoPhoneSheet) => void;
}

const SHEETS = [{ id: 'hand', text: 'Hand', icon: Hand }, { id: 'trade', text: 'Trade', icon: Repeat2 }, { id: 'build', text: 'Build', icon: Hammer }, { id: 'players', text: 'Players', icon: Users }, { id: 'tools', text: 'Tools', icon: Wrench }] as const;

export function CascoMobileDock(p: CascoMobileDockProps) {
  const own = p.watching ? null : getOwnHand(p.state, p.viewerSeat);
  const trading = p.canAct && p.state.phase === 'main' && p.state.promptQueue.length === 0;
  const building = p.canAct && (BUILDS.some((b) => has(p.legalActions, b.action)) || has(p.legalActions, 'buy_dev_card'));
  const triggers = SHEETS.filter((s) => own !== null || s.id === 'players' || s.id === 'tools').map(({ id, text, icon: Icon }) => (
    <button key={id} type="button" data-catan-sheet-open={id} aria-expanded={p.openSheet === id} disabled={id === 'trade' && !trading} onClick={() => p.onOpenSheet(id)} className={`brass-btn relative flex h-[48px] min-w-0 flex-1 flex-col items-center justify-center gap-[2px] text-[12px] font-semibold leading-none disabled:opacity-50 ${p.openSheet === id ? 'is-on' : ''}`}><Icon size={19} />{text}{id === 'build' && building && <span className="absolute right-[6px] top-[5px] h-[9px] w-[9px] rounded-full bg-[#54c8a0]" style={{ boxShadow: '0 0 0 1.5px #10261d' }} />}</button>
  ));
  const goods = own && RESOURCE_IDS.map((r) => <span key={r} data-own-resource={r} role="img" aria-label={`${own.resources[r]} ${RESOURCE_DISPLAY[r].displayName}`} className="parchment flex min-w-0 flex-1 flex-col items-center rounded-[4px] py-[2px] leading-none" style={{ opacity: own.resources[r] > 0 ? 1 : 0.42, boxShadow: `inset 0 -3px 0 ${RESOURCE_META[r].color}, inset 0 0 0 1px ${RESOURCE_META[r].trim}` }}><ResourceIconSvg resource={r} size={24} /><span className="num pb-[3px] text-[15px] font-bold">{own.resources[r]}</span></span>);
  const chronicle = <button type="button" onClick={p.onOpenChronicle} className="brass-btn flex h-[48px] min-w-0 flex-1 flex-col items-center justify-center gap-[2px] text-[12px] font-semibold leading-none"><ScrollText size={19} />Chronicle</button>;
  if (p.landscape) {
    return (
      <aside className="oak safe-right scroll-brass relative z-20 flex h-full w-[172px] flex-none flex-col gap-2 overflow-y-auto p-2" style={{ boxShadow: 'inset 3px 0 0 #b89347' }} data-catan-dock="landscape">
        {own ? <><div className="flex items-center gap-1.5"><Dice state={p.state} size={27} /><PrimaryButton {...p} className="h-[46px] min-w-0 flex-1 text-[13px]" /></div><div className="flex gap-[3px]">{goods}</div></> : <><WatcherNote state={p.state} /><Dice state={p.state} size={34} /></>}
        <div className="mt-auto grid grid-cols-2 gap-1.5">{triggers}{chronicle}</div>
      </aside>
    );
  }
  return (
    <footer className="oak safe-bottom relative z-20 w-full flex-none" style={{ boxShadow: 'inset 0 3px 0 #b89347' }} data-catan-dock="portrait">
      <div className="flex h-[58px] items-center gap-1.5 px-2 pt-[5px]">
        {own ? <><div className="flex min-w-0 flex-1 gap-[3px]">{goods}</div><Dice state={p.state} size={28} /><PrimaryButton {...p} className="h-[46px] w-[96px] flex-none text-[14px]" /></> : <><div className="min-w-0 flex-1"><WatcherNote state={p.state} /></div><Dice state={p.state} size={32} /></>}
      </div>
      <div className="flex gap-1.5 px-2 pb-2 pt-1">{triggers}{!own && chronicle}</div>
    </footer>
  );
}

type OwnSheetProps = Omit<CascoHandDockProps, 'watching' | 'onOpenChronicle' | 'onOpenPlayers'> & { readonly onClose: () => void };

export function CascoHandSheet({ onClose, ...p }: OwnSheetProps) {
  const own = getOwnHand(p.state, p.viewerSeat);
  if (!own) return null;
  return (
    <CascoSheet name="hand" title={`Your Hand · ${own.player.resourceCount} cards`} aside={<ScoreBadge state={p.state} seat={own.player.seatIndex} viewerSeat={p.viewerSeat} />} onClose={onClose}>
      <div className="flex justify-between gap-1.5 pt-2">{RESOURCE_IDS.map((r) => <span key={r} className="relative"><span className="block" style={{ opacity: own.resources[r] > 0 ? 1 : 0.36 }}><ResourceCardArtSvg resource={r} width={58} height={81} /></span>{countBadge(own.resources[r])}</span>)}</div>
      {own.player.resourceCount > SEVEN_DISCARD_THRESHOLD && <p className="mt-2 text-[13.5px] font-semibold text-[#ffb19e]">Over {SEVEN_DISCARD_THRESHOLD} cards: a 7 would cost you {Math.floor(own.player.resourceCount / 2)}.</p>}
      <h3 className="mb-1.5 mt-3 font-display text-[14.5px] font-bold text-[#f3dda0]">Development Cards</h3>
      <div className="flex flex-wrap gap-2"><DevChips {...p} own={own} after={onClose} /></div>
    </CascoSheet>
  );
}

export function CascoBuildSheet({ onClose, ...p }: OwnSheetProps) {
  const own = getOwnHand(p.state, p.viewerSeat);
  if (!own) return null;
  return <CascoSheet name="build" title="Build" onClose={onClose}><BuildButtons {...p} own={own} phone after={onClose} /><p className="mt-2 text-[13.5px] text-[#dcc899]">Pick a piece, then tap a glowing site. Faded goods are the ones you still need.</p></CascoSheet>;
}

/* ------------------------------------ The coach ------------------------------------ */

export interface CascoCoachSuggestion { readonly action: CatanAction; readonly label: string; readonly prob: number; readonly reason: string }

export interface CascoCoachPillProps {
  readonly enabled: boolean;
  readonly winProb: number | null;
  readonly suggestions: readonly CascoCoachSuggestion[];
  readonly modelLabel: string;
  readonly canApply: boolean;
  readonly onApply: (action: CatanAction) => void;
}

const percent = (p: number): number => Math.round(Math.max(0, Math.min(1, p)) * 100);
const hope = (p: number): string => (p >= 0.5 ? '#6fe0b0' : p >= 0.2 ? '#ffcf5e' : '#ff8d7a');

/** Advice on a brass plate over the board. It moves nothing beneath it, and with the coach off it is not there at all. */
export function CascoCoachPill({ enabled, winProb, suggestions, modelLabel, canApply, onApply }: CascoCoachPillProps) {
  const [open, setOpen] = useState(false);
  // The last reading stands while events play, so the plate does not blink between one move and the next.
  const last = useRef<number | null>(null);
  if (winProb !== null) last.current = winProb;
  if (!enabled) return null;
  const odds = winProb ?? last.current;
  const top = suggestions[0];
  return (
    <section data-catan-coach-pill aria-label="AI Strategy Coach" className="a-stage pointer-events-none absolute right-3 top-2.5 z-[42] flex max-h-[calc(100%-20px)] w-[356px] flex-col gap-1.5 phone:right-2 phone:top-[50px] phone:max-h-[calc(100%-58px)] phone:w-[330px] phone:max-w-[calc(100%-16px)] lying:top-1.5 lying:max-h-[calc(100%-12px)]">
      <div className="pointer-events-auto flex flex-none items-center gap-1.5 rounded-[7px] py-1 pl-1.5 pr-1.5" style={{ background: 'linear-gradient(180deg,#4a3b1c,#241b0c 70%,#1a1308)', boxShadow: 'inset 0 0 0 1.5px #d9b563, inset 0 2px 0 rgb(255 236 180 / .28), 0 5px 16px rgb(0 0 0 / .6)' }}>
        <button type="button" aria-expanded={open} aria-label={open ? 'Hide the top moves' : 'Show the top moves'} onClick={() => setOpen(!open)} className="flex min-w-0 flex-1 items-center gap-2 rounded-[5px] text-left hover:bg-white/[.06]">
          <span className="flex h-[38px] w-[38px] flex-none items-center justify-center rounded-full" style={{ background: odds === null ? '#4d3f22' : `conic-gradient(${hope(odds)} ${Math.max(0, Math.min(1, odds)) * 360}deg, #4d3f22 0)`, boxShadow: '0 0 0 1px #120c04' }} aria-hidden><span className="flex h-[29px] w-[29px] items-center justify-center rounded-full bg-[#171006] text-[#ffe08a]"><Compass size={17} /></span></span>
          <span className="min-w-0 flex-1"><span data-catan-winprob className="block whitespace-nowrap text-[14px] font-bold leading-[17px]" style={{ color: odds === null ? '#ffe3a0' : hope(odds) }}>{odds === null ? 'Reading the board' : `Win Prob: ${percent(odds)}%`}</span><span className="block truncate text-[13.5px] font-medium leading-[17px] text-[#f3e6c6]" title={top?.label}>{top ? `Coach: ${top.label}` : 'Coach: no move to weigh now'}</span></span>
          <ChevronDown size={18} className="flex-none text-[#f3dda0] transition-transform" style={{ transform: open ? 'rotate(180deg)' : undefined }} aria-hidden />
        </button>
        {canApply && top && <button type="button" data-catan-coach-apply onClick={() => onApply(top.action)} title={`Play it: ${top.label}`} className="gilt-btn h-[34px] flex-none px-3.5 font-display text-[14px] font-bold phone:h-11">Apply</button>}
      </div>
      {open && (
        <div className="parchment scroll-brass pointer-events-auto flex min-h-0 flex-col overflow-y-auto overscroll-contain rounded-[6px] px-3 pb-2 pt-2" style={{ border: '2px solid #8d6d30', boxShadow: '0 12px 30px rgb(0 0 0 / .7)' }}>
          <h2 className="flex-none font-display text-[14.5px] font-bold leading-[18px]">Top Moves</h2><div className="rule-ink my-1.5 flex-none" />
          {suggestions.length === 0 ? <p className="py-1 text-[14px] italic leading-[18px]">Advice returns on your next move.</p> : (
            <ol className="flex flex-none flex-col gap-1.5">
              {suggestions.slice(0, 3).map((s, i) => (
                <li key={`${i}-${s.label}`} className="flex items-center gap-2 rounded-[4px] px-2 py-1.5" style={{ background: i === 0 ? 'rgb(255 226 150 / .62)' : 'rgb(255 255 255 / .3)', boxShadow: `inset 0 0 0 1px ${i === 0 ? '#8d6d30' : 'rgb(90 62 28 / .4)'}` }}>
                  <span className="num flex-none text-[14px] font-bold text-[#7a2c24]">#{i + 1}</span>
                  <span className="min-w-0 flex-1"><span className="block text-[14.5px] font-bold leading-[17px]">{s.label}</span><span className="mt-[3px] flex items-center gap-1.5"><span className="h-[7px] min-w-0 flex-1 overflow-hidden rounded-full bg-[#241b13]/25" aria-hidden><span className="block h-full rounded-full" style={{ width: `${Math.max(2, percent(s.prob))}%`, background: 'linear-gradient(90deg,#1f6a55,#3a9f7b)' }} /></span><span className="num w-[34px] flex-none text-right text-[12.5px] font-semibold">{percent(s.prob)}%</span></span><span className="mt-[2px] block text-[13.5px] leading-[16px] text-[#4a3520]">{s.reason}</span></span>
                  {canApply && <button type="button" aria-label={`Apply: ${s.label}`} onClick={() => onApply(s.action)} className="gilt-btn h-[30px] flex-none px-2.5 font-display text-[13px] font-bold phone:h-11">Apply</button>}
                </li>
              ))}
            </ol>
          )}
          <p className="mt-2 flex-none text-right"><span className="inline-block rounded-full bg-[#2b2013] px-2.5 text-[12px] font-semibold leading-[19px] text-[#f3dda0]">{modelLabel}</span></p>
        </div>
      )}
    </section>
  );
}

/* ------------------------------------ The chronicle ------------------------------------ */

/** Lies over the board's right edge, below the coach's plate, and takes no space of its own. */
export function CascoChronicleDrawer({ open, state, onClose }: { readonly open: boolean; readonly state: CatanGameState; readonly onClose: () => void }) {
  if (!open) return null;
  return (
    <div className="pointer-events-none absolute bottom-3 right-3 top-[66px] z-[41] flex w-[330px] max-w-[calc(100%-16px)] flex-col justify-start phone:bottom-2 phone:right-2 phone:top-[106px] lying:top-[62px]" data-catan-chronicle-drawer>
      <section aria-label="Chronicle" className="parchment a-stage pointer-events-auto flex max-h-full min-h-0 flex-col rounded-[6px]" style={{ border: '2px solid #8d6d30', boxShadow: '0 12px 30px rgb(0 0 0 / .7)' }}>
        <header className="flex flex-none items-center justify-between py-1 pl-3 pr-1"><h2 className="font-display text-[16px] font-bold">Chronicle</h2><button type="button" onClick={onClose} aria-label="Close the Chronicle" className="flex items-center justify-center rounded p-1.5 hover:bg-black/10"><X size={18} /></button></header>
        <ol className="scroll-brass min-h-0 flex-1 overflow-y-auto overscroll-contain px-2 pb-2">
          {state.publicHistory.length === 0 && <li className="px-1 pb-2 text-[14.5px] italic">Nothing has happened yet.</li>}
          {[...state.publicHistory].reverse().map((entry, i) => {
            const told = describePublicHistoryEntry(entry, state);
            const ink = CASCO_TONE_INK[told.tone];
            return <li key={`${entry.seq}-${entry.kind}-${i}`} className="mb-1 flex gap-2 rounded-[4px] bg-white/35 px-2 py-1" style={{ boxShadow: `inset 4px 0 0 ${ink.deep}` }}><span className="num mt-px h-[18px] min-w-[30px] flex-none rounded-full px-1.5 text-center text-[11.5px] font-bold leading-[18px] text-[#fff6e0]" style={{ background: ink.deep }}>T{entry.turnNumber}</span><span className="min-w-0 leading-[17px]"><span className="block text-[14px] font-bold" style={{ color: ink.deep }}>{told.title}</span><span className="block text-[13.5px] text-[#3a2c1c]">{told.detail}</span></span></li>;
          })}
        </ol>
      </section>
    </div>
  );
}

/* ------------------------------------ Rules ------------------------------------ */

const Chapter = ({ title, children }: { title: string; children: ReactNode }) => <section className="mb-4 break-inside-avoid"><h3 className="mb-1 font-display text-[16.5px] font-bold text-[#7a2c24]">{title}</h3><div className="text-[15.5px] leading-[20px]">{children}</div></section>;
const row = 'border-t border-[#5a3e1c]/35 py-1.5 align-middle';

export function CascoRulesModal({ onClose }: { readonly onClose: () => void }) {
  const costs = [['Timber Road', BUILD_COSTS.road, '0'], ['Outpost', BUILD_COSTS.outpost, '1'], ['Port City', BUILD_COSTS.port_city, '2'], ['Development Card', BUILD_COSTS.dev_card, '0 or 1']] as const;
  return (
    <CascoDialog name="rules" title="Rules of the Isles" width={860} onClose={onClose}>
      <div className="columns-2 gap-7 phone:columns-1">
        <Chapter title="Victory">Reach <b>10 Victory Points on your own turn</b> and you win at once. Hidden Maritime Charters count, and are revealed then.</Chapter>
        <Chapter title="Build Costs">
          <table className="w-full text-left"><thead><tr className="text-[13.5px]"><th className="pb-1">Piece</th><th className="pb-1">Cost</th><th className="pb-1 text-right">VP</th></tr></thead><tbody>{costs.map(([name, cost, vp]) => <tr key={name}><td className={`${row} font-semibold`}>{name}</td><td className={row}><span className="sr-only">{formatBundle(cost)}</span><CostPips cost={cost} size={22} /></td><td className={`${row} num text-right`}>{vp}</td></tr>)}</tbody></table>
          <p className="mt-1.5">Outposts stand at least two edges apart and must touch your own road. A Port City replaces an Outpost and collects 2 cards.</p>
        </Chapter>
        <Chapter title="Trade"><p><b>Maritime:</b> give the Bank 4 alike for 1 of your choice. A general wharf lowers that to 3, and a resource wharf to 2 of its own kind.</p><p className="mt-1"><b>Domestic:</b> on your turn, after the roll, offer rivals any swap. Both sides must give, never the same resource.</p></Chapter>
        <Chapter title="A Roll of 7"><p>No hex produces. Anyone with more than {SEVEN_DISCARD_THRESHOLD} cards discards half, rounded down. The roller then moves the Brigand to a new hex, which stops producing, and steals 1 random card from a rival beside it.</p></Chapter>
        <Chapter title="Development Cards">
          <table className="w-full text-left"><tbody>{DEV_CARD_TYPES.map((t) => <tr key={t}><td className={`${row} w-[38px]`}><DevCardIconSvg kind={t} size={30} /></td><td className={row}><b>{DEV_CARD_DISPLAY[t].displayName}</b><span className="block text-[14px] leading-[17px]">{DEV_CARD_DISPLAY[t].shortDescription}</span></td><td className={`${row} num text-right font-bold`}>×{DEV_CARD_DECK_COUNTS[t]}</td></tr>)}</tbody></table>
          <p className="mt-1.5">Play one a turn, before or after the roll, and never on the turn you bought it.</p>
        </Chapter>
        <Chapter title="Special Awards">
          <p className="flex items-center gap-2"><AwardMedallionSvg kind="longest_route" size={38} /><span><b>Longest Trade Route, +2 VP.</b> The longest unbroken run of at least {LONGEST_ROAD_MIN_LENGTH} roads.</span></p>
          <p className="mt-1.5 flex items-center gap-2"><AwardMedallionSvg kind="largest_watch" size={38} /><span><b>Largest Watch, +2 VP.</b> The most Coast Guard cards played, at least {LARGEST_ARMY_MIN_KNIGHTS}.</span></p>
          <p className="mt-1.5">A rival must beat the holder, not tie, to take either one.</p>
        </Chapter>
      </div>
    </CascoDialog>
  );
}

/* ------------------------------------ The end ------------------------------------ */

export interface CascoEndGameModalProps {
  readonly state: CatanGameState;
  readonly viewerSeat: PlayerIndex | null;
  readonly onDownloadReplay: () => void;
  readonly onLogToGitHub?: () => void;
  /** Shown beside the log button once it has been pressed. */
  readonly logStatus?: string | null;
  readonly onPlayAgain?: () => void;
  readonly onReturnToLobby?: () => void;
  readonly onBackToHub: () => void;
  /** Sets the page aside so the final board can be studied. */
  readonly onClose: () => void;
}

export function CascoEndGameModal(p: CascoEndGameModalProps) {
  const { state, viewerSeat } = p;
  const { outcome } = state;
  if (outcome.status !== 'won') return null;
  const winner = state.players[outcome.winnerIndex]!;
  const color = seatColor(state, winner.seatIndex);
  const ink = CASCO_PLAYER_PALETTE[color];
  const score = (seat: PlayerIndex) => getVisibleScore(state, seat, viewerSeat);
  const parts = [['Outposts', winner.outpostsBuilt, winner.outpostsBuilt], ['Port Cities', winner.citiesBuilt, winner.citiesBuilt * 2], ['Longest Trade Route', winner.hasLongestRoad ? 1 : 0, winner.hasLongestRoad ? 2 : 0], ['Largest Watch', winner.hasLargestArmy ? 1 : 0, winner.hasLargestArmy ? 2 : 0], ['Maritime Charters', outcome.revealedVpCards, outcome.revealedVpCards]] as const;
  const standings = [...state.players].sort((a, b) => Number(b.seatIndex === winner.seatIndex) - Number(a.seatIndex === winner.seatIndex) || score(b.seatIndex).shown - score(a.seatIndex).shown);
  const button = 'flex h-[42px] items-center justify-center gap-1.5 whitespace-nowrap px-4 text-[14.5px] font-semibold phone:flex-1 phone:px-2.5 phone:text-[13px]';
  return (
    <CascoDialog name="end-game" title="Harbor Victory" width={920} onClose={p.onClose} footer={(
      <>
        <button type="button" onClick={p.onDownloadReplay} className={`brass-btn ${button}`}><Download size={16} />Download Replay JSON</button>
        {p.onLogToGitHub && <button type="button" onClick={p.onLogToGitHub} className={`brass-btn ${button}`}><Github size={16} />{p.logStatus ?? 'Log to GitHub DB'}</button>}
        {p.onReturnToLobby && <button type="button" onClick={p.onReturnToLobby} className={`brass-btn ${button}`}><Anchor size={16} />Return to Lobby</button>}
        <button type="button" data-back-to-hub onClick={p.onBackToHub} className={`brass-btn ${button}`}><ArrowLeft size={16} />Parlor Hub</button>
        {p.onPlayAgain && <button type="button" data-catan-play-again onClick={p.onPlayAgain} className={`gilt-btn font-display ${button}`}><RotateCcw size={16} />Play Again</button>}
      </>
    )}>
      <div className="flex items-center gap-5 rounded-[6px] px-5 py-3.5 phone:gap-3 phone:px-3 phone:py-2.5" style={{ background: `linear-gradient(100deg,${ink.dark},${ink.base} 70%,${ink.dark})`, color: ink.ink, boxShadow: 'inset 0 0 0 2px #f3dda0, 0 4px 14px rgb(0 0 0 / .4)' }}>
        <span className="flex h-[88px] w-[88px] flex-none items-center justify-center rounded-full phone:h-[60px] phone:w-[60px]" style={{ background: 'radial-gradient(circle at 36% 28%,#fffaf0,#e2c176 60%,#8d6d30)', boxShadow: 'inset 0 0 0 3px #5d4216, inset 0 0 0 5px #ffe9ad' }}><PlayerEmblemSvg color={color} size={50} /></span>
        <div className="min-w-0 flex-1"><p className="truncate font-display text-[27px] font-bold leading-[32px] phone:text-[19px] phone:leading-[23px]">{winner.displayName}</p><p className="text-[16px] font-semibold leading-[20px] phone:text-[13.5px] phone:leading-[17px]">{winner.seatIndex === viewerSeat ? 'You rule the Isles of Casco.' : 'Rules the Isles of Casco.'} {state.turnNumber} turns played.</p></div>
        <p className="flex-none text-center leading-none"><span className="num block text-[48px] font-bold phone:text-[34px]">{score(winner.seatIndex).shown}</span><span className="text-[13.5px] font-bold">Victory Points</span></p>
      </div>
      <div className="mt-4 grid grid-cols-[260px_1fr] gap-6 phone:mt-3 phone:grid-cols-1 phone:gap-3">
        <section aria-label="How the winner scored"><h3 className="mb-1 font-display text-[16px] font-bold text-[#7a2c24]">Winning Score</h3><table className="w-full text-[15.5px]"><tbody>{parts.map(([name, count, vp]) => <tr key={name} style={{ opacity: vp > 0 ? 1 : 0.5 }}><td className={row}>{name}{count > 1 && <span className="num text-[13px]"> ×{count}</span>}</td><td className={`${row} num text-right font-bold`}>{vp}</td></tr>)}</tbody></table></section>
        <section aria-label="Final standings" className="min-w-0"><h3 className="mb-1 font-display text-[16px] font-bold text-[#7a2c24]">Final Standings</h3>
          <table className="w-full text-[15px] phone:text-[13.5px]"><thead><tr className="text-[13px] text-[#55432f] phone:text-[12px]"><th className="pb-1 text-left">Captain</th>{['Outposts', 'Cities', 'Route', 'Watch', 'VP'].map((h) => <th key={h} className="pb-1 pl-1.5 text-right">{h}</th>)}</tr></thead>
            <tbody>{standings.map((pl) => <tr key={pl.seatIndex} className={pl.seatIndex === winner.seatIndex ? 'font-bold' : ''}><td className={`${row} max-w-[150px] phone:max-w-[96px]`}><span className="flex items-center gap-1.5"><PlayerEmblemSvg color={seatColor(state, pl.seatIndex)} size={18} className="flex-none" /><span className="truncate">{pl.displayName}</span></span></td>{[pl.outpostsBuilt, pl.citiesBuilt, pl.longestRoadLength, pl.playedKnights].map((n, i) => <td key={i} className={`${row} num text-right`}>{n}</td>)}<td className={`${row} num text-right font-bold`}>{score(pl.seatIndex).label}</td></tr>)}</tbody>
          </table>
        </section>
      </div>
    </CascoDialog>
  );
}
