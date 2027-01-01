/** Drawers that slide up from the phone's dock. Each stops short of the top, so the chart stays in sight. */
import { BookOpen, Bus, Check, Eye, Keyboard, Layers, LayoutGrid, Megaphone, Sparkles, Undo2, Volume2, VolumeX, X } from 'lucide-react';
import { useMemo, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from 'react';
import { InvestigatorPawnSvg, MonolithBackSvg, OldOneArtworkSvg, RelicArtworkSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { INVESTIGATORS, OLD_ONES, RELICS, TOWNS } from '../engine/catalog';
import type { GameState, HandCard, InvestigatorId, InvestigatorState, LegalAction, LocationId, OldOneTrackSlot, ResolutionEvent, TownId } from '../engine/types';
import type { PlaybackSpeed } from '../state/playback';
import type { GameControllerViewModel } from '../state/useGameController';
import { tradeInvolves, tradesOf } from './ActionModals';
import { BotBadge } from './BotBadge';
import type { LedgerTab } from './DeckLedgerModal';
import { ChronicleEntries } from './EventTheater';
import { HandCardView, HandCount, MindPill, RoleSideCard, SanityRow, sideRules } from './InvestigatorSheet';
import type { RuleTab } from './RulesModal';
import { CONNECTION, RoomCard, SeatsPanel, SessionItems, TablePreferences, isOnline } from './SessionMenu';
import { WatcherNote } from './Spectators';
import { DreadPiles } from './TopAltarBar';
import { Whereabouts } from './Whereabouts';
import { dreadForecast, type DreadOutlook } from './tacticalCues';
import { SEAL_STRIP_ORDER, TOWN_SHORT, clueGroups, relicsIn, sealModifiers, sealReadiness, type SealReadiness } from './teamInventory';
import { useEscape } from './useEscape';

interface SheetProps {
  readonly name: string;
  readonly title: string;
  readonly aside?: ReactNode;
  readonly landscape: boolean;
  /** Share of the screen's height it may take while the phone is upright. */
  readonly reach?: number;
  readonly onClose: () => void;
  readonly children: ReactNode;
  readonly footer?: ReactNode;
}

/** Closes by its button, by a tap on the chart behind, or by pulling its head down. */
export function BottomSheet({ name, title, aside, landscape, reach = 60, onClose, children, footer }: SheetProps) {
  useEscape(onClose);
  const panel = useRef<HTMLDivElement>(null);
  const from = useRef<number | null>(null);
  const pulled = (e: PointerEvent) => Math.max(0, e.clientY - from.current!);
  const drop = (e: PointerEvent) => {
    if (from.current === null) return;
    const far = pulled(e) > 64;
    from.current = null;
    if (far) onClose();
    else panel.current!.style.transform = '';
  };
  return (
    <div className="absolute inset-0 z-50 flex flex-col justify-end bg-[#050302]/35" onClick={onClose} data-sheet-backdrop>
      <div
        ref={panel} role="dialog" aria-label={title} data-sheet={name} onClick={(e) => e.stopPropagation()}
        className="iron a-sheet safe-bottom safe-left safe-right mx-auto flex w-full max-w-[680px] flex-col rounded-t-[14px]" style={{ maxHeight: `${landscape ? 82 : reach}dvh`, boxShadow: 'inset 0 2px 0 #b89347, 0 -14px 40px rgb(0 0 0 / .75)' }}
      >
        <header
          className="relative flex flex-none items-center gap-2 pb-1 pl-4 pr-1.5 pt-2.5" style={{ touchAction: 'none' }}
          onPointerDown={(e) => { if (e.target instanceof Element && e.target.closest('button')) return; from.current = e.clientY; e.currentTarget.setPointerCapture(e.pointerId); }}
          onPointerMove={(e) => { if (from.current !== null) panel.current!.style.transform = `translateY(${pulled(e)}px)`; }}
          onPointerUp={drop} onPointerCancel={drop}
        >
          <span className="absolute left-1/2 top-[6px] h-[4px] w-[44px] -translate-x-1/2 rounded-full bg-[#b89347]/70" />
          <h2 className="brass-text min-w-0 flex-none font-display text-[18px] font-bold leading-[24px]">{title}</h2>
          <div className="flex min-w-0 flex-1 items-center gap-2 text-[14px] text-[#dcc899]">{aside}</div>
          <button type="button" onClick={onClose} aria-label="Close" className="flex h-11 w-11 flex-none items-center justify-center rounded-full active:bg-white/15"><X size={22} /></button>
        </header>
        <div className="scroll-brass min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain px-3 pb-3">{children}</div>
        {footer && <div className="flex-none border-t border-[#8d6d30]/60 p-2.5">{footer}</div>}
      </div>
    </div>
  );
}

const wide = 'flex h-12 w-full items-center justify-center gap-2 text-[15px] font-semibold';
const H = ({ children }: { children: ReactNode }) => <h3 className="mb-1.5 mt-3.5 font-display text-[14px] font-bold text-[#f3dda0]">{children}</h3>;

/* -------------------------------------- Hand -------------------------------------- */

export function HandSheet({ investigator: inv, watching, playableUids, fareTowns, landscape, onCard, onClose }: {
  investigator: InvestigatorState; /** A watcher is looking over someone else's hand. */ watching: boolean; playableUids: ReadonlySet<string>; /** Towns whose Clues can buy a ride now. */ fareTowns: ReadonlySet<TownId>; landscape: boolean; onCard: (card: HandCard) => void; onClose: () => void;
}) {
  const [insane, setInsane] = useState(inv.isInsane);
  const rules = sideRules(inv);
  return (
    <BottomSheet name="hand" title="Hand" landscape={landscape} onClose={onClose} aside={<><HandCount held={inv.hand.length} limit={rules.handLimit} className="!text-[13px] !leading-[19px]" /><span className="truncate italic">{inv.displayName}</span></>}>
      {inv.hand.length === 0 && <p className="py-6 text-center text-[16px] italic text-[#cdb98c]">No cards in hand.</p>}
      <ul className="grid justify-center gap-x-2 gap-y-3 pt-1" style={{ gridTemplateColumns: 'repeat(auto-fill, 104px)' }}>
        {inv.hand.map((card) => {
          const ready = card.kind === 'relic' ? playableUids.has(card.uid) : fareTowns.has(card.town);
          const verb = card.kind === 'relic' ? (ready ? 'Play' : 'Read') : ready ? 'Take Bus' : null;
          return (
            <li key={card.uid} className="flex flex-col items-center gap-1" data-hand-card={card.uid}>
              <HandCardView card={card} scale="hand" onClick={verb ? () => onCard(card) : undefined} style={ready && card.kind === 'relic' ? { boxShadow: '0 0 0 2px #ffe08a, 0 0 14px rgb(255 205 100 / .75)' } : undefined} />
              <span className="flex h-[18px] items-center gap-1 text-[13px] font-semibold" style={{ color: ready ? '#ffe08a' : '#b8a67d' }}>{verb && (card.kind === 'clue' ? <Bus size={13} /> : <Sparkles size={13} />)}{verb ?? 'Clue'}</span>
            </li>
          );
        })}
      </ul>
      <H>{watching ? 'Role' : 'Your role'}</H>
      <RoleSideCard id={inv.id} insane={insane} onFlip={() => setInsane((v) => !v)} />
    </BottomSheet>
  );
}

/* -------------------------------------- Team -------------------------------------- */

const SEAL_LOOK: Readonly<Record<SealReadiness['status'], CSSProperties>> = {
  open: { background: 'linear-gradient(180deg,#2f2a20,#1c1913)', color: '#f3e6c6' },
  ready: { background: 'linear-gradient(180deg,#2c6b50,#173c2e)', color: '#fff3c9' },
  sealed: { background: 'linear-gradient(180deg,#1f4a3c,#122c24)', color: '#b9f0d8' },
  warded: { background: 'linear-gradient(180deg,#3c5a33,#1f3422)', color: '#ffe9a8' },
};

function SealCell({ seal }: { seal: SealReadiness }) {
  const { town, status } = seal;
  const word = status === 'warded' ? 'Warded' : status === 'sealed' ? 'Sealed' : status === 'ready' ? 'Ready' : `Need ${seal.missing}`;
  return (
    <li data-seal={town} data-seal-status={status} aria-label={`${TOWNS[town].name}: ${word}`} className="flex min-w-0 flex-col items-center rounded-[5px] px-0.5 py-1.5 leading-none" style={{ ...SEAL_LOOK[status], boxShadow: status === 'ready' ? 'inset 0 0 0 2px #ffe08a, 0 0 12px rgb(255 214 110 / .7)' : `inset 0 0 0 1.500px ${TOWNS[town].accentHex}` }}>
      <span className="flex items-center gap-1 text-[14px] font-bold"><TownEmblemSvg town={town} size={21} />{TOWN_SHORT[town]}</span>
      <span className="num mt-1 text-[14px] font-semibold">{status === 'sealed' || status === 'warded' ? `×${seal.held}` : `${seal.held}/${seal.needed}${seal.needsConnected ? '+1' : ''}`}</span>
      <span className="mt-1 flex items-center gap-[3px] text-[12.5px] font-semibold">{status !== 'open' && <Check size={12} strokeWidth={3} />}{word}</span>
    </li>
  );
}

export function TeamSheet({ seats, bots, table, activeId, legal, playableUids, landscape, onTrade, onPlayRelic, onOpenAll, onClose }: {
  /** Who holds which seat, for an online table. */ seats: ReactNode; /** Investigators an AI plays. */ bots: ReadonlySet<InvestigatorId>; table: GameState; activeId: InvestigatorId; legal: readonly LegalAction[]; playableUids: ReadonlySet<string>; landscape: boolean;
  onTrade: (mateId: InvestigatorId) => void; onPlayRelic: (actorId: InvestigatorId, uid: string) => void; onOpenAll: () => void; onClose: () => void;
}) {
  const party = table.investigators;
  const active = party.find((i) => i.id === activeId)!;
  const trades = useMemo(() => tradesOf(table, legal), [table, legal]);
  const here = (inv: InvestigatorState) => inv.id !== activeId && inv.locationId === active.locationId && trades.some((t) => tradeInvolves(t, inv.id));
  return (
    <BottomSheet
      name="team" title="Team & Seals" landscape={landscape} onClose={onClose}
      aside={<button type="button" data-all-hands onClick={onOpenAll} className="brass-btn ml-auto flex h-11 items-center gap-1.5 whitespace-nowrap px-3 text-[14px] font-semibold text-[#eadfc8]"><LayoutGrid size={16} />All Hands</button>}
    >
      <ul className="grid grid-cols-4 gap-1.5 pt-1" aria-label="Seal readiness, all hands together" data-seal-strip>{SEAL_STRIP_ORDER.map((t) => <SealCell key={t} seal={sealReadiness(table, t)} />)}</ul>
      {sealModifiers(table).map((m) => <p key={m} className="mt-1.5 text-[13.5px] italic leading-[16px] text-[#dcc899]">{m}</p>)}
      <ul className="mt-2.5 grid gap-2 lying:grid-cols-2">
        {party.map((inv) => (
          <li key={inv.id} data-roster={inv.id} className="rounded-[6px] p-2" style={{ background: inv.id === activeId ? 'linear-gradient(180deg,#4a3a1b,#261d0d)' : 'linear-gradient(180deg,#2d2920,#1b1813)', boxShadow: `inset 0 0 0 1.500px ${inv.id === activeId ? '#e2c176' : '#5d4b26'}` }}>
            <div className="flex items-center gap-2">
              <InvestigatorPawnSvg id={inv.id} isActive={inv.id === activeId} isInsane={inv.isInsane} size={44} className="flex-none" />
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-1.5"><span className="flex min-w-0 items-center gap-1.5"><span className="truncate font-display text-[14.5px] font-bold leading-[18px] text-[#f8e9c4]">{INVESTIGATORS[inv.id].name}</span>{bots.has(inv.id) && <BotBadge data-bot-badge={inv.id} />}</span><HandCount held={inv.hand.length} limit={sideRules(inv).handLimit} className="!text-[13px] !leading-[18px]" /></div>
                <div className="mt-0.5 flex items-center gap-2"><span className="min-w-0 flex-1 truncate text-[14px] italic leading-[17px] text-[#cdb98c]">{inv.displayName}</span><MindPill insane={inv.isInsane} /><SanityRow sanity={inv.sanity} max={inv.maxSanity} size={14} /></div>
              </div>
            </div>
            <div className="mt-1.5"><Whereabouts inv={inv} active={active} table={table} onTrade={here(inv) ? () => onTrade(inv.id) : null} /></div>
            <div className="mt-2 flex flex-wrap items-center gap-1.5" data-hand-chips>
              {inv.hand.length === 0 && <span className="text-[14px] italic text-[#b8a67d]">Empty hand</span>}
              {clueGroups(inv.hand).map(({ town, cards }) => <span key={town} data-clue-chip={town} className="flex h-[30px] items-center gap-1 rounded-[5px] pl-1 pr-2 text-[14px] font-bold text-[#fff6dd]" style={{ background: `color-mix(in srgb, ${TOWNS[town].accentHex} 62%, #14100a)`, boxShadow: `inset 0 0 0 1px ${TOWNS[town].accentHex}`, textShadow: '0 1px 1px #000' }}><TownEmblemSvg town={town} size={22} />{TOWN_SHORT[town]}<span className="num text-[13px] font-semibold">×{cards.length}</span></span>)}
              {relicsIn(inv.hand).map((c) => {
                const ready = playableUids.has(c.uid);
                return <button key={c.uid} type="button" data-relic-pill={c.relicId} data-playable={ready || undefined} aria-label={`${ready ? 'Play' : 'Read'} ${RELICS[c.relicId].name}`} onClick={() => onPlayRelic(inv.id, c.uid)} className={`${ready ? 'gilt-btn' : 'brass-btn'} flex h-11 items-center gap-1.5 pl-1.5 pr-3 text-left text-[14px] font-semibold leading-[15px]`}><RelicArtworkSvg relicId={c.relicId} size={28} /><span>{RELICS[c.relicId].name}{ready && <span className="block text-[12.5px] font-bold">Play Relic</span>}</span></button>;
              })}
            </div>
          </li>
        ))}
      </ul>
      {seats}
    </BottomSheet>
  );
}

/* -------------------------------------- Tools -------------------------------------- */

const SPEEDS: readonly { readonly id: PlaybackSpeed; readonly label: string }[] = [{ id: 'slow', label: 'Slow' }, { id: 'normal', label: 'Norm' }, { id: 'fast', label: 'Fast' }];

export function ToolsSheet(p: {
  /** A watcher gets the lens, the speed and the record, and no Undo. */ watching: boolean; landscape: boolean; canUndo: boolean; undoBlockedReason: string | null; onUndo: () => void; lensOn: boolean; onToggleLens: () => void; speed: PlaybackSpeed; onSpeedChange: (speed: PlaybackSpeed) => void;
  history: readonly ResolutionEvent[]; focusedSeq: number | null; onFocusEvent: (seq: number) => void; onFocusLocation: (seq: number, id: LocationId) => void; onOpenOldOnes: () => void; onOpenLedger: () => void; onClose: () => void;
}) {
  return (
    <BottomSheet name="tools" title="Tools" landscape={p.landscape} reach={55} onClose={p.onClose}>
      <div className={`grid gap-2 pt-1 ${p.watching ? 'grid-cols-3 [&>button]:!gap-1.5 [&>button]:!text-[14px]' : 'grid-cols-2 lying:grid-cols-4'}`}>
        {!p.watching && <button type="button" data-undo aria-disabled={!p.canUndo} aria-describedby={p.canUndo ? undefined : 'phone-undo-why'} onClick={() => { if (p.canUndo) p.onUndo(); }} className={`brass-btn ${wide}`} style={p.canUndo ? undefined : { background: 'linear-gradient(180deg,#26231d,#191713)', color: '#a99f88' }}><Undo2 size={18} />Undo</button>}
        <button type="button" data-lens-toggle aria-pressed={p.lensOn} onClick={p.onToggleLens} className={`brass-btn ${wide} ${p.lensOn ? 'is-on' : ''}`}><Eye size={18} />Threat Lens</button>
        <button type="button" onClick={p.onOpenOldOnes} className={`brass-btn ${wide}`}><Eye size={18} className="text-[#ffb547]" />Old Ones</button>
        <button type="button" data-open-ledger onClick={p.onOpenLedger} className={`brass-btn ${wide}`}><Layers size={18} />Deck Ledger</button>
      </div>
      {p.watching && <p className="mt-2 flex items-center justify-center gap-1.5 text-[14px] italic leading-[17px] text-[#dcc899]" data-ping-hint><Megaphone size={15} />Long-press the map to Ping</p>}
      {!p.watching && !p.canUndo && p.undoBlockedReason && <p id="phone-undo-why" className="mt-1.5 text-[14px] italic leading-[17px] text-[#dcc899]">{p.undoBlockedReason}</p>}
      <div className="mt-2 flex items-center gap-2">
        <span className="flex-none font-display text-[14px] font-bold text-[#f3dda0]">Event speed</span>
        <div className="flex min-w-0 flex-1 gap-1" role="group" aria-label="Event speed">{SPEEDS.map((s) => <button key={s.id} type="button" data-speed={s.id} aria-pressed={p.speed === s.id} onClick={() => p.onSpeedChange(s.id)} className={`brass-btn h-11 flex-1 text-[14.5px] font-semibold ${p.speed === s.id ? 'is-on' : ''}`}>{s.label}</button>)}</div>
      </div>
      <H>Chronicle</H>
      <ol className="parchment space-y-1.5 rounded-[5px] p-2" aria-label="Chronicle"><ChronicleEntries history={p.history} focusedSeq={p.focusedSeq} onFocusEvent={p.onFocusEvent} onFocusLocation={p.onFocusLocation} /></ol>
    </BottomSheet>
  );
}

/* ------------------------------- Old Ones and decks ------------------------------- */

export function OldOnesSheet({ track, rate, cultists, shoggoths, deckCount, dread, landscape, onOpenLedger, onClose }: {
  track: readonly OldOneTrackSlot[]; rate: number; cultists: { readonly supply: number; readonly board: number }; shoggoths: { readonly supply: number; readonly board: number }; deckCount: number; dread: DreadOutlook; landscape: boolean; onOpenLedger: (tab: LedgerTab) => void; onClose: () => void;
}) {
  const awake = track.filter((s) => s.revealed).length;
  const [first, ...rest] = dreadForecast(dread);
  return (
    <BottomSheet
      name="old_ones" title="Old Ones & Decks" landscape={landscape} onClose={onClose}
      footer={<div className="grid grid-cols-2 gap-2"><button type="button" onClick={() => onOpenLedger('summoning')} className={`gilt-btn ${wide}`}><Layers size={17} />Summoning</button><button type="button" onClick={() => onOpenLedger('player')} className={`gilt-btn ${wide}`}><Layers size={17} />Player Deck</button></div>}
    >
      <p className="text-[15px] leading-[19px] text-[#eadfc8]"><b className="text-[#ffe08a]">{awake} of 7 awake.</b> Each Summoning reveals <b className="text-[#ffe08a]">{rate}</b> cards. The fourth to wake makes it 3, and the seventh is Cthulhu.</p>
      <ol className="mt-2 grid gap-1.5 lying:grid-cols-2" aria-label="Old Ones track">
        {track.map((slot, i) => {
          const def = OLD_ONES[slot.oldOneId];
          const final = slot.summoningRatePrinted === 'X';
          const shown = slot.revealed || final;
          const live = slot.revealed && !slot.canceledBySigil;
          const note = slot.canceledBySigil ? 'Canceled by the Sigil of Leng' : final ? 'Ends the game' : def.kind === 'permanent' ? 'Permanent' : 'Resolved once';
          return (
            <li key={slot.slotIndex} data-old-one={slot.revealed ? slot.oldOneId : 'asleep'} className="flex items-center gap-2.5 rounded-[5px] p-1.5" style={{ background: live ? 'linear-gradient(90deg,#4a1218,#230a0f)' : 'rgb(0 0 0 / .28)', boxShadow: `inset 0 0 0 1px ${live ? '#e9a94c' : '#4d4128'}` }}>
              <span className="flex h-[46px] w-[46px] flex-none items-center justify-center" style={{ clipPath: 'polygon(12% 0, 88% 0, 100% 16%, 100% 100%, 0 100%, 0 16%)', background: live ? 'radial-gradient(circle at 50% 42%, #7a1a20, #330810 72%)' : 'linear-gradient(160deg, #57534a, #2f2d29 60%, #1d1c1a)' }}>{shown ? <OldOneArtworkSvg oldOneId={slot.oldOneId} awakened={live} size={40} style={final && !live ? { color: '#8fd6bd' } : {}} /> : <MonolithBackSvg seed={slot.slotIndex} size={38} />}</span>
              <span className="min-w-0 flex-1 leading-tight"><span className="block text-[15px] font-semibold text-[#f8e9c4]">{shown ? def.name : 'Slumbering'}<span className="ml-1.5 text-[13px] font-normal italic text-[#dcc899]">{shown ? note : `Awakens ${i + 1} of 7`}</span></span>{shown && <span className="mt-0.5 block text-[14px] leading-[17px] text-[#eadfc8]">{def.rulesText}</span>}</span>
              <span className="num flex-none rounded-[3px] bg-[#14110b] px-1.5 text-[13px] font-semibold leading-[20px]" style={{ color: final ? '#ff7d86' : '#c8b38b' }} aria-label={`Summoning rate ${slot.summoningRatePrinted}`}>{slot.summoningRatePrinted}</span>
            </li>
          );
        })}
      </ol>
      <H>Supplies</H>
      <div className="parchment rounded-[5px] p-2.5 text-[15px] leading-[19px]">
        <p><b>Cultists:</b> {cultists.supply} left, {cultists.board} on the board. <b>Shoggoths:</b> {shoggoths.supply} left, {shoggoths.board} on the board. If one must be placed and none remain, all is lost.</p>
        <p className="mt-1.5"><b>Player deck:</b> {deckCount} cards, about {dread.turnsLeft} {dread.turnsLeft === 1 ? 'turn' : 'turns'}. <b>Dread Rising:</b> {dread.drawn} of 4 drawn.</p>
        <div className="my-1.5"><DreadPiles dread={dread} /></div>
        <p className="font-semibold">{first}</p>{rest.map((line) => <p key={line}>{line}</p>)}
      </div>
    </BottomSheet>
  );
}

/* -------------------------------------- Menu -------------------------------------- */

export function MenuSheet({ controller: c, landscape, onOpenArchive, onOpenKeeper, onOpenRules, onOpenTutorial, onLeaveLesson, onClose }: { controller: GameControllerViewModel; landscape: boolean; onOpenArchive: () => void; onOpenKeeper: () => void; onOpenRules: (tab: RuleTab) => void; onOpenTutorial?: () => void; /** Set inside a lesson, whose board has no session of its own. */ onLeaveLesson?: () => void; onClose: () => void }) {
  const room = isOnline(c) && c.roomStatus.roomCode !== null;
  const line = CONNECTION[c.roomStatus.status];
  return (
    <BottomSheet name="menu" title="Menu" landscape={landscape} reach={78} onClose={onClose} aside={isOnline(c) ? <span className="truncate font-semibold" style={{ color: line.ink }}>{line.label}</span> : <span className="font-semibold text-[#f3e6c6]">{onLeaveLesson ? 'Tutorial' : c.mode === 'local' ? 'Pass-and-Play' : 'Solo'}</span>}>
      <div className="grid grid-cols-3 gap-2 pt-1">
        <button type="button" data-mute aria-pressed={c.sound.muted} onClick={c.sound.toggleMute} className={`brass-btn ${wide} !text-[14px]`}>{c.sound.muted ? <VolumeX size={18} /> : <Volume2 size={18} />}{c.sound.muted ? 'Muted' : 'Sound'}</button>
        <button type="button" data-open-rules onClick={() => onOpenRules('Turn Flow')} className={`brass-btn ${wide} !text-[14px]`}><BookOpen size={18} />Rules</button>
        <button type="button" onClick={() => onOpenRules('Hotkeys')} className={`brass-btn ${wide} !text-[14px]`}><Keyboard size={18} />Hotkeys</button>
      </div>
      {room && <div className="mt-2.5"><RoomCard controller={c} /></div>}
      <SeatsPanel controller={c} />
      <WatcherNote spectators={c.spectators} localPlayerId={c.localPlayerId} />
      <TablePreferences controller={c} />
      <div className="mt-2 grid gap-2 lying:grid-cols-2"><SessionItems controller={c} onOpenArchive={onOpenArchive} onOpenKeeper={onOpenKeeper} onOpenTutorial={onOpenTutorial} onLeaveLesson={onLeaveLesson} onClose={onClose} /></div>
    </BottomSheet>
  );
}
