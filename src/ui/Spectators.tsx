/**
 * Watching a table. How players learn that someone is watching, and what a watcher is given in place of
 * commands. Nothing here can act on the game, and with nobody watching none of it is drawn at all. The one
 * way out of the gallery is a seat left open, which a watcher may claim.
 */
import { Eye, Layers, LocateFixed, Megaphone, X } from 'lucide-react';
import { memo, useState, type CSSProperties } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import { INVESTIGATORS } from '../engine/catalog';
import type { InvestigatorId, InvestigatorState } from '../engine/types';
import type { SpectatorPeer } from '../net';

/** First name, with a title kept: Arthur, Dr. Clara. Two alike are told apart by their roles. */
export function shortName(inv: InvestigatorState, party: readonly InvestigatorState[]): string {
  const given = (i: InvestigatorState) => /^(?:Dr\.?\s+)?\S+/.exec(i.displayName.trim())?.[0] ?? i.displayName;
  return party.some((i) => i.id !== inv.id && given(i) === given(inv)) ? INVESTIGATORS[inv.id].name : given(inv);
}

const DOT = (connected: boolean): CSSProperties => ({ background: connected ? '#3f9a79' : '#a88a5a', boxShadow: '0 0 0 1px #241b13' });
const QUIET: CSSProperties = { background: 'linear-gradient(180deg,#4d4023,#2b2313)', color: '#ecd9a6', boxShadow: 'inset 0 0 0 1px #8d6d30' };

/** One parchment pill a name, wrapped onto as many rows as they need. */
export function WatcherPills({ spectators, localPlayerId }: { spectators: readonly SpectatorPeer[]; localPlayerId?: string }) {
  return (
    <ul className="flex flex-wrap gap-1" data-watcher-names>
      {spectators.map((s) => (
        <li key={s.playerId} data-watcher={s.playerId} title={s.connected ? `${s.name} is watching` : `${s.name} has lost the line`} className="flex h-[22px] max-w-full items-center gap-1.5 rounded-full pl-2 pr-2.5 text-[13px] font-semibold leading-none text-[#2b1d10]" style={{ background: 'linear-gradient(180deg,#f3ead6,#d9c79f)', boxShadow: 'inset 0 0 0 1px #8d6d30', opacity: s.connected ? 1 : 0.65 }}>
          <span className="h-[7px] w-[7px] flex-none rounded-full" style={DOT(s.connected)} role="img" aria-label={s.connected ? 'Connected' : 'Disconnected'} />
          <span className="truncate">{s.name}</span>{s.playerId === localPlayerId ? <i className="font-medium">you</i> : s.isHost && <i className="font-medium">host</i>}
        </li>
      ))}
    </ul>
  );
}

const watching = (n: number) => `${n} watching`;
const named = (spectators: readonly SpectatorPeer[]) => `${watching(spectators.length)}: ${spectators.map((s) => s.name).join(', ')}`;
const present = (spectators: readonly SpectatorPeer[]) => spectators.filter((s) => s.connected);

/** Takes the place of the subtitle under the game's name, so the crowded bar never grows. */
export const WatcherBadge = memo(function WatcherBadge({ spectators }: { spectators: readonly SpectatorPeer[] }) {
  const here = present(spectators);
  return (
    <div className="has-pop relative mt-[5px] w-fit">
      <button type="button" data-watchers={here.length} aria-label={named(here)} className="flex h-[19px] cursor-default items-center gap-1.5 whitespace-nowrap rounded-full px-2 text-[12.5px] font-semibold leading-none" style={QUIET}><Eye size={13} /><span><span className="num text-[12px]">{here.length}</span> watching</span></button>
      <div role="tooltip" className="popover left-0 top-[19px] w-[260px] pt-2" style={{ pointerEvents: 'auto' }}>
        <div className="parchment rounded-[3px] p-3 text-left" style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .7)' }}>
          <div className="font-display text-[14.5px] font-bold leading-tight">Watching this table</div><div className="rule-ink my-1.5" />
          <div className="scroll-brass max-h-[240px] overflow-y-auto"><WatcherPills spectators={here} /></div>
        </div>
      </div>
    </div>
  );
});

/** Stands where the crest was, on exactly its width. */
export function PhoneWatcherBadge({ spectators, landscape }: { spectators: readonly SpectatorPeer[]; landscape: boolean }) {
  const [open, setOpen] = useState(false);
  const here = present(spectators);
  return (
    <>
      <button type="button" data-watchers={here.length} aria-label={named(here)} aria-expanded={open} onClick={() => setOpen((v) => !v)} className={`-ml-2 -mr-1.5 flex w-[46px] flex-none items-center justify-center ${landscape ? '!min-h-0 h-[42px]' : 'h-[46px]'}`}>
        <span className="flex h-[30px] w-[38px] items-center justify-center gap-[3px] rounded-full text-[13px] font-semibold" style={QUIET}><Eye size={15} /><span className="num text-[12.5px]">{here.length}</span></span>
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} data-watchers-backdrop />
          <div role="dialog" aria-label="Watching this table" data-watcher-list className="parchment a-stage absolute left-2 top-full z-50 mt-1.5 w-[min(300px,calc(100vw-16px))] rounded-[5px] p-3" style={{ border: '2px solid #8d6d30', boxShadow: '0 12px 30px rgb(0 0 0 / .75)' }} onClick={() => setOpen(false)}>
            <h2 className="font-display text-[15px] font-bold leading-tight">Watching this table</h2><div className="rule-ink my-1.5" />
            <div className="max-h-[38dvh] overflow-y-auto overscroll-contain"><WatcherPills spectators={here} /></div>
          </div>
        </>
      )}
    </>
  );
}

/** For the session menu, where there is room to say it in full. */
export function WatcherNote({ spectators, localPlayerId }: { spectators: readonly SpectatorPeer[]; localPlayerId: string }) {
  const here = present(spectators);
  if (here.length === 0) return null;
  return (
    <section data-watcher-note aria-label="Spectators" className="my-2.5 rounded-[3px] px-2.5 py-2" style={{ background: 'rgb(0 0 0 / .28)', boxShadow: 'inset 0 0 0 1px rgb(184 147 71 / .55)' }}>
      <h3 className="mb-1.5 flex items-center gap-1.5 text-[14px] font-semibold text-[#ecd9a6]"><Eye size={15} />{watching(here.length)}</h3>
      <div className="scroll-brass max-h-[96px] overflow-y-auto short:max-h-[48px]"><WatcherPills spectators={here} localPlayerId={localPlayerId} /></div>
    </section>
  );
}

/* -------------------------------------- Lobby -------------------------------------- */

export const WATCH_NOTE = 'Anyone with the room link can watch live — even mid-game or when all 4 seats are full.';

export function SpectatorRoster({ spectators, localPlayerId }: { spectators: readonly SpectatorPeer[]; localPlayerId: string }) {
  if (spectators.length === 0) return null;
  return (
    <section data-spectators={spectators.length} aria-label="Spectators" className="mt-2.5 flex-none short:mt-2">
      <h3 className="mb-1 flex items-center gap-1.5 font-display text-[14px] font-bold text-[#f3dda0]"><Eye size={15} />Spectators ({spectators.length})</h3>
      <div className="scroll-brass max-h-[98px] overflow-y-auto pr-1 short:max-h-[48px] phone:max-h-[124px]"><WatcherPills spectators={spectators} localPlayerId={localPlayerId} /></div>
    </section>
  );
}

/** Moves one person between a seat and the gallery. */
export function RoleToggle({ isSpectator, seatsFull, onChange }: { isSpectator: boolean; seatsFull: boolean; onChange: (role: 'player' | 'spectator') => void }) {
  const barred = isSpectator && seatsFull;
  const part = (role: 'player' | 'spectator', label: string, on: boolean) => (
    <button type="button" role="radio" data-role={role} aria-checked={on} disabled={role === 'player' && barred} aria-describedby={role === 'player' && barred ? 'seats-full' : undefined} onClick={() => { if (!on) onChange(role); }} className={`brass-btn h-[32px] whitespace-nowrap px-2 text-[13.5px] font-semibold disabled:opacity-55 ${on ? 'is-on' : ''}`}>{label}</button>
  );
  return (
    <div className="mt-2.5 flex-none short:mt-2" data-role-toggle={isSpectator ? 'spectator' : 'player'}>
      <div className="grid grid-cols-[auto_1fr] gap-1.5" role="radiogroup" aria-label="Your part at this table">{part('player', 'Take a Seat', !isSpectator)}{part('spectator', 'Watch as Spectator', isSpectator)}</div>
      {barred && <p id="seats-full" className="mt-1 text-[13px] italic leading-[16px] text-[#dcc899]">All 4 seats are full. One opens when a player leaves.</p>}
    </div>
  );
}

/* ----------------------------------- At the table ----------------------------------- */

export interface WatchLens {
  readonly party: readonly InvestigatorState[];
  /** Whose turn it is. */
  readonly activeId: InvestigatorId;
  /** The investigator being looked in on, or null to follow the turn round the table. */
  readonly watched: InvestigatorId | null;
  readonly onWatch: (id: InvestigatorId | null) => void;
  /** Set while a seat stands open. The offer then takes the place of the hint about pings, which the stage above repeats. */
  readonly claims: SeatClaims | null;
}

/** Seats that wait for a player, and how to take one. */
export interface SeatClaims {
  readonly seats: readonly InvestigatorId[];
  readonly onClaim: (id: InvestigatorId) => void;
}

/**
 * The same offer laid over the chart, where there is no room for it among the controls. It lies on the board rather than
 * above it, and lets every touch beside its buttons through. Put aside, it returns when another seat opens.
 */
export function ClaimRibbon({ seats, onClaim }: SeatClaims) {
  const key = seats.join();
  const [aside, setAside] = useState<string | null>(null);
  if (seats.length === 0 || aside === key) return null;
  return (
    <section data-claim-ribbon aria-label="Open seats" className="iron a-stage pointer-events-auto flex max-w-full items-center gap-2 rounded-[5px] py-1.5 pl-1.5 pr-1 phone:gap-1 phone:py-1 phone:pl-1" style={{ boxShadow: 'inset 0 0 0 1.5px #d9b563, 0 6px 18px rgb(0 0 0 / .6)' }}>
      <div className="thumb-row min-w-0 gap-1.5">
        {seats.map((id) => <button key={id} type="button" data-claim-seat={id} onClick={() => onClaim(id)} className="gilt-btn flex h-[36px] flex-none items-center gap-1.5 whitespace-nowrap pl-1.5 pr-3.5 text-[14.5px] font-semibold phone:h-[46px] phone:text-[15px]"><InvestigatorPawnSvg id={id} size={30} />Claim {INVESTIGATORS[id].name}</button>)}
      </div>
      <button type="button" data-claim-aside onClick={() => setAside(key)} aria-label="Keep watching" title="Keep watching" className="flex h-[34px] w-[34px] flex-none items-center justify-center rounded text-[#dcc899] hover:bg-white/15 phone:h-11 phone:w-11"><X size={17} /></button>
    </section>
  );
}

const TurnTag = () => <span className="flex-none rounded-[2px] bg-[#d9b563] px-1 text-[11.5px] font-bold leading-[15px] text-[#221706]">Turn</span>;

/** Fills the desktop's command row, at its height, for someone with no commands to give. */
export function SpectatorLens({ lens: { party, activeId, watched, onWatch, claims }, onAllHands, onDeckLedger }: { lens: WatchLens; onAllHands: () => void; onDeckLedger: () => void }) {
  const shown = watched ?? activeId;
  // With most of the table away, a laptop's row gives up its portraits before its names.
  const crowded = claims !== null && claims.seats.length > 2 ? 'narrow:hidden' : '';
  const tool = 'brass-btn flex h-[34px] flex-none items-center gap-1.5 whitespace-nowrap px-2.5 text-[13.5px] font-semibold narrow:px-2';
  return (
    <div className="flex h-[42px] w-full flex-none items-center gap-2 narrow:gap-1.5" role="toolbar" aria-label="Spectator lens" data-spectator-lens={shown}>
      <div className="flex min-w-0 flex-1 items-center gap-1.5 narrow:gap-1" role="radiogroup" aria-label="Look in on">
        {party.map((inv) => (
          <button key={inv.id} type="button" role="radio" data-watch={inv.id} aria-checked={inv.id === shown} title={`${INVESTIGATORS[inv.id].name}, ${inv.displayName}`} onClick={() => onWatch(inv.id)} className={`brass-btn ${inv.id === shown ? 'is-on' : ''} flex h-[36px] min-w-0 items-center gap-1.5 whitespace-nowrap rounded-full pl-1 pr-3 text-[14px] font-semibold narrow:gap-1 narrow:pr-2 narrow:text-[13.5px]`}>
            <InvestigatorPawnSvg id={inv.id} isInsane={inv.isInsane} size={28} /><span className="truncate">{shortName(inv, party)}</span>{inv.id === activeId && <span className={`flex flex-none ${crowded}`}><TurnTag /></span>}
          </button>
        ))}
        <button type="button" data-follow-turn aria-pressed={watched === null} onClick={() => onWatch(watched === null ? activeId : null)} title="Always show whoever holds the turn" className={`${tool} ${watched === null ? 'is-on' : ''}`}><LocateFixed size={15} />Follow<span className="narrow:hidden"> Turn</span></button>
      </div>
      {claims ? claims.seats.map((id) => <button key={id} type="button" data-claim-seat={id} onClick={() => claims.onClaim(id)} aria-label={`Claim ${INVESTIGATORS[id].name}`} title={`Take the open seat of the ${INVESTIGATORS[id].name}`} className="gilt-btn flex h-[38px] flex-none items-center gap-1.5 whitespace-nowrap pl-1.5 pr-3 text-[14.5px] font-semibold narrow:pl-2.5 narrow:pr-2.5"><InvestigatorPawnSvg id={id} size={28} className={crowded} />Claim {claims.seats.length === 1 ? INVESTIGATORS[id].name : shortName(party.find((i) => i.id === id)!, party)}</button>)
        : <span className="flex flex-none items-center gap-1.5 whitespace-nowrap text-[13.5px] italic text-[#dcc899]"><Megaphone size={14} />Right-click map to Ping</span>}
      <button type="button" onClick={onAllHands} title="Lay every hand face up (I)" className={`${tool} ${claims && claims.seats.length > 1 ? 'narrow:hidden' : ''}`}>All Hands<kbd className="num rounded-[2px] bg-[#14110b] px-[5px] text-[11px] font-semibold leading-[15px] text-[#ffe08a]">I</kbd></button>
      <button type="button" data-open-ledger onClick={onDeckLedger} className={tool}><Layers size={15} />Deck Ledger</button>
    </div>
  );
}

/** The same for a thumb: whoever holds the turn first, then the rest of the party. */
export function WatchPills({ lens: { party, activeId, watched, onWatch, claims }, landscape }: { lens: WatchLens; landscape: boolean }) {
  const active = party.find((i) => i.id === activeId)!;
  const shown = watched ?? activeId;
  const pill = (inv: InvestigatorState, holdsTurn: boolean) => (
    <button key={inv.id} type="button" role="radio" data-watch={inv.id} aria-checked={inv.id === shown} aria-label={`${holdsTurn ? 'Follow the turn, now ' : ''}${inv.displayName}, ${INVESTIGATORS[inv.id].name}`} onClick={() => onWatch(holdsTurn ? null : inv.id)} className={`brass-btn ${inv.id === shown ? 'is-on' : ''} flex h-[48px] min-w-0 flex-none items-center gap-1.5 rounded-full pl-1.5 pr-3.5 text-left text-[14.5px] font-semibold leading-[16px]`}>
      <InvestigatorPawnSvg id={inv.id} isInsane={inv.isInsane} size={34} /><span className="min-w-0">{holdsTurn && <span className="block text-[12px] font-bold leading-[13px] opacity-80">Active</span>}<span className="block max-w-[112px] truncate">{shortName(inv, party)}</span></span>
    </button>
  );
  const pills = <>{pill(active, true)}{party.filter((i) => i.id !== activeId).map((i) => pill(i, false))}</>;
  if (!landscape) return <div className="thumb-row thumb-fade min-w-0 flex-1 items-center gap-1.5 pr-5" role="radiogroup" aria-label="Look in on" data-spectator-lens={shown}>{pills}</div>;
  return (
    <div className="flex min-h-0 flex-1 flex-col justify-center gap-2.5" data-spectator-lens={shown}>
      <div className="grid grid-cols-2 gap-1.5" role="radiogroup" aria-label="Look in on">{pills}</div>
      {claims ? <div className="scroll-brass grid min-h-0 gap-1.5 overflow-y-auto">{claims.seats.map((id) => <button key={id} type="button" data-claim-seat={id} onClick={() => claims.onClaim(id)} className="gilt-btn flex h-[46px] items-center justify-center gap-1.5 text-[15px] font-semibold"><InvestigatorPawnSvg id={id} size={30} />Claim {INVESTIGATORS[id].name}</button>)}</div>
        : <p className="flex items-center justify-center gap-1.5 text-[13.5px] italic leading-[16px] text-[#dcc899]"><Megaphone size={14} />Long-press the map to Ping</p>}
    </div>
  );
}
