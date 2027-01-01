import { Check, HandHelping, RotateCw, Sparkles } from 'lucide-react';
import { useMemo, useState } from 'react';
import { BusStopBadgeSvg, GateSigilSvg, InvestigatorPawnSvg, RelicArtworkSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { computeShortestDistance } from '../engine/board';
import { INVESTIGATORS, LOCATIONS, RELICS, TOWNS } from '../engine/catalog';
import type { GameState, InvestigatorId, InvestigatorState, LegalAction, RelicCard, TownId } from '../engine/types';
import { tradeInvolves, tradesOf } from './ActionModals';
import { ClueCardView, RelicPills } from './Cards';
import { Dialog } from './Dialog';
import { HandCount, MindPill, RoleSideCard, SanityRow, sideRules } from './InvestigatorSheet';
import { usePhoneLayout } from './mobileViewport';
import { SEAL_STRIP_ORDER, clueGroups, relicsIn, sealModifiers, sealReadiness, type ClueGroup, type SealReadiness } from './teamInventory';

export interface TeamInventoryModalProps {
  /** The game as the table shows it. */
  readonly table: GameState;
  /** Whose turn it is. Distances and trades are measured from them. */
  readonly activeId: InvestigatorId;
  readonly legal: readonly LegalAction[];
  readonly playableUids: ReadonlySet<string>;
  /** The investigator this was opened for, if any. */
  readonly focusId: InvestigatorId | null;
  readonly onTrade: (mateId: InvestigatorId) => void;
  readonly onPlayRelic: (actorId: InvestigatorId, cardUid: string) => void;
  readonly onClose: () => void;
}

const WIDTH: Readonly<Record<number, number>> = { 2: 900, 3: 1140, 4: 1400 };

/* ---------------------------------- Planning strip ---------------------------------- */

function SealTile({ seal }: { seal: SealReadiness }) {
  const { name, accentHex } = TOWNS[seal.town];
  const closed = seal.status === 'sealed' || seal.status === 'warded';
  const word = seal.status === 'warded' ? 'Warded' : seal.status === 'sealed' ? 'Sealed' : seal.status === 'ready' ? 'Ready to Seal' : `Need ${seal.missing} more`;
  const pill = seal.status === 'ready' ? { background: '#1f5a47', color: '#fff3c9', boxShadow: '0 0 0 1.5px #d9a441' } : closed ? { background: '#2f5d4c', color: '#dcffef' } : { background: '#3b2412', color: '#ffe08a' };
  return (
    <div data-plan={seal.town} className="flex min-w-0 items-center gap-2 rounded-[3px] px-2 py-1" style={{ background: seal.status === 'ready' ? 'rgb(255 236 170 / .75)' : closed ? 'rgb(60 120 95 / .2)' : 'rgb(255 250 235 / .42)', boxShadow: seal.status === 'ready' ? 'inset 0 0 0 2px #1f6a55, 0 0 12px rgb(217 164 65 / .7)' : `inset 0 0 0 1.5px ${closed ? '#2f5d4c' : accentHex}` }}>
      <TownEmblemSvg town={seal.town} size={34} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-1"><span className="truncate font-display text-[14px] font-bold leading-[17px]">{name}</span><span className="num flex-none text-[13px] font-semibold">{closed ? `${seal.held} held` : `${seal.held}/${seal.needed}${seal.needsConnected ? ' +1' : ''}`}</span></div>
        <div className="mt-[3px] flex items-center justify-between gap-1">
          <span className="flex items-center gap-[3px] phone:hidden" aria-hidden>
            {!closed && Array.from({ length: seal.needed }, (_, i) => <span key={i} className="h-[12px] w-[9px] rounded-[1.5px]" style={i < seal.held ? { background: accentHex, boxShadow: 'inset 0 0 0 1px #241b13' } : { boxShadow: 'inset 0 0 0 1px rgb(36 27 19 / .55)' }} />)}
          </span>
          <span className="flex flex-none items-center gap-[3px] whitespace-nowrap rounded-[2px] px-1.5 text-[12.5px] font-semibold leading-[17px]" style={pill}>{seal.status !== 'open' && <Check size={12} strokeWidth={3} />}{word}</span>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------- Cards ------------------------------------- */

const CARD_WIDTH = 104;
const FAN_STEP = 16;

/** Clues of one town, fanned like a held hand with the top card in full view. */
function ClueFan({ group, tradeable }: { group: ClueGroup; tradeable: boolean }) {
  const { town, cards } = group;
  return (
    <figure data-clue-fan={town} data-tradeable={tradeable || undefined} className="flex flex-col items-center">
      <div className="flex">
        {cards.map((c, i) => <div key={c.uid} style={{ marginLeft: i === 0 ? 0 : FAN_STEP - CARD_WIDTH }}><ClueCardView town={town} scale="hand" style={tradeable ? { boxShadow: '0 0 0 2px #ffeeb4, 0 0 14px rgb(255 220 120 / .85)' } : { boxShadow: '-2px 2px 7px rgb(0 0 0 / .6)' }} /></div>)}
      </div>
      <figcaption className="mt-1 flex items-center gap-1.5 whitespace-nowrap text-[12.5px] leading-[17px] text-[#f3e6c6]">
        <span className="num font-semibold">×{cards.length}</span>
        {tradeable && <span className="rounded-[2px] px-1.5 font-semibold" style={{ background: 'linear-gradient(180deg,#fdeebb,#dcb257)', color: '#221706' }}>Tradeable here</span>}
      </figcaption>
    </figure>
  );
}

function RelicRow({ card, onPlay }: { card: RelicCard; onPlay: (() => void) | null }) {
  const relic = RELICS[card.relicId];
  return (
    <article data-inventory-relic={card.relicId} className="parchment w-full rounded-[4px] px-2.5 py-2" style={{ boxShadow: onPlay ? 'inset 0 0 0 2px #8d6d30, 0 0 0 2px #ffe08a, 0 0 14px rgb(255 205 100 / .75)' : 'inset 0 0 0 1.5px #5c3b14, inset 0 0 0 3px #d9b563, 0 3px 8px rgb(0 0 0 / .5)' }}>
      <div className="flex items-center gap-2">
        <RelicArtworkSvg relicId={card.relicId} size={42} />
        <div className="min-w-0"><h4 className="font-display text-[13.5px] font-bold leading-[16px]">{relic.name}</h4><div className="mt-1 inline-flex"><RelicPills relicId={card.relicId} /></div></div>
      </div>
      <p className="mt-1 text-[13.5px] font-medium leading-[15.500px]">{relic.rulesText}</p>
      {onPlay && <button type="button" data-play-relic={card.relicId} onClick={onPlay} className="gilt-btn mt-1.5 flex h-[28px] w-full items-center justify-center gap-1.5 font-display text-[13.5px] font-bold"><Sparkles size={14} />Play Relic</button>}
    </article>
  );
}

/* ------------------------------------ Columns ------------------------------------ */

export function Whereabouts({ inv, active, table, onTrade }: { inv: InvestigatorState; active: InvestigatorState; table: GameState; onTrade: (() => void) | null }) {
  const loc = LOCATIONS[inv.locationId];
  const town = TOWNS[loc.town].name;
  const box = 'flex min-h-[40px] items-center gap-1.5 rounded-[3px] px-2 py-1 text-[13px] leading-[15.500px]';
  if (inv.id === active.id) return <div data-whereabouts="active" className={`${box} font-semibold`} style={{ background: 'linear-gradient(180deg,#f6e0a0,#c79a44)', color: '#221706' }}><TownEmblemSvg town={loc.town} size={20} /><span>Active turn · at {loc.name} ({town})</span></div>;
  if (inv.locationId === active.locationId) {
    return (
      <div data-whereabouts="together" className={`${box} justify-between font-semibold`} style={{ background: 'linear-gradient(180deg,#2c6b50,#173c2e)', color: '#fff3c9', boxShadow: 'inset 0 0 0 1.5px #d9b563, 0 0 11px rgb(84 200 160 / .5)' }}>
        <span>Same location — can Share {town} Clues &amp; Relics</span>
        {onTrade && <button type="button" data-trade-now={inv.id} onClick={onTrade} className="gilt-btn flex h-[30px] flex-none items-center gap-1 whitespace-nowrap px-2 font-display text-[12.5px] font-bold"><HandHelping size={14} />Trade Now</button>}
      </div>
    );
  }
  const roads = computeShortestDistance(active.locationId, inv.locationId);
  const openGate = loc.isGate && !table.gates[loc.town].sealed;
  return (
    <div data-whereabouts="apart" data-roads={roads} className={`${box} justify-between`} style={{ background: '#1b1813', color: '#eadfc8', boxShadow: `inset 0 0 0 1px ${TOWNS[loc.town].accentHex}` }}>
      <span>In {town} ({loc.name}) · <span className="whitespace-nowrap font-semibold text-[#ffe08a]">{roads} {roads === 1 ? 'road' : 'roads'} away</span></span>
      {(loc.isBusStop || openGate) && (
        <span className="flex flex-none items-center gap-1" title={[loc.isBusStop && 'On a Bus Stop', openGate && 'On an open Gate'].filter(Boolean).join('. ')}>
          {loc.isBusStop && <BusStopBadgeSvg size={21} title="On a Bus Stop" />}
          {openGate && <GateSigilSvg status="open" size={25} title="On an open Gate" />}
        </span>
      )}
    </div>
  );
}

function HandColumn({ inv, active, table, focused, playableUids, onTrade, onPlayRelic }: {
  inv: InvestigatorState; active: InvestigatorState; table: GameState; focused: boolean; playableUids: ReadonlySet<string>; onTrade: (() => void) | null; onPlayRelic: TeamInventoryModalProps['onPlayRelic'];
}) {
  const [side, setSide] = useState<'sane' | 'insane' | null>(null);
  const here: TownId = LOCATIONS[inv.locationId].town;
  const isActive = inv.id === active.id;
  const groups = clueGroups(inv.hand);
  const relics = relicsIn(inv.hand);
  return (
    <section
      data-hand-column={inv.id} data-focused={focused || undefined} aria-label={`${INVESTIGATORS[inv.id].name}, ${inv.displayName}`} className="iron flex min-h-0 min-w-0 flex-col gap-1.5 rounded-[4px] p-2 text-[#eadfc8]"
      style={{ boxShadow: focused ? '0 0 0 3px #d9a441, 0 0 24px 4px rgb(217 152 50 / .8)' : isActive ? 'inset 0 0 0 1.5px #e2c176' : 'inset 0 0 0 1px #6b5122' }}
    >
      <header className="flex flex-none items-center gap-2">
        <InvestigatorPawnSvg id={inv.id} isActive={isActive} isInsane={inv.isInsane} size={46} style={{ margin: 3 }} />
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-1"><h3 className="truncate font-display text-[14px] font-bold leading-[18px] text-[#f8e9c4]">{INVESTIGATORS[inv.id].name}</h3><HandCount held={inv.hand.length} limit={sideRules(inv).handLimit} /></div>
          <div className="truncate text-[13.5px] italic leading-[16px] text-[#cdb98c]">{inv.displayName}</div>
          <div className="mt-[3px] flex items-center justify-between gap-1">
            <span className="flex items-center gap-1">
              <MindPill insane={inv.isInsane} />
              <button type="button" data-flip={inv.id} aria-expanded={side !== null} onClick={() => setSide((s) => (s ? null : inv.isInsane ? 'insane' : 'sane'))} title="Read this role, and flip it to preview the other side" className="brass-btn flex h-[19px] items-center gap-1 px-1.5 text-[12px] font-semibold leading-none"><RotateCw size={11} />Role</button>
            </span>
            <SanityRow sanity={inv.sanity} max={inv.maxSanity} size={15} />
          </div>
        </div>
      </header>
      <div className="flex-none"><Whereabouts inv={inv} active={active} table={table} onTrade={onTrade} /></div>
      <div className="card-tray scroll-brass min-h-[120px] flex-1 phone:min-h-0 space-y-2.5 overflow-y-auto overflow-x-hidden rounded-[3px] px-2 pb-2 pt-3">
        {side && <RoleSideCard id={inv.id} insane={side === 'insane'} onFlip={() => setSide(side === 'insane' ? 'sane' : 'insane')} />}
        {inv.hand.length === 0 && <p className="py-6 text-center text-[15px] italic text-[#cdb98c]">Empty hand</p>}
        {groups.length > 0 && <div className="flex flex-wrap justify-center gap-x-2.5 gap-y-1.5">{groups.map((g) => <ClueFan key={g.town} group={g} tradeable={g.town === here} />)}</div>}
        {relics.map((c) => <RelicRow key={c.uid} card={c} onPlay={playableUids.has(c.uid) ? () => onPlayRelic(inv.id, c.uid) : null} />)}
      </div>
    </section>
  );
}

/** Every hand face up, side by side, with what the party can seal and who can reach whom. */
export function TeamInventoryModal({ table, activeId, legal, playableUids, focusId, onTrade, onPlayRelic, onClose }: TeamInventoryModalProps) {
  const party = table.investigators;
  const active = party.find((i) => i.id === activeId)!;
  const trades = useMemo(() => tradesOf(table, legal), [table, legal]);
  const modifiers = sealModifiers(table);
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  return (
    <Dialog
      title="All Hands" dense width={WIDTH[party.length]} onClose={onClose}
      note={<span className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[14.5px] leading-[19px]"><span className="italic">{modifiers.length > 0 ? 'One investigator must hold every Clue a seal costs.' : 'A seal costs 5 matching Clues, all from one hand.'}</span>{modifiers.map((m) => <span key={m} className="rounded-[2px] border border-[#8d6d30] bg-white/35 px-1.5 text-[13px] font-semibold leading-[18px]">{m}</span>)}</span>}
    >
      <div className="grid flex-none grid-cols-4 gap-2 phone:grid-cols-2 phone:gap-1.5 lying:grid-cols-4" role="group" aria-label="Team Clues by town">{SEAL_STRIP_ORDER.map((t) => <SealTile key={t} seal={sealReadiness(table, t)} />)}</div>
      <div className="mt-2.5 grid min-h-0 flex-1 gap-2.5 short:mt-2 short:gap-2" style={isPhone ? { gridTemplateColumns: `repeat(${isLandscapePhone ? 2 : 1}, minmax(0, 1fr))` } : { gridTemplateColumns: `repeat(${party.length}, minmax(0, 1fr))`, gridTemplateRows: 'minmax(0, 1fr)' }}>
        {party.map((inv) => (
          <HandColumn
            key={inv.id} inv={inv} active={active} table={table} focused={inv.id === focusId} playableUids={playableUids} onPlayRelic={onPlayRelic}
            onTrade={inv.id !== activeId && inv.locationId === active.locationId && trades.some((t) => tradeInvolves(t, inv.id)) ? () => onTrade(inv.id) : null}
          />
        ))}
      </div>
    </Dialog>
  );
}
