import { Check, RotateCw } from 'lucide-react';
import { memo, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { ActionLanternSvg, InvestigatorPawnSvg, RelicArtworkSvg, SanityOrbSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { INVESTIGATORS, LOCATIONS, RELICS, TOWNS } from '../engine/catalog';
import type { GameState, HandCard, InvestigatorId, InvestigatorState, RelicId, TownId } from '../engine/types';
import { BotBadge } from './BotBadge';
import { ClueCardView, RelicCardView } from './Cards';
import { RELIC_SHORT, SEAL_STRIP_ORDER, TOWN_ABBR, TOWN_SHORT, calledName, clueGroups, limitNote, limitTone, relicsIn, sealModifiers, sealReadiness, type LimitTone, type SealReadiness } from './teamInventory';

/** A card held up over the table to be read. */
const LIFTED: CSSProperties = { boxShadow: '0 14px 30px rgb(0 0 0 / .85)' };

export const sideRules = (inv: Pick<InvestigatorState, 'id' | 'isInsane'>) => INVESTIGATORS[inv.id][inv.isInsane ? 'insane' : 'sane'];

export function SanityRow({ sanity, max, size = 18 }: { sanity: number; max: number; size?: number }) {
  return <span className="flex gap-[3px]" role="img" aria-label={`Sanity ${sanity} of ${max}`}>{Array.from({ length: max }, (_, i) => <SanityOrbSvg key={i} filled={i < sanity} size={size} />)}</span>;
}

export function MindPill({ insane }: { insane: boolean }) {
  return <span className="rounded-[2px] px-1.5 text-[12px] font-semibold leading-[17px]" style={insane ? { background: '#4b2a7c', color: '#efdcff', boxShadow: 'inset 0 0 0 1px #a76bf2' } : { background: '#1f5a47', color: '#dcffef', boxShadow: 'inset 0 0 0 1px #54c8a0' }}>{insane ? 'Insane' : 'Sane'}</span>;
}

export function RoleSideCard({ id, insane, onFlip }: { id: InvestigatorId; insane: boolean; onFlip?: () => void }) {
  const def = INVESTIGATORS[id];
  const side = def[insane ? 'insane' : 'sane'];
  return (
    <div className="parchment rounded-[3px] p-2.5" style={insane ? { background: 'var(--grain), linear-gradient(170deg,#dccff0,#b49fd6)' } : undefined}>
      <div className="flex items-center justify-between gap-2">
        <span className="font-display text-[13.5px] font-bold leading-tight">{def.name}</span>
        {onFlip && <button type="button" onClick={onFlip} className="flex items-center gap-1 rounded-[2px] border border-[#241b13]/50 px-1.5 text-[12.5px] font-semibold hover:bg-white/40"><RotateCw size={12} />{insane ? 'Insane' : 'Sane'}</button>}
      </div>
      <div className="text-[12.5px] italic opacity-85">{side.maxActions} actions, hand limit {side.handLimit}</div>
      <ul className="mt-1 space-y-1 text-[13px] leading-[15.500px]">{side.rulesBullets.map((b) => <li key={b}>{b}</li>)}</ul>
    </div>
  );
}

export function HandCardView({ card, ...rest }: { card: HandCard; scale?: 'hand' | 'full'; selected?: boolean; onClick?: () => void; style?: React.CSSProperties }) {
  return card.kind === 'clue' ? <ClueCardView town={card.town} {...rest} /> : <RelicCardView relicId={card.relicId} {...rest} />;
}

/* --------------------------------- Party roster --------------------------------- */

export interface PartyRosterRailProps {
  /** The game as the table shows it, a beat behind the engine while events play. */
  readonly table: GameState;
  /** Whose turn it is. */
  readonly activeId: InvestigatorId;
  /** Who must decide next: the turn holder, unless a prompt falls to a teammate. */
  readonly actingId: InvestigatorId;
  /** Investigators an AI plays. */
  readonly bots: ReadonlySet<InvestigatorId>;
  readonly playableUids: ReadonlySet<string>;
  readonly onRelicClick: (actorId: InvestigatorId, cardUid: string) => void;
  /** Lays every hand face up, centred on one investigator when given. */
  readonly onOpenInventory: (focusId: InvestigatorId | null) => void;
  readonly onHoverTown: (town: TownId | null) => void;
}

/** A tooltip beside the rail. Fixed, so the scrolling roster never clips it. */
type RailTip = { readonly top: number; readonly right: number } & ({ readonly town: TownId; readonly uid?: undefined } | { readonly uid: string; readonly town?: undefined });

const RELIC_TIP_HEIGHT = 288;

const LIMIT_STYLE: Readonly<Record<LimitTone, CSSProperties>> = {
  clear: { color: '#e6d3a4' },
  near: { color: '#ffd27a', background: '#5a3c0c', boxShadow: 'inset 0 0 0 1px #d6912e' },
  full: { color: '#ffe0c2', background: '#84261c', boxShadow: 'inset 0 0 0 1px #ff9a52, 0 0 8px rgb(255 120 60 / .5)' },
};

/** Cards held against the limit, warming as the next draw or trade would force a discard. */
export function HandCount({ held, limit, className = '' }: { held: number; limit: number; className?: string }) {
  const tone = limitTone(held, limit);
  return <span data-limit={tone} className={`num flex-none whitespace-nowrap rounded-[2px] px-1 text-[12px] font-semibold leading-[16px] ${className}`} style={LIMIT_STYLE[tone]} title={limitNote(held, limit)}>{held}/{limit}</span>;
}

function EffectBadge({ relicId, text, slim }: { relicId: RelicId; text: string; slim: boolean }) {
  const title = `${RELICS[relicId].name}. ${RELICS[relicId].rulesText}`;
  if (slim) return <span className="parchment flex items-center gap-1 rounded-[2px] pl-1 pr-1.5 text-[12px] font-semibold leading-[20px]" title={title}><RelicArtworkSvg relicId={relicId} size={17} />{text}</span>;
  return (
    <div className="parchment flex min-w-0 items-center gap-2 rounded-[3px] px-2 py-1 short:gap-1.5 short:py-0" title={title}>
      <RelicArtworkSvg relicId={relicId} size={32} className="flex-none short:h-[24px] short:w-[24px]" />
      <div className="min-w-0 leading-tight"><div className="text-[13px] font-semibold">{RELICS[relicId].name}</div><div className="text-[12.5px] italic opacity-85 short:hidden">{text}</div></div>
    </div>
  );
}

const WardStar = ({ size = 10 }: { size?: number }) => <svg viewBox="-10 -10 20 20" width={size} height={size} className="flex-none" aria-hidden><path d="M0-9L2.600-2.800 9-2.800 3.900 1.300 5.800 8 0 4-5.800 8-3.900 1.300-9-2.800-2.600-2.800z" fill="currentColor" /></svg>;

/** One Gate as the party stands on it: matching Clues in every hand against the price of the seal. */
function SealPill({ seal, onEnter, onLeave, onOpen }: { seal: SealReadiness; onEnter: (el: HTMLElement) => void; onLeave: () => void; onOpen: () => void }) {
  const { town, status } = seal;
  const name = TOWNS[town].name;
  const price = `${seal.held}/${seal.needed}${seal.needsConnected ? '+1' : ''}`;
  const look: CSSProperties = status === 'open' ? { background: 'linear-gradient(180deg,#2f2a20,#1c1913)', color: '#f3e6c6', boxShadow: `inset 0 0 0 1px ${TOWNS[town].accentHex}` }
    : status === 'ready' ? { background: 'linear-gradient(180deg,#2c6b50,#173c2e)', color: '#fff3c9', boxShadow: 'inset 0 0 0 1.5px #ffe08a, 0 0 11px rgb(255 214 110 / .75)' }
      : status === 'warded' ? { background: 'linear-gradient(180deg,#3c5a33,#1f3422)', color: '#ffe9a8', boxShadow: 'inset 0 0 0 1px #d9b563' }
        : { background: 'linear-gradient(180deg,#1f4a3c,#122c24)', color: '#b9f0d8', boxShadow: 'inset 0 0 0 1px #3f9a79' };
  return (
    <button
      type="button" data-seal={town} data-seal-status={status} onClick={onOpen} onMouseEnter={(e) => onEnter(e.currentTarget)} onMouseLeave={onLeave} onFocus={(e) => onEnter(e.currentTarget)} onBlur={onLeave}
      aria-label={`${name} Gate. ${status === 'warded' ? 'Sealed and warded' : status === 'sealed' ? 'Sealed' : `${seal.held} of ${seal.needed} Clues${seal.needsConnected ? ', plus 1 from a connected town' : ''}${status === 'ready' ? ', ready to seal' : ''}`}`}
      className="flex min-w-0 flex-col items-center rounded-[3px] px-0.5 pb-[3px] pt-[2px] leading-none transition-[filter] hover:brightness-125 focus-visible:brightness-125" style={look}
    >
      <span className="flex items-center gap-[3px] text-[12.5px] font-semibold leading-[15px]"><TownEmblemSvg town={town} size={13} />{TOWN_SHORT[town]}</span>
      {status === 'warded' ? <span className="flex items-center gap-[3px] text-[12px] font-semibold leading-[14px]"><WardStar />Warded</span>
        : status === 'sealed' ? <span className="flex items-center gap-[2px] text-[12px] font-semibold leading-[14px]">Sealed<Check size={11} strokeWidth={3} /></span>
          : <span className="num flex items-center gap-[2px] text-[12px] font-semibold leading-[14px]">{price}{status === 'ready' && <Check size={11} strokeWidth={3.500} />}</span>}
    </button>
  );
}

/** Kept narrow, so the Eastport Gate it may be describing stays in view beside it. */
function SealTip({ seal, table }: { seal: SealReadiness; table: GameState }) {
  const town = TOWNS[seal.town];
  const party = table.investigators;
  const named = (id: InvestigatorId) => calledName(party.find((i) => i.id === id)!, party, INVESTIGATORS[id].name);
  const closed = seal.status === 'warded' || seal.status === 'sealed';
  return (
    <div className="parchment w-[204px] rounded-[3px] p-2.5 text-left" style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .75)' }}>
      <div className="flex items-center gap-2">
        <TownEmblemSvg town={seal.town} size={30} />
        <div className="min-w-0"><div className="font-display text-[15px] font-bold leading-tight">{town.name}</div><div className="text-[13px] italic leading-tight text-[#55432f]">Gate at {LOCATIONS[town.gateLocationId].name}</div></div>
      </div>
      <div className="rule-ink my-1.5" />
      <div className="text-[14.5px] font-semibold leading-snug">{seal.holders.length > 0 ? seal.holders.map((h, i) => <span key={h.id}>{i > 0 && ' · '}<span className="inline-block max-w-full">{named(h.id)}: {h.count}</span></span>) : 'No Clues held yet'}</div>
      {closed ? <div className="mt-1 text-[13.5px] leading-snug">{seal.status === 'warded' ? 'Sealed and warded. Nothing new may appear in this town.' : 'The Gate is sealed.'} Its Clues still pay bus fares.</div> : (
        <>
          <div className="mt-1 text-[13.5px] font-semibold leading-snug" style={{ color: seal.status === 'ready' ? '#1f5a47' : '#7a2c24' }}>
            {seal.status === 'open' ? `Gate open. ${seal.missing} more ${seal.missing === 1 ? 'Clue' : 'Clues'} needed.` : seal.soloId ? `Ready to seal. ${named(seal.soloId)} holds enough alone.` : 'Ready to seal, once one investigator holds them all.'}
          </div>
          {sealModifiers(table, seal.town).map((m) => <div key={m} className="mt-0.5 text-[13px] italic leading-snug">{m}.</div>)}
        </>
      )}
    </div>
  );
}

const ROW_WIDTH = 236;
const CHIP_GAP = 4;

/** Rows a run of chips wraps onto, from their approximate widths. */
function rowsOf(widths: readonly number[]): number {
  let rows = 1;
  let x = 0;
  for (const w of widths) {
    if (x > 0 && x + w > ROW_WIDTH) { rows += 1; x = 0; }
    x += w + CHIP_GAP;
  }
  return rows;
}

/** The whole hand at a glance: Clues by town, lit where they can change hands today, then Relics. */
function HandChips({ inv, crowded, litTown, playableUids, onRelicClick, onRelicTip }: {
  inv: InvestigatorState; crowded: boolean; litTown: TownId | null; playableUids: ReadonlySet<string>; onRelicClick: PartyRosterRailProps['onRelicClick']; onRelicTip: (uid: string | null, el?: HTMLElement) => void;
}) {
  const here = LOCATIONS[inv.locationId].town;
  const groups = clueGroups(inv.hand);
  const relics = relicsIn(inv.hand);
  if (inv.hand.length === 0) return <div className="text-[13px] italic leading-[19px] text-[#b8a67d]">Empty hand</div>;
  // Four investigators share a short rail, so Relic names give way to artwork when that saves a row.
  const clueWidths = groups.map((g) => 41 + TOWN_ABBR[g.town].length * 8);
  const named = !crowded || rowsOf([...clueWidths, ...relics.map((c) => 25 + RELIC_SHORT[c.relicId].length * 6)]) === rowsOf([...clueWidths, ...relics.map(() => 30)]);
  return (
    <div className="flex flex-wrap gap-[4px]" data-hand-chips>
      {groups.map(({ town, cards }) => {
        const match = town === here;
        const { name, accentHex } = TOWNS[town];
        const ring = match ? 'inset 0 0 0 1.5px #ffeeb4, 0 0 8px rgb(255 226 140 / .85)' : `inset 0 0 0 1px ${accentHex}`;
        return (
          <span
            key={town} data-clue-chip={town} data-tradeable={match || undefined}
            title={`${cards.length} ${name} ${cards.length === 1 ? 'Clue' : 'Clues'}. ${match ? `Matches ${name}, where ${INVESTIGATORS[inv.id].name} stands, so a teammate who meets them here can trade it.` : `Cannot be traded until they meet a teammate in ${name}.`}`}
            className="flex h-[19px] items-center gap-[3px] rounded-[3px] pl-[3px] pr-[5px] text-[12.5px] font-bold leading-none"
            style={{ background: match ? `linear-gradient(180deg, color-mix(in srgb, ${accentHex} 92%, #000), color-mix(in srgb, ${accentHex} 62%, #000))` : `color-mix(in srgb, ${accentHex} 42%, #14100a)`, color: '#fff6dd', textShadow: '0 1px 1px rgb(0 0 0 / .8)', boxShadow: litTown === town ? `${ring}, 0 0 0 2px #ffe08a` : ring }}
          >
            <TownEmblemSvg town={town} size={13} />{TOWN_ABBR[town]}<span className="num text-[11.5px] font-semibold">×{cards.length}</span>
          </span>
        );
      })}
      {relics.map((c) => {
        const ready = playableUids.has(c.uid);
        const { name } = RELICS[c.relicId];
        return (
          <button
            key={c.uid} type="button" data-relic-pill={c.relicId} data-playable={ready || undefined} aria-label={`${ready ? 'Play' : 'Read'} ${name}`}
            onClick={(e) => { e.stopPropagation(); onRelicTip(null); onRelicClick(inv.id, c.uid); }}
            onMouseEnter={(e) => onRelicTip(c.uid, e.currentTarget)} onMouseLeave={() => onRelicTip(null)} onFocus={(e) => onRelicTip(c.uid, e.currentTarget)} onBlur={() => onRelicTip(null)}
            className="flex h-[19px] items-center gap-[3px] rounded-full px-[6px] text-[12.5px] font-semibold leading-none transition-[filter] hover:brightness-125"
            style={ready ? { background: 'linear-gradient(180deg,#fdeebb,#dcb257 55%,#b0843a)', color: '#221706', boxShadow: 'inset 0 0 0 1px #6b4d17, 0 0 0 1px #ffe9a8, 0 0 10px rgb(255 205 100 / .9)' } : { background: 'linear-gradient(180deg,#5c471d,#35280f)', color: '#ffe3a0', boxShadow: 'inset 0 0 0 1px #b08a3f', ...(named ? {} : { background: 'linear-gradient(180deg,#fbeec5,#dcc48e)' }) }}
          >
            {named ? <><WardStar />{RELIC_SHORT[c.relicId]}</> : <RelicArtworkSvg relicId={c.relicId} size={18} />}
          </button>
        );
      })}
    </div>
  );
}

export const PartyRosterRail = memo(function PartyRosterRail({ table, activeId, actingId, bots, playableUids, onRelicClick, onOpenInventory, onHoverTown }: PartyRosterRailProps) {
  const { investigators, activeRelicEffects: effects } = table;
  const [tip, setTip] = useState<RailTip | null>(null);
  const actingCard = useRef<HTMLElement>(null);
  useEffect(() => { actingCard.current?.scrollIntoView({ block: 'nearest' }); }, [actingId]);
  const seals = SEAL_STRIP_ORDER.map((town) => sealReadiness(table, town));
  const litTown = tip?.town ?? null;
  // Four cards and the Relics at work share the rail, so on a short screen each card tightens.
  const full = investigators.length === 4;
  const beside = (el: HTMLElement) => ({ el: el.getBoundingClientRect(), right: window.innerWidth - el.closest('aside')!.getBoundingClientRect().left + 5 });
  const tipTown = (town: TownId | null, el?: HTMLElement) => {
    onHoverTown(town);
    if (town === null || !el) { setTip(null); return; }
    const at = beside(el);
    setTip({ town, top: at.el.top - 4, right: at.right });
  };
  const tipRelic = (uid: string | null, el?: HTMLElement) => {
    if (uid === null || !el) { setTip(null); return; }
    const at = beside(el);
    setTip({ uid, top: Math.max(8, Math.min(window.innerHeight - RELIC_TIP_HEIGHT - 12, at.el.top + at.el.height / 2 - RELIC_TIP_HEIGHT / 2)), right: at.right });
  };
  // Looked up afresh, so a Relic that leaves play takes its tooltip with it.
  const tipCard = tip?.uid === undefined ? undefined : investigators.flatMap((i) => relicsIn(i.hand)).find((c) => c.uid === tip.uid);
  const tipSeal = litTown && seals.find((s) => s.town === litTown);
  return (
    <aside className="iron flex h-full w-[276px] flex-none flex-col gap-2 p-2.5 short:gap-1.5 short:py-1.5" style={{ borderLeft: '3px solid #8d6d30' }} aria-label="Expedition party">
      <div className="flex flex-none items-center justify-between gap-1">
        <h2 className="brass-text whitespace-nowrap font-display text-[14px] font-bold tracking-[.03em]">The Expedition</h2>
        <button type="button" data-all-hands className="gilt-btn flex h-[25px] flex-none items-center gap-1.5 whitespace-nowrap px-2 text-[13.5px] font-bold short:h-[23px]" onClick={() => onOpenInventory(null)} title="Lay every hand face up (I)">All Hands<kbd className="num rounded-[2px] bg-[#241706] px-[5px] text-[11px] font-semibold leading-[15px] text-[#ffe08a]">I</kbd></button>
      </div>
      <div className="grid flex-none grid-cols-4 gap-[5px]" role="group" aria-label="Seal readiness, all hands together" data-seal-strip>
        {seals.map((s) => <SealPill key={s.town} seal={s} onEnter={(el) => tipTown(s.town, el)} onLeave={() => tipTown(null)} onOpen={() => { tipTown(null); onOpenInventory(null); }} />)}
      </div>
      <div className="scroll-brass -mx-1 flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto px-1 py-px short:gap-[5px]" data-roster-list>
        {investigators.map((inv) => {
          const def = INVESTIGATORS[inv.id];
          const loc = LOCATIONS[inv.locationId];
          const active = inv.id === actingId;
          const tag = actingId === activeId ? null : active ? 'Must choose' : inv.id === activeId ? 'Holds the turn' : null;
          const limit = sideRules(inv).handLimit;
          // The tightened card drops the row that carries the Insane mark, so the mark stands in for the spent Sanity.
          const tightInsane = full && !tag && inv.isInsane;
          const holds = litTown !== null && inv.hand.some((c) => c.kind === 'clue' && c.town === litTown);
          const ring = holds ? 'inset 0 0 0 1.5px #ffe08a, 0 0 13px rgb(255 214 110 / .6)' : active ? 'inset 0 0 0 1.5px #e2c176, 0 0 14px rgb(255 205 100 / .25)' : 'inset 0 0 0 1px #5d4b26';
          return (
            <section
              key={inv.id} ref={active ? actingCard : undefined} data-roster={inv.id} data-holds={holds || undefined} aria-current={active || undefined} onClick={() => onOpenInventory(inv.id)}
              className={`flex-none cursor-pointer rounded-[4px] p-2 transition-[filter,opacity,box-shadow] duration-200 hover:brightness-110 ${full ? 'short:px-2 short:py-[5px]' : ''}`}
              style={{ background: active ? 'linear-gradient(180deg,#4a3a1b,#261d0d)' : 'linear-gradient(180deg,#2d2920,#1b1813)', boxShadow: ring, opacity: litTown !== null && !holds ? 0.55 : 1 }}
            >
              {/* The click rises to the card, which opens the same view. */}
              <button type="button" className="flex w-full items-center gap-2 text-left" title={`${def.name}, ${inv.displayName}, at ${loc.name}. Open their hand.`}>
                {/* The crest sits on the portrait, which leaves a narrow rail its full width for the name. */}
                <span className="relative flex-none"><InvestigatorPawnSvg id={inv.id} isActive={active} isInsane={inv.isInsane} size={46} className={full ? 'short:h-[34px] short:w-[34px]' : undefined} />{bots.has(inv.id) && <BotBadge data-bot-badge={inv.id} className="absolute -bottom-1 left-1/2 -translate-x-1/2 !h-[15px] !text-[10.5px]" />}</span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-1"><span className={`truncate font-display text-[13px] font-semibold leading-[17px] tracking-[-.01em] text-[#f8e9c4] ${full ? 'short:text-[12px] short:tracking-[-.02em]' : ''}`}>{def.name}</span>{full && <HandCount held={inv.hand.length} limit={limit} className="hidden short:inline" />}</span>
                  <span className={`flex items-center justify-between gap-1 ${full && !tag ? 'short:hidden' : ''}`}><span className="truncate text-[13.5px] italic leading-[17px]" style={{ color: tag ? '#ffe08a' : '#cdb98c' }}>{tag ?? inv.displayName}</span><span className="flex flex-none items-center gap-1"><MindPill insane={inv.isInsane} /><HandCount held={inv.hand.length} limit={limit} className={full ? 'short:hidden' : ''} /></span></span>
                  <span className="mt-[3px] flex items-center justify-between gap-1.5 text-[13px] leading-[16px] short:mt-px"><span className="flex min-w-0 items-center gap-1"><TownEmblemSvg town={loc.town} size={15} /><span className="truncate">{loc.name}</span></span><span className={tightInsane ? 'short:hidden' : undefined}><SanityRow sanity={inv.sanity} max={inv.maxSanity} size={13} /></span>{tightInsane && <span className="hidden short:inline"><MindPill insane /></span>}</span>
                </span>
              </button>
              <div className={`mt-1.5 ${full ? 'short:mt-[3px]' : ''}`}><HandChips inv={inv} crowded={full} litTown={litTown} playableUids={playableUids} onRelicClick={onRelicClick} onRelicTip={tipRelic} /></div>
            </section>
          );
        })}
      </div>
      {(effects.strongboxImmunity || effects.nextGateSealCostReduction > 0 || effects.skipNextSummoningStep) && (
        <div className={`flex-none ${full ? 'flex flex-wrap gap-1' : 'space-y-1.5 short:space-y-[3px]'}`} data-relics-at-work>
          <h3 className={full ? 'sr-only' : 'font-display text-[12.500px] font-semibold text-[#e6d3a4] short:sr-only'}>Relics at work</h3>
          {effects.strongboxImmunity && <EffectBadge relicId="caulked_iron_box" slim={full} text={full ? 'No Sanity rolls' : 'No Sanity rolls for now'} />}
          {effects.nextGateSealCostReduction > 0 && <EffectBadge relicId="fresnel_lens" slim={full} text={full ? `Seal costs −${effects.nextGateSealCostReduction}` : `Next seal costs ${effects.nextGateSealCostReduction} fewer Clue`} />}
          {effects.skipNextSummoningStep && <EffectBadge relicId="granite_fetish" slim={full} text={full ? 'Summoning skipped' : 'Next Summoning is skipped'} />}
        </div>
      )}
      {tip && (tipSeal || tipCard) && (
        <div role="tooltip" data-rail-tip className="pointer-events-none fixed z-[60]" style={{ top: tip.top, right: tip.right }}>
          {tipSeal ? <SealTip seal={tipSeal} table={table} /> : tipCard && <RelicCardView relicId={tipCard.relicId} scale="full" style={LIFTED} />}
        </div>
      )}
    </aside>
  );
});

/* ------------------------------ Active brass ledger ------------------------------ */

export interface InvestigatorSheetProps {
  readonly investigator: InvestigatorState;
  readonly actionsRemaining: number;
  readonly selectedCardUids: readonly string[];
  readonly playableUids: ReadonlySet<string>;
  readonly onCardClick: (card: HandCard) => void;
  /** Stands in for the hand while an action waits for its target. */
  readonly tray?: ReactNode;
  /** Slot for the ActionDock command bar, or a watcher's lens in its place. */
  readonly dock: ReactNode;
  /** A watcher looks on. Relics can be read, and nothing can be spent. */
  readonly watching?: boolean;
}

export const InvestigatorSheet = memo(function InvestigatorSheet({ investigator: inv, actionsRemaining, selectedCardUids, playableUids, onCardClick, dock, tray, watching = false }: InvestigatorSheetProps) {
  const [preview, setPreview] = useState(false);
  const def = INVESTIGATORS[inv.id];
  const rules = sideRules(inv);
  const lanterns = Math.max(rules.maxActions, actionsRemaining);
  const over = inv.hand.length > rules.handLimit;
  const mid = (inv.hand.length - 1) / 2;
  return (
    /* One height in every phase: the board above takes what this leaves, so it must never change. */
    <section data-ledger className="iron relative z-30 flex h-[176px] w-full flex-none gap-3 px-3 py-2 short:h-[164px] short:py-1" aria-label={`${def.name}, ${watching ? 'as a spectator sees them' : 'active investigator'}`}>
      <div className="relative flex w-[330px] flex-none items-center gap-3 narrow:w-[284px] narrow:gap-1.5">
        <InvestigatorPawnSvg id={inv.id} isActive isInsane={inv.isInsane} size={96} style={{ margin: 10 }} />
        <div className="min-w-0 flex-1">
          <div className="whitespace-nowrap font-display text-[15.5px] narrow:whitespace-normal font-bold leading-tight tracking-[-0.015em] text-[#f8e9c4]">{def.name}</div>
          <div className="truncate text-[14px] italic text-[#cdb98c]">{inv.displayName}</div>
          <div className="mt-1.5 flex items-center gap-2"><SanityRow sanity={inv.sanity} max={inv.maxSanity} size={21} /></div>
          <div className="mt-1.5 flex items-center gap-0.5" role="img" aria-label={`${actionsRemaining} of ${lanterns} actions left`}>
            {Array.from({ length: lanterns }, (_, i) => <ActionLanternSvg key={i} lit={i < actionsRemaining} size={26} />)}
            <span className="num ml-1.5 whitespace-nowrap text-[13px] text-[#ffe08a]">{actionsRemaining}/{lanterns}</span>
          </div>
          <button type="button" className="brass-btn mt-1.5 flex items-center gap-1.5 px-2 py-[2px] text-[13px]" onClick={() => setPreview((v) => !v)} aria-expanded={preview}><RotateCw size={13} />{inv.isInsane ? 'Insane side' : 'Sane side'}</button>
        </div>
        {preview && (
          <div className="a-rise absolute bottom-full left-0 z-50 grid w-[560px] grid-cols-2 gap-2 rounded-[4px] p-2.5" style={{ background: '#1a1814', border: '2px solid #b08a3f', boxShadow: '0 12px 32px rgb(0 0 0 / .75)' }}>
            <RoleSideCard id={inv.id} insane={false} /><RoleSideCard id={inv.id} insane />
          </div>
        )}
      </div>
      <div className="flex min-w-0 flex-1 flex-col">
        {dock}
        {tray}
        {!tray && <div className="flex min-h-0 flex-1 items-end pb-[5px]">
          <div className="mb-2 mr-3 w-[74px] flex-none text-center leading-none"><div className="num text-[19px] font-semibold" style={{ color: over ? '#ff8d92' : '#f3e6c6' }}>{inv.hand.length}/{rules.handLimit}</div><div className="mt-1 text-[12.500px] text-[#cdb98c]">{over ? 'Discard to limit' : 'Cards held'}</div></div>
          {inv.hand.length === 0 && <p className="flex-1 self-center text-center text-[16px] italic text-[#cdb98c]">No cards in hand.</p>}
          <div className={`flex items-end justify-center ${inv.hand.length > 0 ? 'flex-1' : ''}`} style={{ gap: inv.hand.length > 7 ? 4 : 14 }}>
            {inv.hand.map((card, i) => (
              <div key={card.uid} className="has-pop relative">
                <HandCardView card={card} scale="hand" selected={selectedCardUids.includes(card.uid)} onClick={watching && card.kind === 'clue' ? undefined : () => onCardClick(card)} style={{ ...(playableUids.has(card.uid) ? { boxShadow: '0 0 0 2px #ffe08a, 0 0 14px rgb(255 205 100 / .75)' } : {}), transform: `rotate(${(i - mid) * 1.300}deg) translateY(${Math.abs(i - mid) * 1.600}px)` }} />
                {card.kind === 'relic' && (
                  <div className="popover bottom-[124px] left-1/2 -translate-x-1/2"><RelicCardView relicId={card.relicId} scale="full" style={LIFTED} /></div>
                )}
              </div>
            ))}
          </div>
        </div>}
      </div>
    </section>
  );
});
