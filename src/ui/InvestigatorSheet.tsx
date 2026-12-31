import { RotateCw } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ActionLanternSvg, InvestigatorPawnSvg, RelicArtworkSvg, SanityOrbSvg, TOWN_SECONDARY, TownEmblemSvg } from '../assets/svgArtwork';
import { INVESTIGATORS, LOCATIONS, RELICS, TOWNS } from '../engine/catalog';
import type { ActiveRelicEffects, HandCard, InvestigatorId, InvestigatorState, RelicId } from '../engine/types';
import { ClueCardView, RelicCardView } from './Cards';

export const sideRules = (inv: Pick<InvestigatorState, 'id' | 'isInsane'>) => INVESTIGATORS[inv.id][inv.isInsane ? 'insane' : 'sane'];

export function SanityRow({ sanity, max, size = 18 }: { sanity: number; max: number; size?: number }) {
  return <span className="flex gap-[3px]" role="img" aria-label={`Sanity ${sanity} of ${max}`}>{Array.from({ length: max }, (_, i) => <SanityOrbSvg key={i} filled={i < sanity} size={size} />)}</span>;
}

function MindPill({ insane }: { insane: boolean }) {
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
  readonly investigators: readonly InvestigatorState[];
  /** Whose turn it is. */
  readonly activeId: InvestigatorId;
  /** Who must decide next: the turn holder, unless a prompt falls to a teammate. */
  readonly actingId: InvestigatorId;
  readonly relicEffects: ActiveRelicEffects;
  readonly inspectedId: InvestigatorId | null;
  readonly onInspect: (id: InvestigatorId | null) => void;
  readonly playableUids: ReadonlySet<string>;
  readonly onRelicClick: (actorId: InvestigatorId, cardUid: string) => void;
}

function EffectBadge({ relicId, text }: { relicId: RelicId; text: string }) {
  return (
    <div className="parchment flex min-w-0 items-center gap-2 rounded-[3px] px-2 py-1 short:gap-1.5 short:py-0" title={`${RELICS[relicId].name}. ${RELICS[relicId].rulesText}`}>
      <RelicArtworkSvg relicId={relicId} size={32} className="flex-none short:h-[24px] short:w-[24px]" />
      <div className="min-w-0 leading-tight"><div className="text-[13px] font-semibold">{RELICS[relicId].name}</div><div className="text-[12.5px] italic opacity-85 short:hidden">{text}</div></div>
    </div>
  );
}

export function PartyRosterRail({ investigators, activeId, actingId, relicEffects, inspectedId, onInspect, playableUids, onRelicClick }: PartyRosterRailProps) {
  const [flipped, setFlipped] = useState(false);
  const actingCard = useRef<HTMLElement>(null);
  useEffect(() => { actingCard.current?.scrollIntoView({ block: 'nearest' }); }, [actingId]);
  // Four cards and the Relics at work share the rail, so on a short screen each card tightens.
  const full = investigators.length === 4;
  return (
    <aside className="iron flex h-full w-[276px] flex-none flex-col gap-2 p-2.5 short:gap-1.5 short:py-2" style={{ borderLeft: '3px solid #8d6d30' }} aria-label="Expedition party">
      <h2 className="brass-text text-center font-display text-[15px] font-bold tracking-[.08em]">The Expedition</h2>
      <div className="scroll-brass flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto pr-0.5 short:gap-1.5" data-roster-list>
        {investigators.map((inv) => {
          const def = INVESTIGATORS[inv.id];
          const loc = LOCATIONS[inv.locationId];
          const active = inv.id === actingId;
          const tag = actingId === activeId ? null : active ? 'Must choose' : inv.id === activeId ? 'Holds the turn' : null;
          const open = inspectedId === inv.id;
          return (
            <section key={inv.id} ref={active ? actingCard : undefined} data-roster={inv.id} aria-current={active || undefined} className="flex-none rounded-[4px]" style={{ background: active ? 'linear-gradient(180deg,#4a3a1b,#261d0d)' : 'linear-gradient(180deg,#2d2920,#1b1813)', boxShadow: active ? 'inset 0 0 0 1.5px #e2c176, 0 0 14px rgb(255 205 100 / .25)' : 'inset 0 0 0 1px #5d4b26' }}>
              <button type="button" className={`flex w-full items-start gap-2 p-2 text-left ${full ? 'short:items-center short:py-1' : ''}`} aria-expanded={open} onClick={() => { setFlipped(false); onInspect(open ? null : inv.id); }}>
                <InvestigatorPawnSvg id={inv.id} isActive={active} isInsane={inv.isInsane} size={46} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-display text-[13.5px] font-semibold leading-[17px] text-[#f8e9c4]">{def.name}</span>
                  <span className="flex items-center justify-between gap-1"><span className="truncate text-[13.5px] italic leading-[17px]" style={{ color: tag ? '#ffe08a' : '#cdb98c' }}>{tag ?? inv.displayName}</span><MindPill insane={inv.isInsane} /></span>
                  <span className={`mt-1 flex items-center gap-1 text-[13px] leading-none ${full ? 'short:mt-0' : ''}`}><TownEmblemSvg town={loc.town} size={17} /><span className="truncate">{loc.name}</span></span>
                  <span className={`mt-1.5 flex items-center justify-between ${full ? 'short:mt-px' : ''}`}><SanityRow sanity={inv.sanity} max={inv.maxSanity} size={16} /><span className="num text-[12px] text-[#e6d3a4]" title="Cards in hand">{inv.hand.length}/{sideRules(inv).handLimit} cards</span></span>
                </span>
              </button>
              {open && (
                <div className="a-rise space-y-2 px-2 pb-2">
                  <div className="flex flex-wrap gap-1">
                    {inv.hand.map((c) => {
                      const chip = 'parchment flex items-center gap-1 rounded-[2px] py-[2px] pl-1 pr-1.5 text-[12.500px] font-semibold';
                      if (c.kind === 'clue') return <span key={c.uid} className={chip} style={{ boxShadow: `inset 0 0 0 1.500px ${TOWN_SECONDARY[c.town]}` }}><TownEmblemSvg town={c.town} size={16} />{TOWNS[c.town].name}</span>;
                      const ready = playableUids.has(c.uid);
                      return <button key={c.uid} type="button" onClick={() => onRelicClick(inv.id, c.uid)} title={`${ready ? 'Play' : 'Read'} ${RELICS[c.relicId].name}`} className={`${chip} hover:brightness-110`} style={{ boxShadow: ready ? 'inset 0 0 0 1.5px #8d6d30, 0 0 0 1.5px #ffe08a, 0 0 9px rgb(255 205 100 / .7)' : 'inset 0 0 0 1.5px #8d6d30' }}><RelicArtworkSvg relicId={c.relicId} size={18} />{RELICS[c.relicId].name}</button>;
                    })}
                    {inv.hand.length === 0 && <span className="text-[13px] italic text-[#cdb98c]">No cards in hand.</span>}
                  </div>
                  <RoleSideCard id={inv.id} insane={flipped ? !inv.isInsane : inv.isInsane} onFlip={() => setFlipped((v) => !v)} />
                </div>
              )}
            </section>
          );
        })}
      </div>
      {(relicEffects.strongboxImmunity || relicEffects.nextGateSealCostReduction > 0 || relicEffects.skipNextSummoningStep) && (
        <div className="flex-none space-y-1.5 short:space-y-[3px]">
          <h3 className="font-display text-[12.500px] font-semibold text-[#e6d3a4] short:sr-only">Relics at work</h3>
          {relicEffects.strongboxImmunity && <EffectBadge relicId="caulked_iron_box" text="No Sanity rolls for now" />}
          {relicEffects.nextGateSealCostReduction > 0 && <EffectBadge relicId="fresnel_lens" text={`Next seal costs ${relicEffects.nextGateSealCostReduction} fewer Clue`} />}
          {relicEffects.skipNextSummoningStep && <EffectBadge relicId="granite_fetish" text="Next Summoning is skipped" />}
        </div>
      )}
    </aside>
  );
}

/* ------------------------------ Active brass ledger ------------------------------ */

export interface InvestigatorSheetProps {
  readonly investigator: InvestigatorState;
  readonly actionsRemaining: number;
  readonly selectedCardUids: readonly string[];
  readonly playableUids: ReadonlySet<string>;
  readonly onCardClick: (card: HandCard) => void;
  /** Stands in for the hand while an action waits for its target. */
  readonly tray?: ReactNode;
  /** Slot for the ActionDock command bar. */
  readonly dock: ReactNode;
  /** Shortened while the Event Theater holds the stage. */
  readonly compact?: boolean;
}

export function InvestigatorSheet({ investigator: inv, actionsRemaining, selectedCardUids, playableUids, onCardClick, dock, tray, compact }: InvestigatorSheetProps) {
  const [preview, setPreview] = useState(false);
  const def = INVESTIGATORS[inv.id];
  const rules = sideRules(inv);
  const lanterns = Math.max(rules.maxActions, actionsRemaining);
  const over = inv.hand.length > rules.handLimit;
  const mid = (inv.hand.length - 1) / 2;
  return (
    <section className={`iron relative z-30 flex w-full gap-3 px-3 ${compact ? 'h-[128px] items-center' : 'h-[176px] py-2'}`} aria-label={`${def.name}, active investigator`}>
      <div className="relative flex w-[330px] flex-none items-center gap-3 narrow:w-[284px] narrow:gap-1.5">
        <InvestigatorPawnSvg id={inv.id} isActive isInsane={inv.isInsane} size={compact ? 84 : 96} style={{ margin: 10 }} />
        <div className="min-w-0 flex-1">
          <div className="whitespace-nowrap font-display text-[15.5px] narrow:whitespace-normal font-bold leading-tight tracking-[-0.015em] text-[#f8e9c4]">{def.name}</div>
          <div className="truncate text-[14px] italic text-[#cdb98c]">{inv.displayName}</div>
          <div className="mt-1.5 flex items-center gap-2"><SanityRow sanity={inv.sanity} max={inv.maxSanity} size={compact ? 18 : 21} />{compact && <MindPill insane={inv.isInsane} />}</div>
          {!compact && (
            <>
              <div className="mt-1.5 flex items-center gap-0.5" role="img" aria-label={`${actionsRemaining} of ${lanterns} actions left`}>
                {Array.from({ length: lanterns }, (_, i) => <ActionLanternSvg key={i} lit={i < actionsRemaining} size={26} />)}
                <span className="num ml-1.5 whitespace-nowrap text-[13px] text-[#ffe08a]">{actionsRemaining}/{lanterns}</span>
              </div>
              <button type="button" className="brass-btn mt-1.5 flex items-center gap-1.5 px-2 py-[2px] text-[13px]" onClick={() => setPreview((v) => !v)} aria-expanded={preview}><RotateCw size={13} />{inv.isInsane ? 'Insane side' : 'Sane side'}</button>
            </>
          )}
        </div>
        {preview && !compact && (
          <div className="a-rise absolute bottom-[172px] left-0 z-50 grid w-[560px] grid-cols-2 gap-2 rounded-[4px] p-2.5" style={{ background: '#1a1814', border: '2px solid #b08a3f', boxShadow: '0 12px 32px rgb(0 0 0 / .75)' }}>
            <RoleSideCard id={inv.id} insane={false} /><RoleSideCard id={inv.id} insane />
          </div>
        )}
      </div>
      <div className="flex min-w-0 flex-1 flex-col">
        {!compact && dock}
        {tray}
        {!tray && <div className="flex min-h-0 flex-1 items-end pb-[5px]">
          <div className="mb-2 mr-3 w-[74px] flex-none text-center leading-none"><div className="num text-[19px] font-semibold" style={{ color: over ? '#ff8d92' : '#f3e6c6' }}>{inv.hand.length}/{rules.handLimit}</div><div className="mt-1 text-[12.500px] text-[#cdb98c]">{over ? 'Discard to limit' : 'Cards held'}</div></div>
          <div className="flex flex-1 items-end justify-center" style={{ gap: inv.hand.length > 7 ? 4 : 14 }}>
            {inv.hand.map((card, i) => (
              <div key={card.uid} className="has-pop relative">
                <HandCardView card={card} scale="hand" selected={selectedCardUids.includes(card.uid)} onClick={() => onCardClick(card)} style={{ ...(playableUids.has(card.uid) ? { boxShadow: '0 0 0 2px #ffe08a, 0 0 14px rgb(255 205 100 / .75)' } : {}), transform: `rotate(${(i - mid) * 1.300}deg) translateY(${Math.abs(i - mid) * 1.600}px)` }} />
                {card.kind === 'relic' && !compact && (
                  <div className="popover bottom-[124px] left-1/2 -translate-x-1/2" style={{ filter: 'drop-shadow(0 12px 22px rgb(0 0 0 / .8))' }}><RelicCardView relicId={card.relicId} scale="full" /></div>
                )}
              </div>
            ))}
          </div>
          {compact && <p className="mb-9 w-[150px] flex-none text-right text-[14.5px] italic leading-snug text-[#cdb98c]">Actions resume when these events have played out.</p>}
        </div>}
      </div>
    </section>
  );
}
