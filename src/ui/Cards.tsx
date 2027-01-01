import type { CSSProperties, ReactNode } from 'react';
import { MonolithBackSvg, OldOneArtworkSvg, RelicArtworkSvg, ShoggothMoveIconSvg, TOWN_SECONDARY, TownEmblemSvg } from '../assets/svgArtwork';
import { OLD_ONES, RELICS, SUMMONING_CARDS, TOWNS } from '../engine/catalog';
import type { LocationId, OldOneTrackSlot, RelicId, TownId } from '../engine/types';

export type CardScale = 'hand' | 'full';

interface CardBaseProps {
  readonly scale?: CardScale;
  readonly selected?: boolean;
  readonly onClick?: () => void;
  readonly style?: CSSProperties;
}

const SIZE: Readonly<Record<CardScale, string>> = { hand: 'h-[108px] w-[104px]', full: 'h-[288px] w-[204px]' };

export function Filigree({ color = '#241b13', inset = 3, size = 17 }: { color?: string; inset?: number; size?: number }) {
  return (
    <>
      {([[0, 'left', 'top'], [90, 'right', 'top'], [180, 'right', 'bottom'], [270, 'left', 'bottom']] as const).map(([a, h, v]) => (
        <svg key={a} viewBox="0 0 20 20" width={size} height={size} className="pointer-events-none absolute" style={{ [h]: inset, [v]: inset, transform: `rotate(${a}deg)` }} aria-hidden>
          <path d="M1 19V5Q1 1 5 1H19M4 14V7Q4 4 7 4H14M4 4L9 9M9 9Q6 12 4 10M9 9Q12 6 10 4" fill="none" stroke={color} strokeWidth="1.200" />
        </svg>
      ))}
    </>
  );
}

function CardShell({ children, scale = 'full', selected, onClick, style, className = '', label }: CardBaseProps & { children: ReactNode; className?: string; label: string }) {
  const cls = `card-lift relative block flex-none overflow-hidden rounded-[5px] text-left ${SIZE[scale]} ${selected ? 'is-selected' : ''} ${className}`;
  const css: CSSProperties = { boxShadow: '0 4px 10px rgb(0 0 0 / .55)', ...style };
  return onClick ? (
    <button type="button" className={cls} style={css} onClick={onClick} aria-pressed={selected} aria-label={label}>{children}</button>
  ) : (
    <div className={cls} style={css} aria-label={label} role="img">{children}</div>
  );
}

export function ClueCardView({ town, ...base }: CardBaseProps & { town: TownId }) {
  const t = TOWNS[town];
  const hand = base.scale === 'hand';
  return (
    <CardShell {...base} className="parchment" label={`${t.name} Clue card`}>
      <span className={`absolute inset-x-0 top-0 flex items-center justify-center font-display font-bold tracking-[.06em] text-[#fff6dd] ${hand ? 'h-[24px] text-[12.5px]' : 'h-[36px] text-[17px]'}`} style={{ background: `linear-gradient(180deg, ${t.accentHex}, ${TOWN_SECONDARY[town]})`, borderBottom: '2px solid #241b13', textShadow: '0 1px 2px #000' }}>
        {t.name}
      </span>
      <span className={`absolute left-1/2 -translate-x-1/2 ${hand ? 'top-[27px]' : 'top-[52px]'}`}><TownEmblemSvg town={town} size={hand ? 58 : 142} /></span>
      <span className={`absolute inset-x-0 text-center ${hand ? 'bottom-[5px]' : 'bottom-[14px]'}`}>
        <span className={`block font-display font-bold tracking-[.16em] ${hand ? 'text-[11px] phone:text-[12px]' : 'text-[17px]'}`} style={{ color: TOWN_SECONDARY[town] }}>CLUE</span>
        {!hand && <span className="block px-4 text-[13.5px] italic leading-tight">{t.region}, {t.subtitle.toLowerCase()}</span>}
      </span>
      <Filigree color={TOWN_SECONDARY[town]} inset={hand ? 26 : 40} size={hand ? 12 : 22} />
      <span className="pointer-events-none absolute inset-0 rounded-[5px]" style={{ boxShadow: `inset 0 0 0 2px ${TOWN_SECONDARY[town]}` }} />
    </CardShell>
  );
}

export function RelicPills({ relicId }: { relicId: RelicId }) {
  const relic = RELICS[relicId];
  const pill = 'rounded-[2px] border border-[#241b13]/50 px-1.5 text-[11.5px] font-semibold leading-[17px] phone:text-[12.5px]';
  return (
    <span className="flex justify-center gap-1">
      <span className={pill} style={{ background: relic.actionsPhaseOnly ? '#7a2c24' : '#1f5557', color: '#fff3d6' }}>{relic.actionsPhaseOnly ? 'Actions Only' : 'Any Time'}</span>
      <span className={pill} style={{ background: relic.requiresSanityRoll ? '#3a2558' : '#e9dcbb', color: relic.requiresSanityRoll ? '#f1e2ff' : '#241b13' }}>{relic.requiresSanityRoll ? 'Roll Sanity' : 'No Roll'}</span>
    </span>
  );
}

export function RelicCardView({ relicId, ...base }: CardBaseProps & { relicId: RelicId }) {
  const relic = RELICS[relicId];
  const hand = base.scale === 'hand';
  return (
    <CardShell {...base} className="parchment" label={`${relic.name}. ${relic.rulesText}`}>
      <span className="pointer-events-none absolute inset-0 rounded-[5px]" style={{ boxShadow: 'inset 0 0 0 2px #5c3b14, inset 0 0 0 4px #d9b563' }} />
      {hand ? (
        <>
          <span className="absolute inset-x-0 top-[6px] flex justify-center"><RelicArtworkSvg relicId={relicId} size={58} /></span>
          <span className="absolute inset-x-[7px] bottom-[7px] flex h-[34px] items-center justify-center text-center font-display text-[11.5px] font-bold leading-[13px] phone:text-[12px] phone:tracking-[-.02em]">{relic.name}</span>
          {relic.requiresSanityRoll && <span className="absolute right-[7px] top-[7px] flex h-[17px] w-[17px] items-center justify-center rounded-[3px] bg-[#211e2d] text-[#f1e8d3]" title="Roll Sanity"><svg viewBox="-9 -9 18 18" width="13" height="13"><path d="M-7 0Q0-6 7 0 0 6-7 0z" fill="none" stroke="currentColor" strokeWidth="1.500" /><circle r="2" fill="currentColor" /></svg></span>}
        </>
      ) : (
        <span className="flex h-full flex-col items-center px-4 pb-3 pt-3 text-center">
          <span className="font-display text-[15.5px] font-bold leading-[17px]">{relic.name}</span>
          <RelicArtworkSvg relicId={relicId} size={76} />
          <RelicPills relicId={relicId} />
          <span className="mt-2 text-[14px] font-medium leading-[16px]">{relic.rulesText}</span>
          <span className="mt-1.5 text-[12.5px] italic leading-[14.5px] text-[#55432f]">{relic.flavorText}</span>
        </span>
      )}
      <span className={`wax absolute flex items-center justify-center rounded-full ${hand ? 'left-[7px] top-[7px] h-[17px] w-[17px]' : 'bottom-[-7px] right-[-7px] h-[34px] w-[34px]'}`}><svg viewBox="-10 -10 20 20" width="65%" aria-hidden><path d="M0-7L2-2 7-2 3 1 5 7 0 3-5 7-3 1-7-2-2-2z" fill="none" stroke="#ffc9c2" strokeWidth="1.400" /></svg></span>
    </CardShell>
  );
}

export function SummoningCardView({ locationId, ...base }: CardBaseProps & { locationId: LocationId }) {
  const card = SUMMONING_CARDS[locationId];
  const hand = base.scale === 'hand';
  return (
    <CardShell {...base} label={`Summoning card, ${card.locationName}`} style={{ background: 'radial-gradient(circle at 50% 38%, #5a1730, #270a1c 55%, #0b0912)', color: '#f7e2d4', ...base.style }}>
      <span className="flex h-full flex-col items-center justify-between px-2.5 py-2.5 text-center">
        <span className={`font-display font-bold tracking-[.1em] text-[#f0a3a0] ${hand ? 'text-[10.5px]' : 'text-[13px]'}`}>SUMMONING</span>
        <TownEmblemSvg town={card.town} size={hand ? 46 : 88} />
        <span><span className={`block font-display font-bold leading-tight ${hand ? 'text-[11.5px]' : 'text-[16px]'}`}>{card.locationName}</span>{!hand && <span className="text-[13.5px] italic opacity-80">{TOWNS[card.town].name}</span>}</span>
        {!hand && (card.hasShoggothMove ? <span className="flex items-center gap-1.5 text-[13px] font-semibold text-[#b6f2cd]"><ShoggothMoveIconSvg size={34} />Shoggoths move</span> : <span className="h-[34px]" />)}
      </span>
      {hand && card.hasShoggothMove && <span className="absolute right-1 top-5"><ShoggothMoveIconSvg size={24} /></span>}
      <Filigree color="#c6574f" />
    </CardShell>
  );
}

export const DREAD_STEPS = ['Fight the Madness', 'Awakening', 'A Shoggoth Appears', 'Cultists Regroup'] as const;

export function DreadRisingCardView({ activeStep, ...base }: CardBaseProps & { activeStep?: number }) {
  const hand = base.scale === 'hand';
  return (
    <CardShell {...base} label="Dread Rising card" style={{ background: 'radial-gradient(circle at 50% 22%, #c13343, #74142a 48%, #2a0712)', color: '#ffeedb', ...base.style }}>
      <span className="flex h-full flex-col items-center px-2 pb-2 pt-2.5 text-center">
        <span className={`font-display font-bold leading-none tracking-[.04em] ${hand ? 'text-[13px]' : 'text-[19px]'}`}>Dread Rising</span>
        <svg viewBox="-34 -30 68 60" className={hand ? 'mt-1 w-[72px]' : 'my-1 w-[88px]'} aria-hidden>
          {Array.from({ length: 9 }, (_, i) => <g key={i} transform={`rotate(${i * 40}) scale(.92)`}><path className={i % 2 ? 'a-writhe-a' : 'a-writhe-b'} d="M0-9Q8-17 0-24T5-31" fill="none" stroke="#ffb79a" strokeWidth="2.500" strokeLinecap="round" /></g>)}
          <path d="M-22 0Q0-19 22 0 0 19-22 0z" fill="#17040a" stroke="#ffe3b2" strokeWidth="2" /><circle r="8.500" fill="#ffb547" /><ellipse rx="2.400" ry="7.500" fill="#17040a" />
        </svg>
        {!hand && (
          <ol className="w-full space-y-[3px] text-left text-[13px] font-medium leading-[15px]">
            {DREAD_STEPS.map((step, i) => (
              <li key={step} className="flex items-center gap-1.5 rounded-[2px] px-1 py-[1.5px]" style={activeStep === i ? { background: '#ffe3b2', color: '#3b0713', fontWeight: 600 } : { background: 'rgb(20 2 8 / .35)' }}><span className="num text-[11.5px]">{i + 1}.</span>{step}</li>
            ))}
          </ol>
        )}
      </span>
      <Filigree color="#ffb79a" />
    </CardShell>
  );
}

export function OldOneTileView({ slot, isNext, pinned }: { slot: OldOneTrackSlot; isNext?: boolean; pinned?: boolean }) {
  const def = OLD_ONES[slot.oldOneId];
  const final = slot.summoningRatePrinted === 'X';
  const shown = slot.revealed || final;
  const awake = slot.revealed && !slot.canceledBySigil;
  return (
    <div className="has-pop relative flex flex-col items-center">
      <button
        type="button"
        className={`relative flex h-[52px] items-center justify-center overflow-hidden ${final ? 'w-[74px] narrow:w-[60px]' : 'w-[54px] narrow:w-[47px]'}`}
        style={{
          clipPath: 'polygon(12% 0, 88% 0, 100% 16%, 100% 100%, 0 100%, 0 16%)',
          background: awake ? 'radial-gradient(circle at 50% 42%, #7a1a20, #330810 72%)' : final ? 'radial-gradient(circle at 50% 42%, #1e4a47, #0a1b20 78%)' : 'linear-gradient(160deg, #57534a, #2f2d29 60%, #1d1c1a)',
          boxShadow: awake ? 'inset 0 0 0 2px #e9a94c' : 'inset 0 0 0 2px #7b7360',
        }}
        aria-label={shown ? `${def.name}. ${def.rulesText}` : 'A slumbering Old One'}
      >
        {shown ? <OldOneArtworkSvg oldOneId={slot.oldOneId} awakened={awake} size={final ? 50 : 44} style={final && !awake ? { color: '#8fd6bd' } : {}} /> : <MonolithBackSvg seed={slot.slotIndex} size={42} />}
        {slot.revealed && !final && <span className="num absolute right-[3px] top-[7px] rounded-[2px] bg-[#170307]/85 px-[3px] text-[10.5px] leading-[12px] text-[#ffd98a]">{def.kind === 'permanent' ? '∞' : '1×'}</span>}
        {slot.canceledBySigil && <span className="wax absolute flex h-[34px] w-[34px] rotate-[-14deg] items-center justify-center rounded-full text-center font-display text-[8.5px] font-bold leading-[9px] text-[#ffe3d6]">LENG<br />SEALED</span>}
      </button>
      <span className="num mt-[3px] flex h-[15px] min-w-[26px] items-center justify-center rounded-[2px] px-1 text-[12px] font-semibold" style={isNext ? { background: 'linear-gradient(180deg,#f6e0a0,#b88a37)', color: '#241706', boxShadow: '0 0 9px #ffcf66' } : { background: '#14110b', color: final ? '#ff7d86' : '#c8b38b', boxShadow: 'inset 0 0 0 1px #5d4b26' }}>{slot.summoningRatePrinted}</span>
      <div className={`popover parchment left-1/2 top-[78px] w-[280px] -translate-x-1/2 rounded-[3px] p-3 text-left ${pinned ? 'is-pinned' : ''}`} style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .7)' }}>
        <div className="font-display text-[15px] font-bold leading-tight">{shown ? def.name : 'Slumbering'}</div>
        <div className="text-[13px] italic text-[#7a2c24]">{shown ? `${def.epithet}. ${def.kind === 'permanent' ? 'Permanent' : def.kind === 'instant' ? 'Instant, already resolved' : 'Ends the game'}${slot.canceledBySigil ? ', canceled by the Sigil of Leng' : ''}` : `Awakens ${slot.slotIndex + 1} of 7`}</div>
        <div className="rule-ink my-1.5" />
        <div className="text-[14px] leading-snug">{shown ? def.rulesText : 'An Old One sleeps beneath this stone. A Rite of Awakening or a Dread Rising card turns it over.'}</div>
        {shown && def.clarification && <div className="mt-1 text-[13px] italic leading-snug opacity-80">{def.clarification}</div>}
      </div>
    </div>
  );
}
