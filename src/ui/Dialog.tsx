import { Minus, Plus, X } from 'lucide-react';
import type { ReactNode } from 'react';
import { RelicArtworkSvg, TOWN_SECONDARY, TownEmblemSvg } from '../assets/svgArtwork';
import { RELICS, TOWNS } from '../engine/catalog';
import type { HandCard } from '../engine/types';
import { useEscape } from './RulesModal';

export interface DialogProps {
  readonly title: string;
  readonly note?: ReactNode;
  readonly width?: number;
  /** Holds the dialog at one height. Its content then lays out as a column and scrolls its own parts. */
  readonly height?: number;
  /** Trims the margins, and lets the content size itself and scroll its own parts once the table is too short. */
  readonly dense?: boolean;
  readonly children: ReactNode;
  readonly footer?: ReactNode;
  /** Omitted for prompts that must be answered. */
  readonly onClose?: () => void;
  /** Steps a mandatory prompt aside so the board can be read. */
  readonly onPeek?: () => void;
}

const noop = () => undefined;

/** Parchment dialog over the table. A prompt with no `onClose` can only be peeked past. */
export function Dialog({ title, note, width = 720, height, dense = false, children, footer, onClose, onPeek }: DialogProps) {
  const dismiss = onClose ?? onPeek ?? noop;
  useEscape(dismiss);
  return (
    <div className={`absolute inset-0 z-[70] flex items-center justify-center bg-[#050302]/70 ${dense ? 'p-5 short:p-2.5' : 'p-6'} phone:px-1.5 phone:pb-[max(6px,env(safe-area-inset-bottom))] phone:pt-[max(6px,env(safe-area-inset-top))]`} onClick={dismiss}>
      <div role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()} className={`parchment a-rise flex max-h-full max-w-full flex-col rounded-[4px] ${dense ? 'px-5 py-4 short:px-3.5 short:py-2.5' : 'p-6'} phone:max-h-[min(100%,92dvh)] phone:p-3`} style={{ width, height, border: '3px solid #8d6d30', outline: '1px solid #241b13', boxShadow: '0 30px 80px rgb(0 0 0 / .8), inset 0 0 40px rgb(110 72 28 / .3)' }}>
        <div className="flex flex-none items-start justify-between gap-5 phone:gap-2">
          <div className={dense ? 'flex min-w-0 flex-wrap items-baseline gap-x-4' : 'min-w-0'}><h2 className="font-display text-[23px] font-bold leading-tight phone:text-[19px]">{title}</h2>{note && <div className={dense ? undefined : 'mt-1 max-w-[74ch] text-[16px] leading-[20px] phone:text-[14.5px] phone:leading-[18px]'}>{note}</div>}</div>
          {onClose && <button type="button" onClick={onClose} aria-label="Close" className="rounded p-1.5 hover:bg-black/10 phone:-mr-1.5 phone:-mt-1.5 phone:flex phone:flex-none phone:items-center phone:justify-center"><X size={22} /></button>}
          {!onClose && onPeek && <button type="button" onClick={onPeek} className="flex-none whitespace-nowrap rounded-[2px] border border-[#241b13]/60 bg-white/30 px-2.5 py-1 text-[14px] font-semibold hover:bg-white/70">Study the board</button>}
        </div>
        <div className={`rule-ink flex-none ${dense ? 'my-2.5 short:my-1.5' : 'my-3.5'} phone:my-2`} />
        {/* A phone has no room for parts that scroll by themselves, so there the whole body does. */}
        <div className={height || dense ? 'flex min-h-0 flex-1 flex-col phone:-mx-1 phone:block phone:overflow-y-auto phone:overflow-x-hidden phone:overscroll-contain phone:px-1' : 'scroll-brass -mx-1 min-h-0 flex-1 overflow-y-auto px-1 pb-1 phone:overscroll-contain'}>{children}</div>
        {footer && <div className="mt-4 flex flex-none items-center justify-end gap-3 phone:mt-2.5 phone:flex-wrap phone:gap-2 phone:[&>button]:flex-1">{footer}</div>}
      </div>
    </div>
  );
}

export const cardName = (card: HandCard) => (card.kind === 'clue' ? `${TOWNS[card.town].name} Clue` : RELICS[card.relicId].name);

export function CardChip({ card, selected, onClick, disabled, title }: { card: HandCard; selected?: boolean; onClick?: () => void; disabled?: boolean; title?: string }) {
  const body = (
    <>
      {card.kind === 'clue' ? <TownEmblemSvg town={card.town} size={20} /> : <RelicArtworkSvg relicId={card.relicId} size={22} />}
      <span className="truncate">{card.kind === 'clue' ? TOWNS[card.town].name : RELICS[card.relicId].name}</span>
    </>
  );
  const edge = card.kind === 'clue' ? TOWN_SECONDARY[card.town] : '#8d6d30';
  const style = { boxShadow: selected ? `inset 0 0 0 2px ${edge}, 0 0 0 2px #ffe08a, 0 0 12px rgb(255 205 100 / .6)` : `inset 0 0 0 1.5px ${edge}` };
  const cls = 'parchment flex max-w-full items-center gap-1.5 rounded-[3px] py-[3px] pl-1.5 pr-2 text-[14px] font-semibold leading-tight';
  return onClick
    ? <button type="button" disabled={disabled} aria-pressed={selected} title={title} onClick={onClick} className={`${cls} hover:brightness-110 disabled:opacity-45`} style={style}>{body}</button>
    : <span className={cls} style={style} title={title}>{body}</span>;
}

export function Stepper({ value, max, canAdd, label, onChange }: { value: number; max: number; canAdd: boolean; label: string; onChange: (next: number) => void }) {
  const b = 'brass-btn flex h-7 w-7 items-center justify-center disabled:opacity-40 phone:h-11 phone:w-11';
  return (
    <span className="flex flex-none items-center gap-1.5" role="group" aria-label={label}>
      <button type="button" className={b} disabled={value <= 0} aria-label={`Fewer, ${label}`} onClick={() => onChange(value - 1)}><Minus size={14} /></button>
      <span className="num w-5 text-center text-[17px] font-semibold">{value}</span>
      <button type="button" className={b} disabled={value >= max || !canAdd} aria-label={`More, ${label}`} onClick={() => onChange(value + 1)}><Plus size={14} /></button>
    </span>
  );
}

export function CostPill({ cost }: { cost: number }) {
  return <span className="num flex-none rounded-[2px] px-1.5 py-0.5 text-[12.5px] font-semibold" style={cost === 0 ? { background: '#1f5a47', color: '#dcffef' } : { background: '#3b2412', color: '#ffe08a' }}>{cost === 0 ? 'Free' : `${cost} action${cost === 1 ? '' : 's'}`}</span>;
}
