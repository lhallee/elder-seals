/** Trading, with the Bank and with rivals. One panel serves the desktop as a parchment dialog and the phone as a sheet. */
import { ArrowDown, ArrowRight, Minus, Plus, X } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { PlayerEmblemSvg, RESOURCE_META, ResourceIconSvg } from '../assets/cascoArtwork';
import { addSingleResource, createResourceCounts, EMPTY_RESOURCES, totalResources } from '../engine/catalog';
import { getMaritimeTradeRate } from '../engine/invariants';
import { RESOURCE_DISPLAY, RESOURCE_IDS } from '../engine/persistentIds';
import type { CatanAction, CatanGameState, CatanTradeOffer, PlayerIndex, ResourceCounts, ResourceId } from '../engine/types';
import { useEscape } from '../../ui/useEscape';
import { formatBundle, getOwnHand, seatColor, seatName, type CascoOwnHand } from './cascoViewHelpers';

/* ------------------------------------ Frames ------------------------------------ */

export interface CascoFrameProps {
  readonly name: string;
  readonly title: string;
  readonly aside?: ReactNode;
  readonly width?: number;
  readonly onClose: () => void;
  readonly children: ReactNode;
  readonly footer?: ReactNode;
}

/** A parchment dialog laid over the table. It takes no space in the page. */
export function CascoDialog({ name, title, aside, width = 720, onClose, children, footer }: CascoFrameProps) {
  useEscape(onClose);
  return (
    <div className="absolute inset-0 z-[70] flex items-center justify-center bg-[#050302]/70 p-6 short:p-3 phone:px-1.5 phone:pb-[max(6px,env(safe-area-inset-bottom))] phone:pt-[max(6px,env(safe-area-inset-top))]" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={title} data-catan-dialog={name} onClick={(e) => e.stopPropagation()} className="parchment a-rise flex max-h-full max-w-full flex-col rounded-[4px] px-6 py-5 short:px-4 short:py-3 phone:p-3" style={{ width, border: '3px solid #8d6d30', outline: '1px solid #241b13', boxShadow: '0 30px 80px rgb(0 0 0 / .8), inset 0 0 40px rgb(110 72 28 / .3)' }}>
        <header className="flex flex-none items-center justify-between gap-4 phone:gap-2">
          <h2 className="min-w-0 font-display text-[23px] font-bold leading-tight phone:text-[18px]">{title}</h2>
          <div className="flex flex-none items-center gap-3 phone:gap-1.5">{aside}<button type="button" onClick={onClose} aria-label="Close" className="flex items-center justify-center rounded p-1.5 hover:bg-black/10"><X size={22} /></button></div>
        </header>
        <div className="rule-ink my-3 flex-none phone:my-2" />
        <div className="scroll-brass -mx-1 min-h-0 flex-1 overflow-y-auto overscroll-contain px-1 pb-1">{children}</div>
        {footer && <div className="mt-3 flex flex-none flex-wrap items-center justify-end gap-2.5 phone:gap-2">{footer}</div>}
      </div>
    </div>
  );
}

/** A drawer that slides up over the phone's table, and stops short of the top so the board stays in sight. */
export function CascoSheet({ name, title, aside, onClose, children, footer }: CascoFrameProps) {
  useEscape(onClose);
  return (
    <div className="absolute inset-0 z-50 flex flex-col justify-end bg-[#050302]/40" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={title} data-catan-sheet={name} onClick={(e) => e.stopPropagation()} className="iron a-sheet safe-bottom safe-left safe-right mx-auto flex max-h-[72dvh] w-full max-w-[680px] flex-col rounded-t-[14px] lying:max-h-[88dvh]" style={{ boxShadow: 'inset 0 2px 0 #b89347, 0 -14px 40px rgb(0 0 0 / .75)' }}>
        <header className="flex flex-none items-center gap-2 py-1 pl-4 pr-1.5">
          <h2 className="min-w-0 flex-1 truncate font-display text-[17px] font-bold text-[#f8e9c4]">{title}</h2>
          {aside}
          <button type="button" onClick={onClose} aria-label="Close" className="flex h-11 w-11 flex-none items-center justify-center rounded text-[#f3dda0]"><X size={22} /></button>
        </header>
        <div className="scroll-brass min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-3">{children}</div>
        {footer && <div className="flex flex-none gap-2 px-3 pb-3 [&>button]:flex-1">{footer}</div>}
      </div>
    </div>
  );
}

/* ------------------------------------ Trading ------------------------------------ */

export type CascoTradeTab = 'maritime' | 'domestic' | 'counter';

export interface CascoTradePanelProps {
  readonly state: CatanGameState;
  readonly viewerSeat: PlayerIndex | null;
  readonly legalActions: readonly CatanAction[];
  readonly canAct: boolean;
  readonly initialTab?: CascoTradeTab;
  readonly onAct: (action: CatanAction) => void;
  readonly onClose: () => void;
  /** Lays the panel out as a bottom sheet for a phone. */
  readonly compact?: boolean;
}

const MOST_WANTED = 8;
const label = (r: ResourceId): string => RESOURCE_DISPLAY[r].displayName;
const PAPER = { background: 'linear-gradient(180deg,#fbf3df,#e6d8bb)', color: '#241b13' } as const;

const RATES = {
  2: { text: '2:1 Harbor!', background: 'linear-gradient(180deg,#a9f0cd,#3aa77c 55%,#1f6a55)', color: '#06281c', edge: '#1f8f68' },
  3: { text: '3:1 Wharf', background: 'linear-gradient(180deg,#ffe9ad,#e0b24e 55%,#a87c2c)', color: '#2b1a05', edge: '#c08a2a' },
  4: { text: '4:1 Bank', background: 'linear-gradient(180deg,#dccfae,#b7a67e)', color: '#3b2c10', edge: '#8a7a55' },
} as const;

function StepTitle({ n, children }: { n: number; children: ReactNode }) {
  return <h3 className="mb-1.5 flex items-center gap-2 font-display text-[16px] font-bold phone:text-[14.5px]"><span className="num flex h-[22px] w-[22px] flex-none items-center justify-center rounded-full bg-[#7a2c24] text-[13px] text-[#fff3d6]">{n}</span>{children}</h3>;
}

const chosen = (on: boolean, edge: string): string => (on ? `inset 0 0 0 3px ${edge}, 0 0 0 2px #ffe08a, 0 3px 10px rgb(0 0 0 / .45)` : 'inset 0 0 0 1.5px rgb(90 62 28 / .6), 0 1px 3px rgb(0 0 0 / .35)');
const goodsCard = 'relative flex min-w-0 flex-col items-center gap-[3px] rounded-[6px] px-1 pb-1.5 pt-1.5 transition-transform disabled:opacity-45 phone:!min-w-0';

function MaritimeTab({ state, seat, hand, legalActions, canAct, onAct }: { state: CatanGameState; seat: PlayerIndex; hand: ResourceCounts; legalActions: readonly CatanAction[]; canAct: boolean; onAct: (action: CatanAction) => void }) {
  const [wantGive, setGive] = useState<ResourceId | null>(null);
  const [wantTake, setTake] = useState<ResourceId | null>(null);
  const rate = (r: ResourceId) => getMaritimeTradeRate(state, seat, r);
  // A choice the last trade has used up lets go by itself.
  const give = wantGive !== null && hand[wantGive] >= rate(wantGive) ? wantGive : null;
  const take = wantTake !== null && wantTake !== give && state.bank[wantTake] > 0 ? wantTake : null;
  const deal = give === null || take === null ? undefined : legalActions.find((a) => a.type === 'maritime_trade' && a.giveResource === give && a.receiveResource === take);
  const affordable = RESOURCE_IDS.some((r) => hand[r] >= rate(r));
  const why = state.activePlayerIndex !== seat ? 'The Bank trades with you on your own turn.' : state.phase !== 'main' ? 'Roll the dice first, then the Bank will trade.' : !canAct ? 'Trading opens once the table is clear.' : !affordable ? 'You hold too few of any one resource to trade yet.' : give === null ? 'Choose a resource to give.' : take === null ? 'Choose a resource to receive.' : deal ? null : 'The Bank cannot make that trade now.';
  return (
    <div data-trade-tab="maritime">
      <StepTitle n={1}>Give to the Bank</StepTitle>
      <div className="grid grid-cols-5 gap-2 phone:gap-1">
        {RESOURCE_IDS.map((r) => {
          const need = rate(r);
          const tag = RATES[need];
          return (
            <button key={r} type="button" data-give={r} aria-pressed={give === r} disabled={!canAct || hand[r] < need} onClick={() => setGive(r)} className={goodsCard} style={{ ...PAPER, boxShadow: chosen(give === r, tag.edge) }} title={`${need} ${label(r)} for 1 of anything. You hold ${hand[r]}.`}>
              <span className="w-full truncate rounded-[3px] px-0.5 text-center text-[13px] font-bold leading-[20px] phone:text-[11px] phone:leading-[17px]" style={{ background: tag.background, color: tag.color, boxShadow: need === 2 ? '0 0 8px rgb(58 167 124 / .8)' : undefined }}>{tag.text}</span>
              <ResourceIconSvg resource={r} size={36} />
              <span className="text-[14px] font-bold leading-none phone:text-[12.5px]">{label(r)}</span>
              <span className="num text-[13px] font-semibold leading-none" style={{ color: hand[r] >= need ? '#17604a' : '#8d1f31' }}>{need} / {hand[r]}</span>
            </button>
          );
        })}
      </div>
      <p className="mb-3 mt-1 text-[13px] text-[#55432f] phone:mb-2 phone:text-[12px]">Cards needed, then cards you hold.</p>
      <StepTitle n={2}>Receive 1 card</StepTitle>
      <div className="grid grid-cols-5 gap-2 phone:gap-1">
        {RESOURCE_IDS.map((r) => (
          <button key={r} type="button" data-receive={r} aria-pressed={take === r} disabled={!canAct || state.bank[r] === 0 || r === give} onClick={() => setTake(r)} className={goodsCard} style={{ ...PAPER, boxShadow: chosen(take === r, RESOURCE_META[r].color) }}>
            <ResourceIconSvg resource={r} size={36} />
            <span className="text-[14px] font-bold leading-none phone:text-[12.5px]">{label(r)}</span>
            <span className="text-[12.5px] font-semibold leading-none text-[#55432f] phone:text-[11.5px]"><span className="num" style={{ color: state.bank[r] <= 3 ? '#a12b3d' : undefined }}>{state.bank[r]}</span> in Bank</span>
          </button>
        ))}
      </div>
      <div className="mt-3.5 flex items-center gap-3 phone:mt-2.5 phone:flex-col phone:items-stretch phone:gap-2">
        <p className="min-w-0 flex-1 text-[15px] font-semibold leading-[19px] phone:text-[13.5px]" role="status">
          {why ?? (give && take && <span className="flex items-center gap-2"><span className="num">{rate(give)}</span><ResourceIconSvg resource={give} size={24} />{label(give)}<ArrowRight size={17} /><span className="num">1</span><ResourceIconSvg resource={take} size={24} />{label(take)}</span>)}
        </p>
        <button type="button" data-execute-maritime disabled={!canAct || !deal} onClick={() => { if (deal) onAct(deal); }} className="gilt-btn h-[46px] flex-none px-6 font-display text-[15.5px] font-bold">Execute Maritime Trade</button>
      </div>
    </div>
  );
}

function BundleRow({ title, note, bundle, cap, blocked, disabled, onChange }: { title: string; note: string; bundle: ResourceCounts; cap: (r: ResourceId) => number; blocked: ResourceCounts; disabled: boolean; onChange: (next: ResourceCounts) => void }) {
  const step = 'brass-btn flex h-8 flex-1 items-center justify-center disabled:opacity-35 phone:h-11 phone:!min-w-0';
  return (
    <div role="group" aria-label={title}>
      <h3 className="mb-1.5 flex items-baseline gap-2 font-display text-[16px] font-bold phone:text-[14.5px]">{title}<span className="font-body text-[13.5px] font-medium text-[#55432f] phone:text-[12.5px]">{note}</span></h3>
      <div className="grid grid-cols-5 gap-2 phone:gap-1">
        {RESOURCE_IDS.map((r) => {
          const taken = blocked[r] > 0;
          const most = taken ? 0 : cap(r);
          const picked = bundle[r] > 0;
          return (
            <div key={r} className="flex min-w-0 flex-col items-center gap-1 rounded-[6px] p-1" style={{ ...PAPER, boxShadow: chosen(picked, RESOURCE_META[r].color), opacity: most === 0 ? 0.5 : 1 }} title={taken ? `${label(r)} is already on the other side` : undefined}>
              <button type="button" disabled={disabled || bundle[r] >= most} onClick={() => onChange(addSingleResource(bundle, r, 1))} aria-label={`Add 1 ${label(r)}, ${title}`} className="flex w-full flex-col items-center gap-0.5 pt-0.5 phone:!min-w-0">
                <ResourceIconSvg resource={r} size={32} /><span className="text-[13.5px] font-bold leading-none phone:text-[12px]">{label(r)}</span>
              </button>
              <span className="num text-[19px] font-bold leading-[21px]" style={{ color: picked ? '#7a2c24' : '#8a7a60' }}>{bundle[r]}</span>
              <span className="flex w-full gap-1">
                <button type="button" className={step} disabled={disabled || bundle[r] === 0} aria-label={`Fewer ${label(r)}, ${title}`} onClick={() => onChange(addSingleResource(bundle, r, -1))}><Minus size={14} /></button>
                <button type="button" className={step} disabled={disabled || bundle[r] >= most} aria-label={`More ${label(r)}, ${title}`} onClick={() => onChange(addSingleResource(bundle, r, 1))}><Plus size={14} /></button>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

const within = (bundle: ResourceCounts, cap: ResourceCounts): ResourceCounts => createResourceCounts(Object.fromEntries(RESOURCE_IDS.map((r) => [r, Math.min(bundle[r], cap[r])])));

/** An offer to rivals, or an answer to one. `answering` is the offer now put to the viewer. */
function DomesticTab({ state, seat, hand, answering, canAct, onAct, onClose }: { state: CatanGameState; seat: PlayerIndex; hand: ResourceCounts; answering: CatanTradeOffer | null; canAct: boolean; onAct: (action: CatanAction) => void; onClose: () => void }) {
  // An offer is written from the proposer's side, so for the one who answers it the two bundles change places.
  const [asked, setGive] = useState<ResourceCounts>(() => (answering ? answering.want : EMPTY_RESOURCES));
  const [want, setWant] = useState<ResourceCounts>(() => (answering ? answering.give : EMPTY_RESOURCES));
  const [target, setTarget] = useState<PlayerIndex | null>(null);
  const give = within(asked, hand);
  const rivals = state.players.filter((p) => p.seatIndex !== seat);
  const partner = answering ? answering.proposerIndex : target;
  const partnerCards = partner === null ? Math.max(0, ...rivals.map((p) => p.resourceCount)) : state.players[partner]?.resourceCount ?? 0;
  const why = !answering && state.activePlayerIndex !== seat ? 'You can make offers on your own turn.'
    : !answering && state.phase !== 'main' ? 'Roll the dice first, then you can make offers.'
      : !canAct ? 'Trading opens once the table is clear.'
        : totalResources(give) < 1 || totalResources(want) < 1 ? 'Select at least 1 card to give and 1 to receive'
          : totalResources(want) > partnerCards ? `${partner === null ? 'No rival holds' : `${seatName(state, partner)} does not hold`} ${totalResources(want)} cards`
            : answering && RESOURCE_IDS.every((r) => give[r] === answering.want[r] && want[r] === answering.give[r]) ? 'These are the terms already offered. Change them, or accept on the stage above.' : null;
  const send = () => {
    onAct(answering ? { type: 'counter_trade', give: want, want: give } : { type: 'propose_trade', give, want, targetPlayerIndex: target });
    onClose();
  };
  const chip = (id: PlayerIndex | null, face: ReactNode) => (
    <button key={id ?? 'all'} type="button" data-trade-target={id ?? 'all'} aria-pressed={target === id} onClick={() => setTarget(id)} className={`brass-btn flex h-[38px] items-center gap-1.5 px-3 text-[14.5px] font-semibold phone:h-11 phone:px-2.5 phone:text-[13px] ${target === id ? 'is-on' : ''}`}>{face}</button>
  );
  return (
    <div data-trade-tab={answering ? 'counter' : 'domestic'} className="flex flex-col gap-3 phone:gap-2.5">
      {answering && <p className="rounded-[4px] bg-[#1f5d78]/15 px-3 py-2 text-[14.5px] leading-[18px] phone:text-[13px]" style={{ boxShadow: 'inset 3px 0 0 #1f5d78' }}><b>{seatName(state, answering.proposerIndex)}</b> gives {formatBundle(answering.give)} and wants {formatBundle(answering.want)}.</p>}
      <BundleRow title="You Give" note="from your own hand" bundle={give} cap={(r) => hand[r]} blocked={want} disabled={!canAct} onChange={setGive} />
      <div className="-my-1 flex justify-center text-[#7a2c24]" aria-hidden><ArrowDown size={19} /></div>
      <BundleRow title="You Want" note={`up to ${MOST_WANTED} of each`} bundle={want} cap={() => MOST_WANTED} blocked={give} disabled={!canAct} onChange={setWant} />
      {!answering && (
        <div role="group" aria-label="Offer to" className="flex flex-wrap items-center gap-2 phone:gap-1.5">
          <span className="font-display text-[15px] font-bold phone:w-full phone:text-[14px]">Offer to</span>
          {chip(null, 'All Opponents')}
          {rivals.map((p) => chip(p.seatIndex, <><PlayerEmblemSvg color={seatColor(state, p.seatIndex)} size={17} />{p.displayName}<span className="num text-[12.5px] opacity-80">{p.resourceCount}</span></>))}
        </div>
      )}
      <div className="flex items-center gap-3 phone:flex-col phone:items-stretch phone:gap-2">
        <div className="min-w-0 flex-1" role="status">
          <p data-trade-why className="text-[15px] font-semibold leading-[19px] phone:text-[13.5px]" style={{ color: why ? '#8d1f31' : '#17604a' }}>{why ?? `${formatBundle(give)} for ${formatBundle(want)}`}</p>
          {!answering && <p className="text-[13.5px] leading-[17px] text-[#55432f] phone:text-[12.5px]">Offer any legal swap to rivals on your turn.</p>}
        </div>
        <button type="button" data-send-offer disabled={why !== null} onClick={send} className="gilt-btn h-[46px] flex-none px-6 font-display text-[15.5px] font-bold">{answering ? 'Send Counter-Offer' : 'Send Trade Offer'}</button>
      </div>
    </div>
  );
}

function TradeBody({ seat, own, initialTab = 'maritime', ...p }: CascoTradePanelProps & { seat: PlayerIndex; own: CascoOwnHand }) {
  const [tab, setTab] = useState<CascoTradeTab>(initialTab);
  const prompt = p.state.promptQueue[0];
  const answering = prompt?.kind === 'trade_response' && prompt.playerIndex === seat ? prompt.offer : null;
  const hand = own.resources;
  if (tab === 'counter') {
    return answering ? <DomesticTab key="counter" state={p.state} seat={seat} hand={hand} answering={answering} canAct={p.canAct} onAct={p.onAct} onClose={p.onClose} /> : <p className="py-6 text-center text-[16px] italic" role="status">That offer is closed. There is nothing left to counter.</p>;
  }
  return (
    <>
      <div role="tablist" aria-label="Kind of trade" className="mb-3 flex gap-2 phone:mb-2">
        {([['maritime', 'Maritime (Bank)'], ['domestic', 'Domestic (Rivals)']] as const).map(([id, text]) => <button key={id} type="button" role="tab" aria-selected={tab === id} onClick={() => setTab(id)} className={`brass-btn h-[38px] flex-1 font-display text-[14.5px] font-bold phone:h-11 phone:text-[13px] ${tab === id ? 'is-on' : ''}`}>{text}</button>)}
      </div>
      {tab === 'maritime'
        ? <MaritimeTab state={p.state} seat={seat} hand={hand} legalActions={p.legalActions} canAct={p.canAct} onAct={p.onAct} />
        : <DomesticTab key="domestic" state={p.state} seat={seat} hand={hand} answering={null} canAct={p.canAct} onAct={p.onAct} onClose={p.onClose} />}
    </>
  );
}

/** A watcher has no hand to trade from, so for them there is no panel. */
export function CascoTradePanel(props: CascoTradePanelProps) {
  const { state, viewerSeat, initialTab, compact = false, onClose } = props;
  const own = getOwnHand(state, viewerSeat);
  if (own === null || viewerSeat === null) return null;
  const title = initialTab === 'counter' ? 'Counter-Offer' : 'Harbor Exchange';
  const body = <TradeBody {...props} seat={viewerSeat} own={own} />;
  return compact
    ? <CascoSheet name="trade" title={title} onClose={onClose}><div className="parchment rounded-[6px] p-2.5">{body}</div></CascoSheet>
    : <CascoDialog name="trade" title={title} width={680} onClose={onClose}>{body}</CascoDialog>;
}
