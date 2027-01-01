import { X } from 'lucide-react';
import type { CSSProperties } from 'react';
import { RelicArtworkSvg, ShoggothMoveIconSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { LOCATION_IDS, RELICS, SUMMONING_CARDS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type { GameState, LocationId, RelicId } from '../engine/types';
import { useEscape } from './RulesModal';
import { DreadPiles } from './TopAltarBar';
import { clueAccounts, dreadForecast, type DreadOutlook, type SummoningLedger } from './tacticalCues';

export type LedgerTab = 'summoning' | 'player';

export interface DeckLedgerModalProps {
  readonly tab: LedgerTab;
  readonly onTab: (tab: LedgerTab) => void;
  readonly ledger: SummoningLedger;
  /** Summoning cards revealed each turn. */
  readonly rate: number;
  readonly table: Pick<GameState, 'difficulty' | 'investigators' | 'playerDiscard' | 'removedRelics'>;
  readonly dread: DreadOutlook;
  readonly onClose: () => void;
}

const HOT: CSSProperties = { background: 'linear-gradient(180deg,#b3331f,#7c1a1a)', color: '#fff0dc' };
const DISCARD: CSSProperties = { background: '#1f5a47', color: '#dcffef' };
const DEEP: CSSProperties = { background: 'rgb(90 62 28 / .22)', color: '#3a2b18' };
const pill = 'flex-none whitespace-nowrap rounded-[2px] px-1.5 text-[12.5px] font-semibold leading-[18px]';
const plural = (n: number, noun: string) => `${n} ${noun}${n === 1 ? '' : 's'}`;

function PlaceRow({ id, ledger }: { id: LocationId; ledger: SummoningLedger }) {
  const place = ledger.places[id];
  const card = SUMMONING_CARDS[id];
  const hot = place.kind === 'hot';
  return (
    <li data-place={place.kind} className="flex h-[28px] items-center gap-1.5 rounded-[2px] pl-2 pr-1 text-[15px] narrow:text-[14.5px]" style={hot ? { background: 'rgb(179 51 31 / .17)', fontWeight: 600, boxShadow: 'inset 2px 0 0 #b3331f' } : undefined}>
      <span className="min-w-0 flex-1 truncate">{card.locationName}</span>
      {card.hasShoggothMove && <ShoggothMoveIconSvg size={19} className="flex-none" />}
      <span className={pill} style={hot ? HOT : place.kind === 'discard' ? DISCARD : DEEP}>{hot ? (ledger.waves.length > 1 ? `Hot, wave ${place.wave}` : 'Hot') : place.kind === 'discard' ? 'Discard' : 'Deep'}</span>
    </li>
  );
}

function SummoningWaves({ ledger, rate }: { ledger: SummoningLedger; rate: number }) {
  const { icons, size, source } = ledger.nextDraw;
  const layers = [...ledger.waves.map((w, i) => ({ key: `w${i}`, label: ledger.waves.length > 1 ? `Wave ${i + 1}` : 'Hot Top-Deck', n: w.length, style: HOT })), ...(ledger.deep.length > 0 ? [{ key: 'deep', label: 'Deep Deck', n: ledger.deep.length, style: { background: '#8f7a52', color: '#1c130b' } }] : [])];
  return (
    <>
      <div className="flex items-stretch gap-5 phone:flex-col phone:gap-2.5">
        <div data-move-odds className="flex flex-none items-center gap-3 rounded-[3px] px-4 py-2.5" style={{ background: '#1a1814', color: '#f3e6c6', boxShadow: 'inset 0 0 0 1.5px #8d6d30' }}>
          <ShoggothMoveIconSvg size={42} />
          <div className="leading-tight"><div className="num text-[22px] font-semibold text-[#b6f2cd]">{icons} / {size}<span className="ml-2 text-[15px] text-[#dcc899]">{size > 0 ? Math.round((100 * icons) / size) : 0}%</span></div><div className="text-[14px]">Next draw moves every Shoggoth</div></div>
        </div>
        <div className="flex min-w-0 flex-1 flex-col justify-center gap-1.5">
          <div className="flex h-[30px] gap-[3px]" role="img" aria-label={`Summoning deck from the top: ${layers.map((l) => `${l.label}, ${l.n}`).join('; ')}`}>
            {layers.map((l) => <div key={l.key} className="flex min-w-[74px] items-center justify-center gap-1.5 overflow-hidden whitespace-nowrap rounded-[2px] px-2 text-[13.5px] font-semibold" style={{ flex: `${l.n} 1 0`, ...l.style }}>{l.label}<span className="num text-[13px]">{l.n}</span></div>)}
            {layers.length === 0 && <div className="flex flex-1 items-center justify-center rounded-[2px] border border-dashed border-[#241b13]/50 text-[14px] italic">Empty. The discard reshuffles on the next draw.</div>}
          </div>
          <p className="text-[15px] leading-[19px]">
            {source === 'hot' ? <>Top of the deck at left. The next {plural(Math.min(rate, size), 'reveal')} can only be Hot locations.</> : source === 'deep' ? <>No wave is on top. The next card is one of {size} never drawn.</> : 'The next draw comes from the reshuffled discard.'} Discarded locations are safe until the next Dread Rising.
          </p>
        </div>
      </div>
      <div className="mt-4 grid grid-cols-4 gap-4 narrow:gap-3 short:mt-3 phone:grid-cols-1 lying:grid-cols-2">
        {TOWN_IDS.map((town) => (
          <section key={town}>
            <div className="flex items-center gap-2 border-b-2 pb-1.5" style={{ borderColor: TOWNS[town].accentHex }}><TownEmblemSvg town={town} size={32} /><h3 className="font-display text-[16px] font-bold leading-tight">{TOWNS[town].name}</h3></div>
            <ul className="mt-1.5 space-y-0.5">{LOCATION_IDS.filter((id) => SUMMONING_CARDS[id].town === town).map((id) => <PlaceRow key={id} id={id} ledger={ledger} />)}</ul>
          </section>
        ))}
      </div>
      {!ledger.traced && <p className="mt-3 text-[14px] italic leading-[17px] text-[#7a2c24]">This Chronicle begins mid-game, so a Deep location may have been drawn and reshuffled before it.</p>}
    </>
  );
}

function PlayerDiscard({ table, dread }: Pick<DeckLedgerModalProps, 'table' | 'dread'>) {
  const [first, ...rest] = dreadForecast(dread);
  const tossed = table.playerDiscard.flatMap((c) => (c.kind === 'relic' ? [c.relicId] : []));
  const relics: readonly RelicId[] = [...new Set([...table.removedRelics, ...tossed])];
  const accounts = clueAccounts(table);
  return (
    <>
      <div className="grid grid-cols-4 gap-4 narrow:gap-3 phone:grid-cols-2 lying:grid-cols-4">
        {accounts.map((a) => {
          const { accentHex, name } = TOWNS[a.town];
          const parts = [
            { label: 'In Hands', n: a.inHands, style: { background: accentHex } },
            { label: 'Discarded', n: a.discarded, style: { background: '#4a3a26' } },
            { label: 'Unseen in Deck', n: a.unseen, style: { background: 'repeating-linear-gradient(135deg,#d9c69c 0 4px,#c4ae80 4px 8px)' } },
          ];
          return (
            <section key={a.town} data-clue-account={a.town}>
              <div className="flex items-center gap-2 border-b-2 pb-1.5" style={{ borderColor: accentHex }}><TownEmblemSvg town={a.town} size={32} /><h3 className="font-display text-[16px] font-bold leading-tight">{name}</h3><span className="num ml-auto text-[13.5px]">{a.total} Clues</span></div>
              <div className="mt-2 flex h-[20px] gap-[2px] overflow-hidden rounded-[2px]" style={{ boxShadow: '0 0 0 1px #241b13' }}>{parts.filter((p) => p.n > 0).map((p) => <div key={p.label} style={{ flex: p.n, ...p.style }} />)}</div>
              <dl className="mt-2 space-y-1">{parts.map((p) => <div key={p.label} className="flex items-center gap-2 text-[15px] leading-[19px]"><span className="h-[12px] w-[12px] flex-none rounded-[2px]" style={{ ...p.style, boxShadow: '0 0 0 1px #241b13' }} /><dt className="flex-1">{p.label}</dt><dd className="num text-[16px] font-semibold">{p.n}</dd></div>)}</dl>
            </section>
          );
        })}
      </div>
      <div className="mt-5 grid grid-cols-[1fr_1fr_286px] gap-5 phone:grid-cols-1 phone:gap-3.5 border-t border-[#241b13]/30 pt-4 short:mt-4 short:pt-3">
        <section>
          <h3 className="font-display text-[15px] font-bold">Discarded Clues</h3>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {accounts.filter((a) => a.discarded > 0).map((a) => <span key={a.town} className="flex items-center gap-1.5 rounded-[3px] bg-white/30 py-[3px] pl-1.5 pr-2 text-[14.5px] font-semibold" style={{ boxShadow: `inset 0 0 0 1.5px ${TOWNS[a.town].accentHex}` }}><TownEmblemSvg town={a.town} size={20} />{TOWNS[a.town].name}<span className="num text-[13.5px]">×{a.discarded}</span></span>)}
            {accounts.every((a) => a.discarded === 0) && <span className="text-[15px] italic">None yet</span>}
          </div>
        </section>
        <section>
          <h3 className="font-display text-[15px] font-bold">Relics out of play</h3>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {relics.map((id) => <span key={id} title={RELICS[id].rulesText} className="flex items-center gap-1.5 rounded-[3px] bg-white/30 py-[3px] pl-1.5 pr-2 text-[14.5px] font-semibold" style={{ boxShadow: 'inset 0 0 0 1.5px #8d6d30' }}><RelicArtworkSvg relicId={id} size={21} />{RELICS[id].name}</span>)}
            {relics.length === 0 && <span className="text-[15px] italic">None yet</span>}
          </div>
        </section>
        <section>
          <h3 className="mb-2 font-display text-[15px] font-bold">Dread Rising, <span className="num">{dread.drawn} / 4</span> drawn</h3>
          <DreadPiles dread={dread} height={18} />
          <p className="mt-1.5 text-[15px] leading-[19px]"><b>{first}</b>{rest.map((line) => <span key={line} className="block">{line}</span>)}</p>
        </section>
      </div>
    </>
  );
}

const TABS: readonly { readonly id: LedgerTab; readonly label: string }[] = [{ id: 'summoning', label: 'Summoning Waves' }, { id: 'player', label: 'Player Discard' }];

/** Both decks, accounted for from public information alone. */
export function DeckLedgerModal({ tab, onTab, ledger, rate, table, dread, onClose }: DeckLedgerModalProps) {
  useEscape(onClose);
  return (
    <div className="absolute inset-0 z-[80] flex items-center justify-center bg-[#050302]/75 p-6 short:p-4 phone:px-1.5 phone:pb-[max(6px,env(safe-area-inset-bottom))] phone:pt-[max(6px,env(safe-area-inset-top))]" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Deck ledger" onClick={(e) => e.stopPropagation()} className="parchment a-rise flex max-h-full w-[1060px] max-w-full flex-col rounded-[4px] p-6 short:p-5 phone:max-h-[min(100%,92dvh)] phone:p-3" style={{ border: '3px solid #8d6d30', boxShadow: '0 30px 80px rgb(0 0 0 / .8)' }}>
        <div className="flex flex-none items-end gap-5 border-b-2 border-[#241b13] phone:flex-wrap phone:items-center phone:justify-between phone:gap-x-2 phone:gap-y-0">
          <h2 className="pb-2.5 font-display text-[24px] font-bold leading-none phone:pb-0 phone:text-[19px]">Deck Ledger</h2>
          <div className="ml-auto flex gap-1 phone:order-last phone:ml-0 phone:w-full phone:[&>button]:flex-1 phone:[&>button]:px-2" role="tablist" aria-label="Deck">
            {TABS.map((t) => <button key={t.id} type="button" role="tab" aria-selected={t.id === tab} data-ledger-tab={t.id} onClick={() => onTab(t.id)} className="whitespace-nowrap rounded-t-[3px] px-5 py-2 font-display text-[14.5px] font-bold" style={t.id === tab ? { background: '#241b13', color: '#f3dda0' } : { background: 'rgb(90 62 28 / .16)' }}>{t.label}</button>)}
          </div>
          <button type="button" onClick={onClose} aria-label="Close" className="mb-1.5 rounded p-1.5 hover:bg-black/10 phone:-mr-1 phone:mb-0 phone:flex phone:items-center phone:justify-center"><X size={22} /></button>
        </div>
        <div className="scroll-brass -mx-1 mt-3 min-h-0 flex-1 overflow-y-auto px-1 py-1 short:mt-2" role="tabpanel">
          {tab === 'summoning' ? <SummoningWaves ledger={ledger} rate={rate} /> : <PlayerDiscard table={table} dread={dread} />}
        </div>
      </div>
    </div>
  );
}
