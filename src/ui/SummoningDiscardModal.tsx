import { X } from 'lucide-react';
import { ShoggothMoveIconSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { LOCATION_IDS, SUMMONING_CARDS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type { LocationId } from '../engine/types';
import { useEscape } from './RulesModal';

export interface SummoningDiscardModalProps { readonly discard: readonly LocationId[]; readonly deckCount: number; readonly onClose: () => void }

export function SummoningDiscardModal({ discard, deckCount, onClose }: SummoningDiscardModalProps) {
  useEscape(onClose);
  return (
    <div className="absolute inset-0 z-[80] flex items-center justify-center bg-[#050302]/75 p-6" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Summoning discard pile" onClick={(e) => e.stopPropagation()} className="parchment a-rise w-[920px] max-w-full rounded-[4px] p-7" style={{ border: '3px solid #8d6d30', boxShadow: '0 30px 80px rgb(0 0 0 / .8)' }}>
        <div className="flex items-start justify-between"><div><h2 className="font-display text-[25px] font-bold leading-none">Summoning Discard</h2><p className="mt-2 text-[16px]">{discard.length} cards discarded, {deckCount} still in the deck. A Dread Rising card puts these back on top.</p></div><button type="button" onClick={onClose} aria-label="Close" className="rounded p-1.5 hover:bg-black/10"><X size={24} /></button></div>
        <div className="mt-5 grid grid-cols-4 gap-4">
          {TOWN_IDS.map((town) => {
            const all = LOCATION_IDS.filter((id) => SUMMONING_CARDS[id].town === town);
            const out = all.filter((id) => discard.includes(id));
            const eyes = out.filter((id) => SUMMONING_CARDS[id].hasShoggothMove).length;
            return (
              <section key={town}>
                <div className="flex items-center gap-2 border-b-2 pb-2" style={{ borderColor: TOWNS[town].accentHex }}><TownEmblemSvg town={town} size={40} /><div><h3 className="font-display text-[16px] font-bold leading-tight">{TOWNS[town].name}</h3><div className="flex items-center gap-1 text-[14px]"><span className="num">{out.length}/{all.length}</span> seen, <ShoggothMoveIconSvg size={16} /><span className="num">{eyes}/2</span></div></div></div>
                <ul className="mt-2 space-y-1">{all.map((id) => { const seen = discard.includes(id); return <li key={id} className="flex h-[27px] items-center justify-between rounded-[2px] px-2 text-[15px]" style={seen ? { background: '#4a1024', color: '#ffe5d8', fontWeight: 600 } : { opacity: 0.62 }}>{SUMMONING_CARDS[id].locationName}{SUMMONING_CARDS[id].hasShoggothMove && <ShoggothMoveIconSvg size={20} />}</li>; })}</ul>
              </section>
            );
          })}
        </div>
      </div>
    </div>
  );
}
