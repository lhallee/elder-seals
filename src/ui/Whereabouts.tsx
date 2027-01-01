import { HandHelping } from 'lucide-react';
import { BusStopBadgeSvg, GateSigilSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { computeShortestDistance } from '../engine/board';
import { LOCATIONS, TOWNS } from '../engine/catalog';
import type { GameState, InvestigatorState } from '../engine/types';

/** Where someone stands, measured from whoever holds the turn. */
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
