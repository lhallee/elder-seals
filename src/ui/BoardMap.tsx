import { useMemo, useState } from 'react';
import {
  BusStopBadgeSvg, CultistTokenSvg, GateSigilSvg, InvestigatorPawnSvg, LOCATION_GLYPH, MaineNauticalBackdropSvg,
  SanctuaryBadgeSvg, ShoggothTokenSvg, StartStationBadgeSvg, TOWN_SECONDARY, TownEmblemSvg, type GateSigilStatus,
} from '../assets/svgArtwork';
import { BOARD_EDGES, BOARD_TOPOLOGY, INVESTIGATORS, LOCATION_IDS, LOCATIONS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type { BoardEdge, GateState, InvestigatorId, LocationId, LocationState, TownId } from '../engine/types';
import { LABEL_HEIGHT, NODE_LAYOUT, TOWN_TITLE_OFFSET, edgePath, labelWidth, nodeRadius, routePath } from './boardLayout';

export type TravelMode = 'walk' | 'bus' | 'gate' | 'target';

export interface BoardPawn {
  readonly id: InvestigatorId;
  readonly locationId: LocationId;
  readonly isInsane: boolean;
}

export interface BoardSpotlight {
  readonly locations: readonly LocationId[];
  readonly route?: readonly LocationId[];
  readonly towns?: readonly TownId[];
  /** `plan` lights a place in brass while the party weighs it up. Events keep the alarm red. */
  readonly tone?: 'alarm' | 'plan';
}

export interface BoardMapProps {
  readonly locations: Readonly<Record<LocationId, LocationState>>;
  readonly gates: Readonly<Record<TownId, GateState>>;
  readonly pawns: readonly BoardPawn[];
  readonly activeInvestigatorId?: InvestigatorId | null;
  /** Legal destinations for the armed action. */
  readonly reachable?: readonly LocationId[];
  readonly travelMode?: TravelMode | null;
  readonly travelFrom?: LocationId | null;
  /** Middle stop of each two-step walk, so its path follows the roads. */
  readonly travelVia?: Readonly<Partial<Record<LocationId, LocationId>>>;
  /** Event Theater spotlight. */
  readonly spotlight?: BoardSpotlight | null;
  readonly focusLocation?: LocationId | null;
  readonly onLocationClick?: (id: LocationId) => void;
}

const gateStatus = (gate: GateState): GateSigilStatus => (gate.warded ? 'warded' : gate.sealed ? 'sealed' : 'open');

function EdgeInk({ edge, index }: { edge: BoardEdge; index: number }) {
  const d = edgePath(edge);
  const a = LOCATIONS[edge.from].coords;
  const b = LOCATIONS[edge.to].coords;
  const id = `edge-${index}`;
  if (edge.routeStyle === 'sea_route') {
    return (
      <g fill="none" data-edge={`${edge.from}|${edge.to}`}>
        <path id={id} d={d} stroke="#0a1922" strokeWidth="7" opacity=".55" />
        <path d={d} stroke="#f1e2bd" strokeWidth="2.600" strokeDasharray="11 7" />
        <path d={d} stroke="#f1e2bd" strokeWidth=".7" opacity=".6" transform="translate(0 4)" />
        <text fontSize="9" fill="#f3dda0" fontFamily="var(--font-body)" fontWeight="600" letterSpacing=".5"><textPath href={`#${id}`} startOffset="7%">› › ›</textPath></text>
        <text dy="13" fontSize="11.500" fill="#f3e6c4" fontFamily="var(--font-body)" fontStyle="italic" fontWeight="600" letterSpacing=".6">
          <textPath href={`#${id}`} startOffset="24%">{edge.routeLabel}</textPath>
        </text>
        {[0.17, 0.62, 0.86].map((t) => <SeaChevron key={t} edge={edge} t={t} />)}
      </g>
    );
  }
  // Labels always read left to right, whichever way the edge was declared.
  const flip = a.x > b.x || (Math.abs(a.x - b.x) < 24 && a.y < b.y);
  const angle = (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI + (flip ? 180 : 0);
  const label = edge.routeLabel && (
    <text
      transform={`translate(${(a.x + b.x) / 2} ${(a.y + b.y) / 2}) rotate(${angle}) translate(0 -18)`}
      textAnchor="middle" fontSize="10" fontWeight="600" fontStyle="italic" fill="#3a1f10" stroke="#e6d6b0" strokeWidth="2.600" paintOrder="stroke" fontFamily="var(--font-body)"
    >
      <tspan x="0">{edge.routeLabel.slice(0, edge.routeLabel.indexOf(' '))}</tspan>
      <tspan x="0" dy="10">{edge.routeLabel.slice(edge.routeLabel.indexOf(' ') + 1)}</tspan>
    </text>
  );
  if (edge.routeStyle === 'rail') {
    return (
      <g fill="none" data-edge={`${edge.from}|${edge.to}`}>
        <path d={d} stroke="#3b2412" strokeWidth="11" strokeDasharray="2.400 4.600" /><path d={d} stroke="#241b13" strokeWidth="6" /><path d={d} stroke="#d3bf8e" strokeWidth="3.200" /><path d={d} stroke="#3b2412" strokeWidth="3.200" strokeDasharray="2.400 4.600" />
        {label}
      </g>
    );
  }
  return (
    <g fill="none" strokeLinecap="round" data-edge={`${edge.from}|${edge.to}`}>
      <path d={d} stroke="#241b13" strokeWidth={edge.crossTown ? 7.400 : 6} /><path d={d} stroke={edge.crossTown ? '#e8b96a' : '#f4e7c6'} strokeWidth={edge.crossTown ? 4.400 : 3.400} />
      {edge.crossTown && <path d={d} stroke="#7a2c24" strokeWidth="1.300" strokeDasharray="7 5" />}
      {label}
    </g>
  );
}

function SeaChevron({ edge, t }: { edge: BoardEdge; t: number }) {
  const pts = [LOCATIONS[edge.from].coords, ...(edge.waypoints ?? []), LOCATIONS[edge.to].coords];
  const span = t * (pts.length - 1);
  const i = Math.floor(span);
  const [a, b] = [pts[i]!, pts[i + 1] ?? pts[i]!];
  const at = (k: number) => {
    const p0 = pts[Math.max(0, i - 1)]!;
    const p3 = pts[Math.min(pts.length - 1, i + 2)]!;
    const f = (w: number, x: number, y: number, z: number) => 0.5 * (2 * x + (y - w) * k + (2 * w - 5 * x + 4 * y - z) * k * k + (3 * x - w - 3 * y + z) * k * k * k);
    return { x: f(p0.x, a.x, b.x, p3.x), y: f(p0.y, a.y, b.y, p3.y) };
  };
  const [p, q] = [at(span - i), at(Math.min(1, span - i + 0.05))];
  const angle = (Math.atan2(q.y - p.y, q.x - p.x) * 180) / Math.PI;
  return <path d="M-6-6L4 0-6 6-3 0Z" fill="#d9b563" stroke="#0a1922" strokeWidth="1" transform={`translate(${p.x} ${p.y}) rotate(${angle})`} />;
}

function Medallion({ id, gate }: { id: LocationId; gate: GateState | undefined }) {
  const loc = LOCATIONS[id];
  const town = TOWNS[loc.town];
  const r = nodeRadius(id);
  const { x, y } = loc.coords;
  return (
    <g>
      <circle cx={x + 1.500} cy={y + 3} r={r + 1.500} fill="#120b05" opacity=".5" />
      {gate ? (
        <GateSigilSvg status={gateStatus(gate)} cx={x} cy={y} size={r * 2.100} />
      ) : (
        <g transform={`translate(${x} ${y})`}>
          <circle r={r} fill="url(#es-brass)" stroke="#1b1206" strokeWidth="1.200" /><circle r={r - 2.600} fill={town.accentHex} stroke="#1b1206" strokeWidth=".9" />
          {Array.from({ length: 12 }, (_, i) => <path key={i} d={`M0${-(r - 3)}V${-(r - 5.600)}`} stroke="#fff2cf" strokeWidth="1.100" opacity=".75" transform={`rotate(${i * 30})`} />)}
          <circle r={r - 6} fill="url(#es-parch)" stroke={TOWN_SECONDARY[loc.town]} strokeWidth="1.300" />
          <path d={LOCATION_GLYPH[id]} fill="none" stroke="#241b13" strokeWidth="1.600" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      )}
      {loc.isBusStop && <BusStopBadgeSvg cx={x + r * 0.74} cy={y + r * 0.74} size={17} />}
      {loc.isSanctuary && <SanctuaryBadgeSvg cx={x - r * 0.74} cy={y + r * 0.74} size={17} />}
      {loc.isStart && <StartStationBadgeSvg cx={x - r * 0.74} cy={y + r * 0.74} size={17} />}
    </g>
  );
}

function LabelPill({ id, hot }: { id: LocationId; hot: boolean }) {
  const loc = LOCATIONS[id];
  const [dx, dy] = NODE_LAYOUT[id].label;
  const w = labelWidth(loc.name);
  const [x, y] = [loc.coords.x + dx, loc.coords.y + dy];
  const h = LABEL_HEIGHT;
  return (
    <g transform={`translate(${x} ${y})`} data-label={id}>
      <path d={`M${-w / 2} ${-h / 2}H${w / 2}L${w / 2 - 4} 0 ${w / 2} ${h / 2}H${-w / 2}L${-w / 2 + 4} 0Z`} fill={hot ? '#fff3cf' : '#f1e6cb'} stroke="#241b13" strokeWidth="1.100" />
      <path d={`M${-w / 2 + 6} ${h / 2 - 2.200}H${w / 2 - 6}`} stroke={TOWNS[loc.town].accentHex} strokeWidth="1.700" />
      <text y="3.300" textAnchor="middle" fontSize="12.400" fontWeight="600" fill="#1c130b" fontFamily="var(--font-body)">{loc.name}</text>
    </g>
  );
}

function TownTitle({ id, warded }: { id: TownId; warded: boolean }) {
  const t = TOWNS[id];
  const [ox, oy] = TOWN_TITLE_OFFSET[id];
  return (
    <g transform={`translate(${t.labelPosition.x + ox} ${t.labelPosition.y + oy})`} data-town={id}>
      {warded && <ellipse rx="86" ry="22" cy="-3" fill="url(#es-halo-ward)" className="a-glow" />}
      <TownEmblemSvg town={id} cx={-t.name.length * 6.6 - 19} cy={0} size={27} />
      <text textAnchor="middle" x="4" fontSize="16.5" fontWeight="700" letterSpacing="1.8" fill="#1f140a" stroke="#eadab4" strokeWidth="3.200" paintOrder="stroke" fontFamily="var(--font-display)">{t.name.toUpperCase()}</text>
      <text textAnchor="middle" x="4" y="11.500" fontSize="10" fontWeight="600" fontStyle="italic" fill="#3e2412" stroke="#eadab4" strokeWidth="2.400" paintOrder="stroke" fontFamily="var(--font-body)">{t.region}</text>
    </g>
  );
}

function Inspector({ id, props }: { id: LocationId; props: BoardMapProps }) {
  const loc = LOCATIONS[id];
  const town = TOWNS[loc.town];
  const state = props.locations[id];
  const gate = loc.isGate ? props.gates[loc.town] : undefined;
  const here = props.pawns.filter((p) => p.locationId === id);
  const { x, y } = loc.coords;
  const w = 226;
  const h = 128;
  const px = x > 500 ? x - w - 58 : x + 58;
  const py = Math.max(6, Math.min(694 - h, y - h / 2));
  const facts = [
    gate && (gate.warded ? 'Gate sealed and warded: nothing new may appear in this town.' : gate.sealed ? 'Gate sealed.' : 'Open Gate. Shoggoths are drawn here.'),
    loc.isBusStop && 'Bus Stop.',
    loc.isStart && 'All investigators begin here.',
    loc.isSanctuary && 'Sanctuary for a cured mind.',
    loc.hasShoggothMoveIcon && 'Its Summoning card moves Shoggoths.',
  ].filter(Boolean);
  return (
    <foreignObject x={px} y={py} width={w} height={h + 40} style={{ pointerEvents: 'none', overflow: 'visible' }}>
      <div className="parchment a-rise rounded-[3px] p-2.5" style={{ border: '2px solid #8d6d30', boxShadow: '0 8px 22px rgb(0 0 0 / .6)' }}>
        <div className="flex items-center gap-2">
          <TownEmblemSvg town={loc.town} size={30} />
          <div><div className="font-display text-[14px] font-bold leading-tight">{loc.name}</div><div className="text-[12px] italic" style={{ color: TOWN_SECONDARY[loc.town] }}>{town.name}, {town.region}</div></div>
        </div>
        <div className="rule-ink my-1.5" />
        <div className="text-[13px] font-medium leading-snug">
          Cultists {state.cultists} of 3{state.cultists === 3 ? '. The next one awakens an Old One.' : ''}{state.shoggoths > 0 ? `, Shoggoths ${state.shoggoths}` : ''}
          {here.length > 0 && <div>{here.map((p) => INVESTIGATORS[p.id].name).join(', ')}</div>}
          <div className="text-[12.5px] italic opacity-80">{facts.join(' ')}</div>
        </div>
      </div>
    </foreignObject>
  );
}

/** Bus arcs, Gate ley lines and road traces from the traveller to every legal destination. */
function TravelLines({ from, to, mode, via, hovered }: { from: LocationId; to: readonly LocationId[]; mode: TravelMode; via: NonNullable<BoardMapProps['travelVia']>; hovered: LocationId | null }) {
  const a = LOCATIONS[from].coords;
  const crowded = to.length > 7;
  const aimed = hovered !== null && to.includes(hovered);
  return (
    <g fill="none" pointerEvents="none" strokeLinecap="round" data-travel={mode}>
      {[...to].sort((x) => (x === hovered ? 1 : -1)).map((id) => {
        const b = LOCATIONS[id].coords;
        const span = Math.hypot(b.x - a.x, b.y - a.y);
        const stop = via[id];
        const d = mode === 'walk' || mode === 'target' ? routePath(stop ? [from, stop, id] : [from, id])
          : mode === 'gate' ? `M${a.x} ${a.y}Q${(a.x + b.x) / 2 + (b.y - a.y) * 0.1} ${(a.y + b.y) / 2 - (b.x - a.x) * 0.1} ${b.x} ${b.y}`
            : `M${a.x} ${a.y}Q${(a.x + b.x) / 2} ${(a.y + b.y) / 2 - Math.min(96, span * 0.26)} ${b.x} ${b.y}`;
        const strength = id === hovered ? 1 : aimed ? 0.28 : crowded ? 0.85 : 1;
        if (mode === 'gate') {
          return (
            <g key={id} opacity={strength}>
              <path d={d} stroke="#7a2fe0" strokeWidth="20" opacity=".34" className="a-glow" /><path d={d} stroke="#2a0f52" strokeWidth="8.500" opacity=".8" />
              <path d={d} stroke="#c58bff" strokeWidth="5" /><path d={d} stroke="#ffe9ad" strokeWidth="2" strokeDasharray="14 7 3 7" className="a-dash" />
              {[0, 0.5].map((t) => <path key={t} d="M0-7L5 0 0 7-5 0Z" fill="#ffe9ad" stroke="#4b1f86" strokeWidth="1.300"><animateMotion dur="2.800s" begin={`${-t * 2.8}s`} repeatCount="indefinite" path={d} /></path>)}
            </g>
          );
        }
        const bus = mode === 'bus';
        return (
          <g key={id} opacity={strength}>
            {bus && !crowded && <path d={d} stroke="#ffb02e" strokeWidth="13" opacity=".3" className="a-glow" />}
            {bus && id === hovered && <path d={d} stroke="#ffb02e" strokeWidth="15" opacity=".45" />}
            <path d={d} stroke={mode === 'target' ? '#0b3b30' : '#3f2705'} strokeWidth={bus ? (crowded ? 4.6 : 6) : 8} opacity=".62" />
            <path d={d} stroke={MODE_INK[mode]} strokeWidth={bus ? (crowded ? 2.6 : 3.2) : 3.600} strokeDasharray="10 7" className="a-dash" />
          </g>
        );
      })}
    </g>
  );
}

const MODE_INK: Readonly<Record<TravelMode, string>> = { walk: '#ffe08a', bus: '#ffcf62', gate: '#d98bff', target: '#7fffd0' };

export function BoardMap(props: BoardMapProps) {
  const { locations, gates, pawns, activeInvestigatorId, reachable = [], travelMode = null, travelFrom = null, travelVia = {}, spotlight = null, focusLocation = null, onLocationClick } = props;
  const [hovered, setHovered] = useState<LocationId | null>(null);
  const hot = useMemo(() => new Set(reachable), [reachable]);
  const lit = new Set(spotlight?.locations ?? []);
  const planning = spotlight?.tone === 'plan';
  const ink = MODE_INK[travelMode ?? 'walk'];
  const route = spotlight?.route && spotlight.route.length > 1 ? routePath(spotlight.route) : '';
  // While aiming, a lit destination shows its own arc instead of a card that would cover the others.
  const inspected = hovered !== null && travelMode !== null && hot.has(hovered) ? null : hovered ?? focusLocation;

  return (
    <svg viewBox={`0 0 ${BOARD_TOPOLOGY.width} ${BOARD_TOPOLOGY.height}`} preserveAspectRatio="xMidYMid meet" className="block h-full w-full" style={{ overflow: 'visible' }} role="group" aria-label="Chart of the Maine coast with 24 locations">
      <defs><radialGradient id="es-halo-plan"><stop offset="0" stopColor="#ffe9a8" stopOpacity=".85" /><stop offset=".55" stopColor="#f0b84a" stopOpacity=".38" /><stop offset="1" stopColor="#f0b84a" stopOpacity="0" /></radialGradient><marker id="es-arrow" viewBox="0 0 12 12" refX="7" refY="6" markerWidth="4.200" markerHeight="4.200" orient="auto-start-reverse"><path d="M0 0L12 6 0 12 3 6Z" fill="#ffd6e6" stroke="#5a0f3a" strokeWidth=".8" /></marker></defs>
      <MaineNauticalBackdropSvg />

      {TOWN_IDS.filter((t) => gates[t].warded).map((t) => {
        const own = LOCATION_IDS.filter((id) => LOCATIONS[id].town === t).map((id) => LOCATIONS[id].coords);
        const cx = own.reduce((s, p) => s + p.x, 0) / own.length;
        const cy = own.reduce((s, p) => s + p.y, 0) / own.length;
        return <ellipse key={t} cx={cx} cy={cy + 6} rx="205" ry="138" fill="rgb(84 200 160 / .1)" stroke="#dffff2" strokeWidth="1.800" strokeDasharray="2 7" className="a-glow" pointerEvents="none" />;
      })}
      {(spotlight?.towns ?? []).map((t) => <ellipse key={t} cx={LOCATIONS[TOWNS[t].gateLocationId].coords.x} cy={LOCATIONS[TOWNS[t].gateLocationId].coords.y} rx="150" ry="110" {...(planning ? { fill: 'url(#es-halo-plan)' } : { fill: 'url(#es-halo-red)', opacity: 0.5 })} className="a-glow" pointerEvents="none" />)}

      <g pointerEvents="none">{BOARD_EDGES.map((edge, i) => <EdgeInk key={`${edge.from}-${edge.to}`} edge={edge} index={i} />)}</g>
      {travelFrom && travelMode && <TravelLines from={travelFrom} to={reachable} mode={travelMode} via={travelVia} hovered={hovered} />}
      <g pointerEvents="none">{TOWN_IDS.map((id) => <TownTitle key={id} id={id} warded={gates[id].warded} />)}</g>

      {route && (
        <g fill="none" pointerEvents="none">
          <path d={route} stroke="#4b1f86" strokeWidth="15" opacity=".5" className="a-glow" /><path d={route} stroke="#ff4f7d" strokeWidth="7" />
          <path d={route} stroke="#ffe0ec" strokeWidth="2.800" strokeDasharray="10 6" className="a-dash" markerEnd="url(#es-arrow)" />
        </g>
      )}

      {LOCATION_IDS.map((id) => {
        const loc = LOCATIONS[id];
        const { x, y } = loc.coords;
        const r = nodeRadius(id);
        const gate = loc.isGate ? gates[loc.town] : undefined;
        return (
          <g
            key={id}
            data-node={id}
            tabIndex={0}
            role="button"
            aria-label={`${loc.name}, ${TOWNS[loc.town].name}. ${locations[id].cultists} Cultists, ${locations[id].shoggoths} Shoggoths.`}
            style={{ cursor: 'pointer', outline: 'none' }}
            onMouseEnter={() => setHovered(id)}
            onMouseLeave={() => setHovered(null)}
            onFocus={() => setHovered(id)}
            onBlur={() => setHovered(null)}
            onClick={() => onLocationClick?.(id)}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onLocationClick?.(id); } }}
          >
            {hot.has(id) && <g transform={`translate(${x} ${y})`} data-hot={id}><circle r={r + 8} fill={ink} opacity={travelMode ? 0.34 : 0.2} /><circle r={r + 5} fill="none" stroke="#241204" strokeWidth="5" opacity=".55" /><circle r={r + 5} fill="none" stroke={ink} strokeWidth={travelMode || hovered === id ? 3.4 : 2.2} className="a-pulse" /></g>}
            {lit.has(id) && <g transform={`translate(${x} ${y})`} data-lit={id}><circle r={r + 26} fill={planning ? 'url(#es-halo-plan)' : 'url(#es-halo-red)'} className="a-glow" /><circle r={r + 9} fill="none" stroke={planning ? '#ffe08a' : '#ff5f8d'} strokeWidth="4" className="a-pulse" /><circle r={r + 14} fill="none" stroke={planning ? '#8d6d30' : '#c79bff'} strokeWidth="2" strokeDasharray="12 7" className="a-spin-fast" /></g>}
            {inspected === id && <circle cx={x} cy={y} r={r + 4} fill="none" stroke="#fff3c9" strokeWidth="2.400" />}
            <Medallion id={id} gate={gate} />
            <LabelPill id={id} hot={hot.has(id) || inspected === id || hovered === id} />
          </g>
        );
      })}

      <g pointerEvents="none">
        {LOCATION_IDS.map((id) => {
          const { cultists, shoggoths } = locations[id];
          const { x, y } = LOCATIONS[id].coords;
          const slot = NODE_LAYOUT[id];
          const here = pawns.filter((p) => p.locationId === id);
          const step = here.length > 2 ? 15 : 21;
          return (
            <g key={id}>
              {cultists > 0 && <g data-token={`${id}:cultist`}><CultistTokenSvg count={cultists} cx={x + slot.cultists[0]} cy={y + slot.cultists[1]} size={cultists === 1 ? 33 : 38} /></g>}
              {shoggoths > 0 && <g data-token={`${id}:shoggoth`}><ShoggothTokenSvg count={shoggoths} cx={x + slot.shoggoth[0]} cy={y + slot.shoggoth[1]} size={43} /></g>}
              {here.map((p, i) => <g key={p.id} data-token={`${id}:${p.id}`}><InvestigatorPawnSvg id={p.id} isInsane={p.isInsane} isActive={p.id === activeInvestigatorId} cx={x + slot.pawns[0] + i * step * slot.pawnDir} cy={y + slot.pawns[1]} size={31} /></g>)}
            </g>
          );
        })}
      </g>
      {inspected && <Inspector id={inspected} props={props} />}
    </svg>
  );
}
