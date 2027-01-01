import { Crosshair, Megaphone, Minus, Plus, X } from 'lucide-react';
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type FocusEvent, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react';
import {
  BusStopBadgeSvg, CultistTokenSvg, GateSigilSvg, InvestigatorPawnSvg, LOCATION_GLYPH, MaineNauticalBackdropSvg,
  SanctuaryBadgeSvg, ShoggothMoveIconSvg, ShoggothTokenSvg, StartStationBadgeSvg, TOWN_SECONDARY, TownEmblemSvg, type GateSigilStatus,
} from '../assets/svgArtwork';
import { BOARD_EDGES, INVESTIGATORS, LOCATION_IDS, LOCATIONS, TOWN_IDS, TOWNS } from '../engine/catalog';
import { computeShortestDistance } from '../engine/board';
import type { BoardEdge, GateState, InvestigatorId, InvestigatorState, LocationId, LocationState, TownId } from '../engine/types';
import type { BoardPing } from '../net';
import { CalloutChart, type CalloutFeed } from './FunCallouts';
import { CHART_BLEED, CHART_BOUNDS, CHART_VIEW, LABEL_HEIGHT, NODE_LAYOUT, edgePath, findEdge, labelWidth, nodeRadius, routePath } from './boardLayout';
import { chartFrame } from './mobileViewport';
import { entryRisk, shoggothRoute, walkActions, type RouteStep, type ShoggothRoute, type ThreatLens } from './tacticalCues';
import { SpawnCauseTag } from './SpawnCauseTag';
import { TAG_HEIGHT, tagBox, tagSpot, tagWidth, type PlacedCause } from './spawnCause';
import { useChartGestures } from './useChartGestures';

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
  /** Number of the event behind it, so two in one place still count as two. */
  readonly seq?: number;
}

/** What a phone adds to the board: a chart moved by touch, and a card for the place last tapped. */
export interface TouchBoard {
  readonly landscape: boolean;
  /** Offered on the card when the place tapped can be walked to at once. */
  readonly walkTo: ((id: LocationId) => void) | null;
  readonly onClosePeek: () => void;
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
  /** Whose journey the hover card measures: the investigator now acting. */
  readonly traveller?: InvestigatorState | null;
  /** The Caulked Iron Strongbox is holding off every Sanity roll. */
  readonly immune?: boolean;
  /** Lit while the Threat Lens is raised. */
  readonly lens?: ThreatLens | null;
  readonly pings?: readonly BoardPing[];
  readonly onPing?: (id: LocationId) => void;
  /** Pixels at the left edge lying under the Chronicle, which the hover card stays clear of. */
  readonly coveredLeft?: number;
  /** Set on a phone, where the chart pans and zooms. */
  readonly touch?: TouchBoard | null;
  /** What may earn a slash on the chart. */
  readonly callouts?: CalloutFeed | null;
  /** Why the token now in the spotlight came down, pinned beside its place. */
  readonly cause?: PlacedCause | null;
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
      transform={`translate(${(a.x + b.x) / 2} ${(a.y + b.y) / 2}) rotate(${angle}) translate(0 -20)`}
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

/** All 31 roads, rails and sea lanes. Nothing in play ever changes them, so they are drawn once and left alone. */
const StaticEdges = memo(function StaticEdges() {
  return <g pointerEvents="none">{BOARD_EDGES.map((edge, i) => <EdgeInk key={`${edge.from}-${edge.to}`} edge={edge} index={i} />)}</g>;
});

const Medallion = memo(function Medallion({ id, status }: { id: LocationId; status: GateSigilStatus | null }) {
  const loc = LOCATIONS[id];
  const town = TOWNS[loc.town];
  const r = nodeRadius(id);
  const { x, y } = loc.coords;
  return (
    <g>
      <circle cx={x + 1.500} cy={y + 3} r={r + 1.500} fill="#120b05" opacity=".5" />
      {status ? (
        <GateSigilSvg status={status} cx={x} cy={y} size={r * 2.100} />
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
});

const LabelPill = memo(function LabelPill({ id, hot, keep = false, echo = false }: { id: LocationId; hot: boolean; keep?: boolean; /** Drawn a second time over the first, so it goes unnamed. */ echo?: boolean }) {
  const loc = LOCATIONS[id];
  const [dx, dy] = NODE_LAYOUT[id].label;
  const w = labelWidth(loc.name);
  const [x, y] = [loc.coords.x + dx, loc.coords.y + dy];
  const h = LABEL_HEIGHT;
  return (
    <g transform={`translate(${x} ${y})`} {...(echo ? {} : { 'data-label': id, 'data-keep': keep || undefined })}><g className="map-label">
      <path d={`M${-w / 2} ${-h / 2}H${w / 2}L${w / 2 - 4} 0 ${w / 2} ${h / 2}H${-w / 2}L${-w / 2 + 4} 0Z`} fill={hot ? '#fff3cf' : '#f1e6cb'} stroke="#241b13" strokeWidth="1.100" />
      <path d={`M${-w / 2 + 6} ${h / 2 - 2.200}H${w / 2 - 6}`} stroke={TOWNS[loc.town].accentHex} strokeWidth="1.700" />
      <text y="3.300" textAnchor="middle" fontSize="12.400" fontWeight="600" fill="#1c130b" fontFamily="var(--font-body)">{loc.name}</text>
    </g></g>
  );
});

const TownTitle = memo(function TownTitle({ id, warded }: { id: TownId; warded: boolean }) {
  const t = TOWNS[id];
  return (
    <g transform={`translate(${t.labelPosition.x} ${t.labelPosition.y})`} data-town={id}><g className="map-town">
      {warded && <ellipse rx="86" ry="22" cy="-3" fill="url(#es-halo-ward)" opacity=".8" />}
      <TownEmblemSvg town={id} cx={-t.name.length * 6.6 - 19} cy={0} size={27} />
      <text textAnchor="middle" x="4" fontSize="16.5" fontWeight="700" letterSpacing="1.8" fill="#1f140a" stroke="#eadab4" strokeWidth="3.200" paintOrder="stroke" fontFamily="var(--font-display)">{t.name.toUpperCase()}</text>
      <text className="map-region" textAnchor="middle" x="4" y="11.500" fontSize="10" fontWeight="600" fontStyle="italic" fill="#3e2412" stroke="#eadab4" strokeWidth="2.400" paintOrder="stroke" fontFamily="var(--font-body)">{t.region}</text>
    </g></g>
  );
});

const CRIMSON = '#9c1530';

/** How far the acting investigator is, in roads and in the strides their role allows. */
function journeyNote(id: LocationId, mover: InvestigatorState): string | null {
  const roads = computeShortestDistance(mover.locationId, id);
  if (roads === 0) return null;
  const away = `${roads} road${roads === 1 ? '' : 's'} away`;
  if (mover.id === 'chauffeur') {
    const walks = walkActions(mover.locationId, id, mover);
    const stride = mover.isInsane ? 'exactly 2 each' : '1 or 2 each';
    return `${away}, ${walks === null ? 'out of reach on foot' : `${walks} Walk action${walks === 1 ? '' : 's'}`} (${stride})`;
  }
  if (mover.id === 'correspondent' && !mover.isInsane && LOCATIONS[id].isBusStop) return `${away}, or 1 action by free hop from ${LOCATIONS[mover.locationId].isBusStop ? 'this' : 'any'} Bus Stop`;
  return away;
}

/** One card at one size on every screen. It sits over the chart rather than in it, so it never shrinks with it. */
function Inspector({ id, props, route, box, brief }: { id: LocationId; props: BoardMapProps; route: ShoggothRoute | null; box: { readonly w: number; readonly h: number }; brief: boolean }) {
  const card = useRef<HTMLDivElement>(null);
  const loc = LOCATIONS[id];
  const town = TOWNS[loc.town];
  const { cultists, shoggoths } = props.locations[id];
  const gate = loc.isGate ? props.gates[loc.town] : undefined;
  const mover = props.traveller ?? null;
  const here = props.pawns.filter((p) => p.locationId === id);
  const risk = mover && mover.locationId !== id ? entryRisk(id, props.locations, mover, props.immune ?? false) : 'none';
  const scale = Math.min(box.w / CHART_VIEW.width, box.h / CHART_VIEW.height);
  const x = (box.w - CHART_VIEW.width * scale) / 2 + (loc.coords.x - CHART_VIEW.x) * scale;
  const y = (box.h - CHART_VIEW.height * scale) / 2 + (loc.coords.y - CHART_VIEW.y) * scale;
  // Wide enough that the card never covers a Shoggoth standing at the place it describes.
  const gap = 88 * scale + 6;
  const covered = props.coveredLeft ?? 0;
  const side = x > (box.w + covered) / 2 ? { right: box.w - x + gap } : { left: Math.max(covered + 8, x + gap) };
  const facts = [
    gate && (gate.warded ? 'Gate sealed and warded: nothing new may appear in this town.' : gate.sealed ? 'Gate sealed.' : 'Open Gate. Shoggoths are drawn here.'),
    loc.isBusStop && 'Bus Stop.',
    loc.isStart && 'All investigators begin here.',
    loc.isSanctuary && 'Sanctuary for a cured mind.',
    loc.hasShoggothMoveIcon && 'Its Summoning card moves Shoggoths.',
  ].filter(Boolean);
  const exposed = route && !(props.immune ?? false) ? props.pawns.filter((p) => route.next.includes(p.locationId)) : [];
  const journey = mover && journeyNote(id, mover);
  const wave = props.lens?.hot.get(id);
  // Settled before paint: the card centres on its node, then slides clear of the board's edges. Reading its
  // height forces a layout, so that waits for something that can change the height.
  const words = [cultists, shoggoths, risk, journey, wave, route?.distance, route?.onGate, exposed.map((e) => e.id).join(), here.map((h) => h.id).join(), facts.length].join('|');
  useLayoutEffect(() => {
    const el = card.current;
    if (!el) return;
    const tall = el.offsetHeight;
    el.style.top = `${Math.max(6, Math.min(box.h - tall - 8, y - tall / 2))}px`;
  }, [id, brief, box.h, y, words]);
  // While aiming, only a place that calls for a roll has anything to add.
  if (brief && (risk === 'none' || risk === 'immune')) return null;
  const warning = risk === 'insanity' ? <div data-entry-risk={risk} className="font-bold" style={{ color: '#8a1060' }}>Sanity roll on entry. Insanity risk!</div>
    : risk === 'roll' ? <div data-entry-risk={risk} className="font-semibold" style={{ color: '#5b2a8c' }}>Sanity roll on entry</div>
      : risk === 'immune' ? <div data-entry-risk={risk}>No Sanity roll while the Strongbox holds</div> : null;
  return (
    <div ref={card} data-inspector={id} className="parchment a-stage pointer-events-none absolute z-20 rounded-[3px] text-[14px] font-medium leading-[17px]" style={{ ...side, width: brief ? undefined : 246, padding: brief ? '5px 10px' : 10, border: '2px solid #8d6d30', boxShadow: '0 8px 22px rgb(0 0 0 / .6)' }}>
      {brief ? warning : (
        <>
          <div className="flex items-center gap-2">
            <TownEmblemSvg town={loc.town} size={30} className="flex-none" />
            <div className="min-w-0"><div className="font-display text-[15px] font-bold leading-tight">{loc.name}</div><div className="text-[13px] italic leading-tight" style={{ color: TOWN_SECONDARY[loc.town] }}>{town.name}, {town.region}</div></div>
          </div>
          <div className="rule-ink my-1.5" />
          <div className="space-y-[3px]">
            <div style={cultists === 3 ? { color: CRIMSON, fontWeight: 600 } : undefined}>Cultists {cultists} of 3{cultists === 3 ? '. The next one awakens an Old One.' : ''}{shoggoths > 1 ? `. Shoggoths ${shoggoths}` : ''}</div>
            {route && (
              <div data-shoggoth-route={route.onGate ? 0 : route.distance} style={{ color: route.onGate || route.distance === 1 ? CRIMSON : '#5b2a8c', fontWeight: 600 }}>
                {route.onGate ? 'On open Gate — awakens on next move!' : !Number.isFinite(route.distance) ? 'Shoggoth: no open Gate to seek' : `Shoggoth: ${route.distance} step${route.distance === 1 ? '' : 's'} to ${route.gates.map((g) => LOCATIONS[g].name).join(' or ')}${route.distance === 1 ? '. The move after that is an Awakening!' : ''}`}
              </div>
            )}
            {exposed.length > 0 && <div style={{ color: '#5b2a8c' }}>{exposed.map((p) => INVESTIGATORS[p.id].name).join(', ')} {exposed.length > 1 ? 'stand' : 'stands'} in its path and would roll Sanity</div>}
            {warning}
            {journey && <div data-journey>{journey}</div>}
            {wave !== undefined && <div style={{ color: '#9a3412', fontWeight: 600 }}>Hot Top-Deck{props.lens!.waves > 1 ? `, wave ${wave}` : ''}</div>}
            {here.length > 0 && <div>{here.map((p) => INVESTIGATORS[p.id].name).join(', ')}</div>}
            {facts.length > 0 && <div className="text-[13px] italic leading-[16px] opacity-80">{facts.join(' ')}</div>}
          </div>
        </>
      )}
    </div>
  );
}

const PEEK_CHIP = 'rounded-[3px] px-2 py-[3px] text-[13px] font-semibold leading-[17px]';
const PLAIN = { color: '#2b1d10', background: 'rgb(90 62 28 / .18)' };
const DIRE = { color: '#fff0dc', background: '#9c1530' };

/** The phone's answer to the hover card: one tapped place, docked over the foot of the chart. */
function LocationPeek({ id, props, touch, route }: { id: LocationId; props: BoardMapProps; touch: TouchBoard; route: ShoggothRoute | null }) {
  const loc = LOCATIONS[id];
  const { cultists } = props.locations[id];
  const gate = loc.isGate ? props.gates[loc.town] : undefined;
  const mover = props.traveller ?? null;
  const risk = mover && mover.locationId !== id ? entryRisk(id, props.locations, mover, props.immune ?? false) : 'none';
  const here = props.pawns.filter((p) => p.locationId === id);
  const journey = mover && journeyNote(id, mover);
  const kinds = [gate && (gate.warded ? 'Warded Gate' : gate.sealed ? 'Sealed Gate' : 'Open Gate'), loc.isBusStop && 'Bus Stop', loc.isSanctuary && 'Sanctuary', loc.isStart && 'Start'].filter(Boolean);
  const near = route !== null && (route.onGate || route.distance === 1);
  const steps = route && (route.onGate ? 'Shoggoth on an open Gate: awakens on its next move!' : !Number.isFinite(route.distance) ? 'Shoggoth, with no open Gate to seek' : route.distance === 1 ? 'Shoggoth 1 step from a Gate, then an Awakening!' : `Shoggoth ${route.distance} steps from a Gate`);
  return (
    <section data-peek={id} aria-label={`${loc.name}, ${TOWNS[loc.town].name}`} className="parchment a-stage absolute inset-x-2 bottom-2 z-20 mx-auto max-w-[520px] rounded-[6px] p-2" style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 26px rgb(0 0 0 / .7)' }}>
      <div className="flex items-center gap-2">
        <TownEmblemSvg town={loc.town} size={38} className="flex-none" />
        <div className="min-w-0 flex-1 leading-tight"><h2 className="truncate font-display text-[15px] font-bold leading-[18px]">{loc.name}</h2><p className="truncate text-[13px] italic" style={{ color: TOWN_SECONDARY[loc.town] }}>{[TOWNS[loc.town].name, ...kinds].join(' · ')}</p></div>
        {props.onPing && <button type="button" data-peek-ping onClick={() => props.onPing!(id)} className="brass-btn flex h-11 flex-none items-center gap-1.5 px-3 text-[14px] font-semibold"><Megaphone size={16} />Ping</button>}
        <button type="button" onClick={touch.onClosePeek} aria-label="Close" className="-mr-1 flex h-11 w-11 flex-none items-center justify-center rounded-[4px] active:bg-black/10"><X size={20} /></button>
      </div>
      <div className="mt-1.5 flex flex-wrap gap-1.5">
        <span className={PEEK_CHIP} style={cultists === 3 ? DIRE : PLAIN}>{cultists === 3 ? 'Cultists 3 of 3. One more awakens an Old One!' : `Cultists ${cultists} of 3`}</span>
        {steps && <span data-peek-shoggoth className={PEEK_CHIP} style={near ? DIRE : { color: '#f6e8ff', background: '#4b2a7c' }}>{steps}</span>}
        {journey && <span data-peek-roads className={PEEK_CHIP} style={PLAIN}>{journey}</span>}
        {risk === 'insanity' && <span data-entry-risk={risk} className={PEEK_CHIP} style={{ color: '#ffe3f2', background: '#8a1060' }}>Sanity roll on entry. Insanity risk!</span>}
        {risk === 'roll' && <span data-entry-risk={risk} className={PEEK_CHIP} style={{ color: '#f1e2ff', background: '#5b2a8c' }}>Sanity roll on entry</span>}
        {risk === 'immune' && <span data-entry-risk={risk} className={PEEK_CHIP} style={{ color: '#dcffef', background: '#1f5a47' }}>No roll while the Strongbox holds</span>}
        {here.length > 0 && <span className={PEEK_CHIP} style={{ color: '#2b1d10', background: 'rgb(217 164 65 / .42)' }}>{here.map((p) => INVESTIGATORS[p.id].name).join(', ')}</span>}
      </div>
      {touch.walkTo && <button type="button" data-peek-walk onClick={() => touch.walkTo!(id)} className="gilt-btn mt-2 h-11 w-full font-display text-[15px] font-bold">Walk Here</button>}
    </section>
  );
}

/** Map controls at the chart's corner. Each answers to a full thumb, though it looks smaller. */
function ZoomPills({ landscape, onZoom, onFit, onMe }: { landscape: boolean; onZoom: (factor: number) => void; onFit: () => void; onMe: () => void }) {
  const pill = (name: string, label: string, icon: ReactNode, run: () => void) => (
    <button type="button" data-map-control={name} aria-label={label} onClick={run} className="group flex h-11 w-11 items-center justify-center"><span className="flex h-[36px] w-[38px] items-center justify-center rounded-[7px] text-[13px] font-bold text-[#ffe9b8] group-active:brightness-150" style={{ background: 'rgb(20 16 10 / .82)', boxShadow: 'inset 0 0 0 1.5px #a37e38, 0 2px 6px rgb(0 0 0 / .5)' }}>{icon}</span></button>
  );
  return (
    <div className={`absolute right-0.5 top-0.5 z-10 flex ${landscape ? 'flex-col' : ''}`} role="group" aria-label="Map view">
      {pill('in', 'Zoom in', <Plus size={18} />, () => onZoom(1.45))}
      {pill('out', 'Zoom out', <Minus size={18} />, () => onZoom(1 / 1.45))}
      {pill('fit', 'Fit the whole chart', 'Fit', onFit)}
      {pill('me', 'Find my investigator', <span className="flex flex-col items-center"><Crosshair size={14} /><span className="text-[12px] leading-[12px]">Me</span></span>, onMe)}
    </div>
  );
}

/** A point two thirds along a road, with its heading, where an arrowhead clears both medallions. */
function roadArrow({ from, to }: RouteStep): { readonly x: number; readonly y: number; readonly angle: number } {
  const edge = findEdge(from, to);
  const bends = [...(edge?.waypoints ?? [])];
  if (edge && edge.from !== from) bends.reverse();
  const points = [LOCATIONS[from].coords, ...bends, LOCATIONS[to].coords];
  const i = Math.floor((points.length - 1) * 0.62);
  const k = (points.length - 1) * 0.62 - i;
  const [a, b] = [points[i]!, points[i + 1]!];
  return { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k, angle: (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI };
}

/** Roads a Shoggoth may take, the next move in crimson and the rest in violet. */
function ShoggothPaths({ steps, live }: { steps: readonly RouteStep[]; /** Roads from the place now under the pointer, whose next step pulses. */ live: number }) {
  return (
    <g fill="none" pointerEvents="none" strokeLinecap="round" data-shoggoth-path>
      {steps.map((s, i) => ({ s, hunted: i < live })).sort((a, b) => b.s.depth - a.s.depth).map(({ s, hunted }) => {
        const d = routePath([s.from, s.to]);
        const now = s.depth === 0;
        const ink = now ? '#ff4f7d' : '#c79bff';
        const arrow = roadArrow(s);
        return (
          <g key={`${s.from}-${s.to}`} data-step={`${s.from}|${s.to}`}>
            <path d={d} stroke={now ? '#a3123f' : '#4b1f86'} strokeWidth={now ? 15 : 11} opacity=".5" className={now && hunted ? 'a-glow' : undefined} /><path d={d} stroke="#1d0716" strokeWidth={now ? 8 : 6.5} opacity=".8" />
            <path d={d} stroke={ink} strokeWidth={now ? 4.4 : 3.2} strokeDasharray="10 6" />
            <path d="M-8-8L9 0-8 8-4 0Z" fill={ink} stroke="#1d0716" strokeWidth="1.6" transform={`translate(${arrow.x} ${arrow.y}) rotate(${arrow.angle})`} />
          </g>
        );
      })}
    </g>
  );
}

/** A watcher's ping. No investigator stands behind it, so it spreads in tarnished brass under an open eye. */
function WatcherRipple({ ping }: { ping: BoardPing }) {
  const { x, y } = LOCATIONS[ping.locationId].coords;
  const r = nodeRadius(ping.locationId);
  const name = `${ping.senderName} (Spectator)`;
  const w = name.length * 6.7 + 48;
  return (
    <g transform={`translate(${x} ${y})`} pointerEvents="none" data-ping={ping.locationId} data-ping-spectator>
      {[0, 0.28, 0.56].map((delay, i) => (
        <g key={delay} className="a-ping" style={{ animationDelay: `${delay}s` }} fill="none">
          <circle r={r + 6} stroke="#1d1608" strokeWidth="7" opacity=".55" />
          <circle r={r + 6} stroke={i === 1 ? '#a9c9ae' : '#cdae62'} strokeWidth={i === 1 ? 2.6 : 4.6} strokeDasharray={i === 1 ? undefined : '13 5'} />
          {i === 0 && Array.from({ length: 8 }, (_, k) => <path key={k} d={k % 2 ? `M0 ${-r - 11}V${-r - 4}` : `M0 ${-r - 17}L3.600 ${-r - 7} 0 ${-r - 3}-3.600 ${-r - 7}Z`} fill={k % 2 ? 'none' : '#e0c680'} stroke={k % 2 ? '#a9c9ae' : '#2b230f'} strokeWidth={k % 2 ? 1.6 : 0.8} transform={`rotate(${k * 45})`} />)}
        </g>
      ))}
      <g className="a-ping-name"><g transform={`translate(0 ${-r - 27})`}><g className="map-label">
        <rect x={-w / 2} y="-11.500" width={w} height="23" rx="11.500" fill="#1b1910" stroke="#b39b5e" strokeWidth="2" />
        <g transform={`translate(${-w / 2 + 15} 0)`}><circle r="8.500" fill="#4c4226" stroke="#cdb777" strokeWidth="1.200" /><path d="M-6 0Q0-5.600 6 0 0 5.600-6 0z" fill="#efe3bd" stroke="#1b1910" strokeWidth=".8" /><circle r="2.100" fill="#2f4a3c" /></g>
        <text x="11" y="4.400" textAnchor="middle" fontSize="13" fontWeight="700" fill="#e9dcb2" fontFamily="var(--font-body)">{name}</text>
      </g></g></g>
    </g>
  );
}

/** Three brass and investigator-coloured rings spreading from a place a teammate is pointing at. */
function PingRipple({ ping }: { ping: BoardPing }) {
  const { x, y } = LOCATIONS[ping.locationId].coords;
  const ink = INVESTIGATORS[ping.investigatorId].accentHex;
  const r = nodeRadius(ping.locationId);
  const w = ping.senderName.length * 7.6 + 22;
  return (
    <g transform={`translate(${x} ${y})`} pointerEvents="none" data-ping={ping.locationId}>
      {[0, 0.28, 0.56].map((delay, i) => (
        <g key={delay} className="a-ping" style={{ animationDelay: `${delay}s` }}>
          <circle r={r + 6} fill="none" stroke="#1d1206" strokeWidth="8.5" opacity=".75" /><circle r={r + 6} fill="none" stroke={i === 1 ? '#ffe3a0' : ink} strokeWidth={i === 1 ? 3 : 5} />
          {i === 1 && [0, 90, 180, 270].map((turn) => <path key={turn} d={`M0 ${-r - 15}L4 ${-r - 6} 0 ${-r - 3}-4 ${-r - 6}Z`} fill="#ffe3a0" stroke="#3b2807" strokeWidth=".8" transform={`rotate(${turn})`} />)}
        </g>
      ))}
      <g className="a-ping-name"><g transform={`translate(0 ${-r - 27})`}><g className="map-label">
        <rect x={-w / 2} y="-11" width={w} height="22" rx="11" fill="#1a1510" stroke={ink} strokeWidth="2" /><text y="4.600" textAnchor="middle" fontSize="14" fontWeight="700" fill="#ffe9b8" fontFamily="var(--font-body)">{ping.senderName}</text>
      </g></g></g>
    </g>
  );
}

const LEGEND: readonly { readonly ink: string; readonly label: string; readonly dashed?: boolean }[] = [
  { ink: '#ffb02e', label: 'Hot Top-Deck' }, { ink: '#ff5a5f', label: '3 Cultists' }, { ink: '#7fe0a8', label: 'Moves Shoggoths' }, { ink: '#ff4f7d', label: 'Shoggoth’s next step', dashed: true },
];

/** Kept to the open margin west of the chart, clear of every name on it. */
function LensLegend({ left }: { left: number }) {
  return (
    <ul className="a-stage pointer-events-none absolute bottom-2 z-10 space-y-1 whitespace-nowrap rounded-[3px] px-3 py-2 phone:bottom-auto phone:top-2 phone:space-y-0 phone:px-2 phone:py-1 phone:text-[12.5px] text-[13.5px] leading-[17px] font-semibold text-[#f3e6c6]" style={{ left, background: 'rgb(18 14 9 / .88)', boxShadow: 'inset 0 0 0 1px #8d6d30' }} aria-label="Threat Lens key" data-lens-legend>
      {LEGEND.map((l) => <li key={l.label} className="flex items-center gap-2"><span className="flex w-[20px] justify-center"><span className={l.dashed ? 'w-full border-t-[3px] border-dashed' : 'h-[13px] w-[13px] rounded-full border-[3px]'} style={{ borderColor: l.ink }} /></span>{l.label}</li>)}
    </ul>
  );
}

/** Bus arcs, Gate ley lines and road traces from the traveller to every legal destination. */
const TravelLines = memo(function TravelLines({ from, to, mode, via, hovered }: { from: LocationId; to: readonly LocationId[]; mode: TravelMode; via: NonNullable<BoardMapProps['travelVia']>; hovered: LocationId | null }) {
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
              <path d={d} stroke="#7a2fe0" strokeWidth="20" opacity=".34" className={id === hovered ? 'a-glow' : undefined} /><path d={d} stroke="#2a0f52" strokeWidth="8.500" opacity=".8" />
              <path d={d} stroke="#c58bff" strokeWidth="5" /><path d={d} stroke="#ffe9ad" strokeWidth="2" strokeDasharray="14 7 3 7" />
              {/* Lit pips set along the ley line, each on the curve itself. */}
              {[0.3, 0.5, 0.7].map((t) => {
                const [cx, cy] = [(a.x + b.x) / 2 + (b.y - a.y) * 0.1, (a.y + b.y) / 2 - (b.x - a.x) * 0.1];
                const along = (p: number, q: number, r: number) => (1 - t) ** 2 * p + 2 * t * (1 - t) * q + t ** 2 * r;
                return <g key={t} transform={`translate(${along(a.x, cx, b.x)} ${along(a.y, cy, b.y)})`}><circle r="11" fill="url(#es-halo-plan)" /><path d="M0-7.500L5.500 0 0 7.500-5.500 0Z" fill="#ffe9ad" stroke="#4b1f86" strokeWidth="1.300" /></g>;
              })}
            </g>
          );
        }
        const bus = mode === 'bus';
        return (
          <g key={id} opacity={strength}>
            {bus && !crowded && id !== hovered && <path d={d} stroke="#ffb02e" strokeWidth="13" opacity=".22" />}
            {id === hovered && <path d={d} stroke={MODE_INK[mode]} strokeWidth="15" opacity=".45" className="a-glow" />}
            <path d={d} stroke={mode === 'target' ? '#0b3b30' : '#3f2705'} strokeWidth={bus ? (crowded ? 4.6 : 6) : 8} opacity=".62" />
            <path d={d} stroke={MODE_INK[mode]} strokeWidth={bus ? (crowded ? 2.6 : 3.2) : 3.600} strokeDasharray="10 7" />
          </g>
        );
      })}
    </g>
  );
});

const MODE_INK: Readonly<Record<TravelMode, string>> = { walk: '#ffe08a', bus: '#ffcf62', gate: '#d98bff', target: '#7fffd0' };

const NOWHERE: readonly LocationId[] = [];
const DIRECT: NonNullable<BoardMapProps['travelVia']> = {};
const SILENT: readonly BoardPing[] = [];
const VIEW_BOX = `${CHART_VIEW.x} ${CHART_VIEW.y} ${CHART_VIEW.width} ${CHART_VIEW.height}`;

/** The engraved sheet, a picture of its own beneath the play, so nothing that happens on the board redraws it. */
const Paper = memo(function Paper() {
  return <div className="chart-paper absolute inset-0"><svg viewBox={VIEW_BOX} preserveAspectRatio="xMidYMid meet" className="block h-full w-full" style={{ overflow: 'visible' }} aria-hidden><MaineNauticalBackdropSvg /></svg></div>;
});

/* ------------------------------------- The pointer ------------------------------------- */

/** Where the pointer rests. It lives outside React's tree of state, so only what answers to it is drawn again. */
interface Hover {
  readonly get: () => LocationId | null;
  readonly set: (id: LocationId | null) => void;
  readonly subscribe: (tell: () => void) => () => void;
}

function createHover(): Hover {
  let now: LocationId | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => now,
    set: (id) => { if (id === now) return; now = id; for (const tell of listeners) tell(); },
    subscribe: (tell) => { listeners.add(tell); return () => { listeners.delete(tell); }; },
  };
}

const useHovered = (hover: Hover) => useSyncExternalStore(hover.subscribe, hover.get);

const nodeOf = (target: EventTarget | null) => ((target as Element | null)?.closest?.('[data-node]')?.getAttribute('data-node') ?? null) as LocationId | null;

/** Routes already worked out for one set of Gates, since three parts of the board ask about the same place at once. */
const routesKnown = new WeakMap<BoardMapProps['gates'], Map<LocationId, ShoggothRoute>>();

function huntFrom(id: LocationId | null, locations: BoardMapProps['locations'], gates: BoardMapProps['gates']): ShoggothRoute | null {
  if (id === null || locations[id].shoggoths === 0) return null;
  const known = routesKnown.get(gates) ?? new Map<LocationId, ShoggothRoute>();
  routesKnown.set(gates, known);
  const route = known.get(id) ?? shoggothRoute(id, gates);
  known.set(id, route);
  return route;
}

interface Pointed {
  readonly hover: Hover;
  readonly focus: LocationId | null;
  readonly locations: BoardMapProps['locations'];
  readonly gates: BoardMapProps['gates'];
  readonly hot: ReadonlySet<LocationId>;
  readonly mode: TravelMode | null;
  readonly lens: ThreatLens | null;
}

/** The place being looked at, and the roads a Shoggoth there would take. */
function usePointed({ hover, focus, locations, gates, hot, mode }: Pointed) {
  const hovered = useHovered(hover);
  const inspected = hovered ?? focus;
  // While aiming, a lit destination shows its own arc, and its card shrinks to the one line that matters.
  const brief = hovered !== null && mode !== null && hot.has(hovered);
  return { hovered, inspected, brief, hunting: brief ? null : huntFrom(inspected, locations, gates) };
}

/** Roads that answer to the pointer, laid beneath the places they join. */
function HoverRoads({ from, to, via, ...at }: Pointed & { readonly from: LocationId | null; readonly to: readonly LocationId[]; readonly via: NonNullable<BoardMapProps['travelVia']> }) {
  const { hovered, hunting } = usePointed(at);
  const { lens, mode, hot } = at;
  const paths = useMemo(() => {
    const own = hunting?.steps ?? [];
    const drawn = new Set(own.map((s) => `${s.from}|${s.to}`));
    return [...own, ...(lens?.routes.flatMap((r) => r.steps.filter((s) => s.depth === 0 && !drawn.has(`${s.from}|${s.to}`))) ?? [])];
  }, [hunting, lens]);
  return (
    <>
      {from && mode && <TravelLines from={from} to={to} mode={mode} via={via} hovered={hovered !== null && hot.has(hovered) ? hovered : null} />}
      {paths.length > 0 && <ShoggothPaths steps={paths} live={hunting?.steps.length ?? 0} />}
    </>
  );
}

/** Rings and the lit name on the place being looked at. It lies over the places and under the tokens. */
function HoverMarks({ pawns, named, ...at }: Pointed & { readonly pawns: readonly BoardPawn[]; /** A phone's own labels already light up. */ readonly named: boolean }) {
  const { hovered, inspected, hunting } = usePointed(at);
  if (inspected === null) return null;
  const { x, y } = LOCATIONS[inspected].coords;
  const r = nodeRadius(inspected);
  const marked = new Set(at.lens?.routes.flatMap((route) => route.next));
  return (
    <g pointerEvents="none" data-inspected={inspected}>
      {hovered !== null && at.hot.has(hovered) && <g transform={`translate(${x} ${y})`}><circle r={r + 5} fill="none" stroke={MODE_INK[at.mode ?? 'walk']} strokeWidth="3.4" className="a-pulse" /></g>}
      {hunting?.onGate && <circle r={r + 12} cx={x} cy={y} fill="none" stroke="#ff4f7d" strokeWidth="4" strokeDasharray="10 6" className="a-glow" />}
      <circle cx={x} cy={y} r={r + 4} fill="none" stroke="#fff3c9" strokeWidth="2.400" />
      {named && <LabelPill id={inspected} hot echo />}
      {hunting?.next.filter((id) => !marked.has(id)).flatMap((id) => pawns.filter((p) => p.locationId === id).map((p, i, here) => <StalkedRing key={p.id} pawn={p} at={pawnSpot(id, i, here.length)} />))}
    </g>
  );
}

/** The hover card. Moving along the coast rewrites it where it stands. */
function HoverCard({ props, box, ...at }: Pointed & { readonly props: BoardMapProps; readonly box: { readonly w: number; readonly h: number } }) {
  const { inspected, brief, hunting } = usePointed(at);
  return inspected && <Inspector id={inspected} props={props} route={hunting} box={box} brief={brief} />;
}

/* ------------------------------------ Places and tokens ------------------------------------ */

interface BoardNodeProps {
  readonly id: LocationId;
  readonly status: GateSigilStatus | null;
  readonly cultists: number;
  readonly shoggoths: number;
  readonly hot: boolean;
  readonly mode: TravelMode | null;
  readonly lit: 'alarm' | 'plan' | null;
  /** The reshuffled wave its card sits in, while the lens is up. */
  readonly wave: number | undefined;
  readonly waves: number;
  readonly mover: boolean;
  readonly lensed: boolean;
  readonly dim: boolean;
  readonly touched: boolean;
  /** Last tapped, on a phone. */
  readonly focused: boolean;
}

const BoardNode = memo(function BoardNode({ id, status, cultists, shoggoths, hot, mode, lit, wave, waves, mover, lensed, dim, touched, focused }: BoardNodeProps) {
  const loc = LOCATIONS[id];
  const { x, y } = loc.coords;
  const r = nodeRadius(id);
  const ink = MODE_INK[mode ?? 'walk'];
  const planning = lit === 'plan';
  return (
    <g data-node={id} tabIndex={0} role="button" aria-label={`${loc.name}, ${TOWNS[loc.town].name}. ${cultists} Cultists, ${shoggoths} Shoggoths.`} style={{ cursor: 'pointer', outline: 'none' }} opacity={dim ? 0.4 : undefined}>
      {touched && <g transform={`translate(${x} ${y})`}><circle r="1" className="map-hit" data-hit={id} fill="transparent" /></g>}
      {hot && <g transform={`translate(${x} ${y})`} data-hot={id}><circle r={r + 8} fill={ink} opacity={mode ? 0.34 : 0.2} /><circle r={r + 5} fill="none" stroke="#241204" strokeWidth="5" opacity=".55" /><circle r={r + 5} fill="none" stroke={ink} strokeWidth={mode ? 3.4 : 2.4} /></g>}
      {lit && <g transform={`translate(${x} ${y})`} data-lit={id}><circle r={r + 26} fill={planning ? 'url(#es-halo-plan)' : 'url(#es-halo-red)'} opacity=".9" /><circle r={r + 9} fill="none" stroke={planning ? '#ffe08a' : '#ff5f8d'} strokeWidth="4" className="a-pulse" /><circle r={r + 14} fill="none" stroke={planning ? '#8d6d30' : '#c79bff'} strokeWidth="2" strokeDasharray="12 7" className="a-spin-fast" /></g>}
      {wave !== undefined && <g transform={`translate(${x} ${y})`} data-lens-hot={wave}><circle r={r + 12} fill="#ffb02e" opacity=".26" /><circle r={r + 9} fill="none" stroke="#2a1603" strokeWidth="6" opacity=".7" /><circle r={r + 9} fill="none" stroke="#ffb02e" strokeWidth="3.4" opacity={wave === 1 ? 1 : 0.6} /></g>}
      {cultists === 3 && <g transform={`translate(${x} ${y})`} data-flashpoint={id}><circle r={r + 4.5} fill="none" stroke="#ff5a5f" strokeWidth={lensed ? 5 : 3} className="a-flash" /></g>}
      <Medallion id={id} status={status} />
      {mover && <g data-lens-mover={id}><circle cx={x - r * 0.78} cy={y - r * 0.78} r="12" fill="#0b1f19" stroke="#7fe0a8" strokeWidth="2" /><ShoggothMoveIconSvg cx={x - r * 0.78} cy={y - r * 0.78} size={19} /></g>}
      {wave !== undefined && waves > 1 && <g transform={`translate(${x + r * 0.82} ${y - r * 0.82})`}><circle r="9.5" fill="#3a1d02" stroke="#ffb02e" strokeWidth="2" /><text y="4.400" textAnchor="middle" fontSize="12.500" fontWeight="700" fill="#ffe3a0" fontFamily="var(--font-mono)">{wave}</text></g>}
      <LabelPill id={id} hot={hot || focused} keep={focused || lit !== null} />
    </g>
  );
});

interface BoardNodesLayerProps extends Pick<BoardMapProps, 'locations' | 'gates'> {
  readonly hot: ReadonlySet<LocationId>;
  readonly mode: TravelMode | null;
  readonly spotlight: BoardSpotlight | null;
  readonly lens: ThreatLens | null;
  readonly touched: boolean;
  readonly focus: LocationId | null;
}

/** All 24 places. The pointer never redraws them, and an event redraws only the ones it changed. */
const BoardNodesLayer = memo(function BoardNodesLayer({ locations, gates, hot, mode, spotlight, lens, touched, focus }: BoardNodesLayerProps) {
  return LOCATION_IDS.map((id) => {
    const loc = LOCATIONS[id];
    return (
      <BoardNode
        key={id} id={id} status={loc.isGate ? gateStatus(gates[loc.town]) : null} cultists={locations[id].cultists} shoggoths={locations[id].shoggoths} hot={hot.has(id)} mode={hot.has(id) ? mode : null}
        lit={spotlight?.locations.includes(id) ? spotlight.tone ?? 'alarm' : null} wave={lens?.hot.get(id)} waves={lens?.waves ?? 0} mover={lens?.movers.has(id) ?? false} lensed={lens !== null} dim={lens !== null && !lens.marked.has(id)} touched={touched} focused={focus === id}
      />
    );
  });
});

/** Where the pawn standing `i`th of `count` in a place is set down. */
function pawnSpot(id: LocationId, i: number, count: number): readonly [number, number] {
  const { pawns, pawnDir } = NODE_LAYOUT[id];
  return [LOCATIONS[id].coords.x + pawns[0] + i * (count > 2 ? 15 : 21) * pawnDir, LOCATIONS[id].coords.y + pawns[1]];
}

function StalkedRing({ pawn, at: [cx, cy] }: { pawn: BoardPawn; at: readonly [number, number] }) {
  return <g transform={`translate(${cx} ${cy})`} data-stalked={pawn.id}><circle r="20" fill="#ff4f7d" opacity=".3" /><circle r="20" fill="none" stroke="#ff4f7d" strokeWidth="3" /></g>;
}

/** Half as large again as any Cultist stack, so one is never mistaken for the other across the table. */
const SHOGGOTH_SIZE = 64;

interface TokenStackProps { readonly id: LocationId; readonly cultists: number; readonly shoggoths: number; readonly dim: boolean; readonly stalked: boolean; readonly activeId: InvestigatorId | null; readonly here: readonly BoardPawn[] }

const samePawns = (a: readonly BoardPawn[], b: readonly BoardPawn[]) => a.length === b.length && a.every((p, i) => p.id === b[i]!.id && p.isInsane === b[i]!.isInsane);

const TokenStack = memo(function TokenStack({ id, cultists, shoggoths, dim, stalked, activeId, here }: TokenStackProps) {
  const { x, y } = LOCATIONS[id].coords;
  const slot = NODE_LAYOUT[id];
  return (
    <g>
      {cultists > 0 && <g data-token={`${id}:cultist`} opacity={dim ? 0.45 : undefined}><CultistTokenSvg count={cultists} cx={x + slot.cultists[0]} cy={y + slot.cultists[1]} size={cultists === 1 ? 33 : 38} /></g>}
      {shoggoths > 0 && <g data-token={`${id}:shoggoth`}><ShoggothTokenSvg count={shoggoths} cx={x + slot.shoggoth[0]} cy={y + slot.shoggoth[1]} size={SHOGGOTH_SIZE} /></g>}
      {here.map((p, i) => {
        const [cx, cy] = pawnSpot(id, i, here.length);
        return <g key={p.id} data-token={`${id}:${p.id}`}>{stalked && <StalkedRing pawn={p} at={[cx, cy]} />}<InvestigatorPawnSvg id={p.id} isInsane={p.isInsane} isActive={p.id === activeId} cx={cx} cy={cy} size={31} /></g>;
      })}
    </g>
  );
}, (a, b) => a.cultists === b.cultists && a.shoggoths === b.shoggoths && a.dim === b.dim && a.stalked === b.stalked && a.activeId === b.activeId && samePawns(a.here, b.here));

const BoardTokensLayer = memo(function BoardTokensLayer({ locations, pawns, activeId, lens }: { locations: BoardMapProps['locations']; pawns: readonly BoardPawn[]; activeId: InvestigatorId | null; lens: ThreatLens | null }) {
  const stalked = new Set(lens?.routes.flatMap((r) => r.next));
  return (
    <g pointerEvents="none">
      {LOCATION_IDS.map((id) => {
        const here = pawns.filter((p) => p.locationId === id);
        return <TokenStack key={id} id={id} cultists={locations[id].cultists} shoggoths={locations[id].shoggoths} dim={lens !== null && !lens.marked.has(id)} stalked={stalked.has(id)} activeId={here.some((p) => p.id === activeId) ? activeId : null} here={here} />;
      })}
    </g>
  );
});

const CHART_NAME = 'Chart of the Maine coast with 24 locations';
/** The ring drawn about a warded town, just wide enough to take in all six of its places. */
const WARD_RING = Object.fromEntries(TOWN_IDS.map((town) => {
  const own = LOCATION_IDS.filter((id) => LOCATIONS[id].town === town).map((id) => LOCATIONS[id].coords);
  const span = (values: readonly number[]) => [(Math.min(...values) + Math.max(...values)) / 2, (Math.max(...values) - Math.min(...values)) / 2] as const;
  const [[cx, halfX], [cy, halfY]] = [span(own.map((p) => p.x)), span(own.map((p) => p.y))];
  const reach = Math.max(...own.map((p) => Math.hypot((p.x - cx) / halfX, (p.y - cy) / halfY)));
  return [town, { cx, cy: cy + 4, rx: halfX * reach + 26, ry: halfY * reach + 30 }];
})) as Readonly<Record<TownId, { readonly cx: number; readonly cy: number; readonly rx: number; readonly ry: number }>>;
/** The most a cause may be enlarged on a phone, whose chart can shrink to a third of its size. */
const TOUCH_CAUSE_SCALE = 2.2;

export const BoardMap = memo(function BoardMap(props: BoardMapProps) {
  const { locations, gates, pawns, activeInvestigatorId = null, reachable = NOWHERE, travelMode = null, travelFrom = null, travelVia = DIRECT, spotlight = null, focusLocation = null, onLocationClick, lens = null, pings = SILENT, onPing, touch = null, callouts = null, cause = null } = props;
  const [hover] = useState(createHover);
  const frame = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<{ readonly w: number; readonly h: number } | null>(null);
  useEffect(() => {
    const el = frame.current!;
    const watch = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  const touched = touch !== null;
  const chartBox = useMemo(() => (touched && box && box.w > 0 && box.h > 0 ? chartFrame(box.w, box.h, CHART_VIEW.width, CHART_VIEW.height) : null), [touched, box]);
  const gestures = useChartGestures({
    enabled: touched, frame: chartBox, chartTop: CHART_VIEW.y, home: pawns.find((p) => p.id === activeInvestigatorId)?.locationId ?? null,
    onTapNode: (id) => onLocationClick?.(id), onTapOpen: () => touch?.onClosePeek(), onHoldNode: (id) => onPing?.(id),
  });
  const { reveal } = gestures;
  // A phone zoomed in on one town still follows the story to the next, and the aim to its targets.
  const stageKey = touched && spotlight && spotlight.locations.length > 0 ? `${spotlight.seq ?? ''}:${spotlight.locations.join()}` : '';
  useEffect(() => {
    if (!stageKey) return;
    if (!cause) { reveal(spotlight!.locations); return; }
    // The far end of the tag is brought into the frame along with the place it speaks for.
    const { x0, x1, y0 } = tagBox(cause.locationId, tagSpot(cause.locationId, tagWidth(cause.label) * TOUCH_CAUSE_SCALE, TAG_HEIGHT * TOUCH_CAUSE_SCALE, CHART_BOUNDS), tagWidth(cause.label), TAG_HEIGHT);
    reveal([cause.locationId], 0, [{ x: x0, y: y0 }, { x: x1, y: y0 }]);
  }, [stageKey, reveal]);
  const aimKey = touched && travelMode && reachable.length > 0 ? `${travelMode}:${reachable.join()}` : '';
  useEffect(() => { if (aimKey) reveal(travelFrom ? [travelFrom, ...reachable] : reachable); }, [aimKey, reveal]);
  useEffect(() => { if (touched && focusLocation) reveal([focusLocation], 130); }, [touched, focusLocation, reveal]);
  const hot = useMemo(() => new Set(reachable), [reachable]);
  const planning = spotlight?.tone === 'plan';
  const route = spotlight?.route && spotlight.route.length > 1 ? routePath(spotlight.route) : '';
  const pointed: Pointed = { hover, focus: focusLocation, locations, gates, hot, mode: travelMode, lens };
  // Lettered at the size of the page rather than of the chart. A phone's gestures keep that up themselves as it zooms.
  const causeScale = touched || !box ? TOUCH_CAUSE_SCALE : Math.max(1, Math.min(TOUCH_CAUSE_SCALE, 0.96 / Math.min(box.w / CHART_VIEW.width, box.h / CHART_VIEW.height)));

  // One listener of each kind for the whole chart. On a phone the gestures above read every touch instead.
  const listeners = useMemo(() => ({
    onKeyDown: (e: KeyboardEvent) => { const id = nodeOf(e.target); if (id && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onLocationClick?.(id); } },
    ...(touched ? {} : {
      onMouseOver: (e: MouseEvent) => hover.set(nodeOf(e.target)),
      onMouseOut: (e: MouseEvent) => { if (!nodeOf(e.relatedTarget)) hover.set(null); },
      onFocus: (e: FocusEvent) => hover.set(nodeOf(e.target)),
      onBlur: () => hover.set(null),
      onMouseDown: (e: MouseEvent) => { if (e.shiftKey && nodeOf(e.target)) e.preventDefault(); },
      onClick: (e: MouseEvent) => { const id = nodeOf(e.target); if (!id) return; if (e.shiftKey && onPing) onPing(id); else onLocationClick?.(id); },
      onContextMenu: (e: MouseEvent) => { const id = nodeOf(e.target); if (id && onPing) { e.preventDefault(); onPing(id); } },
    }),
  }), [touched, hover, onLocationClick, onPing]);

  const play = (
      <svg
        ref={gestures.svg} viewBox={VIEW_BOX} preserveAspectRatio="xMidYMid meet" className={`relative block h-full w-full ${touch ? 'touch-chart' : ''}`} style={{ overflow: 'visible' }} role="group" {...listeners}
        {...(touch ? { 'aria-label': 'Places on the chart' } : { 'aria-label': CHART_NAME, 'data-board': true, 'data-board-map': true })}
      >
        <defs><radialGradient id="es-halo-plan"><stop offset="0" stopColor="#ffe9a8" stopOpacity=".85" /><stop offset=".55" stopColor="#f0b84a" stopOpacity=".38" /><stop offset="1" stopColor="#f0b84a" stopOpacity="0" /></radialGradient><marker id="es-arrow" viewBox="0 0 12 12" refX="7" refY="6" markerWidth="4.200" markerHeight="4.200" orient="auto-start-reverse"><path d="M0 0L12 6 0 12 3 6Z" fill="#ffd6e6" stroke="#5a0f3a" strokeWidth=".8" /></marker></defs>
        {TOWN_IDS.filter((t) => gates[t].warded).map((t) => <ellipse key={t} {...WARD_RING[t]} fill="rgb(84 200 160 / .1)" stroke="#dffff2" strokeWidth="1.800" strokeDasharray="2 7" opacity=".85" pointerEvents="none" />)}
        {(spotlight?.towns ?? []).map((t) => <ellipse key={t} cx={LOCATIONS[TOWNS[t].gateLocationId].coords.x} cy={LOCATIONS[TOWNS[t].gateLocationId].coords.y} rx="150" ry="110" {...(planning ? { fill: 'url(#es-halo-plan)' } : { fill: 'url(#es-halo-red)', opacity: 0.45 })} pointerEvents="none" />)}

        <StaticEdges />
        <rect {...CHART_BLEED} fill="#0a0610" pointerEvents="none" className="lens-veil" style={{ opacity: lens ? 0.42 : 0 }} />
        <HoverRoads {...pointed} from={travelFrom} to={reachable} via={travelVia} />
        <g pointerEvents="none">{TOWN_IDS.map((id) => <TownTitle key={id} id={id} warded={gates[id].warded} />)}</g>

        {route && (
          <g fill="none" pointerEvents="none">
            <path d={route} stroke="#4b1f86" strokeWidth="15" opacity=".5" className="a-glow" /><path d={route} stroke="#ff4f7d" strokeWidth="7" />
            <path d={route} stroke="#ffe0ec" strokeWidth="2.800" strokeDasharray="10 6" markerEnd="url(#es-arrow)" />
          </g>
        )}

        <BoardNodesLayer locations={locations} gates={gates} hot={hot} mode={travelMode} spotlight={spotlight} lens={lens} touched={touched} focus={touched ? focusLocation : null} />
        <HoverMarks {...pointed} pawns={pawns} named={!touched} />
        <BoardTokensLayer locations={locations} pawns={pawns} activeId={activeInvestigatorId} lens={lens} />
        {cause && box && <g style={touched ? undefined : { '--cause': causeScale.toFixed(3) } as CSSProperties}><SpawnCauseTag cause={cause} chart={CHART_BOUNDS} scale={causeScale} /></g>}
        {pings.map((p) => (p.isSpectator ? <WatcherRipple key={p.id} ping={p} /> : <PingRipple key={p.id} ping={p} />))}
      </svg>
  );
  const strikes = callouts && <CalloutChart feed={callouts} viewBox={VIEW_BOX} />;

  return (
    <div ref={frame} className="relative h-full w-full">
      {touch ? (
        <div ref={gestures.surface} className="touch-surface absolute inset-0" {...gestures.handlers}>
          {/* Names the chart and holds its frame, while the stage beneath travels under the finger. */}
          <svg ref={gestures.gauge} data-board data-board-map role="img" aria-label={CHART_NAME} className="pointer-events-none absolute inset-0 block h-full w-full" />
          <div ref={gestures.stage} className="chart-stage absolute inset-0"><Paper />{play}{strikes}</div>
        </div>
      ) : <><Paper />{play}{strikes}</>}
      {lens && <LensLegend left={(props.coveredLeft ?? 0) + 8} />}
      {touch && <ZoomPills landscape={touch.landscape} onZoom={gestures.zoomBy} onFit={gestures.fit} onMe={gestures.toMe} />}
      {touch && focusLocation && <LocationPeek id={focusLocation} props={props} touch={touch} route={huntFrom(focusLocation, locations, gates)} />}
      {!touch && box && <HoverCard {...pointed} props={props} box={box} />}
    </div>
  );
});
