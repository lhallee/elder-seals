/**
 * The Isles of Casco board: nineteen carved hexes in a tray of sea, with everything built on them and everywhere a
 * player may act. It draws what it is given and reports what is pressed, and it knows nothing of the rules.
 *
 * Places are numbered as in section 4 of the rules, and (0,0) is the middle of the centre hex. Effects are placed in
 * the same units, so a cue for hex 9 goes to CASCO_HEX_GEOMETRY[9].
 */
import { Minus, Plus } from 'lucide-react';
import { memo, useMemo, useState, useSyncExternalStore, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import {
  BrigandPieceSvg, CASCO_PLAYER_PALETTE, CascoSeaBackdropSvg, CascoSvgDefs, HarborPierSvg, HexTerrainTileSvg, NumberChitSvg, OutpostSvg, PortCitySvg, RESOURCE_META, RoadSegmentSvg, TERRAIN_NAMES, hexCornerPoints,
  type CascoHarborKind, type CascoPlayerColor, type CascoTerrain,
} from '../assets/cascoArtwork';
import '../styles/catan.css';
import { CascoBannerVfxOverlay, CascoBoardVfxLayer, type CascoVfxCue } from './CascoVfx';
import { useCascoBoardGestures, type CascoPoint } from './useCascoBoardGestures';

/* ------------------------------------ Geometry ------------------------------------ */

export const CASCO_HEX_RADIUS = 64;
/** The tray. It reaches further to the east and south, where the compass rose lies. */
export const CASCO_BOARD_VIEWBOX = { x: -322, y: -322, width: 712, height: 662 } as const;

export interface CascoHexGeometry {
  readonly index: number;
  readonly q: number;
  readonly r: number;
  readonly x: number;
  readonly y: number;
  /** Its corners, clockwise from north. */
  readonly vertices: readonly number[];
}
export interface CascoVertexGeometry {
  readonly index: number;
  /** Place on the exact whole-number lattice. */
  readonly vx: number;
  readonly vy: number;
  readonly x: number;
  readonly y: number;
  readonly hexes: readonly number[];
}
export interface CascoEdgeGeometry {
  readonly index: number;
  readonly v1: number;
  readonly v2: number;
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly hexes: readonly number[];
}
export interface CascoHarborGeometry {
  readonly index: number;
  readonly edge: number;
  readonly v1: number;
  readonly v2: number;
  /** The sea hex it looks out on, and the middle of that hex. */
  readonly seaQ: number;
  readonly seaR: number;
  readonly x: number;
  readonly y: number;
  /** Where its medallion is drawn: on the same line, drawn in towards the shore. */
  readonly pierX: number;
  readonly pierY: number;
}

const HALF_WIDTH = (CASCO_HEX_RADIUS * Math.sqrt(3)) / 2;
const HALF_RADIUS = CASCO_HEX_RADIUS / 2;
/** Corners on the lattice, clockwise from north. */
const CORNERS = [[0, -2], [1, -1], [1, 1], [0, 2], [-1, 1], [-1, -1]] as const;
/** Edge, its two ends, and the sea hex beyond, for harbors P0 to P8. */
const HARBORS = [[0, 0, 3, 0, -3], [3, 1, 5, 2, -3], [17, 10, 15, 3, -2], [38, 26, 32, 3, 0], [61, 42, 46, 1, 2], [69, 49, 52, -1, 3], [66, 47, 51, -3, 3], [49, 33, 38, -3, 1], [18, 11, 16, -2, -1]] as const;
/** How much of the way from shore to open water a harbor's medallion stands. */
const PIER_REACH = 0.74;

const hexCenter = (q: number, r: number): CascoPoint => ({ x: (2 * q + r) * HALF_WIDTH, y: 3 * r * HALF_RADIUS });

const GEOMETRY = (() => {
  const axial = [-2, -1, 0, 1, 2].flatMap((r) => [-2, -1, 0, 1, 2].filter((q) => Math.abs(q + r) <= 2).map((q) => [q, r] as const));
  const cornersOf = (q: number, r: number) => CORNERS.map(([dx, dy]) => [2 * q + r + dx, 3 * r + dy] as const);
  const lattice = [...new Map(axial.flatMap(([q, r]) => cornersOf(q, r)).map((v) => [v.join(), v] as const)).values()].sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const named = new Map(lattice.map((v, i) => [v.join(), i] as const));
  const hexes: readonly CascoHexGeometry[] = axial.map(([q, r], index) => ({ index, q, r, ...hexCenter(q, r), vertices: cornersOf(q, r).map((v) => named.get(v.join())!) }));
  const vertices: readonly CascoVertexGeometry[] = lattice.map(([vx, vy], index) => ({ index, vx, vy, x: vx * HALF_WIDTH, y: vy * HALF_RADIUS, hexes: hexes.filter((h) => h.vertices.includes(index)).map((h) => h.index) }));
  const sides = hexes.flatMap((h) => h.vertices.map((u, i) => { const w = h.vertices[(i + 1) % 6]!; return [Math.min(u, w), Math.max(u, w)] as const; }));
  const edges: readonly CascoEdgeGeometry[] = [...new Map(sides.map((e) => [e.join(), e] as const)).values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([v1, v2], index) => {
    const [a, b] = [vertices[v1]!, vertices[v2]!];
    return { index, v1, v2, x1: a.x, y1: a.y, x2: b.x, y2: b.y, hexes: a.hexes.filter((h) => b.hexes.includes(h)) };
  });
  const harbors: readonly CascoHarborGeometry[] = HARBORS.map(([edge, v1, v2, seaQ, seaR], index) => {
    const { x1, y1, x2, y2 } = edges[edge]!;
    const sea = hexCenter(seaQ, seaR);
    const [shoreX, shoreY] = [(x1 + x2) / 2, (y1 + y2) / 2];
    return { index, edge, v1, v2, seaQ, seaR, ...sea, pierX: shoreX + (sea.x - shoreX) * PIER_REACH, pierY: shoreY + (sea.y - shoreY) * PIER_REACH };
  });
  return { hexes, vertices, edges, harbors };
})();

export const CASCO_HEX_GEOMETRY = GEOMETRY.hexes;
export const CASCO_VERTEX_GEOMETRY = GEOMETRY.vertices;
export const CASCO_EDGE_GEOMETRY = GEOMETRY.edges;
export const CASCO_HARBOR_GEOMETRY = GEOMETRY.harbors;

/** The outline of the whole archipelago, walked once round its thirty shore edges. */
const COAST = (() => {
  const shore = CASCO_EDGE_GEOMETRY.filter((e) => e.hexes.length === 1);
  const walk: number[] = [shore[0]!.v1];
  let edge = shore[0]!;
  let here = edge.v2;
  while (here !== walk[0]) {
    walk.push(here);
    edge = shore.find((e) => e !== edge && (e.v1 === here || e.v2 === here))!;
    here = edge.v1 === here ? edge.v2 : edge.v1;
  }
  return `M${walk.map((v) => { const { x, y } = CASCO_VERTEX_GEOMETRY[v]!; return `${x.toFixed(2)} ${y.toFixed(2)}`; }).join('L')}Z`;
})();

/* ------------------------------------ Props ------------------------------------ */

export interface CascoBoardHex { readonly index: number; readonly terrain: CascoTerrain; readonly numberToken: number | null }
export interface CascoBoardVertex { readonly index: number; readonly ownerColor: CascoPlayerColor | null; readonly building: 'none' | 'outpost' | 'port_city' }
export interface CascoBoardEdge { readonly index: number; readonly ownerColor: CascoPlayerColor | null; readonly isLongestRoute?: boolean }
export interface CascoBoardHarbor { readonly index: number; readonly kind: CascoHarborKind; readonly ownedColor?: CascoPlayerColor | null }

export type CascoBuildPreviewKind = 'outpost' | 'port_city' | 'road' | 'robber';
export interface CascoCoachHighlight { readonly kind: 'vertex' | 'edge' | 'hex'; readonly index: number }
export interface CascoNewlyBuilt { readonly kind: 'road' | 'outpost' | 'port_city'; readonly index: number; readonly seq: number }

export interface CascoBoardProps {
  readonly hexes: readonly CascoBoardHex[];
  readonly robberHexIndex: number;
  readonly harbors: readonly CascoBoardHarbor[];
  readonly vertices: readonly CascoBoardVertex[];
  readonly edges: readonly CascoBoardEdge[];
  /** Places that may be chosen now. Nothing else on the board answers a press. */
  readonly clickableVertices?: ReadonlySet<number>;
  readonly onClickVertex?: (vertexIndex: number) => void;
  readonly clickableEdges?: ReadonlySet<number>;
  readonly onClickEdge?: (edgeIndex: number) => void;
  readonly clickableHexes?: ReadonlySet<number>;
  readonly onClickHex?: (hexIndex: number) => void;
  /** Tints the previews. */
  readonly activePlayerColor?: CascoPlayerColor;
  readonly buildPreviewKind?: CascoBuildPreviewKind | null;
  /** The total just rolled, which lights every hex that pays on it. */
  readonly highlightedRoll?: number | null;
  readonly vfxCues?: readonly CascoVfxCue[];
  readonly activeBanner?: CascoVfxCue | null;
  /** Pans and pinches under a finger, and shows the zoom controls. */
  readonly isPhone?: boolean;
  /** The coach's first choice. */
  readonly coachHighlight?: CascoCoachHighlight | null;
  /** The piece just placed. A new `seq` plays its landing again. */
  readonly newlyBuilt?: CascoNewlyBuilt | null;
}

const NOWHERE: ReadonlySet<number> = new Set();
const SILENT: readonly CascoVfxCue[] = [];
const INK = '#1b1206';
/** The Brigand stands to one side of his hex, and the number there slides clear of him. */
const BRIGAND_AT = { x: 24, y: -14 } as const;
const CHIT_ASIDE = { x: -14, y: 12 } as const;
/** With more sites than this open at once, each is marked by a ring and only the one pointed at shows its piece. */
const CROWD = 14;

/* ------------------------------------ Hover ------------------------------------ */

/** What the pointer is over, kept outside React so that crossing the board redraws one small badge and nothing else. */
function createHover() {
  let hex: number | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => hex,
    set: (next: number | null) => { if (next !== hex) { hex = next; for (const tell of listeners) tell(); } },
    subscribe: (tell: () => void) => { listeners.add(tell); return () => { listeners.delete(tell); }; },
  };
}
type Hover = ReturnType<typeof createHover>;

const describeHex = (hex: CascoBoardHex | undefined): string => (!hex ? 'open sea' : hex.numberToken === null ? TERRAIN_NAMES[hex.terrain] : `${TERRAIN_NAMES[hex.terrain]} ${hex.numberToken}`);

/** Floats over a corner of the board and takes no space, so it can come and go without moving anything. */
function HexBadge({ hover, hexes, robberHexIndex }: { hover: Hover; hexes: readonly CascoBoardHex[]; robberHexIndex: number }) {
  const over = useSyncExternalStore(hover.subscribe, hover.get);
  const hex = over === null ? undefined : hexes.find((h) => h.index === over);
  if (!hex) return null;
  const goods = hex.terrain === 'barren' ? null : RESOURCE_META[hex.terrain];
  const robbed = hex.index === robberHexIndex;
  return (
    <div className="pointer-events-none absolute bottom-2 left-2 z-10 flex items-center gap-2 rounded-[5px] px-2.5 py-1 text-[14px] leading-tight text-[#f1e8d3]" style={{ background: 'rgb(20 16 10 / .88)', boxShadow: 'inset 0 0 0 1px #a37e38, 0 2px 6px rgb(0 0 0 / .5)' }} data-casco-hex-badge>
      <span className="h-3 w-3 rotate-45 rounded-[2px]" style={{ background: goods?.color ?? '#a2957d', boxShadow: `0 0 0 1px ${goods?.light ?? '#e3dcc9'}` }} />
      <span className="font-display text-[13px] font-bold text-[#ffe9b8]">{describeHex(hex)}</span>
      <span>{robbed ? 'held by the Brigand' : goods ? `pays ${goods.label}` : 'pays nothing'}</span>
    </div>
  );
}

/* ------------------------------------ Still parts ------------------------------------ */

const { x: LEFT, y: TOP, width: WIDTH, height: HEIGHT } = CASCO_BOARD_VIEWBOX;
/** One brass corner of the tray, drawn for the upper left. */
const BRACKET = 'M1 1H46L40 13H21Q13 13 13 21V40L1 46Z';

/** The tray, its sea, and the dark timber rim the islands are set in. None of it ever changes. */
const Tray = memo(function Tray() {
  const [right, foot] = [LEFT + WIDTH, TOP + HEIGHT];
  return (
    <g pointerEvents="none">
      <rect x={LEFT + 2} y={TOP + 8} width={WIDTH - 4} height={HEIGHT} rx="6" fill="#050302" opacity=".38" />
      <g transform={`translate(${LEFT} ${TOP})`}><CascoSeaBackdropSvg width={WIDTH} height={HEIGHT} /></g>
      <g fill="none">
        <rect x={LEFT + 6} y={TOP + 6} width={WIDTH - 12} height={HEIGHT - 12} stroke="#1a0e06" strokeWidth="12" />
        <rect x={LEFT + 5.4} y={TOP + 5.4} width={WIDTH - 10.8} height={HEIGHT - 10.8} stroke="#5a3a1e" strokeWidth="8" />
        <path d={`M${LEFT + 2.4} ${foot - 3}V${TOP + 2.4}H${right - 3}`} stroke="#b07c48" strokeWidth="1.2" opacity=".8" />
        <rect x={LEFT + 11.6} y={TOP + 11.6} width={WIDTH - 23.2} height={HEIGHT - 23.2} stroke="#d9b563" strokeWidth="1.4" opacity=".85" />
        <rect x={LEFT + 14} y={TOP + 14} width={WIDTH - 28} height={HEIGHT - 28} stroke="#050c12" strokeWidth="3.4" opacity=".4" />
      </g>
      {([[LEFT, TOP, 1, 1], [right, TOP, -1, 1], [right, foot, -1, -1], [LEFT, foot, 1, -1]] as const).map(([x, y, sx, sy]) => (
        <g key={`${sx}${sy}`} transform={`translate(${x} ${y}) scale(${sx} ${sy})`}><path d={BRACKET} fill="url(#casco-brass)" stroke={INK} strokeWidth="1.2" strokeLinejoin="round" /><circle cx="8" cy="8" r="2.6" fill="#5c451b" stroke="#fbe9b4" strokeWidth=".8" /><circle cx="31" cy="7" r="1.7" fill="#5c451b" /><circle cx="7" cy="31" r="1.7" fill="#5c451b" /></g>
      ))}
      {/* Shoal water, the shadow the land throws, then the rim itself from its dark outer edge inwards. */}
      <g fill="none" strokeLinejoin="round">
        <path d={COAST} stroke="#7fd0d0" strokeWidth="92" opacity=".07" /><path d={COAST} stroke="#7fd0d0" strokeWidth="62" opacity=".1" />
        <path d={COAST} stroke="#bfe6ea" strokeWidth="42" opacity=".16" /><path d={COAST} stroke="#16485a" strokeWidth="39" opacity=".9" />
        <path d={COAST} transform="translate(3 8)" stroke="#03080c" strokeWidth="27" opacity=".55" />
        <path d={COAST} stroke="#170c05" strokeWidth="25" /><path d={COAST} stroke="#4b2e17" strokeWidth="21.6" /><path d={COAST} stroke="#6d4726" strokeWidth="15" />
        <path d={COAST} transform="translate(-.6 -1)" stroke="#a97845" strokeWidth="11" opacity=".55" /><path d={COAST} stroke="#3a220f" strokeWidth="8.4" /><path d={COAST} stroke="#d9b563" strokeWidth="5" opacity=".8" />
      </g>
    </g>
  );
});

const Tile = memo(function Tile({ index, terrain, numberToken, robbed, producing }: { index: number; terrain: CascoTerrain; numberToken: number | null; robbed: boolean; producing: boolean }) {
  const { x, y, q, r } = CASCO_HEX_GEOMETRY[index]!;
  return (
    <g data-casco-hex={index} role="img" aria-label={`${describeHex({ index, terrain, numberToken })}${robbed ? ', held by the Brigand' : ''}`}>
      <HexTerrainTileSvg terrain={terrain} cx={x} cy={y} radius={CASCO_HEX_RADIUS} robbed={robbed} producing={producing} variant={q + 2 * r + 8} />
    </g>
  );
});

const Chit = memo(function Chit({ index, value, robbed, hot }: { index: number; value: number; robbed: boolean; hot: boolean }) {
  const { x, y } = CASCO_HEX_GEOMETRY[index]!;
  return <NumberChitSvg value={value} cx={x + (robbed ? CHIT_ASIDE.x : 0)} cy={y + (robbed ? CHIT_ASIDE.y : 0)} blocked={robbed} hot={hot} />;
});

const Pier = memo(function Pier({ index, kind, ownedColor }: { index: number; kind: CascoHarborKind; ownedColor: CascoPlayerColor | null }) {
  const { pierX, pierY, v1, v2 } = CASCO_HARBOR_GEOMETRY[index]!;
  const [a, b] = [CASCO_VERTEX_GEOMETRY[v1]!, CASCO_VERTEX_GEOMETRY[v2]!];
  return <HarborPierSvg kind={kind} x={pierX} y={pierY} v1x={a.x} v1y={a.y} v2x={b.x} v2y={b.y} ownedColor={ownedColor} />;
});

/** Drops a piece into place. Naming it by `seq` makes the landing play again for each new piece. */
const Landing = ({ seq, children }: { seq: number | null; children: ReactNode }) => (seq === null ? <>{children}</> : <g key={seq} className="casco-build-pop">{children}</g>);

const Road = memo(function Road({ index, color, longest, seq }: { index: number; color: CascoPlayerColor; longest: boolean; seq: number | null }) {
  const { x1, y1, x2, y2 } = CASCO_EDGE_GEOMETRY[index]!;
  return <Landing seq={seq}><RoadSegmentSvg x1={x1} y1={y1} x2={x2} y2={y2} color={color} longest={longest} /></Landing>;
});

const Building = memo(function Building({ index, color, city, seq }: { index: number; color: CascoPlayerColor; city: boolean; seq: number | null }) {
  const { x, y } = CASCO_VERTEX_GEOMETRY[index]!;
  return <Landing seq={seq}>{city ? <PortCitySvg cx={x} cy={y} color={color} /> : <OutpostSvg cx={x} cy={y} color={color} />}</Landing>;
});

/* ------------------------------------ Places to act ------------------------------------ */

/** Anything on the board that can be pressed, by pointer or by key. */
function Target({ kind, index, label, onPress, children }: { kind: 'vertex' | 'edge' | 'hex'; index: number; label: string; onPress: ((index: number) => void) | undefined; children: ReactNode }) {
  return (
    <g
      role="button" tabIndex={0} aria-label={label} data-casco-target={kind} data-index={index} className="group cursor-pointer outline-none"
      onClick={() => onPress?.(index)}
      onKeyDown={(e: KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPress?.(index); } }}
    >
      {children}
    </g>
  );
}

/** Shown only while its target is pointed at or holds the keyboard. */
const ON_POINT = 'opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100';

function EdgeTarget({ index, color, label, onPress }: { index: number; color: CascoPlayerColor; label: string; onPress: ((index: number) => void) | undefined }) {
  const { x1, y1, x2, y2 } = CASCO_EDGE_GEOMETRY[index]!;
  const line = { x1, y1, x2, y2 };
  // Held short of the corners, so the glow reads as one edge and not as a web.
  const trim = (from: number, to: number) => from + (to - from) * 0.2;
  const inner = { x1: trim(x1, x2), y1: trim(y1, y2), x2: trim(x2, x1), y2: trim(y2, y1) };
  return (
    <Target kind="edge" index={index} label={label} onPress={onPress}>
      <line {...inner} stroke="#fff3b8" strokeWidth="19" strokeLinecap="round" className={ON_POINT} />
      <RoadSegmentSvg {...line} color={color} ghost />
      <g className={ON_POINT}><RoadSegmentSvg {...line} color={color} /></g>
      <line {...line} stroke="transparent" strokeWidth="22" pointerEvents="stroke" />
    </Target>
  );
}

function VertexTarget({ index, color, city, crowded, label, onPress }: { index: number; color: CascoPlayerColor; city: boolean; crowded: boolean; label: string; onPress: ((index: number) => void) | undefined }) {
  const { x, y } = CASCO_VERTEX_GEOMETRY[index]!;
  const p = CASCO_PLAYER_PALETTE[color];
  return (
    <Target kind="vertex" index={index} label={label} onPress={onPress}>
      {city ? (
        // An outpost already stands here, so the place is ringed and an arrow offers the next size up.
        <g transform={`translate(${x} ${y})`}>
          <circle cy="-3" r="23" fill="none" stroke={INK} strokeWidth="5" opacity=".7" /><circle cy="-3" r="23" fill="none" stroke="#ffe08a" strokeWidth="2.6" /><circle cy="-3" r="23" fill="none" stroke="#fff3b8" strokeWidth="2.4" className="casco-site-pulse" />
          <g transform="translate(-18 -20)"><circle r="8.4" fill={p.base} stroke="#fff6e0" strokeWidth="1.8" /><path d="M0-4.6L4.400 .6H1.600V4.400H-1.6V.6H-4.4Z" fill={p.ink} /></g>
        </g>
      ) : crowded ? (
        <g transform={`translate(${x} ${y})`}><circle r="9.4" fill={INK} opacity=".62" /><circle r="7.6" fill={p.base} fillOpacity=".72" stroke="#fff3b8" strokeWidth="2.2" /><circle r="2.4" fill="#fffbe6" /></g>
      ) : <OutpostSvg cx={x} cy={y} color={color} ghost pulse scale={0.94} />}
      <g className={ON_POINT}>{city ? <PortCitySvg cx={x} cy={y} color={color} pulse /> : <OutpostSvg cx={x} cy={y} color={color} pulse />}</g>
      <circle cx={x} cy={y} r="18" fill="transparent" />
    </Target>
  );
}

function HexTarget({ index, brigand, label, onPress }: { index: number; brigand: boolean; label: string; onPress: ((index: number) => void) | undefined }) {
  const { x, y } = CASCO_HEX_GEOMETRY[index]!;
  return (
    <Target kind="hex" index={index} label={label} onPress={onPress}>
      <g transform={`translate(${x} ${y})`}>
        <polygon points={hexCornerPoints(58)} fill="transparent" />
        <g fill="none" strokeLinejoin="round"><polygon points={hexCornerPoints(46)} stroke={INK} strokeWidth="5.6" opacity=".8" /><polygon points={hexCornerPoints(46)} stroke={brigand ? '#f5848c' : '#ffe08a'} strokeWidth="2.8" /></g>
        <g className="casco-hex-pulse" fill="none"><polygon points={hexCornerPoints(41.600)} stroke="#fff3b8" strokeWidth="1.4" /></g>
        <g className={ON_POINT}>
          <polygon points={hexCornerPoints(54)} fill={brigand ? '#a12335' : '#ffe08a'} fillOpacity=".26" stroke="#fff3b8" strokeWidth="3.4" strokeLinejoin="round" />
          {brigand && <g opacity=".86"><BrigandPieceSvg cx={BRIGAND_AT.x} cy={BRIGAND_AT.y} /></g>}
        </g>
      </g>
    </Target>
  );
}

/* ------------------------------------ The coach ------------------------------------ */

const coachSpot = ({ kind, index }: CascoCoachHighlight): CascoPoint | undefined => {
  if (kind === 'vertex') return CASCO_VERTEX_GEOMETRY[index];
  if (kind === 'hex') return CASCO_HEX_GEOMETRY[index];
  const e = CASCO_EDGE_GEOMETRY[index];
  return e && { x: (e.x1 + e.x2) / 2, y: (e.y1 + e.y2) / 2 };
};

/** A soft brass halo, laid under the pieces. */
function CoachHalo({ at }: { at: CascoCoachHighlight }) {
  const spot = coachSpot(at);
  if (!spot) return null;
  const e = at.kind === 'edge' ? CASCO_EDGE_GEOMETRY[at.index]! : null;
  const rings = (e
    ? [[40, 0.16], [30, 0.24], [21, 0.4]].map(([w, o]) => <line key={w} x1={e.x1 - spot.x} y1={e.y1 - spot.y} x2={e.x2 - spot.x} y2={e.y2 - spot.y} stroke="#ffd45e" strokeWidth={w} strokeLinecap="round" opacity={o} />)
    : at.kind === 'hex'
      ? [[17, 0.2], [10, 0.34], [4, 0.95]].map(([w, o]) => <polygon key={w} points={hexCornerPoints(56)} fill="none" stroke="#ffd45e" strokeWidth={w} strokeLinejoin="round" opacity={o} />)
      : [[35, 0.16], [29, 0.24], [23, 0.4]].map(([r, o]) => <circle key={r} r={r} fill="#ffd45e" opacity={o} />));
  return (
    <g key={`${at.kind}${at.index}`} transform={`translate(${spot.x} ${spot.y})`} pointerEvents="none" data-casco-coach={at.kind}>
      {rings}
      {at.kind !== 'hex' && <circle r="27" fill="none" stroke="#ffe08a" strokeWidth="2" className="casco-site-pulse" />}
    </g>
  );
}

/** The coach's star, hung clear of the place it marks. */
function CoachStar({ at }: { at: CascoCoachHighlight }) {
  const spot = coachSpot(at);
  if (!spot) return null;
  const [dx, dy] = at.kind === 'hex' ? [0, -43] : [19, -23];
  return (
    <g transform={`translate(${spot.x + dx} ${spot.y + dy})`} pointerEvents="none">
      <circle r="9.6" fill="url(#casco-brass)" stroke={INK} strokeWidth="1.4" /><path d="M0-6.4L1.800-2.2L6.200-1.9L2.800 1L3.900 5.4L0 3L-3.9 5.4L-2.8 1L-6.200-1.9L-1.800-2.2Z" fill="#fffbe6" stroke={INK} strokeWidth=".9" strokeLinejoin="round" />
    </g>
  );
}

/* ------------------------------------ The board ------------------------------------ */

const ZOOM_STEP = 1.45;

function ZoomControls({ onZoom, onFit }: { onZoom: (factor: number) => void; onFit: () => void }) {
  const pill = (name: string, label: string, face: ReactNode, run: () => void) => (
    <button type="button" data-casco-zoom={name} aria-label={label} onClick={run} className="group flex h-11 w-11 items-center justify-center">
      <span className="flex h-[34px] w-[36px] items-center justify-center rounded-[7px] text-[13px] font-bold text-[#ffe9b8] group-active:scale-95" style={{ background: 'rgb(20 16 10 / .84)', boxShadow: 'inset 0 0 0 1.5px #a37e38, 0 2px 6px rgb(0 0 0 / .5)' }}>{face}</span>
    </button>
  );
  return (
    <div className="absolute left-0.5 top-0.5 z-10 flex" role="group" aria-label="Board view">
      {pill('in', 'Zoom in', <Plus size={18} />, () => onZoom(ZOOM_STEP))}
      {pill('out', 'Zoom out', <Minus size={18} />, () => onZoom(1 / ZOOM_STEP))}
      {pill('fit', 'Fit the whole board', 'Fit', onFit)}
    </div>
  );
}

const nearest = (open: ReadonlySet<number>, spot: (index: number) => CascoPoint | undefined, at: CascoPoint, reach: number): number | null => {
  let best: number | null = null;
  let least = reach;
  for (const index of open) {
    const p = spot(index);
    const d = p ? Math.hypot(p.x - at.x, p.y - at.y) : Infinity;
    if (d < least) { least = d; best = index; }
  }
  return best;
};

export const CascoBoard = memo(function CascoBoard(props: CascoBoardProps) {
  const {
    hexes, robberHexIndex, harbors, vertices, edges, clickableVertices = NOWHERE, onClickVertex, clickableEdges = NOWHERE, onClickEdge, clickableHexes = NOWHERE, onClickHex,
    activePlayerColor = 'crimson', buildPreviewKind = null, highlightedRoll = null, vfxCues = SILENT, activeBanner = null, isPhone = false, coachHighlight = null, newlyBuilt = null,
  } = props;
  const [hover] = useState(createHover);
  const gestures = useCascoBoardGestures({
    enabled: isPhone, boardWidth: WIDTH, boardHeight: HEIGHT,
    // A thumb that lands beside a small target still gets it, and on open land it reads the hex instead.
    onTap: (point, reach) => {
      const at = { x: point.x + LEFT, y: point.y + TOP };
      const vertex = nearest(clickableVertices, (i) => CASCO_VERTEX_GEOMETRY[i], at, reach);
      if (vertex !== null) { onClickVertex?.(vertex); return true; }
      const edge = nearest(clickableEdges, (i) => coachSpot({ kind: 'edge', index: i }), at, reach);
      if (edge !== null) { onClickEdge?.(edge); return true; }
      const land = CASCO_HEX_GEOMETRY.find((h) => Math.hypot(h.x - at.x, h.y - at.y) < HALF_WIDTH);
      hover.set(land && land.index !== hover.get() ? land.index : null);
      return false;
    },
  });

  const pays = (hex: CascoBoardHex): boolean => highlightedRoll !== null && hex.numberToken === highlightedRoll && hex.index !== robberHexIndex;
  const landed = (kind: CascoNewlyBuilt['kind'], index: number): number | null => (newlyBuilt?.kind === kind && newlyBuilt.index === index ? newlyBuilt.seq : null);
  const beside = useMemo(() => {
    const named = new Map(hexes.map((h) => [h.index, describeHex(h)] as const));
    return (touching: readonly number[]) => touching.map((i) => named.get(i) ?? 'open sea').join(', ');
  }, [hexes]);
  const robber = CASCO_HEX_GEOMETRY[robberHexIndex];
  const city = buildPreviewKind === 'port_city';

  const board = (
    <svg
      viewBox={`${LEFT} ${TOP} ${WIDTH} ${HEIGHT}`} preserveAspectRatio="xMidYMid meet" className="block h-full w-full" style={{ overflow: 'visible' }} role="group" aria-label="Isles of Casco board" data-casco-board
      {...(isPhone ? {} : {
        onPointerOver: (e: PointerEvent) => { const el = (e.target as Element).closest('[data-casco-hex]'); hover.set(el ? Number(el.getAttribute('data-casco-hex')) : null); },
        onPointerLeave: () => hover.set(null),
      })}
    >
      <Tray />
      {hexes.map((h) => <Tile key={h.index} index={h.index} terrain={h.terrain} numberToken={h.numberToken} robbed={h.index === robberHexIndex} producing={pays(h)} />)}
      <g pointerEvents="none">
        {harbors.map((h) => <Pier key={h.index} index={h.index} kind={h.kind} ownedColor={h.ownedColor ?? null} />)}
        {hexes.map((h) => h.numberToken !== null && <Chit key={h.index} index={h.index} value={h.numberToken} robbed={h.index === robberHexIndex} hot={pays(h)} />)}
        {coachHighlight && <CoachHalo at={coachHighlight} />}
        {edges.map((e) => e.ownerColor && <Road key={e.index} index={e.index} color={e.ownerColor} longest={e.isLongestRoute ?? false} seq={landed('road', e.index)} />)}
      </g>
      {[...clickableEdges].map((i) => CASCO_EDGE_GEOMETRY[i] && <EdgeTarget key={i} index={i} color={activePlayerColor} label={`Build a road beside ${beside(CASCO_EDGE_GEOMETRY[i].hexes)}`} onPress={onClickEdge} />)}
      <g pointerEvents="none">
        {vertices.map((v) => v.ownerColor && v.building !== 'none' && <Building key={v.index} index={v.index} color={v.ownerColor} city={v.building === 'port_city'} seq={landed(v.building, v.index)} />)}
      </g>
      {[...clickableVertices].map((i) => CASCO_VERTEX_GEOMETRY[i] && <VertexTarget key={i} index={i} color={activePlayerColor} city={city} crowded={clickableVertices.size > CROWD} label={`Build ${city ? 'a port city' : 'an outpost'} beside ${beside(CASCO_VERTEX_GEOMETRY[i].hexes)}`} onPress={onClickVertex} />)}
      {robber && <g pointerEvents="none"><BrigandPieceSvg cx={robber.x + BRIGAND_AT.x} cy={robber.y + BRIGAND_AT.y} /></g>}
      {[...clickableHexes].map((i) => CASCO_HEX_GEOMETRY[i] && <HexTarget key={i} index={i} brigand={buildPreviewKind === 'robber'} label={`${buildPreviewKind === 'robber' ? 'Send the Brigand to' : 'Choose'} ${beside([i])}`} onPress={onClickHex} />)}
      {coachHighlight && <CoachStar at={coachHighlight} />}
      <CascoBoardVfxLayer cues={vfxCues} hexRadius={CASCO_HEX_RADIUS} />
    </svg>
  );

  return (
    <div className="relative h-full min-h-0 w-full flex-1 overflow-hidden" data-casco-board-slot>
      <CascoSvgDefs />
      {isPhone ? (
        <div ref={gestures.surface} className="absolute inset-0" style={{ touchAction: 'none' }} data-casco-surface {...gestures.handlers}>
          <div ref={gestures.stage} className="casco-board-stage h-full w-full">{board}</div>
        </div>
      ) : <div className="absolute inset-0">{board}</div>}
      <HexBadge hover={hover} hexes={hexes} robberHexIndex={robberHexIndex} />
      {isPhone && <ZoomControls onZoom={gestures.zoomBy} onFit={gestures.fit} />}
      <CascoBannerVfxOverlay activeBanner={activeBanner} />
    </div>
  );
});
