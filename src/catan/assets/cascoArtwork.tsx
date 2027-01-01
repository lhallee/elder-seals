/**
 * Woodcut art for Isles of Casco. Pieces are drawn round (0,0) and placed by a plain transform, so the same figure
 * sits on the board, in a card or beside a line of text. Mount <CascoSvgDefs /> once per page: the gradients,
 * hatches and the one clip are shared by id.
 *
 * Everything here holds still. A class from the game's stylesheet moves a piece only while it is tumbling, pulsing or landing,
 * by transform and opacity alone.
 */
import { memo, type ReactNode } from 'react';

/* ------------------------------------ Types and tables ------------------------------------ */

export type CascoResource = 'timber' | 'granite' | 'wool' | 'wheat' | 'iron';
export type CascoTerrain = CascoResource | 'barren';
export type CascoHarborKind = 'generic' | CascoResource;
export type CascoDevKind = 'coast_guard' | 'maritime_charter' | 'road_works' | 'bountiful_catch' | 'harbor_monopoly';
export type CascoPlayerColor = 'crimson' | 'cobalt' | 'emerald' | 'amber';
export type CascoAwardKind = 'longest_route' | 'largest_watch';
export type CascoEmblem = 'diamond' | 'buoy' | 'spruce' | 'cross';

export const CASCO_RESOURCES: readonly CascoResource[] = ['timber', 'granite', 'wool', 'wheat', 'iron'];

export interface CascoPlayerInk {
  readonly name: string;
  readonly base: string;
  readonly light: string;
  readonly dark: string;
  /** Lettering that reads on `base`. */
  readonly ink: string;
  /** A shape for each player, so colour is never the only cue. */
  readonly emblem: CascoEmblem;
  /** The emblem's outline, in a field of ten units round (0,0). Fill it with the even-odd rule. */
  readonly emblemPath: string;
}

export const CASCO_PLAYER_PALETTE: Readonly<Record<CascoPlayerColor, CascoPlayerInk>> = {
  crimson: { name: 'Beacon Red', base: '#c83742', light: '#f5848c', dark: '#6d131d', ink: '#fff6e8', emblem: 'diamond', emblemPath: 'M0-5.2L5.2 0L0 5.2L-5.2 0Z' },
  cobalt: { name: 'Clipper Blue', base: '#2568c4', light: '#7ab3f8', dark: '#103166', ink: '#eef6ff', emblem: 'buoy', emblemPath: 'M0-4.8A4.8 4.8 0 1 1 0 4.8A4.8 4.8 0 1 1 0-4.8ZM0-2A2 2 0 1 0 0 2A2 2 0 1 0 0-2Z' },
  emerald: { name: 'Spruce Green', base: '#1d855c', light: '#6ad4a6', dark: '#0a422c', ink: '#ecfff7', emblem: 'spruce', emblemPath: 'M0-5.4L5.2 4.2H-5.2Z' },
  amber: { name: 'Brass Ochre', base: '#d48a1a', light: '#ffd06e', dark: '#6b4005', ink: '#231504', emblem: 'cross', emblemPath: 'M-1.7-5H1.7V-1.7H5V1.7H1.7V5H-1.7V1.7H-5V-1.7H-1.7Z' },
};

export interface CascoResourceMeta {
  readonly name: string;
  readonly label: string;
  readonly terrainName: string;
  /** Card face, its lit tint, and the dark trim round it. */
  readonly color: string;
  readonly light: string;
  readonly trim: string;
  readonly ink: string;
}

export const RESOURCE_META: Readonly<Record<CascoResource, CascoResourceMeta>> = {
  timber: { name: 'Spruce Timber', label: 'Timber', terrainName: 'Spruce Forest', color: '#2f6f4a', light: '#9fd0a4', trim: '#123524', ink: '#f0fbee' },
  granite: { name: 'Red Granite', label: 'Granite', terrainName: 'Red Granite Quarry', color: '#b9604a', light: '#f0b9a0', trim: '#5c2418', ink: '#fff3ea' },
  wool: { name: 'Coastal Wool', label: 'Wool', terrainName: 'Coastal Pasture', color: '#7fae4c', light: '#d8eca4', trim: '#2f4d1c', ink: '#16240b' },
  wheat: { name: 'River Wheat', label: 'Wheat', terrainName: 'River Wheat', color: '#dba136', light: '#fbe2a0', trim: '#6b4510', ink: '#2b1a05' },
  iron: { name: 'Katahdin Iron', label: 'Iron', terrainName: 'Katahdin Iron Crags', color: '#56688f', light: '#c0cdea', trim: '#1f2944', ink: '#f2f6ff' },
};

export const TERRAIN_NAMES: Readonly<Record<CascoTerrain, string>> = {
  timber: RESOURCE_META.timber.terrainName,
  granite: RESOURCE_META.granite.terrainName,
  wool: RESOURCE_META.wool.terrainName,
  wheat: RESOURCE_META.wheat.terrainName,
  iron: RESOURCE_META.iron.terrainName,
  barren: 'Fogbound Barrens',
};

export const DEV_CARD_META: Readonly<Record<CascoDevKind, { readonly name: string; readonly rule: string; readonly color: string; readonly trim: string }>> = {
  coast_guard: { name: 'Coast Guard', rule: 'Move the Brigand and take one card from a player beside it.', color: '#2c5a7c', trim: '#10283c' },
  maritime_charter: { name: 'Maritime Charter', rule: 'Worth one Victory Point, kept secret until you win.', color: '#9a2f3d', trim: '#45101a' },
  road_works: { name: 'Road Works', rule: 'Build two roads at no cost.', color: '#8a5a2c', trim: '#3f260f' },
  bountiful_catch: { name: 'Bountiful Catch', rule: 'Take any two resources from the supply.', color: '#2c7f78', trim: '#0d3a38' },
  harbor_monopoly: { name: 'Harbor Monopoly', rule: 'Name a resource and every player hands you all they hold.', color: '#6a4a94', trim: '#2b1a45' },
};

/* -------------------------------------- Geometry -------------------------------------- */

const INK = '#241b13';
const PIECE_INK = '#1b1206';
const BONE = '#f1e8d3';
const BRASS = '#d9b563';
const SERIF = "'Cinzel','Palatino Linotype','Book Antiqua',Palatino,serif";
const COS30 = Math.sqrt(3) / 2;
const TILE_R = 64;
const LAND_R = 58.5;

type Pt = readonly [number, number];
const n3 = (v: number): string => String(Math.round(v * 1000) / 1000);
const pts = (list: readonly Pt[]): string => list.map(([x, y]) => `${n3(x)},${n3(y)}`).join(' ');
const put = (x: number, y: number, s = 1): string => `translate(${n3(x)} ${n3(y)})${s === 1 ? '' : ` scale(${n3(s)})`}`;

/** Corners at -90, -30, 30, 90, 150 and 210 degrees, built from exact half steps so neighbours share them. */
const hexCorners = (r: number, cx = 0, cy = 0): readonly Pt[] => {
  const [w, h] = [r * COS30, r / 2];
  return [[cx, cy - r], [cx + w, cy - h], [cx + w, cy + h], [cx, cy + r], [cx - w, cy + h], [cx - w, cy - h]];
};

export function hexCornerPoints(radius: number, cx = 0, cy = 0): string {
  return pts(hexCorners(radius, cx, cy));
}

const HEX_OUTER = hexCornerPoints(TILE_R);
const HEX_LAND = hexCornerPoints(LAND_R);

/** The sandy shore: six plates round the land, each lit by the way it faces. */
const SHORE = (() => {
  const inks = ['#f0deb2', '#d6bd88', '#97794a', '#84683d', '#c9ad76', '#f8ebc8'];
  const [far, near] = [hexCorners(TILE_R), hexCorners(LAND_R)];
  return inks.map((ink, i) => ({ ink, at: pts([far[i]!, far[(i + 1) % 6]!, near[(i + 1) % 6]!, near[i]!]) }));
})();

/* -------------------------------------- Shared defs -------------------------------------- */

const Stops = ({ of }: { of: readonly (readonly [number, string, number?])[] }) => (
  <>{of.map(([offset, color, opacity]) => <stop key={offset} offset={offset} stopColor={color} {...(opacity === undefined ? {} : { stopOpacity: opacity })} />)}</>
);

const LAND_GRADIENTS: Readonly<Record<CascoTerrain, readonly (readonly [number, string])[]>> = {
  timber: [[0, '#b9d6b0'], [0.28, '#5c9a6a'], [0.6, '#2b6a47'], [1, '#143c29']],
  granite: [[0, '#f6d3bd'], [0.35, '#e0a088'], [0.7, '#bf6f57'], [1, '#8b4232']],
  wool: [[0, '#dceca6'], [0.4, '#a9cf68'], [0.75, '#79ab47'], [1, '#4b7c31']],
  wheat: [[0, '#fdeeb9'], [0.35, '#f2c95c'], [0.7, '#dc9f30'], [1, '#a86c1b']],
  iron: [[0, '#c3d0ea'], [0.35, '#8496c0'], [0.7, '#4c5c86'], [1, '#29334f']],
  barren: [[0, '#e3dcc9'], [0.4, '#c6baa0'], [0.75, '#a2957d'], [1, '#756a58']],
};

export function CascoSvgDefs() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden>
      <defs>
        <clipPath id="casco-land-clip"><polygon points={HEX_LAND} /></clipPath>
        {(Object.keys(LAND_GRADIENTS) as CascoTerrain[]).map((t) => (
          <linearGradient key={t} id={`casco-land-${t}`} gradientUnits="userSpaceOnUse" x1="-14" y1="-60" x2="14" y2="62"><Stops of={LAND_GRADIENTS[t]} /></linearGradient>
        ))}
        <radialGradient id="casco-sea" cx=".5" cy=".46" r=".78"><Stops of={[[0, '#245a72'], [0.38, '#163442'], [0.74, '#0e2130'], [1, '#081016']]} /></radialGradient>
        <linearGradient id="casco-water" x1="0" y1="0" x2="0" y2="1"><Stops of={[[0, '#bfe3ea'], [0.5, '#4f9db6'], [1, '#1f5d78']]} /></linearGradient>
        <linearGradient id="casco-brass" x1="0" y1="0" x2="1" y2="1"><Stops of={[[0, '#fbe9b4'], [0.3, '#c69c49'], [0.55, '#7c5e28'], [0.75, '#dcb865'], [1, '#5c451b']]} /></linearGradient>
        <linearGradient id="casco-gilt" x1="0" y1="0" x2="0" y2="1"><Stops of={[[0, '#fff3c9'], [0.45, '#e5c06a'], [1, '#98712c']]} /></linearGradient>
        <radialGradient id="casco-parch" cx=".4" cy=".32" r=".8"><Stops of={[[0, '#fbf5e6'], [0.6, '#eadcbd'], [1, '#c3a976']]} /></radialGradient>
        <radialGradient id="casco-iron" cx=".4" cy=".3" r=".85"><Stops of={[[0, '#5b5f6b'], [0.5, '#2b2e37'], [1, '#0d0e13']]} /></radialGradient>
        <linearGradient id="casco-cloak" x1="0" y1="0" x2="1" y2="1"><Stops of={[[0, '#4d4a60'], [0.42, '#211f2c'], [1, '#08070d']]} /></linearGradient>
        <linearGradient id="casco-wood" x1="0" y1="0" x2="0" y2="1"><Stops of={[[0, '#c89a62'], [0.5, '#93643a'], [1, '#573519']]} /></linearGradient>
        <linearGradient id="casco-steel" x1="0" y1="0" x2="0" y2="1"><Stops of={[[0, '#e2eaf8'], [0.4, '#8c9cbe'], [1, '#3a4664']]} /></linearGradient>
        <linearGradient id="casco-ivory" x1="0" y1="0" x2="1" y2="1"><Stops of={[[0, '#fffaf0'], [0.55, '#efe2c5'], [1, '#c9b387']]} /></linearGradient>
        <linearGradient id="casco-mahogany" x1="0" y1="0" x2="1" y2="1"><Stops of={[[0, '#b0503c'], [0.5, '#7a2a20'], [1, '#43130f']]} /></linearGradient>
        <radialGradient id="casco-lamp" cx=".5" cy=".5" r=".5"><Stops of={[[0, '#fff3c2', 1], [0.35, '#ffb547', 0.9], [1, '#ff7a1a', 0]]} /></radialGradient>
        <radialGradient id="casco-harvest" cx=".5" cy=".5" r=".5"><Stops of={[[0, '#fff3c2', 0.1], [0.6, '#ffdc7a', 0.28], [1, '#ffc640', 0.72]]} /></radialGradient>
        <radialGradient id="casco-mist" cx=".5" cy=".5" r=".5"><Stops of={[[0, '#fbf8f0', 0.88], [0.55, '#f1ede2', 0.5], [1, '#e9e4d6', 0]]} /></radialGradient>
        <radialGradient id="casco-edge-shade" gradientUnits="userSpaceOnUse" cx="-8" cy="-12" r="76"><Stops of={[[0.6, '#150d05', 0], [1, '#150d05', 0.5]]} /></radialGradient>
        <radialGradient id="casco-shoal" cx=".5" cy=".5" r=".5"><Stops of={[[0.5, '#7fd0d0', 0.34], [0.8, '#3f93a6', 0.16], [1, '#2a6d84', 0]]} /></radialGradient>
        <pattern id="casco-hatch" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(38)"><path d="M0 0V3" stroke={INK} strokeWidth=".8" opacity=".5" /></pattern>
        <pattern id="casco-hatch-light" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(-42)"><path d="M0 0V3" stroke={BONE} strokeWidth=".7" opacity=".5" /></pattern>
        <pattern id="casco-cross" width="3.4" height="3.4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V3.4M0 0H3.4" stroke={INK} strokeWidth=".7" opacity=".5" /></pattern>
      </defs>
    </svg>
  );
}

/** A picture that stands by itself in HTML, in a square field round (0,0). */
function Plate({ size, box, className, title, children }: { size: number; box: number; className?: string | undefined; title?: string; children: ReactNode }) {
  return (
    <svg viewBox={`${-box / 2} ${-box / 2} ${box} ${box}`} width={size} height={size} className={className} style={{ overflow: 'visible', flexShrink: 0 }}
      strokeLinecap="round" strokeLinejoin="round" {...(title ? { role: 'img', 'aria-label': title } : { 'aria-hidden': true })}>
      {children}
    </svg>
  );
}

/* -------------------------------------- Compass rose -------------------------------------- */

/** One point of a rose, split down its middle into a lit half and a dark one. */
function RosePoints({ count, far, near, lit, dark, turn = 0 }: { count: number; far: number; near: number; lit: string; dark: string; turn?: number }) {
  const arm = (deg: number, r: number): Pt => [r * Math.sin((deg * Math.PI) / 180), -r * Math.cos((deg * Math.PI) / 180)];
  return (
    <>{Array.from({ length: count }, (_, i) => {
      const deg = turn + (i * 360) / count;
      const half = 180 / count;
      return (
        <g key={i} stroke={INK} strokeWidth=".5">
          <polygon points={pts([[0, 0], arm(deg - half, near), arm(deg, far)])} fill={lit} />
          <polygon points={pts([[0, 0], arm(deg, far), arm(deg + half, near)])} fill={dark} />
        </g>
      );
    })}</>
  );
}

const ticks = (count: number, inner: number, outer: number): string => Array.from({ length: count }, (_, i) => {
  const a = (i * 2 * Math.PI) / count;
  return `M${n3(inner * Math.sin(a))} ${n3(-inner * Math.cos(a))}L${n3(outer * Math.sin(a))} ${n3(-outer * Math.cos(a))}`;
}).join('');
const TICKS_FINE = ticks(72, 25.4, 27.4);
const TICKS_BOLD = ticks(24, 24.6, 27.4);

export function CascoCrestSvg({ size = 96, className }: { size?: number; className?: string }) {
  return (
    <Plate size={size} box={68} className={className} title="Isles of Casco crest">
      <circle r="32" fill="url(#casco-brass)" stroke={PIECE_INK} strokeWidth="1" />
      <circle r="29.2" fill="#0c1720" stroke="#f3dda0" strokeWidth=".7" />
      <path d={TICKS_FINE} stroke={BRASS} strokeWidth=".5" />
      <path d={TICKS_BOLD} stroke="#f3dda0" strokeWidth=".9" />
      <circle r="23.6" fill="url(#casco-sea)" stroke={BRASS} strokeWidth=".8" />
      <g fill="none" stroke="#7fc4cf" strokeWidth=".5" opacity=".55">
        <path d="M-20 10Q-15 7-10 10T0 10T10 10T20 10M-17 15Q-12 12-7 15T3 15T13 15M-11 19.5Q-7 17-3 19.5T5 19.5T11 19.5" />
      </g>
      <g opacity=".96"><RosePoints count={4} far={17} near={4} lit="#d9b563" dark="#785c26" turn={45} /><RosePoints count={4} far={22.6} near={4.6} lit="#fff3c9" dark="#b89347" /></g>
      {/* Three islands under the rose, the middle one with its light. */}
      <g stroke={PIECE_INK} strokeWidth=".8">
        <path d="M-20 11L-15 5.5L-11.5 7.5L-8 11.6Z" fill="#2f6f4a" /><path d="M8 11.6L12 6.4L16 8L20 11Z" fill="#b9604a" />
        <path d="M-10 13.6L-5.5 7.4L0 5.6L6 8L10.6 13.6Q0 16.4-10 13.6Z" fill="#7fae4c" /><path d="M-10 13.6Q0 16.4 10.6 13.6L8.4 11Q0 13.4-8.2 11.2Z" fill="#dcc48f" />
        <path d="M-2.2 7.6L-1.3-3.6H1.3L2.2 7.6Z" fill="#fff6e8" /><path d="M-1.9 3.6L-1.6 0H1.6L1.9 3.6Z" fill="#c83742" /><path d="M-1.9-3.6V-6.4H1.9V-3.6Z" fill="#ffd06e" /><path d="M-2.6-6.4L0-9.4L2.6-6.4Z" fill="#6d131d" />
      </g>
      <path d="M-2.4-5L-15-9.6V-3Z" fill="#ffe9ad" opacity=".42" /><path d="M2.4-5L15-9.6V-3Z" fill="#ffe9ad" opacity=".42" />
      <path d="M-27-17A32 32 0 0 1-3-31.8" fill="none" stroke="#fffdf0" strokeWidth=".9" opacity=".75" />
    </Plate>
  );
}

/* -------------------------------------- The chart -------------------------------------- */

const SOUNDINGS: readonly (readonly [number, number, number])[] = [
  [0.07, 0.16, 42], [0.13, 0.43, 31], [0.06, 0.68, 57], [0.17, 0.88, 64], [0.31, 0.06, 28], [0.38, 0.94, 49], [0.56, 0.04, 33], [0.69, 0.1, 38], [0.9, 0.13, 71], [0.95, 0.38, 66], [0.88, 0.57, 45], [0.6, 0.95, 53], [0.25, 0.79, 22], [0.79, 0.26, 24],
];
const SWELLS: readonly Pt[] = [[0.1, 0.3], [0.05, 0.53], [0.19, 0.12], [0.12, 0.79], [0.29, 0.93], [0.47, 0.96], [0.84, 0.08], [0.93, 0.25], [0.93, 0.49], [0.44, 0.05], [0.73, 0.94], [0.21, 0.63]];

/** An uneven closed curve round the middle of the chart, like a hand-cut depth line. */
const contour = (w: number, h: number, scale: number, wobble: number): string => {
  const ring = Array.from({ length: 14 }, (_, i): Pt => {
    const a = (i * 2 * Math.PI) / 14;
    const k = scale * (1 + wobble * Math.sin(i * 2.3 + scale * 7));
    return [w / 2 + w * 0.5 * k * Math.cos(a), h / 2 + h * 0.5 * k * Math.sin(a)];
  });
  const mid = (a: Pt, b: Pt): string => `${n3((a[0] + b[0]) / 2)} ${n3((a[1] + b[1]) / 2)}`;
  return `M${mid(ring[13]!, ring[0]!)}${ring.map((p, i) => `Q${n3(p[0])} ${n3(p[1])} ${mid(p, ring[(i + 1) % 14]!)}`).join('')}Z`;
};

const rhumbs = (x: number, y: number, reach: number): string => Array.from({ length: 32 }, (_, i) => {
  const a = (i * Math.PI) / 16;
  return `M${n3(x)} ${n3(y)}L${n3(x + reach * Math.cos(a))} ${n3(y + reach * Math.sin(a))}`;
}).join('');

export const CascoSeaBackdropSvg = memo(function CascoSeaBackdropSvg({ width, height }: { width: number; height: number }) {
  const unit = Math.min(width, height);
  const rose = unit * 0.105;
  const [rx, ry] = [width - rose * 1.45, height - rose * 1.45];
  const reach = width + height;
  const cell = unit / 24;
  const scale = (length: number, along: (t: number) => string) => Array.from({ length: Math.floor(length / cell / 2) }, (_, i) => along((2 * i + 0.5) * cell)).join('');
  return (
    <svg x="0" y="0" width={width} height={height} viewBox={`0 0 ${width} ${height}`} overflow="hidden" aria-hidden>
      <rect width={width} height={height} fill="url(#casco-sea)" />
      <path d={rhumbs(rx, ry, reach)} stroke={BRASS} strokeWidth=".6" opacity=".15" />
      <path d={rhumbs(width * 0.12, height * 0.1, reach)} stroke="#8fd0d8" strokeWidth=".5" opacity=".08" />
      <ellipse cx={width / 2} cy={height / 2} rx={width * 0.49} ry={height * 0.49} fill="url(#casco-shoal)" />
      <g fill="none" stroke="#9fdbe0">
        <path d={contour(width, height, 0.8, 0.018)} strokeWidth="1.4" opacity=".3" /><path d={contour(width, height, 0.86, 0.022)} strokeWidth=".9" opacity=".24" />
        <path d={contour(width, height, 0.94, 0.028)} strokeWidth=".8" opacity=".18" /><path d={contour(width, height, 1.05, 0.034)} strokeWidth=".7" opacity=".14" /><path d={contour(width, height, 1.19, 0.04)} strokeWidth=".7" opacity=".1" />
      </g>
      <g fill="none" stroke="#bfe6ea" strokeWidth="1" strokeLinecap="round" opacity=".3">
        {SWELLS.map(([u, v], i) => <path key={i} transform={put(u * width, v * height, unit / 620)} d="M-16 0Q-11-5-6 0Q-1-5 4 0Q9-5 14 0M-8 6Q-3 1 2 6Q7 1 12 6" />)}
      </g>
      <g fill="#cfe7e4" fontFamily={SERIF} fontStyle="italic" fontSize={unit / 58} textAnchor="middle" opacity=".34">
        {SOUNDINGS.map(([u, v, d]) => <text key={`${u}-${v}`} x={u * width} y={v * height}>{d}</text>)}
      </g>
      <g transform={put(rx, ry, rose / 32)}>
        <circle r="31" fill="#081016" fillOpacity=".5" stroke={BRASS} strokeWidth=".9" /><circle r="28.4" fill="none" stroke={BRASS} strokeWidth=".4" />
        <path d={TICKS_FINE} stroke={BRASS} strokeWidth=".4" /><path d={TICKS_BOLD} stroke="#f3dda0" strokeWidth=".8" />
        <RosePoints count={8} far={15} near={4} lit="#a37e38" dark="#4d3a18" turn={22.5} /><RosePoints count={4} far={20} near={5} lit="#d9b563" dark="#785c26" turn={45} /><RosePoints count={4} far={25} near={5.6} lit="#fff3c9" dark="#a37e38" />
        <circle r="3.4" fill="url(#casco-brass)" stroke={INK} strokeWidth=".6" />
        <path transform="translate(0 3.4)" d="M0-41Q-4.4-37-2.4-33.4H2.4Q4.4-37 0-41ZM-3-34.4Q-7.6-36.6-6.4-39.4Q-3.6-39-2.6-35.6M3-34.4Q7.6-36.6 6.4-39.4Q3.6-39 2.6-35.6" fill="#f3dda0" stroke={INK} strokeWidth=".5" />
      </g>
      {/* The neatline, with its latitude scale. */}
      <rect x="5" y="5" width={width - 10} height={height - 10} fill="none" stroke="#081016" strokeWidth="5" />
      <path d={scale(width, (t) => `M${n3(t)} 5h${n3(cell)}M${n3(t)} ${n3(height - 5)}h${n3(cell)}`) + scale(height, (t) => `M5 ${n3(t)}v${n3(cell)}M${n3(width - 5)} ${n3(t)}v${n3(cell)}`)} stroke="#d9b563" strokeWidth="2.6" opacity=".7" />
      <rect x="2" y="2" width={width - 4} height={height - 4} fill="none" stroke={BRASS} strokeWidth=".8" opacity=".8" /><rect x="9" y="9" width={width - 18} height={height - 18} fill="none" stroke={BRASS} strokeWidth=".8" opacity=".8" />
    </svg>
  );
});

/* -------------------------------------- Landscape stamps -------------------------------------- */

type Spot = readonly [x: number, y: number, scale: number];
interface SceneProps { readonly m: 1 | -1; readonly alt: boolean }

const SPRUCE_TONES = { far: ['#5f9878', '#3c7459', '#a8cfae'], mid: ['#4b9160', '#1f5a3d', '#b7dd90'], near: ['#3b8453', '#103f2a', '#d2ea94'] } as const;

/** A spruce standing on (x, y), its left side in the sun. */
function Spruce({ at: [x, y, s], tone }: { at: Spot; tone: keyof typeof SPRUCE_TONES }) {
  const [lit, dark, sun] = SPRUCE_TONES[tone];
  return (
    <g transform={put(x, y, s)}>
      <ellipse cx="4" cy="0" rx="10" ry="2.4" fill="#06170f" opacity=".4" />
      <path d="M-1.5 0V-7H1.5V0Z" fill="#4a2d18" />
      <path d="M0-34L4.2-25L2.6-25.5L7.2-16.4L4.8-17.2L10-6.6L5.2-8.2L0-5L-5.2-8.2L-10-6.6L-4.8-17.2L-7.2-16.4L-2.6-25.5L-4.2-25Z" fill={dark} stroke="#0b2418" strokeWidth=".9" />
      <path d="M0-33L-3.7-25.3L-2-26L-6.5-17L-3.9-18L-9.2-7.3L-5-9L-1-6.4L-2-13L1-17L-1-22L.8-26Z" fill={lit} />
      <path d="M-3-25.8L-.8-28.4M-5.8-17.4L-2.4-21M-8.4-8L-4-12.4" stroke={sun} strokeWidth=".9" fill="none" />
    </g>
  );
}

function LogPile({ at: [x, y, s] }: { at: Spot }) {
  return (
    <g transform={put(x, y, s)} stroke={INK} strokeWidth=".9">
      <ellipse cx="6" cy="5" rx="19" ry="3" fill="#06170f" stroke="none" opacity=".45" />
      {([[-7, 1], [1.4, 1], [-2.8, -6]] as const).map(([lx, ly]) => (
        <g key={`${lx}${ly}`} transform={put(lx, ly)}>
          <path d="M0-4L18-7.6Q21.6-4.4 19 .2L0 4Z" fill="#8a552b" /><path d="M3-2.6L18-5.6M4 1.2L18-1.8" stroke="#c78f55" strokeWidth=".7" fill="none" />
          <circle r="4" fill="#efd29a" /><circle r="2.2" fill="none" stroke="#a8743c" strokeWidth=".7" /><circle r=".6" fill="#7a4a26" stroke="none" />
        </g>
      ))}
    </g>
  );
}

/** A squared block seen from above one corner: half width a, height h. */
function GraniteBlock({ x, y, a, h }: { x: number; y: number; a: number; h: number }) {
  const d = a / 2;
  return (
    <g transform={put(x, y)} stroke="#4c1d12" strokeWidth=".8">
      <polygon points={pts([[0, -h - d], [a, -h], [0, -h + d], [-a, -h]])} fill="#fbd9c4" /><polygon points={pts([[-a, -h], [0, -h + d], [0, d], [-a, 0]])} fill="#dd9178" /><polygon points={pts([[a, -h], [0, -h + d], [0, d], [a, 0]])} fill="#9a4b38" />
      <path d={`M${n3(-a * 0.6)} ${n3(-h * 0.5)}l1.6 .8M${n3(-a * 0.3)} ${n3(-h * 0.1)}l1.4 .7M${n3(a * 0.35)} ${n3(-h * 0.45)}l1.6-.8`} stroke="#fff0e4" strokeWidth=".7" />
    </g>
  );
}

function Sheep({ at: [x, y, s], face = 1 }: { at: Spot; face?: 1 | -1 }) {
  return (
    <g transform={`${put(x, y)} scale(${s * face} ${s})`}>
      <ellipse cx="0" cy="6.4" rx="9" ry="1.8" fill="#1e3510" opacity=".42" />
      <path d="M-4 2V6.4M-1.4 2.6V6.6M2.4 2.6V6.6M4.8 2V6.4" stroke="#2c2018" strokeWidth="1.4" />
      <path d="M-7.6 1.6Q-10-1-7.4-3.4Q-7-6.6-3.6-6.2Q-1.4-8.6 1.4-6.6Q4.8-7.4 6-4.4Q8.6-2.6 7 .4Q6.6 3.6 3.2 3Q.8 5-1.8 3.2Q-5.6 4.6-7.6 1.6Z" fill="#fffdf6" stroke={INK} strokeWidth=".9" />
      <path d="M-5.6 1.4Q-4 3-2 1.6Q.4 3.2 2.4 1.4Q4.8 2.2 5.8 0" stroke="#c3b99f" strokeWidth="1" fill="none" />
      <path d="M6.2-5.4Q9.2-6.6 11-3.8Q12-1.4 10-.4Q7.2 0 6-2.4Z" fill="#2c2018" /><path d="M6.8-5.6L5-4.6" stroke="#2c2018" strokeWidth="1.5" /><circle cx="9" cy="-3.6" r=".6" fill="#fffdf6" />
    </g>
  );
}

function Sheaf({ at: [x, y, s] }: { at: Spot }) {
  return (
    <g transform={put(x, y, s)}>
      <ellipse cx="2" cy="8" rx="8" ry="2" fill="#4f300a" opacity=".4" />
      <path d="M-6 8Q-2.6 2-2.2 0Q-5-5-8-9L-5-8L-4.6-12L-1.8-9L0-14L1.8-9L4.6-12L5-8L8-9Q5-5 2.2 0Q2.6 2 6 8Q0 10-6 8Z" fill="#f6cf5e" stroke="#5f3b0c" strokeWidth=".9" />
      <path d="M-4 7.4Q-1.4 2-1-1Q-2-5-4-9M0 8.4V-11M4 7.4Q1.4 2 1-1Q2-5 4-9" stroke="#b9791c" strokeWidth=".8" fill="none" /><path d="M-2.8-.8Q0 .8 2.8-.8V1.4Q0 3-2.8 1.4Z" fill="#a8402c" stroke="#5f3b0c" strokeWidth=".6" />
    </g>
  );
}

/** A row of standing wheat, each ear leaning with the wind. */
const ears = (x0: number, x1: number, y: number, lift: number, step = 4): string => {
  let d = '';
  for (let x = x0, i = 0; x <= x1; x += step, i += 1) d += `M${x} ${y + (i % 3)}q.4-3.4 ${i % 2 ? 1.8 : 1.2}-${lift + (i % 2)}`;
  return d;
};

/* -------------------------------------- Six landscapes -------------------------------------- */

function TimberScene({ m, alt }: SceneProps) {
  const far: readonly Spot[] = [[-45, -7, 0.72], [-31, -14, 0.78], [45, -6, 0.7], [31, -13, 0.76], [-16, -19, 0.86], [16, -18, 0.84], [0, -21, alt ? 0.84 : 0.92]];
  const mid: readonly Spot[] = alt ? [[-50, 14, 0.9], [-36, 9, 1], [-23, 2, 0.8], [38, 10, 0.98], [51, 16, 0.9]] : [[-49, 15, 0.92], [-35, 7, 0.96], [24, 2, 0.82], [37, 9, 1.02], [51, 15, 0.88]];
  const near: readonly Spot[] = alt ? [[-43, 34, 1.06], [-26, 42, 1], [43, 35, 1.1]] : [[-44, 33, 1.08], [44, 34, 1.06], [29, 43, 0.98]];
  const flip = (spots: readonly Spot[]): readonly Spot[] => spots.map(([x, y, s]) => [x * m, y, s]);
  return (
    <>
      <path d="M-62-30L-40-44L-22-36L-4-50L18-39L36-47L62-28V-6H-62Z" fill="#8fbb97" transform={`scale(${m} 1)`} /><path d="M-62-16Q-30-30 0-22T62-18V4H-62Z" fill="#4d8a61" />
      {flip(far).map((t) => <Spruce key={t[0]} at={t} tone="far" />)}
      <path d="M-62 2Q-30-10 2-2T62 0V66H-62Z" fill="#2f7048" /><path d="M-62 2Q-30-10 2-2T62 0" stroke="#86bd72" strokeWidth="1" fill="none" />
      <g transform={`scale(${m} 1)`}>
        <path d="M14-4Q26 12 14 22Q0 32 8 46Q12 54 8 66H24Q24 54 19 45Q14 34 27 25Q38 14 22-3Z" fill="url(#casco-water)" stroke="#123a33" strokeWidth=".8" />
        <path d="M20 4Q27 13 19 22M10 34Q11 42 14 48" stroke="#effcff" strokeWidth="1.1" fill="none" />
      </g>
      {flip(mid).map((t) => <Spruce key={t[0]} at={t} tone="mid" />)}
      <path d="M-62 30Q-30 22-6 34Q20 40 62 26V66H-62Z" fill="#123f2a" opacity=".36" />
      {flip(near).map((t) => <Spruce key={t[0]} at={t} tone="near" />)}
      <LogPile at={[m * (alt ? 2 : -12) - 4, alt ? 47 : 43, 0.96]} />
    </>
  );
}

function GraniteScene({ m, alt }: SceneProps) {
  const blocks = alt ? [[-34, 40, 8, 8], [-19, 47, 9, 9], [33, 36, 9, 10], [22, 46, 7, 6]] as const : [[34, 37, 9, 9], [18, 47, 10, 9], [-30, 42, 8, 7], [28, 46, 6, 6]] as const;
  return (
    <>
      <g transform={`scale(${m} 1)`}>
        <path d="M-62-70H62V-30L44-38L22-50L-6-41L-34-45L-62-30Z" fill="#fbe3d2" />
        {/* Upper cliff, a lit plate and a shaded one by turns. */}
        <g stroke="#5c2418" strokeWidth=".8">
          <path d="M-62-30L-34-45L-34-21L-62-8Z" fill="#e9ab92" /><path d="M-34-45L-6-41L-6-17L-34-21Z" fill="#c9765d" /><path d="M-6-41L22-50L22-25L-6-17Z" fill="#eeb59c" /><path d="M22-50L44-38L44-15L22-25Z" fill="#b5614a" /><path d="M44-38L62-30V-8L44-15Z" fill="#dc967d" />
        </g>
        <path d="M-34-45L-6-41L-6-17L-34-21ZM22-50L44-38L44-15L22-25Z" fill="url(#casco-hatch)" />
        <path d="M-62-8L-34-21L-6-17L22-25L44-15L62-8V16L40 6L16 13L-10 4L-38 12L-62 6Z" fill="#f4c6af" />
        {/* Lower bench. */}
        <g stroke="#5c2418" strokeWidth=".8">
          <path d="M-62 6L-38 12L-38 31L-62 26Z" fill="#b5614a" /><path d="M-38 12L-10 4L-10 23L-38 31Z" fill="#e4a086" /><path d="M-10 4L16 13V31L-10 23Z" fill="#b9654e" /><path d="M16 13L40 6V24L16 31Z" fill="#e9ab92" /><path d="M40 6L62 16V34L40 24Z" fill="#a95540" />
        </g>
        <path d="M-10 4L16 13V31L-10 23ZM40 6L62 16V34L40 24ZM-62 6L-38 12L-38 31L-62 26Z" fill="url(#casco-hatch)" />
        <path d="M-62 26L-38 31L-10 23L16 31L40 24L62 34V66H-62Z" fill="#d88f76" />
        <path d="M-53-35V-13M-44-40V-18M-25-43V-20M-15-42V-19M4-44V-20M13-47V-23M33-44V-20M53-34V-12M-62-20L-34-33L-6-29L22-37L44-26L62-20M-28 9V28M-19 6V26M-1 8V26M7 11V29M28 10V27M-38 21L-10 13L16 22L40 15L62 24" stroke="#6d2c1e" strokeWidth=".6" fill="none" opacity=".75" />
        <path d="M-62-30L-34-45L-6-41L22-50L44-38L62-30M-62 6L-38 12L-10 4L16 13L40 6L62 16" stroke="#fff2e6" strokeWidth="1.3" fill="none" />
      </g>
      {/* The quarry derrick: mast, boom, stays, and a block on the hook. */}
      <g transform={put(alt ? 32 : -32, alt ? 20 : 22)}>
        <ellipse cx="0" cy="1" rx="11" ry="3" fill="#3d150c" opacity=".4" />
        <g stroke={PIECE_INK} strokeWidth="4.4" fill="none"><path d="M0 0V-50M-8 1L0-16L8 1" /><path d={alt ? 'M0-8L-22-41' : 'M0-8L22-41'} /></g>
        <g stroke="#c89258" strokeWidth="2.3" fill="none"><path d="M0 0V-50M-8 1L0-16L8 1" /><path d={alt ? 'M0-8L-22-41' : 'M0-8L22-41'} /></g>
        <path d={alt ? 'M0-50L-22-41V-25M0-50L13 0' : 'M0-50L22-41V-25M0-50L-13 0'} stroke={PIECE_INK} strokeWidth=".9" fill="none" />
        <GraniteBlock x={alt ? -22 : 22} y={-17} a={5.4} h={6} />
      </g>
      {blocks.map(([x, y, a, h]) => <GraniteBlock key={`${x}${y}`} x={x * m * (alt ? -1 : 1)} y={y} a={a} h={h} />)}
    </>
  );
}

function WoolScene({ m, alt }: SceneProps) {
  const flock: readonly (readonly [number, number, number, 1 | -1])[] = alt
    ? [[-36, -8, 0.82, 1], [-16, -29, 0.68, -1], [39, 4, 0.9, -1], [-31, 31, 1.14, 1], [14, 40, 1.14, -1]]
    : [[-38, 6, 0.9, 1], [20, -28, 0.68, 1], [38, -6, 0.84, -1], [30, 31, 1.14, -1], [-15, 40, 1.14, 1]];
  return (
    <>
      <g transform={`scale(${m} 1)`}>
        <path d="M-62-70H62V-28H-62Z" fill="url(#casco-water)" /><path d="M-30-46H-18M-8-50H6M14-44H30M-44-38H-36M30-37H42" stroke="#effcff" strokeWidth="1" opacity=".8" />
        {/* The bluff above the surf. */}
        <path d="M-62-22L-46-32L-28-30L-12-40L8-37L24-42L42-32L62-30V-10H-62Z" fill="#efe0b4" stroke="#5d6b2c" strokeWidth=".8" /><path d="M-40-31V-25M-20-35V-28M0-38V-30M16-40V-31M34-37V-29M50-31V-24" stroke="#a58a50" strokeWidth=".9" />
        <path d="M-62-17Q-44-30-24-25T10-31T62-23V10H-62Z" fill="#cbe48a" /><path d="M-62-17Q-44-30-24-25T10-31T62-23" stroke="#f6fbd0" strokeWidth="1.2" fill="none" />
        <path d="M-62-2Q-36-16-8-6T62-8V30H-62Z" fill="#a8cf66" /><path d="M-62 18Q-28 2 4 14T62 10V66H-62Z" fill="#86b94e" /><path d="M-62 38Q-26 24 8 36T62 30V66H-62Z" fill="#639a3b" />
        <path d="M-58-9Q-36-19-10-10M-56 10Q-30-2-2 7M6 6Q30-3 58 3M-54 27Q-26 15 4 25M12 27Q36 20 58 21M-36 47Q-10 36 16 46" stroke="#4c7c2a" strokeWidth=".8" fill="none" opacity=".7" />
      </g>
      {/* The dry-stone paddock wall. */}
      <g transform={`scale(${m} 1)`} fill="none">
        <path d="M-60 21Q-30 13-4 23T60 17" stroke="#2c3a1a" strokeWidth="7.4" /><path d="M-60 20.4Q-30 12.4-4 22.4T60 16.4" stroke="#c9c6b4" strokeWidth="5.4" /><path d="M-60 18.6Q-30 10.6-4 20.6T60 14.6" stroke="#f3f0e2" strokeWidth="1.5" />
        <path d="M-52 16V22M-45 14.6V20.6M-38 14.2V20M-31 14V20M-24 15V21M-17 16.6V22.6M-10 18.6V24.6M-3 20.4V26M4 22V27.6M11 22.4V28M18 22.4V28M25 21.8V27.6M32 20.8V26.6M39 19.6V25.6M46 18.2V24.2M53 16.6V22.6" stroke="#5b5a48" strokeWidth=".9" />
      </g>
      {flock.map(([x, y, s, face]) => <Sheep key={`${x}${y}`} at={[x * m, y, s]} face={face} />)}
      <g stroke="#dff0a0" strokeWidth=".9" fill="none" opacity=".9"><path d={alt ? 'M-8 50l1-4l1.4 4M34 38l1-4l1.4 4M-46 18l1-4l1.4 4M26-14l1-3l1 3' : 'M8 50l1-4l1.4 4M-36 36l1-4l1.4 4M46 20l1-4l1.4 4M-26-14l1-3l1 3'} /></g>
    </>
  );
}

function WheatScene({ m, alt }: SceneProps) {
  return (
    <>
      <g transform={`scale(${m} 1)`}>
        <path d="M-62-70H62V-26H-62Z" fill="#fdf0c4" /><path d="M-62-30Q-34-44-8-37T34-42T62-32V-14H-62Z" fill="#9fb562" /><path d="M-62-30Q-34-44-8-37T34-42T62-32" stroke="#5f7a34" strokeWidth=".8" fill="none" />
        <path d="M-62-20Q-30-32 0-26T62-25V4H-62Z" fill="#f7d877" /><path d="M-62-4Q-28-17 4-10T62-11V22H-62Z" fill="#efbf4b" /><path d="M-62 15Q-26 1 8 10T62 7V42H-62Z" fill="#e0a433" /><path d="M-62 36Q-24 22 12 32T62 27V66H-62Z" fill="#c88725" />
        <path d="M-62-20Q-30-32 0-26T62-25M-62-4Q-28-17 4-10T62-11M-62 15Q-26 1 8 10T62 7M-62 36Q-24 22 12 32T62 27" stroke="#fff2b8" strokeWidth="1.3" fill="none" />
        {/* Drills of stubble running over each terrace. */}
        <path d="M-50-20L-56-10M-38-25L-44-14M-26-26L-30-15M-14-25L-17-13M12-24L13-12M26-23L29-12M40-23L45-12M52-22L57-12M-48-2L-56 10M-34-8L-41 5M-20-9L-25 4M22-8L25 6M36-9L41 5M50-9L56 4" stroke="#b9791c" strokeWidth=".8" opacity=".75" />
        {/* The river. */}
        <path d="M62-3Q40-2 42 9Q44 18 62 20V14Q50 13 50 8Q50 3 62 3Z" fill="url(#casco-water)" stroke="#8a5a14" strokeWidth=".7" />
      </g>
      <g fill="none" strokeWidth="1.1"><path d={ears(-54, 54, 24, 6)} stroke="#8d5a14" /><path d={ears(-52, 54, 23, 6)} stroke="#ffe48a" /></g>
      <g fill="none" strokeWidth="1.3"><path d={ears(-42, 42, 46, 8, 3.5)} stroke="#7a4a10" /><path d={ears(-40, 42, 45, 8, 3.5)} stroke="#fbd766" /></g>
      {/* A red barn on the rise, white at the trim. */}
      <g transform={put(m * (alt ? 18 : -19), alt ? -25 : -23, 1.02)} stroke="#3a0f0c" strokeWidth=".9">
        <ellipse cx="3" cy="7.6" rx="15" ry="2.2" fill="#4f300a" stroke="none" opacity=".4" />
        <path d="M-9 7V-3L-7-8L-2-11.4L3-8L5-3V7Z" fill="#c4392f" /><path d="M5 7V-3L16-4.6V5Z" fill="#8b1f1b" /><path d="M-2-12.6L9-14L14-10L17-4.2L5.6-2.4L3.4-8.4Z" fill="#6b5a50" /><path d="M-1.2-12.2L9-13.4" stroke="#d8cbb8" />
        <path d="M-10-2.4L-7.6-8.4L-2-12.4L3.6-8.4L5.8-2.4" fill="none" stroke="#fff6e8" strokeWidth="1.3" /><path d="M-5 7V0H1V7M-5 0L1 7M1 0L-5 7" fill="none" stroke="#fff6e8" /><path d="M-3.4-4.4H-.6V-7H-3.4Z" fill="#2b1206" />
        <path d="M17.4 5.6V-10Q17.4-13.6 20.4-13.6T23.4-10V5Z" fill="#b9a68c" /><path d="M17.4-9.6Q17.6-14 20.4-14T23.4-9.6Z" fill="#5d5148" />
      </g>
      {(alt ? [[-40, -2, 0.78], [39, 3, 0.86], [-36, 27, 1], [27, 36, 1.08]] as const : [[40, 27, 1], [-40, 2, 0.84], [35, -4, 0.76], [-28, 36, 1.08]] as const).map(([x, y, s]) => <Sheaf key={`${x}${y}`} at={[x * m, y, s]} />)}
    </>
  );
}

function IronScene({ m, alt }: SceneProps) {
  return (
    <>
      <path d="M-62-70H62V0H-62Z" fill="#d3def2" />
      <g transform={`scale(${m} 1)`}>
        <path d="M-62-14L-46-31L-34-22L-20-38L-4-26L12-44L28-28L42-36L62-16V12H-62Z" fill="#9fb0d2" />
        {/* The great ridge: every peak has a lit face to the left and a shaded one to the right. */}
        <g stroke="#1a2340" strokeWidth=".9">
          <path d="M-62 20L-33-31L-26-6L-36 24Z" fill="#8396c2" /><path d="M-33-31L-5 14L-36 24L-26-6Z" fill="#3c4a74" />
          <path d="M-22 18L6-52L13-20L4 22Z" fill="#93a6d0" /><path d="M6-52L36 20L4 22L13-20Z" fill="#35426b" />
          <path d="M20 22L40-28L45-6L38 24Z" fill="#7f92be" /><path d="M40-28L64 14V26L38 24L45-6Z" fill="#323e64" />
        </g>
        <path d="M-33-31L-5 14L-36 24L-26-6ZM6-52L36 20L4 22L13-20ZM40-28L64 14V26L38 24L45-6Z" fill="url(#casco-hatch)" opacity=".8" />
        {/* Snow, blue on the shaded side. */}
        <g stroke="#1a2340" strokeWidth=".7">
          <path d="M6-52L-3-29.6L1-32L4-26L8-31L11.6-26Z" fill="#ffffff" /><path d="M6-52L15.6-29L12-32L11.6-26L8.6-38Z" fill="#b7c8e8" />
          <path d="M-33-31L-41-17L-36.6-19L-33-14L-29-17Z" fill="#ffffff" /><path d="M-33-31L-25-18L-29-17L-31-23Z" fill="#b7c8e8" /><path d="M40-28L34.6-14.4L38-16.6L41-12L43.6-14.6Z" fill="#ffffff" /><path d="M40-28L47.6-14.6L43.6-14.6Z" fill="#b7c8e8" />
        </g>
        <path d="M-50 12L-40-4M-44 20L-36 2M-10 10L0-14M-4 18L6-8M26 18L36-4M-24-4L-14 12M18-14L28 10" stroke="#dbe5fa" strokeWidth=".8" opacity=".55" />
        {/* Foothills. */}
        <path d="M-62 14L-42 6L-24 18L-6 10L14 20L34 10L62 20V66H-62Z" fill="#4a5a86" stroke="#1a2340" strokeWidth=".8" /><path d="M-62 14L-42 6L-50 32L-62 36ZM-24 18L-6 10L-14 34L-34 36ZM14 20L34 10L28 34L8 36Z" fill="#7488b6" />
        <path d="M-62 34L-44 28L-20 40L2 30L24 40L46 28L62 34V66H-62Z" fill="#313d61" stroke="#1a2340" strokeWidth=".8" /><path d="M-44 28L-20 40L-32 50L-52 42ZM2 30L24 40L12 52L-8 46Z" fill="#5a6b98" />
        {/* Veins of ore: rust beneath, bright metal over. */}
        <g fill="none"><path d={alt ? 'M-50 24L-43 17L-39 22L-31 12M22 34L30 27L35 31L43 20M-16 46L-9 41L-5 45L2 38' : 'M24 22L31 16L35 21L44 13M-40 38L-33 32L-28 37L-20 28M12 48L19 42L24 45L31 37'} stroke="#8d3f1f" strokeWidth="3.8" /><path d={alt ? 'M-50 24L-43 17L-39 22L-31 12M22 34L30 27L35 31L43 20M-16 46L-9 41L-5 45L2 38' : 'M24 22L31 16L35 21L44 13M-40 38L-33 32L-28 37L-20 28M12 48L19 42L24 45L31 37'} stroke="#f2a65c" strokeWidth="1.7" /></g>
      </g>
      {/* Loose ore at the foot of the crags. */}
      <g transform={put(m * (alt ? 31 : -27), 42)} stroke="#141b30" strokeWidth=".8">
        <path d="M-10 4L-7-5L0-8L4-1L1 6Z" fill="#a9b8da" /><path d="M0-8L4-1L1 6L9 5L11-2L6-8Z" fill="#4c5c86" /><path d="M-7-5L0-8L4-1L-3-1Z" fill="#edf3ff" /><path d="M-3 1L0 3M5-4L8-1" stroke="#f2a65c" strokeWidth="1.4" />
      </g>
    </>
  );
}

function BarrenScene({ m, alt }: SceneProps) {
  return (
    <>
      <g transform={`scale(${m} 1)`}>
        <path d="M-62-70H62V-24H-62Z" fill="#b9c9c9" /><path d="M-44-36H-26M-10-46H8M16-38H34" stroke="#eef5f3" strokeWidth="1" />
        <path d="M-62-22Q-40-34-14-28T30-32T62-22V4H-62Z" fill="#ddd2b8" stroke="#85795f" strokeWidth=".7" /><path d="M-62-2Q-30-16 2-8T62-10V30H-62Z" fill="#c8bb9f" /><path d="M-62 20Q-26 6 8 16T62 12V66H-62Z" fill="#b2a487" /><path d="M-62 41Q-22 27 14 37T62 33V66H-62Z" fill="#94866c" />
        <path d="M-56-8Q-32-18-8-12M8-13Q30-19 54-14M-54 15Q-28 4 0 11M10 12Q36 5 58 9M-46 36Q-20 26 8 33M16 34Q36 29 54 30M-50-3Q-30-12-10-7M-48 20Q-26 10-2 16" stroke="#7d7058" strokeWidth=".8" fill="none" opacity=".7" />
        <path d="M14 20Q34 12 54 20Q40 29 22 27Z" fill="#9db4b3" stroke="#6f7f7a" strokeWidth=".7" /><path d="M24 21H38M30 24H44" stroke="#eef5f3" strokeWidth=".9" />
      </g>
      {/* Shingle, each stone with its light. */}
      <g fill="#8b8173" stroke="#4a4236" strokeWidth=".7">{([[-46, 22, 3], [-38, 27, 2.2], [45, -8, 2.6], [38, -3, 2], [-30, 47, 2.6], [22, 45, 3.2], [30, 40, 2], [-50, 4, 2], [4, 50, 2.2], [-8, 46, 1.6], [48, 26, 2.4]] as const).map(([x, y, r]) => <ellipse key={`${x}${y}`} cx={x * m} cy={y} rx={r * 1.4} ry={r} />)}</g>
      <path d="M-48 20.6h2M43 -9.6h2M-32 45.6h2M20 43.4h2.6M28 39h1.6M46 24.6h2" stroke="#efe8d6" strokeWidth=".9" transform={`scale(${m} 1)`} />
      {/* The ribs of a wreck, bleached and half sunk. */}
      <g transform={put(m * (alt ? 26 : -26), alt ? -16 : -14, 1.02)} fill="none" strokeLinecap="round">
        <ellipse cx="0" cy="9" rx="24" ry="4" fill="#5d523f" opacity=".4" />
        <g stroke="#3b3022" strokeWidth="4.2"><path d="M-21 8Q0 14 21 6M-15 9Q-22-4-14-15M-7 10.4Q-14-6-5-19M2 10.6Q-3-7 5-20M11 9.4Q8-4 15-14" /></g>
        <g stroke="#e4d8bf" strokeWidth="2.2"><path d="M-21 8Q0 14 21 6M-15 9Q-22-4-14-15M-7 10.4Q-14-6-5-19M2 10.6Q-3-7 5-20M11 9.4Q8-4 15-14" /></g>
      </g>
      <g transform={`${put(m * (alt ? -28 : 2), alt ? 38 : 40)} rotate(${alt ? 8 : -7})`}><path d="M-15 2Q-4-3 15-1L21-6M7-1L10-7" stroke="#3b3022" strokeWidth="4.2" fill="none" /><path d="M-15 2Q-4-3 15-1L21-6M7-1L10-7" stroke="#d9ccb1" strokeWidth="2.2" fill="none" /></g>
      {/* Fog banks: soft-edged ovals, nothing more. */}
      <ellipse cx={m * 20} cy="-31" rx="44" ry="11" fill="url(#casco-mist)" /><ellipse cx={m * -30} cy="6" rx="42" ry="9" fill="url(#casco-mist)" /><ellipse cx={m * 36} cy="31" rx="38" ry="8" fill="url(#casco-mist)" />
    </>
  );
}

const SCENES: Readonly<Record<CascoTerrain, (p: SceneProps) => ReactNode>> = { timber: TimberScene, granite: GraniteScene, wool: WoolScene, wheat: WheatScene, iron: IronScene, barren: BarrenScene };

/** The land itself, redrawn only when its kind or variant changes. */
const Landscape = memo(function Landscape({ terrain, variant }: { terrain: CascoTerrain; variant: number }) {
  const Scene = SCENES[terrain];
  const v = ((Math.trunc(variant) % 4) + 4) % 4;
  return <><rect x="-64" y="-70" width="128" height="140" fill={`url(#casco-land-${terrain})`} /><Scene m={v & 1 ? -1 : 1} alt={v > 1} /></>;
});

const Shore = memo(function Shore() {
  return <><polygon points={HEX_OUTER} fill="#b79a63" stroke="#0b1d28" strokeWidth="1.2" />{SHORE.map(({ ink, at }) => <polygon key={ink} points={at} fill={ink} stroke={ink} strokeWidth=".4" />)}</>;
});

export interface HexTerrainTileProps {
  readonly terrain: CascoTerrain;
  readonly cx: number;
  readonly cy: number;
  readonly radius?: number;
  /** A place the player may choose now. */
  readonly highlighted?: boolean;
  /** The Brigand stands here. */
  readonly robbed?: boolean;
  /** Its number has just come up. */
  readonly producing?: boolean;
  readonly variant?: number;
}

export function HexTerrainTileSvg({ terrain, cx, cy, radius = TILE_R, highlighted = false, robbed = false, producing = false, variant = 0 }: HexTerrainTileProps) {
  return (
    <g transform={put(cx, cy, radius / TILE_R)} strokeLinejoin="round" strokeLinecap="round">
      <Shore />
      <g clipPath="url(#casco-land-clip)">
        <Landscape terrain={terrain} variant={variant} />
        <polygon points={HEX_LAND} fill="url(#casco-edge-shade)" />
        {robbed && <><polygon points={HEX_LAND} fill="#0d0a14" opacity=".52" /><polygon points={HEX_LAND} fill="url(#casco-cross)" opacity=".8" /></>}
      </g>
      <polygon points={HEX_LAND} fill="none" stroke={INK} strokeWidth="1.5" />
      <path d={`M${n3(-LAND_R * COS30 + 1.6)} ${LAND_R / 2}V${-LAND_R / 2 + 0.9}L0 ${-LAND_R + 1.8}L${n3(LAND_R * COS30 - 1.6)} ${-LAND_R / 2 + 0.9}`} fill="none" stroke="#fffbe8" strokeWidth=".9" opacity=".55" />
      {highlighted && <><polygon points={hexCornerPoints(56)} fill="#fff3c2" fillOpacity=".16" stroke={PIECE_INK} strokeWidth="5" /><polygon points={hexCornerPoints(56)} fill="none" stroke="#ffe08a" strokeWidth="3" /></>}
      {producing && <g className="casco-hex-pulse"><polygon points={HEX_LAND} fill="url(#casco-harvest)" stroke="#ffe08a" strokeWidth="3.4" /><polygon points={hexCornerPoints(55)} fill="none" stroke="#fffdf0" strokeWidth="1" /></g>}
    </g>
  );
}

/* -------------------------------------- Number tokens -------------------------------------- */

const PROBABILITY_PIPS: Readonly<Record<number, number>> = { 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1 };

export function NumberChitSvg({ value, cx, cy, blocked = false, hot = false }: { value: number; cx: number; cy: number; blocked?: boolean; hot?: boolean }) {
  const pips = PROBABILITY_PIPS[value] ?? 0;
  const red = pips === 5;
  const ink = red ? '#b81e2c' : INK;
  return (
    <g transform={put(cx, cy)}>
      <ellipse cx="1.2" cy="2.6" rx="18.6" ry="18.2" fill="#0d0803" opacity=".5" />
      {hot && <><circle r="22" fill="#ffd45e" opacity=".4" /><circle r="20.6" fill="none" stroke="#fff3b8" strokeWidth="2.6" /></>}
      <circle r="18" fill="url(#casco-brass)" stroke={PIECE_INK} strokeWidth="1.1" />
      <circle r="15.7" fill={blocked ? '#b9ab90' : 'url(#casco-ivory)'} stroke="#5c451b" strokeWidth=".9" />
      <path d="M-13.6-5.6A14.7 14.7 0 0 1 5.6-13.6" fill="none" stroke="#6b5122" strokeWidth="1" opacity=".5" /><path d="M13.6 5.6A14.7 14.7 0 0 1-5.6 13.6" fill="none" stroke="#fffdf4" strokeWidth="1.1" opacity=".9" />
      {blocked && <path d="M-10.6 10.6L10.6-10.6" stroke="#4a1119" strokeWidth="3.2" opacity=".34" />}
      <text y={red ? 4.3 : 4} textAnchor="middle" fontFamily={SERIF} fontWeight="900" fontSize={red ? 18.5 : 16.5} fill={ink} stroke={ink} strokeWidth={red ? 0.5 : 0.25} style={{ fontVariantNumeric: 'lining-nums' }}>{value}</text>
      {Array.from({ length: pips }, (_, i) => <circle key={i} cx={(i - (pips - 1) / 2) * 4} cy={9.3} r={red ? 1.65 : 1.4} fill={ink} />)}
      {blocked && <circle r="16.9" fill="none" stroke="#3b0d14" strokeWidth="2.4" opacity=".85" />}
    </g>
  );
}

/* -------------------------------------- Resource figures -------------------------------------- */

/** Each resource in a field of 32 units round (0,0), heavy enough to read at 15 pixels. */
function ResourceGlyph({ resource }: { resource: CascoResource }) {
  switch (resource) {
    case 'timber': return (
      <g stroke="#0b2418" strokeWidth="1.3">
        <path d="M-5.4 9V4H-1.8V9Z" fill="#6b4020" /><path d="M-3.6-15L2.2-6.6L.2-7L5.6.6L3-.2L8 7H-15L-10.2-.2L-12.8.6L-7.4-7L-9.4-6.6Z" fill="#1f6a45" /><path d="M-3.6-13.4L-8-7.4L-6-7.8L-11-.4L-8.4-1.2L-12.8 5.8H-5L-6.2 0L-3.2-3.4L-5-7.6Z" fill="#6fbb78" stroke="none" />
        <path d="M-7 5.6H10.4Q14.4 5.6 14.4 10T10.4 14.4H-7Z" fill="#9a6232" stroke={INK} /><path d="M-2 8.4H9M0 11.6H8" stroke="#d6a066" strokeWidth="1" /><circle cx="-7.4" cy="10" r="4.6" fill="#f3d9a4" stroke={INK} /><circle cx="-7.4" cy="10" r="2" fill="none" stroke="#a8743c" strokeWidth=".9" />
      </g>
    );
    case 'granite': return (
      <g stroke="#4c1d12" strokeWidth="1.3">
        <path d="M0-12.6L14-5.6L0 1.6L-14-5.6Z" fill="#fbd3bd" /><path d="M-14-5.6L0 1.6V14L-14 6.6Z" fill="#d98469" /><path d="M14-5.6L0 1.6V14L14 6.6Z" fill="#9a4532" />
        <path d="M-10.4-.6l2 1M-6 3.4l2 1M-10 4.4l2 1M-4 8.4l2 1M4.4 3.6l2-1M9 5.4l2-1M8-.4l2-1M3.6 9l2-1M-3-7.6l2.4 1.2M3.4-5l2.4-1M-6-4.6l2 1" stroke="#fff0e4" strokeWidth="1.1" /><path d="M-13-5.4L0-11.8L13-5.4" stroke="#fff6ee" strokeWidth=".9" fill="none" />
      </g>
    );
    case 'wool': return (
      <g>
        <path d="M-6.4 6V13M-2 7V13.4M3.4 7V13.4M7 6V13" stroke="#2c2018" strokeWidth="2.4" />
        <path d="M-12 4Q-16-.4-12-4Q-11.6-9.4-6.4-8.8Q-3-12.8 1.6-9.6Q7-11 8.6-6Q12.6-3 10.2 1.6Q9.8 7 4.6 6.2Q1 9.4-3 6.6Q-9 8.8-12 4Z" fill="#fffdf6" stroke={INK} strokeWidth="1.3" /><path d="M-9 3.4Q-6.4 5.6-3.4 3.4Q.4 6 3.6 3Q7 4 8.4.8M-7.6-3.6Q-5-6-2.4-3.8Q.4-6.4 3-3.8" stroke="#bfb393" strokeWidth="1.3" fill="none" />
        <path d="M7.8-8Q12.8-9.6 15-5Q16.4-1 13-.4Q9 0 7.4-3.6Z" fill="#2c2018" /><path d="M8.6-8.4L5.4-6.8" stroke="#2c2018" strokeWidth="2.2" /><circle cx="12" cy="-4.8" r="1" fill="#fffdf6" />
      </g>
    );
    case 'wheat': return (
      <g stroke="#5f3b0c" strokeWidth="1.2">
        <path d="M-8.6 14Q-3.4 6-3 3Q-4-1-9-5.4H9Q4-1 3 3Q3.4 6 8.6 14Q0 16-8.6 14Z" fill="#e9b53c" /><path d="M-4.6 13Q-1.6 7-1.2 3M0 14.4V3M4.6 13Q1.6 7 1.2 3" stroke="#a66a16" fill="none" />
        {([[-9.4, -7.4, -28], [9.4, -7.4, 28], [-4.8, -9.6, -13], [4.8, -9.6, 13], [0, -10.4, 0]] as const).map(([x, y, turn]) => <g key={x} transform={`translate(${x} ${y}) rotate(${turn})`}><path d="M0-5.4Q3.4-2.8 2.8 1Q2.4 4.6 0 6.4Q-2.4 4.6-2.8 1Q-3.4-2.8 0-5.4Z" fill="#ffdc6e" /><path d="M0-3V5M-2.2-.8L0 1L2.2-.8M-2 2.4L0 4L2 2.4" stroke="#b9791c" strokeWidth=".8" fill="none" /></g>)}
        <path d="M-4.4 1.6Q0 3.6 4.4 1.6V5Q0 7-4.4 5Z" fill="#b5392c" />
      </g>
    );
    case 'iron': return (
      <g stroke="#141b30" strokeWidth="1.3">
        <path d="M-15-7.4H-6V-9.6H13.6V-3Q6.6-2.4 5 2.4L6.4 7H10.4V12.6H-8.4V7H-4.4L-3 2.4Q-4.4-2-9-2.6Q-14-3.4-15-7.4Z" fill="url(#casco-steel)" /><path d="M-13-6.2H-5V-8.4H12.4" stroke="#ffffff" strokeWidth="1.2" fill="none" /><path d="M5 2.4L6.4 7H10.4V12.6H2L1 3Z" fill="#2b3654" stroke="none" opacity=".55" />
        <path d="M-7.2 8.6H9" stroke="#dbe5fa" strokeWidth=".9" /><path d="M8-14.6L9-12L11.6-11L9-10L8-7.4L7-10L4.4-11L7-12Z" fill="#ffd06e" stroke="#7a3a12" strokeWidth=".7" />
      </g>
    );
  }
}

export function ResourceIconSvg({ resource, size = 28, className }: { resource: CascoResource; size?: number; className?: string }) {
  return <Plate size={size} box={33} className={className} title={RESOURCE_META[resource].label}><ResourceGlyph resource={resource} /></Plate>;
}

/** A card 60 by 84: the land it came from, the goods in front of it, and its name below. */
export function ResourceCardArtSvg({ resource, width = 60, height = 84 }: { resource: CascoResource; width?: number; height?: number }) {
  const meta = RESOURCE_META[resource];
  return (
    <svg viewBox="0 0 60 84" width={width} height={height} role="img" aria-label={meta.name} style={{ flexShrink: 0 }} strokeLinecap="round" strokeLinejoin="round">
      <rect x=".6" y=".6" width="58.8" height="82.8" rx="5" fill={meta.trim} stroke={PIECE_INK} strokeWidth="1.2" />
      <rect x="2.4" y="2.4" width="55.2" height="79.2" rx="3.8" fill="url(#casco-parch)" stroke={BRASS} strokeWidth=".8" />
      <svg x="5" y="5" width="50" height="58" viewBox="-43 -47 86 99.76" overflow="hidden"><Landscape terrain={resource} variant={0} /></svg>
      <ellipse cx="30" cy="38" rx="21" ry="20" fill="url(#casco-parch)" stroke={meta.trim} strokeWidth="1.4" /><ellipse cx="30" cy="38" rx="19" ry="18" fill={meta.light} fillOpacity=".45" stroke={BRASS} strokeWidth=".7" />
      <g transform={put(30, 38, 1.02)}><ResourceGlyph resource={resource} /></g>
      <rect x="5" y="5" width="50" height="58" fill="none" stroke={INK} strokeWidth="1" />
      <path d="M5 66.4H55V78.6H5Z" fill={meta.color} stroke={meta.trim} strokeWidth="1" /><path d="M6.4 67.6H53.6" stroke={meta.light} strokeWidth=".8" />
      <text x="30" y="75.8" textAnchor="middle" fontFamily={SERIF} fontWeight="800" fontSize="8.6" letterSpacing=".2" fill={meta.ink}>{meta.label}</text>
    </svg>
  );
}

/* -------------------------------------- Harbors -------------------------------------- */

/** A planked wharf lying along the x axis, from the medallion to the shore. */
function Wharf({ x, y, tx, ty }: { x: number; y: number; tx: number; ty: number }) {
  const [dx, dy] = [tx - x, ty - y];
  const length = Math.hypot(dx, dy);
  const planks = Array.from({ length: Math.max(0, Math.floor(length / 4.2) - 1) }, (_, i) => `M${n3((i + 1) * 4.2)}-3.6V3.6`).join('');
  const spans = Math.max(1, Math.round(length / 15));
  const posts = Array.from({ length: spans + 1 }, (_, i) => 2 + ((length - 4) * i) / spans);
  return (
    <g transform={`${put(x, y)} rotate(${n3((Math.atan2(dy, dx) * 180) / Math.PI)})`}>
      <rect x="0" y="-3" width={length} height="9.4" rx="2" fill="#050c12" opacity=".42" />
      <rect x="0" y="-4.4" width={length} height="8.8" rx="1.2" fill="url(#casco-wood)" stroke={PIECE_INK} strokeWidth="1.2" />
      <path d={planks} stroke="#3b2310" strokeWidth=".9" /><path d={`M1.4-2.8H${n3(length - 1.4)}`} stroke="#f0cf98" strokeWidth=".9" opacity=".75" />
      {posts.map((p) => <g key={p} fill="#7a5230" stroke={PIECE_INK} strokeWidth=".9"><circle cx={p} cy="-4.8" r="1.8" /><circle cx={p} cy="4.8" r="1.8" /></g>)}
    </g>
  );
}

export interface HarborPierProps {
  readonly kind: CascoHarborKind;
  readonly x: number;
  readonly y: number;
  readonly v1x: number;
  readonly v1y: number;
  readonly v2x: number;
  readonly v2y: number;
  readonly ownedColor?: CascoPlayerColor | null | undefined;
}

export function HarborPierSvg({ kind, x, y, v1x, v1y, v2x, v2y, ownedColor }: HarborPierProps) {
  const owner = ownedColor ? CASCO_PLAYER_PALETTE[ownedColor] : null;
  const face = kind === 'generic' ? '#1c4a61' : RESOURCE_META[kind].light;
  const plate = kind === 'generic' ? '#0e2130' : RESOURCE_META[kind].trim;
  return (
    <g strokeLinecap="round" strokeLinejoin="round">
      <Wharf x={x} y={y} tx={v1x} ty={v1y} /><Wharf x={x} y={y} tx={v2x} ty={v2y} />
      <g transform={put(x, y)}>
        <path d="M-25 7Q-21 3-17 7M17 11Q21 7 25 11M-20-13Q-16-17-12-13" stroke="#a9dde2" strokeWidth="1" fill="none" opacity=".6" />
        {owner && <><circle r="25" fill={owner.base} opacity=".3" /><circle r="22.2" fill="none" stroke={PIECE_INK} strokeWidth="5.4" /><circle r="22.2" fill="none" stroke={owner.light} strokeWidth="3.2" /></>}
        <circle cx="1" cy="2.4" r="19.6" fill="#050c12" opacity=".5" />
        <circle r="19" fill="url(#casco-brass)" stroke={PIECE_INK} strokeWidth="1.2" /><circle r="16.4" fill={face} stroke="#46351a" strokeWidth="1" />
        {kind === 'generic'
          ? <g stroke={PIECE_INK} strokeWidth=".9"><path d="M-.6-14V-1" strokeWidth="1.3" /><path d="M.6-13.4Q9.4-8 9-2H.6Z" fill="#fffdf6" /><path d="M-1.8-11.4Q-7.4-6.4-7.8-2H-1.8Z" fill="#eadcbd" /><path d="M-10.4-.6H11L7.4 3.6H-7Z" fill="#b5392c" /></g>
          : <g transform={put(0, -4.4, 0.62)}><ResourceGlyph resource={kind} /></g>}
        <path d="M-14.6 4.4H14.6L12.6 14.4H-12.6Z" fill={plate} stroke="#f3dda0" strokeWidth=".9" />
        <text y="13" textAnchor="middle" fontFamily={SERIF} fontWeight="900" fontSize="10.4" fill="#fff6dc" style={{ fontVariantNumeric: 'lining-nums' }}>{kind === 'generic' ? '3:1' : '2:1'}</text>
      </g>
    </g>
  );
}

/* -------------------------------------- Player pieces -------------------------------------- */

/** The shape that goes with a player's colour, for plates, rails and pieces. */
export function PlayerEmblemSvg({ color, size = 16, className }: { color: CascoPlayerColor; size?: number; className?: string }) {
  const p = CASCO_PLAYER_PALETTE[color];
  return <Plate size={size} box={13} className={className} title={p.name}><path d={p.emblemPath} fillRule="evenodd" fill={p.base} stroke={PIECE_INK} strokeWidth=".9" /><path d={p.emblemPath} fillRule="evenodd" fill={p.light} transform="scale(.5)" opacity=".7" /></Plate>;
}

export interface RoadSegmentProps {
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly color: CascoPlayerColor;
  /** A place where a road could go. */
  readonly ghost?: boolean;
  /** Part of the Longest Trade Route. */
  readonly longest?: boolean;
  readonly highlight?: boolean;
}

export function RoadSegmentSvg({ x1, y1, x2, y2, color, ghost = false, longest = false, highlight = false }: RoadSegmentProps) {
  const p = CASCO_PLAYER_PALETTE[color];
  // Lay every road left to right, and upright ones foot to head, so the lit edge always faces the light.
  const turned = x2 < x1 - 0.01 || (Math.abs(x2 - x1) <= 0.01 && y2 > y1);
  const [ax, ay, bx, by] = turned ? [x2, y2, x1, y1] : [x1, y1, x2, y2];
  const full = Math.hypot(bx - ax, by - ay);
  const length = full - 2 * Math.min(10, full * 0.17);
  const half = length / 2;
  const bar = `M${n3(-half)}-3.2L${n3(-half + 2.4)}-5H${n3(half - 2.4)}L${n3(half)}-3.2V3.2L${n3(half - 2.4)} 5H${n3(-half + 2.4)}L${n3(-half)} 3.2Z`;
  return (
    <g transform={`${put((ax + bx) / 2, (ay + by) / 2)} rotate(${n3((Math.atan2(by - ay, bx - ax) * 180) / Math.PI)})`} strokeLinejoin="round" strokeLinecap="round">
      {ghost ? (
        <>
          <path d={bar} fill="none" stroke="#fff3b8" strokeWidth="6.4" opacity=".42" />
          <path d={bar} fill={p.base} fillOpacity=".5" stroke="#fffbe6" strokeWidth="1.9" />
          <path d={`M${n3(-half + 4)}-2.6H${n3(half - 4)}`} stroke={p.light} strokeWidth="1.5" opacity=".95" />
        </>
      ) : (
        <>
          {highlight && <path d={bar} fill="none" stroke="#fff3b8" strokeWidth="8" opacity=".85" />}
          <path d={bar} transform="translate(0 2)" fill="#0d0803" opacity=".4" stroke="#0d0803" strokeWidth="2.4" />
          <path d={bar} fill={p.base} stroke={PIECE_INK} strokeWidth="2.6" />
          {longest && <path d={bar} fill="none" stroke="#f3dda0" strokeWidth="1" />}
          <path d={`M${n3(-half + 1)} 1.6H${n3(half - 1)}V3L${n3(half - 2.8)} 4.3H${n3(-half + 2.8)}L${n3(-half + 1)} 3Z`} fill={p.dark} /><path d={`M${n3(-half + 2.6)}-3.4H${n3(half - 2.6)}`} stroke={p.light} strokeWidth="1.7" />
          {/* Timber joints and the stone footing at each end. */}
          <path d={[-0.5, -0.24, 0.24, 0.5].map((t) => `M${n3(t * length * 0.74)}-4V4`).join('')} stroke={PIECE_INK} strokeWidth=".9" opacity=".6" />
          {longest && <path d={Array.from({ length: 7 }, (_, i) => { const t = -half + 4 + ((length - 8) * i) / 7; const w = (length - 8) / 7; return `M${n3(t)} 1.5Q${n3(t + w / 2)} ${i % 2 ? 4 : -2.6} ${n3(t + w)} 1.5`; }).join('')} stroke="#ffe08a" strokeWidth="1.5" fill="none" />}
          <g transform="scale(.66)"><circle r="6.6" fill={p.dark} stroke={PIECE_INK} strokeWidth="1" /><path d={p.emblemPath} transform="scale(.84)" fillRule="evenodd" fill={longest ? '#ffe9ad' : p.ink === '#231504' ? '#fff3d0' : p.ink} /></g>
        </>
      )}
    </g>
  );
}

export interface BuildingProps {
  readonly cx: number;
  readonly cy: number;
  readonly color: CascoPlayerColor;
  /** A place where it could go. */
  readonly ghost?: boolean;
  readonly pulse?: boolean;
  readonly scale?: number;
}

/** Everything a building needs round it: its place, its halo, and the ring that asks to be tapped. */
function Site({ cx, cy, ghost, pulse, scale, ring, ringY, children }: { cx: number; cy: number; ghost: boolean; pulse: boolean; scale: number; ring: number; ringY: number; children: ReactNode }) {
  return (
    <g transform={put(cx, cy, scale)} strokeLinejoin="round" strokeLinecap="round">
      {(ghost || pulse) && <circle cy={ringY} r={ring} fill="#fff3b8" fillOpacity=".28" stroke="#fff3b8" strokeWidth="1.6" />}
      {pulse && <circle cy={ringY} r={ring} fill="none" stroke="#ffe08a" strokeWidth="2.2" className="casco-site-pulse" />}
      <g opacity={ghost ? 0.62 : 1}>{children}</g>
    </g>
  );
}

const CABIN = 'M-12.6-1L-5-10.4L2-12.4V-17.6H6.8V-13.6L13.6-4.4L12.6-3.4V6.4L1.6 10.6L-11.4 9.6V-.2Z';

export function OutpostSvg({ cx, cy, color, ghost = false, pulse = false, scale = 1 }: BuildingProps) {
  const p = CASCO_PLAYER_PALETTE[color];
  return (
    <Site cx={cx} cy={cy} ghost={ghost} pulse={pulse} scale={scale} ring={18} ringY={-2}>
      <ellipse cx="2" cy="10" rx="15" ry="4" fill="#0d0803" opacity=".45" />
      <path d={CABIN} fill={PIECE_INK} stroke="#fff6e0" strokeWidth="4.8" /><path d={CABIN} fill={PIECE_INK} stroke={PIECE_INK} strokeWidth="2.6" />
      <path d="M2.4-9V-17.2H6.4V-9Z" fill="#a8988a" /><path d="M4.8-9V-17.2H6.4V-9Z" fill="#5f544c" /><path d="M1.8-17.4H7" stroke="#e9ddcb" strokeWidth="1.3" />
      <path d="M-11 9V-1.6L-5-9L1.2-1V10Z" fill={p.base} /><path d="M1.2 10V-1L12.2-4.2V6Z" fill={p.dark} /><path d="M-10.6 3H1M-10.6 6.2H1" stroke={p.dark} strokeWidth=".8" opacity=".7" />
      <path d="M-5-10L6.6-13.2L13.2-4.4L1.4-.6Z" fill={p.light} stroke={PIECE_INK} strokeWidth=".9" /><path d="M-2.2-7L9-10.2M-.4-4L11-7.4" stroke={p.base} strokeWidth=".9" />
      <path d="M-12-.8L-5-9.8L1.6-.8" fill="none" stroke="#fffaf0" strokeWidth="1.9" /><path d="M-5-10.2L6.4-13.3" stroke="#fffaf0" strokeWidth="1.4" />
      <path d="M-7.6 9.4V2.4H-2.6V9.8Z" fill="#2b1808" /><path d="M-6.8-1.6A1.8 1.8 0 0 1-3.2-1.6V.2H-6.8Z" fill="#ffe08a" stroke={PIECE_INK} strokeWidth=".7" /><path d="M4.6 1.4L9.2 0V4L4.6 5.6Z" fill="#ffe08a" stroke={PIECE_INK} strokeWidth=".8" /><path d="M6.9 .8V4.8" stroke={PIECE_INK} strokeWidth=".7" />
    </Site>
  );
}

const TOWN = 'M-17-17.4L-15.8-18V-23.6L-10-30.6L-4.2-23.6V-18L-3-17.4V-13L2-14.6H15.6L22-4.6L20.4-3.6V11.6H-16.4V-16Z';

export function PortCitySvg({ cx, cy, color, ghost = false, pulse = false, scale = 1 }: BuildingProps) {
  const p = CASCO_PLAYER_PALETTE[color];
  return (
    <Site cx={cx} cy={cy} ghost={ghost} pulse={pulse} scale={scale} ring={26} ringY={-7}>
      <ellipse cx="3" cy="12" rx="23" ry="5" fill="#0d0803" opacity=".45" />
      <path d="M-10-29V-40" stroke="#fff6e0" strokeWidth="5" /><path d={TOWN} fill={PIECE_INK} stroke="#fff6e0" strokeWidth="5" /><path d={TOWN} fill={PIECE_INK} stroke={PIECE_INK} strokeWidth="2.6" />
      {/* Flagpole and the house flag. */}
      <path d="M-10-29V-40" stroke={PIECE_INK} strokeWidth="2.8" /><path d="M-10-29V-40" stroke="#f3dda0" strokeWidth="1.3" /><path d="M-9.2-39.6L1.4-36.8L-9.2-33.4Z" fill={p.base} stroke={PIECE_INK} strokeWidth="1" />
      {/* The hall: two rows of lit windows under a slate roof. */}
      <path d="M-4 11V-5H20V11Z" fill={p.base} /><path d="M12 11V-5H20V11Z" fill={p.dark} opacity=".62" /><path d="M-4 3H20" stroke="#fffaf0" strokeWidth="1.1" />
      <path d="M-4.6-4L1.4-14H15L21.4-4Z" fill="#55647c" stroke={PIECE_INK} strokeWidth=".9" /><path d="M1.6-13.2H14.8" stroke="#eef4ff" strokeWidth="1.5" /><path d="M-.6-10.2H17M-2.6-7.2H19" stroke="#2b3649" strokeWidth=".9" /><path d="M-4.4-4.2H21" stroke={p.light} strokeWidth="1.7" />
      <path d="M-.6 1.2V-2H2V1.2ZM5-.0V1.2H7.6V-2H5ZM10.6 1.2V-2H13.2V1.2ZM15.6 1.2V-2H18.2V1.2ZM-.6 9V5.4H2V9ZM13 9V5.4H15.6V9Z" fill="#ffe08a" stroke={PIECE_INK} strokeWidth=".7" /><path d="M4.6 11V7.4A2.9 2.9 0 0 1 10.4 7.4V11Z" fill="#2b1808" stroke="#fffaf0" strokeWidth=".7" />
      {/* The clock tower and its beacon. */}
      <path d="M-15.8 11.4V-16.4H-4.2V11.4Z" fill={p.light} stroke={PIECE_INK} strokeWidth=".9" /><path d="M-8 11.4V-16.4H-4.2V11.4Z" fill={p.base} /><path d="M-16.8-16.8H-3.2" stroke="#fffaf0" strokeWidth="2" />
      <path d="M-14.8-18V-23H-5.2V-18Z" fill="#ffd06e" stroke={PIECE_INK} strokeWidth=".9" /><path d="M-11.6-18V-23M-8.4-18V-23" stroke={PIECE_INK} strokeWidth=".8" /><path d="M-16-22.8L-10-30.2L-4-22.8Z" fill="#55647c" stroke={PIECE_INK} strokeWidth=".9" /><path d="M-14.6-23.4L-10-29" stroke="#eef4ff" strokeWidth="1.2" />
      <circle cx="-10" cy="-10" r="4.1" fill="#fffaf0" stroke={PIECE_INK} strokeWidth="1.1" /><path d="M-10-12.6V-10L-8-9" stroke={PIECE_INK} strokeWidth="1" fill="none" /><path d="M-12 1V-3A2 2 0 0 1-8-3V1Z" fill="#2b1808" /><g transform={put(-10, 6.4, 0.58)}><path d={p.emblemPath} fillRule="evenodd" fill={p.dark} /></g>
    </Site>
  );
}

const SMUGGLER = 'M-13 13Q-12.6 1-7.4-7Q-8.4-11-6.6-14.4L-14.4-16.6Q-7-19.4-5.2-25Q0-27.6 5.2-25Q7-19.4 14.4-16.6L6.6-14.4Q8.4-11 7.4-7Q12.6 1 13 13Z';

export function BrigandPieceSvg({ cx, cy, menacing = false }: { cx: number; cy: number; menacing?: boolean }) {
  return (
    <g transform={put(cx, cy)} strokeLinejoin="round" strokeLinecap="round">
      {menacing && <><circle cy="-5" r="27" fill="#c1122c" opacity=".3" /><circle cy="-5" r="25" fill="none" stroke="#ff5a6a" strokeWidth="1.8" /></>}
      <ellipse cx="2" cy="18" rx="20" ry="5.4" fill="#050308" opacity=".55" />
      <path d="M-17 13.4Q0 8.6 17 13.4V17Q0 23-17 17Z" fill={PIECE_INK} stroke="#f6ead0" strokeWidth="4.4" /><path d={SMUGGLER} fill={PIECE_INK} stroke="#f6ead0" strokeWidth="4.4" />
      <path d="M-17 13.4V17Q0 23 17 17V13.4Z" fill="#14151c" stroke="#050308" strokeWidth="1.4" /><ellipse cy="13.4" rx="17" ry="4.2" fill="url(#casco-iron)" stroke="#050308" strokeWidth="1.1" /><path d="M-15.6 15.6Q0 20.8 15.6 15.6" stroke={BRASS} strokeWidth="1.1" fill="none" />
      <path d={SMUGGLER} fill="url(#casco-cloak)" stroke="#050308" strokeWidth="1.5" />
      <path d="M-11.4 12Q-10.6 2-6.2-5.4" stroke="#a7a3c4" strokeWidth="1.3" fill="none" /><path d="M-4 12.4Q-4.6 2-2-4.4M4.4 12.4Q5 3 2.4-4.4M9 12Q8.4 4 5.6-2" stroke="#050308" strokeWidth="1.1" fill="none" />
      {/* Cowl, eyes, and the three-cornered hat with its tarnished braid. */}
      <path d="M-5.6-14.2Q0-12 5.6-14.2Q6.6-9 0-4.6Q-6.6-9-5.6-14.2Z" fill="#050308" /><path d="M-3.9-11.4L-1-10.3M3.9-11.4L1-10.3" stroke="#ff5a3c" strokeWidth="1.8" /><path d="M-7.4-7Q0-1.6 7.4-7L6-3.4Q0 1-6-3.4Z" fill="#7a1a2c" stroke="#050308" strokeWidth=".8" />
      <path d="M-14-16.5Q0-11.4 14-16.5" stroke="#d9b563" strokeWidth="1.5" fill="none" /><path d="M-6-18.6Q-4-22.6-3.4-24.6" stroke="#8e8aac" strokeWidth="1.1" fill="none" />
      {/* The lantern he carries low. */}
      <circle cx="12" cy="3.4" r="9" fill="url(#casco-lamp)" /><path d="M6.4-1.4Q9-4 12-2.6" stroke="#050308" strokeWidth="2.2" fill="none" />
      <path d="M9.4 .2H14.6L15.4 7.2H8.6Z" fill="#ffcf5c" stroke="#050308" strokeWidth="1.1" /><path d="M9.2 0L12-2.8L14.8 0ZM8.4 7.2H15.6" fill="#3a3528" stroke="#050308" strokeWidth="1.1" /><path d="M12 5.8Q10.4 4 12 1.6Q13.6 4 12 5.8Z" fill="#fffdf0" />
    </g>
  );
}

/* -------------------------------------- Development cards -------------------------------------- */

export function DevCardIconSvg({ kind, size = 32, className }: { kind: CascoDevKind; size?: number; className?: string }) {
  return <Plate size={size} box={34} className={className} title={DEV_CARD_META[kind].name}><g stroke={PIECE_INK} strokeWidth="1.2"><DevGlyph kind={kind} /></g></Plate>;
}

/** The emblem alone, for nesting inside another picture. */
export function DevGlyph({ kind }: { kind: CascoDevKind }) {
  switch (kind) {
    case 'coast_guard': return (
      <>
        <path d="M-13-10L13 12M13-10L-13 12" stroke={PIECE_INK} strokeWidth="5" /><path d="M-13-10L13 12M13-10L-13 12" stroke="#c89258" strokeWidth="2.6" />
        <path d="M0-14.6Q6-11.4 11.4-11.6Q12.6 5 0 14.6Q-12.6 5-11.4-11.6Q-6-11.4 0-14.6Z" fill="url(#casco-brass)" /><path d="M0-11.6Q5-9 9-9Q9.4 4 0 11.4Q-9.4 4-9-9Q-5-9 0-11.6Z" fill="#2c5a7c" /><path d="M0-11.6Q5-9 9-9Q9.4 4 0 11.4Z" fill="#183a54" stroke="none" />
        <g fill="none" stroke={BONE} strokeWidth="1.7"><circle cy="-6.4" r="1.8" /><path d="M0-4.4V7M-3.6-2H3.6M-5.6 2.4Q-5 7 0 7.4Q5 7 5.6 2.4" /></g>
      </>
    );
    case 'maritime_charter': return (
      <>
        <path d="M-10-12.6H9.4Q12.6-12.6 12.6-9.6T9.6-6.8V11Q9.6 14-6.6 14Q-10 14-10 11Z" fill="url(#casco-parch)" /><path d="M9.6-6.8H4V-10Q4-12.6 7-12.6H9.4Q12.6-12.6 12.6-9.6T9.6-6.8Z" fill="#c8b38b" /><path d="M-10 11V9.6H-13.4Q-13.8 14-9.6 14H6Q3 14 3 11V9.6H-10Z" fill="#dfd0b1" />
        <path d="M-6.6-8.8H1M-6.6-5.6H1.6M-6.6 5.8H-1" stroke="#7d6340" strokeWidth="1.1" /><circle cx="-2.6" cy="0" r="3.9" fill="none" stroke="#7d6340" strokeWidth=".8" /><path d="M-2.6-3.6L-1.6 0L-2.6 3.6L-3.6 0Z" fill="#a12b3d" stroke="none" />
        <path d="M4 7.6L2.6 15.4L6.4 13L10 15.4L8.8 7.6Z" fill="#8d1f31" strokeWidth=".9" /><path d="M6.4-.8L8.2.4L10.4.2L11 2.4L12.8 3.8L11.8 5.8L12 8L9.8 8.4L8.2 10L6.2 9L4 9.6L3 7.6L1 6.6L1.8 4.4L1.2 2.2L3.2 1.4L4.4-.4Z" fill="#c83742" strokeWidth=".9" /><circle cx="6.6" cy="4.6" r="2.7" fill="none" stroke="#f5848c" strokeWidth=".9" />
      </>
    );
    case 'road_works': return (
      <>
        <g transform="rotate(-24)"><path d="M-14 1.6H13V6.2H-14Z" fill="#a9713c" /><path d="M-14 7.6H13V12.2H-14Z" fill="#7a4c24" /><path d="M-11 3H8M-9 9.2H10" stroke="#e9bf85" strokeWidth=".9" /><circle cx="-11" cy="4.6" r=".8" fill={PIECE_INK} stroke="none" /><circle cx="10.4" cy="4.6" r=".8" fill={PIECE_INK} stroke="none" /><circle cx="-11" cy="10.6" r=".8" fill={PIECE_INK} stroke="none" /><circle cx="10.4" cy="10.6" r=".8" fill={PIECE_INK} stroke="none" /></g>
        <g transform="rotate(38 2 -2)"><path d="M.6-8H4V12.6H.6Z" fill="#d9a468" /><path d="M-6.4-14H7.4L10.6-11.4L7.4-7.6H-6.4Z" fill="url(#casco-steel)" /><path d="M-5-12.6H7" stroke="#fff" strokeWidth=".9" /></g>
      </>
    );
    case 'bountiful_catch': return (
      <>
        <path d="M-14.6-2Q-15.6 9-5 12.6Q5 14.6 9 7.4L9.6-4.6Q2 2-5.6.4Q-10.4-.8-10.4-4.6Q-13.4-5.4-14.6-2Z" fill="#c8883f" /><path d="M-12.6 1Q-11.6 8.6-4 10.6M-7.6 3Q-6 9 1.4 11.4M-.6 3.4Q1.4 8.4 6 9.6" stroke="#6b3f14" strokeWidth="1.1" fill="none" /><ellipse cx="9.4" cy="1.2" rx="4" ry="7.2" fill="#4b2a0c" transform="rotate(8 9.4 1.2)" />
        <path d="M5-3.4Q-3-4.6-4.6-10.6Q3-12.6 8-5.6Z" fill="#8fc7d6" /><path d="M-4.6-10.6L-9-13.4L-7.6-8.4Z" fill="#5fa3b8" /><circle cx="4.4" cy="-6.6" r=".9" fill={PIECE_INK} stroke="none" />
        <path d="M8-4.6Q5.6-11 9.6-15.4Q14.4-11.6 12.4-3.8Z" fill="#ffdc6e" /><path d="M10-13V-5" stroke="#b9791c" strokeWidth=".9" /><circle cx="13" cy="5" r="3.4" fill="#c83742" /><circle cx="9.6" cy="10.4" r="3" fill="#e9783c" /><circle cx="14" cy="11" r="2.4" fill="#7fae4c" />
      </>
    );
    case 'harbor_monopoly': return (
      <>
        <path d="M-1.3-11.4H1.3V9H-1.3Z" fill="url(#casco-gilt)" /><path d="M-7 13.6Q-6 9 0 9T7 13.6Z" fill="url(#casco-brass)" /><path d="M-12-8.4Q-5-11.6 0-9.4Q5-11.6 12-8.4" fill="none" stroke={PIECE_INK} strokeWidth="4" /><path d="M-12-8.4Q-5-11.6 0-9.4Q5-11.6 12-8.4" fill="none" stroke="#f3dda0" strokeWidth="2" />
        <path d="M-12-8L-15 2M-12-8L-7 2M12-8L7 2M12-8L15 2" strokeWidth=".8" /><path d="M-16 2H-6Q-7 6.6-11 6.6T-16 2Z" fill="url(#casco-gilt)" /><path d="M6 2H16Q15 6.6 11 6.6T6 2Z" fill="url(#casco-gilt)" />
        <path d="M-13.6 1.6V-1.8H-8.6V1.6Z" fill="#b9604a" strokeWidth=".8" /><path d="M8.6 1.6L9.4-1.6H12.8L13.6 1.6Z" fill="#8c9cbe" strokeWidth=".8" /><circle cy="-11.6" r="4.4" fill="#6a4a94" /><path d="M-2.6-10.2V-13L-1.2-11.8L0-13.8L1.2-11.8L2.6-13V-10.2Z" fill="#ffe08a" strokeWidth=".6" />
      </>
    );
  }
}

/* -------------------------------------- Awards and dice -------------------------------------- */

export function AwardMedallionSvg({ kind, active = true, size = 48 }: { kind: CascoAwardKind; active?: boolean; size?: number }) {
  const road = kind === 'longest_route';
  const enamel = active ? (road ? '#1f5d78' : '#8d1f31') : '#3a3a3c';
  return (
    <Plate size={size} box={68} title={road ? 'Longest Trade Route' : 'Largest Watch'}>
      <g opacity={active ? 1 : 0.55}>
        <path d="M-14 15L-20 33L-11 29L-5 34L0 18L5 34L11 29L20 33L14 15Z" fill={active ? (road ? '#2568c4' : '#a12b3d') : '#4a4a4c'} stroke={PIECE_INK} strokeWidth="1.3" />
        {active && <RosePoints count={16} far={30} near={23} lit="#ffe9ad" dark="#a37e38" />}
        <circle r="24" fill={active ? 'url(#casco-brass)' : 'url(#casco-iron)'} stroke={PIECE_INK} strokeWidth="1.4" /><circle r="19.4" fill={enamel} stroke="#f3dda0" strokeWidth="1.1" /><circle r="17.4" fill="url(#casco-hatch-light)" opacity=".3" />
        {road ? (
          <g fill="none"><path d="M-12 11L-5 2L3 6L6-5L13-9" stroke={PIECE_INK} strokeWidth="7" /><path d="M-12 11L-5 2L3 6L6-5L13-9" stroke="#f3dda0" strokeWidth="4" /><path d="M-12 11L-5 2L3 6L6-5L13-9" stroke="#8a5a2c" strokeWidth="1.1" />{([[-12, 11], [-5, 2], [3, 6], [6, -5], [13, -9]] as const).map(([x, y]) => <circle key={x} cx={x} cy={y} r="2.7" fill="#fff6e8" stroke={PIECE_INK} strokeWidth="1" />)}<path d="M-10-4V-12L-3-8.6Z" fill="#c83742" stroke={PIECE_INK} strokeWidth=".9" /></g>
        ) : (
          <g><path d="M-3-5L-16-10V0ZM3-5L16-10V0Z" fill="#ffe9ad" opacity=".75" /><g stroke={PIECE_INK} strokeWidth="1.1"><path d="M-5 13L-3.2-3H3.2L5 13Z" fill="#fff6e8" /><path d="M-4.4 8L-3.8 2.6H3.8L4.4 8Z" fill="#c83742" /><path d="M-4-3V-8H4V-3Z" fill="#ffd06e" /><path d="M-5-8L0-13.6L5-8Z" fill="#2b2e37" /><path d="M-10 13.4H10" strokeWidth="2.6" /></g></g>
        )}
        <path d="M-17.6-12A21.6 21.6 0 0 1 4-21.2" fill="none" stroke="#fffdf0" strokeWidth="1.3" opacity={active ? 0.8 : 0.3} />
      </g>
    </Plate>
  );
}

const PIP = 10.5;
const DIE_FACES: Readonly<Record<number, readonly Pt[]>> = {
  1: [[0, 0]],
  2: [[-PIP, -PIP], [PIP, PIP]],
  3: [[-PIP, -PIP], [0, 0], [PIP, PIP]],
  4: [[-PIP, -PIP], [PIP, -PIP], [-PIP, PIP], [PIP, PIP]],
  5: [[-PIP, -PIP], [PIP, -PIP], [0, 0], [-PIP, PIP], [PIP, PIP]],
  6: [[-PIP, -PIP], [PIP, -PIP], [-PIP, 0], [PIP, 0], [-PIP, PIP], [PIP, PIP]],
};

export function DieSvg({ value, size = 44, rolling = false, tone = 'ivory' }: { value: number; size?: number; rolling?: boolean; tone?: 'ivory' | 'mahogany' }) {
  const ivory = tone === 'ivory';
  return (
    <Plate size={size} box={48} title={`Die showing ${value}`}>
      <g className={rolling ? 'casco-die-tumble' : undefined}>
        <rect x="-19.4" y="-16.6" width="40" height="40" rx="8.4" fill="#0d0803" opacity=".42" />
        <rect x="-20.4" y="-20.4" width="40.8" height="40.8" rx="8.4" fill={ivory ? '#9c8455' : '#2c0a08'} stroke={PIECE_INK} strokeWidth="1.3" /><rect x="-19.4" y="-19.6" width="38.4" height="37.4" rx="7.6" fill={ivory ? 'url(#casco-ivory)' : 'url(#casco-mahogany)'} />
        <path d="M-17.6 9V-12Q-17.6-17.8-11.8-17.8H11" fill="none" stroke={ivory ? '#ffffff' : '#f0a08a'} strokeWidth="1.6" opacity=".85" strokeLinecap="round" />
        {(DIE_FACES[value] ?? []).map(([x, y]) => <g key={`${x}${y}`} transform={put(x, y - 0.7)}><circle r="3.9" fill={ivory ? (value === 1 ? '#a12b3d' : INK) : '#f6e6c4'} /><path d="M-2.6 2.4A3.6 3.6 0 0 0 2.8 2.2" fill="none" stroke={ivory ? '#fffdf4' : '#3a0d0a'} strokeWidth=".9" opacity=".7" /></g>)}
      </g>
    </Plate>
  );
}
