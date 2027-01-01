/**
 * The last thing the table sees before its epilogue: the coast of Maine broken and swallowed, or the Sleeper
 * broken against four sealed Gates.
 *
 * All of it is flat polygons moved by transform and opacity. Every motion runs once and holds, and the whole
 * picture takes itself off the page when it is over, so a table at rest carries nothing of it.
 */
import { FastForward } from 'lucide-react';
import { memo, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { BOLT, EM, Facets, at, f, mirrored, ring, star, type Facet, type Point, type Vars } from './FunCallouts';
import type { CinemaKind } from './finale';

/* ------------------------------------- The clock ------------------------------------- */

/** Length, and the moment the picture is at its fullest, which is where a frozen preview holds it. */
const REEL: Readonly<Record<CinemaKind, { readonly ms: number; readonly peak: number; readonly title: string }>> = {
  defeat: { ms: 3050, peak: 2420, title: 'THE COAST FALLS' },
  victory: { ms: 2450, peak: 1690, title: 'THE FOUR THRESHOLDS HOLD!' },
};
/** The picture fades off over this long. */
const FADE_MS = 280;
/** The epilogue is laid beneath while the picture still covers it, since a window opened for the first time takes a moment to stand. */
const LAY_MS = 680;

/** One motion: which, when it begins, and how long it takes. */
const Move = ({ by, from = 0, ms, vars, children }: { by: string; from?: number; ms: number; vars?: Vars; children: ReactNode }) => <g className={`cine cn-${by}`} style={{ '--d': `${Math.round(from)}ms`, '--l': `${Math.round(ms)}ms`, ...vars } as Vars}>{children}</g>;
const At = ({ x, y, s = 1, children }: { x: number; y: number; s?: number; children: ReactNode }) => <g transform={`translate(${x.toFixed(1)} ${y.toFixed(1)})${s === 1 ? '' : ` scale(${s.toFixed(3)})`}`}>{children}</g>;

/* ------------------------------------- Geometry ------------------------------------- */

/** The same scatter every time, from 0 to 1. */
const chance = (i: number, k = 1): number => { const v = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return v - Math.floor(v); };
const channels = (ink: string) => [1, 3, 5].map((i) => parseInt(ink.slice(i, i + 2), 16));
function mix(a: string, b: string, t: number): string {
  const [p, q] = [channels(a), channels(b)];
  return `#${p.map((v, i) => Math.round(v + (q[i]! - v) * Math.max(0, Math.min(1, t))).toString(16).padStart(2, '0')).join('')}`;
}
/** Steps through several inks as `t` runs from 0 to 1. */
function ramp(inks: readonly string[], t: number): string {
  const span = Math.max(0, Math.min(0.9999, t)) * (inks.length - 1);
  return mix(inks[Math.floor(span)]!, inks[Math.floor(span) + 1]!, span % 1);
}
const centre = (of: readonly Point[]): Point => [of.reduce((s, p) => s + p[0], 0) / of.length, of.reduce((s, p) => s + p[1], 0) / of.length];
const moved = (of: readonly Facet[], dx: number, dy: number): readonly Facet[] => of.map((x) => ({ ink: x.ink, at: x.at.map(([px, py]) => [px + dx, py + dy] as const) }));

/** A whole sheet of sky, each facet inked by how far it lies from the light. */
function sky(w: number, h: number, light: Point, reach: number, inks: readonly string[], seed: number): readonly Facet[] {
  const [cols, rows] = [Math.max(7, Math.round(w / 125)), Math.max(6, Math.round(h / 118))];
  const stray = (i: number, last: number, v: number) => (i === 0 || i === last ? 0 : (v - 0.5) * 0.8);
  const node = (i: number, j: number): Point => [-w / 2 + ((i + stray(i, cols, chance(i * 31 + j, seed))) * w) / cols, -h / 2 + ((j + stray(j, rows, chance(i + j * 17, seed + 3))) * h) / rows];
  return Array.from({ length: cols * rows }, (_, n) => {
    const [i, j] = [n % cols, Math.floor(n / cols)];
    const [a, b, c, d] = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)];
    return ((i + j) % 2 ? [[a, b, c], [a, c, d]] : [[a, b, d], [b, c, d]]).map((tri, k): Facet => {
      const [x, y] = centre(tri);
      return { at: tri, ink: ramp(inks, Math.hypot((x - light[0]) * 0.86, y - light[1]) / reach + (chance(n * 2 + k, seed + 7) - 0.5) * 0.17) };
    });
  }).flat();
}

/** A row of breaking swells, each with a lit face, a dark one and a cap of foam. */
function swells(w: number, top: number, foot: number, wide: number, [lit, dark, deep, foam]: readonly [string, string, string, string], seed: number): readonly Facet[] {
  const n = Math.ceil(w / wide) + 1;
  const left = -(n * wide) / 2;
  const crests = Array.from({ length: n }, (_, i) => {
    const x = left + i * wide;
    const peak = x + wide * (0.34 + chance(i, seed) * 0.3);
    const lift = top - 10 - chance(i, seed + 1) * 26;
    const low = top + 62 + chance(i, seed + 2) * 30;
    return [
      f(lit, x - wide * 0.16, top + 40, peak, lift, peak - wide * 0.1, low), f(dark, peak, lift, x + wide * 1.16, top + 40, peak - wide * 0.1, low),
      f(foam, peak - wide * 0.17, lift + 17, peak, lift, peak + wide * 0.19, lift + 15, peak + wide * 0.02, lift + 10),
    ];
  }).flat();
  return [f(deep, left - wide, top + 30, -left + wide, top + 30, -left + wide, foot, left - wide, foot), ...crests];
}

interface Limb { readonly lit: readonly string[]; readonly dark: readonly string[]; readonly cup: string; readonly pit: string }
const FLESH: Limb = { lit: ['#3fa596', '#55bda9', '#328d82'], dark: ['#11504f', '#0c3f42', '#176260'], cup: '#f0b08a', pit: '#6b2430' };
const DEEP: Limb = { lit: ['#2a7d74', '#35938a', '#226a66'], dark: ['#0c3a3c', '#082c30', '#114a4a'], cup: '#d08a72', pit: '#4d1a26' };

/** A feeler laid along its own spine. Each step turns by the next of `turns`, so a run of growing turns winds into a spiral. */
function feeler(start: Point, heading: number, step: number, turns: readonly number[], thick: number, limb: Limb, cups: 1 | -1 | 0 = 0): readonly Facet[] {
  const n = turns.length;
  const spine: { readonly p: Point; readonly deg: number; readonly w: number }[] = [];
  let p = start;
  let deg = heading;
  for (let i = 0; i <= n; i += 1) {
    const t = i / n;
    spine.push({ p, deg, w: thick * (1 - t) ** 0.8 + 1.5 });
    if (i < n) {
      deg += turns[i]!;
      const [dx, dy] = at(step * (1 - 0.62 * t * t), deg);
      p = [p[0] + dx, p[1] + dy];
    }
  }
  const off = (i: number, k: number): Point => { const { p: [x, y], deg: d, w } = spine[i]!; const [nx, ny] = at(w * k, d + 90); return [x + nx, y + ny]; };
  return spine.slice(0, -1).flatMap((_, i): readonly Facet[] => {
    const [lean, next] = i % 2 ? [-0.3, -0.1] : [-0.1, -0.3];
    const plates: Facet[] = [
      { ink: limb.lit[i % limb.lit.length]!, at: [off(i, -1), off(i, lean), off(i + 1, next), off(i + 1, -1)] },
      { ink: limb.dark[i % limb.dark.length]!, at: [off(i, lean), off(i, 1), off(i + 1, 1), off(i + 1, next)] },
    ];
    const { w } = spine[i]!;
    if (cups !== 0 && w > 8) {
      const [cx, cy] = off(i, 0.52 * cups);
      const cup = (r: number, ink: string): Facet => ({ ink, at: Array.from({ length: 6 }, (_u, k) => { const [x, y] = at(r, k * 60 + spine[i]!.deg); return [cx + x, cy + y] as const; }) });
      plates.push(cup(w * 0.27, limb.cup), cup(w * 0.13, limb.pit));
    }
    return plates;
  });
}

/* ------------------------------------ The Sleeper ------------------------------------ */

/** A wing bone: two long plates from one joint to the next. */
function bone([ax, ay]: Point, [bx, by]: Point, wa: number, wb: number): readonly Facet[] {
  const deg = (Math.atan2(by - ay, bx - ax) * 180) / Math.PI + 90;
  const [a, b] = [at(wa, deg), at(wb, deg)];
  return [{ ink: 'n1', at: [[ax, ay], [bx, by], [bx + b[0], by + b[1]], [ax + a[0], ay + a[1]]] }, { ink: 'n2', at: [[ax, ay], [bx, by], [bx - b[0], by - b[1]], [ax - a[0], ay - a[1]]] }];
}

/** The left half, with the waterline at 0. The right is its mirror in darker inks, since the light comes from the left. */
const WING: readonly Facet[] = [
  // Membrane between the fingers, torn to points along its edge.
  f('w1', -470, -500, -742, -430, -672, -300), f('w2', -470, -500, -672, -300, -828, -216), f('w3', -470, -500, -828, -216, -668, -104), f('w2', -470, -500, -668, -104, -762, 34),
  f('w4', -470, -500, -762, 34, -520, -130), f('w1', -470, -500, -520, -130, -330, -350), f('w5', -520, -130, -762, 34, -592, 6), f('w4', -520, -130, -592, 6, -566, 130),
  f('w3', -330, -350, -520, -130, -340, -96), f('w5', -520, -130, -566, 130, -340, -96), f('w4', -340, -96, -566, 130, -372, 60), f('w5', -340, -96, -372, 60, -170, 90), f('w2', -330, -350, -340, -96, -120, -150), f('w4', -120, -150, -340, -96, -170, 90),
  // The storm behind it catches the leading edge.
  f('r1', -470, -500, -742, -430, -606, -484), f('r2', -330, -350, -470, -500, -424, -398),
  ...bone([-470, -500], [-742, -430], 9, 2), ...bone([-470, -500], [-828, -216], 10, 2), ...bone([-470, -500], [-762, 34], 10, 2), ...bone([-330, -350], [-566, 130], 9, 2), ...bone([-120, -150], [-330, -350], 24, 17), ...bone([-330, -350], [-470, -500], 17, 11),
  f('k1', -486, -492, -470, -506, -498, -590), f('k2', -470, -506, -452, -494, -498, -590), f('k1', -344, -352, -330, -364, -352, -412), f('k2', -330, -364, -314, -350, -352, -412),
];
const TRUNK: readonly Facet[] = [
  f('b1', 0, -200, -118, -206, -72, -104), f('b1', -118, -206, -220, -160, -150, -74), f('b2', -118, -206, -150, -74, -72, -104), f('b1', -220, -160, -296, -62, -206, -24), f('b2', -220, -160, -206, -24, -150, -74), f('b3', -296, -62, -330, 130, -226, 130, -206, -24),
  f('b2', -150, -74, -206, -24, -124, 40), f('b3', -206, -24, -226, 130, -124, 40), f('b4', -226, 130, -110, 130, -124, 40), f('b2', -72, -104, -150, -74, -124, 40, -42, 6), f('b3', 0, -200, -72, -104, -42, 6, 0, -4), f('b3', -42, 6, -124, 40, -110, 130, -30, 130), f('b4', -42, 6, -30, 130, 0, 130, 0, -4),
  // Barnacled spines along the shoulder.
  f('k1', -170, -186, -140, -200, -186, -262), f('k2', -140, -200, -122, -194, -186, -262), f('k1', -244, -136, -216, -160, -276, -206), f('k2', -216, -160, -200, -148, -276, -206), f('r2', -220, -160, -296, -62, -276, -112),
];
const HEAD: readonly Facet[] = [
  // Crown of ridges.
  f('k1', 0, -596, -24, -478, 0, -486), f('k1', -66, -570, -36, -474, -56, -462), f('k2', -66, -570, -56, -462, -74, -462), f('k1', -132, -520, -84, -452, -98, -436), f('k2', -132, -520, -98, -436, -116, -414), f('k1', -194, -444, -124, -406, -134, -382), f('k2', -194, -444, -134, -382, -148, -352), f('k1', -216, -354, -152, -338, -152, -312), f('k2', -216, -354, -152, -312, -154, -286),
  // The skull behind the plates, so no light comes through between them.
  f('h3', 0, -486, -62, -466, -120, -412, -152, -342, -154, -278, -120, -210, -84, -158, 0, -142),
  // Cranium.
  f('h1', 0, -490, -64, -470, -56, -392, 0, -408), f('h1', -64, -470, -122, -414, -56, -392), f('h2', -122, -414, -96, -338, -56, -392), f('h2', -122, -414, -154, -342, -96, -338), f('h3', -154, -342, -156, -276, -126, -304, -96, -338), f('h2', 0, -408, -56, -392, -34, -312, 0, -322), f('h3', -56, -392, -96, -338, -34, -312),
  // Sockets, cheeks and jaw.
  f('h5', -134, -300, -28, -262, -34, -222, -106, -230), f('h4', -156, -276, -134, -300, -106, -230, -122, -208), f('h3', -106, -230, -34, -222, -48, -176, -96, -176), f('h4', -122, -208, -106, -230, -96, -176, -84, -156), f('h2', 0, -322, -34, -312, -28, -262, -34, -222, 0, -206), f('h4', 0, -206, -34, -222, -48, -176, 0, -160), f('h5', -96, -176, -48, -176, 0, -160, 0, -140, -84, -156),
  // A heavy brow, drawn down in anger.
  f('h1', -160, -334, -98, -344, -22, -292, -28, -272), f('h3', -160, -334, -28, -272, -24, -256, -138, -302),
];
/** Lit from inside, and so left out of the mirror's darker inks. */
const EYE: readonly Facet[] = [
  f('#7a0f1e', -130, -292, -30, -256, -42, -226, -102, -232), f('#ff7a1f', -120, -284, -40, -252, -50, -232, -98, -238), f('#ffc145', -104, -274, -52, -250, -58, -238, -92, -246), f('#fff3bf', -94, -268, -70, -256, -80, -248), f('#9c0f22', -82, -270, -70, -250, -78, -232, -88, -250),
  f('#ffb13a', -92, -366, -80, -374, -72, -362, -82, -354), f('#ff7a1f', -46, -374, -36, -380, -30, -368, -38, -362),
];
const EYES: readonly Facet[] = [...EYE, ...mirrored(EYE, {})];

type Inks = Readonly<Record<string, string>>;
const LIT: Inks = { w1: '#1f6f6c', w2: '#195a5a', w3: '#134748', w4: '#0e383b', w5: '#0a2b2f', r1: '#e8622f', r2: '#a12335', n1: '#4fae9f', n2: '#1b5c5a', k1: '#cfe9d2', k2: '#5f9a8c', b1: '#2f8f84', b2: '#1c6562', b3: '#124a4b', b4: '#0b3236', h1: '#a5efd9', h2: '#5cc4ae', h3: '#318c81', h4: '#1a5f5c', h5: '#061a1f' };
const SHADE: Inks = { w1: '#165453', w2: '#124547', w3: '#0e3639', w4: '#0a2a2e', w5: '#072024', r1: '#b93a2c', r2: '#761a2a', n1: '#2c7a72', n2: '#103f41', k1: '#8cbfae', k2: '#3a6c66', b1: '#1c6562', b2: '#124a4b', b3: '#0c3639', b4: '#07252a', h1: '#62c4b0', h2: '#37958a', h3: '#1f6a66', h4: '#114646', h5: '#041216' };
const both = (half: readonly Facet[]): readonly Facet[] => [...half.map((x) => ({ ink: LIT[x.ink] ?? x.ink, at: x.at })), ...mirrored(half, SHADE)];

/** Four feelers to a side, every one of them wound up at its end. */
const BEARD: readonly Facet[] = [1, -1].flatMap((side) => {
  const wind = (...turns: readonly number[]) => turns.map((k) => k * side);
  return [
    ...feeler([-84 * side, -182], 90 + 24 * side, 34, wind(6, 8, 2, -8, -14, -20, -30, -38, -46, -54, -60), 20, DEEP),
    ...feeler([-60 * side, -176], 90 + 8 * side, 36, wind(4, 2, -4, 6, 14, 24, 34, 44, 54, 60), 21, FLESH),
    ...feeler([-34 * side, -170], 90 + 2 * side, 34, wind(-2, 4, 6, -6, -16, -28, -38, -48, -58), 19, DEEP),
    ...feeler([-12 * side, -166], 90 - 2 * side, 30, wind(2, -4, -6, 8, 18, 30, 42, 52), 17, FLESH),
  ];
});
const WINGS = both(WING);
const SLEEPER: readonly Facet[] = [...both(TRUNK), ...both(HEAD), ...EYES, ...BEARD];

/** What the Gates throw him back as: one dark shape, then the pieces of it. Neighbours go together, two to a piece. */
const OBSIDIAN = ['#0c1a20', '#16303a', '#0a141a', '#1d3f4a', '#10242c'] as const;
const DARK_HALF: readonly Facet[] = [...WING, ...TRUNK, ...HEAD].filter((x) => x.ink[0] !== 'n' && x.ink[0] !== 'r').map((x, i) => ({ ink: OBSIDIAN[i % 5]!, at: x.at }));
const DARK_MIRROR = mirrored(DARK_HALF, {});
const SHADOW: readonly Facet[] = [...DARK_HALF, ...DARK_MIRROR];
const PIECES = [DARK_HALF, DARK_MIRROR].flatMap((half) => Array.from({ length: Math.ceil(half.length / 2) }, (_, i) => {
  const of = half.slice(i * 2, i * 2 + 2);
  const [x, y] = centre(of.flatMap((facet) => facet.at));
  return { x, y, of: moved(of, -x, -y) };
}));

/** Feelers that come down across the coast. Each lands on 0,0 and is rooted in the sea behind it. */
const OVER = [-4, -6, -10, -16, -22, -26, -26, -22, -14, 4, 14, 26, 38, 46] as const;
const SLAMS = [
  { by: 'slam-left', root: [326, -74] as Point, of: feeler([326, -74], -104, 62, OVER, 58, FLESH, -1) },
  { by: 'slam-left', root: [226, -70] as Point, of: feeler([226, -70], -94, 50, [-6, -10, -18, -28, -32, -30, -22, -8, 8, 22, 34, 44], 54, DEEP, -1) },
  { by: 'slam-right', root: [-326, -74] as Point, of: feeler([-326, -74], -76, 62, OVER.map((k) => -k), 58, FLESH, 1) },
] as const;

/* ------------------------------------- The coast ------------------------------------- */

const CHARTED = ['#d8c596', '#cbb482', '#dfcfa4', '#bfa673', '#c8b07c', '#b59a66'] as const;
const GRANITE = ['#4b5458', '#394145', '#2b3135', '#434b4f'] as const;

interface Shard { readonly key: number; readonly c: Point; readonly of: readonly Facet[] }
interface Coast { readonly shards: readonly Shard[]; readonly shoreAt: (x: number) => number }

const pine = (x: number, y: number, s: number): readonly Facet[] => [0, 1].flatMap((k) => [f('#2b5a48', x - 9 * s, y - 13 * s * k, x, y - (24 + 14 * k) * s, x, y - 13 * s * k), f('#163a31', x, y - 13 * s * k, x, y - (24 + 14 * k) * s, x + 9 * s, y - 13 * s * k)]);

/** A strip of the chart as thick as a ledge, already cut along the lines it will break on. */
function coastline(w: number, top: number, foot: number, cols: number, rows: number): Coast {
  const wide = w / cols;
  // Deep bays between long fingers of land, as the coast east of Casco Bay runs.
  const shore = (i: number) => top + (i % 2 ? 30 : -14) + (chance(i, 5) - 0.5) * 34;
  const node = (i: number, j: number): Point => {
    const edge = i === 0 ? -40 : i === cols ? 40 : null;
    const x = -w / 2 + i * wide;
    if (j === 0) return [x + (edge ?? (chance(i, 9) - 0.5) * wide * 0.5), shore(i)];
    return [x + (edge ?? (chance(i * 7 + j, 11) - 0.5) * wide * 0.72), top + ((foot - top) * (j + (j === rows ? 0.25 : (chance(i + j * 13, 12) - 0.5) * 0.55))) / rows];
  };
  const shards = Array.from({ length: cols * rows }, (_, n): readonly Shard[] => {
    const [i, j] = [n % cols, Math.floor(n / cols)];
    const [a, b, c, d] = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)];
    const cuts: readonly (readonly Point[])[] = chance(n, 21) <= 0.42 ? [[a, b, c, d]] : chance(n, 22) > 0.5 ? [[a, b, c], [a, c, d]] : [[a, b, d], [b, c, d]];
    return cuts.map((cut, k): Shard => {
      const [cx, cy] = centre(cut);
      const rim = cut.map(([px, py]) => [px - cx, py - cy] as const);
      const sides = rim.map((p, e) => [p, rim[(e + 1) % rim.length]!] as const);
      const peak: Point = [(chance(n + k, 31) - 0.5) * 34, (chance(n + k, 32) - 0.6) * 22];
      const dusk = 0.1 + 0.34 * (Math.abs(cx) / (w / 2)) ** 1.6 + (0.16 * j) / rows;
      return {
        key: n * 2 + k, c: [cx, cy],
        of: [
          ...sides.map(([p, q], e): Facet => ({ ink: GRANITE[(n + e) % 4]!, at: [p, q, [q[0], q[1] + 34], [p[0], p[1] + 34]] })),
          ...sides.map(([p, q], e): Facet => ({ ink: mix(CHARTED[(n * 3 + e * 2 + k) % 6]!, '#5b3a2c', dusk), at: [p, q, peak] })),
          ...(j < rows - 1 && chance(n + k, 41) > 0.5 ? [...pine(-16, 6, 0.9), ...pine(6, 12, 1.15)] : []),
        ],
      };
    });
  }).flat();
  return { shards, shoreAt: (px) => { const k = Math.max(0, Math.min(cols - 0.001, (px + w / 2) / wide)); const i = Math.floor(k); return shore(i) + (shore(i + 1) - shore(i)) * (k - i); } };
}

/** A jagged split in the ground, glowing from beneath. */
function fault(reach: number, deg: number, seed: number): readonly Facet[] {
  const n = 5;
  const spine = Array.from({ length: n + 1 }, (_, i): Point => {
    const [x, y] = at((reach * i) / n, deg);
    const [nx, ny] = at(i === 0 || i === n ? 0 : (chance(i, seed) - 0.5) * 46, deg + 90);
    return [x + nx, (y + ny) * 0.62];
  });
  const strip = (k: number, ink: string): readonly Facet[] => spine.slice(0, -1).map(([px, py], i) => {
    const [qx, qy] = spine[i + 1]!;
    const [a, b] = [k * (1 - i / n), k * (1 - (i + 1) / n)];
    return f(ink, px, py - a, qx, qy - b, qx, qy + b, px, py + a);
  });
  return [...strip(13, '#14060a'), ...strip(6.5, '#c8313c'), ...strip(2.6, '#ffc07a')];
}

/* ----------------------------------- Three places ----------------------------------- */

const block = (x: number, y: number, w: number, h: number, lit: string, dark: string): readonly Facet[] => [f(lit, x, y, x, y - h, x + w * 0.56, y - h, x + w * 0.56, y), f(dark, x + w * 0.56, y, x + w * 0.56, y - h, x + w, y - h, x + w, y)];
const gable = (x: number, y: number, w: number, rise: number, lit: string, dark: string): readonly Facet[] => [f(lit, x - 6, y, x + w * 0.42, y - rise, x + w * 0.56, y), f(dark, x + w * 0.56, y, x + w * 0.42, y - rise, x + w + 6, y)];
const lamplit = (x: number, y: number, w = 10, h = 12): Facet => f('#ffd066', x, y, x, y - h, x + w, y - h, x + w, y);

/** Portland Head Light and its keeper's house. */
const LIGHTHOUSE: readonly Facet[] = [
  f('#5b6468', -84, 14, -52, -14, -10, 20), f('#3c4448', -52, -14, 24, -18, -10, 20), f('#2c3337', 24, -18, 92, 14, -10, 20),
  ...block(30, -4, 50, 30, '#d9cdb2', '#8d8068'), ...gable(30, -34, 50, 24, '#b93a34', '#6d1a22'), lamplit(40, -12),
  ...[0, 1, 2, 3].flatMap((k) => {
    const [a, b, y, t] = [27 - k * 3, 24 - k * 3, -6 - k * 33, -39 - k * 33];
    return [f(k % 2 ? '#c8403a' : '#f4ead2', -a, y, -b, t, 3, t, 4, y), f(k % 2 ? '#7a1a22' : '#a89a7e', 4, y, 3, t, b, t, a, y)];
  }),
  f('#2b2117', -22, -138, 22, -138, 18, -146, -18, -146), f('#fff6d0', -11, -146, -11, -168, 2, -168, 2, -146), f('#ffcf5e', 2, -146, 2, -168, 11, -168, 11, -146), f('#8d6d30', -17, -168, 0, -190, 2, -168), f('#4d3a18', 2, -168, 0, -190, 17, -168),
];
/** Cadillac Mountain over the cottages of Bar Harbor. */
const MOUNTAIN: readonly Facet[] = [
  f('#7d6f72', -122, 12, -66, -84, -34, 14), f('#57494f', -66, -84, -18, -40, -34, 14), f('#93797a', -44, 14, 14, -124, 30, 16), f('#5b4750', 14, -124, 62, -52, 30, 16), f('#6e5d62', 24, 16, 62, -52, 88, 16), f('#43363d', 62, -52, 124, 14, 88, 16), f('#e6d6c4', -6, -76, 14, -124, 22, -82, 8, -92),
  ...pine(-88, 16, 1.25), ...pine(-64, 20, 1.5), ...pine(92, 18, 1.35), ...block(-32, 20, 44, 26, '#efe2c4', '#9c8b6c'), ...gable(-32, -6, 44, 20, '#35706a', '#1b4442'), ...block(22, 22, 34, 20, '#e2cfa6', '#8f7c5a'), ...gable(22, 2, 34, 17, '#a8433c', '#64202a'), lamplit(-24, 14), lamplit(30, 17, 8, 9),
];
/** Eastport's sardine sheds, out on their piles. */
const CANNERY: readonly Facet[] = [
  ...[-84, -52, -20, 12, 44, 76].map((x) => f('#2e2118', x, 8, x + 8, 8, x + 8, 34, x, 34)), f('#6b4f34', -96, 2, 96, 2, 96, 12, -96, 12),
  ...block(-84, 2, 66, 40, '#b5523e', '#702a28'), ...gable(-84, -38, 66, 26, '#6e7a7c', '#3f484c'), ...block(44, -60, 17, 62, '#8a4a3a', '#4f2422'), f('#1c1412', 42, -122, 63, -122, 63, -115, 42, -115), ...block(-10, 2, 86, 54, '#c8a878', '#7d6142'), ...gable(-10, -52, 86, 30, '#7f8a8b', '#485256'),
  lamplit(4, -18), lamplit(24, -18), lamplit(44, -18), lamplit(-70, -12),
];

const PLACES = [{ of: LIGHTHOUSE, name: 'Portland Head Light', x: -0.335 }, { of: MOUNTAIN, name: 'Bar Harbor', x: 0 }, { of: CANNERY, name: 'Eastport', x: 0.335 }] as const;

function NamePlate({ name }: { name: string }) {
  const w = name.length * 9.6 + 34;
  return (
    <g transform="translate(0 52)">
      <path d={`M${-w / 2} -13H${w / 2}L${w / 2 - 9} 0 ${w / 2} 13H${-w / 2}L${-w / 2 + 9} 0Z`} fill="#f4e9cb" stroke="#241b13" strokeWidth="2" />
      <text y="5.800" textAnchor="middle" fontSize="16.500" fontWeight="700" fontFamily="var(--font-display)" fill="#2a1a10">{name}</text>
    </g>
  );
}

/* ------------------------------------- Loose parts ------------------------------------- */

interface BurstProps {
  readonly count: number;
  readonly from: number;
  readonly ms: number;
  readonly reach: number;
  readonly size: number;
  readonly lit: readonly string[];
  readonly dark: readonly string[];
  /** How far it leans upward: 0 flies every way, and 1 is a fountain. */
  readonly lift: number;
  readonly seed: number;
}

/** Splinters thrown out from a point, each with a lit face and a dark one. */
function Burst({ count, from, ms, reach, size, lit, dark, lift, seed }: BurstProps) {
  return Array.from({ length: count }, (_, i) => {
    const deg = lift > 0 ? -90 + (i / (count - 1) - 0.5) * (360 - 220 * lift) : (i * 360) / count;
    const [x, y] = at(reach * (0.55 + chance(i, seed) * 0.6), deg + (chance(i, seed + 1) - 0.5) * 16);
    const s = (11 + chance(i, seed + 2) * 17) * size;
    return (
      <Move key={i} by="fling" from={from + chance(i, seed + 3) * 70} ms={ms} vars={{ '--x': `${x.toFixed(0)}px`, '--y': `${y.toFixed(0)}px`, '--turn': `${i % 2 ? 300 : -340}deg` }}>
        <Facets of={[f(lit[i % lit.length]!, 0, -s, s * 0.62, s * 0.24, 0, s * 0.72), f(dark[i % dark.length]!, 0, -s, -s * 0.6, s * 0.2, 0, s * 0.72)]} />
      </Move>
    );
  });
}

const FOAM = { lit: ['#d8fff2', '#8fe0cf', '#5cc4ae'], dark: ['#2f8a7e', '#17545a', '#1f6a68'] };
const GOLD = { lit: ['#fff6d0', '#ffe08a', '#ffcf5e'], dark: ['#e2a03a', '#b9701f', '#d98f2c'] };
const RUBBLE = { lit: ['#e6d3a4', '#7c868a', '#d8c596'], dark: ['#8d6d45', '#343b3f', '#5b3a2c'] };

interface Lettering { readonly lit: string; readonly body: string; readonly deep: string; readonly rim: string; readonly edge: string }

/**
 * Lettering cut like a gem: a lit crown, a deep foot, and a jagged seam where each meets the body. The cut is a pattern
 * the letters are filled with. Clipping them to it would cost a mask on every frame.
 */
function Carved({ id, lines, size, y, lead, look }: { id: string; lines: readonly string[]; size: number; y: number; lead: number; look: Lettering }) {
  const [tooth, tall] = [size * 0.84, size * 1.6];
  const seam = (at: number, drop: number) => [[0, at - drop], [tooth / 2, at + drop], [tooth, at - drop]].map(([px, py]) => `${px!.toFixed(1)},${py!.toFixed(1)}`);
  return lines.map((text, i) => {
    const long = [...text].reduce((sum, c) => sum + (EM[c] ?? 0.78), 0) * size;
    const base = y + i * lead;
    const word = { x: 0, y: base, textAnchor: 'middle', textLength: long, lengthAdjust: 'spacingAndGlyphs', fontSize: size, fontWeight: 700, fontFamily: 'var(--font-display)' } as const;
    return (
      <g key={text}>
        <pattern id={`${id}-${i}`} patternUnits="userSpaceOnUse" x={-long / 2} y={base - size * 1.2} width={tooth} height={tall}>
          <rect width={tooth} height={tall} fill={look.body} />
          <polygon points={`${tooth},0 0,0 ${seam(size * 0.77, size * 0.07).join(' ')}`} fill={look.lit} style={{ strokeWidth: 0 }} />
          <polygon points={`${seam(size * 1.03, size * 0.06).join(' ')} ${tooth},${tall} 0,${tall}`} fill={look.deep} style={{ strokeWidth: 0 }} />
        </pattern>
        <text {...word} x={size * 0.05} y={base + size * 0.08} fill="#050203" stroke="#050203" strokeWidth={size * 0.24} opacity=".82">{text}</text>
        <text {...word} fill={look.rim} stroke={look.rim} strokeWidth={size * 0.17}>{text}</text>
        <text {...word} fill={look.edge} stroke={look.edge} strokeWidth={size * 0.1}>{text}</text>
        <text {...word} fill={`url(#${id}-${i})`}>{text}</text>
      </g>
    );
  });
}

function SubPlate({ text }: { text: string }) {
  const long = text.length * 18.5;
  const w = long / 2 + 46;
  return (
    <>
      <Facets of={[f('#d9b563', -w - 20, 0, -w, -27, w, -27, w + 20, 0, w, 27, -w, 27), f('#5e1020', -w - 13, 0, -w + 3, -22, w - 3, -22, w + 13, 0), f('#35070f', -w - 13, 0, w + 13, 0, w - 3, 22, -w + 3, 22)]} />
      <text y="10.500" textAnchor="middle" textLength={long} lengthAdjust="spacingAndGlyphs" fontSize="31" fontWeight="700" fontFamily="var(--font-display)" fill="#ffe9c4">{text}</text>
    </>
  );
}

/* -------------------------------------- Framing -------------------------------------- */

/** The picture's own units, with 0,0 in the middle. The short side of the screen is always 900. */
interface Frame { readonly w: number; readonly h: number; readonly tall: boolean }

function readFrame(): Frame {
  const k = 900 / Math.min(window.innerWidth, window.innerHeight);
  return { w: Math.round(window.innerWidth * k), h: Math.round(window.innerHeight * k), tall: window.innerHeight > window.innerWidth };
}

function useFrame(): Frame {
  const [frame, setFrame] = useState<Frame>(readFrame);
  useEffect(() => {
    const onSize = () => setFrame(readFrame());
    window.addEventListener('resize', onSize);
    return () => window.removeEventListener('resize', onSize);
  }, []);
  return frame;
}

/* --------------------------------------- Defeat --------------------------------------- */

/** When each feeler lands, when the land gives way, and when the throat opens under it. */
const HITS = [960, 1120, 1270] as const;
const BREAK = 1420;
const MAW = 2000;

const THROAT = [
  { k: 1, next: 0.84, inks: ['#9fe8d6', '#2f8a7e'] }, { k: 0.84, next: 0.68, inks: ['#1f6a68', '#124a4b'] }, { k: 0.68, next: 0.53, inks: ['#0e3b40', '#5e1224'] },
  { k: 0.53, next: 0.39, inks: ['#8d1a30', '#3a0a18'] }, { k: 0.39, next: 0.26, inks: ['#5a0f20', '#22060f'] }, { k: 0.26, next: 0, inks: ['#16040a', '#0a0206'] },
] as const;
const JAWS = [{ k: 0.95, n: 26, long: 0.25, rise: 62, inks: ['#fbf1d4', '#a98d64'] }, { k: 0.66, n: 19, long: 0.2, rise: 38, inks: ['#d9c9a2', '#7a6248'] }] as const;

/** The throat under the coast: rings of plates winding down, and teeth all round its lip. */
const Maw = memo(function Maw({ rx, squash }: { rx: number; squash: number }) {
  const rings = THROAT.map(({ k, next, inks }, i) => Array.from({ length: 20 }, (_, s): Facet => {
    const [a, b] = [s * 18 + i * 7, (s + 1) * 18 + i * 7];
    return { ink: mix(inks[s % 2]!, '#000000', chance(s, i) * 0.25), at: [at(rx * k, a), at(rx * k, b), at(rx * next, b + 13), at(rx * next, a + 13)] };
  }));
  const on = (r: number, deg: number): Point => { const [x, y] = at(rx * r, deg); return [x, y * squash]; };
  const depth = (deg: number) => Math.sin((deg * Math.PI) / 180);
  const teeth = JAWS.map(({ k, n, long, rise, inks }, row) => Array.from({ length: n }, (_, i) => ({ i, deg: (i * 360) / n + row * 8 })).sort((a, b) => depth(a.deg) - depth(b.deg)).flatMap(({ i, deg }): readonly Facet[] => {
    const span = 165.6 / n;
    const near = depth(deg);
    // The near teeth stand up out of the throat, and the far ones hang into it.
    const [tx, ty] = on(k - long * (0.8 + chance(i, row + 50) * 0.5), deg);
    const tip: Point = [tx, ty - (near > 0 ? rise : 20) * near];
    const [a, b, m] = [on(k, deg - span), on(k, deg + span), on(k * 0.985, deg + span * 0.15)];
    return [{ ink: inks[0], at: [a, m, tip] }, { ink: inks[1], at: [m, b, tip] }];
  }));
  return (
    <>
      <g transform={`scale(1 ${squash})`}>{rings.map((of, i) => <Move key={i} by="swirl" from={MAW} ms={1050} vars={{ '--turn': `${-50 - i * 34}deg` }}><Facets of={of} /></Move>)}</g>
      {teeth.map((of, i) => <Move key={i} by="bite" from={MAW + 130 + i * 90} ms={360}><Facets of={of} /></Move>)}
    </>
  );
});

/** The lighthouse beam, in the four lengths it will snap into. Each is drawn round its own middle. */
const BEAM = [
  { a: 0, b: 0.2, lit: '#fff8dc', dark: '#ffe08a', to: [-60, -90, -70] }, { a: 0.2, b: 0.42, lit: '#fff0b8', dark: '#ffcf5e', to: [40, 120, 96] },
  { a: 0.42, b: 0.66, lit: '#ffe598', dark: '#f2b646', to: [-30, -150, -128] }, { a: 0.66, b: 1, lit: '#ffd97a', dark: '#e2a03a', to: [90, 110, 74] },
] as const;

function Defeat({ frame: { w, h, tall }, subtitle }: { frame: Frame; subtitle: string | null }) {
  const fit = tall ? 1 : Math.min(1, w / 1440);
  const sea = tall ? -50 : 74;
  const top = tall ? 236 : 196;
  const giant = tall ? 0.94 : 0.83 * fit;
  const town = tall ? 0.8 : fit;
  const maw = tall ? { y: 570, rx: 425, squash: 0.62 } : { y: 330, rx: Math.min(660, w * 0.42), squash: 0.34 };
  const back = sky(w + 120, h + 120, [0, sea - 300], Math.max(w, h) * 0.56, ['#ffb25a', '#d8452f', '#8d1a2e', '#47101f', '#1c0f1a', '#0a1116', '#060c10'], 3);
  const coast = coastline(w, top, h / 2, Math.round(w / (tall ? 150 : 172)), tall ? 5 : 3);
  const places = PLACES.map((p) => { const x = p.x * w; return { ...p, x, y: coast.shoreAt(x) + 34 }; });
  const lamp: Point = [places[0]!.x, places[0]!.y - 157 * town];
  // The beam finds his face, and holds there until the tower goes.
  const [lookX, lookY] = [-lamp[0], sea - 250 * giant - lamp[1]];
  const gaze = Math.hypot(lookX, lookY);
  return (
    <>
      <Move by="in" ms={340}><Facets of={back} /></Move>
      <At x={0} y={sea - 300 * giant}><Move by="halo" from={60} ms={2900} vars={{ '--full': '.5' }}><Facets of={star(15, tall ? 900 : 760, 250, ['#ff8a3c', '#d8452f'], ['#7a1326', '#a12335'])} /></Move></At>
      {HITS.map((t, i) => <At key={t} x={[-0.34, 0.1, 0.36][i]! * w} y={-h / 2 + 90} s={tall ? 4.2 : 3.5}><Move by="bolt" from={t - 40} ms={300}><Facets of={BOLT} /></Move></At>)}
      <Move by="jolt" from={HITS[0]} ms={760}>
        <Move by="well" ms={520}><Facets of={swells(w + 200, sea - 8, sea + 160, 150, ['#17545a', '#0d363d', '#0a2a31', '#5cc4ae'], 2)} /></Move>
        <At x={0} y={sea} s={giant}>
          <Move by="loom" from={640} ms={2400}><Move by="rise" ms={760}><Move by="unfurl" from={180} ms={660}><Facets of={WINGS} /></Move><Facets of={SLEEPER} /></Move></Move>
          <At x={0} y={30}><Burst count={17} from={110} ms={900} reach={430} size={2.1} {...FOAM} lift={0.62} seed={4} /></At>
        </At>
        <Move by="well" from={60} ms={520}><Facets of={swells(w + 200, sea + 62, h / 2 + 40, 190, ['#1f6a68', '#0f4148', '#0a2c34', '#a9ecd9'], 6)} /></Move>
        <At x={0} y={maw.y}><Move by="swallow" from={2600} ms={430}><Move by="gape" from={MAW - 60} ms={430}><Maw rx={maw.rx} squash={maw.squash} /></Move></Move></At>
        <Move by="land" ms={420}>
          {coast.shards.map(({ key, c: [x, y], of }) => {
            const late = chance(key, 61) * 170 + Math.min(200, Math.abs(x) * 0.14);
            const [dx, dy] = [x, y - maw.y];
            const out = (130 + chance(key, 62) * 190) / (Math.hypot(dx, dy) || 1);
            const toss = 120 + chance(key, 63) * (tall ? 330 : 210);
            return (
              <At key={key} x={x} y={y}>
                <Move by="shatter" from={BREAK + late} ms={1560 - late} vars={{ '--x': `${(dx * out).toFixed(0)}px`, '--y': `${(dy * out * 0.5 - toss).toFixed(0)}px`, '--gx': `${(-dx * 0.94).toFixed(0)}px`, '--gy': `${(-dy).toFixed(0)}px`, '--turn': `${Math.round((chance(key, 64) - 0.5) * 420)}deg` }}><Facets of={of} /></Move>
              </At>
            );
          })}
        </Move>
        {places.map(({ of, name, x, y }, i) => (
          <At key={name} x={x} y={y} s={town}>
            <Move by="topple" from={HITS[i]! + 20} ms={560} vars={{ '--x': `${[-70, 30, 80][i]}px`, '--turn': `${[-64, 22, 58][i]}deg` }}><Move by="in" ms={300}><Facets of={of} /><NamePlate name={name} /></Move></Move>
          </At>
        ))}
        <At x={lamp[0]} y={lamp[1]}>
          <g transform={`rotate(${((Math.atan2(lookY, lookX) * 180) / Math.PI).toFixed(1)})`}>
            <Move by="sweep" from={160} ms={720}>
              {BEAM.map(({ a, b, lit, dark, to: [x, y, turn] }) => {
                const half = ((b - a) / 2) * gaze;
                const [p, q] = [5 + a * 46, 5 + b * 46];
                return <g key={a} transform={`translate(${(((a + b) / 2) * gaze).toFixed(1)} 0)`}><Move by="snap" from={HITS[0] + 10} ms={520} vars={{ '--x': `${x}px`, '--y': `${y}px`, '--turn': `${turn}deg`, '--full': '.86' }}><Facets of={[f(lit, -half, -p, half, -q, half, 0, -half, 0), f(dark, -half, 0, half, 0, half, q, -half, p)]} /></Move></g>;
              })}
            </Move>
          </g>
          <Burst count={15} from={HITS[0]} ms={820} reach={380} size={1.5} {...GOLD} lift={0} seed={9} />
        </At>
        {places.map(({ x, y }, i) => <At key={i} x={x} y={y}>{[0, 1, 2, 3, 4].map((k) => <Move key={k} by="crack" from={HITS[i]! + 30 + k * 22} ms={620}><Facets of={fault(210 + chance(k, i + 70) * 170, k * 72 + i * 23 + 10, i * 9 + k)} /></Move>)}</At>)}
        {places.map(({ x, y }, i) => {
          const { by, root: [rx, ry], of } = SLAMS[i]!;
          return (
            <At key={i} x={x} y={y} s={town}>
              <At x={rx} y={ry}><Move by="sink" from={MAW - 120 + i * 50} ms={400}><Move by={by} from={HITS[i]! - 520} ms={760}><g transform={`translate(${-rx} ${-ry})`}><Facets of={of} /></g></Move></Move></At>
              <At x={rx} y={ry + 16}><Burst count={6} from={HITS[i]! - 480} ms={640} reach={150} size={1.3} {...FOAM} lift={0.9} seed={i + 20} /></At>
              <Burst count={11} from={HITS[i]! + 10} ms={780} reach={290} size={1.5} {...RUBBLE} lift={0.5} seed={i + 30} />
            </At>
          );
        })}
      </Move>
      <At x={0} y={maw.y}><Move by="flash" from={2560} ms={470}><Facets of={star(17, 560, 250, ['#ff5f5a', '#c8313c', '#57e0c4'], ['#8d1426', '#1f8a80', '#5e0f1d'])} /></Move></At>
      <At x={0} y={tall ? 150 : 96} s={fit}>
        <Move by="title" from={MAW - 10} ms={430}>
          <Carved id="cn-fall" lines={tall ? ['THE COAST', 'FALLS'] : ['THE COAST FALLS']} size={tall ? 136 : 128} y={tall ? -10 : 32} lead={140} look={{ lit: '#fff1de', body: '#ff9a62', deep: '#d23a3c', rim: '#d9b563', edge: '#2a060c' }} />
          {subtitle && <g transform={`translate(0 ${tall ? 196 : 92})`}><SubPlate text={subtitle} /></g>}
        </Move>
      </At>
    </>
  );
}

/* --------------------------------------- Victory --------------------------------------- */

/** A Gate shut and glowing: brass, emerald, and the star that holds it. */
const SEALED: readonly Facet[] = [...ring(12, 58, 46, ['#ffe08a', '#d0a850', '#fff3c9', '#a37e38']), ...ring(12, 46, 0, ['#1f6a55', '#2c8c6e', '#17563f', '#247a5f']), ...star(5, 40, 17, ['#d9fff0', '#a5f5d2'], ['#54c8a0', '#2f9d84'])];
const ELDER: readonly Facet[] = [
  ...ring(20, 236, 214, ['#54c8a0', '#a5f5d2', '#2c8c6e', '#7fe0b4']), ...star(5, 262, 106, ['#f1fff8', '#b9f9de', '#d9fff0'], ['#2f9d84', '#1f7a66', '#2c8c6e']),
  ...star(5, 124, 52, ['#fffbe6', '#ffe9a8'], ['#e2b04a', '#b8852c'], 90), ...ring(9, 34, 0, ['#ffffff', '#fff3c9', '#ffe9ad']),
];
/** One Gate's beam in five long plates, from jade at its edge through white to gold. Each is given as a share of the beam's width. */
const SHAFT = [['#1f8a6c', -1.5, -0.8], ['#7fe8bd', -0.8, -0.2], ['#fffbe0', -0.2, 0.3], ['#ffe08a', 0.3, 0.9], ['#c98f2c', 0.9, 1.5]] as const;

function Victory({ frame: { w, h, tall } }: { frame: Frame }) {
  const fit = tall ? 1 : Math.min(1, w / 1440);
  const sea = tall ? 60 : 74;
  const top = tall ? 330 : 214;
  const apex = tall ? { y: -400, s: 1.22 } : { y: -196, s: 0.92 * fit };
  const reach = Math.max(w, h) * 0.6;
  const coast = coastline(w, top, h / 2, Math.round(w / (tall ? 150 : 172)), tall ? 4 : 3);
  const gates = [-0.4, -0.145, 0.145, 0.4].map((k, i) => { const x = k * w; return { x, y: coast.shoreAt(x) + (tall ? 120 : 70) + (i === 0 || i === 3 ? 0 : tall ? 60 : 24) }; });
  return (
    <>
      <Move by="in" ms={300}><Facets of={sky(w + 120, h + 120, [0, sea - 300], reach, ['#3a2a4c', '#221c38', '#131628', '#0b121c', '#070c12'], 3)} /></Move>
      <Move by="in" from={560} ms={520}><Facets of={sky(w + 120, h + 120, [0, apex.y], reach, ['#fffbe0', '#ffe6a0', '#f7c26a', '#9fd6a6', '#3f9f8c', '#1c6a68', '#10474f'], 5)} /></Move>
      <At x={0} y={apex.y}><Move by="halo" from={500} ms={1900} vars={{ '--full': '.62' }}><Facets of={star(18, tall ? 980 : 900, 300, ['#fff6cf', '#ffe08a', '#c9ffe6'], ['#f0b84a', '#7fe0b4', '#ffd066'])} /></Move></At>
      <Move by="well" ms={420}><Facets of={swells(w + 200, sea - 8, sea + 160, 150, ['#2f9488', '#1b6a68', '#12484c', '#d8fff2'], 2)} /></Move>
      <At x={0} y={sea} s={tall ? 0.94 : fit}>
        <Move by="vanish" from={800} ms={90}><Move by="in" ms={240}><Facets of={SHADOW} /><Facets of={EYES} /></Move></Move>
        {PIECES.map(({ x, y, of }, i) => {
          const out = (120 + chance(i, 81) * 240) / (Math.hypot(x, y + 250) || 1);
          return <At key={i} x={x} y={y}><Move by="founder" from={800 + chance(i, 82) * 110} ms={1050} vars={{ '--x': `${(x * out).toFixed(0)}px`, '--y': `${((y + 250) * out - 60).toFixed(0)}px`, '--gy': `${(260 - y * 0.8).toFixed(0)}px`, '--turn': `${i % 2 ? 150 : -190}deg` }}><Facets of={of} /></Move></At>;
        })}
      </At>
      <Move by="well" from={40} ms={420}><Facets of={swells(w + 200, sea + 62, h / 2 + 40, 190, ['#3aa695', '#1f7a72', '#135256', '#eafff8'], 6)} /></Move>
      <At x={0} y={sea + 40}><Burst count={13} from={1060} ms={900} reach={380} size={1.9} {...FOAM} lift={0.7} seed={14} /></At>
      <Move by="land" ms={380}>{coast.shards.map(({ key, c: [x, y], of }) => <At key={key} x={x} y={y}><Facets of={of} /></At>)}</Move>
      {gates.map(({ x, y }, i) => {
        const [dx, dy] = [-x, apex.y - y];
        const long = Math.hypot(dx, dy);
        return (
          <At key={i} x={x} y={y}>
            <g transform={`rotate(${((Math.atan2(dy, dx) * 180) / Math.PI).toFixed(2)})`}><Move by="ray" from={170 + i * 60} ms={430}><Facets of={SHAFT.map(([ink, a, b]) => f(ink, 0, a * 26, long, a * 12, long, b * 12, 0, b * 26))} /></Move></g>
            <Move by="bloom" from={60 + i * 60} ms={380}><Facets of={SEALED} /></Move>
          </At>
        );
      })}
      <At x={0} y={apex.y} s={apex.s}>
        {[0, 1].map((k) => <Move key={k} by="wave" from={720 + k * 170} ms={820}><Facets of={ring(18, 300, 272, k ? ['#ffe08a', '#fff3c9'] : ['#a5f5d2', '#54c8a0'])} /></Move>)}
        <Move by="bloom" from={470} ms={460}><Move by="loom" from={900} ms={1500}><Facets of={ELDER} /></Move></Move>
        <Burst count={16} from={800} ms={900} reach={520} size={1.5} lit={['#fffbe6', '#c9ffe6', '#ffe9a8']} dark={['#e2b04a', '#54c8a0', '#d0a850']} lift={0} seed={17} />
      </At>
      <At x={0} y={tall ? 96 : 130} s={fit}>
        <Move by="title" from={1130} ms={430}>
          <Carved id="cn-hold" lines={tall ? ['THE FOUR', 'THRESHOLDS', 'HOLD!'] : ['THE FOUR THRESHOLDS', 'HOLD!']} size={tall ? 110 : 94} y={0} lead={tall ? 118 : 106} look={{ lit: '#fffdf0', body: '#ffe08a', deep: '#e09a34', rim: '#54c8a0', edge: '#062a20' }} />
        </Move>
      </At>
    </>
  );
}

/* ---------------------------------------- Reel ---------------------------------------- */

export interface EndGameCinemaProps {
  readonly kind: CinemaKind;
  /** How the run was lost, lettered under the title. */
  readonly subtitle: string | null;
  readonly frozen: boolean;
  /** Where to hold a frozen picture. Null is its fullest moment. */
  readonly atMs: number | null;
  /** The picture is nearly over, and the epilogue may be laid beneath it. */
  readonly onSettle: () => void;
  readonly onFinish: () => void;
}

/** Plays once over the live table. Any tap, Escape or Space ends it at once. */
export function EndGameCinema({ kind, subtitle, frozen, atMs, onSettle, onFinish }: EndGameCinemaProps) {
  const frame = useFrame();
  const { ms, peak, title } = REEL[kind];
  const tell = useRef({ onSettle, onFinish });
  tell.current = { onSettle, onFinish };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' && e.key !== ' ' && e.key !== 'Enter') return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (!e.repeat) tell.current.onFinish();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);
  useEffect(() => {
    if (frozen) return;
    const timers = [setTimeout(() => tell.current.onSettle(), ms - LAY_MS), setTimeout(() => tell.current.onFinish(), ms)];
    return () => timers.forEach(clearTimeout);
  }, [frozen, ms]);
  // Built once. Nothing the table does beneath it can make the picture draw itself again.
  const scene = useMemo(() => (kind === 'defeat' ? <Defeat frame={frame} subtitle={subtitle} /> : <Victory frame={frame} />), [kind, frame, subtitle]);
  return (
    <div
      role="dialog" aria-modal="true" aria-label={subtitle ? `${title}. ${subtitle}` : title} data-cinema={kind} data-cinema-frozen={frozen || undefined} onClick={onFinish}
      className="absolute inset-0 z-[84] cursor-pointer overflow-hidden" style={{ '--at': frozen ? `${atMs ?? peak}ms` : '0ms', contain: 'strict' } as Vars}
    >
      <div className="cine cn-out absolute inset-0" style={{ '--d': `${ms - FADE_MS}ms`, '--l': `${FADE_MS}ms` } as Vars}>
        <svg viewBox={`${-frame.w / 2} ${-frame.h / 2} ${frame.w} ${frame.h}`} preserveAspectRatio="xMidYMid slice" aria-hidden className="block h-full w-full">{scene}</svg>
      </div>
      <button type="button" data-cinema-skip onClick={(e) => { e.stopPropagation(); onFinish(); }} className="absolute right-4 top-4 flex h-11 items-center gap-2 rounded-full pl-5 pr-4 font-display text-[15px] font-bold text-[#ffe9b8] hover:brightness-125 phone:right-[max(12px,env(safe-area-inset-right))] phone:top-[max(12px,env(safe-area-inset-top))]" style={{ background: 'rgb(16 11 7 / .88)', boxShadow: 'inset 0 0 0 2px #d9b563, 0 4px 14px rgb(0 0 0 / .6)' }}>Skip<FastForward size={17} /></button>
    </div>
  );
}
