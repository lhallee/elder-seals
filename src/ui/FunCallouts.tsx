/**
 * Low-poly combat slashes on the chart, and the faceted stamp that calls them out.
 *
 * Every burst is flat polygons moved by transform and opacity alone. Each one takes itself off the page when it is
 * done, so an idle table carries nothing of it, and none of it can take a click or move the map.
 */
import { memo, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type ReactNode } from 'react';
import { LOCATIONS } from '../engine/catalog';
import type { LocationId, ResolutionEvent } from '../engine/types';

/* ------------------------------------ The switch ------------------------------------ */

export const FUN_CALLOUTS_KEY = 'elder_seals.fun_callouts.v1';

/** What the player chose, null if they never have, and undefined until it is first looked up. */
let chosen: boolean | null | undefined;
const listeners = new Set<() => void>();

function stored(): boolean | null {
  try {
    const raw = window.localStorage.getItem(FUN_CALLOUTS_KEY);
    return raw === null ? null : !/^(false|off|0)$/i.test(raw);
  } catch {
    return null;
  }
}

/** On unless the player says otherwise. A wish for less motion counts only until they do. */
export function funCalloutsOn(): boolean {
  if (chosen === undefined) chosen = stored();
  return chosen ?? !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

export function setFunCallouts(on: boolean): void {
  chosen = on;
  try { window.localStorage.setItem(FUN_CALLOUTS_KEY, String(on)); } catch { /* Private browsing or a full disk. The choice still holds until the tab closes. */ }
  for (const tell of listeners) tell();
}

const subscribe = (tell: () => void) => { listeners.add(tell); return () => { listeners.delete(tell); }; };

export const useFunCallouts = (): boolean => useSyncExternalStore(subscribe, funCalloutsOn, () => false);

/* ---------------------------------- What earns a burst ---------------------------------- */

export const CALLOUT_IDS = ['cultist', 'clean_sweep', 'shoggoth_down', 'move_shoggoth', 'old_one', 'cthulhu', 'sealed_it', 'losing_it', 'dread_rising', 'not_today', 'steady'] as const;
export type FunCalloutId = (typeof CALLOUT_IDS)[number];

export interface FunCalloutBurst {
  readonly id: FunCalloutId;
  /** Lettered on the stamp. A lone Cultist gets the slash and no banner. */
  readonly stamp: string | null;
  readonly durationMs: number;
  /** Places struck on the chart, first one first. */
  readonly locations: readonly LocationId[];
  /** From and to, for the lantern's beam. */
  readonly route: readonly [LocationId, LocationId] | null;
}

/** Stamp, length, and the moment the burst is at its fullest, which is where a frozen preview holds it. */
const SCORE: Readonly<Record<FunCalloutId, { readonly stamp: string | null; readonly ms: number; readonly peak: number }>> = {
  cultist: { stamp: null, ms: 600, peak: 235 },
  clean_sweep: { stamp: 'CLEAN SWEEP!', ms: 1200, peak: 470 },
  shoggoth_down: { stamp: 'SHOGGOTH DOWN!', ms: 1500, peak: 640 },
  move_shoggoth: { stamp: 'MOVE THAT SHOGGOTH!', ms: 1550, peak: 760 },
  old_one: { stamp: 'OH @#$%!', ms: 1650, peak: 740 },
  cthulhu: { stamp: 'OH @#$% — CTHULHU!', ms: 1750, peak: 840 },
  sealed_it: { stamp: 'SEALED IT!', ms: 1500, peak: 640 },
  losing_it: { stamp: 'LOSING IT!', ms: 1450, peak: 430 },
  dread_rising: { stamp: 'HERE COMES TROUBLE!', ms: 1500, peak: 640 },
  not_today: { stamp: 'NOT TODAY!', ms: 1350, peak: 560 },
  steady: { stamp: 'NERVES OF STEEL!', ms: 1100, peak: 440 },
};

const burst = (id: FunCalloutId, locations: readonly LocationId[], route: FunCalloutBurst['route'] = null): FunCalloutBurst => ({ id, stamp: SCORE[id].stamp, durationMs: SCORE[id].ms, locations, route });

/** The Lighthouse Keeper's own move, and never one the Summoning or a tie-break made. */
const keeperMoved = (e: ResolutionEvent): boolean => e.actorId === 'esotericist'
  && (e.title.startsWith('Shoggoth Shifted') || Boolean(e.affectedInvestigators?.includes('esotericist')) || e.before?.turnPhase === 'actions');

/** Reads one event. It keeps nothing between calls, so the same event always earns the same burst. */
export function classifyCallout(e: ResolutionEvent): FunCalloutBurst | null {
  const here = e.affectedLocations.slice(0, 1);
  switch (e.kind) {
    case 'cultist_defeated': {
      const removed = Math.max(1, (e.after?.cultistSupply ?? 0) - (e.before?.cultistSupply ?? 0));
      // One sweep of the Beacon Lamp can clear several places at once.
      return removed === 1 ? burst('cultist', here) : burst('clean_sweep', e.affectedLocations.slice(0, 4));
    }
    case 'shoggoth_defeated': return burst('shoggoth_down', here);
    case 'shoggoth_moved': {
      if (!keeperMoved(e)) return null;
      const [from, to] = e.affectedRoute ?? e.affectedLocations;
      return from && to ? burst('move_shoggoth', [to], [from, to]) : null;
    }
    // Azathoth's toll on the supply follows as a second event of this kind, marked as a warning.
    case 'old_one_awakened': return e.severity === 'danger' ? burst(e.affectedOldOne === 'cthulhu' ? 'cthulhu' : 'old_one', here) : null;
    case 'gate_sealed': return burst('sealed_it', here);
    case 'investigator_insane': return burst('losing_it', here);
    case 'dread_rising_triggered': return burst('dread_rising', here);
    case 'summoning_step_skipped': return burst('not_today', here);
    case 'sanity_die_rolled': return e.sanityDieRoll === 'blank' ? burst('steady', here) : null;
    default: return null;
  }
}

/** A burst asked for by name, for looking over. It falls mid-chart, clear of the stamp above it. */
export const sampleBurst = (id: FunCalloutId): FunCalloutBurst => burst(id, ['acadia_pines'], id === 'move_shoggoth' ? ['tidal_wharves', 'acadia_pines'] : null);

/* ------------------------------------ Playing one ------------------------------------ */

export interface CalloutFeed {
  /** The event now on the stage. */
  readonly event: ResolutionEvent | null;
  readonly preview: { readonly burst: FunCalloutBurst; readonly frozen: boolean } | null;
}

interface Playing { readonly burst: FunCalloutBurst; readonly frozen: boolean; readonly take: number }

/** The burst on show, if any. Whatever was already on the stage when the table opened is history, and stays quiet. */
function usePlaying({ event, preview }: CalloutFeed): Playing | null {
  const on = useFunCallouts();
  const [playing, setPlaying] = useState<Playing | null>(null);
  const seq = event?.seq ?? null;
  const heard = useRef(seq);
  const take = useRef(0);
  useEffect(() => {
    if (seq === heard.current) return;
    heard.current = seq;
    const next = event && on ? classifyCallout(event) : null;
    if (next) setPlaying({ burst: next, frozen: false, take: (take.current += 1) });
  }, [seq]);
  useEffect(() => {
    if (!preview) return;
    // A moment's wait lets the board and its lettering arrive first.
    const timer = setTimeout(() => setPlaying({ ...preview, take: (take.current += 1) }), preview.frozen ? 0 : 500);
    return () => clearTimeout(timer);
  }, [preview]);
  useEffect(() => {
    if (!playing || playing.frozen) return;
    const timer = setTimeout(() => setPlaying(null), playing.burst.durationMs + 50);
    return () => clearTimeout(timer);
  }, [playing]);
  useEffect(() => { if (!on) setPlaying(null); }, [on]);
  return on ? playing : null;
}

export type Vars = CSSProperties & Readonly<Record<`--${string}`, string>>;

const clock = ({ burst: b, frozen }: Playing): Vars => ({ '--t': `${b.durationMs}ms`, '--peak': frozen ? `${SCORE[b.id].peak}ms` : '0ms' });
const after = (ms: number): Vars => ({ '--d': `${ms}ms` });

/* -------------------------------------- Facets -------------------------------------- */

export type Point = readonly [number, number];
export interface Facet { readonly at: readonly Point[]; readonly ink: string }

export const at = (r: number, deg: number): Point => [r * Math.cos((deg * Math.PI) / 180), r * Math.sin((deg * Math.PI) / 180)];
const path = (points: readonly Point[]) => points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
/** `f('#fff', 0, 0, 10, 0, 5, 8)` is one facet, its corners given in pairs. */
export const f = (ink: string, ...xy: readonly number[]): Facet => ({ ink, at: Array.from({ length: xy.length / 2 }, (_, i) => [xy[2 * i]!, xy[2 * i + 1]!] as const) });
export const mirrored = (facets: readonly Facet[], inks: Readonly<Record<string, string>>): readonly Facet[] => facets.map((x) => ({ ink: inks[x.ink] ?? x.ink, at: x.at.map(([px, py]) => [-px, py] as const) }));

/** Facets share their edges, so each is stroked in its own ink to close the hairline between them. */
export const Facets = memo(function Facets({ of }: { of: readonly Facet[] }) {
  return <>{of.map((x, i) => <polygon key={i} points={path(x.at)} fill={x.ink} stroke={x.ink} strokeWidth=".7" strokeLinejoin="round" />)}</>;
});

/** A star cut like a gem: each point has a lit side and a dark one. */
export function star(points: number, far: number, near: number, lit: readonly string[], dark: readonly string[], turn = -90): readonly Facet[] {
  return Array.from({ length: points }, (_, i) => {
    const [tip, a, b] = [at(far * (i % 2 ? 0.86 : 1), turn + (i * 360) / points), at(near, turn + ((i - 0.5) * 360) / points), at(near, turn + ((i + 0.5) * 360) / points)];
    return [{ ink: lit[i % lit.length]!, at: [[0, 0], a, tip] as const }, { ink: dark[i % dark.length]!, at: [[0, 0], tip, b] as const }];
  }).flat();
}

/** A band of flat plates round a centre. */
export function ring(sides: number, outer: number, inner: number, inks: readonly string[]): readonly Facet[] {
  return Array.from({ length: sides }, (_, i) => {
    const [a, b] = [-90 + (i * 360) / sides, -90 + ((i + 1) * 360) / sides];
    return { ink: inks[i % inks.length]!, at: [at(outer, a), at(outer, b), at(inner, b), at(inner, a)] };
  });
}

/** One stroke of a blade: gilt along the top, crimson beneath, and a white-hot edge. */
const BLADE: readonly Facet[] = [
  f('#5e0f1d', -106, 8, -50, 12, -18, 23), f('#a12335', -50, 12, 6, 8, 44, 21, -18, 23), f('#d8452f', 6, 8, 62, 6, 112, 3, 44, 21),
  f('#f0b84a', -106, 8, -44, -8, -50, 12), f('#ffe39a', -44, -8, 18, -15, 6, 8), f('#f7b64a', -44, -8, 6, 8, -50, 12),
  f('#fff3c9', 18, -15, 72, -11, 62, 6), f('#ffd066', 18, -15, 62, 6, 6, 8), f('#f08a3c', 72, -11, 112, 3, 62, 6), f('#fffdf0', -72, 3, 20, -5, 92, 1, 20, 1),
];

/** A thrown harpoon: a brass-lit shaft behind a barbed steel head. */
const HARPOON: readonly Facet[] = [
  f('#3b2412', -124, 4, -30, 5, 20, 10, -40, 11), f('#6b5122', -30, 5, 78, 4, 20, 10), f('#fff3c9', -124, 4, -20, -6, 78, -4), f('#d0a850', -124, 4, 78, -4, 78, 4, -30, 5),
  f('#a12335', 76, -6, 90, -6, 90, 6, 76, 6), f('#f6fbf8', 84, -23, 142, 0, 98, 0), f('#9fb6b4', 84, 23, 142, 0, 98, 0), f('#3f5557', 84, -23, 98, 0, 84, 23, 91, 0),
];

const CRYSTAL: readonly Facet[] = [
  f('#eafff8', 0, -54, 38, -23, 15, -8), f('#9ff0d4', 0, -54, 15, -8, -6, -18), f('#57c9a8', 0, -54, -6, -18, -36, -21), f('#2f9d84', -36, -21, -6, -18, -15, 12),
  f('#1a6f62', -36, -21, -15, 12, -35, 27), f('#0f4a45', -35, 27, -15, 12, 0, 54), f('#1f7f70', -15, 12, 9, 18, 0, 54), f('#2f9d84', 9, 18, 34, 25, 0, 54),
  f('#57c9a8', 15, -8, 34, 25, 9, 18), f('#8fe8cc', 38, -23, 34, 25, 15, -8), f('#c9ffec', -6, -18, 15, -8, 9, 18), f('#46b898', -6, -18, 9, 18, -15, 12),
];

/** A tall prism with a jagged crack from top to foot, so its two halves come apart. */
const PRISM: readonly Facet[] = [
  f('#f0dcff', 0, -62, -28, -33, -5, -27), f('#b98af0', -28, -33, -5, -27, 7, 2), f('#7c48c4', -28, -33, 7, 2, -28, 33), f('#9b5de5', -28, 33, 7, 2, -7, 30), f('#4b1f86', -28, 33, -7, 30, 0, 62),
  f('#cda6ff', 0, -62, 28, -33, -5, -27), f('#8d54d6', 28, -33, -5, -27, 7, 2), f('#5c2c9c', 28, -33, 7, 2, 28, 33), f('#7a3a8e', 28, 33, 7, 2, -7, 30), f('#33125f', 28, 33, -7, 30, 0, 62),
];

const ELDER_STAR: readonly Facet[] = [...star(5, 66, 27, ['#d9fff0', '#a5f5d2'], ['#2c8c6e', '#1f6a55']), ...star(5, 30, 13, ['#fff3c9', '#ffe08a'], ['#d0a850', '#a37e38'], 90)];

const STORM: readonly Facet[] = [
  // Heads of cloud, lit from above.
  f('#a82438', -92, -98, -64, -124, -50, -96), f('#7a1a2c', -64, -124, -42, -113, -50, -96), f('#5e0f1d', -42, -113, -16, -98, -50, -96), f('#d8485a', -42, -113, -14, -138, -16, -98), f('#b02a3e', -14, -138, 14, -119, -16, -98),
  f('#7a1a2c', 14, -119, 20, -96, -16, -98), f('#c43a4c', 14, -119, 46, -133, 20, -96), f('#94202f', 46, -133, 54, -96, 20, -96), f('#a82438', 46, -133, 68, -112, 54, -96), f('#6a1424', 68, -112, 96, -94, 54, -96),
  // Its torn underside.
  f('#520d1b', -92, -98, -50, -96, -62, -66), f('#33070f', -50, -96, -44, -80, -62, -66), f('#631222', -50, -96, -16, -98, -30, -52, -44, -80), f('#33070f', -16, -98, -8, -74, -30, -52),
  f('#520d1b', -16, -98, 20, -96, 6, -48, -8, -74), f('#2a060c', 20, -96, 24, -72, 6, -48), f('#5a101f', 20, -96, 54, -96, 46, -54, 24, -72), f('#2a060c', 54, -96, 58, -78, 46, -54), f('#420a15', 54, -96, 96, -94, 58, -78),
];
export const BOLT: readonly Facet[] = [
  f('#fff3c9', -8, -72, 12, -72, -4, -30, -20, -22), f('#ffb35c', 12, -72, 28, -72, 10, -38, -4, -30), f('#ffe08a', -4, -30, 28, -40, 8, -8, 2, -20), f('#e8622f', 28, -40, -3, 16, 8, -8), f('#ffd066', 2, -20, 8, -8, -3, 16),
];

const DIAMOND: readonly Facet[] = [
  f('#fffdf0', -24, -30, 0, -30, -14, -10), f('#ffe9ad', 0, -30, 24, -30, 14, -10), f('#f6d27a', 0, -30, 14, -10, -14, -10), f('#ffe08a', -24, -30, -14, -10, -42, -10), f('#c9a355', 24, -30, 42, -10, 14, -10),
  f('#e2c176', -42, -10, -14, -10, 0, 44), f('#fff3c9', -14, -10, 14, -10, 0, 44), f('#8d6d30', 14, -10, 42, -10, 0, 44),
];
const GLINT: readonly Facet[] = [...star(4, 74, 11, ['#ffffff'], ['#fff3c9']), ...star(4, 30, 8, ['#ffffff'], ['#ffffff'], -45)];

const SHIELD: readonly Facet[] = [
  f('#d9b563', -96, -92, 0, -116, 96, -92, 102, 2, 62, 78, 0, 126, -62, 78, -102, 2),
  f('#c9ffe6', -84, -82, 0, -103, 0, -44), f('#7fe0b4', -84, -82, 0, -44, -44, 4), f('#45b58a', -84, -82, -44, 4, -90, 2), f('#2c8c6e', -90, 2, -44, 4, -54, 70), f('#1f6a55', -44, 4, 0, 48, 0, 111, -54, 70),
  f('#6fd3a8', 84, -82, 0, -103, 0, -44), f('#3a9f7b', 84, -82, 0, -44, 44, 4), f('#257a5f', 84, -82, 44, 4, 90, 2), f('#17563f', 90, 2, 44, 4, 54, 70), f('#0f3f2f', 44, 4, 0, 48, 0, 111, 54, 70),
  f('#a5f5d2', 0, -44, -44, 4, 0, 48), f('#54c8a0', 0, -44, 44, 4, 0, 48),
];

const EYE_RIM: readonly Facet[] = [
  f('#5a5260', -168, 0, -92, -62, -84, -30), f('#8b8192', -92, -62, 0, -86, 0, -52, -84, -30), f('#6b6273', 0, -86, 92, -62, 84, -30, 0, -52), f('#3a3342', 92, -62, 168, 0, 84, -30),
  f('#1a1520', -168, 0, -84, 30, -92, 60), f('#2a2331', -92, 60, -84, 30, 0, 50, 0, 84), f('#1f1926', 0, 84, 0, 50, 84, 30, 92, 60), f('#120e17', 92, 60, 84, 30, 168, 0),
  f('#f0a08c', -168, 0, -84, -30, -60, 0), f('#c43a44', -168, 0, -60, 0, -84, 30), f('#ffc9a8', -84, -30, 0, -52, -46, -4), f('#e8735f', -84, -30, -46, -4, -60, 0), f('#a12335', -84, 30, -60, 0, -46, 4, 0, 50),
  f('#c43a44', 168, 0, 84, -30, 60, 0), f('#7a1326', 168, 0, 60, 0, 84, 30), f('#e8735f', 84, -30, 0, -52, 46, -4), f('#a12335', 84, -30, 46, -4, 60, 0), f('#5e0f1d', 84, 30, 60, 0, 46, 4, 0, 50),
];
const IRIS: readonly Facet[] = [...star(10, 54, 46, ['#ffb35c', '#ff8a3c'], ['#d8452f', '#b02a3e']), f('#1a0408', 0, -50, 12, 0, 0, 50, -12, 0), f('#4b0a18', 0, -50, 0, 50, -12, 0), f('#fff6d8', -30, -24, -16, -30, -20, -14)];

const SLEEPER_HALF: readonly Facet[] = [
  // Wing.
  f('w1', -112, -18, -196, -206, -172, -92), f('w2', -196, -206, -232, -70, -172, -92), f('w3', -112, -18, -172, -92, -232, -70), f('w4', -112, -18, -232, -70, -222, 44), f('w5', -112, -18, -222, 44, -166, 66),
  // Shoulder and chest.
  f('b1', -56, -58, -142, -24, -96, 44), f('b2', -142, -24, -186, 76, -96, 44), f('b3', -186, 76, -158, 196, -96, 44), f('b2', -96, 44, -158, 196, -52, 206), f('b3', -96, 44, -52, 206, 0, 60), f('b4', -56, -58, -96, 44, 0, 60, 0, -40), f('b4', -52, 206, 0, 60, 0, 214),
  // Skull.
  f('h1', 0, -206, -40, -196, 0, -146), f('h2', -40, -196, -76, -156, -32, -142), f('h1', -40, -196, -32, -142, 0, -146), f('h3', -76, -156, -88, -102, -58, -120), f('h2', -76, -156, -58, -120, -32, -142), f('h3', -32, -142, -58, -120, -14, -100),
  f('h2', 0, -146, -32, -142, -14, -100, 0, -94), f('h4', -88, -102, -58, -120, -62, -84, -70, -58), f('h5', -58, -120, -14, -100, -18, -70, -62, -84), f('h3', -62, -84, -18, -70, -36, -40, -70, -58), f('h4', -14, -100, 0, -94, 0, -50, -18, -70), f('h3', -18, -70, 0, -50, 0, -32, -36, -40),
  // The eye, lit from within.
  f('#ffb03a', -56, -110, -18, -92, -26, -78, -50, -90), f('#fff3c9', -46, -102, -26, -92, -32, -85),
  // Beard of feelers.
  f('t1', -70, -58, -46, -46, -78, -4, -96, -18), f('t2', -96, -18, -78, -4, -72, 42, -90, 36), f('t3', -90, 36, -72, 42, -106, 82),
  f('t2', -46, -46, -22, -38, -38, 12, -58, 4), f('t1', -58, 4, -38, 12, -46, 64, -62, 56), f('t3', -62, 56, -46, 64, -42, 108),
  f('t1', -22, -40, 0, -36, -5, 22, -21, 16), f('t2', -21, 16, -5, 22, -13, 78, -25, 72), f('t3', -25, 72, -13, 78, -2, 124),
];
const SEA_LIT: Readonly<Record<string, string>> = { w1: '#2f8f86', w2: '#1f6a68', w3: '#17504f', w4: '#123f42', w5: '#0d3034', b1: '#2a7d74', b2: '#1a5a57', b3: '#124444', b4: '#0c3034', h1: '#a8f0dc', h2: '#62c9b2', h3: '#37968a', h4: '#1f6a68', h5: '#082226', t1: '#57bda6', t2: '#2f8a7e', t3: '#1d615d' };
const SEA_DARK: Readonly<Record<string, string>> = { w1: '#1f6a68', w2: '#164c4e', w3: '#103b3f', w4: '#0c2e33', w5: '#092429', b1: '#1a5a57', b2: '#124444', b3: '#0d3336', b4: '#08262a', h1: '#6fd0ba', h2: '#3c9c8e', h3: '#226e69', h4: '#144c4d', h5: '#05191d', t1: '#358f82', t2: '#1f6763', t3: '#134848' };
const SLEEPER: readonly Facet[] = [...SLEEPER_HALF.map((x) => ({ ...x, ink: SEA_LIT[x.ink] ?? x.ink })), ...mirrored(SLEEPER_HALF, SEA_DARK)];
/** The gulf he stands in, which also hides where he ends. */
const SWELL: readonly Facet[] = [
  f('#0c3a42', -236, 236, -236, 196, -176, 158, -120, 200, -60, 236), f('#1f6a68', -236, 196, -176, 158, -184, 206), f('#8fe0cf', -196, 172, -176, 158, -156, 172),
  f('#0f4a50', -130, 236, -104, 188, -54, 168, 0, 204, 30, 236), f('#2f8a7e', -104, 188, -54, 168, -66, 206), f('#b6f2e0', -74, 176, -54, 168, -34, 182),
  f('#0c3a42', 0, 236, 22, 196, 74, 164, 126, 202, 150, 236), f('#1f6a68', 22, 196, 74, 164, 60, 208), f('#8fe0cf', 54, 176, 74, 164, 94, 178),
  f('#0a3038', 110, 236, 136, 190, 184, 166, 236, 200, 236, 236), f('#17545a', 136, 190, 184, 166, 176, 206), f('#8fe0cf', 166, 175, 184, 166, 202, 178),
];

const LANTERN: readonly Facet[] = [
  f('#785c26', -20, 26, 20, 26, 26, 40, -26, 40), f('#fff6d8', -16, -18, 0, -18, -6, 26, -18, 26), f('#ffd45e', 0, -18, 16, -18, 18, 26, -6, 26), f('#e2a03a', 10, -18, 16, -18, 18, 26, 12, 26),
  f('#f3dda0', -24, -18, 0, -44, 0, -18), f('#b89347', 24, -18, 0, -44, 0, -18), f('#46351a', -20, 24, 20, 24, 20, 28, -20, 28),
];

/** Crossed blades, drawn small enough for a badge. */
const CROSSED: readonly Facet[] = [45, 135].flatMap((deg) => BLADE.map((x) => ({ ink: x.ink, at: x.at.map(([px, py]): Point => { const [c, s] = at(1, deg); return [px * c - py * s, px * s + py * c]; }) })));

/* ------------------------------------- Moving parts ------------------------------------- */

const Part = ({ move, style, children }: { move: string; style?: Vars; children: ReactNode }) => <g className={`fx fx-${move}`} style={style}>{children}</g>;

/** Splinters thrown out from a centre, each with a lit face and a dark one. */
function Splinters({ count, lit, dark, reach, delay = 0, move = 'shard', size = 1, turn = 0 }: { count: number; lit: readonly string[]; dark: readonly string[]; reach: number; delay?: number; move?: string; size?: number; turn?: number }) {
  return (
    <>
      {Array.from({ length: count }, (_, i) => {
        const s = (10 + ((i * 5) % 8)) * size;
        return (
          <g key={i} transform={`rotate(${(turn + (i * 360) / count + ((i * 47) % 23) - 11).toFixed(1)})`}>
            <Part move={move} style={{ '--r': `${Math.round(reach * (0.74 + ((i * 37) % 10) / 26))}px`, '--turn': `${i % 2 ? 210 : -260}deg`, '--d': `${delay + (i % 3) * 26}ms` }}>
              <Facets of={[f(lit[i % lit.length]!, 0, -s, s * 0.6, s * 0.3, 0, s * 0.7), f(dark[i % dark.length]!, 0, -s, -s * 0.62, s * 0.16, 0, s * 0.7)]} />
            </Part>
          </g>
        );
      })}
    </>
  );
}

/** A solid that stands for a beat and then comes apart along its own facets. */
function Shattering({ of, reach, delay = 0 }: { of: readonly Facet[]; reach: number; delay?: number }) {
  return (
    <>
      {of.map((x, i) => {
        const [cx, cy] = [x.at.reduce((s, p) => s + p[0], 0) / x.at.length, x.at.reduce((s, p) => s + p[1], 0) / x.at.length];
        const span = Math.hypot(cx, cy) || 1;
        const far = reach * (0.7 + ((i * 29) % 10) / 20);
        return (
          <g key={i} transform={`translate(${cx.toFixed(1)} ${cy.toFixed(1)})`}>
            <Part move="break" style={{ '--x': `${((cx / span) * far).toFixed(1)}px`, '--y': `${((cy / span) * far).toFixed(1)}px`, '--turn': `${i % 2 ? 70 : -95}deg`, '--d': `${delay}ms` }}><Facets of={[{ ink: x.ink, at: x.at.map(([px, py]) => [px - cx, py - cy] as const) }]} /></Part>
          </g>
        );
      })}
    </>
  );
}

const Stroke = ({ deg, delay, of = BLADE }: { deg: number; delay: number; of?: readonly Facet[] }) => <g transform={`rotate(${deg})`}><Part move="slash" style={after(delay)}><Facets of={of} /></Part></g>;

const EMBERS = [['#ffe39a', '#ffb35c', '#fff3c9'], ['#d8452f', '#a12335', '#8d1426']] as const;
const SPARK = { ember: star(8, 50, 20, ['#fff3c9', '#ffd066'], ['#f08a3c', '#d8452f'], -68), jade: star(9, 104, 46, ['#145a52', '#1a6f62'], ['#0b3b3a', '#0f4a45']), brass: star(12, 70, 40, ['#8d6d30', '#785c26'], ['#46351a', '#54401d']), blood: star(12, 84, 34, ['#ffb35c', '#e8622f'], ['#8d1426', '#b02a3e']), abyss: star(12, 88, 36, ['#8fe8cc', '#57bda6'], ['#124444', '#1f6a68']), plum: star(10, 98, 42, ['#3c1870', '#4b1f86'], ['#1f0c3d', '#2a0f52']) };
const BAND = { gold: ring(10, 92, 80, ['#ffe08a', '#d0a850', '#fff3c9', '#a37e38']), ward: ring(10, 120, 110, ['#54c8a0', '#a5f5d2', '#2c8c6e', '#7fe0b4']) };

/** The lantern's beam between two places, drawn along its own length and swung onto the road. */
function Beam({ from, to }: { from: LocationId; to: LocationId }) {
  const [a, b] = [LOCATIONS[from].coords, LOCATIONS[to].coords];
  const long = Math.hypot(b.x - a.x, b.y - a.y) + 34;
  const w = (k: number) => 9 + 38 * k;
  const facets = [0, 0.34, 0.68].flatMap((k, i): readonly Facet[] => {
    const [n, m] = [k, [0.34, 0.68, 1][i]!];
    const [x, y] = [n * long, m * long];
    return [f(['#fff6d8', '#ffeeb4', '#ffe08a'][i]!, x, -w(n), y, -w(m), y, -w(m) * 0.3, x, -w(n) * 0.3), f(['#ffe08a', '#ffd066', '#f7b64a'][i]!, x, -w(n) * 0.3, y, -w(m) * 0.3, y, w(m) * 0.36, x, w(n) * 0.36), f(['#e2a03a', '#d98f2c', '#b9701f'][i]!, x, w(n) * 0.36, y, w(m) * 0.36, y, w(m), x, w(n))];
  });
  return (
    <g transform={`translate(${a.x} ${a.y})`}>
      <g transform={`rotate(${((Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI).toFixed(1)})`}>
        <Part move="beam"><g opacity=".82"><Facets of={facets} /></g></Part>
        {[0.34, 0.56, 0.78].map((k, i) => <g key={k} transform={`translate(${(long * k).toFixed(1)} 0)`}><Part move="chevron" style={after(260 + i * 110)}><Facets of={[f('#7a2c12', -12, -16, 12, 0, -2, 0), f('#4b1808', -12, 16, 12, 0, -2, 0)]} /></Part></g>)}
      </g>
      <Part move="pop"><Facets of={LANTERN} /></Part>
      <g transform={`translate(${b.x - a.x} ${b.y - a.y})`}><Splinters count={6} lit={['#d9fff0', '#ffe08a']} dark={['#2f9d84', '#1a6f62']} reach={62} delay={420} /></g>
    </g>
  );
}

/** What lands on one place. Drawn round its centre. */
function Impact({ id, x, y }: { id: FunCalloutId; x: number; y: number }) {
  switch (id) {
    case 'cultist': return <><Part move="pop"><Facets of={SPARK.ember} /></Part><Stroke deg={-38} delay={0} /><Splinters count={5} lit={EMBERS[0]} dark={EMBERS[1]} reach={78} delay={90} /></>;
    case 'clean_sweep': return <><Part move="pop"><Facets of={SPARK.ember} /></Part><Stroke deg={38} delay={0} /><Stroke deg={142} delay={170} /><Splinters count={9} lit={EMBERS[0]} dark={EMBERS[1]} reach={104} delay={210} size={1.15} /></>;
    case 'shoggoth_down': return <><Part move="pop"><Facets of={SPARK.jade} /></Part><Stroke deg={28} delay={140} of={HARPOON} /><Stroke deg={152} delay={250} of={HARPOON} /><Stroke deg={-90} delay={360} of={HARPOON} /><g transform="scale(1.3)"><Shattering of={CRYSTAL} reach={44} /></g></>;
    case 'old_one': return <><Part move="pop"><Facets of={SPARK.blood} /></Part><Splinters count={8} lit={['#ffb35c', '#8b8192']} dark={['#8d1426', '#1a1520']} reach={110} delay={80} size={1.2} /></>;
    case 'cthulhu': return <><Part move="pop"><Facets of={SPARK.abyss} /></Part><Splinters count={8} lit={['#a8f0dc', '#57bda6']} dark={['#124444', '#0c3034']} reach={110} delay={80} size={1.2} /></>;
    case 'sealed_it': return <><Part move="spread" style={after(160)}><Facets of={BAND.ward} /></Part><Part move="spread" style={after(40)}><Facets of={BAND.gold} /></Part><Part move="seal"><Facets of={ELDER_STAR} /></Part></>;
    case 'losing_it': return <><Part move="pop"><Facets of={SPARK.plum} /></Part><g transform="scale(1.35)"><Shattering of={PRISM} reach={34} /></g><Splinters count={7} lit={['#f0dcff', '#cda6ff']} dark={['#9b5de5', '#c0358a']} reach={104} delay={280} /></>;
    // Near the top of the sheet the storm comes in from the side with the room for it.
    case 'dread_rising': return <g transform={`rotate(${y > 190 ? 0 : x < 500 ? 74 : -74})`}>{[-52, 54].map((x, i) => <g key={x} transform={`translate(${x} -20) rotate(${i ? -14 : 14}) scale(.56)`}><Part move="bolt" style={after(260 + i * 70)}><Facets of={BOLT} /></Part></g>)}<Part move="bolt" style={after(170)}><Facets of={BOLT} /></Part><Part move="strike"><Facets of={STORM} /></Part><Splinters count={7} lit={['#ffd066', '#ffb35c']} dark={['#8d1f31', '#5e0f1d']} reach={80} delay={320} /></g>;
    case 'steady': return <><Part move="pop"><Facets of={SPARK.brass} /></Part><Part move="seal"><Facets of={DIAMOND} /></Part><g transform="translate(24 -26)"><Part move="glint" style={after(150)}><Facets of={GLINT} /></Part></g></>;
    default: return null;
  }
}

/** Lies over the chart on a picture of its own, in the chart's own coordinates, so a burst never redraws the board. */
export function CalloutChart({ feed, viewBox }: { feed: CalloutFeed; viewBox: string }) {
  const playing = usePlaying(feed);
  if (!playing) return null;
  const { burst: b, frozen, take } = playing;
  if (b.locations.length === 0) return null;
  return (
    <svg key={take} viewBox={viewBox} preserveAspectRatio="xMidYMid meet" aria-hidden data-fun-vfx={b.id} data-fun-frozen={frozen || undefined} className="pointer-events-none absolute inset-0 block h-full w-full" style={{ overflow: 'visible', transform: 'translateZ(0)', ...clock(playing) }}>
      {b.route ? <Beam from={b.route[0]} to={b.route[1]} /> : b.locations.map((id) => { const { x, y } = LOCATIONS[id].coords; return <g key={id} transform={`translate(${x} ${y})`} data-fun-at={id}><Impact id={b.id} x={x} y={y} /></g>; })}
    </svg>
  );
}

/* -------------------------------- The stamp and the vision -------------------------------- */

interface Plate { readonly lit: readonly [string, string, string]; readonly dark: readonly [string, string, string]; readonly spikes: readonly [string, string]; readonly badge: readonly Facet[]; readonly scale: number }

const EYE_BADGE = [...EYE_RIM, ...IRIS];
const PLATE: Readonly<Record<Exclude<FunCalloutId, 'cultist'>, Plate>> = {
  clean_sweep: { lit: ['#b93243', '#a12335', '#c8404a'], dark: ['#7a1326', '#8d1a2e', '#6a0f20'], spikes: ['#ffb35c', '#d8452f'], badge: CROSSED, scale: 0.3 },
  shoggoth_down: { lit: ['#2a8f7c', '#1f7f70', '#36a18b'], dark: ['#0f4a45', '#145a52', '#0b3b3a'], spikes: ['#8fe8cc', '#2f9d84'], badge: CRYSTAL, scale: 0.62 },
  move_shoggoth: { lit: ['#a8661c', '#945516', '#bb7824'], dark: ['#663508', '#75400d', '#562b06'], spikes: ['#ffe08a', '#e2a03a'], badge: LANTERN, scale: 0.74 },
  old_one: { lit: ['#4a2330', '#3a1a26', '#5a2a38'], dark: ['#1d0b14', '#260f1a', '#160810'], spikes: ['#e8622f', '#8d1426'], badge: EYE_BADGE, scale: 0.235 },
  cthulhu: { lit: ['#17545a', '#114448', '#1f6a68'], dark: ['#082226', '#0a2c31', '#061a1e'], spikes: ['#57bda6', '#1f6a68'], badge: SLEEPER, scale: 0.165 },
  sealed_it: { lit: ['#2c8c6e', '#247a5f', '#379e7e'], dark: ['#124a38', '#175643', '#0e3d2e'], spikes: ['#ffe08a', '#54c8a0'], badge: ELDER_STAR, scale: 0.52 },
  losing_it: { lit: ['#7c48c4', '#6b39b0', '#8d54d6'], dark: ['#3c1870', '#4b1f86', '#33125f'], spikes: ['#e3c6ff', '#9b5de5'], badge: PRISM, scale: 0.54 },
  dread_rising: { lit: ['#a82438', '#94202f', '#bd3045'], dark: ['#520d1b', '#631222', '#420a15'], spikes: ['#ffb35c', '#8d1f31'], badge: BOLT.map((x) => ({ ink: x.ink, at: x.at.map(([px, py]) => [px, py + 28] as const) })), scale: 0.72 },
  not_today: { lit: ['#2c8c6e', '#1f7a5c', '#3a9f7b'], dark: ['#0f4633', '#14533d', '#0b3a2a'], spikes: ['#a5f5d2', '#9b5de5'], badge: SHIELD, scale: 0.29 },
  steady: { lit: ['#8d6d30', '#7a5d27', '#a37e38'], dark: ['#46351a', '#54401d', '#382a12'], spikes: ['#fff3c9', '#d9b563'], badge: DIAMOND, scale: 0.74 },
};

/** Width of Cinzel's bold capitals, in ems. The lettering is then held to the sum, so it always fills its plate. */
export const EM: Readonly<Record<string, number>> = { ' ': 0.3, '!': 0.34, I: 0.4, E: 0.62, F: 0.58, L: 0.6, S: 0.58, T: 0.68, P: 0.64, B: 0.68, R: 0.74, H: 0.88, N: 0.88, D: 0.84, O: 0.88, G: 0.84, M: 0.96, W: 1.1, '—': 0.9 };
const SIZE = 34;
const LEAD = 84;

/** A brass-bound plate of flat facets, struck a little askew. */
const Stamp = memo(function Stamp({ id, text }: { id: keyof typeof PLATE; text: string }) {
  const { lit, dark, spikes, badge, scale } = PLATE[id];
  const letters = Math.round([...text].reduce((sum, c) => sum + (EM[c] ?? 0.78), 0) * SIZE);
  const width = LEAD + letters + 40;
  const facets = useMemo(() => {
    const n = Math.max(5, Math.round(width / 62));
    const top = (i: number): Point => [14 + ((width - 28) * i) / n, i === 0 || i === n ? 26 : 22 + ((i * 7) % 5)];
    const seam = (i: number): Point => [14 + ((width - 28) * (i + (i === 0 || i === n ? 0 : 0.4))) / n + (i === 0 ? -10 : i === n ? 10 : 0), 49 + ((i * 5) % 9) - 4];
    const foot = (i: number): Point => [14 + ((width - 28) * i) / n, i === 0 || i === n ? 74 : 75 + ((i * 3) % 4)];
    return Array.from({ length: n }, (_, i): readonly Facet[] => [
      { ink: lit[i % 3]!, at: [top(i), top(i + 1), seam(i)] }, { ink: lit[(i + 1) % 3]!, at: [top(i + 1), seam(i + 1), seam(i)] },
      { ink: dark[i % 3]!, at: [seam(i), seam(i + 1), foot(i)] }, { ink: dark[(i + 1) % 3]!, at: [seam(i + 1), foot(i + 1), foot(i)] },
    ]).flat();
  }, [width, lit, dark]);
  const rim = `8,20 ${width / 2},15 ${width - 8},20 ${width + 2},49 ${width - 8},80 ${width / 2},84 8,80 -2,49`;
  const lettering = { x: LEAD, y: 61, textLength: letters, lengthAdjust: 'spacingAndGlyphs', fontSize: SIZE, fontWeight: 700, fontFamily: 'var(--font-display)' } as const;
  return (
    <svg viewBox={`-26 0 ${width + 52} 100`} width={width + 52} className="block h-auto max-w-full" aria-hidden>
      <polygon points={rim} fill="#0a0604" opacity=".6" transform="translate(6 8)" />
      {[[-24, 34, 1], [-18, 66, 0], [width + 24, 32, 0], [width + 18, 68, 1]].map(([x, y, k], i) => { const inward = x! < 0 ? 16 : width - 16; return <Facets key={i} of={[f(spikes[k!]!, x!, y!, inward, y! - 13, inward, y!), f(spikes[1 - k!]!, x!, y!, inward, y!, inward, y! + 11)]} />; })}
      <Facets of={[f('#f3dda0', 8, 20, width / 2, 15, width - 8, 20, width + 2, 49, -2, 49), f('#8d6d30', -2, 49, width + 2, 49, width - 8, 80, width / 2, 84, 8, 80)]} />
      <Facets of={facets} />
      <g transform="translate(43 50)"><polygon points="-34,0 -17,-31 17,-31 34,0 17,31 -17,31" fill="#120c06" stroke="#d9b563" strokeWidth="2.4" /><polygon points="-28,0 -14,-25 14,-25 -14,25" fill={dark[0]} /><g transform={`scale(${scale})`}><Facets of={badge} /></g></g>
      <clipPath id={`fx-cut-${id}`}><polygon points={`0,0 ${width},0 ${width},44 0,53`} /></clipPath>
      <text {...lettering} x={LEAD + 3} y={65} fill="#0a0604">{text}</text>
      <text {...lettering} fill="#f0c04e" stroke="#1b0d05" strokeWidth="5" strokeLinejoin="miter" paintOrder="stroke">{text}</text>
      <text {...lettering} fill="#fff8e0" clipPath={`url(#fx-cut-${id})`}>{text}</text>
    </svg>
  );
});

const VISION_BACK = { old_one: star(14, 216, 118, ['#8d1426', '#b02a3e'], ['#2a0812', '#420a15']), cthulhu: star(16, 236, 132, ['#1f6a68', '#2f8a7e'], ['#0a2c31', '#0c3a42']) };

/** What is too large for one place on the chart. It stands in the middle of the board, wherever the chart has been moved. */
function Vision({ id }: { id: 'old_one' | 'cthulhu' | 'not_today' }) {
  if (id === 'not_today') {
    return (
      <>
        <Part move="guard"><Facets of={SHIELD} /><g transform="translate(0 2)"><Facets of={star(5, 40, 17, ['#fff3c9', '#ffe08a'], ['#b89347', '#8d6d30'])} /></g></Part>
        <Splinters count={9} lit={['#cda6ff', '#b98af0']} dark={['#4b1f86', '#6e42a8']} reach={210} delay={60} move="deflect" size={2} turn={-20} />
      </>
    );
  }
  return (
    <>
      <Part move="halo"><g opacity=".8"><Facets of={VISION_BACK[id]} /></g></Part>
      {id === 'cthulhu' ? <><Part move="rise"><Facets of={SLEEPER} /></Part><Part move="swell" style={after(80)}><Facets of={SWELL} /></Part></>
        : <><Part move="open"><Facets of={EYE_RIM} /><Facets of={IRIS} /></Part><Splinters count={10} lit={['#8b8192', '#e8735f']} dark={['#1a1520', '#7a1326']} reach={220} delay={220} size={1.7} /></>}
    </>
  );
}

/** Pinned over the board, outside anything the chart does. */
export function CalloutStamp({ feed }: { feed: CalloutFeed }) {
  const playing = usePlaying(feed);
  if (!playing) return null;
  const { burst: { id, stamp }, frozen, take } = playing;
  if (!stamp || id === 'cultist') return null;
  return (
    <div key={take} className="pointer-events-none" style={clock(playing)} data-fun-frozen={frozen || undefined}>
      {(id === 'old_one' || id === 'cthulhu' || id === 'not_today') && (
        <div className={`pointer-events-none absolute inset-0 z-[38] flex justify-center ${id === 'cthulhu' ? 'items-end pt-[72px] lying:pt-[30px]' : 'items-center pt-[64px] lying:pt-[40px]'}`} data-fun-vision={id}>
          {id !== 'not_today' && <div className="fx fx-veil absolute inset-0" style={{ background: id === 'cthulhu' ? '#04171b' : '#15040a' }} />}
          <svg viewBox={id === 'cthulhu' ? '-240 -214 480 446' : '-240 -240 480 480'} preserveAspectRatio={id === 'cthulhu' ? 'xMidYMax meet' : 'xMidYMid meet'} aria-hidden className="relative block h-full max-h-[540px] w-full" style={{ overflow: 'visible', maxHeight: id === 'not_today' ? 340 : undefined }}><Vision id={id} /></svg>
        </div>
      )}
      <div data-fun-callout={id} role="status" aria-label={stamp} style={{ position: 'absolute', top: 12, left: '50%', transform: 'translateX(-50%)', zIndex: 42, pointerEvents: 'none', width: 'max-content', maxWidth: 'calc(100% - 24px)' }}><div className="fx fx-stamp" style={after(110)}><Stamp id={id} text={stamp} /></div></div>
    </div>
  );
}
