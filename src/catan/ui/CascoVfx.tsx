/**
 * Low-poly effects for Isles of Casco: bursts on the board, and the faceted stamps that call out the big moments.
 *
 * Every effect is flat polygons moved by transform and opacity alone. Each takes itself off the page when it is done,
 * so an idle board carries nothing of it, and none of it can take a click or move the layout.
 */
import { memo, useEffect, useState, useSyncExternalStore, type CSSProperties, type ReactNode } from 'react';
import {
  AwardMedallionSvg, CASCO_PLAYER_PALETTE, DevGlyph, DieSvg, RESOURCE_META, ResourceIconSvg, hexCornerPoints,
  type CascoDevKind, type CascoPlayerColor, type CascoResource,
} from '../assets/cascoArtwork';
import '../styles/catan.css';

/* ------------------------------------ The switch ------------------------------------ */

export const CASCO_VFX_KEY = 'isles_of_casco.fun_vfx.v1';

/** What the player chose, null if they never have, and undefined until it is first looked up. */
let chosen: boolean | null | undefined;
const listeners = new Set<() => void>();

function stored(): boolean | null {
  try {
    const raw = window.localStorage.getItem(CASCO_VFX_KEY);
    return raw === null ? null : !/^(false|off|0)$/i.test(raw);
  } catch {
    return null;
  }
}

/** On unless the player says otherwise. A wish for less motion counts only until they do. */
export function cascoVfxOn(): boolean {
  if (chosen === undefined) chosen = stored();
  return chosen ?? !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

export function setCascoVfx(on: boolean): void {
  chosen = on;
  try { window.localStorage.setItem(CASCO_VFX_KEY, String(on)); } catch { /* Private browsing or a full disk. The choice still holds until the tab closes. */ }
  for (const tell of listeners) tell();
}

const subscribe = (tell: () => void) => { listeners.add(tell); return () => { listeners.delete(tell); }; };

export const useCascoVfx = (): boolean => useSyncExternalStore(subscribe, cascoVfxOn, () => false);

/* ------------------------------------ Cues ------------------------------------ */

export interface CascoHarvestHex { readonly x: number; readonly y: number; readonly resource: CascoResource }
export interface CascoPayout extends CascoHarvestHex { readonly amount: number; readonly color: CascoPlayerColor }

/**
 * One moment worth showing. Give each event its own `id` (a log sequence number will do): a cue plays once per id.
 * Without one it is known by its contents, so the same event twice running plays only once.
 */
export type CascoVfxCue = { readonly id?: string | number } & (
  | { readonly kind: 'dice_roll'; readonly d1: number; readonly d2: number; readonly total: number }
  | { readonly kind: 'harvest'; readonly hexCoords: readonly CascoHarvestHex[]; readonly payouts: readonly CascoPayout[] }
  | { readonly kind: 'seven_raid'; readonly targetHex?: { readonly x: number; readonly y: number }; readonly subtitle?: string }
  | { readonly kind: 'build'; readonly piece: 'road' | 'outpost' | 'city'; readonly x: number; readonly y: number; readonly color: CascoPlayerColor }
  | { readonly kind: 'award'; readonly award: 'longest_route' | 'largest_watch'; readonly playerName: string; readonly color: CascoPlayerColor }
  | { readonly kind: 'dev_card'; readonly card: CascoDevKind; readonly playerName: string; readonly detail?: string }
  | { readonly kind: 'victory'; readonly winnerName: string; readonly winnerColor: CascoPlayerColor; readonly vp: number }
);
export type CascoVfxKind = CascoVfxCue['kind'];
type Cue<K extends CascoVfxKind> = Extract<CascoVfxCue, { kind: K }>;

/** How long each effect holds the stage, for queueing one after another. */
export const CASCO_VFX_MS: Readonly<Record<CascoVfxKind, number>> = { dice_roll: 1300, harvest: 1900, seven_raid: 2100, build: 900, award: 2300, dev_card: 1900, victory: 5600 };

const cueKey = (cue: CascoVfxCue): string => `${cue.kind}:${cue.id ?? JSON.stringify(cue)}`;

/** True from the moment a key arrives until its time is up. An effect that has played stays down until the key changes. */
function usePlaying(key: string | null, ms: number): boolean {
  const [done, setDone] = useState<string | null>(null);
  useEffect(() => {
    if (key === null) { setDone(null); return; }
    const timer = setTimeout(() => setDone(key), ms + 60);
    return () => clearTimeout(timer);
  }, [key, ms]);
  return key !== null && done !== key;
}

/* ------------------------------------ Facets ------------------------------------ */

type Vars = CSSProperties & Readonly<Record<`--${string}`, string>>;
type Pt = readonly [number, number];
interface Facet { readonly ink: string; readonly at: readonly Pt[] }

const run = (ms: number, wait = 0): Vars => ({ '--t': `${ms}ms`, '--d': `${wait}ms` });
const fly = (ms: number, wait: number, x: number, y: number, turn: number, fall = 0): Vars => ({ ...run(ms, wait), '--x': `${x.toFixed(1)}px`, '--y': `${y.toFixed(1)}px`, '--r': `${Math.round(turn)}deg`, '--f': `${Math.round(fall)}px` });
const polar = (r: number, deg: number): Pt => [r * Math.cos((deg * Math.PI) / 180), r * Math.sin((deg * Math.PI) / 180)];
const corners = (at: readonly Pt[]): string => at.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
const pick = <T,>(list: readonly T[], i: number): T => list[((i % list.length) + list.length) % list.length]!;
/** A fixed scatter in [0, 1), so an effect looks the same each time it is drawn. */
const scatter = (i: number, salt: number): number => { const v = Math.sin(i * 127.1 + salt * 311.7) * 43758.5453; return v - Math.floor(v); };

/** Facets share their edges, so each is stroked in its own ink to close the hairline between them. */
const Facets = memo(function Facets({ of }: { of: readonly Facet[] }) {
  return <>{of.map((f, i) => <polygon key={i} points={corners(f.at)} fill={f.ink} stroke={f.ink} strokeWidth=".7" strokeLinejoin="round" />)}</>;
});

/** A star cut like a gem: each point has a lit side and a dark one. */
function star(points: number, far: number, near: number, lit: readonly string[], dark: readonly string[], turn = -90, squash = 1): readonly Facet[] {
  const flat = ([x, y]: Pt): Pt => [x, y * squash];
  return Array.from({ length: points }, (_, i): readonly Facet[] => {
    const step = 360 / points;
    const [tip, a, b] = [flat(polar(far * (i % 2 ? 0.82 : 1), turn + i * step)), flat(polar(near, turn + (i - 0.5) * step)), flat(polar(near, turn + (i + 0.5) * step))];
    return [{ ink: pick(lit, i), at: [[0, 0], a, tip] }, { ink: pick(dark, i), at: [[0, 0], tip, b] }];
  }).flat();
}

/** A six-sided band that sits on the hex it marks, in flat plates lit from the upper left. */
function hexBand(outer: number, inner: number, inks: readonly string[]): readonly Facet[] {
  return Array.from({ length: 6 }, (_, i) => {
    const [a, b] = [-90 + i * 60, -30 + i * 60];
    return { ink: pick(inks, i), at: [polar(outer, a), polar(outer, b), polar(inner, b), polar(inner, a)] };
  });
}

/** Splinters thrown evenly round a circle, each a dart of two or three sizes. */
function Shards({ count, reach, inks, ms, wait = 0, size = 5, lift = 0, salt = 1 }: { count: number; reach: number; inks: readonly string[]; ms: number; wait?: number; size?: number; lift?: number; salt?: number }) {
  return (
    <>{Array.from({ length: count }, (_, i) => {
      const [x, y] = polar(reach * (0.66 + 0.4 * scatter(i, salt)), (i * 360) / count + 14 * scatter(i, salt + 1));
      const s = size * (0.7 + 0.6 * scatter(i, salt + 2));
      return (
        <g key={i} className="casco-fx casco-fx-shard" style={fly(ms, wait + Math.round(60 * scatter(i, salt + 3)), x, y - lift, 120 + 260 * scatter(i, salt + 4))}>
          <polygon points={corners([[0, -s * 1.5], [s, s * 0.7], [0, s * 0.3]])} fill={pick(inks, i)} /><polygon points={corners([[0, -s * 1.5], [0, s * 0.3], [-s * 0.8, s]])} fill={pick(inks, i + 1)} />
        </g>
      );
    })}</>
  );
}

/* ------------------------------------ On the board ------------------------------------ */

function Harvest({ cue, radius }: { cue: Cue<'harvest'>; radius: number }) {
  const ms = CASCO_VFX_MS.harvest;
  const stacked = new Map<string, number>();
  return (
    <>
      {cue.hexCoords.map((h, i) => {
        const r = RESOURCE_META[h.resource];
        return (
          <g key={`${h.x}:${h.y}:${i}`} transform={`translate(${h.x} ${h.y})`}>
            <g className="casco-fx casco-fx-flash" style={run(ms * 0.55)}><polygon points={hexCornerPoints(radius * 0.9)} fill={r.light} opacity=".5" /></g>
            <g className="casco-fx casco-fx-ring" style={run(ms * 0.5)}><Facets of={hexBand(radius, radius * 0.86, ['#ffe08a', '#e5b64a', '#b98a2e', '#d9a53e', '#fff0b8', '#fffdf0'])} /></g>
            <Shards count={10} reach={radius * 0.95} inks={[r.light, '#ffe08a', r.color]} ms={ms * 0.5} wait={70} size={radius / 13} lift={radius * 0.12} salt={i + 1} />
          </g>
        );
      })}
      {cue.payouts.filter((p) => p.amount > 0).map((p, i) => {
        // Two goods at one door go up one above the other.
        const spot = `${p.x}:${p.y}`;
        const above = stacked.get(spot) ?? 0;
        stacked.set(spot, above + 1);
        const owner = CASCO_PLAYER_PALETTE[p.color];
        return (
          <g key={`${spot}:${i}`} transform={`translate(${p.x} ${p.y - 16 - above * 21})`}>
            <g className="casco-float-pill" style={run(ms - 220, 200 + above * 90)}>
              <rect x="-22" y="-10.5" width="44" height="21" rx="10.5" fill="#1b1206" /><rect x="-20.4" y="-8.9" width="40.8" height="17.8" rx="8.9" fill="#fbf5e6" stroke={owner.base} strokeWidth="2.4" />
              <text x="-6.6" y="4.5" textAnchor="middle" fontFamily="'Cinzel','Palatino Linotype','Book Antiqua',Palatino,serif" fontWeight="900" fontSize="12.5" fill="#1b1206" style={{ fontVariantNumeric: 'lining-nums' }}>+{p.amount}</text>
              <g transform="translate(2.6 -7.6)"><ResourceIconSvg resource={p.resource} size={15} /></g>
            </g>
          </g>
        );
      })}
    </>
  );
}

const STORM_INKS = ['#3b0d18', '#14101c', '#5e0f1d', '#211e2d', '#7a1a2c', '#0d0a14'] as const;

/** Six plates of dark close on the hex, a crimson ring snaps shut, and the splinters fly. */
function RaidedHex({ x, y, radius }: { x: number; y: number; radius: number }) {
  const ms = CASCO_VFX_MS.seven_raid * 0.72;
  return (
    <g transform={`translate(${x} ${y})`}>
      {STORM_INKS.map((ink, i) => {
        const [dx, dy] = polar(radius * 1.5, -60 + i * 60);
        return <g key={ink} className="casco-fx casco-fx-close" style={fly(ms, i * 35, dx, dy, 50)}><polygon points={corners([[0, 0], polar(radius * 0.92, -90 + i * 60), polar(radius * 0.92, -30 + i * 60)])} fill={ink} opacity=".84" /></g>;
      })}
      <g className="casco-fx casco-fx-ring" style={run(ms * 0.62, 360)}><Facets of={hexBand(radius * 1.02, radius * 0.84, ['#f5848c', '#c83742', '#6d131d', '#8d1f31', '#de4c60', '#ffc2c6'])} /></g>
      <Shards count={12} reach={radius * 1.15} inks={['#de4c60', '#211e2d', '#ffb35c', '#7a1a2c']} ms={ms * 0.6} wait={420} size={radius / 11} salt={7} />
    </g>
  );
}

function Built({ cue }: { cue: Cue<'build'> }) {
  const p = CASCO_PLAYER_PALETTE[cue.color];
  const ms = CASCO_VFX_MS.build;
  const reach = { road: 27, outpost: 36, city: 50 }[cue.piece];
  return (
    <g transform={`translate(${cue.x} ${cue.y})`}>
      <g className="casco-fx casco-fx-flash" style={run(ms * 0.5)}><Facets of={star(8, reach * 0.9, reach * 0.34, ['#fffdf0', '#ffe9ad'], ['#ffd06e', p.light])} /></g>
      <g className="casco-fx casco-fx-ring" style={run(ms * 0.72, 40)}><Facets of={hexBand(reach, reach * 0.82, [p.light, p.base, p.dark, p.base, p.light, '#fffdf0'])} /></g>
      <Shards count={cue.piece === 'city' ? 16 : cue.piece === 'outpost' ? 12 : 8} reach={reach * 1.25} inks={[p.light, '#ffe08a', p.base]} ms={ms - 90} wait={30} size={reach / 9} salt={3} />
    </g>
  );
}

function BoardCue({ cue, on, radius }: { cue: CascoVfxCue; on: boolean; radius: number }) {
  const playing = usePlaying(cueKey(cue), CASCO_VFX_MS[cue.kind]);
  if (!on || !playing) return null;
  switch (cue.kind) {
    case 'harvest': return <Harvest cue={cue} radius={radius} />;
    case 'seven_raid': return cue.targetHex ? <RaidedHex x={cue.targetHex.x} y={cue.targetHex.y} radius={radius} /> : null;
    case 'build': return <Built cue={cue} />;
    default: return null;
  }
}

/** Goes last inside the board's own <svg>, in the board's own units. Cues that belong to the overlay pass it by. */
export function CascoBoardVfxLayer({ cues, hexRadius = 64 }: { cues: readonly CascoVfxCue[]; hexRadius?: number }) {
  const on = useCascoVfx();
  if (!cues.length) return null;
  const seen = new Map<string, number>();
  return (
    <g className="casco-vfx pointer-events-none" style={{ pointerEvents: 'none' }} aria-hidden>
      {cues.map((cue) => {
        const key = cueKey(cue);
        const nth = seen.get(key) ?? 0;
        seen.set(key, nth + 1);
        return <BoardCue key={`${key}#${nth}`} cue={cue} on={on} radius={hexRadius} />;
      })}
    </g>
  );
}

/* ------------------------------------ Stamps ------------------------------------ */

interface Theme {
  /** Plates of the slab, lit and shaded. */
  readonly top: readonly string[];
  readonly foot: readonly string[];
  /** Points of the burst behind it. */
  readonly lit: readonly string[];
  readonly dark: readonly string[];
  readonly edge: string;
  readonly ink: string;
  readonly rim: string;
}

const BRASS_RAYS = { lit: ['#fff3c9', '#ffe08a'], dark: ['#d0a850', '#a37e38'] } as const;
const RAID: Theme = { top: ['#a82438', '#c83742', '#8d1f31', '#b02a3e'], foot: ['#520d1b', '#6a1424', '#3d0b18', '#5e0f1d'], lit: ['#3a3548', '#54203a'], dark: ['#14101c', '#0d0a14'], edge: '#f5848c', ink: '#fff6e8', rim: '#1a0509' };
const BRASS: Theme = { top: ['#ffe9ad', '#f6d27a', '#fff3c9', '#eec262'], foot: ['#c9a355', '#b08a3c', '#d9b563', '#a37e38'], ...BRASS_RAYS, edge: '#fffdf0', ink: '#2b1606', rim: '#fff6dc' };
const DEV: Readonly<Record<CascoDevKind, { readonly title: string; readonly theme: Theme }>> = {
  coast_guard: { title: 'COAST GUARD DEPLOYED!', theme: { ...BRASS_RAYS, top: ['#3f7ba3', '#2f6a92', '#5490b8', '#2c5a7c'], foot: ['#183a54', '#1f4866', '#123048', '#1b4160'], edge: '#bfe3f5', ink: '#f4fbff', rim: '#08182a' } },
  maritime_charter: { title: 'MARITIME CHARTER!', theme: { ...BRASS_RAYS, top: ['#fbf5e6', '#f1e8d3', '#fffaf0', '#eadfc8'], foot: ['#dfd0b1', '#c8b38b', '#d6c49e', '#cdb98f'], edge: '#a12b3d', ink: '#6d131d', rim: '#fffdf6' } },
  road_works: { title: 'ROAD WORKS!', theme: { ...BRASS_RAYS, top: ['#b9803f', '#a56d32', '#cb9452', '#96602a'], foot: ['#6b4020', '#57331a', '#7a4a26', '#4a2b14'], edge: '#f3d7a2', ink: '#fff6e0', rim: '#241105' } },
  bountiful_catch: { title: 'BOUNTIFUL CATCH!', theme: { ...BRASS_RAYS, top: ['#3fa79c', '#2f9188', '#58bdb0', '#2c7f78'], foot: ['#14524e', '#1a625c', '#0f4340', '#175a55'], edge: '#c9f5ea', ink: '#f4fffb', rim: '#04211f' } },
  harbor_monopoly: { title: 'HARBOR MONOPOLY!', theme: { ...BRASS_RAYS, top: ['#8d6abf', '#7a56ab', '#a283d0', '#6a4a94'], foot: ['#402a63', '#4d3474', '#33204f', '#473069'], edge: '#e6d6ff', ink: '#fdf9ff', rim: '#180c2b' } },
};

/** A long slab with pointed ends, cut into eight plates above its middle and eight below. */
function slab(half: number, h: number, top: readonly string[], foot: readonly string[]): readonly Facet[] {
  const cols = 8;
  const edge = (i: number): number => -half + (2 * half * i) / cols;
  const mid = (i: number): Pt => (i === 0 ? [-half - h * 0.7, 0] : i === cols ? [half + h * 0.7, 0] : [edge(i) + (i % 2 ? 9 : -9), i % 2 ? 5 : -4]);
  return Array.from({ length: cols }, (_, i): readonly Facet[] => [
    { ink: pick(top, i), at: [[edge(i), -h], [edge(i + 1), -h], mid(i + 1), mid(i)] },
    { ink: pick(foot, i), at: [mid(i), mid(i + 1), [edge(i + 1), h], [edge(i), h]] },
  ]).flat();
}

interface StampProps { readonly title: string; readonly line?: string | undefined; readonly theme: Theme; readonly ms: number; readonly strike?: string; readonly badge?: ReactNode; readonly chip?: CascoPlayerColor; readonly back?: ReactNode; readonly low?: boolean }

/** The lettering is held to a measured width, so a name or a fallback face can never run past the plate. */
function Stamp({ title, line, theme, ms, strike = 'casco-fanfare-stamp', badge, chip, back, low = false }: StampProps) {
  const size = Math.min(47, 520 / (title.length * 0.74));
  const wide = title.length * size * 0.74;
  const half = wide / 2 + 16;
  const text = line && line.length > 44 ? `${line.slice(0, 43).trimEnd()}…` : line;
  const note = text ? Math.min(19, 430 / (text.length * 0.66)) : 0;
  const noteWide = text ? text.length * note * 0.66 : 0;
  const owner = chip ? CASCO_PLAYER_PALETTE[chip] : null;
  const noteHalf = noteWide / 2 + (owner ? 30 : 16);
  return (
    <svg className={low ? 'casco-stamp-box casco-stamp-low' : 'casco-stamp-box'} viewBox="-330 -165 660 330">
      {back}
      {!low && <g className="casco-fx casco-fx-burst" style={run(ms)}><Facets of={star(18, 300, 150, theme.lit, theme.dark, -90, 0.5)} /></g>}
      <Shards count={18} reach={300} inks={[pick(theme.lit, 0), pick(theme.top, 1), pick(theme.dark, 0)]} ms={ms * 0.55} wait={ms * 0.1} size={11} salt={5} />
      {text && (
        <g className="casco-fx casco-fx-line" style={run(ms)}>
          <polygon points={corners([[-noteHalf - 16, 42], [noteHalf + 16, 42], [noteHalf + 3, 61], [noteHalf + 16, 80], [-noteHalf - 16, 80], [-noteHalf - 3, 61]])} fill="#1b1206" stroke="#d9b563" strokeWidth="2" />
          {owner && <g transform={`translate(${-noteWide / 2 - 12} 61) scale(1.5)`}><path d={owner.emblemPath} fillRule="evenodd" fill={owner.base} stroke={owner.light} strokeWidth="1" /></g>}
          <text x={owner ? 10 : 0} y={61 + note * 0.35} textAnchor="middle" fontSize={note} textLength={noteWide} lengthAdjust="spacingAndGlyphs" fill="#f8efd9">{text}</text>
        </g>
      )}
      <g className={strike} style={run(ms)}>
        <polygon points={corners([[-half - 37, 0], [-half - 3, -45], [half + 3, -45], [half + 37, 0], [half + 3, 45], [-half - 3, 45]])} fill="#1b1206" />
        <Facets of={slab(half, 40, theme.top, theme.foot)} />
        <path d={`M${-half} -38H${half}`} stroke={theme.edge} strokeWidth="3" /><path d={`M${-half + 4} 33H${half - 4}`} stroke={theme.edge} strokeWidth="1.2" opacity=".6" />
        <text y={size * 0.35} textAnchor="middle" fontSize={size} textLength={wide} lengthAdjust="spacingAndGlyphs" fill={theme.ink} stroke={theme.rim} strokeWidth={size * 0.13} strokeLinejoin="round" paintOrder="stroke">{title}</text>
        {badge && <g transform="translate(0 -84)">{badge}</g>}
      </g>
    </svg>
  );
}

/* ------------------------------------ The big moments ------------------------------------ */

function DiceRoll({ cue }: { cue: Cue<'dice_roll'> }) {
  const ms = CASCO_VFX_MS.dice_roll;
  const hot = cue.total === 7;
  return (
    <svg className="casco-dice-box" viewBox="-125 -60 250 120">
      <g className="casco-fx casco-fx-veil" style={run(ms)}>
        <g transform="translate(-104 -32)" style={{ ...run(760) }}><DieSvg value={cue.d1} size={64} rolling tone="ivory" /></g>
        <g transform="translate(-36 -32)" style={{ ...run(760, 70) }}><DieSvg value={cue.d2} size={64} rolling tone="mahogany" /></g>
        <g transform="translate(74 0)">
          <g className="casco-fx casco-fx-flash" style={run(620, 560)}><Facets of={star(10, 58, 26, ['#fff3c9', '#ffe08a'], ['#d0a850', '#a37e38'])} /></g>
          <g className="casco-fx casco-fx-line" style={run(ms)}>
            <circle r="31" fill="#1b1206" /><Facets of={star(8, 29, 26.8, hot ? ['#c83742', '#a82438'] : ['#fff3c9', '#f6d27a'], hot ? ['#8d1f31', '#6a1424'] : ['#e2c176', '#c9a355'])} />
            <text y="12" textAnchor="middle" fontSize="34" fill={hot ? '#fff6e8' : '#1b1206'} style={{ fontVariantNumeric: 'lining-nums' }}>{cue.total}</text>
          </g>
        </g>
      </g>
    </svg>
  );
}

/** Torn sheets of storm that cross the board behind the stamp. */
const SQUALL: readonly Facet[] = [
  { ink: '#14101c', at: [[-260, 10], [-120, -46], [-40, 6]] }, { ink: '#3b0d18', at: [[-120, -46], [60, -58], [-40, 6]] }, { ink: '#211e2d', at: [[60, -58], [150, -8], [-40, 6]] }, { ink: '#5e0f1d', at: [[60, -58], [270, -26], [150, -8]] },
  { ink: '#0d0a14', at: [[-260, 10], [-40, 6], [-110, 44]] }, { ink: '#2a0a14', at: [[-40, 6], [150, -8], [40, 50], [-110, 44]] }, { ink: '#14101c', at: [[150, -8], [270, -26], [180, 34], [40, 50]] },
];

/** The smuggler's hat, cowl and eyes, cut from seven plates. */
const COWL: readonly Facet[] = [
  { ink: '#3a3548', at: [[-58, 4], [-22, -12], [-20, -42], [0, -50], [0, -2]] }, { ink: '#14101c', at: [[58, 4], [22, -12], [20, -42], [0, -50], [0, -2]] }, { ink: '#54506a', at: [[-20, -42], [0, -50], [-4, -18], [-22, -12]] },
  { ink: '#211e2d', at: [[-30, 2], [0, -2], [0, 46], [-44, 46]] }, { ink: '#0d0a14', at: [[30, 2], [0, -2], [0, 46], [44, 46]] }, { ink: '#050308', at: [[-19, 2], [0, -1], [19, 2], [11, 28], [0, 36], [-11, 28]] },
  { ink: '#ff5a3c', at: [[-14, 9], [-3, 14], [-10, 16]] }, { ink: '#ffb35c', at: [[14, 9], [3, 14], [10, 16]] },
];

function SevenRaid({ cue }: { cue: Cue<'seven_raid'> }) {
  const ms = CASCO_VFX_MS.seven_raid;
  const gust = (y: number, wait: number, long: number): Vars => ({ ...run(ms * long, wait), '--y': `${y}px` });
  return (
    <Stamp title="SEVEN! BRIGAND STALKS!" line={cue.subtitle ?? 'Heavy hands must discard half'} theme={RAID} ms={ms} strike="casco-brigand-raid"
      badge={<g stroke="#f5848c" strokeWidth="0" transform="translate(0 -4) scale(1.06)"><polygon points={corners([[-64, 7], [-25, -16], [-22, -46], [0, -55], [22, -46], [25, -16], [64, 7], [34, 8], [49, 49], [-49, 49], [-34, 8]])} fill="#f5848c" /><Facets of={COWL} /></g>}
      back={<><g className="casco-fx casco-fx-sweep" style={gust(-92, 0, 0.5)}><Facets of={SQUALL} /></g><g className="casco-fx casco-fx-sweep" style={gust(96, 130, 0.56)}><Facets of={SQUALL} /></g><g className="casco-fx casco-fx-sweep" style={gust(0, 240, 0.62)}><Facets of={SQUALL} /></g></>} />
  );
}

function Award({ cue }: { cue: Cue<'award'> }) {
  return <Stamp title={cue.award === 'longest_route' ? 'LONGEST TRADE ROUTE!' : 'LARGEST WATCH!'} line={`${cue.playerName} · +2 points`} theme={BRASS} ms={CASCO_VFX_MS.award} chip={cue.color} badge={<g transform="translate(-50 -54)"><AwardMedallionSvg kind={cue.award} size={100} /></g>} />;
}

function DevCard({ cue }: { cue: Cue<'dev_card'> }) {
  const { title, theme } = DEV[cue.card];
  return (
    <Stamp title={title} line={cue.detail ? `${cue.playerName}: ${cue.detail}` : cue.playerName} theme={theme} ms={CASCO_VFX_MS.dev_card}
      badge={<><polygon points={hexCornerPoints(49)} fill="#1b1206" /><Facets of={hexBand(46, 38, ['#ffe9ad', '#e2c176', '#a37e38', '#8d6d30', '#d9b563', '#fff3c9'])} /><polygon points={hexCornerPoints(38)} fill="#f1e8d3" /><g transform="scale(1.85)" stroke="#1b1206" strokeWidth="1.1" strokeLinejoin="round" strokeLinecap="round"><DevGlyph kind={cue.card} /></g></>} />
  );
}

/** The harbour light, in flat plates: its lamp is at (0,0). */
const LIGHTHOUSE: readonly Facet[] = [
  { ink: '#3a3548', at: [[0, -44], [-26, -18], [0, -18]] }, { ink: '#14101c', at: [[0, -44], [26, -18], [0, -18]] }, { ink: '#fffdf0', at: [[-19, -18], [0, -18], [0, 18], [-19, 18]] }, { ink: '#ffd06e', at: [[0, -18], [19, -18], [19, 18], [0, 18]] },
  { ink: '#2b2e37', at: [[-32, 18], [32, 18], [28, 30], [-28, 30]] },
  { ink: '#fffaf0', at: [[-24, 30], [0, 30], [0, 92], [-31, 92]] }, { ink: '#d6c49e', at: [[0, 30], [24, 30], [31, 92], [0, 92]] }, { ink: '#de4c60', at: [[-31, 92], [0, 92], [0, 154], [-38, 154]] }, { ink: '#8d1f31', at: [[0, 92], [31, 92], [38, 154], [0, 154]] },
  { ink: '#fffaf0', at: [[-38, 154], [0, 154], [0, 216], [-45, 216]] }, { ink: '#d6c49e', at: [[0, 154], [38, 154], [45, 216], [0, 216]] }, { ink: '#de4c60', at: [[-45, 216], [0, 216], [0, 300], [-54, 300]] }, { ink: '#8d1f31', at: [[0, 216], [45, 216], [54, 300], [0, 300]] },
  { ink: '#7d8896', at: [[-150, 330], [-96, 288], [-20, 276], [-40, 330]] }, { ink: '#55616f', at: [[-20, 276], [70, 284], [60, 330], [-40, 330]] }, { ink: '#39434f', at: [[70, 284], [132, 300], [170, 330], [60, 330]] },
];

const SEA: readonly Facet[] = Array.from({ length: 24 }, (_, i): readonly Facet[] => {
  const x = -900 + i * 76;
  const crest = (k: number): number => (k % 2 ? -18 : 14) + 10 * scatter(k, 9);
  return [
    { ink: pick(['#2f7f96', '#245a72', '#3f93a6', '#1f5d78'], i), at: [[x, crest(i)], [x + 76, crest(i + 1)], [x + 38, 74]] },
    { ink: pick(['#163442', '#1b4560', '#122b3a'], i), at: [[x, crest(i)], [x + 38, 74], [x - 38, 74]] },
    { ink: pick(['#0e2130', '#122330', '#0b1a26'], i), at: [[x - 38, 74], [x + 38, 74], [x + 38, 260], [x - 38, 260]] },
  ];
}).flat();

/** Two fans of light, thrown from the lamp in wedges of two tones. */
const RAYS: readonly Facet[] = Array.from({ length: 16 }, (_, i): readonly Facet[] => {
  const a = i * 22.5;
  return [{ ink: pick(['#ffe9ad', '#ffd878'], i), at: [[0, 0], polar(1150, a), polar(1150, a + 5.5)] }, { ink: pick(['#f0b84a', '#e5a83c'], i), at: [[0, 0], polar(1150, a + 5.5), polar(1150, a + 11)] }];
}).flat();

/** A house flag on the line, folded once down its middle. */
function Pennant({ x, y, color, wait, ms }: { x: number; y: number; color: CascoPlayerColor; wait: number; ms: number }) {
  const p = CASCO_PLAYER_PALETTE[color];
  return (
    <g transform={`translate(${x} ${y})`}><g className="casco-fx casco-fx-line" style={run(ms, wait)}>
      <Facets of={[{ ink: p.light, at: [[-34, 0], [0, 6], [0, 58], [-34, 104]] }, { ink: p.base, at: [[0, 6], [34, 0], [34, 104], [0, 58]] }, { ink: '#f3dda0', at: [[-38, -7], [38, -7], [38, 2], [0, 8], [-38, 2]] }]} />
      <g transform="translate(0 34) scale(2.5)"><path d={p.emblemPath} fillRule="evenodd" fill={p.dark} stroke="#fff6dc" strokeWidth=".8" /></g>
    </g></g>
  );
}

function Victory({ cue }: { cue: Cue<'victory'> }) {
  const ms = CASCO_VFX_MS.victory;
  const p = CASCO_PLAYER_PALETTE[cue.winnerColor];
  const paper = [p.base, p.light, '#ffe08a', '#fffaf0', '#d9b563', '#4f9db6'];
  return (
    <>
      <div className="casco-full casco-fx casco-fx-veil" style={{ ...run(ms), background: 'radial-gradient(80% 80% at 50% 40%, rgb(12 33 48 / .62), rgb(4 9 14 / .88))' }} />
      <svg className="casco-full" viewBox="-500 -350 1000 700" preserveAspectRatio="xMidYMid slice">
        <g transform="translate(0 -150)"><g className="casco-victory-ray" style={run(ms)} opacity=".7"><Facets of={RAYS} /></g></g>
        <g className="casco-fx casco-fx-rise" style={run(ms, 60)}><g transform="translate(0 -150)"><Facets of={star(12, 96, 42, ['#fffdf0', '#fff3c9'], ['#ffe08a', '#ffd066'])} /><Facets of={LIGHTHOUSE} /></g></g>
        <g className="casco-fx casco-fx-rise" style={run(ms - 60, 0)}><g transform="translate(0 196)"><Facets of={SEA} /></g></g>
        {([[-250, -232, 300], [-150, -206, 380], [150, -206, 380], [250, -232, 300]] as const).map(([x, y, wait]) => <Pennant key={x} x={x} y={y} color={cue.winnerColor} wait={wait} ms={ms - 400} />)}
        {Array.from({ length: 54 }, (_, i) => {
          const left = i % 2 === 0;
          const s = 7 + 8 * scatter(i, 1);
          const wave = i % 3;
          return (
            <g key={i} transform={`translate(${left ? -300 : 300} 250)`}>
              <g className="casco-victory-burst" style={fly(3000, 350 + wave * 620 + Math.round(180 * scatter(i, 2)), (left ? 1 : -1) * (-130 + 520 * scatter(i, 3)), -240 - 330 * scatter(i, 4), (left ? 1 : -1) * (360 + 620 * scatter(i, 5)), 430)}>
                <polygon points={corners([[-s, -s * 0.5], [s * 0.3, -s * 0.8], [0, s * 0.7]])} fill={pick(paper, i)} /><polygon points={corners([[s * 0.3, -s * 0.8], [s, s * 0.4], [0, s * 0.7]])} fill={pick(paper, i + 2)} />
              </g>
            </g>
          );
        })}
      </svg>
      <Stamp title="HARBOR VICTORY!" line={`${cue.winnerName} · ${cue.vp} points`} theme={BRASS} ms={ms} chip={cue.winnerColor} low />
    </>
  );
}

const bannerMs = (cue: CascoVfxCue | null): number => (cue ? CASCO_VFX_MS[cue.kind] : 0);

/**
 * Laid over the board's container, which must be positioned. It is out of the flow and clipped to that box, so it can
 * never shift the page. It clears itself, and passing null clears it at once. Cues that belong to the board pass it by.
 */
export function CascoBannerVfxOverlay({ activeBanner }: { activeBanner: CascoVfxCue | null }) {
  const on = useCascoVfx();
  const key = activeBanner ? cueKey(activeBanner) : null;
  const playing = usePlaying(key, bannerMs(activeBanner));
  if (!on || !playing || !activeBanner) return null;
  const shown = ((): ReactNode => {
    switch (activeBanner.kind) {
      case 'dice_roll': return <DiceRoll cue={activeBanner} />;
      case 'seven_raid': return <SevenRaid cue={activeBanner} />;
      case 'award': return <Award cue={activeBanner} />;
      case 'dev_card': return <DevCard cue={activeBanner} />;
      case 'victory': return <Victory cue={activeBanner} />;
      default: return null;
    }
  })();
  return shown && <div key={key} className="casco-vfx casco-vfx-stage pointer-events-none" aria-hidden>{shown}</div>;
}
