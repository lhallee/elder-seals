/**
 * Bespoke woodcut art for Elder Seals. Every figure is drawn around (0,0) in a
 * 64-unit field so it nests inside the board SVG and inside HTML cards alike.
 * Mount <SharedSvgDefs /> once per page: gradients and hatches are shared by id.
 *
 * Almost everything here holds still. Only the acting investigator's ring, one rune ring on each open
 * Gate and one slow breath on each Shoggoth move, by transform and opacity alone, and only on the board.
 */
import type { CSSProperties, ReactNode } from 'react';
import { INVESTIGATORS, TOWNS } from '../engine/catalog';
import type { InvestigatorId, LocationId, OldOneId, RelicId, SanityDieFace, TownId } from '../engine/types';

export { MaineNauticalBackdropSvg } from './MaineNauticalBackdrop';

export interface ArtProps {
  readonly size?: number;
  /** Centre position when nested in a parent SVG. */
  readonly cx?: number;
  readonly cy?: number;
  readonly className?: string;
  readonly style?: CSSProperties;
  readonly title?: string;
}

const INK = '#241b13';
const BONE = '#f1e8d3';
const BRASS = '#d9b563';

export const TOWN_SECONDARY: Readonly<Record<TownId, string>> = {
  portland: '#8a3c2d',
  bangor: '#7c5838',
  eastport: '#1f5557',
  bar_harbor: '#3b4d6b',
};

/** Art placed by its centre is standing on the board. Anywhere else it is a picture, and a picture keeps still. */
const onBoard = (p: ArtProps) => p.cx !== undefined;

function Art({ size = 48, cx, cy, className, style, title, children, box = 64 }: ArtProps & { children: ReactNode; box?: number }) {
  const nested = cx !== undefined && cy !== undefined;
  return (
    <svg
      viewBox={`${-box / 2} ${-box / 2} ${box} ${box}`}
      width={size}
      height={size}
      {...(nested ? { x: cx - size / 2, y: cy - size / 2 } : {})}
      className={className}
      style={{ overflow: 'visible', flexShrink: 0, ...style }}
      strokeLinecap="round"
      strokeLinejoin="round"
      {...(title ? { role: 'img', 'aria-label': title } : { 'aria-hidden': true })}
    >
      {children}
    </svg>
  );
}

export function SharedSvgDefs() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden>
      <defs>
        <linearGradient id="es-brass" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#fbe9b4" /><stop offset=".3" stopColor="#c69c49" /><stop offset=".55" stopColor="#7c5e28" />
          <stop offset=".75" stopColor="#dcb865" /><stop offset="1" stopColor="#5c451b" />
        </linearGradient>
        <radialGradient id="es-parch" cx=".4" cy=".32" r=".8">
          <stop offset="0" stopColor="#f8f0dd" /><stop offset=".6" stopColor="#e2d3b3" /><stop offset="1" stopColor="#b99f6f" />
        </radialGradient>
        <radialGradient id="es-iron" cx=".4" cy=".3" r=".85">
          <stop offset="0" stopColor="#4a4a4b" /><stop offset=".55" stopColor="#25272b" /><stop offset="1" stopColor="#0e0f12" />
        </radialGradient>
        <radialGradient id="es-ember" cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor="#fff3c2" /><stop offset=".35" stopColor="#ffb547" stopOpacity=".95" /><stop offset="1" stopColor="#ff6b1a" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="es-robe" x1="0" y1="0" x2=".6" y2="1">
          <stop offset="0" stopColor="#d23f50" /><stop offset=".45" stopColor="#8d1f31" /><stop offset="1" stopColor="#3d0b18" />
        </linearGradient>
        <radialGradient id="es-shog" cx=".38" cy=".28" r=".85">
          <stop offset="0" stopColor="#9be0b4" /><stop offset=".32" stopColor="#3f8a78" /><stop offset=".7" stopColor="#1b4150" /><stop offset="1" stopColor="#0b1526" />
        </radialGradient>
        <radialGradient id="es-shog-limb" gradientUnits="userSpaceOnUse" cx="0" cy="3" r="35">
          <stop offset=".25" stopColor="#4aa48a" /><stop offset=".62" stopColor="#1f5f62" /><stop offset=".9" stopColor="#0d2433" />
        </radialGradient>
        <radialGradient id="es-shog-sheen" cx=".76" cy=".62" r=".5">
          <stop offset="0" stopColor="#b05cff" stopOpacity=".55" /><stop offset=".55" stopColor="#5a3fd0" stopOpacity=".26" /><stop offset="1" stopColor="#2a2a80" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="es-shog-pool" cx=".5" cy=".5" r=".5">
          <stop offset=".3" stopColor="#020a10" stopOpacity=".85" /><stop offset=".72" stopColor="#04212a" stopOpacity=".62" /><stop offset=".86" stopColor="#5fe3b6" stopOpacity=".4" /><stop offset="1" stopColor="#5fe3b6" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="es-shog-eye" cx=".45" cy=".55" r=".6">
          <stop offset="0" stopColor="#fff6a8" /><stop offset=".42" stopColor="#ffb321" /><stop offset=".8" stopColor="#e2401c" /><stop offset="1" stopColor="#8d0f1a" />
        </radialGradient>
        <radialGradient id="es-shog-maw" cx=".5" cy=".5" r=".6">
          <stop offset="0" stopColor="#090107" /><stop offset=".55" stopColor="#3d0614" /><stop offset="1" stopColor="#8a1426" />
        </radialGradient>
        <radialGradient id="es-rift" cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor="#ffe3f2" /><stop offset=".16" stopColor="#ff6f91" /><stop offset=".42" stopColor="#a32a5c" /><stop offset=".74" stopColor="#4b2286" /><stop offset="1" stopColor="#150a2b" />
        </radialGradient>
        <radialGradient id="es-seal" cx=".4" cy=".32" r=".8">
          <stop offset="0" stopColor="#8ff0c6" /><stop offset=".45" stopColor="#2c8c6e" /><stop offset="1" stopColor="#0c3a2e" />
        </radialGradient>
        <radialGradient id="es-granite" cx=".4" cy=".3" r=".85">
          <stop offset="0" stopColor="#f0f3f4" /><stop offset=".5" stopColor="#a5b0b6" /><stop offset="1" stopColor="#56636c" />
        </radialGradient>
        <radialGradient id="es-halo-ward" cx=".5" cy=".5" r=".5">
          <stop offset=".45" stopColor="#d7fff0" stopOpacity=".75" /><stop offset="1" stopColor="#54c8a0" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="es-halo-red" cx=".5" cy=".5" r=".5">
          <stop offset=".42" stopColor="#ff3049" stopOpacity=".92" /><stop offset="1" stopColor="#c1122c" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="es-obsidian" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#54506a" /><stop offset=".4" stopColor="#211e2d" /><stop offset="1" stopColor="#08070d" />
        </linearGradient>
        <linearGradient id="es-gold-art" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#ffe6a3" /><stop offset=".5" stopColor="#f0a44c" /><stop offset="1" stopColor="#d3453f" />
        </linearGradient>
        <pattern id="es-hatch" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(38)">
          <path d="M0 0V3" stroke={INK} strokeWidth=".8" opacity=".55" />
        </pattern>
        <pattern id="es-hatch-light" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(-42)">
          <path d="M0 0V3" stroke="#fff6dc" strokeWidth=".7" opacity=".4" />
        </pattern>
      </defs>
    </svg>
  );
}

/* ----------------------------------- Towns ----------------------------------- */

const TOWN_SCENE: Readonly<Record<TownId, ReactNode>> = {
  portland: (
    <>
      <path d="M-24 17h48M-22 21h44" stroke={INK} strokeWidth="1.6" />
      <path d="M-21 17V3q8.5-10 17 0v14M-17 17V5q4.5-5 9 0v12" fill="none" stroke={INK} strokeWidth="2" />
      <path d="M-21 3-12.500-6-4 3" fill="#8a3c2d" stroke={INK} strokeWidth="1.500" />
      <path d="M4 17 7-9h9l3 26z" fill={BONE} stroke={INK} strokeWidth="1.800" />
      <path d="M5.500 6h12M6.400-2h10M4.700 12h14" stroke="#8a3c2d" strokeWidth="2.200" />
      <path d="M6-9h11l-2.500-3v-5h-6v5z" fill={INK} /><path d="M8-17l3.500-4 3.500 4z" fill="#8a3c2d" stroke={INK} strokeWidth="1.200" />
      <circle cx="11.500" cy="-14.500" r="1.700" fill="#ffd76f" />
      <path d="M18-15l7-3M18.500-13.500h8M5-15l-7-3M4.500-13.500h-8" stroke="#ffe39a" strokeWidth="1.400" />
      <path d="M-20 25q5-3 10 0t10 0 10 0 10 0" fill="none" stroke={INK} strokeWidth="1.200" />
    </>
  ),
  bangor: (
    <>
      <path d="M0-24 5-15H2.500L8-6H4.500L12 5H-12L-4.500-6H-8L-2.500-15H-5z" fill="#1c4a36" stroke={INK} strokeWidth="1.500" />
      <path d="M0-20V4M1-14l3 2M1-6l5 3M-1-10l-3 2M-1-2l-5 3" stroke="#9fd0b0" strokeWidth=".9" />
      <path d="M-17-9l4 7h-2.500l5 10h-13l5-10H-21zM17-9l4 7h-2.500l5 10h-13l5-10H13z" fill="#26593f" stroke={INK} strokeWidth="1.300" />
      <rect x="-2" y="5" width="4" height="6" fill="#7c5838" stroke={INK} strokeWidth="1" />
      <circle cy="17" r="8" fill="#d8c8a6" stroke={INK} strokeWidth="1.500" />
      <path d="M0 9l2 2 3.500-1L6 13l3 2-1.500 3 1 3.500-3.500.500L3 25.500 0 24l-3 1.500-2-3-3.500-.500 1-3.500L-9 15l3-2 .5-3L-2 11z" fill="none" stroke={INK} strokeWidth="1.300" />
      <circle cy="17" r="2.200" fill={INK} />
      <path d="M-24 14h13M11 14h13M-22 19h11M11 19h11" stroke="#7c5838" strokeWidth="2.200" />
    </>
  ),
  eastport: (
    <>
      <path d="M-20-1V-13h15v12M-20-13l7.500-6 7.500 6" fill="#d8c8a6" stroke={INK} strokeWidth="1.500" />
      <path d="M-17-9h3v4h-3zM-11-9h3v4h-3z" fill={INK} /><path d="M-7-16v-6h3v9" fill="#1f5557" stroke={INK} strokeWidth="1.200" />
      <path d="M-18-1v7M-12.500-1v7M-7-1v7" stroke={INK} strokeWidth="1.800" />
      <path d="M12-22v24M6-15h12M12-22a3 3 0 1 0 .01 0M3-5q1 9 9 9t9-9M3-5l-1 5M21-5l1 5" fill="none" stroke={INK} strokeWidth="2.200" />
      <g fill="none" stroke="#1f5557" strokeWidth="2">
        <path d="M-24 11q12-8 24-5t22 6-6 11-20 2-14-7 9-7 16 1 2 6-7 2" />
        <path d="M-22 22q8 6 21 6t22-7" stroke={INK} strokeWidth="1.300" />
      </g>
      <circle cx="1" cy="16.500" r="1.800" fill={INK} />
    </>
  ),
  bar_harbor: (
    <>
      <path d="M-25 12-21-6-15-3-11-15-3-11 1 2 9 4 12 12z" fill="#7f8ea8" stroke={INK} strokeWidth="1.700" />
      <path d="M-20-2l2 11M-14-1l3 10M-10-11l3 9M-5-8l2 14M2 5l2 6M-17 8h6M-6 2h5" stroke={INK} strokeWidth="1.100" />
      <path d="M-9-15h7v-7h-7z" fill={BONE} stroke={INK} strokeWidth="1.400" /><path d="M-10-22h9l-4.500-4.500z" fill="#3b4d6b" stroke={INK} strokeWidth="1.200" />
      <circle cx="-5.500" cy="-18.500" r="1.800" fill="#ffd76f" /><path d="M0-19l25-6M0-17l26 3" stroke="#ffe39a" strokeWidth="1.700" />
      <path d="M12 8q2-14 12-12-6 2-4 7 3-3 6-1" fill={BONE} stroke={INK} strokeWidth="1.400" />
      <path d="M-26 15q5-5 9 0t9 0 9 0 9 0 9 0 6-2M-22 20q5-5 9 0t9 0 9 0 9 0 8 0M-15 25q5-4 8 0t8 0 8 0" fill="none" stroke="#3b4d6b" strokeWidth="1.900" />
    </>
  ),
};

export function TownEmblemSvg({ town, bare, ...props }: ArtProps & { town: TownId; bare?: boolean }) {
  const { accentHex, name } = TOWNS[town];
  return (
    <Art title={`${name} crest`} {...props} box={66}>
      {!bare && (
        <>
          <path d="M-29-28Q0-35 29-28V4Q28 24 0 32-28 24-29 4z" fill="url(#es-brass)" stroke={INK} strokeWidth="1.200" />
          <path d="M-26-25Q0-31.500 26-25V4Q25 21.500 0 29-25 21.500-26 4z" fill={accentHex} stroke={INK} strokeWidth="1" />
          <path d="M-23-22.500Q0-28.500 23-22.500V4Q22 19 0 26-22 19-23 4z" fill="url(#es-parch)" stroke={TOWN_SECONDARY[town]} strokeWidth="1.300" />
        </>
      )}
      <g transform={bare ? 'scale(1.08)' : 'translate(0 -1) scale(.78)'}>{TOWN_SCENE[town]}</g>
    </Art>
  );
}

/** One-line engraving for each of the 24 places, drawn in a ±11 field. */
export const LOCATION_GLYPH: Readonly<Record<LocationId, string>> = {
  union_station: 'M-10 8H10M-9 8V-2Q0-13 9-2V8M-5 8V1Q0-5 5 1V8M0-8V-11M-9-2H9',
  observatory_hill: 'M-9 9H9M-7 9V1H7V9M-7 1Q-6-8 0-8T7 1M1-8L8-12 10-9 3-4M-2 9V5H2V9',
  old_port_precinct: 'M-9 9H9V-3H-9ZM-10-3L0-10 10-3M-5 9V1M0 9V1M5 9V1M-2-5H2',
  portland_head_light: 'M-4 9L-2-5H2L4 9ZM-3-5V-9H3V-5M-5-7L-10-9M5-7L10-9',
  custom_house_lodge: 'M-9 9H9M-7 9V-1M-2.500 9V-1M2.500 9V-1M7 9V-1M-9-1H9L0-9ZM0-6A1.500 1.500 0 1 0 .01-3',
  munjoy_wharf: 'M-10 3H10M-7 3V9M0 3V9M7 3V9M-6 3V-4H4V3M-7-4L-1-9 5-4M7 0V-9L10-6',
  kenduskeag_cafe: 'M-9 4H9M-6 4V-4H2V4M2-1H7V4M-5-4V-9H-2V-4M-5 7A2 2 0 1 0-1 7 2 2 0 1 0-5 7M3 7A2 2 0 1 0 7 7 2 2 0 1 0 3 7',
  sawmill_ruins: 'M0-8L3-5 7-6 6-2 9 1 5 3 5 7 1 6-2 9-4 5-8 5-7 1-9-2-5-4-4-8Z',
  cedar_chapel: 'M-7 9V0L0-5 7 0V9ZM0-5V-11M-2-9H2M-2 9V4Q0 1 2 4V9',
  penobscot_inn: 'M-9 9V-3L0-9 9-3V9ZM-6 0H-2V4H-6ZM2 0H6V4H2ZM-1 9V6H2V9M5-6V-10H8V-4',
  timber_homestead: 'M-10 9H4V0L-3-5-10 0ZM-5 9V4H-1V9M7 9V-3M7-3L3 3M7-3L11 3M7-8L4-2M7-8L10-2',
  caribou_bog: 'M-10 7Q-5 4 0 7T10 7M-7 3V-6M-5 4V-9M4 4Q3-3 0-6M4 4V-8M4-2Q8-3 9-7M-8-6H-6M-6-9H-4',
  quoddy_shipyard: 'M-10 2Q-7 9 0 9T10 2ZM-6 2V-8M-6-7L3-2M3 2V-4M7 2L10-6',
  passamaquoddy_infirmary: 'M-9 9V-4H9V9ZM-3-1H3M0-4V2M-5-4V-9H5V-4M-2 9V5H2V9',
  sardine_cannery: 'M-10 9V-1L-4-5V-1L2-5V-1L8-5V9ZM5-4V-11H8V-5M-7 3H-4M-1 3H2',
  old_sow_promenade: 'M-10-2Q0-10 9-3T1 6-6 1 2-2 3 2M-10 9H10M-6 9V6M0 9V7M6 9V5',
  tidewater_curios: 'M-8 9V-3H8V9ZM-10-3L-8-8H8L10-3M-5 0H0V5H-5ZM3 9V1H6V9',
  tidal_wharves: 'M-10 0H10M-8 0V9M-3 0V9M3 0V9M8 0V9M-6 0V-6H-1V0M1 0V-4H5V0M-10 5H10',
  acadia_pines: 'M0-11L5-3H2L7 5H-7L-2-3H-5ZM0 5V9M-9-2L-6 3M9-2L6 3M-10 9H10',
  jordan_pond_lodge: 'M-10 3L0-8 10 3M-7 1V7H7V1M-2 7V2H2V7M-10 10Q-5 7 0 10T10 10',
  harbor_fish_market: 'M-9 0Q-3-7 4 0 -3 7-9 0M4 0L10-5V5ZM-5-1H-4.900M-1-4Q1 0-1 4',
  thunder_hole_wharf: 'M-10 9L-8-5-4-2-2 9M2 9Q0-1 5-3T3-10M6 9Q6 2 10 1M-10 9H10',
  criterion_theater: 'M-8-7Q-4-4 0-7V0Q-1 5-4 5T-8 0ZM-6-2H-5M-3-2H-2M-6 1Q-4 3-2 1M2-3Q5-5 9-3V3Q8 8 5 8T2 4M4 5Q6 3 7 5',
  bass_harbor_light: 'M-10 9L-6 3 0 4 4 9M-4 3V-5H2V3M-5-5H3L-1-9ZM5-4L10-6M5-2H10M6 9Q8 7 10 9',
};

/* ---------------------------------- Threats ---------------------------------- */

function CultistFigure() {
  return (
    <g>
      <ellipse cy="27" rx="17" ry="4" fill="#000" opacity=".4" />
      <path d="M0-28C-10-26-13-15-12-7-19 1-20 15-20 27Q-10 23 0 27 10 23 20 27 20 13 12-7 13-16 8-24 5-28 0-28z" fill="url(#es-robe)" stroke="#1d050b" strokeWidth="2" />
      <path d="M-13 24Q-13 6-9-3M-5 24Q-5 9-3 2M11 24Q11 8 8-1M5 24Q5 12 4 6" fill="none" stroke="#2a0810" strokeWidth="1.400" />
      <path d="M-10-21Q-14-12-13-6M-16 10-18 22" stroke="#f3909a" strokeWidth="1.300" fill="none" opacity=".8" />
      <path d="M0-22C-7-20-8-12-7-7-3-2 4-2 7-7 8-13 6-20 0-22z" fill="#0a0407" stroke="#2a0810" strokeWidth="1" />
      <path d="M-4.500-11.500l3 1M4.500-11.500l-3 1" stroke="#ffcf5e" strokeWidth="2" />
      <path d="M-12-2Q0 5 12-2" fill="none" stroke={BRASS} strokeWidth="1.700" />
    </g>
  );
}

function CultistLantern() {
  return (
    <g transform="translate(15 8)">
      <circle r="13" fill="url(#es-ember)" />
      <path d="M-3.500-6Q0-11 3.500-6M-4-5h8l1 10h-10z" fill="none" stroke="#19100a" strokeWidth="1.800" />
      <rect x="-2.500" y="-3" width="5" height="7" rx="1.500" fill="#ffe08a" />
    </g>
  );
}

/** 1-3 hooded figures. Three stand shoulder to shoulder in a crimson halo, and the board pulses a ring beneath them. */
export function CultistTokenSvg({ count = 1, ...props }: ArtProps & { count?: number }) {
  const n = Math.max(1, Math.min(3, count));
  return (
    <Art title={`${n} Cultist${n > 1 ? 's' : ''}`} size={36} {...props}>
      {n === 3 && (
        <>
          <circle r="46" fill="url(#es-halo-red)" opacity=".85" />
          <circle r="36" fill="none" stroke="#c8102e" strokeWidth="3.500" />
          <circle r="36" fill="none" stroke="#ffd0d0" strokeWidth="2.400" strokeDasharray="9 5" />
        </>
      )}
      {n === 3 && <g transform="translate(0 -9) scale(.72)"><CultistFigure /></g>}
      {n >= 2 && <g transform={n === 3 ? 'translate(-14 4) scale(.76)' : 'translate(-11 -3) scale(.8)'}><CultistFigure /></g>}
      <g transform={n === 1 ? 'scale(.98)' : n === 2 ? 'translate(9 4) scale(.84)' : 'translate(12 6) scale(.8)'}>
        <CultistFigure /><CultistLantern />
      </g>
      {n > 1 && (
        <g transform="translate(-22 -21)">
          <circle r="10" fill={n === 3 ? '#e02740' : '#2b0a12'} stroke="#ffe7b0" strokeWidth="2" />
          <text y="5" textAnchor="middle" fontSize="14.500" fontWeight="600" fill="#fff3d6" fontFamily="var(--font-mono)">{n}</text>
        </g>
      )}
    </Art>
  );
}

/** A limb drawn through these points, thick at the body and drawn out to a curling tip. */
function tentacle(points: readonly (readonly [number, number])[], girth: number): string {
  const at = (i: number) => points[Math.max(0, Math.min(points.length - 1, i))]!;
  const spine: [number, number][] = [];
  for (let i = 0; i < points.length - 1; i += 1) {
    for (let k = 0; k < 5; k += 1) {
      const t = k / 5;
      const along = (d: 0 | 1) => 0.5 * (2 * at(i)[d] + (at(i + 1)[d] - at(i - 1)[d]) * t + (2 * at(i - 1)[d] - 5 * at(i)[d] + 4 * at(i + 1)[d] - at(i + 2)[d]) * t * t + (3 * at(i)[d] - at(i - 1)[d] - 3 * at(i + 1)[d] + at(i + 2)[d]) * t ** 3);
      spine.push([along(0), along(1)]);
    }
  }
  spine.push([...at(points.length - 1)]);
  const side = (sign: 1 | -1) => spine.map(([x, y], i) => {
    const [p, q] = [spine[Math.max(0, i - 1)]!, spine[Math.min(spine.length - 1, i + 1)]!];
    const length = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
    const half = 0.15 + (girth / 2) * (1 - i / (spine.length - 1)) ** 0.9;
    return `${(x - (sign * half * (q[1] - p[1])) / length).toFixed(1)} ${(y + (sign * half * (q[0] - p[0])) / length).toFixed(1)}`;
  });
  return `M${[...side(1), ...side(-1).reverse()].join('L')}Z`;
}

/** No two limbs alike: the thing never settles on a shape. */
const LIMBS: readonly { readonly path: string; readonly spine: readonly (readonly [number, number])[] }[] = ([
  [[[-6, -8], [-12, -17], [-14, -25], [-8, -31], [-1, -29], [0, -24], [-4, -23]], 10],
  [[[8, -8], [11, -18], [17, -27], [26, -31], [32, -27], [30, -21], [26, -23]], 11],
  [[[-10, 4], [-22, 5], [-29, -2], [-31, -13], [-26, -22], [-19, -21], [-19, -15], [-23, -14]], 12],
  [[[10, 5], [23, 6], [30, -1], [32, -10], [27, -16], [22, -12]], 11.5],
  [[[-10, 14], [-21, 15], [-29, 11], [-33, 16], [-31, 24], [-25, 25], [-25, 21]], 9.5],
  [[[10, 15], [21, 17], [28, 11], [33, 15], [32, 24], [25, 28], [22, 23]], 10],
  [[[-9, 19], [-15, 25], [-22, 28], [-27, 31]], 7],
  [[[7, 20], [13, 26], [19, 30], [25, 31]], 7],
] as [[number, number][], number][]).map(([spine, girth]) => ({ spine, path: tentacle(spine, girth) }));

const SHOGGOTH_BODY = 'M-20 19C-26 13-24 4-19 0-23-9-15-18-8-16-7-23 7-26 12-18 20-20 26-9 21-1 28 7 24 20 16 20 11 28 2 28-3 24-10 29-20 26-20 19z';
const SHOGGOTH_OUTLINE = `${LIMBS.map((l) => l.path).join('')}${SHOGGOTH_BODY}`;
const SUCKERS = LIMBS.map(({ spine }) => `M${spine.slice(1, -1).map((p) => p.join(' ')).join('L')}`).join('');

/** Where each eye opens, how wide, and how far its slit leans. */
const EYES: readonly (readonly [number, number, number, number])[] = [[-8.500, -4, 6.8, 20], [7.500, -6.500, 5.400, -22], [15.500, 3, 3.600, -28], [0.500, 3.500, 3, 6], [-16.800, 5.500, 2.700, 28], [1, -16, 3, 8], [-9.500, -13.500, 1.900, 14], [16, -11, 2.200, -18]];

/** A heap of eyes and teeth on a pool of its own dark, ringed in sea-foam so it stands off parchment and deep water alike. */
export function ShoggothTokenSvg({ count = 1, ...props }: ArtProps & { count?: number }) {
  return (
    <Art title={`${count} Shoggoth${count > 1 ? 's' : ''}`} size={42} {...props}>
      <circle r="33" fill="url(#es-shog-pool)" />
      <ellipse cy="26" rx="28" ry="5.500" fill="#02060a" opacity=".6" />
      <g className={onBoard(props) ? 'a-breathe' : undefined}>
        <path d={SHOGGOTH_OUTLINE} fill="none" stroke="#9ff5d2" strokeWidth="4.400" opacity=".75" />
        <path d={SHOGGOTH_OUTLINE} fill="#03090f" stroke="#03090f" strokeWidth="2.600" />
        {LIMBS.map(({ path }) => <path key={path} d={path} fill="url(#es-shog-limb)" />)}
        <path d={SUCKERS} fill="none" stroke="#b9f7d8" strokeWidth="1.500" strokeDasharray=".1 3.600" opacity=".7" />
        <path d={SHOGGOTH_BODY} fill="url(#es-shog)" stroke="#03090f" strokeWidth="2" />
        <path d={SHOGGOTH_BODY} fill="url(#es-shog-sheen)" />
        <path d="M-20-6q0-6 5-8M-5-18q4-5 10-4M19-14q4 4 2 9M-22 13q0 6 4 9M23 8q2 5-1 8" fill="none" stroke="#cffbe2" strokeWidth="1.400" opacity=".8" />
        <path d="M11 19l6-5M14 21l7-6M18 21l5-4M-22 8l4 4M-22 3l3 3M20-2l3 3" fill="none" stroke="#03090f" strokeWidth="1.100" opacity=".7" />
        {EYES.map(([x, y, r, lean]) => (
          <g key={`${x},${y}`} transform={`translate(${x} ${y}) rotate(${lean})`}>
            <circle r={r + 1.300} fill="#03090f" /><circle r={r} fill="url(#es-shog-eye)" />
            <ellipse rx={r * 0.17} ry={r * 0.84} fill="#0d0204" />
            <path d={`M${-r - 0.8} ${-r * 0.34}Q0 ${-r * 1.02} ${r + 0.8} ${-r * 0.34}L${r * 0.8} ${-r - 0.6}H${-r * 0.8}Z`} fill="#0b2a30" />
            {r > 3 && <circle cx={-r * 0.36} cy={-r * 0.14} r={r * 0.15} fill="#fffbe0" />}
          </g>
        ))}
        <path d="M-19 8.500Q-10 9 0 10.500 10 8 19.500 6.500 19 18 10 23.500 0 27-10 24.500-18.500 19-19 8.500z" fill="url(#es-shog-maw)" stroke="#03090f" strokeWidth="1.800" />
        <path d="M-18 9.300L-15 14.200-13 9.800-9 19.500-6 10.300-3.500 14.500-1 10.700 2.500 17 4.500 10 9.500 20.500 11.500 8.900 14.300 13.800 16 7.800 17.600 10.500 18.600 7.200 9.500 8.600 0 10.800-9.500 9.400z" fill="#fbf3d6" stroke="#03090f" strokeWidth=".5" />
        <path d="M-15.500 20L-13.500 15.500-11.300 22.300-6.500 17.500-4.500 24.300-.5 19 2 24.700 6 17.900 8 23 13 15.800 14 19.800 9.500 23 0 26-9 23.900z" fill="#e9dcb4" stroke="#03090f" strokeWidth=".5" />
      </g>
      {count > 1 && (
        <g transform="translate(23 -23)"><circle r="10" fill="#0b2f33" stroke="#ffe7b0" strokeWidth="2.400" /><text y="5" textAnchor="middle" fontSize="14.500" fontWeight="700" fill="#fff3d6" fontFamily="var(--font-mono)">{count}</text></g>
      )}
    </Art>
  );
}

/* -------------------------------- Investigators -------------------------------- */

const ROLE_ART: Readonly<Record<InvestigatorId, ReactNode>> = {
  investigator: (
    <>
      <path d="M-13-6Q-9-16 0-15T13-6L17-3Q0 3-17-3z" fill={INK} /><path d="M-12.500-6Q0-2 12.500-6" stroke="#c8a24f" strokeWidth="2.200" fill="none" />
      <circle cx="-3" cy="7" r="7" fill="#dff1ee" stroke={INK} strokeWidth="2.600" /><path d="M2 12l9 7" stroke={INK} strokeWidth="4" /><path d="M-7 5q2-3 5-3" stroke="#7fa8a4" strokeWidth="1.500" fill="none" />
    </>
  ),
  physician: (
    <>
      <path d="M-14-3H14V14H-14z" fill="#4a2c1b" stroke={INK} strokeWidth="2" /><path d="M-6-3V-9H6V-3" fill="none" stroke={INK} strokeWidth="2.800" />
      <path d="M-14 3H14" stroke="#c8a24f" strokeWidth="1.400" /><circle cy="6" r="6" fill={BONE} stroke={INK} strokeWidth="1.300" /><path d="M0 2V10M-4 6H4" stroke="#a12b3d" strokeWidth="2.800" />
      <path d="M-9-16q4 6 9 0t9 0" fill="none" stroke={INK} strokeWidth="1.700" />
    </>
  ),
  chauffeur: (
    <>
      <circle r="15" fill="none" stroke={INK} strokeWidth="4.500" /><circle r="15" fill="none" stroke="#8c6236" strokeWidth="1.500" />
      <path d="M0-13V0M0 0L-12 8M0 0L12 8" stroke={INK} strokeWidth="3.600" /><circle r="5" fill="#c8a24f" stroke={INK} strokeWidth="1.800" />
      <path d="M0-3l1 2h2L1.500.500 2 3 0 1.500-2 3-1.500.500-3-1h2z" fill={INK} />
    </>
  ),
  slayer: (
    <>
      <path d="M-14 16L10-11M14 16L-10-11" stroke="#6d4526" strokeWidth="3.600" /><path d="M8-7L17-18 14-5zM-8-7L-17-18-14-5z" fill="#cfd6d8" stroke={INK} strokeWidth="1.700" />
      <path d="M-9 7q9 8 18 0" fill="none" stroke={INK} strokeWidth="1.800" /><circle cy="2" r="3.600" fill="#a12b3d" stroke={INK} strokeWidth="1.500" /><path d="M0 9v8" stroke={INK} strokeWidth="1.600" />
    </>
  ),
  illusionist: (
    <>
      <path d="M-9 1V-15H9V1z" fill={INK} /><path d="M-15 1Q0 7 15 1 0-2-15 1z" fill={INK} stroke={INK} strokeWidth="2" /><path d="M-9-3H9" stroke="#9d72c9" strokeWidth="3" />
      <path d="M-11 9l7-2 3 10-7 2z" fill={BONE} stroke={INK} strokeWidth="1.300" /><path d="M2 7l7 2-3 10-7-2z" fill={BONE} stroke={INK} strokeWidth="1.300" />
      <path d="M5 10l1 2 2 .5-2 1-.5 2-1-2-2-.5 2-1z" fill="#9d72c9" /><circle cx="-6" cy="13" r="1.800" fill="#a12b3d" />
    </>
  ),
  esotericist: (
    <>
      <path d="M-7 17L-4-4H4L7 17z" fill={BONE} stroke={INK} strokeWidth="1.900" /><path d="M-5.500 6h11M-6.500 12h13" stroke="#2f6d49" strokeWidth="2.600" />
      <path d="M-6-4h12v-7H-6z" fill="#ffd76f" stroke={INK} strokeWidth="1.700" /><path d="M-7-11H7L0-17z" fill={INK} /><path d="M-9-8l-9-4M-9-6h-9M9-8l9-4M9-6h9" stroke="#d99b2b" strokeWidth="2" />
    </>
  ),
  correspondent: (
    <>
      <path d="M-14-13H8V15H-14z" fill={BONE} stroke={INK} strokeWidth="1.800" /><path d="M-11-9H5" stroke={INK} strokeWidth="2.800" /><path d="M-11-4H-4M-11 0H-4M-11 4H5M-11 8H5M-11 11H1M-1-4H5V1H-1z" stroke={INK} strokeWidth="1.200" />
      <path d="M17-16Q3-6 1 12 8 7 12 2 17-6 17-16z" fill="#d98a4e" stroke={INK} strokeWidth="1.500" /><path d="M1 13Q8 0 15-12" stroke={INK} strokeWidth="1.200" fill="none" />
    </>
  ),
};

export function InvestigatorPawnSvg({ id, isActive, isInsane, ...props }: ArtProps & { id: InvestigatorId; isActive?: boolean; isInsane?: boolean }) {
  const def = INVESTIGATORS[id];
  return (
    <Art title={`${def.name}${isInsane ? ', insane' : ''}`} size={32} {...props}>
      {isActive && (
        <>
          <circle r="36" fill="none" stroke="#ffe9a8" strokeWidth="3.500" className={onBoard(props) ? 'a-pulse' : undefined} />
          <circle r="33" fill="#ffd76f" opacity=".3" />
        </>
      )}
      <circle r="30" cy="1.500" fill="#000" opacity=".45" />
      <circle r="29.500" fill="url(#es-brass)" stroke="#1b1206" strokeWidth="1.600" />
      {Array.from({ length: 16 }, (_, i) => <path key={i} d={i % 4 ? 'M0-28.500V-26' : 'M0-29V-24.500'} stroke="#2c1f08" strokeWidth={i % 4 ? 1 : 2} transform={`rotate(${i * 22.5})`} />)}
      <circle r="23.500" fill={isInsane ? '#5b3a86' : def.accentHex} stroke="#1b1206" strokeWidth="1.300" />
      <circle r="20.500" fill={isInsane ? '#cdbce6' : 'url(#es-parch)'} />
      <g transform="scale(.93)">{ROLE_ART[id]}</g>
      {isInsane && (
        <g fill="none" opacity=".85">
          <path d="M-13-26-6-12-11-4 0 5-5 15 3 28M-6-12 9-19 14-27M0 5 17 8 28 3M-11-4-27 1" stroke="#1d0838" strokeWidth="3" />
          <path d="M-13-26-6-12-11-4 0 5-5 15 3 28M-6-12 9-19 14-27M0 5 17 8 28 3M-11-4-27 1" stroke="#d6a8ff" strokeWidth="1.300" />
          <circle r="31" stroke="#a76bf2" strokeWidth="3.500" strokeDasharray="13 4 5 6" />
        </g>
      )}
    </Art>
  );
}

/* ------------------------------- Gates and badges ------------------------------- */

const star = (outer: number, inner: number, points = 5) =>
  `M${Array.from({ length: points * 2 }, (_, i) => {
    const r = i % 2 ? inner : outer;
    const a = (i * Math.PI) / points - Math.PI / 2;
    return `${(r * Math.cos(a)).toFixed(2)} ${(r * Math.sin(a)).toFixed(2)}`;
  }).join('L')}Z`;

const RUNES = ['M-2-3V3M-2-1L2-3M-2 2L2 0', 'M0-3V3M-2-1L0-3 2-1', 'M-2 3V-3L2 0-2 1', 'M-2-3L2 3M2-3L-2 3', 'M-2-3V3M2-3V3M-2-2L2 1', 'M0 3V-3M0-2L2 0 0 2'];

function RuneRing({ r, count, color, width = 1.2, scale = 1 }: { r: number; count: number; color: string; width?: number; scale?: number }) {
  return (
    <>
      {Array.from({ length: count }, (_, i) => (
        <path key={i} d={RUNES[i % RUNES.length]} fill="none" stroke={color} strokeWidth={width} transform={`rotate(${(i * 360) / count}) translate(0 ${-r}) scale(${scale})`} />
      ))}
    </>
  );
}

export type GateSigilStatus = 'open' | 'sealed' | 'warded';

export function GateSigilSvg({ status, ...props }: ArtProps & { status: GateSigilStatus }) {
  if (status === 'open') {
    return (
      <Art title="Open Gate" size={52} {...props}>
        <circle r="37" fill="url(#es-rift)" opacity=".5" />
        <circle r="30" fill="#12081f" stroke="url(#es-brass)" strokeWidth="2.500" />
        <circle r="28" fill="url(#es-rift)" />
        <g fill="none" stroke="#ffb3cf" strokeWidth="1.700" opacity=".9">
          {[0, 72, 144, 216, 288].map((a) => <path key={a} d="M0 0Q9-4 9-12T1-20" transform={`rotate(${a})`} />)}
        </g>
        <g className={onBoard(props) ? 'a-spin' : undefined}><circle r="25.500" fill="none" stroke="#e56a96" strokeWidth=".8" /><RuneRing r={22} count={10} color="#ffd9e8" width={1.300} /></g>
        <ellipse rx="4" ry="8.500" fill="#08030f" stroke="#ffd1e4" strokeWidth="1.300" />
        <path d="M-29-7l8 3-4 4 7 3M27-13l-7 5 5 3-8 5" fill="none" stroke="#ffe4f1" strokeWidth="1.300" />
      </Art>
    );
  }
  if (status === 'sealed') {
    return (
      <Art title="Sealed Gate" size={52} {...props}>
        <circle r="31" fill="url(#es-brass)" stroke="#1c1306" strokeWidth="1.600" />
        <circle r="25.500" fill="url(#es-seal)" stroke="#1c1306" strokeWidth="1.500" />
        <g><RuneRing r={28.300} count={12} color="#33240a" width={1.300} scale={0.8} /></g>
        <path d="M0 21V-19M0 13L-13 1M0 13L13 1M0 2L-11-9M0 2L11-9M0-8L-6-15M0-8L6-15" fill="none" stroke="#0c2a20" strokeWidth="5.500" />
        <path d="M0 21V-19M0 13L-13 1M0 13L13 1M0 2L-11-9M0 2L11-9M0-8L-6-15M0-8L6-15" fill="none" stroke="#ffe39a" strokeWidth="2.600" />
      </Art>
    );
  }
  return (
    <Art title="Warded Gate" size={52} {...props}>
      <circle r="46" fill="url(#es-halo-ward)" opacity=".85" />
      <g>{Array.from({ length: 10 }, (_, i) => <path key={i} d="M0-31L1.800-41-1.800-41z" fill="#e9fff6" transform={`rotate(${i * 36})`} />)}</g>
      <circle r="30" fill="url(#es-brass)" stroke="#1c1306" strokeWidth="1.500" /><circle r="26" fill="#14463a" stroke="#1c1306" />
      <path d={star(27, 12.500)} fill="url(#es-granite)" stroke="#1f2a30" strokeWidth="1.800" />
      <path d={star(27, 12.500)} fill="url(#es-hatch)" opacity=".35" />
      <ellipse rx="7.500" ry="4.700" fill="#fff6d5" stroke="#1f2a30" strokeWidth="1.500" /><path d="M0-4.500Q3.500 0 0 4.500-3.500 0 0-4.500z" fill="#d6632b" />
    </Art>
  );
}

function Badge({ children, fill, ...props }: ArtProps & { children: ReactNode; fill: string }) {
  return (
    <Art size={17} {...props}>
      <circle r="30" fill="url(#es-brass)" stroke="#1b1206" strokeWidth="3" /><circle r="23.500" fill={fill} stroke="#1b1206" strokeWidth="1.500" />{children}
    </Art>
  );
}

export const BusStopBadgeSvg = (p: ArtProps) => (
  <Badge title="Bus Stop" fill="#1d3a4d" {...p}>
    <path d="M-15 8V-10Q-15-13-12-13H10Q15-13 16-2V8z" fill="#ffe7ac" stroke="#1b1206" strokeWidth="1.500" /><path d="M-11-9h6v7h-6zM-2-9h6v7h-6zM7-9h3q2 2 2.500 7H7z" fill="#1d3a4d" />
    <circle cx="-8" cy="9" r="4.500" fill="#1b1206" stroke="#ffe7ac" strokeWidth="1.500" /><circle cx="9" cy="9" r="4.500" fill="#1b1206" stroke="#ffe7ac" strokeWidth="1.500" />
  </Badge>
);
export const SanctuaryBadgeSvg = (p: ArtProps) => (
  <Badge title="Sanctuary" fill="#1f6a55" {...p}>
    <path d="M0 15C-17 4-14-11-5-11-1-11 0-7 0-7S1-11 5-11C14-11 17 4 0 15z" fill="#f6ecd2" stroke="#0e2a20" strokeWidth="1.500" /><path d="M0-5V8M-5 1H5" stroke="#a12b3d" strokeWidth="3.500" />
  </Badge>
);
export const StartStationBadgeSvg = (p: ArtProps) => (
  <Badge title="Starting location" fill="#7a2c24" {...p}>
    <path d="M-9-14H9L12 5H-12z" fill="#ffe7ac" stroke="#1b1206" strokeWidth="1.500" /><path d="M-7-10H7V-3H-7z" fill="#7a2c24" /><circle cy="1.500" r="2.800" fill="#1b1206" /><path d="M-12 15L-6 6M12 15L6 6M-11 13H11M-8 9H8" stroke="#ffe7ac" strokeWidth="2.600" />
  </Badge>
);
export const ShoggothMoveIconSvg = (p: ArtProps) => (
  <Art title="Shoggoth move" size={28} {...p}>
    <circle r="29" fill="url(#es-shog)" stroke="url(#es-brass)" strokeWidth="4" />
    <path d="M-19-2Q-7-16 6-9M-19-2Q-7 13 6 6" fill="none" stroke="#f4ffe9" strokeWidth="2.600" /><circle cx="-6" cy="-1.500" r="6.500" fill="#ffe88f" stroke="#0a1420" strokeWidth="1.500" /><ellipse cx="-6" cy="-1.500" rx="1.700" ry="5" fill="#120503" />
    <path d="M7-9L20-1.500 7 6z" fill="#ffe88f" stroke="#0a1420" strokeWidth="1.800" /><path d="M-17 13q5 6 9 0t9 0 8-1" fill="none" stroke="#9be0b4" strokeWidth="2.600" />
  </Art>
);

/* ---------------------------------- Sanity die ---------------------------------- */

const DIE_FACE: Readonly<Record<SanityDieFace, ReactNode>> = {
  blank: <><circle r="11" fill="none" stroke={BONE} strokeWidth="1.800" /><path d="M-16 0Q0-13 16 0 0 13-16 0z" fill="none" stroke={BONE} strokeWidth="2.200" /><circle r="4.200" fill={BONE} /></>,
  lose_1_sanity: <><path d="M-15-2Q-8-15 0-14 14-13 15-1 15 8 7 9V15H-6V9Q-15 8-15-2z" fill={BONE} stroke="#08070d" /><circle cx="-6" cy="0" r="3.500" fill="#15131f" /><circle cx="6.500" cy="0" r="3.500" fill="#15131f" /><path d="M1-14L-2-7 3-4 0 3 3 8" fill="none" stroke="#b03348" strokeWidth="2.200" /></>,
  lose_2_sanity: <><path d="M-17-3Q-11-16-3-15L-5-6 0-1-4 6-1 15H-7V9Q-16 8-17-3zM4-15Q16-13 17-1 17 8 8 9V15H4L2 6 6-1 1-6z" fill={BONE} stroke="#08070d" /><circle cx="-9" cy="0" r="3.300" fill="#e02740" /><circle cx="10" cy="0" r="3.300" fill="#e02740" /><path d="M-19-14l4 4M19-14l-4 4M0-20v4M0 19v-3" stroke="#ff5f74" strokeWidth="2" /></>,
  spawn_2_cultists: <>{[-8.500, 8.500].map((x) => <g key={x} transform={`translate(${x} 0)`}><path d="M0-14Q-8-10-6-2-9 6-9 14H9Q9 5 6-2 8-10 0-14z" fill={BONE} stroke="#08070d" strokeWidth="1.500" /><path d="M0-10Q-4-7-3-2 0 1 3-2 4-7 0-10z" fill="#15131f" /><circle cx="-1.300" cy="-5" r=".9" fill="#e02740" /><circle cx="1.300" cy="-5" r=".9" fill="#e02740" /></g>)}</>,
};

export function SanityDieSvg({ face, rolling, ...props }: ArtProps & { face: SanityDieFace; rolling?: boolean }) {
  const hot = face === 'lose_2_sanity' || face === 'spawn_2_cultists';
  return (
    <Art title="Sanity Die" size={84} {...props} box={74}>
      <ellipse cy="33" rx="25" ry="4.500" fill="#000" opacity=".5" />
      <g key={`${face}-${rolling}`} className={rolling ? 'a-tumble-loop' : 'a-tumble'}>
        <path d="M-26-22L-19-30H31L25-22zM25-22L31-30V20L25 28z" fill="#3a3548" stroke="#08070d" strokeWidth="1.600" /><path d="M25-22L31-30V20L25 28z" fill="#0f0d17" />
        <rect x="-27" y="-23" width="52" height="52" rx="7" fill="url(#es-obsidian)" stroke="#d8c8a6" strokeWidth="2.200" />
        <rect x="-23" y="-19" width="44" height="44" rx="4" fill="none" stroke={hot ? '#de4c60' : '#8f7fb8'} strokeWidth="1" strokeDasharray="4 2.500" />
        <path d="M-20-12Q-18-17-12-17M-24-20L19-20" stroke="#fff" strokeWidth="1.500" opacity=".35" fill="none" />
        <g transform="translate(-1 3)">{DIE_FACE[face]}</g>
      </g>
    </Art>
  );
}

/* ------------------------------------ Relics ------------------------------------ */

const RELIC_ART: Readonly<Record<RelicId, ReactNode>> = {
  beacon_lamp: <><circle cy="2" r="24" fill="#9fdcf0" opacity=".35" /><path d="M-8-15Q0-28 8-15" fill="none" stroke={INK} strokeWidth="2.200" /><path d="M-10-15H10L7-9H-7zM-12 18H12L9 11H-9z" fill="#b08a3f" stroke={INK} strokeWidth="1.700" /><path d="M-8-9H8L10 11H-10z" fill="#e9f8fb" stroke={INK} strokeWidth="1.800" /><path d="M-3-9V11M3-9V11" stroke={INK} strokeWidth="1.100" /><path d="M0-6Q7 2 3 7 0 10-3 7-6 2 0-6z" fill="#3f9fc9" stroke={INK} strokeWidth="1.200" /><path d="M-15 1H-24M-14-8L-22-14M15 1H24M14-8L22-14M-14 10L-21 15M14 10L21 15" stroke="#2f7a9c" strokeWidth="2" /></>,
  scrimshaw_idol: <><path d="M-7 21Q-14 5-9-9-7-22 2-23 10-20 9-8 15 4 8 21z" fill="#fbf3df" stroke={INK} strokeWidth="2" /><path d="M7-10Q12 5 6 20H1Q8 4 4-9z" fill="url(#es-hatch)" /><ellipse cx="-3.500" cy="-10" rx="2.700" ry="4" fill={INK} /><ellipse cx="4.500" cy="-10" rx="2.200" ry="3.600" fill={INK} /><path d="M-4-1Q0 3 4-1M-9 6Q0 11 10 5M-9 10Q0 15 10 9M-3 13V19M3 13V19" fill="none" stroke={INK} strokeWidth="1.500" /><path d="M-9-9Q-20-6-18 5M9-8Q19-5 18 6" fill="none" stroke={INK} strokeWidth="2.200" /></>,
  granite_fetish: <><path d="M-15 20V-6Q-14-22 0-23 14-22 15-6V20z" fill="#99a4a8" stroke={INK} strokeWidth="2" /><path d="M5-22Q15-19 15-6V20H7Z" fill="url(#es-hatch)" /><path d="M-10-7Q-6-11-2-7-6-3-10-7zM2-7Q6-11 10-7 6-3 2-7z" fill="#ffe9a5" stroke={INK} strokeWidth="1.500" /><circle cx="-6" cy="-7" r="1.500" fill={INK} /><circle cx="6" cy="-7" r="1.500" fill={INK} /><path d="M0-4V4H-3M-7 10Q0 6 7 10 0 14-7 10z" fill="none" stroke={INK} strokeWidth="1.800" /><path d="M-26 20Q-21 14-17 20M17 20Q21 14 26 20M-27 25H27" fill="none" stroke="#1f5557" strokeWidth="2" /></>,
  bowdoin_folio: <><path d="M0-14Q-12-21-24-15V15Q-12 9 0 16 12 9 24 15V-15Q12-21 0-14z" fill="#f6ecd2" stroke={INK} strokeWidth="2" /><path d="M0-14V16" stroke={INK} strokeWidth="1.700" /><path d="M-20-9Q-12-13-4-8M-20-4Q-12-8-4-3M-20 1Q-12-3-4 2M-20 6Q-12 2-4 7" fill="none" stroke={INK} strokeWidth="1.200" /><circle cx="12" cy="-2" r="7.500" fill="none" stroke="#8a3c2d" strokeWidth="1.600" /><path d="M12-9V5M5-2H19M7-7L17 3M17-7L7 3" stroke="#8a3c2d" strokeWidth="1.100" /><path d="M-24 17Q-12 11 0 19 12 11 24 17" fill="none" stroke="#6b3d1d" strokeWidth="3" /></>,
  granite_ward_stone: <><path d={star(25, 11.500)} fill="#aab4b8" stroke={INK} strokeWidth="2.200" /><path d={star(25, 11.500)} fill="url(#es-hatch)" opacity=".5" /><path d={star(17, 8)} fill="none" stroke={INK} strokeWidth="1.100" /><ellipse rx="8" ry="5" fill="#fff0bd" stroke={INK} strokeWidth="1.700" /><path d="M0-5Q4 0 0 5-4 0 0-5z" fill="#c1492c" /></>,
  mariners_sandglass: <><path d="M-13-22H13M-13 22H13" stroke="#7a4d22" strokeWidth="5" /><path d="M-12-20V20M12-20V20" stroke={INK} strokeWidth="2" /><path d="M-9-19H9Q9-6 1.500 0 9 6 9 19H-9Q-9 6-1.500 0-9-6-9-19z" fill="#e6f1ee" stroke={INK} strokeWidth="1.800" /><path d="M-7.500-16H7.500Q7-8 0-3-7-8-7.500-16z" fill={INK} /><path d="M0 14V-3" stroke={INK} strokeWidth="1.700" strokeDasharray="2 2" /><path d="M-7 18Q0 12 7 18z" fill={INK} /><path d="M19 8V-8M16-4L19-9 22-4M-19 8V-8M-22-4L-19-9-16-4" fill="none" stroke="#a12b3d" strokeWidth="1.700" /></>,
  fresnel_lens: <><path d="M-12-20Q0-26 12-20L15 0 12 20Q0 26-12 20L-15 0z" fill="#bfe3df" stroke={INK} strokeWidth="2" /><path d="M-13-13Q0-19 13-13M-14-6Q0-12 14-6M-14 6Q0 12 14 6M-13 13Q0 19 13 13" fill="none" stroke={INK} strokeWidth="1.600" /><circle r="6.500" fill="#fff3c1" stroke={INK} strokeWidth="1.700" /><ellipse rx="1.800" ry="5" fill={INK} /><path d="M16-4L27-12M17 0H28M16 4L27 12M-16-4L-27-12M-17 0H-28M-16 4L-27 12" stroke="#6e42a8" strokeWidth="1.800" /></>,
  sigil_of_leng: <><circle r="21" fill="#a9a9a4" stroke={INK} strokeWidth="2.200" /><circle r="16.500" fill="#d8d4c6" stroke={INK} strokeWidth="1.200" /><path d="M-10 8Q-14-10 0-10T10 8Q0 15-10 8zM-9-8L9 9M9-8L-9 9" fill="none" stroke={INK} strokeWidth="2.200" /><circle r="3.600" fill="#c1492c" stroke={INK} strokeWidth="1.300" /><path d="M-4-20Q-7-28 0-28T4-20M-15 15L-21 25M-12 17L-14 27M15 15L21 25M12 17L14 27" fill="none" stroke="#7a4d22" strokeWidth="2.500" /></>,
  silver_harbor_key: <><circle cy="-13" r="10" fill="#dfe6e8" stroke={INK} strokeWidth="2.200" /><circle cy="-13" r="5" fill="none" stroke={INK} strokeWidth="1.500" /><path d="M-3-3H3V22H-3z" fill="#dfe6e8" stroke={INK} strokeWidth="1.800" /><path d="M3 9H12V14H8V17H12V22H3z" fill="#dfe6e8" stroke={INK} strokeWidth="1.800" /><path d="M0-18V-8M-5-13H5" stroke={INK} strokeWidth="1.500" /><path d="M-22-16L-14-14M-20-24L-12-19M22-16L14-14M20-24L12-19" stroke="#c4973a" strokeWidth="1.900" /></>,
  fog_bell_chime: <><path d="M-22-20H22" stroke="#7a4d22" strokeWidth="4.500" /><path d="M0-20V-14" stroke={INK} strokeWidth="3" /><path d="M-14 12Q-11 7-10-3-9-14 0-14T10-3Q11 7 14 12z" fill="#c69c49" stroke={INK} strokeWidth="2" /><path d="M4-13Q9-10 9-2 10 7 13 12H6Q7 0 4-13z" fill="url(#es-hatch)" /><path d="M-11 6H11" stroke={INK} strokeWidth="1.300" /><circle cy="16" r="4" fill={INK} /><path d="M-19 0Q-23 7-19 14M19 0Q23 7 19 14M-25-3Q-30 7-25 17M25-3Q30 7 25 17" fill="none" stroke="#2c8c6e" strokeWidth="2" /></>,
  caulked_iron_box: <><path d="M-22-4Q-22-17-12-17H12Q22-17 22-4z" fill="#575c62" stroke={INK} strokeWidth="2" /><path d="M-22-4H22V18H-22z" fill="#6d7278" stroke={INK} strokeWidth="2" /><path d="M-14-17V18M14-17V18" stroke="#b08a3f" strokeWidth="4" /><path d="M6-4H22V18H6z" fill="url(#es-hatch)" /><path d="M-6-8H6V6H-6z" fill="#c69c49" stroke={INK} strokeWidth="1.600" /><circle cy="-2" r="2" fill={INK} /><path d="M0-1V3" stroke={INK} strokeWidth="2" /><path d="M-22-1Q-18 2-16-1T-10-1M10-1Q14 2 16-1T22-1" fill="none" stroke={INK} strokeWidth="2.400" /></>,
  binnacle_mirror: <><circle cy="-4" r="18.500" fill="#c69c49" stroke={INK} strokeWidth="2" /><circle cy="-4" r="14" fill="#d8ecee" stroke={INK} strokeWidth="1.700" /><path d="M-9 2Q-6-4-2-4T4 2M-2-7A3 3 0 1 0-2.010-7" fill="none" stroke={INK} strokeWidth="1.500" /><path d="M3-13L10-6M6-15L12-9" stroke="#fff" strokeWidth="2" /><path d="M0-22V-19M-18-4H-15M18-4H15" stroke={INK} strokeWidth="2.500" /><path d="M-3 14H3L6 24H-6z" fill="#7a4d22" stroke={INK} strokeWidth="1.800" /><path d="M6 5L2-8 10-1z" fill="#a12b3d" stroke={INK} strokeWidth=".8" /></>,
};

export function RelicArtworkSvg({ relicId, ...props }: ArtProps & { relicId: RelicId }) {
  return (
    <Art size={72} {...props}>
      <circle r="29" fill="#fff8e4" opacity=".5" />
      {Array.from({ length: 24 }, (_, i) => <path key={i} d="M0-30V-27" stroke={INK} strokeWidth=".8" opacity=".45" transform={`rotate(${i * 15})`} />)}
      {RELIC_ART[relicId]}
    </Art>
  );
}

/* ---------------------------------- Old Ones ---------------------------------- */

const spider = [-1, 1].flatMap((s) => [`M${s * 5}-3Q${s * 17}-17 ${s * 24}-4`, `M${s * 6} 0Q${s * 20}-8 ${s * 27} 8`, `M${s * 6} 4Q${s * 18} 2 ${s * 22} 18`, `M${s * 4} 8Q${s * 11} 9 ${s * 12} 24`]).join('');

/** Line plates drawn in currentColor so slumbering and awakened states re-ink the same block. */
const OLD_ONE_ART: Readonly<Record<OldOneId, ReactNode>> = {
  cthulhu: <><path d="M-10-6Q-28-24-31-4-26-9-23-2-20-7-17 1-13-3-10 4zM10-6Q28-24 31-4 26-9 23-2 20-7 17 1 13-3 10 4z" fill="currentColor" fillOpacity=".28" strokeWidth="1.700" /><path d="M-12 0Q-15-26 0-28 15-26 12 0 10 6 0 6T-12 0z" fill="currentColor" fillOpacity=".5" strokeWidth="2" /><path d="M-8-9L-2-5-7-3zM8-9L2-5 7-3z" fill="#ffe04d" stroke="none" /><path d="M-9 4Q-16 16-9 24-5 28-4 23M-4 6Q-8 18-2 27M4 6Q8 18 2 27M9 4Q16 16 9 24 5 28 4 23M0 6V22M-6-20Q0-15 6-20M-4-24Q0-20 4-24" fill="none" strokeWidth="2.200" /></>,
  azathoth: <><g>{Array.from({ length: 12 }, (_, i) => <path key={i} d="M0-13Q5-20-2-28" fill="none" strokeWidth="2" transform={`rotate(${i * 30})`} />)}</g><circle r="12" fill="currentColor" fillOpacity=".45" strokeWidth="2" /><path d="M0 0Q5-3 3-7T-6-5-6 5 4 8 10 1" fill="none" strokeWidth="2" /><circle r="2" fill="#ffe04d" stroke="none" /></>,
  atlach_nacha: <><path d="M-29-29L29 29M29-29L-29 29M0-31V-10M-20-20Q0-12 20-20M-12-12Q0-7 12-12" fill="none" strokeWidth=".9" opacity=".6" /><path d={spider} fill="none" strokeWidth="2.300" /><ellipse cy="11" rx="9" ry="12" fill="currentColor" fillOpacity=".5" strokeWidth="2" /><circle cy="-5" r="6" fill="currentColor" fillOpacity=".7" strokeWidth="1.700" /><circle cx="-2.500" cy="-6" r="1.400" fill="#ffe04d" stroke="none" /><circle cx="2.500" cy="-6" r="1.400" fill="#ffe04d" stroke="none" /><path d="M-3 8L3 14M3 8L-3 14" strokeWidth="1.500" /></>,
  dagon: <><path d="M-15 6Q-18-16 0-24 18-16 15 6 8 16 0 16T-15 6z" fill="currentColor" fillOpacity=".38" strokeWidth="2" /><path d="M-15-4L-26-12-22 6-14 6M15-4L26-12 22 6 14 6M-5-23L0-31 5-23" fill="currentColor" fillOpacity=".25" strokeWidth="1.800" /><circle cx="-7" cy="-7" r="4.200" fill="#ffe04d" strokeWidth="1.500" /><circle cx="7" cy="-7" r="4.200" fill="#ffe04d" strokeWidth="1.500" /><circle cx="-7" cy="-7" r="1.500" fill="#160303" stroke="none" /><circle cx="7" cy="-7" r="1.500" fill="#160303" stroke="none" /><path d="M-10 6Q0 1 10 6L7 9 4 6 0 9-4 6-7 9zM-22 24Q-14 17-7 24T7 24 22 24" fill="none" strokeWidth="1.900" /></>,
  hastur: <><path d="M0-29Q-15-26-15-8-24 8-22 28H22Q24 8 15-8 15-26 0-29z" fill="currentColor" fillOpacity=".34" strokeWidth="2" /><path d="M0-22Q-9-18-8-7 0 1 8-7 9-18 0-22z" fill="#120406" strokeWidth="1.300" /><path d="M0 4Q8 5 6 12M0 4Q-7 8-2 14M0 4Q-1-3 6-3M6 12Q4 17 9 18M-2 14Q-8 14-8 20M0 4L-7 1" fill="none" stroke="#ffe04d" strokeWidth="2.500" /></>,
  ithaqua: <><path d="M-6-14Q-15-17-17-29M-11-18L-20-19M6-14Q15-17 17-29M11-18L20-19" fill="none" strokeWidth="2.500" /><path d="M-7-14H7L5 0H-5z" fill="currentColor" fillOpacity=".55" strokeWidth="1.800" /><path d="M-4-9L-1-7M4-9L1-7" stroke="#ffe04d" strokeWidth="2.500" /><path d="M-5 0Q-20 4-25 21M5 0Q20 4 25 21M-4 0L-8 28M4 0L8 28M-25 21L-29 27M-25 21L-22 28M25 21L29 27M25 21L22 28" fill="none" strokeWidth="2.200" /><path d="M-30-6Q-20-11-12-4T4 5M30-2Q20-7 14 1M-14 14Q0 8 14 15" fill="none" strokeWidth="1.200" opacity=".7" /></>,
  nyarlathotep: <><path d="M0 28Q-4 8-3-2M0 28Q4 8 3-2" fill="none" strokeWidth="2" /><path d="M0-30Q12-19 5-8 22-13 27 2 14 11 4 1 3 7 0 8-3 7-4 1-14 11-27 2-22-13-5-8-12-19 0-30z" fill="currentColor" fillOpacity=".4" strokeWidth="2" /><ellipse cy="-18" rx="2.500" ry="6" fill="#ffe04d" stroke="none" /><ellipse cx="-16" cy="-1" rx="5.500" ry="2.500" fill="#ffe04d" stroke="none" /><ellipse cx="16" cy="-1" rx="5.500" ry="2.500" fill="#ffe04d" stroke="none" /><path d="M-3 12Q-16 13-19 25M3 12Q16 13 19 25M-2 18Q-10 20-10 29M2 18Q10 20 10 29" fill="none" strokeWidth="1.900" /></>,
  shub_niggurath: <><path d="M-8-9Q-27-10-25-28-17-15-5-17M8-9Q27-10 25-28 17-15 5-17" fill="currentColor" fillOpacity=".3" strokeWidth="2" /><path d="M-9-17H9L11-4 5 14 0 20-5 14-11-4z" fill="currentColor" fillOpacity=".45" strokeWidth="2" /><path d="M-7-7L-2-4M7-7L2-4" stroke="#ffe04d" strokeWidth="3" /><path d="M-3 10L0 13 3 10M0 20V30M-4 17L-7 28M4 17L7 28M-11-4L-21 0-11 3M11-4L21 0 11 3" fill="none" strokeWidth="1.800" /></>,
  shudde_mell: <><path d="M-27 26Q-24 2-8 3T6 14 21 7 14-15" fill="none" strokeWidth="12" opacity=".4" /><path d="M-27 26Q-24 2-8 3T6 14 21 7 14-15" fill="none" strokeWidth="1.500" strokeDasharray="1.500 5" /><circle cx="11" cy="-18" r="10" fill="#120406" strokeWidth="2.200" /><path d="M11-28L13-22M21-18L15-17M11-8L10-14M1-18L7-19M18-25L14-21M18-11L14-15M4-25L8-21M4-11L8-15" stroke="#ffe04d" strokeWidth="2" /><path d="M-30 29H30M-16 24L-12 29M2 23L-2 29M18 22L22 29" strokeWidth="1.700" /></>,
  tsathoggua: <><path d="M-14-9L-20-26-8-17M14-9L20-26 8-17" fill="currentColor" fillOpacity=".3" strokeWidth="2" /><path d="M-17-5Q-14-19 0-19T17-5Q26 5 25 25H-25Q-26 5-17-5z" fill="currentColor" fillOpacity=".42" strokeWidth="2" /><path d="M-11-7Q-7-4-3-7M11-7Q7-4 3-7" fill="none" stroke="#ffe04d" strokeWidth="2.800" /><path d="M-14 1Q0 9 14 1M-7 5L-6 9M7 5L6 9M-15 12Q0 20 15 12M-25 25L-27 30M-19 25V30M19 25V30M25 25L27 30" fill="none" strokeWidth="1.800" /></>,
  yig: <><path d="M6 25Q-24 29-22 14T5 8 17-4-2-11" fill="none" strokeWidth="8" opacity=".42" /><path d="M6 25Q-24 29-22 14T5 8 17-4-2-11" fill="none" strokeWidth="1.500" strokeDasharray="3 3" /><path d="M-2-6Q-17-7-19-17-11-27-1-22 6-17-2-6z" fill="currentColor" fillOpacity=".6" strokeWidth="2" /><path d="M-10-16L-7-15" stroke="#ffe04d" strokeWidth="3.500" /><path d="M-19-15L-27-13M-27-13L-31-16M-27-13L-30-9M6 25L16 27 20 23" fill="none" strokeWidth="1.700" /><path d="M11-27A8 8 0 1 0 22-16 9 9 0 0 1 11-27z" fill="#ffe04d" stroke="none" opacity=".85" /></>,
  yog_sothoth: <><g fill="currentColor" fillOpacity=".25" strokeWidth="1.900"><circle cy="-11" r="13" /><circle cx="-11" cy="7" r="13" /><circle cx="11" cy="7" r="13" /><circle cx="-20" cy="-14" r="5.500" /><circle cx="21" cy="-13" r="6.500" /><circle cy="24" r="5" /></g><path d="M-3-4A4 4 0 1 1 3-4L4 7H-4z" fill="#ffe04d" stroke="none" /></>,
};

export function OldOneArtworkSvg({ oldOneId, awakened = true, ...props }: ArtProps & { oldOneId: OldOneId; awakened?: boolean }) {
  const grand = oldOneId === 'cthulhu';
  return (
    <Art size={64} {...props} style={{ color: awakened ? '#ffb45e' : '#8b8577', ...props.style }}>
      {grand && awakened && <circle r="34" fill="url(#es-halo-red)" opacity=".8" />}
      <g stroke={awakened ? 'url(#es-gold-art)' : 'currentColor'}>{OLD_ONE_ART[oldOneId]}</g>
    </Art>
  );
}

/** Slumbering back of an Old One tablet: carved rune spiral, no hint of who sleeps. */
export function DreadEyeSvg(props: ArtProps) {
  return (
    <Art {...props}>
      {Array.from({ length: 9 }, (_, i) => <g key={i} transform={`rotate(${i * 40}) scale(.92)`}><path d="M0-9Q8-17 0-24T5-31" fill="none" stroke="#ffb79a" strokeWidth="2.500" /></g>)}
      <path d="M-22 0Q0-19 22 0 0 19-22 0z" fill="#17040a" stroke="#ffe3b2" strokeWidth="2" /><circle r="8.500" fill="#ffb547" /><ellipse rx="2.400" ry="7.500" fill="#17040a" />
    </Art>
  );
}

export function MonolithBackSvg({ seed = 0, ...props }: ArtProps & { seed?: number }) {
  return (
    <Art size={44} {...props}>
      <g fill="none" stroke="#6f6a5c" strokeWidth="1.700"><circle r="24" /><circle r="16" strokeDasharray="7 3" /><path d={RUNES[seed % RUNES.length]} transform="scale(3.600)" strokeWidth=".8" stroke="#a39a82" /></g>
      <g transform={`rotate(${seed * 23})`}><RuneRing r={20} count={8} color="#8b8470" width={1.300} /></g>
    </Art>
  );
}

export function ElderCrestSvg(props: ArtProps) {
  return (
    <Art title="Elder Seals" size={48} {...props}>
      <circle r="31" fill="url(#es-brass)" stroke="#1b1206" strokeWidth="1.500" /><circle r="26" fill="#0d2028" stroke="#1b1206" />
      <g><RuneRing r={21.500} count={12} color="#d9b563" /></g>
      <path d={star(17, 7.500)} fill="url(#es-seal)" stroke="#ffe39a" strokeWidth="1.500" /><ellipse rx="5.500" ry="3.400" fill="#fff0bd" stroke="#1b1206" /><circle r="1.700" fill="#a12b3d" />
    </Art>
  );
}

export function SanityOrbSvg({ filled, ...props }: ArtProps & { filled: boolean }) {
  return (
    <Art size={18} {...props}>
      <circle r="29" fill="url(#es-brass)" stroke="#1b1206" strokeWidth="2" />
      <circle r="21" fill={filled ? 'url(#es-seal)' : '#1a1226'} stroke="#1b1206" strokeWidth="2" />
      {filled ? <path d="M-11-7Q-7-15 2-15" stroke="#eafff5" strokeWidth="5" fill="none" /> : <path d="M-8-16L0-5-6 3 4 16M0-5L12-9" stroke="#9b5de5" strokeWidth="3.500" fill="none" />}
    </Art>
  );
}

export function ActionLanternSvg({ lit, ...props }: ArtProps & { lit: boolean }) {
  return (
    <Art size={24} {...props}>
      {lit && <circle cy="4" r="34" fill="url(#es-ember)" opacity=".6" />}
      <path d="M-9-17Q0-34 9-17" fill="none" stroke={lit ? '#d9b563' : '#5a5140'} strokeWidth="4" />
      <path d="M-14-17H14L10-9H-10zM-15 24H15L11 16H-11z" fill={lit ? 'url(#es-brass)' : '#453d2d'} stroke="#1b1206" strokeWidth="2" /><path d="M-10-9H10L13 16H-13z" fill={lit ? '#ffe6a0' : '#1d1912'} stroke={lit ? '#7c5e28' : '#453d2d'} strokeWidth="2.500" />
      {lit && <path d="M0-6Q7 4 3 10 0 13-3 10-7 4 0-6z" fill="#f0862b" />}
    </Art>
  );
}
