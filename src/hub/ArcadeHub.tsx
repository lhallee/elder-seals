/**
 * The parlor: two games on one oak table, and a slot for a room code. It is shown as soon as the ward opens.
 *
 * Both cover pictures are drawn here from plain shapes, so choosing a game costs nothing until one is chosen. This file
 * takes nothing from either game, and must stay that way.
 */
import { ArrowRight, Eye, KeyRound, Lock, X } from 'lucide-react';
import { memo, useId, useState, type FormEvent, type ReactNode } from 'react';
import { GAME_LIST, GAME_REGISTRY, type GameId, type GameRegistryEntry } from './gameRegistry';
import { parseQuickJoinInput, type QuickJoinTarget } from './routing';

export interface ArcadeHubProps {
  readonly onSelectGame: (gameId: GameId) => void;
  readonly onQuickJoin: (target: QuickJoinTarget) => void;
  readonly onLockWard: () => void;
  readonly initialNotice?: string | null;
}

/* ------------------------------------ Drawing ------------------------------------ */

const INK = '#1b1206';
type Pt = readonly [number, number];
const poly = (list: readonly Pt[]): string => list.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

/**
 * A cover 560 by 240 that always fills its frame. A wide frame trims a little sky and sea, and a tall one trims the
 * sides, so what matters in each picture is kept between x 67 and 493 and y 15 and 225, which every frame shows.
 */
function Cover({ label, children }: { label: string; children: ReactNode }) {
  return (
    <svg viewBox="0 0 560 240" preserveAspectRatio="xMidYMid slice" role="img" aria-label={label} className="block h-full w-full" strokeLinejoin="round" strokeLinecap="round">
      {children}
    </svg>
  );
}

/** A spruce in three tiers, its lit side to the left. */
function Spruce({ x, y, s = 1, lit, dark }: { x: number; y: number; s?: number; lit: string; dark: string }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <path d="M-1.4 0V-5H1.400V0Z" fill="#3b2412" />
      <path d="M0-27L5.400-18H3L8-10.4H5L10-3H-10L-5-10.4H-8L-3-18H-5.4Z" fill={dark} stroke={INK} strokeWidth=".9" />
      <path d="M0-26L-4.400-18.6H-1.8L-7-11H-3.8L-8.600-3.8H-1.6L-.6-11L-1.200-18Z" fill={lit} />
    </g>
  );
}

/* ------------------------------------ Cover: Elder Seals ------------------------------------ */

const STARS: readonly (readonly [number, number, number])[] = [[20, 18, 1], [52, 84, 0.8], [28, 52, 0.9],[130, 98, 0.7], [152, 74, 0.8], [174, 14, 1.1], [166, 108, 0.7], [254, 18, 0.9], [276, 32, 0.7], [304, 20, 1.1], [330, 52, 0.8], [342, 9, 0.8], [362, 34, 0.9], [372, 78, 0.8], [388, 14, 1.2], [448, 22, 1], [468, 52, 0.8], [486, 12, 1.1], [512, 64, 0.8], [536, 32, 0.9], [548, 86, 0.7]];

/** Five points about the sigil, joined each to the next but one. */
const SIGIL_STAR = (() => {
  const at = (i: number): Pt => { const a = ((i * 144 - 90) * Math.PI) / 180; return [31 * Math.cos(a), 31 * Math.sin(a)]; };
  return poly([0, 1, 2, 3, 4].map(at));
})();

/** One of the party, in a long coat and a brimmed hat. */
function Investigator({ x, y, s = 1, flip = false, children }: { x: number; y: number; s?: number; flip?: boolean; children?: ReactNode }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${flip ? -s : s} ${s})`}>
      <path d="M-5.6 0L-4.600-15Q-4-20.4 0-20.4T4.800-15L6.400 0Z" fill="#0b0f12" /><circle cy="-23.4" r="3.2" fill="#0b0f12" /><path d="M-6-24.8Q0-22.8 6-24.8L3.400-26L2.800-30Q0-31.400-2.800-30L-3.400-26Z" fill="#0b0f12" />
      <path d="M4.600-15L6.200-1M3-29.4L3.500-26L6-24.9" stroke="#8fe3c2" strokeWidth=".9" fill="none" opacity=".85" />
      {children}
    </g>
  );
}

const ElderSealsCover = memo(function ElderSealsCover() {
  return (
    <Cover label="A lighthouse beam crosses dark Casco waters to an emerald sigil burning in the mist, watched by four investigators on the rocks">
      <defs>
        <linearGradient id="hub-es-sky" gradientUnits="userSpaceOnUse" x1="0" y1="-50" x2="0" y2="157"><stop offset="0" stopColor="#050a12" /><stop offset=".5" stopColor="#0c2230" /><stop offset=".82" stopColor="#1e4a50" /><stop offset="1" stopColor="#4a7a70" /></linearGradient>
        <linearGradient id="hub-es-sea" gradientUnits="userSpaceOnUse" x1="0" y1="138" x2="0" y2="300"><stop offset="0" stopColor="#1f5558" /><stop offset=".3" stopColor="#0f2f38" /><stop offset="1" stopColor="#04090e" /></linearGradient>
        <linearGradient id="hub-es-beam" gradientUnits="userSpaceOnUse" x1="415" y1="0" x2="10" y2="0"><stop offset="0" stopColor="#fff3c2" stopOpacity=".95" /><stop offset=".45" stopColor="#ffe29a" stopOpacity=".42" /><stop offset="1" stopColor="#ffe29a" stopOpacity="0" /></linearGradient>
        <radialGradient id="hub-es-glow"><stop offset="0" stopColor="#c9ffe6" stopOpacity=".85" /><stop offset=".34" stopColor="#54c8a0" stopOpacity=".5" /><stop offset="1" stopColor="#2c8c6e" stopOpacity="0" /></radialGradient>
        <radialGradient id="hub-es-moon"><stop offset=".3" stopColor="#f6efd6" stopOpacity=".5" /><stop offset="1" stopColor="#cfe0d0" stopOpacity="0" /></radialGradient>
        <radialGradient id="hub-es-lamp"><stop offset="0" stopColor="#fffbe6" /><stop offset=".3" stopColor="#ffdf8a" stopOpacity=".8" /><stop offset="1" stopColor="#ffb547" stopOpacity="0" /></radialGradient>
        <radialGradient id="hub-es-mist"><stop offset="0" stopColor="#bfe8d8" stopOpacity=".5" /><stop offset="1" stopColor="#9fd6c4" stopOpacity="0" /></radialGradient>
        <linearGradient id="hub-es-tower" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stopColor="#f4ecd8" /><stop offset=".48" stopColor="#c9c0aa" /><stop offset="1" stopColor="#4b5052" /></linearGradient>
      </defs>
      <rect x="-60" y="-240" width="680" height="400" fill="url(#hub-es-sky)" />
      <path d="M-4 30H70M180 24H330M-4 62H40M170 70H224M310 64H400M-4 96H120M190 104H250M330 92H440M20 118H210M300 116H420M500 74H564M470 46H564" stroke="#8fc4bb" strokeWidth=".7" opacity=".22" />
      <g fill="#f6efd6">{STARS.map(([x, y, r]) => <circle key={`${x}${y}`} cx={x} cy={y} r={r} opacity=".8" />)}</g>
      <g transform="translate(91 7)"><circle cx="116" cy="40" r="62" fill="url(#hub-es-moon)" /><circle cx="116" cy="40" r="25" fill="#f3ead0" stroke="#0c1a20" strokeWidth="1" /><path d="M116 15A25 25 0 0 1 116 65A31 31 0 0 0 116 15Z" fill="#c8bd9a" /><g fill="#d6cba9"><circle cx="106" cy="33" r="4.4" /><circle cx="115" cy="51" r="3.2" /><circle cx="101" cy="46" r="2" /></g>
      <path d="M50 55Q72 47 92 53T134 50T178 56Q150 61 120 59T50 55ZM76 31Q88 26 104 29T138 27Q124 33 106 32T76 31Z" fill="#0d2430" opacity=".86" /></g>

      <g transform="translate(0 15)">
      {/* The harbor of 1926 along the far shore: steeple, sheds, stacks and idle masts. */}
      <path d="M-60 139V124L-4 126L24 121L60 126L96 120L132 127H150V118L158 110L166 118V126H176V106L181 88L186 106V126H196V116H214V122H232V112H250V126H262V104H267V126H290V118L304 110L318 118V128H346L380 122V139Z" fill="#0a1a22" /><path d="M181 88V82M178.600 84.6H183.400M330 128V98M338 128V92M330 101L322 122M338 96L348 124M334 128V126M264.500 104V98" stroke="#0a1a22" strokeWidth="1.6" />
      <path d="M264 97Q258 90 264 84T260 72" stroke="#0a1a22" strokeWidth="3" fill="none" opacity=".5" />
      <path d="M156 121H159M179.600 112H182.400M201 120H204M208 120H211M237 117H240M243 117H246M300 121H304M309 121H312" stroke="#ffc765" strokeWidth="2.2" />

      {/* The sigil burning in the mist, and what stirs beneath it. */}
      <rect x="-60" y="138" width="680" height="382" fill="url(#hub-es-sea)" />
      <circle cx="280" cy="80" r="86" fill="url(#hub-es-glow)" />
      <polygon points="415,31 -60,94 -60,166" fill="url(#hub-es-beam)" /><polygon points="415,31 -60,112 -60,146" fill="url(#hub-es-beam)" opacity=".7" />
      <g transform="translate(280 80)" fill="none">
        <circle r="44" stroke="#062a20" strokeWidth="5" opacity=".55" /><circle r="44" stroke="#8ff0cc" strokeWidth="2.2" /><circle r="37" stroke="#54c8a0" strokeWidth="1.2" strokeDasharray="7 4" /><circle r="31" stroke="#54c8a0" strokeWidth="1" />
        <polygon points={SIGIL_STAR} stroke="#0a3b2d" strokeWidth="5" opacity=".7" /><polygon points={SIGIL_STAR} stroke="#d6ffee" strokeWidth="2.2" />
        <path d="M-12 0Q0-10.5 12 0Q0 10.500-12 0Z" fill="#06261d" stroke="#d6ffee" strokeWidth="1.7" /><path d="M0-6.6Q3.600 0 0 6.6Q-3.6 0 0-6.6Z" fill="#8ff0cc" />
        {[0, 60, 120, 180, 240, 300].map((a) => <path key={a} transform={`rotate(${a + 30})`} d="M0-52V-46M-3-50L0-54L3-50" stroke="#8ff0cc" strokeWidth="1.6" />)}
      </g>
      <g transform="translate(12 0)" fill="#071a1c" stroke="#54c8a0" strokeWidth="1">
        <path d="M214 156Q204 136 212 120Q219 107 211 99Q205 95 202 101Q201 92 210 92Q223 95 221 110Q217 127 222 138Q226 148 230 156Z" /><path d="M308 157Q318 142 314 127Q310 113 320 105Q329 101 331 110Q334 119 326 120Q328 114 323 112Q318 117 321 128Q326 146 324 157Z" /><path d="M250 158Q246 148 252 140Q258 136 259 143Q256 150 262 158Z" />
      </g>
      <path d="M206 128l4-.8M207 120l4 .6M210.500 112l3.600 1.6M213 137l4-1.6M320 138l-4-1M319 128l-4 0M317.500 119l-3-1.6" transform="translate(12 0)" stroke="#8ff0cc" strokeWidth="1.4" opacity=".8" />
      <g transform="translate(12 0)" stroke="#a6f5d8" strokeWidth="1.3" opacity=".7"><path d="M236 150H302M226 157H246M258 158H316M240 166H294M250 175H284M259 185H277" /></g>
      <g transform="translate(25 0)" stroke="#f3ead0" strokeWidth="1.3" opacity=".62"><path d="M156 146H206M166 153H194M162 160H184M192 161H208M168 169H198M174 178H192" /></g>
      <path d="M14 150Q22 146 30 150T46 150M164 172Q172 168 180 172T196 172M330 168Q338 164 346 168T362 168M196 196Q206 191 216 196T236 196M298 204Q308 199 318 204T338 204M360 190Q368 186 376 190T392 190M214 226Q226 220 238 226T262 226M330 238Q342 232 354 238T378 238M60 246Q72 240 84 246T108 246M250 262Q262 256 274 262T298 262" stroke="#6fb3ad" strokeWidth="1.1" fill="none" opacity=".5" />
      <ellipse cx="230" cy="142" rx="150" ry="15" fill="url(#hub-es-mist)" /><ellipse cx="330" cy="152" rx="112" ry="11" fill="url(#hub-es-mist)" /><ellipse cx="70" cy="139" rx="90" ry="9" fill="url(#hub-es-mist)" />

      {/* The headland, its keeper's house, and the light. */}
      <g transform="translate(-32 0)">
      <path d="M346 520L358 196L376 176L384 150L402 138L412 114L434 104L470 99L512 102L540 94L566 97L660 90V520Z" fill="#0b1216" stroke="#05090c" strokeWidth="1.4" />
      <path d="M384 150L402 138L412 114L434 104L440 128L424 148L428 176L404 190L398 220L376 236L372 200L376 176Z" fill="#33474a" /><path d="M434 104L470 99L476 126L456 150L440 128ZM428 176L456 150L470 182L450 214L424 210Z" fill="#22343a" /><path d="M404 190L428 176L424 210L408 246L390 270L398 220Z" fill="#1a292f" /><path d="M476 126L512 102L528 132L504 160L480 156Z" fill="#17252b" />
      <path d="M388 152L402 142M392 162L412 150M382 178L400 168M384 190L402 180M414 120L430 110M418 130L434 122M444 112L462 106M434 184L452 170M438 196L456 184M484 128L506 114M408 212L420 204M380 214L394 206" stroke="#9fc4ba" strokeWidth="1.1" opacity=".55" />
      <path d="M412 114L434 104L470 99L512 102L540 94L566 97L660 90V102L566 107L536 104L508 112L470 108L436 113Z" fill="#35563f" /><path d="M420 112L424 106M446 107L449 101M500 107L503 101M518 105L521 98" stroke="#7fae7c" strokeWidth="1.2" />
      <g stroke={INK} strokeWidth="1.1">
        <path d="M474 101V82H512V102Z" fill="#d9cfb8" /><path d="M496 102V82H512V102Z" fill="#7c7a70" /><path d="M469 83L480 68H506L517 83Z" fill="#8d2f31" /><path d="M497 83L506 68L517 83Z" fill="#561a1f" /><path d="M500 70V60H506V70Z" fill="#6b5a50" />
        <path d="M479 96V88H486V96ZM489.500 102V89H494.500V102Z" fill="#ffc765" />
        <path d="M434 105L438 44H456L461 102Z" fill="url(#hub-es-tower)" /><path d="M436.400 72H458.600L459.400 84H435.600Z" fill="#a12b3d" /><path d="M450 72H458.600L459.400 84H451Z" fill="#5e0f1d" />
        <path d="M444 64V57H449V64ZM444 97V90H449V97Z" fill="#1b2a30" /><path d="M433 44H461L458 39H436Z" fill="#2a2c31" /><path d="M439.500 39V24H454.500V39Z" fill="#ffe9a6" /><path d="M444.500 39V24M449.500 39V24" strokeWidth=".8" /><path d="M436 24L447 13L458 24Z" fill="#8d2f31" /><path d="M447 13V6" strokeWidth="1.6" />
      </g>
      <circle cx="447" cy="31" r="27" fill="url(#hub-es-lamp)" />
      <Spruce x={540} y={100} s={1.25} lit="#2c5a49" dark="#0d231c" /><Spruce x={557} y={102} s={0.95} lit="#274f41" dark="#0d231c" /><Spruce x={574} y={100} s={1.3} lit="#2c5a49" dark="#0d231c" />
      <path d="M366 206Q374 199 383 205T400 204M360 218Q372 211 384 217" stroke="#d6f0e6" strokeWidth="1.8" fill="none" opacity=".7" />
      </g>

      {/* The party on the near rocks. */}
      <g transform="translate(50 0)">
      <Spruce x={-36} y={166} s={1.5} lit="#1c3f38" dark="#0a1a17" /><Spruce x={-15} y={172} s={1.05} lit="#1c3f38" dark="#0a1a17" />
      <path d="M-120 520V154L-84 160L-54 156L-28 168L-4 173L16 170L40 177L66 173L98 180L128 178L150 190L172 196L186 214L214 232L240 520Z" fill="#070c0f" /><path d="M16 170L40 177L30 194L8 190ZM66 173L98 180L90 200L62 196ZM128 178L150 190L142 212L116 204Z" fill="#1b2c32" /><path d="M-84 160L-54 156L-28 168L-4 173L16 170L40 177L66 173L98 180L128 178L150 190L172 196L186 214" stroke="#8fe3c2" strokeWidth="1" fill="none" opacity=".55" />
      <circle cx="93" cy="163" r="24" fill="url(#hub-es-lamp)" opacity=".85" />
      <Investigator x={34} y={178} s={1.06} /><Investigator x={56} y={177} s={1.16} /><Investigator x={80} y={179} s={1.1}><path d="M4-15L10.400-14" stroke="#0b0f12" strokeWidth="2.4" /><path d="M8.600-13.4H13.400V-7.4H8.600Z" fill="#ffdf8a" stroke="#0b0f12" strokeWidth="1.1" /></Investigator><Investigator x={112} y={182} s={1.02} flip />
      </g>
      </g>
    </Cover>
  );
});

/* ------------------------------------ Cover: Isles of Casco ------------------------------------ */

type Land = 'timber' | 'granite' | 'wool' | 'wheat' | 'iron';
const LANDS: Readonly<Record<Land, readonly [top: string, lit: string, side: string, shade: string]>> = {
  timber: ['#4f9a63', '#8ccb84', '#2b6a47', '#143c29'],
  granite: ['#d98d72', '#f6c8ae', '#a5543f', '#6b2d20'],
  wool: ['#a6cf66', '#dcef9f', '#6f9c42', '#46702c'],
  wheat: ['#f0c04c', '#fde79c', '#b97c22', '#7c4e10'],
  iron: ['#8b9cc6', '#c9d5ef', '#4c5c86', '#29334f'],
};

/** Half the width of an island, half its depth as it lies away from the eye, and how far it stands out of the water. */
const [WIDE, DEEP, TALL] = [54, 23.4, 13];

/** A carved hex lying on the water, with two lit faces and a shadowed one toward the eye. */
function Isle({ x, y, land, children }: { x: number; y: number; land: Land; children?: ReactNode }) {
  const [top, lit, side, shade] = LANDS[land];
  const half = WIDE / 2;
  const face = (k: number): readonly Pt[] => [[-WIDE * k, 0], [-half * k, -DEEP * k], [half * k, -DEEP * k], [WIDE * k, 0], [half * k, DEEP * k], [-half * k, DEEP * k]];
  return (
    <g transform={`translate(${x} ${y})`}>
      <g stroke={INK} strokeWidth="1.2">
        <polygon points={poly([[-WIDE, 0], [-half, DEEP], [-half, DEEP + TALL], [-WIDE, TALL]])} fill={side} /><polygon points={poly([[-half, DEEP], [half, DEEP], [half, DEEP + TALL], [-half, DEEP + TALL]])} fill={side} /><polygon points={poly([[half, DEEP], [WIDE, 0], [WIDE, TALL], [half, DEEP + TALL]])} fill={shade} />
        <polygon points={poly(face(1))} fill="#f0deb2" /><polygon points={poly(face(0.9))} fill={top} strokeWidth=".9" />
      </g>
      <polygon points={poly([[-WIDE * 0.86, 0], [-half * 0.86, -DEEP * 0.86], [half * 0.86, -DEEP * 0.86], [half * 0.5, -DEEP * 0.3], [-half * 0.9, DEEP * 0.1]])} fill={lit} opacity=".6" />
      <path d={`M${-WIDE + 5} ${TALL - 5}L${-half - 3} ${DEEP + TALL - 6}M${-half + 5} ${DEEP + 7}H${half - 5}`} stroke="#fff6dc" strokeWidth=".9" opacity=".45" />
      {children}
    </g>
  );
}

/** A road from corner to corner: a dark bed, a painted beam, and a line of light along it. */
const Roadway = ({ d, ink, lit }: { d: string; ink: string; lit: string }) => (
  <g fill="none"><path d={d} stroke={INK} strokeWidth="8" /><path d={d} stroke={ink} strokeWidth="5.4" /><path d={d} stroke={lit} strokeWidth="1.3" transform="translate(0 -1.300)" /></g>
);

function Cabin({ x, y, s = 1, ink, lit, dark }: { x: number; y: number; s?: number; ink: string; lit: string; dark: string }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`} stroke={INK} strokeWidth="1.3">
      <ellipse cx="2" cy="1" rx="14" ry="4" fill={INK} stroke="none" opacity=".4" />
      <path d="M-10 0V-11L-4-18L2-11V2Z" fill={ink} /><path d="M2 2V-11L12-13V-1Z" fill={dark} /><path d="M-4-18.6L7-21L13.600-12.6L2.400-10Z" fill={lit} /><path d="M-6.6 .4V-6H-2V1Z" fill="#2b1808" strokeWidth=".8" /><path d="M5-4V-8L9.400-8.8V-4.8Z" fill="#ffe08a" strokeWidth=".8" />
    </g>
  );
}

function PortTown({ x, y, s = 1, ink, lit, dark }: { x: number; y: number; s?: number; ink: string; lit: string; dark: string }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`} stroke={INK} strokeWidth="1.3">
      <ellipse cx="3" cy="2" rx="22" ry="5" fill={INK} stroke="none" opacity=".4" />
      <path d="M-5 2V-13H18V2Z" fill={ink} /><path d="M9 2V-13H18V2Z" fill={dark} /><path d="M-7-12L0-21H14L21-12Z" fill="#55647c" /><path d="M-2-4V-8.6H2V-4ZM5.600-4V-8.6H9V-4ZM12.600-4V-8.6H16V-4Z" fill="#ffe08a" strokeWidth=".7" />
      <path d="M-16 2V-25H-5V2Z" fill={lit} /><path d="M-9 2V-25H-5V2Z" fill={ink} /><path d="M-18-25L-10.500-35L-3-25Z" fill="#55647c" /><circle cx="-10.5" cy="-18" r="3.4" fill="#fffaf0" strokeWidth=".9" /><path d="M-10.500-35V-45" /><path d="M-10-45L0-42L-10-38.6Z" fill={ink} strokeWidth=".9" />
    </g>
  );
}

const Sheep = ({ x, y, flip = false }: { x: number; y: number; flip?: boolean }) => (
  <g transform={`translate(${x} ${y}) scale(${flip ? -1 : 1} 1)`}><path d="M-3.6 0V4M3 0V4" stroke="#2c2018" strokeWidth="1.4" /><path d="M-6.6 0Q-8.400-5-4-5.6Q0-8 3.400-5.4Q7-4 5.6 0Q0 2.600-6.6 0Z" fill="#fffdf6" stroke={INK} strokeWidth=".9" /><path d="M4.600-5Q8.600-6 9.400-3.4Q9-.8 6-1.6Z" fill="#2c2018" /></g>
);

/** A number token lying flat on its island. */
const Token = ({ x, y, n, hot = false }: { x: number; y: number; n: number; hot?: boolean }) => (
  <g transform={`translate(${x} ${y})`}><ellipse cy="2" rx="12" ry="7.4" fill={INK} opacity=".55" /><ellipse rx="11.6" ry="7.2" fill="#d9b563" stroke={INK} strokeWidth="1" /><ellipse rx="9.6" ry="5.7" fill="#fbf3df" /><text y="3.8" textAnchor="middle" fontSize="10.6" fontWeight="900" fontFamily="'Cinzel','Palatino Linotype',serif" fill={hot ? '#b81e2c' : INK} style={{ fontVariantNumeric: 'lining-nums' }}>{n}</text></g>
);

const RED = { ink: '#c83742', lit: '#f5848c', dark: '#6d131d' } as const;
const BLUE = { ink: '#2568c4', lit: '#7ab3f8', dark: '#103166' } as const;

/** A small ledge of rock and spruce, far enough out to sea that only a wide frame takes it in. */
const Skerry = ({ x, y, flip = false }: { x: number; y: number; flip?: boolean }) => (
  <g transform={`translate(${x} ${y}) scale(${flip ? -1 : 1} 1)`}><path d="M-25 1Q-22-6-12-6.5Q-4-10 8-7Q18-7 25 1Q0 6-25 1Z" fill="#8a7f74" stroke={INK} strokeWidth=".9" /><path d="M-19-3Q-12-7-4-7.5L-8-2Z" fill="#c9bba6" /><Spruce x={-8} y={-6} s={0.62} lit="#6fbb78" dark="#1f5a3c" /><Spruce x={4} y={-6.5} s={0.78} lit="#7cc884" dark="#1f5a3c" /><path d="M-30 4Q0 11 30 4" stroke="#e6fbf5" strokeWidth="1.1" fill="none" opacity=".7" /></g>
);

const SUNBEAMS = Array.from({ length: 18 }, (_, i) => {
  const at = (r: number, deg: number): Pt => [r * Math.cos((deg * Math.PI) / 180), r * Math.sin((deg * Math.PI) / 180)];
  return poly([at(25, i * 20 - 4), at(i % 2 ? 190 : 260, i * 20 - 3.4), at(i % 2 ? 190 : 260, i * 20 + 3.4), at(25, i * 20 + 4)]);
});

const IslesOfCascoCover = memo(function IslesOfCascoCover() {
  return (
    <Cover label="Sunlit hex islands of spruce, granite, wheat and pasture joined by red and blue roads, with a clipper at the wharf">
      <defs>
        <linearGradient id="hub-ic-sky" gradientUnits="userSpaceOnUse" x1="0" y1="-60" x2="0" y2="66"><stop offset="0" stopColor="#4f9db6" /><stop offset=".55" stopColor="#a9d6d3" /><stop offset=".85" stopColor="#fbe3ae" /><stop offset="1" stopColor="#f9cf86" /></linearGradient>
        <linearGradient id="hub-ic-sea" gradientUnits="userSpaceOnUse" x1="0" y1="62" x2="0" y2="300"><stop offset="0" stopColor="#8fd0cf" /><stop offset=".22" stopColor="#4aa3b4" /><stop offset=".6" stopColor="#257690" /><stop offset="1" stopColor="#123f58" /></linearGradient>
        <radialGradient id="hub-ic-sun"><stop offset="0" stopColor="#fffbe2" /><stop offset=".3" stopColor="#ffe9a0" stopOpacity=".75" /><stop offset="1" stopColor="#ffe09a" stopOpacity="0" /></radialGradient>
        <radialGradient id="hub-ic-rays" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="230"><stop offset="0" stopColor="#fff3c2" stopOpacity=".6" /><stop offset="1" stopColor="#fff3c2" stopOpacity="0" /></radialGradient>
        <radialGradient id="hub-ic-shoal"><stop offset=".4" stopColor="#c9f2e6" stopOpacity=".5" /><stop offset="1" stopColor="#7fd0d0" stopOpacity="0" /></radialGradient>
      </defs>
      <rect x="-60" y="-240" width="680" height="310" fill="url(#hub-ic-sky)" />
      <g transform="translate(284 43)"><g fill="url(#hub-ic-rays)">{SUNBEAMS.map((p, i) => <polygon key={i} points={p} />)}</g><circle r="70" fill="url(#hub-ic-sun)" /><circle r="23" fill="#fff6cf" stroke="#d99a35" strokeWidth="1.2" /></g>
      <g fill="#fffaf0" stroke="#7fb0b0" strokeWidth=".8"><path transform="translate(-28 18)" d="M392 20Q398 8 412 12Q422 2 436 10Q450 8 454 20Q470 20 472 28H384Q382 21 392 20Z" /><path transform="translate(126 52) scale(.75)" d="M86-22Q92-32 104-28Q114-38 126-30Q140-32 142-22Q154-22 156-14H78Q78-21 86-22Z" /><path transform="translate(27 96)" d="M478-64Q484-74 496-70Q506-78 516-70Q528-70 530-62H470Z" /></g>
      <g transform="translate(0 6)"><path d="M-60 60V52L-4 56L26 50L52 55L78 47L112 56L150 60ZM380 60L414 51L440 54L472 44L508 53L536 49L566 56L620 50V62H380Z" fill="#6fa3a0" /><path d="M26 50L52 55L40 60H8ZM472 44L508 53L492 60H452Z" fill="#8fbfb4" /></g>
      <path d="M320 30q4-4 7 0q3-4 7 0M338 42q3-3 5 0q2-3 5 0M168 52q3-3 6 0q3-3 6 0" stroke="#3a4a50" strokeWidth="1.3" fill="none" />
      <rect x="-60" y="65" width="680" height="455" fill="url(#hub-ic-sea)" /><path d="M196 70H246M208 75H238M318 70H368M328 75H356" stroke="#fffbe2" strokeWidth="1.6" opacity=".75" />
      <ellipse cx="280" cy="140" rx="262" ry="88" fill="url(#hub-ic-shoal)" />
      <Skerry x={34} y={104} /><Skerry x={526} y={96} flip />
      <path d="M12 104Q19 100 26 104T40 104M20 88Q26 85 32 88T44 88M536 116Q543 112 550 116T564 116M150 200Q158 195 166 200T182 200M372 206Q380 201 388 206T404 206M176 219Q186 213 196 219T216 219M340 220Q350 214 360 220T380 220M14 168Q24 162 34 168T54 168M20 212Q30 206 40 212T60 212M502 150Q512 144 522 150T542 150M500 206Q510 200 520 206T540 206" stroke="#e6fbf5" strokeWidth="1.2" fill="none" opacity=".62" />

      {/* The islands, farthest first. */}
      <g transform="translate(280 130) scale(.93) translate(-280 -125)">
      <Isle x={280} y={78} land="iron">
        <g stroke={INK} strokeWidth="1.1"><path d="M-40 4L-22-26L-12-14L4-50L18-24L26-32L42 4Q0 14-40 4Z" fill="#56668f" /><path d="M4-50L-12-14L-16 6L4 8L-2-16Z" fill="#a9b9dc" /><path d="M4-50L18-24L14-8L24 7L4 8L-2-16Z" fill="#3a4870" /><path d="M-22-26L-12-14L-16 6L-30 5Z" fill="#7f90b8" /><path d="M4-50L-3.600-33L1-30L5-35L9-30L12.400-34.6Z" fill="#fffdf6" /><path d="M26-32L21-22L26-20L31.400-20.4Z" fill="#eef3fc" /></g>
      </Isle>
      <Isle x={199} y={101.6} land="granite">
        <g stroke={INK} strokeWidth="1.1"><path d="M-30-4L-20-22L4-24L10-6L-8 4Z" fill="#e8a88e" /><path d="M-20-22L4-24L2-14L-16-12Z" fill="#fbd9c6" /><path d="M4-24L10-6L-8 4L-10-12Z" fill="#a84f3b" /><path d="M10 6L14-5L28-6L33 5L22 10Z" fill="#c9765d" /><path d="M14-5L28-6L25 0L12 1Z" fill="#fbd3bd" /></g><path d="M-23-10L-12-11M-25-5L-11-4M-2-16L-3-4" stroke="#6b2d20" strokeWidth="1" />
      </Isle>
      <Isle x={361} y={101.6} land="wool"><path d="M-30-6Q-18-15-4-7M4-10Q18-17 32-5" stroke="#5f8d38" strokeWidth="1.5" fill="none" /><Sheep x={-20} y={-2} /><Sheep x={6} y={-8} flip /><Sheep x={22} y={4} /><path d="M-36 7L-31 2M-28 10V4M-20 13V7M-34 6L-18 11" stroke="#7a5230" strokeWidth="1.6" /></Isle>
      <Isle x={118} y={125} land="timber"><Spruce x={-30} y={-2} lit="#6fbb78" dark="#1f5a3c" /><Spruce x={-8} y={-9} s={1.15} lit="#7cc884" dark="#1f5a3c" /><Spruce x={14} y={-8} lit="#6fbb78" dark="#1f5a3c" /><Spruce x={31} y={2} s={0.9} lit="#7cc884" dark="#1f5a3c" /><Spruce x={-19} y={9} s={1.1} lit="#8fd694" dark="#236644" /><Spruce x={21} y={14} s={0.95} lit="#7cc884" dark="#236644" /><Token x={2} y={10} n={9} /></Isle>
      <Isle x={442} y={125} land="wheat"><path d="M-36 1Q-18-9 0-3T36-3M-31 8Q-12-1 6 5T32 5M-22 14Q-6 8 10 12M-25-11Q-8-17 8-12" stroke="#a66a16" strokeWidth="1.7" fill="none" /><g stroke={INK} strokeWidth="1"><path d="M-6-10V-25H16V-9Z" fill="#b5392c" /><path d="M7-9V-25H16V-9Z" fill="#7a2018" /><path d="M-9-24L-2-33H12L19-24Z" fill="#55647c" /><path d="M-2-10V-18H3.400V-10Z" fill="#fffaf0" /></g></Isle>
      <Isle x={280} y={125} land="wheat"><path d="M-40 0Q-22-9-4-4T38-5M-33 8Q-14 0 4 5T34 5M-22 15Q-6 9 12 14M-27-11Q-10-17 8-12M-14-17Q2-20 20-16" stroke="#a66a16" strokeWidth="1.7" fill="none" />{([[-28, 2], [26, 3], [-13, -9], [15, -9]] as const).map(([x, y]) => <g key={x} transform={`translate(${x} ${y})`}><path d="M-4.6 4Q-1.6 0-2-2L-5.600-9H5.600L2-2Q1.600 0 4.6 4Z" fill="#ffdc6e" stroke="#6b4510" strokeWidth=".9" /><path d="M-2.600-2H2.600" stroke="#b5392c" strokeWidth="2" /></g>)}<Token x={0} y={4} n={6} hot /></Isle>
      <Isle x={199} y={148.4} land="wool"><path d="M-28 2Q-14-8 0 0M8-8Q20-14 32-4" stroke="#5f8d38" strokeWidth="1.5" fill="none" /><Sheep x={-26} y={-5} /><Sheep x={-9} y={-12} flip /><Sheep x={24} y={4} flip /><Token x={-4} y={8} n={4} /></Isle>
      <Isle x={361} y={148.4} land="granite"><g stroke={INK} strokeWidth="1.1"><path d="M-6-4L0-20L22-22L32-4L12 4Z" fill="#e8a88e" /><path d="M0-20L22-22L19-12L2-10Z" fill="#fbd9c6" /><path d="M22-22L32-4L12 4L14-11Z" fill="#a84f3b" /></g><path d="M3-7L12-8M2-2L11-1" stroke="#6b2d20" strokeWidth="1" /><Token x={-16} y={9} n={8} hot /></Isle>
      <Isle x={280} y={171.8} land="timber"><Spruce x={-34} y={3} lit="#7cc884" dark="#1f5a3c" /><Spruce x={-19} y={-3} s={1.05} lit="#6fbb78" dark="#1f5a3c" /><Spruce x={-24} y={15} s={1.05} lit="#8fd694" dark="#236644" /><Spruce x={36} y={4} s={0.95} lit="#7cc884" dark="#1f5a3c" /><Spruce x={23} y={15} s={1.1} lit="#8fd694" dark="#236644" /></Isle>

      {/* Roads, outposts and port cities, red against blue. */}
      <Roadway d="M172 125L226 125L253 148.4L307 148.4" {...RED} /><Roadway d="M307 101.6L334 125L388 125L415 148.4" {...BLUE} />
      <Cabin x={172} y={127} s={0.92} {...RED} /><PortTown x={254} y={151} s={0.9} {...RED} /><Cabin x={307} y={103} s={0.86} {...BLUE} /><PortTown x={388} y={127} s={0.9} {...BLUE} />

      {/* The wharf and the clipper lying off it. */}
      <g transform="translate(-64 23)">
      <path d="M448 161L508 176L502 183L440 167Z" fill="#b07c48" stroke={INK} strokeWidth="1.2" /><path d="M456 163L449 169M466 166L459 171.6M476 168.4L469 174M486 171L479 176.6M496 173.4L489 179.4" stroke="#4b2e17" strokeWidth="1.1" /><path d="M446 168V178M470 174V186M494 181V193M507 177V189" stroke="#4b2e17" strokeWidth="2.8" />
      <g transform="translate(517 175) scale(.88)" stroke={INK} strokeWidth="1.1">
        <path d="M-30 20Q0 27 32 19" stroke="#e6fbf5" strokeWidth="2.2" fill="none" /><path d="M-32 4L-24 17Q0 22 22 17L34 1Q0 11-32 4Z" fill="#3d2414" /><path d="M-31 6Q0 13 32 4" stroke="#f3dda0" strokeWidth="1.5" fill="none" /><path d="M30 3L42-5" strokeWidth="1.8" />
        <path d="M-15 7V-52M5 8V-62M21 6V-46" strokeWidth="2.2" />
        {([[-15, -48, 0.86], [5, -58, 1], [21, -42, 0.74]] as const).map(([x, y, s]) => <g key={x} transform={`translate(${x} ${y}) scale(${s})`}><path d="M-8 0H8Q12 9 9 18H-9Q-5 9-8 0Z" fill="#fffdf6" /><path d="M-9.6 20H9.600Q14 31 11 42H-11.4Q-6.6 31-9.6 20Z" fill="#fffdf6" /><path d="M3 0H8Q12 9 9 18H4Q7 9 3 0ZM4 20H9.600Q14 31 11 42H5Q8.600 31 4 20Z" fill="#dcc9a0" stroke="none" /></g>)}
        <path d="M5-62L15-59L5-55.6Z" fill="#c83742" /><path d="M23-30L41-5L24-4Z" fill="#f6ead0" />
      </g>
      </g>
      </g>

      {/* A brass rose laid on the water. */}
      <g transform="translate(99 194) scale(.8)" stroke={INK}>
        <circle r="30" cx="1" cy="3" fill={INK} opacity=".35" stroke="none" /><circle r="30" fill="#d9b563" strokeWidth="1.2" /><circle r="26.4" fill="#0e3448" strokeWidth=".9" /><circle r="22.5" fill="none" stroke="#f3dda0" strokeWidth=".8" strokeDasharray="1 2.535" />
        {[45, 135, 225, 315].map((a) => <g key={a} transform={`rotate(${a})`} strokeWidth=".7"><path d="M0-17L3.600-3.6L0 0Z" fill="#785c26" /><path d="M0-17L-3.600-3.6L0 0Z" fill="#d9b563" /></g>)}
        {[0, 90, 180, 270].map((a) => <g key={a} transform={`rotate(${a})`} strokeWidth=".8"><path d="M0-25L4.600-4.6L0 0Z" fill="#a37e38" /><path d="M0-25L-4.600-4.6L0 0Z" fill="#fff3c9" /></g>)}
        <circle r="3.2" fill="#c83742" strokeWidth=".9" /><path d="M0-38Q-4-34.600-2-31.6H2Q4-34.6 0-38Z" fill="#fff3c9" strokeWidth=".8" />
      </g>
    </Cover>
  );
});

/* ------------------------------------ The parlor ------------------------------------ */

/** The parlor's own crest: a lamp-lit tower over two crossed oars, in a ring of rope. The ward door wears it too. */
export const ParlorCrest = memo(function ParlorCrest({ size, className = '' }: { size?: number; className?: string }) {
  return (
    <svg viewBox="-34 -34 68 68" width={size} height={size} className={`block shrink-0 ${className}`} aria-hidden strokeLinejoin="round" strokeLinecap="round">
      <defs><linearGradient id="hub-brass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#fbe9b4" /><stop offset=".3" stopColor="#c69c49" /><stop offset=".55" stopColor="#7c5e28" /><stop offset=".75" stopColor="#dcb865" /><stop offset="1" stopColor="#5c451b" /></linearGradient></defs>
      <circle r="32" fill="url(#hub-brass)" stroke={INK} strokeWidth="1.2" /><circle r="28.4" fill="none" stroke="#4d3a18" strokeWidth="2.6" strokeDasharray="4 2.373" /><circle r="25.6" fill="#0e2130" stroke="#f3dda0" strokeWidth="1" />
      <path d="M0-12L-24-20V-6ZM0-12L24-20V-6Z" fill="#ffe9ad" opacity=".34" />
      <g stroke={INK} strokeWidth="1"><path d="M-17 17L13-8L16-4.5L-14.5 19.5ZM17 17L-13-8L-16-4.5L14.500 19.5Z" fill="#b07c48" /><path d="M11-9.5L17.500-13.5L20-9.5L15-4ZM-11-9.5L-17.500-13.5L-20-9.5L-15-4Z" fill="#c83742" /></g>
      <path d="M-22 12Q-16.5 8.500-11 12T0 12T11 12T22 12L16 20Q0 28-16 20Z" fill="#2a6d84" stroke="#9fdbe0" strokeWidth="1" />
      <g stroke={INK} strokeWidth="1.1"><path d="M-6.4 15L-4.200-7H4.200L6.400 15Z" fill="#f6ead0" /><path d="M-5.6 7L-5 1H5L5.600 7Z" fill="#a12b3d" /><path d="M-4-7V-14.5H4V-7Z" fill="#ffd06e" /><path d="M-6-14.5L0-21.5L6-14.5Z" fill="#a12b3d" /><path d="M-6.400-7H6.400" strokeWidth="1.8" /></g>
    </svg>
  );
});

const RIVETS = ['left-[5px] top-[5px]', 'right-[5px] top-[5px]', 'bottom-[5px] left-[5px]', 'bottom-[5px] right-[5px]'] as const;

/**
 * Six bands, each on a row it shares with the card beside it, so the two keep step whatever either has to say. Upright
 * phones stack the cards, and there each one simply runs to its own length.
 */
function GameCard({ entry, onSelect }: { entry: GameRegistryEntry; onSelect: (gameId: GameId) => void }) {
  const coop = entry.cooperative;
  return (
    <article className="parchment relative row-span-6 grid grid-cols-1 grid-rows-subgrid rounded-[6px] p-[9px] text-center phone:row-span-1 phone:flex phone:flex-col phone:p-[6px] lying:row-span-6 lying:grid" style={{ border: '2.5px solid #8d6d30', boxShadow: 'inset 0 0 0 1px rgb(255 240 200 / .7), inset 0 0 26px rgb(110 72 28 / .35), 0 0 0 1px #2a1c08, 0 14px 30px rgb(0 0 0 / .55)' }} aria-labelledby={`hub-title-${entry.id}`} data-hub-card={entry.id}>
      {RIVETS.map((at) => <span key={at} className={`absolute z-10 h-[7px] w-[7px] rounded-full phone:hidden ${at}`} style={{ background: 'radial-gradient(circle at 35% 30%, #fff3c9, #a37e38 55%, #4d3a18)', boxShadow: '0 1px 1px rgb(0 0 0 / .5)' }} />)}
      <div className="relative aspect-[16/9] w-full shrink-0 overflow-hidden rounded-[3px] short:aspect-[560/230] phone:aspect-[560/215] lying:aspect-[560/210]" style={{ boxShadow: '0 0 0 1.5px #3d2c0c, 0 0 0 3px #c9a355' }} data-hub-cover>
        {entry.id === 'elder-seals' ? <ElderSealsCover /> : <IslesOfCascoCover />}
        <span className="pointer-events-none absolute inset-0" style={{ boxShadow: 'inset 0 0 0 1px rgb(0 0 0 / .5), inset 0 0 22px rgb(0 0 0 / .4)' }} />
        <span className="absolute left-0 top-3 rounded-r-[4px] py-[5px] pl-3 pr-4 font-display text-[13.5px] font-bold leading-[1.3] tracking-[.02em] text-[#fff6e0] phone:top-2 phone:py-[3px] phone:pl-2.5 phone:pr-3 phone:text-[12px]" style={{ background: coop ? 'linear-gradient(180deg, #2c8c6e, #14523f)' : 'linear-gradient(180deg, #b5392c, #6d1a18)', boxShadow: 'inset 0 0 0 1px rgb(255 240 200 / .5), 0 2px 6px rgb(0 0 0 / .6)' }}>{entry.modeBadge}</span>
      </div>
      <div className="px-3 pt-4 short:pt-3 phone:px-1.5 phone:pt-2.5">
        <h2 id={`hub-title-${entry.id}`} className="font-display text-[31px] font-black leading-none text-[#2b1606] short:text-[27px] phone:text-[22px]" data-hub-title>{entry.title}</h2>
        <p className="mt-1 text-[18px] italic leading-tight text-[#6b4420] short:mt-0.5 short:text-[17px] phone:text-[15px]" data-hub-subtitle>{entry.subtitle}</p>
      </div>
      <div className="mx-3 my-2.5 flex items-center gap-2.5 text-[#7a5324] short:my-2 phone:mx-1.5 phone:my-1.5" aria-hidden data-hub-rule>
        <span className="rule-ink flex-1" /><svg viewBox="-6 -6 12 12" className="block h-[13px] w-[13px] shrink-0 phone:h-[11px] phone:w-[11px]"><path d="M0-6L1.5-1.5L6 0L1.5 1.5L0 6L-1.5 1.5L-6 0L-1.5-1.5Z" fill="currentColor" /></svg><span className="rule-ink flex-1" />
      </div>
      <p className="text-balance px-3 text-[17px] leading-[1.25] text-[#33240f] short:text-[16px] phone:px-1 phone:text-[14.5px]" data-hub-tagline>{entry.tagline}</p>
      <ul className="mx-3 mb-3.5 mt-3 flex flex-wrap content-center items-center justify-center gap-1.5 short:mb-3 short:mt-2.5 phone:mx-0 phone:mb-2.5 phone:mt-2 phone:gap-1" aria-label={`${entry.title} features`} data-hub-pills>
        {entry.features.map((f) => <li key={f} className="whitespace-nowrap rounded-full px-2.5 py-[2px] text-[13px] font-semibold leading-[1.35] text-[#46311a] phone:px-[6px] phone:py-px phone:text-[11.5px]" style={{ background: 'rgb(255 250 232 / .6)', boxShadow: 'inset 0 0 0 1px rgb(122 83 36 / .6)' }}>{f}</li>)}
      </ul>
      <button type="button" onClick={() => onSelect(entry.id)} data-hub-game={entry.id} className="gilt-btn mx-3 mb-2 flex h-[50px] items-center justify-center gap-2.5 font-display text-[18px] font-black short:mb-1.5 short:h-[44px] short:text-[17px] phone:mx-1 phone:mb-1 phone:mt-auto phone:h-11 phone:text-[16px]">
        {`Enter ${entry.title}`}<ArrowRight size={19} strokeWidth={2.6} aria-hidden />
      </button>
    </article>
  );
}

const UNREAD_CODE = 'No table answers to that. Try a code like IC-4821 or ES-1234, or paste the whole invite link.';

/** One slot for every table. It reads a code or a link and says which game it opens before anyone presses a button. */
function QuickJoin({ onQuickJoin }: { onQuickJoin: (target: QuickJoinTarget) => void }) {
  const [code, setCode] = useState('');
  const [refused, setRefused] = useState(false);
  const fieldId = useId();
  const found = parseQuickJoinInput(code);
  const join = (asSpectator: boolean) => {
    const target = parseQuickJoinInput(code, { asSpectator });
    setRefused(target === null);
    if (target) onQuickJoin(target);
  };
  const entry = found && GAME_REGISTRY[found.gameId];
  return (
    <form onSubmit={(e: FormEvent) => { e.preventDefault(); join(false); }} noValidate className="iron w-full shrink-0 rounded-[6px] px-4 pb-2 pt-3 short:pb-1.5 short:pt-2 phone:px-2.5 phone:py-2" style={{ border: '1.5px solid #8d6d30' }} aria-label="Join a table by code">
      <div className="flex items-center gap-3 phone:flex-wrap phone:gap-2 lying:flex-nowrap">
        <label htmlFor={fieldId} className="brass-text flex shrink-0 items-center gap-2 font-display text-[17px] font-bold phone:text-[15px]"><KeyRound size={18} aria-hidden />Quick join</label>
        <div className="relative min-w-0 flex-1 phone:order-2 phone:basis-full lying:order-none lying:basis-0">
          <input
            id={fieldId} value={code} onChange={(e) => { setCode(e.target.value); setRefused(false); }} className="field h-[42px] text-[17px] short:h-[38px]" style={{ background: '#efe4cb', paddingRight: entry ? 'min(56%, 270px)' : undefined }} placeholder="Room code or invite link"
            autoComplete="off" autoCapitalize="characters" autoCorrect="off" spellCheck={false} enterKeyHint="go" aria-invalid={refused} aria-describedby={`${fieldId}-note`} data-hub-quick-input
          />
          {found && entry && (
            <span className="pointer-events-none absolute right-[5px] top-1/2 flex max-w-[calc(56%-8px)] -translate-y-1/2 items-center gap-1.5 truncate rounded-[3px] px-2 py-[4px] text-[14.5px] font-bold leading-tight text-[#fff6e0] phone:text-[13px]" style={{ background: entry.cooperative ? '#1b6650' : '#8d2a22' }} role="status" data-hub-quick-preview={found.gameId}>
              <span className="num text-[13px] phone:hidden">{found.roomCode}</span><ArrowRight size={13} className="shrink-0 phone:hidden" aria-hidden /><span className="truncate">{entry.title}</span>
            </span>
          )}
        </div>
        <div className="flex shrink-0 gap-2 phone:order-1 phone:ml-auto lying:order-none lying:ml-0">
          <button type="submit" className="gilt-btn h-[42px] px-5 font-display text-[16px] font-black short:h-[38px] phone:h-11 phone:px-3 phone:text-[14.5px]" data-hub-quick-join>Join Table</button>
          <button type="button" onClick={() => join(true)} className="brass-btn flex h-[42px] items-center gap-2 px-4 font-display text-[15.5px] font-bold short:h-[38px] phone:h-11 phone:px-3 phone:text-[14.5px]" data-hub-quick-watch><Eye size={17} aria-hidden />Watch</button>
        </div>
      </div>
      {/* One line, always there, so a refusal replaces the reassurance and nothing moves. */}
      <p id={`${fieldId}-note`} className="mt-1.5 text-center text-[15px] leading-snug short:mt-1 phone:text-[13px]">
        {refused ? <span role="alert" className="font-semibold text-[#ffb3a8]">{UNREAD_CODE}</span> : <span className="italic text-[#cdbb95]">One shared Ward session unlocks both tables · Zero cross-game download until you enter.</span>}
      </p>
    </form>
  );
}

export function ArcadeHub({ onSelectGame, onQuickJoin, onLockWard, initialNotice = null }: ArcadeHubProps) {
  const [dismissed, setDismissed] = useState<string | null>(null);
  const notice = initialNotice && initialNotice !== dismissed ? initialNotice : null;
  return (
    <div className="oak app-shell flex flex-col overflow-hidden" data-arcade-hub>
      <header className="iron safe-top safe-left safe-right shrink-0">
        <div className="mx-auto flex max-w-[1260px] items-center gap-3.5 px-6 py-2.5 short:py-1.5 phone:gap-2.5 phone:px-3 phone:py-1.5" data-hub-header>
          <ParlorCrest className="h-[52px] w-[52px] short:h-[46px] short:w-[46px] phone:h-10 phone:w-10" />
          <div className="min-w-0 flex-1">
            <h1 className="brass-text font-display text-[27px] font-black leading-[1.1] short:text-[24px] phone:whitespace-nowrap phone:text-[clamp(14px,4.4vw,18px)]">Maine Maritime Parlor</h1>
            <p className="text-[16px] italic leading-tight text-[#d6c49e] short:text-[15px] phone:text-[13px]"><span className="phone:hidden lying:inline">Private Table Room · </span>Select a Game or Join by Code</p>
          </div>
          <button type="button" onClick={() => onLockWard()} className="brass-btn flex h-10 shrink-0 items-center gap-2 px-4 font-display text-[15px] font-bold phone:h-11 phone:px-3 phone:text-[13px]" data-hub-lock-ward><Lock size={16} aria-hidden /><span>Lock<span className="phone:sr-only lying:not-sr-only"> Ward</span></span></button>
        </div>
      </header>
      <div className="brass-rail shrink-0" />
      <main className="scroll-brass phone:![scrollbar-width:none] safe-left safe-right safe-bottom min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain">
        <div className="mx-auto flex min-h-full max-w-[1260px] flex-col justify-center gap-4 px-6 py-5 short:gap-3 short:py-3 phone:justify-start phone:gap-2.5 phone:px-3 phone:py-2.5">
          {notice && (
            <div className="parchment a-rise flex shrink-0 items-center gap-3 rounded-[4px] py-1 pl-4 pr-1 text-[16px] phone:text-[14px]" role="status" data-hub-notice>
              <span className="min-w-0 flex-1">{notice}</span>
              <button type="button" onClick={() => setDismissed(notice)} aria-label="Dismiss notice" className="flex h-8 w-8 items-center justify-center rounded-[3px] text-[#55432f] hover:text-[#241b13]"><X size={17} aria-hidden /></button>
            </div>
          )}
          <section className="grid shrink-0 grid-cols-2 gap-x-6 short:gap-x-5 phone:grid-cols-1 phone:gap-2.5 lying:grid-cols-2 lying:gap-y-0" aria-label="Choose a game" data-hub-games>
            {GAME_LIST.map((entry) => <GameCard key={entry.id} entry={entry} onSelect={onSelectGame} />)}
          </section>
          <QuickJoin onQuickJoin={onQuickJoin} />
        </div>
      </main>
    </div>
  );
}
