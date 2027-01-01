/** Engraved Gulf of Maine chart. It runs on past its 1360x680 frame on every side, so no table is wide enough to find bare paper. */
import { memo } from 'react';
import { LOCATIONS } from '../engine/catalog';
import { CHART_BLEED, isOpenGround } from '../ui/boardLayout';

type Point = readonly [number, number];

function jitter(seed: number) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

/* ------------------------------------- The coast ------------------------------------- */

/** The surveyed shore from the New Brunswick line down to Casco Bay and on west, with the inland sheet's corners to close it. */
const SHORE: readonly Point[] = [
  [1610, -1040], [1548, -860], [1520, -700], [1470, -560], [1418, -430], [1372, -300], [1322, -190], [1276, -110], [1246, -40], [1216, 16], [1222, 62], [1196, 104], [1204, 150], [1222, 192], [1206, 236], [1228, 272], [1226, 312],
  [1190, 342], [1136, 350], [1084, 336], [1040, 330], [1006, 342], [1030, 362], [1074, 366], [1096, 396], [1078, 428], [1100, 464], [1084, 506], [1058, 540], [1068, 574], [1040, 602],
  [992, 608], [930, 600], [872, 612], [812, 602], [752, 612], [708, 598], [688, 564], [704, 528], [682, 494], [698, 452], [674, 424], [688, 388], [664, 364], [644, 344],
  [638, 384], [650, 420], [622, 454], [632, 492], [606, 522], [610, 556], [590, 586], [552, 604], [512, 622], [470, 656], [412, 668], [352, 662], [292, 670], [234, 656], [196, 622],
  [158, 588], [118, 580], [78, 604], [30, 622], [-24, 604], [-82, 636], [-150, 620], [-226, 650], [-300, 630], [-382, 664], [-470, 644], [-550, 672], [-640, 650], [-780, 668],
];
const SHEET_CORNER: Point = [-780, -1040];

/** Roughens a surveyed line by halves, until it breaks as finely as a rocky shore does. */
function roughen(line: readonly Point[], seed: number): Point[] {
  const r = jitter(seed);
  const split = (a: Point, b: Point): Point[] => {
    const span = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (span < 9) return [b];
    const push = (r() - 0.5) * 0.3;
    const mid: Point = [(a[0] + b[0]) / 2 - (b[1] - a[1]) * push, (a[1] + b[1]) / 2 + (b[0] - a[0]) * push];
    return [...split(a, mid), ...split(mid, b)];
  };
  return line.slice(1).reduce<Point[]>((out, b, i) => [...out, ...split(line[i]!, b)], [line[0]!]);
}

const trace = (line: readonly Point[]) => `M${line.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join('L')}`;

const COAST = [SHEET_CORNER, ...roughen(SHORE, 1926)];
const LAND = `${trace(COAST)}Z`;

/** Asked for every mark of scenery as the chart loads, so it walks the shore without making anything new. */
function onLand(x: number, y: number): boolean {
  let inside = false;
  let a = COAST[COAST.length - 1]!;
  for (const b of COAST) {
    if (a[1] > y !== b[1] > y && x < ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside;
    a = b;
  }
  return inside;
}

const isle = (cx: number, cy: number, rx: number, ry: number, seed: number) =>
  `${trace(roughen(Array.from({ length: 7 }, (_, i) => [cx + rx * Math.cos((i * Math.PI) / 3), cy + ry * Math.sin((i * Math.PI) / 3)] as const), seed))}Z`;

/** Inshore islands, then the ledges and lone rocks a pilot would meet farther out. */
const ISLANDS = [
  isle(636, 652, 11, 7, 3), isle(664, 644, 6, 4, 11), isle(1262, 52, 11, 9, 5), isle(1256, 272, 6, 5, 8), isle(1142, 424, 8, 6, 9), isle(128, 648, 13, 7, 17), isle(40, 660, 9, 6, 21), isle(-52, 668, 15, 7, 23), isle(-250, 690, 20, 8, 29),
  isle(1396, 470, 11, 7, 31), isle(1410, 484, 5, 3, 37), isle(1500, 62, 30, 17, 41), isle(1538, 92, 9, 6, 43), isle(1462, 100, 7, 5, 47), isle(1446, 634, 10, 6, 53), isle(1768, 250, 13, 8, 59), isle(1790, 268, 5, 4, 61),
];

const RIVER = 'M470-1040C560-880 590-740 520-560 450-320 640-210 566-70S594 60 570 138 544 208 562 254 604 326 645 352';
const STREAMS = 'M-52 246C-20 280-24 330-4 366S-16 420 6 446M26 520C40 548 30 574 44 612M-252 196C-206 214-180 196-150 214S-96 226-82 232M-392 470C-340 500-352 560-318 634M-462-20C-430 40-470 90-436 128S-340 160-300 168M44 236C74 250 92 238 118 250S150 268 172 284';
/** Ponds near the towns and the great lakes of the interior. */
const LAKES = [
  'M14 222Q26 210 42 218T54 236 38 250 20 244 8 234 14 222z', 'M-10 448Q8 436 26 446T40 472 46 500 24 524 4 510-6 490-22 470-10 448z', 'M388 336Q402 328 416 336T436 340 424 350 400 350 388 336z',
  'M-96 210Q-78 196-64 212T-42 232-50 254-74 250-90 262-104 242-96 210z', 'M-318 150Q-296 128-268 146T-236 180-252 214-276 206-290 232-322 218-330 186-318 150z', 'M-420 440Q-396 424-380 446T-372 478-400 486-424 468-420 440z', 'M-470-70Q-440-86-426-60T-440-26-470-30-482-50-470-70z', 'M-168-62Q-150-76-134-62T-126-40-150-34-170-42-168-62z',
];

/* ------------------------------------- Scenery ------------------------------------- */

interface Mark { readonly x: number; readonly y: number; readonly s: number }
type Region = readonly [number, number, number, number];

const PEAKS: readonly Mark[] = [
  { x: 236, y: -236, s: 1.2 }, { x: 286, y: -222, s: 0.9 }, { x: 1010, y: -300, s: 1.1 }, { x: 962, y: -286, s: 0.85 }, { x: 90, y: -470, s: 1.3 }, { x: 142, y: -456, s: 1 }, { x: 860, y: -560, s: 1.2 },
  { x: -150, y: 118, s: 1.5 }, { x: -196, y: 134, s: 1.05 }, { x: -104, y: 136, s: 0.95 }, { x: -60, y: 92, s: 0.7 }, { x: 34, y: 76, s: 0.72 }, { x: 62, y: 88, s: 0.55 },
  { x: -230, y: 372, s: 1.35 }, { x: -278, y: 388, s: 1.1 }, { x: -182, y: 392, s: 1 }, { x: -322, y: 350, s: 0.9 }, { x: -130, y: 408, s: 0.72 },
  { x: -420, y: 290, s: 1.3 }, { x: -470, y: 306, s: 1 }, { x: -374, y: 312, s: 0.9 }, { x: -520, y: 150, s: 1.2 }, { x: -560, y: 168, s: 0.9 }, { x: -350, y: 30, s: 1.1 }, { x: -306, y: 46, s: 0.8 }, { x: -540, y: 520, s: 1 }, { x: -500, y: 534, s: 0.75 },
].sort((a, b) => a.y - b.y);

/** Pools and named places that scenery keeps off. */
const CLEARINGS: readonly Region[] = [
  [-4, 200, 66, 262], [-36, 426, 62, 546], [378, 322, 446, 358], [-116, 186, -28, 288], [-342, 120, -224, 256], [-436, 420, -360, 512], [-494, -96, -414, -10], [-182, -84, -114, -10], [-214, 140, -84, 166], [-304, 392, -150, 424], [530, -90, 620, 340],
];

function scatter(seed: number, count: number, box: Region, apart = 11, ground = true): Mark[] {
  const r = jitter(seed);
  const marks: Mark[] = [];
  for (let tries = 0; marks.length < count && tries < count * 14; tries += 1) {
    const p = { x: box[0] + r() * (box[2] - box[0]), y: box[1] + r() * (box[3] - box[1]), s: 0.72 + r() * 0.6 };
    if (!isOpenGround(p) || marks.some((m) => Math.hypot(m.x - p.x, m.y - p.y) <= apart)) continue;
    if (onLand(p.x, p.y) !== ground || (ground && !(onLand(p.x - 11, p.y) && onLand(p.x + 11, p.y) && onLand(p.x, p.y + 9)))) continue;
    if (ground && (CLEARINGS.some(([x0, y0, x1, y1]) => p.x > x0 && p.x < x1 && p.y > y0 && p.y < y1) || PEAKS.some((m) => Math.abs(p.x - m.x) < 32 * m.s && p.y < m.y + 8 && p.y > m.y - 28 * m.s))) continue;
    marks.push(p);
  }
  return marks.sort((a, b) => a.y - b.y);
}

/** Stands of spruce: thick at the heart and thinning outward. */
const grove = (seed: number, count: number, x: number, y: number, rx: number, ry: number) =>
  [...scatter(seed, Math.ceil(count * 0.6), [x - rx * 0.55, y - ry * 0.55, x + rx * 0.55, y + ry * 0.55], 8), ...scatter(seed + 1, Math.floor(count * 0.4), [x - rx, y - ry, x + rx, y + ry], 12)];

const TREES = [
  ...scatter(41, 112, [66, -40, 590, 372], 13), ...scatter(97, 26, [700, 352, 1030, 430], 12), ...scatter(13, 10, [84, 430, 220, 510], 13), ...scatter(61, 26, [60, -118, 1180, 8], 26), ...scatter(67, 76, [-40, -620, 1260, -120], 34),
  ...grove(101, 22, 6, 150, 60, 54), ...grove(103, 24, -30, 352, 74, 46), ...grove(107, 26, -210, 60, 96, 52), ...grove(109, 24, -146, 296, 84, 44), ...grove(113, 28, -330, 560, 120, 56), ...grove(127, 20, -120, 520, 84, 60), ...grove(131, 24, -440, 210, 90, 46), ...grove(137, 20, -420, 380, 110, 40), ...grove(139, 22, -60, -20, 110, 60), ...grove(149, 18, -540, 20, 60, 90), ...grove(151, 16, -330, -60, 90, 50),
].sort((a, b) => a.y - b.y);
const GRANITE = scatter(71, 34, [700, 430, 1086, 600], 15);
const MARSH = scatter(29, 46, [690, 8, 1196, 326], 19);
const HOUSES = scatter(53, 30, [212, 426, 590, 604], 16);
const SOUNDINGS = [
  ...scatter(7, 20, [1100, 340, 1232, 672], 26, false), ...scatter(31, 46, [1350, -60, 1960, 800], 62, false), ...scatter(19, 22, [-560, 668, 240, 800], 44, false), ...scatter(23, 12, [500, 652, 1180, 760], 40, false), ...scatter(37, 8, [1236, 130, 1420, 300], 34, false),
];

const use = (href: string, marks: readonly Mark[], scale = 1) => marks.map((m, i) => <use key={i} href={href} transform={`translate(${m.x.toFixed(1)} ${m.y.toFixed(1)}) scale(${(m.s * scale).toFixed(2)})`} />);

/* ------------------------------------- Chart furniture ------------------------------------- */

/** A lamp held on one bearing. Its glow is plain translucent gradient, so it costs no more than any other shape. */
function Lighthouse({ x, y, bearing }: { x: number; y: number; bearing: number }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${bearing})`} pointerEvents="none">
      <path d="M0 0L282 30 268 134Z" fill="url(#bd-beam)" />
      <path d="M0 0L270 54 262 104Z" fill="url(#bd-beam)" />
      <path d="M0 0L-190-22-182-70Z" fill="url(#bd-beam-b)" />
    </g>
  );
}

const ROSE = { x: 1280, y: 578 } as const;

/** In open water east of the packet's lane, with sea on every side of its bezel. */
function CompassRose() {
  return (
    <g transform={`translate(${ROSE.x} ${ROSE.y})`}>
      <circle cx="2" cy="4" r="49" fill="#050d13" opacity=".4" />
      <circle r="47" fill="#0d1f2b" opacity=".9" />
      <circle r="46" fill="none" stroke="url(#es-brass)" strokeWidth="2.6" />
      <circle r="38" fill="none" stroke="#b89347" strokeWidth=".7" />
      {Array.from({ length: 72 }, (_, i) => <path key={i} d={`M0-46V${i % 6 ? -43 : -39}`} stroke="#d9b563" strokeWidth={i % 6 ? 0.5 : 1.1} transform={`rotate(${i * 5})`} />)}
      {[45, 135, 225, 315].map((a) => <g key={a} transform={`rotate(${a})`}><path d="M0-26L4-4 0 0Z" fill="#8a6b30" /><path d="M0-26L-4-4 0 0Z" fill="#e8d3a0" /></g>)}
      {[0, 90, 180, 270].map((a) => <g key={a} transform={`rotate(${a})`} stroke="#1b1206" strokeWidth=".5"><path d="M0-37L6-6 0 0Z" fill={a === 0 ? '#a12b3d' : '#785c26'} /><path d="M0-37L-6-6 0 0Z" fill="#f3e3b8" /></g>)}
      <circle r="4.500" fill="url(#es-brass)" stroke="#1b1206" />
      <text y="-51" textAnchor="middle" fontSize="13" fontWeight="700" fill="#f3dda0" stroke="#0d1f2b" strokeWidth="2.400" paintOrder="stroke" fontFamily="var(--font-display)">N</text>
    </g>
  );
}

function Whirlpool() {
  return (
    <g transform="translate(1284 202)" pointerEvents="none">
      <circle r="35" fill="#0b1d28" opacity=".5" />
      <g fill="none" stroke="#a9d9d6" strokeWidth="1.300" opacity=".85">
        {[0, 60, 120, 180, 240, 300].map((a) => <path key={a} d="M0 0Q8-3 9-12T-3-26" transform={`rotate(${a})`} />)}
        <path d="M0 0C5-5 12-2 11 6S-3 17-11 9-15-13-3-18 21-13 23 2 11 27-5 26" strokeWidth=".8" opacity=".7" />
        <circle r="28" strokeDasharray="14 7" opacity=".6" /><circle r="34" strokeDasharray="7 11" opacity=".4" />
      </g>
      <circle r="4.500" fill="#050b10" />
      <text y="49" textAnchor="middle" fontSize="10.500" fontStyle="italic" fill="#c3e6e3" stroke="#14303e" strokeWidth="2.400" paintOrder="stroke" fontFamily="var(--font-body)">Old Sow Whirlpool</text>
    </g>
  );
}

function Cartouche() {
  return (
    <g transform="translate(590 38)" textAnchor="middle">
      <path d="M-92-22Q-100-22-100-30H100Q100-22 92-22V18Q100 18 100 26H-100Q-100 18-92 18Z" fill="#120b05" opacity=".35" transform="translate(2 4)" />
      <path d="M-92-22Q-100-22-100-30H100Q100-22 92-22V18Q100 18 100 26H-100Q-100 18-92 18Z" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.400" />
      <path d="M-88-19H88V15H-88Z" fill="none" stroke="#241b13" strokeWidth=".7" />
      <path d="M-100-30q-9 6-3 14t-2 14 2 14 3 14M100-30q9 6 3 14t2 14-2 14-3 14" fill="none" stroke="#6d4b22" strokeWidth="2.200" />
      <text y="-3" fontSize="16.500" fontWeight="700" letterSpacing="2.200" fill="#241b13" fontFamily="var(--font-display)">ELDER SEALS</text>
      <text y="10" fontSize="9" fontWeight="600" letterSpacing="1.700" fill="#7a2c24" fontFamily="var(--font-display)">COAST OF MAINE, 1926</text>
    </g>
  );
}

/** Stands in the open Gulf between the whirlpool and the compass, east of the packet's lane and clear of every place on the coast. */
function Legend() {
  const row = (i: number) => 29 + i * 13.6;
  const names = ['Road', 'Railroad', 'Night packet', 'Gate', 'Bus Stop', 'Sanctuary', 'Start', '10 miles'];
  const dots = ['#1d3a4d', '#1f6a55', '#7a2c24'];
  return (
    <g transform="translate(1232 296)">
      <rect x="2.500" y="4.500" width="106" height="136" fill="#050d13" opacity=".5" />
      <rect width="106" height="136" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.3" />
      <rect x="3" y="3" width="100" height="130" fill="none" stroke="#9a7430" strokeWidth="1.500" /><rect x="5.400" y="5.400" width="95.200" height="125.200" fill="none" stroke="#241b13" strokeWidth=".5" />
      <text x="53" y="17" textAnchor="middle" fontSize="9.500" fontWeight="700" letterSpacing="2.400" fill="#7a2c24" fontFamily="var(--font-display)">KEY</text>
      <path d="M14 20.500H92" stroke="#241b13" strokeWidth=".6" />
      <g fill="none">
        <path d={`M11 ${row(0)}h20`} stroke="#241b13" strokeWidth="4.400" /><path d={`M11 ${row(0)}h20`} stroke="#f4e7c6" strokeWidth="2.200" />
        <path d={`M11 ${row(1)}h20`} stroke="#241b13" strokeWidth="1.500" /><path d={`M11 ${row(1)}h20`} stroke="#241b13" strokeWidth="6" strokeDasharray="1.400 3" />
        <path d={`M11 ${row(2)}h20`} stroke="#1f5e78" strokeWidth="2.200" strokeDasharray="5 2.500" />
        <circle cx="21" cy={row(3)} r="5" fill="url(#es-rift)" stroke="#241b13" />
        {dots.map((c, i) => <circle key={c} cx="21" cy={row(4 + i)} r="4.600" fill={c} stroke="#b89347" strokeWidth="1.500" />)}
        <path d={`M11 ${row(7)}h20M11 ${row(7) - 3}v6M21 ${row(7) - 2}v4M31 ${row(7) - 3}v6`} stroke="#241b13" />
      </g>
      {names.map((name, i) => <text key={name} x="37" y={row(i) + 3.400} fontSize="11" fontWeight="600" fill="#241b13" fontFamily="var(--font-body)">{name}</text>)}
    </g>
  );
}

/* ------------------------------------- Beyond the frame ------------------------------------- */

const SEPIA = '#4a2f16';
const FOAM = '#a8ccd0';

/** Maine west of the towns: township lines, ranges, lakes and the rivers that join them. Kept pale, so the places in play read first. */
function Inland() {
  return (
    <g>
      <g fill="none" stroke={SEPIA} strokeWidth=".7" opacity=".2">
        {Array.from({ length: 7 }, (_, i) => <path key={`n${i}`} d={`M${-600 + i * 92}-900L${-570 + i * 92} 760`} />)}
        {Array.from({ length: 13 }, (_, i) => <path key={`e${i}`} d={`M-600 ${-448 + i * 92}L-6 ${-462 + i * 92}`} />)}
      </g>
      <path d="M-600 408Q-420 380-300 300T-60 300 62 350" fill="none" stroke={SEPIA} strokeWidth="1.300" strokeDasharray="8 3 1.500 3" opacity=".45" />
      <path d={STREAMS} fill="none" stroke="#2b1d10" strokeWidth="2.600" opacity=".45" /><path d={STREAMS} fill="none" stroke="#5d909a" strokeWidth="1.500" />
      {LAKES.map((d) => <g key={d}><path d={d} fill="#4f8490" fillOpacity=".72" stroke="#2b1d10" strokeWidth="1" /><path d={d} fill="url(#bd-waves)" /></g>)}
      <g opacity=".72">{use('#bd-peak', PEAKS)}</g>
      <g fill={SEPIA} fontFamily="var(--font-body)" fontStyle="italic" fontWeight="600" textAnchor="middle" opacity=".72">
        <text x="-150" y="152" fontSize="11">Mt. Katahdin</text><text x="-228" y="412" fontSize="11">White Mountains</text>
        <text x="-280" y="266" fontSize="10.500">Moosehead Lake</text><text x="-64" y="294" fontSize="10">Chesuncook</text><text x="14" y="560" fontSize="10">Sebago Lake</text><text x="-398" y="504" fontSize="10">Umbagog</text>
      </g>
      <text x="-196" y="474" textAnchor="middle" fontSize="20" letterSpacing="15" fill={SEPIA} opacity=".34" fontFamily="var(--font-display)" transform="rotate(-9 -196 474)">MAINE</text>
    </g>
  );
}

const BANKS: readonly { readonly name: string; readonly x: number; readonly y: number; readonly rx: number; readonly ry: number; readonly turn: number }[] = [
  { name: 'Grand Manan Bank', x: 1505, y: 190, rx: 76, ry: 32, turn: -18 }, { name: 'Cashes Ledge', x: 1730, y: 420, rx: 84, ry: 42, turn: 24 }, { name: 'Jeffreys Bank', x: 1560, y: 668, rx: 104, ry: 34, turn: -8 }, { name: 'German Bank', x: 1822, y: 110, rx: 92, ry: 46, turn: -30 },
];

/** A coasting schooner under full sail, engraved as lightly as the soundings about it. */
function Schooner() {
  return (
    <g transform="translate(1478 356)" fill="none" stroke="#d9e6df" strokeWidth="1" opacity=".55">
      <path d="M-34 14Q0 22 36 10L30 22Q0 28-26 23Z" fill="#14303e" /><path d="M36 10L52 4M-12 17V-34M14 16V-38" />
      <path d="M-14 11V-26L-36 8ZM12 9V-30L-9-20-8 11Z" fill="#cfe3e4" fillOpacity=".3" /><path d="M16-34L50 4 17 8ZM18-12L40 6" fill="#cfe3e4" fillOpacity=".2" />
      <path d="M-22 6L-15-10M-27 7L-15-18M-3 9V-20M4 9V-24M22 5L19-16M29 5L19-24" strokeWidth=".5" /><path d="M14-38q5-3 9 0t8 0" />
      <path d="M-50 27q8-5 16 0t16 0 16 0 16 0 16 0 16 0M-36 33q8-5 16 0t16 0 16 0 16 0" strokeWidth=".7" />
    </g>
  );
}

/** What the old charts put where the soundings gave out. */
function SeaSerpent() {
  return (
    <g transform="translate(1660 548)" fill="none" stroke="#d9e6df" strokeWidth="1.100" opacity=".5">
      <path d="M-62 12C-58-22-34-22-30 12M-52 12C-49-8-40-8-38 12M-14 12C-10-28 18-28 22 12M-3 12C0-13 9-13 12 12M36 12C34-14 40-34 54-38 66-40 74-32 70-26L58-26C50-22 48-6 49 12" fill="#14303e" />
      <path d="M58-32h.01M52-38l-3-7M46-32l-7-4M42-24l-7-2M-74 12q-10-8-6-20M-80-8l-7-3M-80-8l5-6M-46-13v-5M-35-9l4-4M4-18v-6M14-13l4-5M-7-12l-4-5" />
      <path d="M-90 16q8-5 16 0t16 0 16 0 16 0 16 0 16 0 16 0 16 0 16 0 16 0M-60 22q8-5 16 0t16 0 16 0 16 0 16 0 16 0" strokeWidth=".7" />
    </g>
  );
}

/** The Gulf past the packet lane: depth shelves, shoals and the lines a navigator would lay across them. */
function Offshore() {
  return (
    <g>
      <g fill="none" stroke={FOAM} strokeWidth=".9">
        {(['M1560-540C1500-300 1420-120 1392 40S1372 250 1366 400 1420 560 1372 660 1180 742 900 748 500 756 300 764-200 744-600 772', 'M1700-540C1640-300 1590-120 1604 60S1560 330 1606 480 1530 720 1420 800 1000 838 600 832-200 830-600 850', 'M1880-540C1830-320 1800-60 1846 120S1784 400 1826 560 1760 800 1640 900']).map((d, i) => <path key={d} d={d} strokeDasharray={['7 4', '5 3 1 3', '2 4'][i]} opacity={0.34 - i * 0.05} />)}
      </g>
      {BANKS.map(({ name, x, y, rx, ry, turn }) => (
        <g key={name} transform={`translate(${x} ${y})`}>
          <g transform={`rotate(${turn})`} fill="none" stroke={FOAM}><ellipse rx={rx} ry={ry} fill="#4f8490" fillOpacity=".17" strokeWidth=".9" strokeDasharray="1.400 3.200" opacity=".7" /><ellipse cx={rx * 0.1} cy={-ry * 0.08} rx={rx * 0.62} ry={ry * 0.56} fill="#6fa5ab" fillOpacity=".15" strokeWidth=".8" strokeDasharray="4 3" opacity=".55" /></g>
          <text y="4" textAnchor="middle" fontSize="11" fontStyle="italic" fill="#cfe3e4" opacity=".62" fontFamily="var(--font-body)">{name}</text>
        </g>
      ))}
      <Schooner />
      <SeaSerpent />
    </g>
  );
}

const RHUMBS = Array.from({ length: 32 }, (_, i) => {
  const a = (i * Math.PI) / 16;
  return `M${ROSE.x} ${ROSE.y}L${(ROSE.x + 2100 * Math.cos(a)).toFixed(0)} ${(ROSE.y + 2100 * Math.sin(a)).toFixed(0)}`;
}).join('');

export const MaineNauticalBackdropSvg = memo(function MaineNauticalBackdropSvg() {
  const light = LOCATIONS.portland_head_light.coords;
  const bass = LOCATIONS.bass_harbor_light.coords;
  return (
    <g>
      <defs>
        <radialGradient id="bd-sea" gradientUnits="userSpaceOnUse" cx="1120" cy="560" r="1250"><stop offset="0" stopColor="#2b5466" /><stop offset=".5" stopColor="#1b3a4b" /><stop offset="1" stopColor="#0f2330" /></radialGradient>
        <radialGradient id="bd-land" gradientUnits="userSpaceOnUse" cx="560" cy="300" r="1250"><stop offset="0" stopColor="#dfcda3" /><stop offset=".5" stopColor="#cfba88" /><stop offset="1" stopColor="#a18a5a" /></radialGradient>
        <linearGradient id="bd-beam" x1="0" x2="1"><stop offset="0" stopColor="#ffe9a6" stopOpacity=".24" /><stop offset=".55" stopColor="#ffe9a6" stopOpacity=".08" /><stop offset="1" stopColor="#ffe9a6" stopOpacity="0" /></linearGradient>
        <linearGradient id="bd-beam-b" x1="1" x2="0"><stop offset="0" stopColor="#ffe9a6" stopOpacity=".2" /><stop offset=".55" stopColor="#ffe9a6" stopOpacity=".06" /><stop offset="1" stopColor="#ffe9a6" stopOpacity="0" /></linearGradient>
        <radialGradient id="bd-fog"><stop offset="0" stopColor="#d5e6e6" stopOpacity=".42" /><stop offset="1" stopColor="#d5e6e6" stopOpacity="0" /></radialGradient>
        {([['portland', '#c4622a'], ['bangor', '#23704c'], ['eastport', '#2b8a95'], ['bar_harbor', '#3f62ad']] as const).map(([id, c]) => (
          <radialGradient key={id} id={`bd-${id}`}><stop offset="0" stopColor={c} stopOpacity=".5" /><stop offset=".6" stopColor={c} stopOpacity=".28" /><stop offset="1" stopColor={c} stopOpacity="0" /></radialGradient>
        ))}
        <clipPath id="bd-landclip"><path d={LAND} /></clipPath>
        <pattern id="bd-waves" width="46" height="18" patternUnits="userSpaceOnUse"><path d="M3 6q4-4 8 0t8 0M26 14q4-4 8 0t8 0" fill="none" stroke="#9cc3cd" strokeWidth=".7" opacity=".28" /></pattern>
        {/* Rag-paper fleck: a few sepia ticks repeated, in place of generated noise. */}
        <pattern id="bd-stipple" width="64" height="64" patternUnits="userSpaceOnUse" patternTransform="rotate(11)">
          <path d="M5 9h.01M19 4h.01M33 15h.01M49 7h.01M60 21h.01M11 27h.01M26 33h.01M42 29h.01M55 40h.01M6 46h.01M20 53h.01M37 47h.01M47 58h.01M30 61h.01M61 55h.01" stroke="#3a2510" strokeWidth="1.3" strokeLinecap="round" opacity=".3" />
          <path d="M14 15h.01M40 5h.01M57 12h.01M23 22h.01M50 25h.01M3 35h.01M34 39h.01M15 41h.01M46 50h.01M9 58h.01M27 46h.01" stroke="#fff4d6" strokeWidth="1.2" strokeLinecap="round" opacity=".34" />
          <path d="M8 19l4 1.200M36 24l3.400-1.600M52 47l3.600 .8M17 62l3-1.400M44 37l-3 1.800" stroke="#4a3014" strokeWidth=".6" strokeLinecap="round" opacity=".3" />
        </pattern>
        <g id="bd-tree"><path d="M0-9L3.600-3H2L5 2H-5L-2-3H-3.600Z" fill="#32553b" stroke="#1c2a1b" strokeWidth=".7" /><path d="M.5-7L2.500-3M1-2L4 1.500" stroke="#c9d6a8" strokeWidth=".6" /><path d="M0 2V5" stroke="#3a2715" strokeWidth="1.400" /></g>
        <g id="bd-rock" fill="none" stroke="#2f3b52" strokeWidth=".9"><path d="M-8 4L-5-3-1-1 2-6 7 4" fill="#8d99ae" fillOpacity=".55" /><path d="M-4-2L-3 3M2.500-5L4 3M0-1L1 3" /></g>
        <g id="bd-marsh" fill="none" stroke="#1f5557" strokeWidth="1"><path d="M-6 2H6M-3 2Q-4-3-6-5M0 2V-6M3 2Q4-3 6-4" /></g>
        <g id="bd-house" stroke="#4d2015" strokeWidth=".8"><path d="M-5 4V-1L0-5 5-1V4Z" fill="#b5654a" /><path d="M-1.500 4V1H1.500V4M3-3V-6" fill="none" /></g>
        {/* One summit, lit from the west, with the surveyor's hachures falling away down its eastern face. */}
        <g id="bd-peak" stroke={SEPIA} strokeLinejoin="round" strokeLinecap="round">
          <path d="M-32 8L-21-5-15-3-5-20-1-24 5-16 9-17 20-3 24-4 34 8Q0 13-32 8Z" fill="#e4d3a6" stroke="none" /><path d="M-1-24L5-16 9-17 20-3 24-4 34 8Q16 11 2 10.500L4 0-2-9Z" fill="#9b8152" fillOpacity=".55" stroke="none" />
          <path d="M-32 8L-21-5-15-3-5-20-1-24 5-16 9-17 20-3 24-4 34 8" fill="none" strokeWidth="1.300" />
          <path d="M-1-22L-2-9 4 0 2 9M3-16L4-7M6-14L9-2M10-14L14 1M13-10L19 4M17-5L23 6M22-2L28 7M9 1L12 8M14 4L17 9M5 2L7 9M-6-16L-9-9M-10-10L-14-3M-20-3L-24 4M-15 0L-17 6M-8-4L-10 3" fill="none" strokeWidth=".7" />
        </g>
      </defs>

      <rect {...CHART_BLEED} fill="url(#bd-sea)" />
      <rect {...CHART_BLEED} fill="url(#bd-waves)" />
      <path d={RHUMBS} stroke="#d9c48a" strokeWidth=".6" opacity=".2" />
      {/* Bathymetric rings: paired strokes leave a hairline at each depth. */}
      <g fill="none" strokeLinejoin="round">
        {([[150, '#21424f'], [92, '#2a5260'], [50, '#33626d'], [22, '#4a8287']] as const).map(([w, c]) => (
          <g key={w}><path d={LAND} stroke={FOAM} strokeOpacity=".45" strokeWidth={w} /><path d={LAND} stroke={c} strokeWidth={w - 1.500} />{ISLANDS.map((d) => <g key={d}><path d={d} stroke={FOAM} strokeOpacity=".4" strokeWidth={w * 0.28} /><path d={d} stroke={c} strokeWidth={w * 0.28 - 1.200} /></g>)}</g>
        ))}
      </g>
      <Offshore />
      <g fill="#a9cbd0" opacity=".5" fontSize="8" fontFamily="var(--font-body)" fontStyle="italic">
        {SOUNDINGS.map((m, i) => <text key={i} x={m.x.toFixed(1)} y={m.y.toFixed(1)}>{Math.round(8 + m.s * 40 + ((i * 7) % 23))}</text>)}
      </g>

      <path d={LAND} fill="#1a1109" opacity=".45" transform="translate(3 5)" />
      <path d={LAND} fill="url(#bd-land)" stroke="#2b1d10" strokeWidth="2" strokeLinejoin="round" />
      {ISLANDS.map((d) => <path key={d} d={d} fill="#c9b27d" stroke="#2b1d10" strokeWidth="1.300" strokeLinejoin="round" />)}
      <g clipPath="url(#bd-landclip)">
        <ellipse cx="345" cy="500" rx="330" ry="175" fill="url(#bd-portland)" /><ellipse cx="340" cy="190" rx="390" ry="210" fill="url(#bd-bangor)" />
        <ellipse cx="1000" cy="190" rx="345" ry="195" fill="url(#bd-eastport)" /><ellipse cx="885" cy="490" rx="285" ry="175" fill="url(#bd-bar_harbor)" />
        <path d={LAND} fill="none" stroke="#3c2a16" strokeWidth="11" strokeDasharray=".8 3" opacity=".42" />
        <path d="M62 350Q180 366 300 350T520 350 634 366M752-1040Q744-760 716-540 670-120 690 40T716 250 660 352M704 330Q800 356 900 338T1020 336" fill="none" stroke="#5c3c1e" strokeWidth="1.300" strokeDasharray="8 3 1.500 3" opacity=".55" />
        <Inland />
        <path d={RIVER} fill="none" stroke="#2b1d10" strokeWidth="9.500" /><path d={RIVER} fill="none" stroke="#3f7480" strokeWidth="7" /><path d={RIVER} fill="none" stroke={FOAM} strokeWidth="1" strokeDasharray="9 7" />
        <rect {...CHART_BLEED} fill="url(#bd-stipple)" />
      </g>
      <g>{use('#bd-tree', TREES, 1.1)}{use('#bd-rock', GRANITE)}{use('#bd-marsh', MARSH)}{use('#bd-house', HOUSES)}</g>
      <g fontFamily="var(--font-display)" fill="#cfe3e4" opacity=".62" textAnchor="middle">
        <text x="1140" y="652" fontSize="13" letterSpacing="3.500">GULF OF MAINE</text>
        <text x="1706" y="330" fontSize="19" letterSpacing="9" opacity=".7" transform="rotate(-6 1706 330)">ATLANTIC OCEAN</text>
        <text x="1412" y="504" fontSize="10" fontStyle="italic" fontFamily="var(--font-body)">Mt. Desert Rock</text><text x="1502" y="92" fontSize="10.500" fontStyle="italic" fontFamily="var(--font-body)">Grand Manan</text>
        <text x="659" y="494" fontSize="10.500" letterSpacing="1" fontStyle="italic" fontWeight="600" fontFamily="var(--font-body)" transform="rotate(-86 659 494)">Penobscot Bay</text>
      </g>
      <Whirlpool />
      <CompassRose />
      <Cartouche />
      <Legend />
      <Lighthouse x={light.x} y={light.y} bearing={142} />
      <Lighthouse x={bass.x} y={bass.y} bearing={-10} />
      <g pointerEvents="none" opacity=".6">
        {([[1180, 400, 150, 26], [1440, 560, 240, 40], [1120, 668, 260, 28], [60, 690, 220, 26], [700, 690, 200, 22], [1640, 220, 260, 44]] as const).map(([x, y, rx, ry]) => (
          <ellipse key={x} cx={x} cy={y} rx={rx} ry={ry} fill="url(#bd-fog)" />
        ))}
      </g>
    </g>
  );
});
