/** Engraved Gulf of Maine chart. Bleeds past the 1000x700 field so wide stages stay fully charted. */
import { memo } from 'react';
import { LOCATIONS } from '../engine/catalog';
import { isOpenGround } from '../ui/boardLayout';

const LAND =
  'M-420-80H1012Q990-30 962 8 940 40 950 72 962 98 946 124 926 146 944 172 968 196 962 236 974 262 962 290 940 318 902 304 872 286 846 304 822 322 800 306 776 296 758 318 740 344 768 362 806 376 800 408 780 432 812 452 846 474 830 512 812 540 796 566 794 604 770 632 738 648 706 640 690 622 668 640 640 648 612 634 598 616 572 626 548 634 516 632 508 606 512 572 494 548 480 516 496 488 512 462 498 436 478 408 486 384 482 360 470 344 458 330 454 356 460 384 452 412 436 434 452 462 446 492 424 508 440 536 432 566 446 588 440 620 424 642 396 650 366 640 352 618 330 628 308 640 286 622 262 604 240 612 224 634 200 640 186 618 160 604 138 616 116 632 96 606 70 588 40 600 10 612-30 590-80 600-130 590-420 610Z';

const ISLANDS = [
  'M92 648q12-10 24-1t-4 14-24-2 4-11z', 'M330 662q14-8 24 1t-8 12-20-3 4-10z', 'M214 664q9-7 17 0t-6 10-14-3 3-7z', 'M462 660q9-9 18 0t-5 11-15-4 2-7z',
  'M852 566q11-8 19 1t-6 11-16-4 3-8z', 'M986 316q9-10 18 1t-6 12-14-4 2-9z', 'M984 78q8-9 16 1t-6 11-13-5 3-7z', 'M468 420q6-6 11 1t-5 9-8-4 2-6z', 'M-60 652q16-12 32 0t-8 16-28-4 4-12z',
];

const RIVER = 'M322-80C300-10 440 62 442 148S398 220 416 256 440 320 464 350';

function jitter(seed: number) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

interface Mark { x: number; y: number; s: number }
function scatter(seed: number, count: number, box: [number, number, number, number]): Mark[] {
  const r = jitter(seed);
  const marks: Mark[] = [];
  for (let tries = 0; marks.length < count && tries < count * 14; tries += 1) {
    const p = { x: box[0] + r() * (box[2] - box[0]), y: box[1] + r() * (box[3] - box[1]), s: 0.72 + r() * 0.6 };
    if (isOpenGround(p) && marks.every((m) => Math.hypot(m.x - p.x, m.y - p.y) > 11)) marks.push(p);
  }
  return marks.sort((a, b) => a.y - b.y);
}

const TREES = [...scatter(41, 150, [-130, -4, 480, 330]), ...scatter(97, 26, [600, 330, 740, 460]), ...scatter(13, 22, [-130, 330, 90, 570])];
const GRANITE = [...scatter(71, 30, [515, 400, 800, 610])];
const MARSH = [...scatter(29, 34, [560, 20, 930, 290])];
const HOUSES = [...scatter(53, 24, [150, 420, 430, 600])];
const SOUNDINGS = scatter(7, 46, [800, 320, 1120, 690]).concat(scatter(19, 16, [-120, 625, 120, 690]), scatter(23, 14, [430, 640, 800, 696]));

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

function CompassRose() {
  return (
    <g transform="translate(948 636)">
      <circle r="47" fill="#0d1f2b" opacity=".82" />
      <circle r="46" fill="none" stroke="url(#es-brass)" strokeWidth="2.6" />
      <circle r="38" fill="none" stroke="#b89347" strokeWidth=".7" />
      {Array.from({ length: 72 }, (_, i) => <path key={i} d={`M0-46V${i % 6 ? -43 : -39}`} stroke="#d9b563" strokeWidth={i % 6 ? 0.5 : 1.1} transform={`rotate(${i * 5})`} />)}
      {[45, 135, 225, 315].map((a) => <g key={a} transform={`rotate(${a})`}><path d="M0-26L4-4 0 0Z" fill="#8a6b30" /><path d="M0-26L-4-4 0 0Z" fill="#e8d3a0" /></g>)}
      {[0, 90, 180, 270].map((a) => <g key={a} transform={`rotate(${a})`} stroke="#1b1206" strokeWidth=".5"><path d="M0-37L6-6 0 0Z" fill={a === 0 ? '#a12b3d' : '#785c26'} /><path d="M0-37L-6-6 0 0Z" fill="#f3e3b8" /></g>)}
      <circle r="4.500" fill="url(#es-brass)" stroke="#1b1206" />
      <path d="M0-56l-3.500 5h7zM-5-60V-51" fill="#d9b563" stroke="none" />
      <text y="-51" textAnchor="middle" fontSize="11" fontWeight="700" fill="#f3dda0" fontFamily="var(--font-display)">N</text>
    </g>
  );
}

function Whirlpool() {
  return (
    <g transform="translate(1004 188)" pointerEvents="none">
      <g fill="none" stroke="#a9d9d6" strokeWidth="1.300" opacity=".8">
        {[0, 60, 120, 180, 240, 300].map((a) => <path key={a} d="M0 0Q8-3 9-12T-3-26" transform={`rotate(${a})`} />)}
        <path d="M0 0C5-5 12-2 11 6S-3 17-11 9-15-13-3-18 21-13 23 2 11 27-5 26" strokeWidth=".8" opacity=".7" />
        <circle r="28" strokeDasharray="14 7" opacity=".6" /><circle r="34" strokeDasharray="7 11" opacity=".4" />
      </g>
      <circle r="4.500" fill="#050b10" />
      <text y="47" textAnchor="middle" fontSize="9.500" fontStyle="italic" fill="#a9d9d6" fontFamily="var(--font-body)">Old Sow Whirlpool</text>
    </g>
  );
}

function Cartouche() {
  return (
    <g transform="translate(482 42)" textAnchor="middle">
      <path d="M-92-22Q-100-22-100-30H100Q100-22 92-22V18Q100 18 100 26H-100Q-100 18-92 18Z" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.400" />
      <path d="M-88-19H88V15H-88Z" fill="none" stroke="#241b13" strokeWidth=".7" />
      <path d="M-100-30q-9 6-3 14t-2 14 2 14 3 14M100-30q9 6 3 14t2 14-2 14-3 14" fill="none" stroke="#6d4b22" strokeWidth="2.200" />
      <text y="-3" fontSize="16.500" fontWeight="700" letterSpacing="2.200" fill="#241b13" fontFamily="var(--font-display)">ELDER SEALS</text>
      <text y="10" fontSize="9" fontWeight="600" letterSpacing="1.700" fill="#7a2c24" fontFamily="var(--font-display)">COAST OF MAINE, 1926</text>
    </g>
  );
}

/** Sits in the open Gulf inside the packet route, clear of every node, label and lane. */
function Legend() {
  const row = (i: number) => 13 + i * 13.6;
  const names = ['Road', 'Railroad', 'Night packet', 'Gate', 'Bus Stop', 'Sanctuary', 'Start', '10 miles'];
  const dots = ['#1d3a4d', '#1f6a55', '#7a2c24'];
  return (
    <g transform="translate(829 326)">
      <rect width="104" height="122" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.3" />
      <rect x="2.800" y="2.800" width="98.400" height="116.400" fill="none" stroke="#241b13" strokeWidth=".6" />
      <g fill="none">
        <path d={`M8 ${row(0)}h20`} stroke="#241b13" strokeWidth="4.400" /><path d={`M8 ${row(0)}h20`} stroke="#f4e7c6" strokeWidth="2.200" />
        <path d={`M8 ${row(1)}h20`} stroke="#241b13" strokeWidth="1.500" /><path d={`M8 ${row(1)}h20`} stroke="#241b13" strokeWidth="6" strokeDasharray="1.400 3" />
        <path d={`M8 ${row(2)}h20`} stroke="#1f5e78" strokeWidth="2.200" strokeDasharray="5 2.500" />
        <circle cx="18" cy={row(3)} r="5" fill="url(#es-rift)" stroke="#241b13" />
        {dots.map((c, i) => <circle key={c} cx="18" cy={row(4 + i)} r="4.600" fill={c} stroke="#b89347" strokeWidth="1.500" />)}
        <path d={`M8 ${row(7)}h20M8 ${row(7) - 3}v6M18 ${row(7) - 2}v4M28 ${row(7) - 3}v6`} stroke="#241b13" />
      </g>
      {names.map((name, i) => <text key={name} x="35" y={row(i) + 3.400} fontSize="11" fontWeight="600" fill="#241b13" fontFamily="var(--font-body)">{name}</text>)}
    </g>
  );
}

export const MaineNauticalBackdropSvg = memo(function MaineNauticalBackdropSvg() {
  const light = LOCATIONS.portland_head_light.coords;
  const bass = LOCATIONS.bass_harbor_light.coords;
  return (
    <g>
      <defs>
        <radialGradient id="bd-sea" cx=".62" cy=".72" r=".75"><stop offset="0" stopColor="#2b5466" /><stop offset=".55" stopColor="#1b3a4b" /><stop offset="1" stopColor="#0f2330" /></radialGradient>
        <radialGradient id="bd-land" cx=".42" cy=".4" r=".75"><stop offset="0" stopColor="#dfcda3" /><stop offset=".55" stopColor="#cbb582" /><stop offset="1" stopColor="#a18a5a" /></radialGradient>
        <linearGradient id="bd-beam" x1="0" x2="1"><stop offset="0" stopColor="#ffe9a6" stopOpacity=".24" /><stop offset=".55" stopColor="#ffe9a6" stopOpacity=".08" /><stop offset="1" stopColor="#ffe9a6" stopOpacity="0" /></linearGradient>
        <linearGradient id="bd-beam-b" x1="1" x2="0"><stop offset="0" stopColor="#ffe9a6" stopOpacity=".2" /><stop offset=".55" stopColor="#ffe9a6" stopOpacity=".06" /><stop offset="1" stopColor="#ffe9a6" stopOpacity="0" /></linearGradient>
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
      </defs>

      <rect x="-420" y="-80" width="1840" height="860" fill="url(#bd-sea)" />
      <rect x="-420" y="-80" width="1840" height="860" fill="url(#bd-waves)" />
      <g stroke="#d9c48a" strokeWidth=".6" opacity=".2">
        {Array.from({ length: 32 }, (_, i) => { const a = (i * Math.PI) / 16; return <path key={i} d={`M948 636L${948 + 1500 * Math.cos(a)} ${636 + 1500 * Math.sin(a)}`} />; })}
      </g>
      {/* Bathymetric rings: paired strokes leave a hairline at each depth. */}
      <g fill="none" strokeLinejoin="round">
        {([[114, '#25495a'], [66, '#2f5c69'], [28, '#457b81']] as const).map(([w, c]) => (
          <g key={w}><path d={LAND} stroke="#a8ccd0" strokeOpacity=".5" strokeWidth={w} /><path d={LAND} stroke={c} strokeWidth={w - 1.500} />{ISLANDS.map((d) => <g key={d}><path d={d} stroke="#a8ccd0" strokeOpacity=".4" strokeWidth={w * 0.32} /><path d={d} stroke={c} strokeWidth={w * 0.32 - 1.200} /></g>)}</g>
        ))}
      </g>
      <g fill="#a9cbd0" opacity=".5" fontSize="7.500" fontFamily="var(--font-body)" fontStyle="italic">
        {SOUNDINGS.map((m, i) => <text key={i} x={m.x} y={m.y}>{Math.round(8 + m.s * 40 + ((i * 7) % 23))}</text>)}
      </g>

      <path d={LAND} fill="#1a1109" opacity=".45" transform="translate(3 5)" />
      <path d={LAND} fill="url(#bd-land)" stroke="#2b1d10" strokeWidth="2.200" />
      {ISLANDS.map((d) => <path key={d} d={d} fill="#c9b27d" stroke="#2b1d10" strokeWidth="1.300" />)}
      <g clipPath="url(#bd-landclip)">
        <ellipse cx="260" cy="520" rx="270" ry="165" fill="url(#bd-portland)" /><ellipse cx="240" cy="175" rx="320" ry="205" fill="url(#bd-bangor)" />
        <ellipse cx="775" cy="165" rx="265" ry="190" fill="url(#bd-eastport)" /><ellipse cx="660" cy="500" rx="230" ry="175" fill="url(#bd-bar_harbor)" />
        <path d={LAND} fill="none" stroke="#3c2a16" strokeWidth="13" strokeDasharray=".8 3" opacity=".5" />
        <path d="M-420 372Q-60 352 60 356T300 344 454 372M572-80Q532 40 540 140T556 318 500 372M548 318Q640 336 758 316" fill="none" stroke="#5c3c1e" strokeWidth="1.300" strokeDasharray="8 3 1.500 3" opacity=".6" />
        <path d={RIVER} fill="none" stroke="#2b1d10" strokeWidth="9" /><path d={RIVER} fill="none" stroke="#3f7480" strokeWidth="6.500" /><path d={RIVER} fill="none" stroke="#a8ccd0" strokeWidth="1" strokeDasharray="9 7" />
        <path d="M150 340Q170 332 176 344T206 352M62 214q12-9 26 0t-6 12-20-12z" fill="#3f7480" fillOpacity=".55" stroke="#2b1d10" strokeWidth=".9" />
        <rect x="-420" y="-80" width="1840" height="860" fill="url(#bd-stipple)" />
      </g>
      <g>
        {TREES.map((m, i) => <use key={i} href="#bd-tree" transform={`translate(${m.x} ${m.y}) scale(${m.s * 1.100})`} />)}
        {GRANITE.map((m, i) => <use key={i} href="#bd-rock" transform={`translate(${m.x} ${m.y}) scale(${m.s})`} />)}
        {MARSH.map((m, i) => <use key={i} href="#bd-marsh" transform={`translate(${m.x} ${m.y}) scale(${m.s})`} />)}
        {HOUSES.map((m, i) => <use key={i} href="#bd-house" transform={`translate(${m.x} ${m.y}) scale(${m.s})`} />)}
      </g>
      <g fontFamily="var(--font-display)" fill="#cfe3e4" opacity=".62" textAnchor="middle">
        <text x="984" y="452" fontSize="13" letterSpacing="4" transform="rotate(-78 984 452)">GULF OF MAINE</text>
        <text x="466" y="540" fontSize="8" letterSpacing="1.200" fontStyle="italic" fontFamily="var(--font-body)" transform="rotate(-82 466 540)">Penobscot Bay</text>
      </g>
      <Whirlpool />
      <CompassRose />
      <Cartouche />
      <Legend />
      <Lighthouse x={light.x} y={light.y} bearing={2} />
      <Lighthouse x={bass.x} y={bass.y} bearing={-6} />
      <g pointerEvents="none" opacity=".6">
        {([[960, 350, 190, 34], [1040, 480, 220, 40], [840, 690, 260, 30], [80, 690, 200, 26], [560, 700, 180, 22]] as const).map(([x, y, rx, ry]) => (
          <ellipse key={x} cx={x} cy={y} rx={rx} ry={ry} fill="url(#bd-fog)" />
        ))}
      </g>
      <defs><radialGradient id="bd-fog"><stop offset="0" stopColor="#d5e6e6" stopOpacity=".42" /><stop offset="1" stopColor="#d5e6e6" stopOpacity="0" /></radialGradient></defs>
    </g>
  );
});
