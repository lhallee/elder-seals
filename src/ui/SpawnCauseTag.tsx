import { memo } from 'react';
import { LOCATIONS } from '../engine/catalog';
import { TAG_HEIGHT, tagSpot, tagWidth, type PlacedCause, type SpawnCause, type SpawnCauseTone } from './spawnCause';

/** Border and lettering for each kind of cause. Every one sits on the same dark ink. */
const TONE: Readonly<Record<SpawnCauseTone, { readonly edge: string; readonly ink: string; readonly wash: string }>> = {
  summon: { edge: '#ef6a5c', ink: '#ffe3d6', wash: '#4a1519' },
  ambush: { edge: '#ffb02e', ink: '#ffefc2', wash: '#4a2b05' },
  old_one: { edge: '#c08bff', ink: '#f2e4ff', wash: '#34175c' },
  dread: { edge: '#ff4f6d', ink: '#ffe0e4', wash: '#560f20' },
  insane: { edge: '#e07bd0', ink: '#ffe4f8', wash: '#4a1444' },
  rite: { edge: '#ff7a3c', ink: '#ffe9d2', wash: '#5a1a0c' },
  ward: { edge: '#54c8a0', ink: '#d9fff0', wash: '#0f3d2f' },
};

/** The same words beside an event's title. */
export function CausePill({ cause: { label, tone }, slim = false }: { cause: SpawnCause; slim?: boolean }) {
  const { edge, ink, wash } = TONE[tone];
  return (
    <span data-event-cause-pill={tone} className={`inline-flex w-fit flex-none items-center gap-1.5 whitespace-nowrap rounded-full font-bold leading-none ${slim ? 'h-[17px] px-1.5 text-[12px]' : 'h-[21px] px-2.5 text-[13.5px]'}`} style={{ background: `linear-gradient(180deg, ${wash}, #150d09)`, color: ink, boxShadow: `inset 0 0 0 1.5px ${edge}` }}>
      <i className="h-[7px] w-[7px] flex-none rotate-45" style={{ background: edge }} aria-hidden />{label}
    </span>
  );
}

/** Says on the chart itself why a token came down. It lies in the chart's own coordinates, and no finger can land on it. */
export const SpawnCauseTag = memo(function SpawnCauseTag({ cause, chart, scale }: { cause: PlacedCause; chart: { readonly width: number; readonly top: number; readonly bottom: number }; /** The largest this tag will be drawn, which is what it must find room for. */ scale: number }) {
  const { edge, ink, wash } = TONE[cause.tone];
  const { x, y } = LOCATIONS[cause.locationId].coords;
  const [w, h] = [tagWidth(cause.label), TAG_HEIGHT];
  const { side, dx, dy } = tagSpot(cause.locationId, (w + 8) * scale, h * scale, chart);
  // The pin stays put as the tag grows, so its tail always touches the same point beside the place.
  const [left, top] = side === 'right' ? [7, -h / 2] : side === 'left' ? [-w - 7, -h / 2] : side === 'above' ? [-w / 2, -h - 7] : [-w / 2, 7];
  const tail = side === 'right' ? 'M0 0L9-6V6Z' : side === 'left' ? 'M0 0L-9-6V6Z' : side === 'above' ? 'M0 0L-7-9H7Z' : 'M0 0L-7 9H7Z';
  return (
    <g key={cause.seq} transform={`translate(${x + dx} ${y + dy})`} pointerEvents="none" data-spawn-cause={cause.tone} data-spawn-at={cause.locationId} data-tag-side={side}>
      <g className="map-cause"><g className="a-stage">
        <rect x={left + 2} y={top + 3} width={w} height={h} rx={h / 2} fill="#000" opacity=".5" />
        <rect x={left} y={top} width={w} height={h} rx={h / 2} fill="#140d08" stroke={edge} strokeWidth="2.4" />
        <rect x={left + 2.6} y={top + 2.6} width={w - 5.2} height={h / 2 - 2.6} rx={h / 4} fill={wash} opacity=".85" />
        <path d={tail} fill={edge} />
        <path d="M0-5.5L5.5 0 0 5.500-5.500 0Z" fill={edge} transform={`translate(${left + 15} ${top + h / 2})`} />
        <text x={left + 25} y={top + h / 2 + 4.9} textLength={w - 37} lengthAdjust="spacingAndGlyphs" fontSize="15" fontWeight="700" fill={ink} fontFamily="var(--font-body)">{cause.label}</text>
      </g></g>
    </g>
  );
});
