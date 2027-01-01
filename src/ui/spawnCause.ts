/** Why a token came down, in a few words, and where on the chart there is room to say so. */
import { LOCATIONS, LOCATION_IDS, OLD_ONES } from '../engine/catalog';
import type { LocationId, OldOneId, ResolutionEvent } from '../engine/types';
import { LABEL_HEIGHT, NODE_LAYOUT, labelWidth, nodeRadius } from './boardLayout';

export type SpawnCauseTone = 'summon' | 'ambush' | 'old_one' | 'dread' | 'insane' | 'rite' | 'ward';

export interface SpawnCause {
  readonly label: string;
  readonly tone: SpawnCauseTone;
}

/** The Old Ones who set tokens down by themselves. */
const SPAWNERS = ['dagon', 'shub_niggurath', 'atlach_nacha', 'hastur'] as const satisfies readonly OldOneId[];

const spawnerOf = (e: ResolutionEvent): OldOneId | undefined => SPAWNERS.find((id) => e.title.includes(OLD_ONES[id].name)) ?? SPAWNERS.find((id) => id === e.affectedOldOne);

function cultistCause(e: ResolutionEvent): SpawnCause {
  const placed = Math.max(1, (e.before?.cultistSupply ?? 0) - (e.after?.cultistSupply ?? 0));
  const from = (source: string, tone: SpawnCauseTone): SpawnCause => ({ label: `+${placed} · ${source}`, tone });
  if (/ambush/i.test(e.title)) return from('Ambush Die!', 'ambush');
  if (/insane\b.*\bharpooner/i.test(e.title)) return from('Insane Harpooner', 'insane');
  const spawner = spawnerOf(e);
  if (spawner) return from(OLD_ONES[spawner].name, 'old_one');
  if (/^setup/i.test(e.title)) return from('Setup', 'summon');
  return from('Summoning Card', 'summon');
}

/** The title is read first. A Rite's narrative retells whatever led up to it, and so names more than one cause. */
function riteCause(e: ResolutionEvent): string {
  for (const words of [e.title, e.narrative]) {
    if (/4th cultist/i.test(words)) return '4th Cultist · Awakening!';
    if (/shoggoth\b.*\bgate/i.test(words)) return 'Shoggoth at Gate · Awakening!';
    if (/dread rising/i.test(words)) return 'Dread Rising · Awakening!';
  }
  return 'Rite of Awakening!';
}

export function spawnCause(e: ResolutionEvent): SpawnCause | null {
  switch (e.kind) {
    case 'cultist_placed': return cultistCause(e);
    case 'shoggoth_placed':
      if (/dread rising/i.test(e.title)) return { label: 'Shoggoth · Dread Rising!', tone: 'dread' };
      return spawnerOf(e) === 'hastur' ? { label: 'Shoggoth · Hastur!', tone: 'old_one' } : { label: 'Shoggoth Spawned!', tone: 'dread' };
    case 'rite_of_awakening': return { label: riteCause(e), tone: 'rite' };
    case 'ward_blocked_spawn': return { label: 'Warded · Blocked!', tone: 'ward' };
    default: return null;
  }
}

/* ------------------------------------- On the chart ------------------------------------- */

/** A cause pinned to the place it struck. */
export interface PlacedCause extends SpawnCause {
  readonly locationId: LocationId;
  readonly seq: number;
}

export function placedCause(e: ResolutionEvent | null | undefined): PlacedCause | null {
  const cause = e && spawnCause(e);
  const locationId = e?.affectedLocations[0];
  return cause && locationId ? { ...cause, locationId, seq: e.seq } : null;
}

export const TAG_HEIGHT = 27;
/** Measured on the heaviest labels, then left a little wide. */
export const tagWidth = (label: string): number => Math.round(label.length * 7.5 + 34);

export type TagSide = 'left' | 'right' | 'above' | 'below';
/** Where a tag is pinned, measured from its place. It grows away from the pin. */
export interface TagSpot { readonly side: TagSide; readonly dx: number; readonly dy: number }

interface Box { readonly x0: number; readonly x1: number; readonly y0: number; readonly y1: number }
const around = (x: number, y: number, w: number, h: number): Box => ({ x0: x - w / 2, x1: x + w / 2, y0: y - h / 2, y1: y + h / 2 });
const overlap = (a: Box, b: Box): number => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));

/** What a tag should rather not cover: the place itself with its tokens, then every neighbour and its name. */
const TAKEN: readonly { readonly id: LocationId; readonly box: Box; readonly own: number; readonly other: number }[] = LOCATION_IDS.flatMap((id) => {
  const { coords: { x, y }, name } = LOCATIONS[id];
  const { label, cultists, shoggoth } = NODE_LAYOUT[id];
  const r = nodeRadius(id) * 2 + 10;
  return [
    { id, box: around(x, y, r, r), own: 6, other: 1.4 },
    { id, box: around(x + cultists[0], y + cultists[1], 38, 38), own: 6, other: 0.8 },
    { id, box: around(x + shoggoth[0], y + shoggoth[1], 42, 42), own: 6, other: 0.8 },
    { id, box: around(x + label[0], y + label[1], labelWidth(name), LABEL_HEIGHT), own: 2, other: 1 },
  ];
});

export function tagBox(id: LocationId, { side, dx, dy }: TagSpot, width: number, height: number): Box {
  const { x, y } = LOCATIONS[id].coords;
  const [px, py] = [x + dx, y + dy];
  return side === 'left' ? { x0: px - width, x1: px, y0: py - height / 2, y1: py + height / 2 } : side === 'right' ? { x0: px, x1: px + width, y0: py - height / 2, y1: py + height / 2 }
    : side === 'above' ? { x0: px - width / 2, x1: px + width / 2, y0: py - height, y1: py } : { x0: px - width / 2, x1: px + width / 2, y0: py, y1: py + height };
}

/** The clearest spot beside a place for a tag of this size. One that would leave the chart is never chosen. */
export function tagSpot(id: LocationId, width: number, height: number, chart: { readonly width: number; readonly top: number; readonly bottom: number }): TagSpot {
  const { x } = LOCATIONS[id].coords;
  const r = nodeRadius(id);
  // Above and below, a wide tag slides along until it is clear of the chart's sides.
  const inset = (slide: number) => Math.max(width / 2 + 4 - x, Math.min(chart.width - width / 2 - 4 - x, slide));
  const spots: TagSpot[] = [
    ...[r + 20, r + 46].flatMap((gap) => [0, -18, 18, -36, 36].flatMap((dy): TagSpot[] => [{ side: 'right', dx: gap, dy }, { side: 'left', dx: -gap, dy }])),
    ...[r + 20, r + 44].flatMap((gap) => [0, -44, 44].flatMap((slide): TagSpot[] => [{ side: 'above', dx: inset(slide), dy: -gap }, { side: 'below', dx: inset(slide), dy: gap }])),
  ];
  const cost = (spot: TagSpot): number => {
    const box = tagBox(id, spot, width, height);
    if (box.x0 < 2 || box.x1 > chart.width - 2 || box.y0 < chart.top + 2 || box.y1 > chart.bottom - 2) return Infinity;
    return TAKEN.reduce((sum, t) => sum + overlap(box, t.box) * (t.id === id ? t.own : t.other), 0) + Math.hypot(spot.dx, spot.dy) * 3;
  };
  return spots.reduce((best, spot) => (cost(spot) < cost(best) ? spot : best));
}
