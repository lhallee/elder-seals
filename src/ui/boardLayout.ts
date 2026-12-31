/**
 * Hand-tuned placement for the 24 medallions. Every offset is relative to the
 * catalog coordinate, so tokens, labels and roads each keep their own ground.
 */
import { BOARD_EDGES, LOCATIONS, LOCATION_IDS } from '../engine/catalog';
import type { BoardEdge, LocationId, MapCoordinate } from '../engine/types';

export interface NodeLayout {
  /** Centre of the name pill. */
  readonly label: readonly [number, number];
  readonly cultists: readonly [number, number];
  readonly shoggoth: readonly [number, number];
  readonly pawns: readonly [number, number];
  /** Direction further pawns extend in. */
  readonly pawnDir: -1 | 1;
}

const n = (
  label: [number, number],
  cultists: [number, number],
  shoggoth: [number, number],
  pawns: [number, number],
  pawnDir: -1 | 1,
): NodeLayout => ({ label, cultists, shoggoth, pawns, pawnDir });

export const NODE_LAYOUT: Readonly<Record<LocationId, NodeLayout>> = {
  union_station: n([0, 35], [31, -29], [-34, -33], [-42, 2], -1),
  observatory_hill: n([-16, -38], [9, 44], [46, -10], [-40, -14], -1),
  old_port_precinct: n([87, 0], [8, -40], [42, 34], [44, -25], 1),
  portland_head_light: n([-31, 42], [-46, -20], [-14, -49], [-46, 12], -1),
  custom_house_lodge: n([0, 41], [-20, -36], [44, -8], [-38, 19], -1),
  munjoy_wharf: n([-16, 36], [39, -15], [17, -48], [-41, 8], -1),

  kenduskeag_cafe: n([83, 0], [-39, -17], [-40, 21], [37, 26], 1),
  sawmill_ruins: n([0, 42], [46, -17], [-47, -8], [0, -44], -1),
  cedar_chapel: n([0, -36], [4, 41], [-43, 11], [41, -2], 1),
  penobscot_inn: n([73, 0], [41, -27], [38, 29], [-38, -11], -1),
  timber_homestead: n([3, 38], [39, -22], [-43, 7], [-15, -40], -1),
  caribou_bog: n([0, -35], [41, -5], [-8, 45], [-41, 15], -1),

  quoddy_shipyard: n([-72, 33], [-42, 1], [43, -8], [15, -40], 1),
  passamaquoddy_infirmary: n([0, -39], [47, -9], [30, 45], [-48, 24], -1),
  sardine_cannery: n([0, -36], [-3, 41], [-41, 39], [-39, -10], -1),
  old_sow_promenade: n([0, -36], [-41, -3], [-22, 41], [41, 14], 1),
  tidewater_curios: n([-32, 38], [-41, 3], [45, -7], [-1, -42], -1),
  tidal_wharves: n([73, 0], [39, -27], [-43, -4], [-37, 31], -1),

  acadia_pines: n([70, 0], [39, -27], [37, 32], [-39, -17], -1),
  jordan_pond_lodge: n([-46, 37], [-41, 0], [21, -45], [50, -18], 1),
  harbor_fish_market: n([48, 34], [-41, 0], [-2, -49], [45, -19], 1),
  thunder_hole_wharf: n([87, 0], [29, -37], [42, 34], [-37, -24], -1),
  criterion_theater: n([-32, 36], [-41, -5], [-17, -45], [39, 23], 1),
  bass_harbor_light: n([88, -21], [0, 45], [44, 23], [-43, -22], -1),
};

export const nodeRadius = (id: LocationId): number => (LOCATIONS[id].isGate ? 25 : 20);
export const labelWidth = (name: string): number => name.length * 6 + 16;
export const LABEL_HEIGHT = 17;

/** Town title nudges away from the catalog anchor so medallion labels stay clear. */
export const TOWN_TITLE_OFFSET = {
  portland: [6, 6],
  bangor: [-14, -20],
  eastport: [24, -26],
  bar_harbor: [-8, 11],
} as const;

export function edgePoints(edge: BoardEdge): readonly MapCoordinate[] {
  return [LOCATIONS[edge.from].coords, ...(edge.waypoints ?? []), LOCATIONS[edge.to].coords];
}

/** Catmull-Rom spline through every point, written as cubic Bezier segments. */
export function smoothPath(points: readonly MapCoordinate[]): string {
  const at = (i: number) => points[Math.max(0, Math.min(points.length - 1, i))]!;
  let d = `M${at(0).x} ${at(0).y}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    d += ` C${p1.x + (p2.x - p0.x) / 6} ${p1.y + (p2.y - p0.y) / 6} ${p2.x - (p3.x - p1.x) / 6} ${p2.y - (p3.y - p1.y) / 6} ${p2.x} ${p2.y}`;
  }
  return d;
}

export function edgePath(edge: BoardEdge): string {
  return smoothPath(edgePoints(edge));
}

export function findEdge(a: LocationId, b: LocationId): BoardEdge | undefined {
  return BOARD_EDGES.find((e) => (e.from === a && e.to === b) || (e.from === b && e.to === a));
}

/** Path along board edges for a multi-step route, honouring sea-lane curves. */
export function routePath(route: readonly LocationId[]): string {
  const points: MapCoordinate[] = [];
  route.forEach((id, i) => {
    const prev = route[i - 1];
    if (prev) {
      const edge = findEdge(prev, id);
      const mid = [...(edge?.waypoints ?? [])];
      if (edge && edge.from !== prev) mid.reverse();
      points.push(...mid);
    }
    points.push(LOCATIONS[id].coords);
  });
  return points.length > 1 ? smoothPath(points) : '';
}

function segmentDistance(p: MapCoordinate, a: MapCoordinate, b: MapCoordinate): number {
  const [dx, dy] = [b.x - a.x, b.y - a.y];
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}

/** True when decorative scenery at this point would not crowd a node, label or road. */
export function isOpenGround(p: MapCoordinate): boolean {
  for (const id of LOCATION_IDS) {
    const { coords, name } = LOCATIONS[id];
    if (Math.hypot(p.x - coords.x, p.y - coords.y) < 36) return false;
    const [lx, ly] = NODE_LAYOUT[id].label;
    if (Math.abs(p.x - coords.x - lx) < labelWidth(name) / 2 + 9 && Math.abs(p.y - coords.y - ly) < 21) return false;
  }
  return BOARD_EDGES.every((edge) => {
    const pts = edgePoints(edge);
    return pts.slice(1).every((b, i) => segmentDistance(p, pts[i]!, b) > 15);
  });
}
