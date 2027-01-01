/**
 * Hand-tuned placement for the 24 medallions. Every offset is relative to the
 * catalog coordinate, so tokens, labels and roads each keep their own ground.
 */
import { BOARD_EDGES, LOCATIONS, LOCATION_IDS, TOWNS, TOWN_IDS } from '../engine/catalog';
import type { BoardEdge, LocationId, MapCoordinate } from '../engine/types';

/** The sheet as it is framed: twice as wide as it is tall, as a desktop table is, so the coast fills it edge to edge. */
export const CHART_VIEW = { x: 0, y: 0, width: 1360, height: 680 } as const;
/** What a tag pinned on the chart must stay within. */
export const CHART_BOUNDS = { width: CHART_VIEW.width, top: CHART_VIEW.y, bottom: CHART_VIEW.y + CHART_VIEW.height } as const;
/** How far the engraving runs on past its frame, so neither an ultrawide table nor an upright phone finds the paper's edge. */
export const CHART_BLEED = { x: -680, y: -900, width: 2720, height: 2640 } as const;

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
  union_station: n([-48, 38], [35, 35], [-59, -12], [40, -23], 1),
  observatory_hill: n([40, -38], [-43, 25], [59, 12], [-40, -23], -1),
  old_port_precinct: n([95, 0], [-25, -43], [36, -53], [0, 46], 1),
  portland_head_light: n([16, 47], [-55, 0], [46, -46], [-13, -49], -1),
  custom_house_lodge: n([0, 42], [48, -28], [-12, -59], [-44, -12], -1),
  munjoy_wharf: n([-16, 42], [13, -48], [59, -12], [-39, -10], -1),

  kenduskeag_cafe: n([-92, 0], [35, 35], [69, -14], [-12, -44], -1),
  sawmill_ruins: n([24, -43], [14, 53], [-46, 46], [-44, -25], -1),
  cedar_chapel: n([-78, 12], [-35, -35], [24, -59], [12, 44], 1),
  penobscot_inn: n([0, -38], [35, 35], [-36, 53], [39, -10], 1),
  timber_homestead: n([88, -26], [-48, 13], [0, 60], [39, 10], 1),
  caribou_bog: n([0, -38], [-48, 13], [0, 60], [40, 0], 1),

  quoddy_shipyard: n([-102, 6], [13, -48], [-24, 59], [39, -10], 1),
  passamaquoddy_infirmary: n([93, -26], [-53, 14], [60, 25], [0, 45], -1),
  sardine_cannery: n([-88, -12], [48, 28], [-12, 59], [39, -10], 1),
  old_sow_promenade: n([-88, 8], [-30, -40], [-39, 59], [39, 10], 1),
  tidewater_curios: n([-32, 42], [-50, 0], [63, 12], [-33, -33], -1),
  tidal_wharves: n([48, -38], [50, 0], [-60, 0], [0, 46], -1),

  acadia_pines: n([-78, -20], [35, -35], [69, 14], [0, 46], 1),
  jordan_pond_lodge: n([-95, 6], [-13, 48], [14, -69], [-40, -23], -1),
  harbor_fish_market: n([82, 12], [-28, -48], [-60, 0], [12, -44], 1),
  thunder_hole_wharf: n([95, -20], [0, 50], [58, 39], [12, -44], -1),
  criterion_theater: n([0, 42], [-13, -48], [-59, -12], [39, 10], 1),
  bass_harbor_light: n([-100, 20], [-28, 50], [64, 13], [-43, -12], -1),
};

export const nodeRadius = (id: LocationId): number => (LOCATIONS[id].isGate ? 25 : 20);
export const labelWidth = (name: string): number => name.length * 6 + 16;
export const LABEL_HEIGHT = 17;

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
  for (const town of TOWN_IDS) {
    const { labelPosition: at, name } = TOWNS[town];
    if (Math.abs(p.x - at.x + 10) < name.length * 7.4 + 32 && Math.abs(p.y - at.y) < 26) return false;
  }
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
