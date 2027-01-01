import { describe, expect, it } from 'vitest';
import { BOARD_EDGES, LOCATIONS, LOCATION_IDS } from '../engine/catalog';
import { FIXTURE_IDS, FIXTURE_TRACES, GAME_FIXTURES } from '../engine/fixtures';
import type { BoardVisualSnapshot, LocationId, MapCoordinate, ResolutionEvent } from '../engine/types';
import { CHART_BOUNDS, LABEL_HEIGHT, NODE_LAYOUT, edgePoints, labelWidth, nodeRadius } from './boardLayout';
import { TAG_HEIGHT, placedCause, spawnCause, tagBox, tagSpot, tagWidth } from './spawnCause';

const table = GAME_FIXTURES.midgame_crisis.state;
const snap = (cultistSupply: number): BoardVisualSnapshot => ({
  locations: table.locations, gates: table.gates, investigators: {}, cultistSupply, shoggothSupply: 2, revealedOldOnesCount: 1, summoningRate: 2, actionsRemaining: 3, turnPhase: 'summon', outcome: { status: 'ongoing' },
});
const event = (kind: ResolutionEvent['kind'], title: string, patch: Partial<ResolutionEvent> = {}): ResolutionEvent => ({
  seq: 1, kind, severity: 'info', title, narrative: '', affectedLocations: ['cedar_chapel'], before: snap(10), after: snap(9), ...patch,
});
const label = (...args: Parameters<typeof event>) => spawnCause(event(...args))?.label;

describe('spawnCause', () => {
  it('names what placed each Cultist, and how many', () => {
    expect(label('cultist_placed', 'Summoning Card: +1 Cultist at Cedar Chapel')).toBe('+1 · Summoning Card');
    expect(label('cultist_placed', 'Sanity Die (Ambush!): +1 Cultist at Cedar Chapel (1/2)')).toBe('+1 · Ambush Die!');
    expect(label('cultist_placed', 'Sanity Die (Ambush!): +2 Cultists at Cedar Chapel', { after: snap(8) })).toBe('+2 · Ambush Die!');
    expect(label('cultist_placed', 'Dagon Awakens: +1 Cultist at Quoddy Infirmary (Gate)', { affectedOldOne: 'dagon' })).toBe('+1 · Dagon');
    expect(label('cultist_placed', 'Shub-Niggurath: +1 Cultist at Cedar Chapel', { affectedOldOne: 'shub_niggurath' })).toBe('+1 · Shub-Niggurath');
    expect(label('cultist_placed', 'Atlach-Nacha Choice: +1 Cultist at Cedar Chapel', { affectedOldOne: 'atlach_nacha' })).toBe('+1 · Atlach-Nacha');
    expect(label('cultist_placed', 'Insane Harpooner: +1 Cultist at Cedar Chapel')).toBe('+1 · Insane Harpooner');
    expect(label('cultist_placed', 'Setup: Cultists at Cedar Chapel', { after: snap(7) })).toBe('+3 · Setup');
  });

  it('names what brought a Shoggoth, a Rite and a Ward', () => {
    expect(label('shoggoth_placed', 'Dread Rising (Step 3): Shoggoth spawns at Cedar Chapel')).toBe('Shoggoth · Dread Rising!');
    expect(label('shoggoth_placed', 'Hastur Awakens: Shoggoth spawns at Cedar Chapel', { affectedOldOne: 'hastur' })).toBe('Shoggoth · Hastur!');
    expect(label('shoggoth_placed', 'A Shoggoth rises')).toBe('Shoggoth Spawned!');
    // The narrative tells of the Ambush that led here. The title says what the Rite answers to.
    expect(label('rite_of_awakening', 'Rite of Awakening (4th Cultist at Cedar Chapel)', { narrative: 'A Shoggoth at a Gate, then Dread Rising', affectedOldOne: 'dagon' })).toBe('4th Cultist · Awakening!');
    expect(label('rite_of_awakening', 'Rite of Awakening (Shoggoth entered Gate at Quoddy Infirmary)')).toBe('Shoggoth at Gate · Awakening!');
    expect(label('rite_of_awakening', 'Dread Rising (Step 2): Rite of Awakening')).toBe('Dread Rising · Awakening!');
    expect(label('rite_of_awakening', 'A Rite')).toBe('Rite of Awakening!');
    expect(label('ward_blocked_spawn', 'Ward Blocked Dagon at Portland Head Light (Gate)')).toBe('Warded · Blocked!');
    expect(label('cultist_defeated', 'Cultist Defeated')).toBeUndefined();
  });

  it('speaks for every token the engine itself sets down', () => {
    const events = FIXTURE_IDS.flatMap((id) => FIXTURE_TRACES[id]).filter((e) => ['cultist_placed', 'shoggoth_placed', 'rite_of_awakening', 'ward_blocked_spawn'].includes(e.kind));
    expect(events.length).toBeGreaterThan(0);
    for (const e of events) expect(spawnCause(e), e.title).not.toBeNull();
  });

  it('pins nothing where no place was struck', () => {
    expect(placedCause(null)).toBeNull();
    expect(placedCause(event('rite_of_awakening', 'Dread Rising (Step 2): Rite of Awakening', { affectedLocations: [] }))).toBeNull();
    expect(placedCause(event('ward_blocked_spawn', 'Ward Blocked'))).toMatchObject({ locationId: 'cedar_chapel', tone: 'ward', seq: 1 });
  });
});

describe('tagSpot', () => {
  it('keeps the longest tag on the chart at every place and every size it is drawn', () => {
    const chart = CHART_BOUNDS;
    for (const scale of [1, 1.2, 1.7, 2.2]) {
      const [w, h] = [(tagWidth('Shoggoth at Gate · Awakening!') + 8) * scale, TAG_HEIGHT * scale];
      for (const id of LOCATION_IDS) {
        const box = tagBox(id, tagSpot(id, w, h, chart), w, h);
        expect(box.x0, `${id} at ${scale}`).toBeGreaterThanOrEqual(0);
        expect(box.x1, `${id} at ${scale}`).toBeLessThanOrEqual(chart.width);
        expect(box.y0, `${id} at ${scale}`).toBeGreaterThanOrEqual(chart.top);
        expect(box.y1, `${id} at ${scale}`).toBeLessThanOrEqual(chart.bottom);
      }
    }
  });
});

describe('the chart', () => {
  const spot = (id: LocationId, [dx, dy]: readonly [number, number] = [0, 0]): MapCoordinate => ({ x: LOCATIONS[id].coords.x + dx, y: LOCATIONS[id].coords.y + dy });
  const gap = (a: MapCoordinate, b: MapCoordinate) => Math.hypot(a.x - b.x, a.y - b.y);
  /** From a point to the nearest edge of a place's name, lettered as large as a desktop ever draws it. */
  const gapToName = (p: MapCoordinate, id: LocationId) => {
    const at = spot(id, NODE_LAYOUT[id].label);
    return Math.hypot(Math.max(0, Math.abs(p.x - at.x) - labelWidth(LOCATIONS[id].name) * 0.57), Math.max(0, Math.abs(p.y - at.y) - LABEL_HEIGHT * 0.57));
  };

  it('leaves every Shoggoth room of its own, however full the coast', () => {
    for (const id of LOCATION_IDS) {
      const beast = spot(id, NODE_LAYOUT[id].shoggoth);
      for (const other of LOCATION_IDS) {
        expect(gap(beast, spot(other)) - nodeRadius(other), `${id} beside the medallion of ${other}`).toBeGreaterThan(32);
        expect(gap(beast, spot(other, NODE_LAYOUT[other].cultists)), `${id} beside the Cultists of ${other}`).toBeGreaterThan(32 + 19);
        expect(gapToName(beast, other), `${id} beside the name of ${other}`).toBeGreaterThan(31);
      }
    }
  });

  it('draws 31 routes that never cross, all well inside the frame', () => {
    const lines = BOARD_EDGES.map((edge) => edgePoints(edge));
    const turn = (a: MapCoordinate, b: MapCoordinate, c: MapCoordinate) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    const crosses = (a: readonly MapCoordinate[], b: readonly MapCoordinate[]) => a.slice(1).some((q, i) => b.slice(1).some((s, k) => turn(a[i]!, q, b[k]!) * turn(a[i]!, q, s) < 0 && turn(b[k]!, s, a[i]!) * turn(b[k]!, s, q) < 0));
    expect(lines).toHaveLength(31);
    lines.forEach((a, i) => lines.slice(i + 1).forEach((b, k) => expect(crosses(a, b), `route ${i} and route ${i + 1 + k}`).toBe(false)));
    for (const { x, y } of lines.flat()) {
      expect(Math.min(x, CHART_BOUNDS.width - x)).toBeGreaterThan(100);
      expect(Math.min(y - CHART_BOUNDS.top, CHART_BOUNDS.bottom - y)).toBeGreaterThan(40);
    }
  });
});
