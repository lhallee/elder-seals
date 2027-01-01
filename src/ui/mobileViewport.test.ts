import { describe, expect, it } from 'vitest';
import { FITTED, centredOn, chartFrame, clampView, coverZoom, onScreen, revealed, zoomAbout } from './mobileViewport';

const portrait = chartFrame(390, 590, 1000, 662);

describe('Chart panning and zooming', () => {
  it('keeps the chart point under the pinch midpoint as the fingers spread and travel', () => {
    const before = { s: 1.5, x: -90, y: -40 };
    const [from, to] = [{ x: 120, y: 300 }, { x: 150, y: 280 }];
    const under = { x: (from.x - before.x) / before.s, y: (from.y - before.y) / before.s };
    const after = zoomAbout(before, 2.4, from, to);
    expect(onScreen(under, after).x).toBeCloseTo(to.x);
    expect(onScreen(under, after).y).toBeCloseTo(to.y);
  });

  it('holds the zoom between 1x and 3x', () => {
    expect(zoomAbout(FITTED, 9, { x: 0, y: 0 }).s).toBe(3);
    expect(zoomAbout(FITTED, 0.2, { x: 0, y: 0 }).s).toBe(1);
  });

  it('never lets the chart leave the frame, however far it is thrown', () => {
    for (const s of [1, 1.4, 2.1, 3]) {
      for (const [x, y] of [[9999, 9999], [-9999, -9999], [9999, -9999]] as const) {
        const v = clampView({ s, x, y }, portrait);
        const [a, b] = [onScreen({ x: portrait.left, y: portrait.top }, v), onScreen({ x: portrait.left + portrait.width, y: portrait.top + portrait.height }, v)];
        // Across each axis the chart covers the frame, give or take its bleed, or sits wholly inside it.
        for (const [lo, hi, size] of [[a.x, b.x, portrait.w], [a.y, b.y, portrait.h]] as const) expect(hi - lo <= size + 0.01 ? lo >= -0.01 && hi <= size + 0.01 : lo <= 36.01 && hi >= size - 36.01).toBe(true);
      }
    }
  });

  it('fits exactly at 1x', () => {
    expect(clampView({ s: 1, x: 300, y: -200 }, portrait)).toEqual(FITTED);
    expect(coverZoom(portrait)).toBe(2.1);
  });

  it('pans an event into view only when it lies outside the comfortable middle', () => {
    const near = { x: 200, y: 300 };
    const seen = clampView(centredOn(near, 2, portrait), portrait);
    expect(revealed([near], seen, portrait)).toBe(seen);
    const far = { x: portrait.left + portrait.width * 0.9, y: portrait.top + portrait.height * 0.2 };
    const moved = revealed([far], clampView(centredOn({ x: 40, y: 380 }, 2.1, portrait), portrait), portrait);
    const at = onScreen(far, moved);
    expect(moved.s).toBe(2.1);
    expect(at.x).toBeGreaterThan(30);
    expect(at.x).toBeLessThan(portrait.w - 30);
    expect(at.y).toBeGreaterThan(30);
    expect(at.y).toBeLessThan(portrait.h - 30);
  });
});
