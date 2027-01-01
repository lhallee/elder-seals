/** Which layout this screen gets, and the plain arithmetic behind panning and zooming the chart. */
import { useEffect, useState, useSyncExternalStore } from 'react';

export const PHONE_QUERY = '(max-width: 899px), (max-height: 500px)';
const LANDSCAPE_QUERY = '(orientation: landscape) and (max-height: 519px)';

function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (notify) => {
      const list = window.matchMedia(query);
      list.addEventListener('change', notify);
      return () => list.removeEventListener('change', notify);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

export interface PhoneLayout {
  /** The thumb-first phone screens replace the desktop ones. */
  readonly isPhone: boolean;
  /** A phone on its side: wide and very short. */
  readonly isLandscapePhone: boolean;
}

/** Follows the screen by itself. There is nothing for a player to switch. */
export function usePhoneLayout(): PhoneLayout {
  const isPhone = useMediaQuery(PHONE_QUERY);
  const short = useMediaQuery(LANDSCAPE_QUERY);
  return { isPhone, isLandscapePhone: isPhone && short };
}

/** Pixels at the foot of the page that an on-screen keyboard covers. */
export function useKeyboardInset(): number {
  const [inset, setInset] = useState(0);
  useEffect(() => {
    const view = window.visualViewport;
    if (!view) return;
    const read = () => setInset(view.scale > 1.01 ? 0 : Math.max(0, Math.round(window.innerHeight - view.height)));
    view.addEventListener('resize', read);
    return () => view.removeEventListener('resize', read);
  }, []);
  return inset;
}

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 3;

export interface Point { readonly x: number; readonly y: number }

/** Where the chart sits: a point at `p` pixels when fitted is drawn at `x + s * p`. */
export interface ChartView { readonly s: number; readonly x: number; readonly y: number }

/** The frame on screen, and the chart within it when fitted. */
export interface ChartFrame {
  readonly w: number;
  readonly h: number;
  /** Pixels per chart unit when fitted. */
  readonly k: number;
  /** Top-left corner and size of the fitted chart. */
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export const FITTED: ChartView = { s: 1, x: 0, y: 0 };
/** The chart may be drawn this far past its own edge, so a border town can clear the controls. */
const BLEED = 36;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const clampZoom = (s: number): number => clamp(s, MIN_ZOOM, MAX_ZOOM);

export function chartFrame(w: number, h: number, chartWidth: number, chartHeight: number): ChartFrame {
  const k = Math.min(w / chartWidth, h / chartHeight);
  const [width, height] = [chartWidth * k, chartHeight * k];
  return { w, h, k, width, height, left: (w - width) / 2, top: (h - height) / 2 };
}

function clampAxis(t: number, s: number, size: number, start: number, length: number): number {
  const span = s * length;
  // Smaller than the frame, the chart rests in the middle. Larger, it always covers the frame.
  return span <= size ? (size - span) / 2 - s * start : clamp(t, size - s * (start + length) - BLEED, BLEED - s * start);
}

export function clampView(v: ChartView, f: ChartFrame): ChartView {
  const s = clampZoom(v.s);
  return { s, x: clampAxis(v.x, s, f.w, f.left, f.width), y: clampAxis(v.y, s, f.h, f.top, f.height) };
}

/** Rescales while the chart under `from` travels to `to`, as it does between two fingers. */
export function zoomAbout(v: ChartView, s: number, from: Point, to: Point = from): ChartView {
  const next = clampZoom(s);
  const ratio = next / v.s;
  return { s: next, x: to.x - (from.x - v.x) * ratio, y: to.y - (from.y - v.y) * ratio };
}

export const onScreen = (p: Point, v: ChartView): Point => ({ x: v.x + v.s * p.x, y: v.y + v.s * p.y });

/** Places fitted point `p` at the middle of the frame, less whatever covers its foot. */
export const centredOn = (p: Point, s: number, f: ChartFrame, covered = 0): ChartView => ({ s, x: f.w / 2 - s * p.x, y: (f.h - covered) / 2 - s * p.y });

/** The view that fills the frame with chart, used when a table opens. */
export const coverZoom = (f: ChartFrame): number => clamp(Math.max(f.w / f.width, f.h / f.height), MIN_ZOOM, 2.1);

/**
 * Brings every point comfortably into the frame with the least change, or returns the same view
 * when they already are. It pulls back only if the points would not fit at this zoom.
 */
export function revealed(points: readonly Point[], v: ChartView, f: ChartFrame, covered = 0): ChartView {
  if (points.length === 0) return v;
  const [xs, ys] = [points.map((p) => p.x), points.map((p) => p.y)];
  const box = { left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
  const [padX, padY] = [Math.min(64, f.w * 0.18), Math.min(64, (f.h - covered) * 0.2)];
  const [a, b] = [onScreen({ x: box.left, y: box.top }, v), onScreen({ x: box.right, y: box.bottom }, v)];
  if (a.x >= padX && b.x <= f.w - padX && a.y >= padY && b.y <= f.h - covered - padY) return v;
  const room = Math.min((f.w - 2 * padX) / Math.max(1, box.right - box.left), (f.h - covered - 2 * padY) / Math.max(1, box.bottom - box.top));
  return clampView(centredOn({ x: (box.left + box.right) / 2, y: (box.top + box.bottom) / 2 }, clampZoom(Math.min(v.s, room)), f, covered), f);
}
