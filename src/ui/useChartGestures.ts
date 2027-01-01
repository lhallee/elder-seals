/**
 * One finger pans, two pinch, a double tap zooms, and a held finger pings. The chart is moved by
 * writing transforms straight to its two layers, so no gesture ever waits on React.
 */
import { useEffect, useMemo, useRef, type MouseEvent, type PointerEvent, type RefObject } from 'react';
import { LOCATIONS, LOCATION_IDS } from '../engine/catalog';
import type { LocationId } from '../engine/types';
import { nodeRadius } from './boardLayout';
import { FITTED, centredOn, clampView, clampZoom, coverZoom, onScreen, revealed, zoomAbout, type ChartFrame, type ChartView, type Point } from './mobileViewport';

/** A finger that strays this far is panning, not tapping or holding. */
const DRIFT = 10;
const HOLD_MS = 450;
const DOUBLE_TAP_MS = 320;
const CLOSE_ZOOM = 2.1;
const ME_ZOOM = 1.8;
/** Half of the 44px every thumb target must span. */
const REACH = 22;

export interface ChartGestureOptions {
  readonly enabled: boolean;
  readonly frame: ChartFrame | null;
  /** Chart coordinate drawn at the top of the fitted chart. */
  readonly chartTop: number;
  /** Where the table opens, and where Me returns to. */
  readonly home: LocationId | null;
  readonly onTapNode: (id: LocationId) => void;
  readonly onTapOpen: () => void;
  readonly onHoldNode: (id: LocationId) => void;
}

export interface ChartGestures {
  /** The engraved backdrop, moved as one picture. */
  readonly paper: RefObject<HTMLDivElement | null>;
  /** Everything that answers a touch. */
  readonly chart: RefObject<SVGGElement | null>;
  readonly svg: RefObject<SVGSVGElement | null>;
  readonly handlers: {
    readonly onPointerDown: (e: PointerEvent<SVGSVGElement>) => void;
    readonly onPointerMove: (e: PointerEvent<SVGSVGElement>) => void;
    readonly onPointerUp: (e: PointerEvent<SVGSVGElement>) => void;
    readonly onPointerCancel: (e: PointerEvent<SVGSVGElement>) => void;
    readonly onClick: (e: MouseEvent<SVGSVGElement>) => void;
    readonly onContextMenu: (e: MouseEvent<SVGSVGElement>) => void;
  };
  readonly zoomBy: (factor: number) => void;
  readonly fit: () => void;
  readonly toMe: () => void;
  /** Pans these places into view while zoomed in. `covered` is what hides the foot of the frame. */
  readonly reveal: (ids: readonly LocationId[], covered?: number) => void;
}

interface Hand {
  readonly pointers: Map<number, Point>;
  start: Point;
  last: Point;
  lastAt: number;
  velocity: Point;
  /** The gesture became a pan, a pinch or a hold, so it is no longer a tap. */
  spent: boolean;
  held: boolean;
  /** Ignores the click a browser sends after a spent gesture. */
  deafUntil: number;
  pinch: { readonly view: ChartView; readonly mid: Point; readonly span: number } | null;
  hold: ReturnType<typeof setTimeout> | undefined;
  tap: { readonly at: number; readonly point: Point } | null;
}

const gap = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

export function useChartGestures(options: ChartGestureOptions): ChartGestures {
  const { enabled, frame } = options;
  const live = useRef(options);
  live.current = options;
  const paper = useRef<HTMLDivElement>(null);
  const chart = useRef<SVGGElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const view = useRef<ChartView>(FITTED);

  const api = useMemo(() => {
    const hand: Hand = { pointers: new Map(), start: FITTED, last: FITTED, lastAt: 0, velocity: { x: 0, y: 0 }, spent: false, held: false, deafUntil: 0, pinch: null, hold: undefined, tap: null };
    let motion = 0;
    let settle: ReturnType<typeof setTimeout> | undefined;

    const fitted = (id: LocationId): Point => {
      const { frame: f, chartTop } = live.current;
      const { x, y } = LOCATIONS[id].coords;
      return { x: f!.left + x * f!.k, y: f!.top + (y - chartTop) * f!.k };
    };

    const paint = (next: ChartView) => {
      const { frame: f, chartTop } = live.current;
      if (!f || !chart.current || !paper.current || !svg.current) return;
      view.current = next;
      const { s, x, y } = next;
      paper.current.style.transform = `translate3d(${x}px,${y}px,0) scale(${s})`;
      chart.current.setAttribute('transform', `translate(${(x + (s - 1) * f.left) / f.k} ${(y + (s - 1) * f.top) / f.k + (1 - s) * chartTop}) scale(${s})`);
      // Names hold a readable size as the chart shrinks, then give way to the town titles.
      const print = 12.4 * f.k * s;
      const style = svg.current.style;
      style.setProperty('--label', String(Math.min(1.5, Math.max(1, 12 / print))));
      style.setProperty('--hit', String(REACH / (f.k * s)));
      svg.current.dataset.zoom = s.toFixed(2);
      svg.current.toggleAttribute('data-far', print < 6.1);
      // The backdrop glides as one texture, then is redrawn sharp once the chart rests.
      paper.current.style.willChange = 'transform';
      clearTimeout(settle);
      settle = setTimeout(() => { if (paper.current) paper.current.style.willChange = ''; }, 180);
    };

    const still = () => cancelAnimationFrame(motion);
    const glideTo = (wanted: ChartView) => {
      const f = live.current.frame;
      if (!f) return;
      still();
      const [from, to] = [view.current, clampView(wanted, f)];
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { paint(to); return; }
      const began = performance.now();
      const step = (now: number) => {
        const t = Math.min(1, Math.max(0, (now - began) / 340));
        const e = 1 - (1 - t) ** 3;
        paint({ s: from.s + (to.s - from.s) * e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e });
        if (t < 1) motion = requestAnimationFrame(step);
      };
      motion = requestAnimationFrame(step);
    };

    /** Lets a flicked chart run on and come to rest. */
    const coast = () => {
      let { x: vx, y: vy } = hand.velocity;
      if (Math.hypot(vx, vy) < 0.25 || performance.now() - hand.lastAt > 60) return;
      let then = performance.now();
      const step = (now: number) => {
        const dt = Math.min(32, Math.max(0, now - then));
        then = now;
        const f = live.current.frame;
        if (!f) return;
        const v = view.current;
        paint(clampView({ s: v.s, x: v.x + vx * dt, y: v.y + vy * dt }, f));
        const drag = 0.994 ** dt;
        vx *= drag;
        vy *= drag;
        if (Math.hypot(vx, vy) > 0.03) motion = requestAnimationFrame(step);
      };
      motion = requestAnimationFrame(step);
    };

    const at = (e: { readonly clientX: number; readonly clientY: number }): Point => {
      const r = svg.current!.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    /** The location whose 44px ring holds `p`. Where rings overlap, the nearest one answers. */
    const nodeAt = (p: Point): LocationId | null => {
      const f = live.current.frame;
      if (!f) return null;
      const v = view.current;
      const near = LOCATION_IDS.map((id) => ({ id, d: gap(onScreen(fitted(id), v), p), reach: Math.max(REACH, nodeRadius(id) * f.k * v.s + 4) })).filter((n) => n.d <= n.reach);
      return near.sort((a, b) => a.d - b.d)[0]?.id ?? null;
    };

    /** A name or ring under the finger counts too, even beyond its own reach. */
    const nodeUnder = (target: EventTarget, p: Point | null): LocationId | null => {
      const el = target instanceof Element ? target : null;
      const named = el?.closest('[data-label]') && el.closest('[data-node]');
      const id = (named || (p && nodeAt(p) ? null : el?.closest('[data-node]')))?.getAttribute('data-node') as LocationId | null | undefined;
      return id ?? (p && nodeAt(p));
    };

    const release = (e: PointerEvent<SVGSVGElement>) => {
      if (!hand.pointers.delete(e.pointerId)) return;
      clearTimeout(hand.hold);
      if (hand.pointers.size === 1) {
        // The finger left behind after a pinch carries on panning from where it is.
        hand.pinch = null;
        hand.last = [...hand.pointers.values()][0]!;
        hand.velocity = { x: 0, y: 0 };
        return;
      }
      if (hand.pointers.size > 0) return;
      if (hand.spent) hand.deafUntil = performance.now() + 350;
      if (hand.spent && !hand.held && !hand.pinch) coast();
      hand.pinch = null;
    };

    return {
      paint,
      glideTo,
      fitted,
      still,
      dispose: () => { still(); clearTimeout(settle); clearTimeout(hand.hold); },
      wheel: (e: WheelEvent) => {
        e.preventDefault();
        const f = live.current.frame;
        if (!f) return;
        still();
        paint(clampView(zoomAbout(view.current, view.current.s * Math.exp(-e.deltaY * 0.002), at(e)), f));
      },
      handlers: {
        onPointerDown: (e: PointerEvent<SVGSVGElement>) => {
          if (e.pointerType === 'mouse' && e.button !== 0) return;
          still();
          const p = at(e);
          hand.pointers.set(e.pointerId, p);
          clearTimeout(hand.hold);
          if (hand.pointers.size === 1) {
            Object.assign(hand, { start: p, last: p, lastAt: performance.now(), velocity: { x: 0, y: 0 }, spent: false, held: false, pinch: null });
            const id = nodeUnder(e.target, p);
            if (id) {
              hand.hold = setTimeout(() => {
                hand.spent = true;
                hand.held = true;
                navigator.vibrate?.(18);
                live.current.onHoldNode(id);
              }, HOLD_MS);
            }
          } else if (hand.pointers.size === 2) {
            const [a, b] = [...hand.pointers.values()] as [Point, Point];
            hand.spent = true;
            hand.pinch = { view: view.current, mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, span: Math.max(24, gap(a, b)) };
          }
        },
        onPointerMove: (e: PointerEvent<SVGSVGElement>) => {
          const f = live.current.frame;
          if (!f || !hand.pointers.has(e.pointerId)) return;
          const p = at(e);
          hand.pointers.set(e.pointerId, p);
          if (hand.pinch) {
            const [a, b] = [...hand.pointers.values()] as [Point, Point];
            const { view: from, mid, span } = hand.pinch;
            paint(clampView(zoomAbout(from, clampZoom((from.s * gap(a, b)) / span), mid, { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }), f));
            return;
          }
          if (hand.pointers.size !== 1 || hand.held) return;
          if (!hand.spent) {
            if (gap(p, hand.start) <= DRIFT) return;
            hand.spent = true;
            clearTimeout(hand.hold);
            hand.last = p;
            hand.lastAt = performance.now();
            svg.current!.setPointerCapture(e.pointerId);
            return;
          }
          const now = performance.now();
          const dt = Math.max(1, now - hand.lastAt);
          const [dx, dy] = [p.x - hand.last.x, p.y - hand.last.y];
          hand.velocity = { x: hand.velocity.x * 0.6 + (dx / dt) * 0.4, y: hand.velocity.y * 0.6 + (dy / dt) * 0.4 };
          Object.assign(hand, { last: p, lastAt: now });
          const v = view.current;
          paint(clampView({ s: v.s, x: v.x + dx, y: v.y + dy }, f));
        },
        onPointerUp: release,
        onPointerCancel: (e: PointerEvent<SVGSVGElement>) => { hand.spent = true; release(e); },
        onClick: (e: MouseEvent<SVGSVGElement>) => {
          if (performance.now() < hand.deafUntil) return;
          // A click sent by a keyboard or a screen reader has no position of its own.
          const p = e.detail > 0 ? at(e) : null;
          const id = nodeUnder(e.target, p);
          if (id) { hand.tap = null; live.current.onTapNode(id); return; }
          const now = performance.now();
          if (p && hand.tap && now - hand.tap.at < DOUBLE_TAP_MS && gap(p, hand.tap.point) < 36) {
            hand.tap = null;
            const v = view.current;
            glideTo(v.s > 1.05 ? FITTED : centredOn({ x: (p.x - v.x) / v.s, y: (p.y - v.y) / v.s }, CLOSE_ZOOM, live.current.frame!));
            return;
          }
          hand.tap = p && { at: now, point: p };
          live.current.onTapOpen();
        },
        onContextMenu: (e: MouseEvent<SVGSVGElement>) => {
          e.preventDefault();
          // A held finger already pinged. Only a mouse button asks for it here.
          if ((e.nativeEvent as globalThis.PointerEvent).pointerType === 'touch' || hand.held) return;
          const id = nodeUnder(e.target, at(e));
          if (id) live.current.onHoldNode(id);
        },
      },
    };
  }, []);

  useEffect(() => api.dispose, [api]);

  // A table opens filled with chart around its investigator. A turned phone starts afresh the same way.
  const shape = frame && `${Math.round(frame.w)}x${Math.round(frame.h)}`;
  const opened = useRef<string | null>(null);
  useEffect(() => {
    if (!enabled || !frame || opened.current === shape) return;
    const { home } = live.current;
    api.still();
    // Only the height changes when a browser bar slides away, and that should not move the chart.
    const turned = opened.current === null || opened.current.split('x')[0] !== String(Math.round(frame.w));
    api.paint(clampView(!turned ? view.current : home ? centredOn(api.fitted(home), coverZoom(frame), frame) : FITTED, frame));
    opened.current = shape;
  }, [api, enabled, frame, shape]);

  useEffect(() => {
    const el = svg.current;
    if (!enabled || !el) return;
    el.addEventListener('wheel', api.wheel, { passive: false });
    return () => el.removeEventListener('wheel', api.wheel);
  }, [api, enabled]);

  return useMemo(() => ({
    paper, chart, svg, handlers: api.handlers,
    zoomBy: (factor: number) => { const f = live.current.frame; if (f) api.glideTo(zoomAbout(view.current, view.current.s * factor, { x: f.w / 2, y: f.h / 2 })); },
    fit: () => api.glideTo(FITTED),
    toMe: () => { const { frame: f, home } = live.current; if (f && home) api.glideTo(centredOn(api.fitted(home), ME_ZOOM, f)); },
    reveal: (ids: readonly LocationId[], covered = 0) => {
      const f = live.current.frame;
      if (!f || view.current.s <= 1.05) return;
      const next = revealed(ids.map(api.fitted), view.current, f, covered);
      if (next !== view.current) api.glideTo(next);
    },
  }), [api]);
}
