/**
 * One finger pans the board, two pinch it, a double tap zooms, and a wheel zooms under the pointer. Everything drawn
 * rides one stage, and a gesture writes one transform to it, so nothing here ever waits on React or causes a render.
 *
 * It knows the board only as a width and a height in its own units, centred in whatever box the surface fills.
 */
import { useEffect, useMemo, useRef, type MouseEvent, type PointerEvent, type RefObject } from 'react';

export const CASCO_MIN_ZOOM = 1;
export const CASCO_MAX_ZOOM = 3;

/** A finger that strays this far is panning, not tapping. */
const DRIFT = 10;
const DOUBLE_TAP_MS = 320;
const DOUBLE_TAP_SLOP = 36;
const CLOSE_ZOOM = 2.1;
const GLIDE_MS = 340;
/** Half of the 44px every thumb target must span. */
const REACH = 22;
/** The board may be drawn this far past its own edge, so a shore place can clear the controls. */
const BLEED = 30;

export interface CascoPoint { readonly x: number; readonly y: number }

/** A point at `p` pixels on the fitted board is drawn at `x + s * p`. */
interface View { readonly s: number; readonly x: number; readonly y: number }

/** The surface on screen, and the fitted board within it. */
interface Frame { readonly w: number; readonly h: number; readonly k: number; readonly left: number; readonly top: number; readonly width: number; readonly height: number }

const FITTED: View = { s: 1, x: 0, y: 0 };
const ORIGIN: CascoPoint = { x: 0, y: 0 };

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const clampZoom = (s: number): number => clamp(s, CASCO_MIN_ZOOM, CASCO_MAX_ZOOM);
const gap = (a: CascoPoint, b: CascoPoint): number => Math.hypot(a.x - b.x, a.y - b.y);
const between = (a: CascoPoint, b: CascoPoint): CascoPoint => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

function fitFrame(w: number, h: number, boardWidth: number, boardHeight: number): Frame | null {
  if (w <= 0 || h <= 0) return null;
  const k = Math.min(w / boardWidth, h / boardHeight);
  const [width, height] = [boardWidth * k, boardHeight * k];
  return { w, h, k, width, height, left: (w - width) / 2, top: (h - height) / 2 };
}

function clampAxis(t: number, s: number, size: number, start: number, length: number): number {
  const span = s * length;
  // Smaller than the surface, the board rests in the middle. Larger, it always covers it.
  return span <= size ? (size - span) / 2 - s * start : clamp(t, size - s * (start + length) - BLEED, BLEED - s * start);
}

function clampView(v: View, f: Frame): View {
  const s = clampZoom(v.s);
  // Fitted means fitted: the board comes home exactly, with no bleed left over from a pan.
  if (s === 1) return FITTED;
  return { s, x: clampAxis(v.x, s, f.w, f.left, f.width), y: clampAxis(v.y, s, f.h, f.top, f.height) };
}

/** Rescales while the board under `from` travels to `to`, as it does between two fingers. */
function zoomAbout(v: View, s: number, from: CascoPoint, to: CascoPoint = from): View {
  const next = clampZoom(s);
  const ratio = next / v.s;
  return { s: next, x: to.x - (from.x - v.x) * ratio, y: to.y - (from.y - v.y) * ratio };
}

export interface CascoBoardGestureOptions {
  readonly enabled: boolean;
  /** The board's size in its own viewBox units. */
  readonly boardWidth: number;
  readonly boardHeight: number;
  /**
   * A tap that landed on no target of its own, measured in viewBox units from the board's top left corner. `reach` is
   * how far a thumb covers in those units. Return true if the tap was used, and it will not count towards a double tap.
   */
  readonly onTap?: (at: CascoPoint, reach: number) => boolean;
}

export interface CascoBoardGestures {
  /** Takes every touch and never moves. Carries the zoom as `data-zoom`. */
  readonly surface: RefObject<HTMLDivElement | null>;
  /** All that is drawn, moved as one layer. It must fill the surface. */
  readonly stage: RefObject<HTMLDivElement | null>;
  readonly handlers: {
    readonly onPointerDown: (e: PointerEvent<HTMLDivElement>) => void;
    readonly onPointerMove: (e: PointerEvent<HTMLDivElement>) => void;
    readonly onPointerUp: (e: PointerEvent<HTMLDivElement>) => void;
    readonly onPointerCancel: (e: PointerEvent<HTMLDivElement>) => void;
    readonly onClickCapture: (e: MouseEvent<HTMLDivElement>) => void;
    readonly onClick: (e: MouseEvent<HTMLDivElement>) => void;
  };
  /** Zooms about the middle of the surface. */
  readonly zoomBy: (factor: number) => void;
  /** Glides back to the whole board. */
  readonly fit: () => void;
  /** Puts the whole board back at once, with no glide. */
  readonly reset: () => void;
}

interface Hand {
  readonly pointers: Map<number, CascoPoint>;
  start: CascoPoint;
  last: CascoPoint;
  lastAt: number;
  velocity: CascoPoint;
  /** The gesture became a pan or a pinch, so it is no longer a tap. */
  spent: boolean;
  /** Ignores the click a browser sends after a spent gesture. */
  deafUntil: number;
  pinch: { readonly view: View; readonly mid: CascoPoint; readonly span: number } | null;
  tap: { readonly at: number; readonly point: CascoPoint } | null;
}

export function useCascoBoardGestures(options: CascoBoardGestureOptions): CascoBoardGestures {
  const { enabled, boardWidth, boardHeight } = options;
  const live = useRef(options);
  live.current = options;
  const surface = useRef<HTMLDivElement>(null);
  const stage = useRef<HTMLDivElement>(null);

  const api = useMemo(() => {
    const hand: Hand = { pointers: new Map(), start: ORIGIN, last: ORIGIN, lastAt: 0, velocity: ORIGIN, spent: false, deafUntil: 0, pinch: null, tap: null };
    let view = FITTED;
    let frame: Frame | null = null;
    let motion = 0;
    let settle: ReturnType<typeof setTimeout> | undefined;
    /** Where the surface sits on screen, read once as a gesture begins so that no move has to ask for layout. */
    let origin = ORIGIN;

    /** At rest the stage gives up its texture, so it is drawn sharp once at its new scale. */
    const rest = () => {
      if (stage.current) stage.current.style.willChange = 'auto';
      if (surface.current) surface.current.dataset.zoom = view.s.toFixed(2);
    };

    const paint = (next: View) => {
      const el = stage.current;
      if (!el) return;
      el.style.willChange = 'transform';
      clearTimeout(settle);
      settle = setTimeout(rest, 180);
      view = next;
      el.style.transform = `translate3d(${next.x}px, ${next.y}px, 0) scale(${next.s})`;
    };

    const still = () => cancelAnimationFrame(motion);

    const glideTo = (wanted: View) => {
      if (!frame) return;
      still();
      const [from, to] = [view, clampView(wanted, frame)];
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { paint(to); return; }
      const began = performance.now();
      const step = (now: number) => {
        const t = clamp((now - began) / GLIDE_MS, 0, 1);
        const e = 1 - (1 - t) ** 3;
        paint(t === 1 ? to : { s: from.s + (to.s - from.s) * e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e });
        if (t < 1) motion = requestAnimationFrame(step);
      };
      motion = requestAnimationFrame(step);
    };

    /** Lets a flicked board run on and come to rest. */
    const coast = () => {
      let { x: vx, y: vy } = hand.velocity;
      if (Math.hypot(vx, vy) < 0.25 || performance.now() - hand.lastAt > 60) return;
      let then = performance.now();
      const step = (now: number) => {
        if (!frame) return;
        const dt = clamp(now - then, 0, 32);
        then = now;
        paint(clampView({ s: view.s, x: view.x + vx * dt, y: view.y + vy * dt }, frame));
        const drag = 0.994 ** dt;
        vx *= drag;
        vy *= drag;
        if (Math.hypot(vx, vy) > 0.03) motion = requestAnimationFrame(step);
      };
      motion = requestAnimationFrame(step);
    };

    const locate = () => {
      const r = surface.current!.getBoundingClientRect();
      origin = { x: r.left, y: r.top };
    };
    const at = (e: { readonly clientX: number; readonly clientY: number }): CascoPoint => ({ x: e.clientX - origin.x, y: e.clientY - origin.y });

    const release = (e: PointerEvent<HTMLDivElement>) => {
      if (!hand.pointers.delete(e.pointerId)) return;
      if (hand.pointers.size === 1) {
        // The finger left behind after a pinch carries on panning from where it is.
        hand.pinch = null;
        hand.last = [...hand.pointers.values()][0]!;
        hand.velocity = ORIGIN;
        return;
      }
      if (hand.pointers.size > 0) return;
      if (hand.spent) {
        hand.deafUntil = performance.now() + 350;
        if (!hand.pinch) coast();
      }
      hand.pinch = null;
    };

    return {
      /** Takes the surface's new size. A change of height alone is a browser bar sliding, which should not move the board. */
      measure: (w: number, h: number, width: number, height: number) => {
        const before = frame;
        frame = fitFrame(w, h, width, height);
        if (!frame) return;
        still();
        paint(before && Math.round(before.w) === Math.round(w) ? clampView(view, frame) : FITTED);
        rest();
      },
      dispose: () => { still(); clearTimeout(settle); },
      wheel: (e: WheelEvent) => {
        e.preventDefault();
        if (!frame) return;
        still();
        locate();
        paint(clampView(zoomAbout(view, view.s * Math.exp(-e.deltaY * 0.002), at(e)), frame));
      },
      zoomBy: (factor: number) => { if (frame) glideTo(zoomAbout(view, view.s * factor, { x: frame.w / 2, y: frame.h / 2 })); },
      fit: () => glideTo(FITTED),
      reset: () => { still(); paint(FITTED); },
      handlers: {
        onPointerDown: (e: PointerEvent<HTMLDivElement>) => {
          if (e.pointerType === 'mouse' && e.button !== 0) return;
          still();
          if (hand.pointers.size === 0) locate();
          const p = at(e);
          hand.pointers.set(e.pointerId, p);
          if (hand.pointers.size === 1) {
            Object.assign(hand, { start: p, last: p, lastAt: performance.now(), velocity: ORIGIN, spent: false, pinch: null });
          } else if (hand.pointers.size === 2) {
            const [a, b] = [...hand.pointers.values()] as [CascoPoint, CascoPoint];
            hand.spent = true;
            hand.pinch = { view, mid: between(a, b), span: Math.max(24, gap(a, b)) };
          }
        },
        onPointerMove: (e: PointerEvent<HTMLDivElement>) => {
          if (!frame || !hand.pointers.has(e.pointerId)) return;
          const p = at(e);
          hand.pointers.set(e.pointerId, p);
          if (hand.pinch) {
            const [a, b] = [...hand.pointers.values()] as [CascoPoint, CascoPoint];
            const { view: from, mid, span } = hand.pinch;
            paint(clampView(zoomAbout(from, (from.s * gap(a, b)) / span, mid, between(a, b)), frame));
            return;
          }
          if (hand.pointers.size !== 1) return;
          const now = performance.now();
          if (!hand.spent) {
            if (gap(p, hand.start) <= DRIFT) return;
            Object.assign(hand, { spent: true, last: p, lastAt: now });
            surface.current!.setPointerCapture(e.pointerId);
            return;
          }
          const dt = Math.max(1, now - hand.lastAt);
          const [dx, dy] = [p.x - hand.last.x, p.y - hand.last.y];
          hand.velocity = { x: hand.velocity.x * 0.6 + (dx / dt) * 0.4, y: hand.velocity.y * 0.6 + (dy / dt) * 0.4 };
          Object.assign(hand, { last: p, lastAt: now });
          paint(clampView({ s: view.s, x: view.x + dx, y: view.y + dy }, frame));
        },
        onPointerUp: release,
        onPointerCancel: (e: PointerEvent<HTMLDivElement>) => { hand.spent = true; release(e); },
        // Caught on the way down, so the end of a pan never builds on the place it happened to stop over.
        onClickCapture: (e: MouseEvent<HTMLDivElement>) => {
          if (performance.now() >= hand.deafUntil) return;
          e.preventDefault();
          e.stopPropagation();
        },
        onClick: (e: MouseEvent<HTMLDivElement>) => {
          // A click sent by a keyboard or a screen reader has no position of its own.
          if (!frame || e.detail === 0) return;
          if (e.target instanceof Element && e.target.closest('[data-casco-target]')) { hand.tap = null; return; }
          locate();
          const p = at(e);
          const unit = frame.k * view.s;
          const spot = { x: ((p.x - view.x) / view.s - frame.left) / frame.k, y: ((p.y - view.y) / view.s - frame.top) / frame.k };
          if (live.current.onTap?.(spot, REACH / unit)) { hand.tap = null; return; }
          const now = performance.now();
          if (hand.tap && now - hand.tap.at < DOUBLE_TAP_MS && gap(p, hand.tap.point) < DOUBLE_TAP_SLOP) {
            hand.tap = null;
            glideTo(view.s > 1.05 ? FITTED : zoomAbout(view, CLOSE_ZOOM, p, { x: frame.w / 2, y: frame.h / 2 }));
            return;
          }
          hand.tap = { at: now, point: p };
        },
      },
    };
  }, []);

  useEffect(() => api.dispose, [api]);

  useEffect(() => {
    const el = surface.current;
    if (!enabled || !el) return;
    const watch = new ResizeObserver(() => api.measure(el.clientWidth, el.clientHeight, boardWidth, boardHeight));
    watch.observe(el);
    el.addEventListener('wheel', api.wheel, { passive: false });
    return () => { watch.disconnect(); el.removeEventListener('wheel', api.wheel); };
  }, [api, enabled, boardWidth, boardHeight]);

  return useMemo(() => ({ surface, stage, handlers: api.handlers, zoomBy: api.zoomBy, fit: api.fit, reset: api.reset }), [api]);
}
