import { FastForward, MapPin, Pause, Play, StepForward, X } from 'lucide-react';
import { useLayoutEffect, useRef, type ReactNode } from 'react';
import { InvestigatorPawnSvg, OldOneArtworkSvg, SanityDieSvg, ShoggothTokenSvg, CultistTokenSvg } from '../assets/svgArtwork';
import { LOCATIONS, OLD_ONES, SANITY_DIE_DEFINITIONS } from '../engine/catalog';
import type { LocationId, ResolutionEvent } from '../engine/types';
import type { PlaybackSpeed } from '../state/playback';
import { ClueCardView, DREAD_STEPS, DreadRisingCardView, RelicCardView, SummoningCardView } from './Cards';

const SEVERITY: Readonly<Record<ResolutionEvent['severity'], { bar: string; wash: string; ink: string }>> = {
  info: { bar: '#d9b563', wash: 'linear-gradient(180deg,#332b1a,#17130c)', ink: '#f8e9c4' },
  warning: { bar: '#f0a44c', wash: 'linear-gradient(180deg,#4a2f12,#1c1208)', ink: '#ffe0a8' },
  danger: { bar: '#de4c60', wash: 'linear-gradient(180deg,#541425,#1d0710)', ink: '#ffd3d3' },
  triumph: { bar: '#54c8a0', wash: 'linear-gradient(180deg,#164738,#081a15)', ink: '#d5ffec' },
};

export interface EventTheaterProps {
  readonly event: ResolutionEvent;
  /** 1-based position of this event in the run now playing. */
  readonly beat: number;
  readonly total: number;
  /** How long this event holds the stage at the chosen speed. */
  readonly durationMs: number;
  readonly speed: PlaybackSpeed;
  readonly isPaused: boolean;
  readonly onSpeedChange: (speed: PlaybackSpeed) => void;
  readonly onTogglePause: () => void;
  readonly onStepNext: () => void;
  readonly onSkipRemaining: () => void;
}

const SPEEDS: readonly { readonly id: PlaybackSpeed; readonly label: string }[] = [{ id: 'slow', label: 'Slow' }, { id: 'normal', label: 'Norm' }, { id: 'fast', label: 'Fast' }];

export function SpeedToggle({ speed, onChange, slim = false }: { speed: PlaybackSpeed; onChange: (speed: PlaybackSpeed) => void; slim?: boolean }) {
  return (
    <div className={`flex overflow-hidden rounded-[3px] ${slim ? 'h-[22px]' : 'h-[34px]'}`} style={{ boxShadow: '0 0 0 1px #45340f, inset 0 0 0 1px rgb(217 181 99 / .38)', background: '#1f1a11' }} role="group" aria-label="Event speed">
      {SPEEDS.map(({ id, label }) => <button key={id} type="button" data-speed={id} aria-pressed={speed === id} onClick={() => onChange(id)} className={`font-semibold transition-colors ${slim ? 'px-2 text-[12.5px]' : 'px-2.5 text-[13.5px] narrow:px-2'}`} style={speed === id ? { background: 'linear-gradient(180deg,#f6e0a0,#c39a45)', color: '#221706' } : { color: '#dcc899' }}>{label}</button>)}
    </div>
  );
}

/**
 * Drains as the event plays, and empties just as the next one begins. The runner restarts its
 * clock on resume and on a change of speed, so the bar spends what is left of it over a full turn.
 */
function Countdown({ seq, durationMs, paused, ink }: { seq: number; durationMs: number; paused: boolean; ink: string }) {
  const bar = useRef<HTMLSpanElement>(null);
  const left = useRef({ seq, share: 1 });
  useLayoutEffect(() => {
    const el = bar.current!;
    if (left.current.seq !== seq) left.current = { seq, share: 1 };
    const from = left.current.share;
    el.style.transform = `scaleX(${from})`;
    if (paused) return;
    const run = el.animate([{ transform: `scaleX(${from})` }, { transform: 'scaleX(0)' }], { duration: durationMs, easing: 'linear', fill: 'forwards' });
    return () => {
      const share = from * (1 - Math.min(1, Number(run.currentTime ?? 0) / durationMs));
      left.current = { seq, share };
      el.style.transform = `scaleX(${share})`;
      run.cancel();
    };
  }, [seq, durationMs, paused]);
  return <span className="absolute inset-x-0 bottom-0 h-[5px] bg-[#0d0b08]" aria-hidden><span ref={bar} data-countdown={seq} className="block h-full origin-left" style={{ background: ink, boxShadow: `0 0 8px ${ink}`, opacity: paused ? 0.6 : 1 }} /></span>;
}

/** Hand cards at the 71px the stage allows. */
const Shrunk = ({ children }: { children: ReactNode }) => <span style={{ zoom: 0.66 }}>{children}</span>;

function Prop({ event }: { event: ResolutionEvent }) {
  const card = event.cardRevealed;
  if (event.sanityDieRoll) return <SanityDieSvg face={event.sanityDieRoll} size={72} />;
  if (card?.isDreadRising) return <Shrunk><DreadRisingCardView scale="hand" /></Shrunk>;
  if (card?.deck === 'summoning' && card.locationId) return <Shrunk><SummoningCardView locationId={card.locationId} scale="hand" /></Shrunk>;
  if (card?.relicId) return <Shrunk><RelicCardView relicId={card.relicId} scale="hand" /></Shrunk>;
  if (card?.town) return <Shrunk><ClueCardView town={card.town} scale="hand" /></Shrunk>;
  if (event.affectedOldOne) return <OldOneArtworkSvg oldOneId={event.affectedOldOne} size={74} />;
  if (event.kind.startsWith('shoggoth')) return <ShoggothTokenSvg size={72} />;
  if (event.kind.startsWith('cultist')) return <CultistTokenSvg size={70} />;
  if (event.actorId) return <InvestigatorPawnSvg id={event.actorId} size={70} />;
  return null;
}

function outcomeLine(event: ResolutionEvent): string | null {
  if (event.sanityDieRoll) {
    const face = SANITY_DIE_DEFINITIONS.find((f) => f.face === event.sanityDieRoll);
    return face ? `${face.label}. ${face.effectText}` : null;
  }
  return event.affectedOldOne ? OLD_ONES[event.affectedOldOne].rulesText : null;
}

/** One event at a time, inside the fixed stage. */
export function EventTheater({ event, ...p }: EventTheaterProps) {
  const tone = SEVERITY[event.severity];
  const detail = outcomeLine(event);
  const dread = event.cardRevealed?.isDreadRising ?? false;
  const transport = 'brass-btn flex h-[32px] items-center justify-center gap-1.5 whitespace-nowrap px-2.5 text-[13.5px] font-semibold';
  return (
    <section className="a-stage absolute inset-0 flex items-center gap-4 px-5 pb-[5px] narrow:gap-3 narrow:px-3" style={{ background: tone.wash }} aria-live="polite" aria-label="Event Theater">
      <span className="pointer-events-none absolute inset-0" style={{ background: 'radial-gradient(38% 120% at 10% 0%, rgb(255 226 150 / .2), transparent 70%)' }} />
      <div key={event.seq} className="a-stage flex w-[76px] flex-none justify-center"><Prop event={event} /></div>
      <div key={`t${event.seq}`} className="a-stage min-w-0 flex-1">
        <h2 className="truncate font-display text-[19px] font-bold leading-[22px] narrow:text-[17.5px]" style={{ color: tone.ink }}>{event.title}</h2>
        <p className={`max-w-[92ch] text-[15.5px] leading-[18px] text-[#f1e6cc] narrow:text-[14.5px] narrow:leading-[17px] ${dread || detail ? 'line-clamp-1' : 'line-clamp-2'}`} title={event.narrative}>{event.narrative}</p>
        {dread ? (
          <ol className="mt-1 flex gap-1.5 text-[13px] font-semibold leading-none narrow:gap-1 narrow:text-[12px]" data-dread-steps>
            {DREAD_STEPS.map((step, i) => <li key={step} className="whitespace-nowrap rounded-[2px] px-2 py-1 narrow:px-1.5" style={{ background: 'rgb(0 0 0 / .35)', boxShadow: `inset 0 0 0 1px ${tone.bar}`, color: tone.ink }}><span className="num mr-1">{i + 1}.</span>{step}</li>)}
          </ol>
        ) : detail && <p className="line-clamp-2 max-w-[96ch] text-[14px] italic leading-[16px]" style={{ color: tone.ink }} title={detail}>{detail}</p>}
      </div>
      <div className="relative flex w-[286px] flex-none flex-col gap-2 narrow:w-[268px]">
        <div className="flex items-center justify-between"><SpeedToggle slim speed={p.speed} onChange={p.onSpeedChange} /><span data-beat className="num text-[13px] text-[#e6d3a4]">{p.beat} of {p.total}</span></div>
        <div className="flex gap-1.5">
          <button type="button" data-pause className={`${transport} w-[88px]`} title="Space" onClick={p.onTogglePause}>{p.isPaused ? <Play size={14} /> : <Pause size={14} />}{p.isPaused ? 'Resume' : 'Pause'}</button>
          <button type="button" className="gilt-btn flex h-[32px] flex-1 items-center justify-center gap-1.5 whitespace-nowrap text-[13.5px] font-semibold" onClick={p.onStepNext}><StepForward size={14} />Step Next</button>
          <button type="button" className={transport} onClick={p.onSkipRemaining}><FastForward size={14} />Skip All</button>
        </div>
      </div>
      <Countdown seq={event.seq} durationMs={p.durationMs} paused={p.isPaused} ink={tone.bar} />
    </section>
  );
}

export interface ChronicleDrawerProps {
  readonly history: readonly ResolutionEvent[];
  readonly focusedSeq: number | null;
  readonly onFocusEvent: (seq: number) => void;
  readonly onFocusLocation: (seq: number, id: LocationId) => void;
  readonly onClose: () => void;
}

export const CHRONICLE_WIDTH = 336;

export function ChronicleDrawer({ history, focusedSeq, onFocusEvent, onFocusLocation, onClose }: ChronicleDrawerProps) {
  return (
    <aside className="parchment a-stage absolute inset-y-0 left-0 z-30 flex flex-col p-4 short:p-3" style={{ width: CHRONICLE_WIDTH, borderRight: '3px solid #8d6d30', boxShadow: '10px 0 30px rgb(0 0 0 / .55)' }} aria-label="Chronicle">
      <div className="flex items-center justify-between"><h2 className="font-display text-[19px] font-bold">Chronicle</h2><button type="button" onClick={onClose} aria-label="Close the Chronicle" className="rounded p-1 hover:bg-black/10"><X size={18} /></button></div>
      <div className="rule-ink my-2" />
      <ol className="scroll-brass min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
        {history.length === 0 && <li className="italic">Nothing has been set down yet.</li>}
        {[...history].reverse().map((e) => (
          <li key={e.seq} className="flex gap-2.5 rounded-[3px] p-1.5" style={e.seq === focusedSeq ? { background: 'rgb(255 214 110 / .5)', boxShadow: 'inset 0 0 0 1.5px #8d6d30' } : undefined}>
            <span className="mt-[5px] h-2.5 w-2.5 flex-none rotate-45" style={{ background: SEVERITY[e.severity].bar, boxShadow: '0 0 0 1px #241b13' }} />
            <div className="min-w-0">
              <button type="button" aria-pressed={e.seq === focusedSeq} onClick={() => onFocusEvent(e.seq)} className="block text-left"><span className="block font-display text-[14px] font-bold leading-tight hover:underline">{e.title}</span><span className="block text-[14px] leading-[17px]">{e.narrative}</span></button>
              <div className="mt-1 flex flex-wrap gap-1">{[...new Set(e.affectedLocations)].map((id) => <button key={id} type="button" onClick={() => onFocusLocation(e.seq, id)} className="flex items-center gap-0.5 rounded-[2px] border border-[#241b13]/50 bg-white/30 px-1.5 text-[12.500px] font-semibold hover:bg-white/70"><MapPin size={11} />{LOCATIONS[id].name}</button>)}</div>
            </div>
          </li>
        ))}
      </ol>
    </aside>
  );
}
