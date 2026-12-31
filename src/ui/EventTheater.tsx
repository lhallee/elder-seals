import { FastForward, MapPin, Pause, Play, ScrollText, StepForward, X } from 'lucide-react';
import { InvestigatorPawnSvg, OldOneArtworkSvg, SanityDieSvg, ShoggothTokenSvg, CultistTokenSvg } from '../assets/svgArtwork';
import { LOCATIONS, OLD_ONES, SANITY_DIE_DEFINITIONS } from '../engine/catalog';
import type { ReactNode } from 'react';
import type { LocationId, ResolutionEvent } from '../engine/types';
import type { PlaybackSpeed } from '../state/playback';
import { ClueCardView, DREAD_STEPS, DreadRisingCardView, RelicCardView, SummoningCardView } from './Cards';

export const THEATER_HEIGHT = 118;

const SEVERITY: Readonly<Record<ResolutionEvent['severity'], { bar: string; wash: string; ink: string }>> = {
  info: { bar: '#d9b563', wash: 'linear-gradient(180deg,#332b1a,#17130c)', ink: '#f8e9c4' },
  warning: { bar: '#f0a44c', wash: 'linear-gradient(180deg,#4a2f12,#1c1208)', ink: '#ffe0a8' },
  danger: { bar: '#de4c60', wash: 'linear-gradient(180deg,#541425,#1d0710)', ink: '#ffd3d3' },
  triumph: { bar: '#54c8a0', wash: 'linear-gradient(180deg,#164738,#081a15)', ink: '#d5ffec' },
};

export interface EventTheaterProps {
  readonly activeEvent: ResolutionEvent | null;
  /** 1-based position of this event in the run now playing. */
  readonly beat: number;
  readonly total: number;
  readonly speed: PlaybackSpeed;
  readonly isPaused: boolean;
  readonly onSpeedChange: (speed: PlaybackSpeed) => void;
  readonly onTogglePause: () => void;
  readonly onStepNext: () => void;
  readonly onSkipRemaining: () => void;
  readonly isChronicleOpen: boolean;
  readonly onToggleChronicle: () => void;
}

/** Hand cards at the 84px the banner allows. */
const Shrunk = ({ children }: { children: ReactNode }) => <span style={{ zoom: 0.8 }}>{children}</span>;

function Prop({ event }: { event: ResolutionEvent }) {
  const card = event.cardRevealed;
  if (event.sanityDieRoll) return <SanityDieSvg face={event.sanityDieRoll} size={84} />;
  if (card?.isDreadRising) return <Shrunk><DreadRisingCardView scale="hand" /></Shrunk>;
  if (card?.deck === 'summoning' && card.locationId) return <Shrunk><SummoningCardView locationId={card.locationId} scale="hand" /></Shrunk>;
  if (card?.relicId) return <Shrunk><RelicCardView relicId={card.relicId} scale="hand" /></Shrunk>;
  if (card?.town) return <Shrunk><ClueCardView town={card.town} scale="hand" /></Shrunk>;
  if (event.affectedOldOne) return <OldOneArtworkSvg oldOneId={event.affectedOldOne} size={86} />;
  if (event.kind.startsWith('shoggoth')) return <ShoggothTokenSvg size={82} />;
  if (event.kind.startsWith('cultist')) return <CultistTokenSvg size={76} />;
  if (event.actorId) return <InvestigatorPawnSvg id={event.actorId} size={76} />;
  return null;
}

function outcomeLine(event: ResolutionEvent): string | null {
  if (event.sanityDieRoll) {
    const face = SANITY_DIE_DEFINITIONS.find((f) => f.face === event.sanityDieRoll);
    return face ? `${face.label}. ${face.effectText}` : null;
  }
  return event.affectedOldOne ? OLD_ONES[event.affectedOldOne].rulesText : null;
}

export function EventTheater(p: EventTheaterProps) {
  const event = p.activeEvent;
  if (!event) return null;
  const tone = SEVERITY[event.severity];
  const detail = outcomeLine(event);
  const transport = 'brass-btn flex h-[30px] items-center gap-1.5 whitespace-nowrap px-2.5 text-[13.500px] font-semibold';
  return (
    <section className="absolute inset-x-0 top-0 z-20" aria-live="polite" aria-label="Event Theater">
      <div className="relative flex items-center gap-5 px-6 narrow:gap-3 narrow:px-4" style={{ height: THEATER_HEIGHT, background: tone.wash, boxShadow: `inset 0 -3px 0 ${tone.bar}, 0 10px 26px rgb(0 0 0 / .6)` }}>
        <span className="pointer-events-none absolute inset-0" style={{ background: 'radial-gradient(38% 120% at 12% 0%, rgb(255 226 150 / .22), transparent 70%)' }} />
        <div key={event.seq} className="a-rise flex w-[104px] flex-none justify-center"><Prop event={event} /></div>
        <div key={`t${event.seq}`} className="a-rise min-w-0 flex-1">
          <h2 className="truncate font-display text-[21px] font-bold leading-tight" style={{ color: tone.ink }}>{event.title}</h2>
          <p className="mt-0.5 line-clamp-2 max-w-[84ch] text-[16px] leading-[19px] text-[#f1e6cc]">{event.narrative}</p>
          {event.cardRevealed?.isDreadRising && (
            <ol className="mt-1.5 flex flex-wrap gap-1.5 text-[13.5px] font-semibold leading-none narrow:gap-1 narrow:text-[12px]">
              {DREAD_STEPS.map((step, i) => <li key={step} className="whitespace-nowrap rounded-[2px] px-2 py-1 narrow:px-1.5" style={{ background: 'rgb(0 0 0 / .35)', boxShadow: `inset 0 0 0 1px ${tone.bar}`, color: tone.ink }}><span className="num mr-1">{i + 1}.</span>{step}</li>)}
            </ol>
          )}
          {detail && <p className="mt-0.5 line-clamp-2 max-w-[92ch] text-[14px] italic leading-[16px]" style={{ color: tone.ink }}>{detail}</p>}
        </div>
        <div className="relative flex w-[312px] narrow:w-[296px] flex-none flex-col items-stretch gap-1.5">
          <div className="flex items-center justify-between">
            <div className="mr-3 h-[7px] flex-1 overflow-hidden rounded-full bg-[#0d0b08]" style={{ boxShadow: '0 0 0 1px #b89347' }} role="progressbar" aria-label="Events played" aria-valuemin={0} aria-valuemax={p.total} aria-valuenow={p.beat}><div className="h-full rounded-full transition-[width] duration-300" style={{ width: `${(100 * p.beat) / p.total}%`, background: tone.bar }} /></div>
            <span className="num text-[13px] text-[#e6d3a4]">{p.beat} of {p.total}</span>
          </div>
          <div className="flex gap-1" role="group" aria-label="Playback speed">
            {(['slow', 'normal', 'fast'] as const).map((s) => <button key={s} type="button" aria-pressed={p.speed === s} onClick={() => p.onSpeedChange(s)} className={`brass-btn h-[26px] flex-1 text-[13.500px] font-semibold capitalize ${p.speed === s ? 'is-on' : ''}`}>{s}</button>)}
            <button type="button" aria-pressed={p.isChronicleOpen} onClick={p.onToggleChronicle} className={`brass-btn flex h-[26px] items-center gap-1 px-2 text-[13.500px] font-semibold ${p.isChronicleOpen ? 'is-on' : ''}`}><ScrollText size={14} />Chronicle</button>
          </div>
          <div className="flex gap-1">
            <button type="button" className={`${transport} w-[92px] justify-center`} onClick={p.onTogglePause}>{p.isPaused ? <Play size={14} /> : <Pause size={14} />}{p.isPaused ? 'Resume' : 'Pause'}</button>
            <button type="button" className={`gilt-btn flex h-[30px] flex-1 items-center justify-center gap-1.5 text-[13.500px] font-semibold`} onClick={p.onStepNext}><StepForward size={14} />Step Next</button>
            <button type="button" className={transport} onClick={p.onSkipRemaining}><FastForward size={14} />Skip All</button>
          </div>
        </div>
      </div>
    </section>
  );
}

export interface ChronicleDrawerProps {
  readonly history: readonly ResolutionEvent[];
  readonly focusedSeq: number | null;
  readonly onFocusEvent: (seq: number) => void;
  readonly onFocusLocation: (seq: number, id: LocationId) => void;
  readonly onClose: () => void;
  readonly top?: number;
}

export function ChronicleDrawer({ history, focusedSeq, onFocusEvent, onFocusLocation, onClose, top = 0 }: ChronicleDrawerProps) {
  return (
    <aside className="parchment a-rise absolute bottom-0 left-0 z-30 flex w-[336px] flex-col p-4" style={{ top, borderRight: '3px solid #8d6d30', boxShadow: '10px 0 30px rgb(0 0 0 / .55)' }} aria-label="Chronicle">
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
