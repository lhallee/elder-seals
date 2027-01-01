import { ChevronDown, Compass } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { GameAction } from '../engine/types';
import type { CoachViewModel } from '../state/useGameController';

export interface CoachPillProps {
  readonly coach: CoachViewModel;
  /** The player may act at this moment, so advice can be taken with one tap. */
  readonly canApply: boolean;
  /** Events are still being told, and the coach waits for them. */
  readonly unfolding: boolean;
  readonly layout: 'desktop' | 'portrait' | 'landscape';
  readonly initialOpen?: boolean;
  readonly onApply: (action: GameAction) => void;
  /** Keeps every suggestion back until it is asked for, and again after each move, so the player thinks first. The odds still show. */
  readonly hideAdviceByDefault?: boolean;
}

/** Always clear of the chart's own controls: beneath the row of them upright, and beside the column of them on its side. */
const BERTH: Readonly<Record<CoachPillProps['layout'], string>> = {
  desktop: 'top-2.5 right-3 w-[356px] max-h-[calc(100%-20px)]',
  portrait: 'top-[56px] right-2 w-[330px] max-w-[calc(100%-16px)] max-h-[calc(100%-64px)]',
  landscape: 'top-2 right-[58px] w-[344px] max-w-[calc(100%-68px)] max-h-[calc(100%-16px)]',
};

const SOURCE: Readonly<Record<CoachViewModel['modelSource'], string>> = { neural: 'Neural AI · 1.4M', heuristic: 'Tactical Heuristic', none: 'Not loaded yet' };

const percent = (p: number): number => Math.round(Math.max(0, Math.min(1, p)) * 100);
const hope = (p: number): string => (p >= 0.6 ? '#6fe0b0' : p >= 0.3 ? '#ffcf5e' : '#ff8d7a');

/** The advice for this turn, on a brass plate over the chart. It moves nothing beneath it, and with the coach off it is not there at all. */
export function CoachPill({ coach, canApply, unfolding, layout, initialOpen = false, onApply, hideAdviceByDefault = false }: CoachPillProps) {
  const [wanted, setOpen] = useState(initialOpen);
  /** The advice the player has asked to see. The next move brings fresh advice, which is veiled in its turn. */
  const [asked, setAsked] = useState<CoachViewModel['suggestions'] | null>(null);
  const veiled = hideAdviceByDefault && coach.suggestions.length > 0 && asked !== coach.suggestions;
  const open = wanted && !veiled && !(hideAdviceByDefault && coach.suggestions.length === 0);
  // The last reading stands while events play, so the plate does not blink between one turn and the next.
  const last = useRef<number | null>(null);
  if (coach.winProb !== null) last.current = coach.winProb;
  const winProb = coach.winProb ?? last.current;
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  const waking = coach.loading || !coach.ready;
  const top = coach.suggestions[0];
  const advice = waking ? 'The coach is reading the chart' : veiled ? 'Show Coach Advice' : top ? `Coach: ${top.label}` : unfolding ? 'Coach: waiting on the events' : 'Coach: nothing to advise now';
  const ready = canApply && top !== undefined && !veiled;
  const gilt = 'gilt-btn flex-none font-display font-bold';
  return (
    <section data-coach-pill={layout} data-coach-veiled={veiled || undefined} aria-label="AI Strategy Coach" className={`a-stage pointer-events-none absolute z-[41] flex flex-col gap-1.5 ${BERTH[layout]}`}>
      <div className="pointer-events-auto flex flex-none items-center gap-1.5 rounded-[7px] py-1 pl-1.5 pr-1.5" style={{ background: 'linear-gradient(180deg,#4a3b1c,#241b0c 70%,#1a1308)', boxShadow: 'inset 0 0 0 1.5px #d9b563, inset 0 2px 0 rgb(255 236 180 / .28), 0 5px 16px rgb(0 0 0 / .6)' }}>
        <button type="button" data-coach-expand aria-expanded={open} aria-label={open ? 'Hide the top suggestions' : veiled ? 'Show Coach Advice' : 'Show the top suggestions'} onClick={() => { setAsked(coach.suggestions); setOpen(!open); }} className="flex min-w-0 flex-1 items-center gap-2 rounded-[5px] text-left hover:bg-white/[.06]">
          <span className="relative flex h-[38px] w-[38px] flex-none items-center justify-center rounded-full" style={{ background: winProb === null ? '#4d3f22' : `conic-gradient(${hope(winProb)} ${winProb * 360}deg, #4d3f22 0)`, boxShadow: '0 0 0 1px #120c04' }} aria-hidden>
            <span className="flex h-[29px] w-[29px] items-center justify-center rounded-full bg-[#171006] text-[#ffe08a]"><Compass size={17} /></span>
          </span>
          <span className="min-w-0 flex-1">
            <span data-coach-winprob className="block whitespace-nowrap text-[14px] font-bold leading-[17px]" style={{ color: waking || winProb === null ? '#ffe3a0' : hope(winProb) }}>{waking ? 'Loading AI…' : winProb === null ? 'Win Prob: —' : `Win Prob: ${percent(winProb)}%`}</span>
            {/* A long move gives way before its odds do. */}
            <span className="flex gap-1 text-[13.5px] font-medium leading-[17px] text-[#f3e6c6]" title={advice}><span className={veiled ? 'truncate font-bold text-[#ffe08a] underline decoration-[#b89347] underline-offset-[3px]' : 'truncate'}>{advice}</span>{top && !waking && !veiled && <span className="flex-none text-[#dcc899]">({percent(top.prob)}%)</span>}</span>
          </span>
          <ChevronDown size={18} className="flex-none text-[#f3dda0] transition-transform" style={{ transform: open ? 'rotate(180deg)' : undefined }} aria-hidden />
        </button>
        {ready && <button type="button" data-coach-apply onClick={() => void coach.applyBestSuggestion()} title={`Play it: ${top.label}`} className={`${gilt} h-[34px] px-3.5 text-[14px] phone:h-11`}>Apply</button>}
      </div>
      {open && (
        <div data-coach-popover className="parchment scroll-brass pointer-events-auto flex min-h-0 flex-col overflow-y-auto overscroll-contain rounded-[6px] px-3 pb-2 pt-2" style={{ border: '2px solid #8d6d30', boxShadow: '0 12px 30px rgb(0 0 0 / .7)' }}>
          <h2 className="flex flex-none items-baseline justify-between gap-2 font-display text-[14.5px] font-bold leading-[18px]">Top Suggestions{winProb !== null && <span className="num text-[12.5px] font-semibold text-[#55432f]">{percent(winProb)}% to win</span>}</h2>
          <div className="rule-ink my-1.5 flex-none" />
          {coach.suggestions.length === 0 ? <p className="py-1 text-[14px] italic leading-[18px]">{waking ? 'The coach is still waking. This takes a moment the first time.' : unfolding ? 'Advice returns once the events have played.' : 'There is no move to weigh at the moment.'}</p> : (
            <ol className="flex flex-none flex-col gap-1.5">
              {coach.suggestions.map((s, i) => (
                <li key={`${i}-${s.label}`} data-coach-suggestion={i + 1} className="flex items-center gap-2 rounded-[4px] px-2 py-1.5" style={{ background: i === 0 ? 'rgb(255 226 150 / .62)' : 'rgb(255 255 255 / .3)', boxShadow: `inset 0 0 0 1px ${i === 0 ? '#8d6d30' : 'rgb(90 62 28 / .4)'}` }}>
                  <span className="num flex-none text-[14px] font-bold text-[#7a2c24]">#{i + 1}</span>
                  <span className="min-w-0 flex-1">
                    <span className="block text-[14.5px] font-bold leading-[17px]">{s.label}</span>
                    <span className="mt-[3px] flex items-center gap-1.5">
                      <span className="h-[7px] min-w-0 flex-1 overflow-hidden rounded-full bg-[#241b13]/25" aria-hidden><span className="block h-full rounded-full" style={{ width: `${Math.max(2, percent(s.prob))}%`, background: 'linear-gradient(90deg,#1f6a55,#3a9f7b)' }} /></span>
                      <span className="num w-[34px] flex-none text-right text-[12.5px] font-semibold">{percent(s.prob)}%</span>
                    </span>
                    <span className="mt-[2px] block text-[13.5px] leading-[16px] text-[#4a3520]">{s.reason}</span>
                  </span>
                  {canApply && <button type="button" data-coach-apply-rank={i + 1} aria-label={`Apply: ${s.label}`} onClick={() => onApply(s.action)} className={`${gilt} h-[30px] px-2.5 text-[13px] phone:h-11`}>Apply</button>}
                </li>
              ))}
            </ol>
          )}
          <p className="mt-2 flex-none text-right"><span data-coach-source={coach.modelSource} className="inline-block rounded-full bg-[#2b2013] px-2.5 text-[12px] font-semibold leading-[19px] text-[#f3dda0]">{SOURCE[coach.modelSource]}</span></p>
        </div>
      )}
    </section>
  );
}
